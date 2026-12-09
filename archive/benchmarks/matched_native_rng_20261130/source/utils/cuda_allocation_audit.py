"""Optional live-storage audit for a short CUDA diagnostic (not speed timing).

Weak references avoid retaining tensor storage. cuFFT work buffers allocated
through torch.empty are visible too. The peak values remain CUDA allocator
statistics; the live list explains major arrays without adding stage maxima.
"""
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


class CudaAllocationAudit(TorchDispatchMode):
    def __init__(self, resident):
        super().__init__()
        self.entries = {}
        self.peak_bytes = 0
        self.peak = None
        self.stage = "preparation"
        for name, value in resident.items():
            self._remember(value, name)

    def _remember(self, value, operation):
        if not isinstance(value, torch.Tensor) or not value.is_cuda:
            return
        storage = value.untyped_storage()
        key = storage.data_ptr()
        if not key or storage.nbytes() == 0:
            return
        entry = dict(reference=weakref.ref(value), shape=list(value.shape), dtype=str(value.dtype),
                     bytes=storage.nbytes(), operation=operation, storage=key,
                     view=value.numel()*value.element_size() != storage.nbytes())
        existing = self.entries.get(key, [])
        self.entries[key] = [e for e in existing if e["reference"]() is not None] + [entry]

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for tensor in tree_leaves((args, kwargs, result)):
            self._remember(tensor, str(func))
        allocated = torch.cuda.memory_allocated()
        if allocated > self.peak_bytes:
            self.peak_bytes = allocated
            live = []
            for key in list(self.entries):
                entries = [e for e in self.entries[key] if e["reference"]() is not None]
                if entries:
                    self.entries[key] = entries
                    # Prefer a supplied semantic resident name over an alias.
                    entry = next((e for e in entries if "." in e["operation"]
                                  and not e["operation"].startswith("aten.")), entries[0])
                    live.append({k: v for k, v in entry.items() if k != "reference"})
                else:
                    del self.entries[key]
            known = sum(e["bytes"] for e in live)
            self.peak = dict(stage=self.stage, operation=str(func), allocated_bytes=allocated,
                             logical_live_storage_bytes=known,
                             allocator_rounding_or_untracked_bytes=allocated-known, arrays=live)
        return result
