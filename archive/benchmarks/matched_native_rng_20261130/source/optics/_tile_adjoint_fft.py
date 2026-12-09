"""In-place complex FFT and propagation for coherent ASM."""
from __future__ import annotations

import ctypes as C
from ctypes.util import find_library
from functools import lru_cache
from pathlib import Path
import sys

import torch


@lru_cache(maxsize=1)
def _cufft():
    # PyTorch wheels can bundle cuFFT outside the system loader search path.
    patterns = ("nvidia/cu*/lib/libcufft.so.*", "nvidia/cufft/lib/libcufft.so.*",
                "torch/lib/cufft64_*.dll", "torch/lib/libcufft.so.*")
    candidates = [path for pattern in patterns for root in sys.path
                  for path in Path(root).glob(pattern) if path.is_file()]
    library = find_library("cufft")
    if library:
        candidates.insert(0, library)
    for path in candidates:
        try:
            lib = C.CDLL(str(path))
            break
        except OSError:
            continue
    else:
        return None
    integer, pointer = C.c_int, C.c_void_p
    signatures = {
        "cufftCreate": [C.POINTER(integer)],
        "cufftDestroy": [integer],
        "cufftSetAutoAllocation": [integer, integer],
        "cufftMakePlan2d": [integer, integer, integer, integer, C.POINTER(C.c_size_t)],
        "cufftSetStream": [integer, pointer],
        "cufftSetWorkArea": [integer, pointer],
        "cufftExecC2C": [integer, pointer, pointer, integer],
        "cufftExecZ2Z": [integer, pointer, pointer, integer],
    }
    for name, argtypes in signatures.items():
        func = getattr(lib, name)
        func.argtypes = argtypes
        func.restype = integer
    return lib


class _Plan:
    def __init__(self, lib, buffer, stream):
        self.lib = lib
        self.device = buffer.device
        self.handle = C.c_int()
        self._call("cufftCreate", C.byref(self.handle))
        try:
            self._call("cufftSetAutoAllocation", self.handle, 0)
            workspace = C.c_size_t()
            # cufftType values for complex-to-complex, single and double precision.
            transform = 0x29 if buffer.dtype == torch.complex64 else 0x69
            self._call("cufftMakePlan2d", self.handle, *buffer.shape,
                       transform, C.byref(workspace))
            self._call("cufftSetStream", self.handle, stream)
            self.workspace_bytes = workspace.value
            self.exec = "cufftExecC2C" if transform == 0x29 else "cufftExecZ2Z"
        except BaseException:
            self.close()
            raise

    def _call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name} failed with cuFFT status {status}")

    def execute(self, buffer, inverse):
        # cuFFT has a separate workspace even for an in-place transform.
        # Allocate it through PyTorch on the plan's stream so peak stats see it.
        workspace = torch.empty(self.workspace_bytes, device=buffer.device, dtype=torch.uint8)
        self._call("cufftSetWorkArea", self.handle, workspace.data_ptr())
        pointer = buffer.data_ptr()
        self._call(self.exec, self.handle, pointer, pointer, 1 if inverse else -1)

    def close(self):
        if self.handle.value:
            with torch.cuda.device(self.device):
                self.lib.cufftDestroy(self.handle)
            self.handle.value = 0

    def __del__(self):
        self.close()


def propagate_inplace(field, transfer, window, fft, *, adjoint=False):
    """Apply a fixed transfer on one padded FFT buffer and copy the crop."""
    work = field.new_zeros(transfer.shape)
    work[window].copy_(field)
    fft.transform_(work)
    if adjoint:
        # conj(conj(G) * H) = G * conj(H), without another full-size tensor.
        work.imag.neg_()
        work.mul_(transfer)
        work.imag.neg_()
    else:
        work.mul_(transfer)
    fft.transform_(work, inverse=True)
    # Copy the center so downstream operations cannot retain the FFT grid.
    return work[window].clone().mul_(1 / work.numel())


def owned_tile_adjoint_inplace(gradient, transfer, window, fft):
    """Apply the tile adjoint, consuming its exclusively owned transfer."""
    work = gradient.new_zeros(transfer.shape)
    work[window].copy_(gradient)
    fft.transform_(work)
    transfer.imag.neg_()
    transfer.mul_(work)
    del work
    fft.transform_(transfer, inverse=True)
    return transfer[window].clone().mul_(1 / transfer.numel())


class TileAdjointFFT:
    """Own cuFFT plans per device, stream, shape and dtype."""

    def __init__(self):
        self._plans = {}

    @staticmethod
    def backend(device):
        return "cufft_in_place" if torch.device(device).type == "cuda" and _cufft() is not None else "torch_out"

    def transform_(self, buffer, *, inverse=False):
        """Overwrite buffer with the unnormalized complex FFT or inverse FFT."""
        if buffer.is_cuda and (lib := _cufft()) is not None:
            with torch.cuda.device(buffer.device):
                stream = torch.cuda.current_stream(buffer.device).cuda_stream
                key = (buffer.device, stream, buffer.shape, buffer.dtype)
                plan = self._plans.get(key)
                if plan is None:
                    plan = self._plans[key] = _Plan(lib, buffer, stream)
                plan.execute(buffer, inverse)
        else:
            # PyTorch may allocate an internal FFT output before copying to out.
            if inverse:
                torch.fft.ifft2(buffer, norm="forward", out=buffer)
            else:
                torch.fft.fft2(buffer, out=buffer)
        return buffer

    @property
    def workspace_sizes(self):
        return tuple(plan.workspace_bytes for plan in self._plans.values())
