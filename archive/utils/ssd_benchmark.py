"""Measurements common to the SSD ASM and tiled CGH benchmarks."""

import math
import time

import torch

from optics.image_utils import load_target_intensity
from optics.incoherent import RandomTiledWavefrontReplay
from archive.optics.ssd_asm import SSDIncoherentASM
from archive.optics.tilewise_cgh import make_tilewise_benchmark_model

MIB = 2**20


def measure_ssd_asm(n, tile, mode, directory, wavefronts, target_path):
    torch.cuda.empty_cache()
    source = RandomTiledWavefrontReplay(
        wavefronts, n, torch.Generator().manual_seed(43),
        tile_size=tile, generate_on_device=True,
    )
    if mode == "ssd":
        model = SSDIncoherentASM(directory, n, tile, "cuda")
        target = load_target_intensity(target_path, n, channel="red", normalization="max")
        model.initialize(target.numpy())
        del target
        forward = lambda: model.forward(source)
    else:
        model = make_tilewise_benchmark_model(n, tile, "inc_asm_asm", "cuda", target_path)
        forward = lambda: model.forward(None, source)

    def measure(name, operation):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = operation()
        torch.cuda.synchronize()
        row[name + "_ms"] = (time.perf_counter() - started) * 1000
        row[name + "_mib"] = torch.cuda.max_memory_allocated() / MIB
        row[name + "_reserved_mib"] = torch.cuda.max_memory_reserved() / MIB
        return result

    row = dict(n=n, tile=tile, mode=mode, wavefronts=wavefronts)
    if mode == "ssd":
        loss = measure("forward", forward)
        measure("backward", lambda: model.backward(source))
        measure("adam", model.update)
        row["workspace_mib"] = max(model.asm.fft.workspace_sizes) / MIB
        row["disk_allocated_mib"] = sum(p.stat().st_blocks * 512 for p in directory.iterdir()) / MIB
    else:
        loss, residual = measure("forward", forward)
        gradients = measure("backward", lambda: model.backward(None, source, residual))
        del residual
        measure("adam", lambda: model.update(gradients))
        row["workspace_mib"] = max(model.zh.fft.workspace_sizes) / MIB
        row["disk_allocated_mib"] = 0
    row["loss"] = loss.item()
    if not math.isfinite(row["loss"]):
        raise ValueError("optimization returned a nonfinite loss")
    row["peak_mib"] = max(row[name + "_mib"] for name in ("forward", "backward", "adam"))
    row["total_ms"] = sum(row[name + "_ms"] for name in ("forward", "backward", "adam"))
    return row
