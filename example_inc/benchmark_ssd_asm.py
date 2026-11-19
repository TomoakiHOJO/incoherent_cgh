"""Measure SSD-backed and resident whole-grid incoherent ASM on CUDA."""

import argparse
import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from example_inc.benchmark_tilewise_cgh import make
from optics._tile_adjoint_fft import TileAdjointFFT
from optics.image_utils import load_target_intensity
from optics.incoherent import RandomTiledWavefrontReplay
from optics.ssd_asm import SSDIncoherentASM

CASES = ((1024, 512), (2048, 512), (4096, 512),
         (2048, 1024), (4096, 1024), (8192, 1024))
MIB = 2**20
TARGET = ROOT / "data/targets/pepper.tiff"


def measurements(n, tile, mode, directory, wavefronts):
    torch.cuda.empty_cache()
    source = RandomTiledWavefrontReplay(
        wavefronts, n, torch.Generator().manual_seed(43),
        tile_size=tile, generate_on_device=True,
    )
    if mode == "ssd":
        model = SSDIncoherentASM(directory, n, tile, "cuda")
        target = load_target_intensity(TARGET, n, channel="red", normalization="max")
        model.initialize(target.numpy())
        del target
        forward = lambda: model.forward(source)
    else:
        model = make(n, tile, "inc_asm_asm", "cuda")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scratch-parent", type=Path, default=Path("/tmp"))
    parser.add_argument("--wavefronts", type=int, default=1)
    parser.add_argument("--case", nargs=2, type=int, action="append")
    parser.add_argument("--ssd-only", action="store_true")
    args = parser.parse_args()
    if args.wavefronts < 1:
        parser.error("--wavefronts must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    total = torch.cuda.get_device_properties(0).total_memory
    if TileAdjointFFT.backend("cuda") != "cufft_in_place":
        raise RuntimeError("This benchmark requires the existing in-place cuFFT backend")
    config = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                       for p in ("optics/ssd_asm.py", "example_inc/benchmark_ssd_asm.py",
                                 "optics/_tile_adjoint_fft.py", "optics/tilewise_cgh.py")},
        python=platform.python_version(), platform=platform.platform(),
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        vram_mib=total/MIB, scratch_parent=str(args.scratch_parent), updates=1, warmups=0,
        driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                        "--format=csv,noheader"], text=True).strip(),
        noise_seed=43, phase_seed=42, wavefronts=args.wavefronts, screen_count=1,
        zh_mm=30, z1_mm=50, wavelength_nm=633, pitch_um=10,
        target="pepper.tiff, red, maximum normalized", pad_factor=2, phase_dtype="float32",
        field_dtype="complex64", learning_rate=.05,
        peak_metric="torch.cuda.max_memory_allocated, measured per stage",
        disk="local file-backed NumPy mappings; OS page cache enabled; writes flushed at stage boundaries",
        power_of_two_32768=dict(
            fft_side=65536, single_padded_buffer_gib=32,
            single_buffer_fits_physical_vram=32 * 2**30 < total,
        ),
    )
    results = []
    report = args.output / "ssd_asm_results.json"
    for n, tile in (args.case or CASES):
        for mode in (("ssd",) if args.ssd_only else ("ssd", "resident")):
            padded_bytes = (2 * n)**2 * 8
            if padded_bytes >= total:
                row = dict(n=n, tile=tile, mode=mode, status="padded_buffer_exceeds_vram",
                           padded_buffer_mib=padded_bytes / MIB)
            else:
                try:
                    with tempfile.TemporaryDirectory(prefix="ssd-asm-", dir=args.scratch_parent) as scratch:
                        row = measurements(n, tile, mode, Path(scratch), args.wavefronts)
                except torch.cuda.OutOfMemoryError as error:
                    row = dict(n=n, tile=tile, mode=mode, status="cuda_oom", error=str(error))
            results.append(row)
            print(json.dumps(row), flush=True)
            report.write_text(json.dumps(dict(config=config, results=results), indent=2) + "\n")
    fields = list(dict.fromkeys(key for row in results for key in row))
    with (args.output / "ssd_asm_results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
