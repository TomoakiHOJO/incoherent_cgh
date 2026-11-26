"""Measure SSD-backed and resident whole-grid incoherent ASM on CUDA."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from archive.utils.ssd_benchmark import measure_ssd_asm
from optics._tile_adjoint_fft import TileAdjointFFT

CASES = ((1024, 512), (2048, 512), (4096, 512),
         (2048, 1024), (4096, 1024), (8192, 1024))
MIB = 2**20
TARGET = ROOT / "data/targets/pepper.tiff"


def measurements(n, tile, mode, directory, wavefronts):
    return measure_ssd_asm(n, tile, mode, directory, wavefronts, TARGET)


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
                       for p in ("archive/optics/ssd_asm.py", "archive/example_inc/benchmark_ssd_asm.py",
                                 "optics/_tile_adjoint_fft.py", "archive/optics/tilewise_cgh.py")},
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
