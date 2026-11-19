"""Compare four SSD-backed CGH methods without splitting any 2D FFT."""

import argparse
import csv
import gc
import hashlib
import json
import math
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from example_inc.benchmark_ssd_asm import CASES, MIB, TARGET, measurements
from examples.inverseAwithtile_random_patch2 import select_random_patch
from optics._tile_adjoint_fft import TileAdjointFFT
from optics.incoherent import RandomTiledWavefrontReplay
from optics.ssd_tilewise_cgh import SSDCoherentUpdate, SSDFullTilesCUpdate

METHODS = ("coh_asm", "coh_c", "inc_asm_asm", "inc_tiled_c")
OPTIONS = (*METHODS, "inc_tiled_c_paired")


class TargetRows:
    """Load and resize the red channel, and convert only the requested rows to float."""

    def __init__(self, image_path, size):
        with Image.open(image_path) as image:
            red = image.convert("RGB").getchannel("R").resize(
                (size, size), Image.Resampling.LANCZOS,
            )
            _, peak = red.getextrema()
        self.values = np.asarray(red)
        self.scale = np.float32(peak) / np.float32(255) + np.float32(1e-8)

    def __getitem__(self, rows):
        return self.values[rows].astype(np.float32) / np.float32(255) / self.scale


def run(n, tile, method, scratch, wavefronts):
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.memory_allocated():
        raise RuntimeError("Previous case still owns live CUDA tensors")
    if method == "inc_asm_asm":
        row = measurements(n, tile, "ssd", scratch, wavefronts)
        return dict(row, method=method, status="completed")

    coherent = method.startswith("coh_")
    origin = None if method == "coh_asm" else select_random_patch(n, tile, random.Random(45))
    row = dict(n=n, tile=tile, method=method, wavefronts=1 if coherent else wavefronts,
               patch_origin=origin, status="completed")
    if coherent:
        model = SSDCoherentUpdate(scratch, n, tile, "cuda", method=method.removeprefix("coh_"))
        args = (origin,)
        back_args = (origin,)
    else:
        model = SSDFullTilesCUpdate(
            scratch, n, tile, "cuda", paired=method == "inc_tiled_c_paired",
        )
        source = RandomTiledWavefrontReplay(
            wavefronts, n, torch.Generator().manual_seed(43), tile_size=tile, generate_on_device=True,
        )
        args, back_args = (source, origin), (source,)
    model.initialize(TargetRows(TARGET, n))

    def measure(stage, function, *args):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = function(*args)
        torch.cuda.synchronize()
        row[stage + "_ms"] = (time.perf_counter() - start) * 1000
        row[stage + "_mib"] = torch.cuda.max_memory_allocated() / MIB
        row[stage + "_reserved_mib"] = torch.cuda.max_memory_reserved() / MIB
        return result

    loss = measure("forward", model.forward, *args)
    measure("backward", model.backward, *back_args)
    measure("adam", model.update)
    row["loss"] = loss.item()
    if not math.isfinite(row["loss"]):
        raise ValueError("optimization returned a nonfinite loss")
    row["workspace_mib"] = max(model.workspace_sizes, default=0) / MIB
    row["disk_allocated_mib"] = sum(p.stat().st_blocks * 512 for p in scratch.iterdir()) / MIB
    stages = ("forward", "backward", "adam")
    row["peak_mib"] = max(row[stage + "_mib"] for stage in stages)
    row["total_ms"] = sum(row[stage + "_ms"] for stage in stages)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scratch-parent", type=Path, default=Path("/tmp"))
    parser.add_argument("--wavefronts", type=int, default=1)
    parser.add_argument("--case", nargs=2, type=int, action="append")
    parser.add_argument("--method", action="append", choices=OPTIONS)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if min(args.wavefronts, args.repeats) < 1:
        parser.error("--wavefronts and --repeats must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    total = torch.cuda.get_device_properties(0).total_memory
    if TileAdjointFFT.backend("cuda") != "cufft_in_place":
        raise RuntimeError("This benchmark requires the in-place cuFFT backend")
    files = (
        "example_inc/benchmark_ssd_cgh.py", "example_inc/benchmark_ssd_asm.py",
        "optics/ssd_tilewise_cgh.py", "optics/ssd_asm.py", "optics/incoherent_streamed.py",
        "optics/incoherent_tile_propagation.py", "optics/shifted_asm.py", "optics/_tile_adjoint_fft.py",
    )
    config = dict(
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        source_sha256={f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
        python=platform.python_version(), platform=platform.platform(),
        torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
        vram_mib=total/MIB, scratch_parent=str(args.scratch_parent), updates=1, warmups=0, repeats=args.repeats,
        driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                        "--format=csv,noheader"], text=True).strip(),
        phase_seed=42, noise_seed=43, patch_seed=45, incoherent_wavefronts=args.wavefronts,
        screen_count=1, wavelength_nm=633, pitch_um=10, zh_mm=30,
        z1_coherent_mm=30, z1_incoherent_mm=50, target="pepper.tiff red, maximum normalized",
        pad_factor=2, phase_dtype="float32", field_dtype="complex64",
        shift_mask="soft, width 16 px, Nyquist averaging",
        optimizer="Adam, coherent lr=.02, incoherent lr=.05",
        fft="single whole-grid 2D cuFFT per FFT; 2N for ASM or 2T for Shifted ASM",
        pruning="only tile pairs outside the conservative support of the soft mask",
        timing="one synchronized wall-clock sample per stage; SSD outputs flushed between stages",
        memory="torch.cuda.max_memory_allocated and max_memory_reserved, includes cuFFT workspace",
        storage="local SSD-backed NumPy files with OS page cache",
    )
    rows = []
    for n, tile in (args.case or CASES):
        for repeat in range(args.repeats):
            # Alternate order to reduce effects from warm caches and power state.
            methods = args.method or METHODS
            for method in (methods if repeat % 2 == 0 else reversed(methods)):
                print(f"Running {n=} {tile=} {method=}", flush=True, file=sys.stderr)
                if method in ("coh_asm", "inc_asm_asm") and (2*n)**2*8 >= total:
                    row = dict(n=n, tile=tile, method=method, status="padded_buffer_exceeds_vram",
                               padded_buffer_mib=(2*n)**2*8/MIB)
                else:
                    try:
                        with tempfile.TemporaryDirectory(prefix="ssd-cgh-", dir=args.scratch_parent) as tmp:
                            row = run(n, tile, method, Path(tmp), args.wavefronts)
                    except torch.cuda.OutOfMemoryError as error:
                        row = dict(n=n, tile=tile, method=method, status="cuda_oom", error=str(error))
                row["repeat"] = repeat + 1
                rows.append(row)
                print(json.dumps(row), flush=True)
                (args.output / "ssd_cgh_results.json").write_text(
                    json.dumps(dict(config=config, results=rows), indent=2) + "\n",
                )
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / "ssd_cgh_results.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
