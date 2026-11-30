"""Matched nine-plane ASM / shifted GPU / shifted SSD memory comparison.

One independent WSL CUDA process per method/geometry. See
docs/asm_memory_comparison_policy.md for the measurement and optical policy.
"""
import argparse
from contextlib import nullcontext
import ctypes
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import tempfile
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optics.image_utils import TargetRows
from optics._tile_adjoint_fft import TileAdjointFFT, _cufft
from optics.asm_memory_comparison import ComparisonConfig, MatchedIncoherentComparison
from optics.coherent_memory_comparison import MatchedCoherentComparison
from utils.cuda_allocation_audit import CudaAllocationAudit

MIB = 2**20
METHODS = ("asm_gpu", "shifted_gpu", "shifted_ssd")


def command(*args):
    return subprocess.check_output(args, text=True, cwd=ROOT).strip()


def cpu_rss():
    fields = Path("/proc/self/status").read_text().splitlines()
    return {line.split(":")[0]: int(line.split()[1])*1024
            for line in fields if line.startswith(("VmRSS:", "VmHWM:"))}


def metadata(args):
    sources = ["optics/asm_memory_comparison.py", "optics/cgh_comparison_state.py",
               "optics/coherent_memory_comparison.py",
               "optics/region_wavefront_replay.py", "optics/tile_support.py",
               "optics/incoherent_streamed.py", "optics/incoherent_tile_propagation.py",
               "optics/shifted_asm.py", "optics/propagation.py", "optics/_tile_adjoint_fft.py",
               "optics/incoherent.py", "optics/incoherent_tilewise_adam.py",
               "example_inc/benchmark_matched_asm_memory.py", "utils/cuda_allocation_audit.py"]
    cufft_version = ctypes.c_int()
    status = _cufft().cufftGetVersion(ctypes.byref(cufft_version))
    if status:
        raise RuntimeError(f"cufftGetVersion failed: {status}")
    return dict(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        git=command("git", "rev-parse", "HEAD"), branch=command("git", "branch", "--show-current"),
        git_status=command("git", "status", "--porcelain"),
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources},
        policy_sha256=hashlib.sha256((ROOT/"docs/asm_memory_comparison_policy.md").read_bytes()).hexdigest(),
        platform=platform.platform(), environment="Windows WSL2 Ubuntu, local project .venv",
        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
        numpy=importlib.metadata.version("numpy"), pillow=importlib.metadata.version("Pillow"),
        target_sha256=hashlib.sha256((ROOT/"data/targets/pepper.tiff").read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(), vram_bytes=torch.cuda.get_device_properties(0).total_memory,
        driver=command("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        fft_backend=TileAdjointFFT.backend("cuda"), cufft_version=cufft_version.value,
        warmups=args.warmups, updates=args.updates,
        target="pepper.tiff red; maximum normalized", padding=2,
        phase_and_mask_dtype="float32", field_dtype="complex64",
        stage_timing="synchronized wall time including SSD transfers and flushes",
        allocated_metric="torch.cuda.max_memory_allocated; includes Torch-allocated cuFFT workspace",
        context_memory="CUDA context/driver/FFT plan handles are not measured by allocated/reserved",
        initialization="caches and FFT plans prepared, warmup updates performed, then all retained state reset in place",
        illumination="coherent" if args.coherent else "incoherent",
        incident_wavefront_seed="not applicable" if args.coherent else 43,
        amplitude_model="scalar exp(log_amplitude)" if args.coherent else "pixelwise amplitude [0,4]",
        differentiation="manual propagation adjoints and elementwise derivatives; no autograd.Function.apply in the measured path",
        observation=args.observation, paired=args.paired, skip_zero=not args.no_skip,
        audit=args.audit, cpu_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
    )


def execute(args):
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or TileAdjointFFT.backend("cuda") != "cufft_in_place":
        raise RuntimeError("This benchmark requires CUDA with the existing in-place 2D cuFFT backend")
    n, t = args.case[0]
    c = ComparisonConfig(n, t, args.region, 1 if args.coherent else args.wavefronts,
                         z1=.03 if args.coherent else .05, rate=.05,
                         paired=args.paired, skip_zero=not args.no_skip, cache_transfer=args.cache_transfer,)
    if args.cache_transfer and (
        args.coherent
        or args.method[0] != "shifted_gpu"
        or args.observation != "patch"
    ):
        raise ValueError(
            "Cache experiment requires incoherent shifted_gpu patch"
        )
    method = args.method[0]
    result = dict(method=method, config=asdict(c), metadata=metadata(args),
                  propagation_mask="none" if method == "asm_gpu" else c.mask_type,
                  gradient_rule="all wave/observation contributions accumulated before moments",
                  full_shifted_residual="regenerated per output tile in backward; not retained full-screen")
    if method == "shifted_ssd":
        mount = command("findmnt", "-J", "-T", str(args.scratch_parent))
        result["ssd"] = dict(parent=str(args.scratch_parent.resolve()), mount=json.loads(mount),
                             os_page_cache=True, flush="gradients, then all moments, then both parameters",
                             buffers="one requested float32 tile per read; GPU add; synchronous writeback",
                             no_full_gpu_state=True, no_full_cpu_state_copy=True)
        if any(fs.get("fstype") in ("tmpfs", "ramfs", "9p", "drvfs")
               for fs in result["ssd"]["mount"]["filesystems"]):
            raise ValueError("Use a local WSL disk path outside cloud mounts and RAM filesystems")

    with tempfile.TemporaryDirectory(prefix="matched-cgh-", dir=args.scratch_parent) as scratch:
        if method == "shifted_ssd":
            result["ssd"]["scratch_directory"] = scratch
            result["ssd"]["scratch_removed_after_measurement"] = True
        torch.cuda.reset_peak_memory_stats()
        factory = MatchedCoherentComparison if args.coherent else MatchedIncoherentComparison
        model = factory(c, method, "cuda",
                    directory=Path(scratch) if method == "shifted_ssd" else None)
        target = TargetRows(ROOT/"data/targets/pepper.tiff", n)
        model.state.initialize(target, seed=c.phase_seed)
        model.prepare()
        result["initialization_peak_bytes"] = torch.cuda.max_memory_allocated()

        def observation(rng):
            return None if args.observation == "full" else (rng.randrange(n//t)*t, rng.randrange(n//t)*t)

        rng, patch_rng = torch.Generator().manual_seed(c.noise_seed), random.Random(c.patch_seed)
        for _ in range(args.warmups):
            source, origin = model.source(rng), observation(patch_rng)
            loss, residual = model.forward(source, origin)
            model.backward(source, origin, residual)
            model.state.update_moments()
            model.state.update_parameters()
            del loss, residual, source
        model.state.initialize(target, seed=c.phase_seed)
        if args.cache_transfer:
            model.stages[1].clear_pair_transfer_cache()
        del target
        gc.collect()
        torch.cuda.synchronize()
        # Same state after warmup, and no validation/initialization arrays remain.
        rng, patch_rng = torch.Generator().manual_seed(c.noise_seed), random.Random(c.patch_seed)
        result["execution_layout"] = dict(
            propagation="full N×N" if method == "asm_gpu" else "shifted T×T tiles",
            elementwise_side=n if method == "asm_gpu" else t,
            adam_side=model.state.tile,
            random_generation_region=None if args.coherent else model.wavefront_region_size,
            observation_side=n if args.observation == "full" else t,
            full_asm_revision="fullfield_2026-11-26" if method == "asm_gpu" else None,
        )
        resident = model.resident_tensors()
        result["resident_arrays"] = [dict(name=name, shape=list(value.shape), dtype=str(value.dtype),
                                         storage_bytes=value.untyped_storage().nbytes(),
                                         shared_storage=False, lifetime="prepared before measurement; all iterations")
                                     for name, value in resident.items()]
        common = model.state.logical_bytes
        c9 = 9*n*n*4
        c7 = 7*n*n*4
        baseline = torch.cuda.memory_allocated()
        result.update(common_logical_bytes=common,
                      common_gpu_logical_bytes=0 if method == "shifted_ssd" else common,
                      common_plane_count=5 if args.coherent else 9,
                      common_scalar_logical_bytes=16 if args.coherent else 0,
                      common_state_shapes={name:list(value.shape) for name,value in model.state.arrays.items()},
                      baseline_allocated_bytes=baseline, baseline_reserved_bytes=torch.cuda.memory_reserved(),
                      baseline_accounted_storage_bytes=sum(r["storage_bytes"] for r in result["resident_arrays"]),
                      fft_workspace_bytes=model.workspace_sizes,
                      fft_plans=[dict(stage=label, fft_side=2*(n if method == "asm_gpu" else t),
                                      shared_forward_inverse_plan=True, workspace_bytes=list(stage.fft.workspace_sizes))
                                 for label, stage in zip(("Z1",) if args.coherent else ("Zh", "Z1"), model.stages)])
        if args.coherent:
            result["common_five_plane_logical_bytes"] = 5*n*n*4
        else:
            result.update(common_nine_logical_bytes=c9, common_seven_logical_bytes=c7)
        # Retaining this dict only refers to arrays the model already owns.
        audit = CudaAllocationAudit(resident) if args.audit else None
        result["iterations"] = []

        def measure(name, function, *values):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            if audit is not None:
                audit.stage = name
            start = time.perf_counter()
            answer = function(*values)
            torch.cuda.synchronize()
            row["stages"][name] = dict(
                wall_ms=(time.perf_counter()-start)*1000,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                end_allocated_bytes=torch.cuda.memory_allocated(), cpu=cpu_rss(),
            )
            return answer

        with audit if audit is not None else nullcontext():
            for iteration in range(args.updates):
                source, origin = model.source(rng), observation(patch_rng)
                row = dict(iteration=iteration+1, origin=origin, stages={}, skip=model.skip_statistics(origin))
                loss, residual = measure("forward", model.forward, source, origin)
                row["loss"] = loss.item()
                # Release caller residual before recording the next stage's end.
                def backward():
                    nonlocal residual
                    model.backward(source, origin, residual)
                    residual = None
                measure("recompute_backward", backward)
                measure("moments", model.state.update_moments)
                measure("parameters", model.state.update_parameters)
                row["peak_allocated_bytes"] = max(s["peak_allocated_bytes"] for s in row["stages"].values())
                row["propagation_peak_bytes"] = max(row["stages"][s]["peak_allocated_bytes"]
                                                    for s in ("forward", "recompute_backward"))
                row["peak_reserved_bytes"] = max(s["peak_reserved_bytes"] for s in row["stages"].values())
                row["peak_minus_baseline_bytes"] = row["peak_allocated_bytes"]-baseline
                if method != "shifted_ssd":
                    row["peak_minus_common_bytes"] = row["peak_allocated_bytes"]-common
                    if not args.coherent:
                        row["peak_minus_common_nine_bytes"] = row["peak_allocated_bytes"]-c9
                        row["peak_minus_common_seven_bytes"] = row["peak_allocated_bytes"]-c7
                row["total_ms"] = sum(s["wall_ms"] for s in row["stages"].values())
                result["iterations"].append(row)
                del loss, residual, source
        if audit is not None:
            result["peak_allocation_audit"] = audit.peak
        if method == "shifted_ssd":
            result["ssd"].update(
                logical_array_bytes=common,
                file_bytes=sum(p.stat().st_size for p in Path(scratch).iterdir()),
                allocated_disk_bytes=sum(p.stat().st_blocks*512 for p in Path(scratch).iterdir()),
                file_count=len(list(Path(scratch).iterdir())),
                cpu=cpu_rss(), cpu_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            )
        result["fft_workspace_bytes"] = model.workspace_sizes
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-transfer",action="store_true")
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", type=int, nargs=2, action="append")
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--region", type=int,
                        help="Legacy reproduction: use a common RNG region side for all methods")
    parser.add_argument("--wavefronts", type=int, default=30)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--observation", choices=("patch", "full"), default="patch")
    parser.add_argument("--scratch-parent", type=Path, default=Path("/tmp"))
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--no-skip", action="store_true")
    parser.add_argument("--audit", action="store_true", help="live allocation audit; changes timing")
    parser.add_argument("--coherent", action="store_true", help="five full planes plus scalar log-amplitude Adam state")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.updates, args.wavefronts) < 1 or args.warmups < 0:
        parser.error("Require positive updates/wavefronts and nonnegative warmups")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.worker:
        try:
            result = execute(args)
            result["status"] = "completed"
        except torch.cuda.OutOfMemoryError as error:
            result = dict(status="cuda_oom", error=str(error), method=args.method[0], case=args.case[0])
        (args.output/"result.json").write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(dict(output=str(args.output), status=result["status"])), flush=True)
        return
    results = []
    for n, t in args.case or ((1024, 512), (2048, 512), (4096, 512)):
        for method in args.method or METHODS:
            destination = args.output/f"n{n}_t{t}_{method}"
            call = [sys.executable, str(Path(__file__).resolve()), str(destination), "--worker",
                    "--case", str(n), str(t), "--method", method,
                    "--wavefronts", str(args.wavefronts), "--updates", str(args.updates),
                    "--warmups", str(args.warmups), "--observation", args.observation,
                    "--scratch-parent", str(args.scratch_parent)]
            if args.region is not None:
                call.extend(("--region", str(args.region)))
            for flag in ("paired", "no_skip", "audit", "coherent", "cache_transfer"):
                if getattr(args, flag):
                    call.append("--"+flag.replace("_", "-"))
            print(f"Running N={n}, T={t}, method={method}", flush=True)
            subprocess.run(call, check=True, cwd=ROOT)
            results.append(json.loads((destination/"result.json").read_text()))
            (args.output/"comparison.json").write_text(json.dumps(results, indent=2)+"\n")


if __name__ == "__main__":
    main()
