"""Compare coherent patch-MSE time and peak CUDA allocation for A and C sampling."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.inverseAwithtile_random_patch2 import select_random_patch
from optics.image_utils import load_target_intensity, overlapping_patch_mse
from optics.phase_utils import make_initial_phase
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_recompute import RecomputedPatchMSE

MODES = ("autograd_cached", "recompute_cached", "recompute_uncached")
BASE_CACHE_MODE = "recompute_base_cache"
STAGES = ("forward", "backward", "adam")
OPTIONS = dict(pad_factor=2, bandlimit=True, mask_type="soft",
               mask_delta_pixels=16.0, nyquist_average=True)


def trial(args, sampling, mode, phase_file):
    size, tile = args.size, args.tile_size
    target = load_target_intensity(args.target, size, "cuda", channel="red")
    propagation = ShiftedASMPatchPropagator(
        size, tile, tile, args.wavelength, args.distance, args.pitch,
        allow_partial=sampling == "C", **OPTIONS,
    ).cuda()
    recompute = None
    if mode != MODES[0]:
        recompute = RecomputedPatchMSE(
            propagation, cache_transfers=mode == "recompute_cached",
            cache_base_transfer=mode == BASE_CACHE_MODE,
        )

    initial_phase = make_initial_phase(size, "cuda", "random", seed=args.phase_seed)
    phase = torch.nn.Parameter(initial_phase)
    log_amplitude = torch.nn.Parameter(torch.zeros((), device="cuda"))
    optimizer = torch.optim.Adam([phase, log_amplitude], lr=args.learning_rate)
    generator = random.Random(args.patch_seed)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    def direct_loss(origin):
        field = log_amplitude.exp() * torch.exp(1j * phase)
        output = propagation(field, *origin)
        return overlapping_patch_mse(output.abs().square(), target, *origin)

    def update(step, measure=False):
        if measure:
            torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        if sampling == "A":
            origin = (generator.randrange(size // tile) * tile,
                      generator.randrange(size // tile) * tile)
        else:
            origin = select_random_patch(size, tile, generator)
        if measure:
            events[0].record()
        if recompute is None:
            loss = direct_loss(origin)
        else:
            loss, gradient = recompute.forward_loss(phase, log_amplitude, target, origin)
        if measure:
            events[1].record()
            forward_peak = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        if recompute is None:
            loss.backward()
        else:
            recompute.backward(phase, log_amplitude, origin, gradient)
        if measure:
            events[2].record()
            backward_peak = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        optimizer.step()
        if not measure:
            return None
        events[3].record()
        torch.cuda.synchronize()
        adam_peak = torch.cuda.max_memory_allocated()
        times = [start.elapsed_time(end) for start, end in zip(events, events[1:])]
        peaks = (forward_peak, backward_peak, adam_peak)
        return dict(
            sampling=sampling, method=mode, step=step, top=origin[0], left=origin[1],
            loss=float(loss.detach()), total_ms=sum(times), peak_bytes=max(peaks),
            cache_bytes=propagation._cached_transfers.untyped_storage().nbytes(),
            **{f"{stage}_ms": elapsed for stage, elapsed in zip(STAGES, times)},
            **{f"{stage}_peak_bytes": peak for stage, peak in zip(STAGES, peaks)},
        )

    gradient_check = None
    if recompute is not None:
        if sampling == "A":
            origin = (min(tile, size - tile), min(2 * tile, size - tile))
        else:
            origin = (-(tile // 3), size - max(1, tile // 2))
        expected_loss = direct_loss(origin)
        expected_phase, expected_amplitude = torch.autograd.grad(
            expected_loss, (phase, log_amplitude)
        )
        loss = recompute.loss_backward(phase, log_amplitude, target, origin)
        for actual, expected in ((loss, expected_loss), (phase.grad, expected_phase),
                                 (log_amplitude.grad, expected_amplitude)):
            torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-8)
        gradient_check = dict(
            origin=origin,
            loss_abs=float((loss - expected_loss).detach().abs()),
            phase_grad_max_abs=float((phase.grad - expected_phase).abs().max()),
            log_amplitude_grad_abs=float((log_amplitude.grad - expected_amplitude).abs()),
        )
        del expected_loss, expected_phase, expected_amplitude, loss
        optimizer.zero_grad(set_to_none=True)
        propagation.clear_cache()

    for _ in range(args.warmup):
        update(0)
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        phase.copy_(make_initial_phase(size, "cuda", "random", seed=args.phase_seed))
        log_amplitude.zero_()
    optimizer = torch.optim.Adam([phase, log_amplitude], lr=args.learning_rate)
    generator.seed(args.patch_seed)
    propagation.clear_cache()
    torch.cuda.synchronize()
    rows = [update(step, True) for step in range(1, args.updates + 1)]
    if not (torch.isfinite(phase).all() and torch.isfinite(log_amplitude)):
        raise ValueError("optimization produced non-finite parameters")
    if mode in ("recompute_uncached", BASE_CACHE_MODE) and any(row["cache_bytes"] for row in rows):
        raise RuntimeError("recomputation retained the per-patch transfer cache")
    torch.save(phase.detach().cpu(), phase_file)
    return dict(rows=rows, gradient_check=gradient_check)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    rows, cases = [], []
    modes = (*MODES, BASE_CACHE_MODE) if args.include_base_cache else MODES
    with tempfile.TemporaryDirectory(prefix="patch-recompute-") as temp:
        phase_file = str(Path(temp) / "phase.pt")
        for sampling in ("A", "C"):
            baseline = None
            for mode in modes:
                command = [sys.executable, __file__, *sys.argv[1:],
                           "--worker", sampling, mode, phase_file]
                result = json.loads(subprocess.check_output(command, text=True))
                current = result["rows"]
                phase = torch.load(phase_file, weights_only=True)
                if baseline is None:
                    baseline, baseline_phase = current, phase
                baseline_origins = [(row["top"], row["left"]) for row in baseline]
                if baseline_origins != [(row["top"], row["left"]) for row in current]:
                    raise RuntimeError("sampling sequences differ across methods")
                rows.extend(current)
                time_keys = [*(f"{stage}_ms" for stage in STAGES), "total_ms"]
                memory_keys = [*(f"{stage}_peak_bytes" for stage in STAGES),
                               "peak_bytes", "cache_bytes"]
                case = dict(
                    sampling=sampling, method=mode, updates=len(current),
                    gradient_check=result["gradient_check"],
                    max_loss_abs_diff=max(abs(a["loss"] - b["loss"])
                                          for a, b in zip(baseline, current)),
                    final_phase_rel_diff=float((phase - baseline_phase).norm() / baseline_phase.norm()),
                    **{key: statistics.fmean(row[key] for row in current) for key in time_keys},
                    **{key.replace("_bytes", "_mib"): max(row[key] for row in current) / 2**20
                       for key in memory_keys},
                )
                cases.append(case)
                print(json.dumps(case), flush=True)

    with (args.output / "updates.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    driver = subprocess.getoutput("nvidia-smi --query-gpu=driver_version --format=csv,noheader")
    config = {key: value for key, value in vars(args).items() if key != "worker"}
    config.update(
        environment=platform.platform(), gpu=torch.cuda.get_device_name(),
        driver=driver, python=platform.python_version(), torch=torch.__version__,
        cuda=torch.version.cuda,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        git_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        dtype="complex64 / float32", mask=OPTIONS, target_channel="red",
        cache_bytes="Per-patch transfer cache only; excludes the base H0 tensor",
        initial_phase="uniform random", initial_amplitude=1,
        memory="Maximum PyTorch CUDA allocated memory across all measured updates",
        time="Mean CUDA event time per measured update",
    )
    (args.output / "gpu_summary.json").write_text(
        json.dumps(dict(config=config, cases=cases), indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new local output directory")
    parser.add_argument("--target", type=Path, default=ROOT / "data/targets/pepper.tiff")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--phase-seed", type=int, default=42)
    parser.add_argument("--patch-seed", type=int, default=45)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--wavelength", type=float, default=633e-9, help="meters")
    parser.add_argument("--distance", type=float, default=0.03, help="meters")
    parser.add_argument("--pitch", type=float, default=10e-6, help="meters")
    parser.add_argument("--include-base-cache", action="store_true",
                        help="also benchmark recomputation with one reusable H0")
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.size <= 0 or args.tile_size <= 0 or args.size % args.tile_size:
        parser.error("tile size must be positive and divide the positive field size")
    if args.updates <= 0 or args.warmup < 0:
        parser.error("updates must be positive and warmup must be nonnegative")
    if not args.target.is_file():
        parser.error(f"target image not found: {args.target}")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this benchmark")
    if args.worker is None:
        run(args)
    else:
        print(json.dumps(trial(args, *args.worker)))


if __name__ == "__main__":
    main()
