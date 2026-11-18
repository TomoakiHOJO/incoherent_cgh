"""Train with optional opaque tiles, reconstruct every result with full ASM."""
import argparse
import hashlib
import json
import math
import platform
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from example_inc.compare_incoherent_subsampling import (
    INTERVAL, M_EVAL, M_TRAIN, N, SEED, T, cuda_sync, evaluate, plateau, waves, write_rows,
)
from optics.image_utils import load_target_intensity
from optics.incoherent import IncoherentTwoHologram, projected_step
from optics.phase_utils import make_initial_phase
from optics.propagation import AngularSpectrum

WAVELENGTH = 633e-9
PITCH = 10e-6
ZH, Z1 = .03, .05
ARM = {
    "full": (None, 1.),
    "phase_half": ("phase", 1.),
    "amplitude_half": ("amplitude", 1.),
    "phase_half_gain2": ("phase", 2.),
    "amplitude_half_gain2": ("amplitude", 2.),
}
SCHEDULE = {1: .05, 1201: .01, 2401: .003, 3601: .001}
MIN_STEPS = 4300
MAX_STEPS = 6400


def make_model(size, device):
    cfg = SimpleNamespace(nx=size, ny=size, lambdas=WAVELENGTH)
    ph = AngularSpectrum(cfg, ZH, PITCH, PITCH, pad_factor=2, transfer_phase_dtype=torch.float32)
    p1 = AngularSpectrum(cfg, Z1, PITCH, PITCH, pad_factor=2, transfer_phase_dtype=torch.float32)
    return IncoherentTwoHologram(size, WAVELENGTH, PITCH, ZH, Z1, ph=ph, p1=p1).to(device)


def check_masking(device):
    n = 32
    model = make_model(n, device)
    illumination = waves(3, n, torch.Generator(device=device).manual_seed(99), device)
    amplitude = torch.ones((n, n), device=device, requires_grad=True)
    phase = make_initial_phase(n, device, "random", seed=23).requires_grad_()
    mask = torch.ones_like(amplitude, dtype=torch.bool)
    mask[:16, :16] = False
    mask[16:, 16:] = False

    def independently_masked(a, p, plane):
        intensity = []
        for field in illumination:
            if plane == "amplitude":
                a_masked = torch.where(mask, a, 0.)
            else:
                a_masked = a
            field = model.ph(a_masked * field) * torch.exp(1j * p)
            if plane == "phase":
                field = torch.where(mask, field, 0.)
            intensity.append(model.screens["Z1"](field).abs().square())
        return torch.stack(intensity).mean(0)

    result = {}
    for plane in (None, "amplitude", "phase"):
        actual = model(amplitude * mask if plane == "amplitude" else amplitude, phase, illumination,
                       phase_mask=mask if plane == "phase" else None)
        expected = independently_masked(amplitude, phase, plane)
        # Normalize the error scale for small fields before comparing gradients.
        scale = expected.detach().mean()
        reference_grads = torch.autograd.grad((expected / scale).square().mean(), (amplitude, phase))
        actual_grads = torch.autograd.grad((actual / scale).square().mean(), (amplitude, phase))
        differences = {}
        for key, batched, reference in zip(("intensity", "amplitude_grad", "phase_grad"),
                                          (actual, *actual_grads), (expected, *reference_grads)):
            relative = float(((batched-reference).norm() / reference.norm().clamp_min(1e-12)).detach())
            if not relative < 1e-5:
                raise AssertionError((plane, key, relative))
            differences[key] = relative
        if plane in ("amplitude", "phase"):
            blocked_gradient = actual_grads[0 if plane == "amplitude" else 1][~mask]
            if torch.count_nonzero(blocked_gradient).item() != 0:
                raise AssertionError(f"Blocked {plane} pixels received a nonzero gradient")
        result[str(plane)] = differences
    return result


def run(out, device, seed, max_steps, retained_counts=None, *, fixed_steps=False, save_steps=()):
    snapshot_steps = set(save_steps)
    if retained_counts is not None:
        snapshot_steps.add(MIN_STEPS)
    tile_axis = N // T
    tile_count = tile_axis**2
    half = tile_count//2
    if retained_counts is None:
        arms = {name: (plane, gain, half if plane else tile_count)
                for name, (plane, gain) in ARM.items()}
    else:
        arms = {f"{plane}_{keep}": (plane, tile_count/keep, keep)
                for plane in ("phase", "amplitude") for keep in retained_counts}
    masked_counts = sorted({keep for plane, _, keep in arms.values() if plane is not None})
    schedule = dict(SCHEDULE)
    if retained_counts is not None:
        schedule.update({5001: .0003})
    validation = check_masking(device)
    out.mkdir(parents=True, exist_ok=False)
    target = load_target_intensity(ROOT / "data/targets/pepper.tiff", N, device,
                                   channel="red", normalization="max")
    model = make_model(N, device)
    initial = make_initial_phase(N, device, "random", seed=seed)
    params = {name: (torch.ones_like(initial).requires_grad_(), initial.clone().requires_grad_())
              for name in arms}
    opts = {name: torch.optim.Adam(p, lr=schedule[1], fused=True if device == "cuda" else None)
            for name, p in params.items()}
    rng = torch.Generator(device=device).manual_seed(seed+1)
    replay = torch.Generator(device=device).manual_seed(seed+2)
    subset_rng = random.Random(seed+4)
    reference = waves(M_EVAL, N, replay, device)
    np.save(out / "target.npy", target.cpu().numpy())
    source = ("example_inc/compare_asm_plane_subsampling.py", "example_inc/compare_incoherent_subsampling.py",
              "optics/incoherent.py", "optics/propagation.py", "optics/phase_utils.py", "optics/image_utils.py")
    config = dict(
        n=N, t=T, tiles=tile_count, retained_counts=masked_counts, arms=arms,
        initialization_seed=seed, training_wave_seed=seed+1, evaluation_wave_seed=seed+2, tile_seed=seed+4,
        training_wavefronts=M_TRAIN, evaluation_wavefronts=M_EVAL,
        z_h_mm=ZH*1000, z1_mm=Z1*1000, wavelength_nm=WAVELENGTH*1e9, pitch_um=PITCH*1e6,
        optimizer="Adam, amplitude clamp [0,4], phase wrap to 2π; scheduler preserves Adam state",
        lr_schedule=schedule, eval_interval=INTERVAL, minimum_steps=MIN_STEPS, max_steps=max_steps,
        stop_rule=("Fixed optimizer-update budget" if fixed_steps else
                   "recent three checkpoint means change <1% versus previous three and recent range <2%; all arms"),
        snapshot_steps=sorted(snapshot_steps),
        target="Pepper, red channel, maximum normalized to 1",
        training="Both intervals full ASM, zeros on omitted tiles, full-screen MSE of mean intensity.",
        evaluation="Both intervals full ASM, full aperture, no gain, full screen.",
        tile_sampling=("Draw eight without replacement as in the prior experiment, then use the first k. "
                       "Shared across wavefronts and paired amplitude/phase arms."),
        gain=("Training intensity multiplied by 16/k in the sweep. This restores the mean diagonal terms. "
              "The phase-plane cross terms retain (k-1)/15 of their original expectation."),
        common_comparison_step=MIN_STEPS,
        propagation="Conventional unwindowed ASM, pad factor 2, float32 transfer phase, complex64 field.",
        environment=platform.platform(), python=platform.python_version(), torch=str(torch.__version__),
        cuda=torch.version.cuda, device=torch.cuda.get_device_name() if device == "cuda" else "CPU",
        driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                       text=True).strip() if device == "cuda" else None,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in source},
        validation=validation,
    )
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    rows = []
    train_rows = []
    accum = {name: target.new_zeros(()) for name in arms}
    cuda_sync(device)
    started = time.perf_counter()

    def checkpoint(step):
        values = {}
        for name, pair in params.items():
            intensity, mse = evaluate(model, pair, reference, target)
            values[name] = mse
            rows.append(dict(step=step, condition=name, mse=mse, psnr_db=-10*math.log10(mse),
                             mean_intensity=intensity.mean().item()))
            np.save(out / f"{name}_intensity.npy", intensity.cpu().numpy())
            for field, tensor in zip(("amplitude", "phase"), pair):
                np.save(out / f"{name}_{field}.npy", tensor.detach().cpu().numpy())
            if step in snapshot_steps:
                common = out / f"step_{step}"
                common.mkdir(exist_ok=True)
                np.save(common / f"{name}_intensity.npy", intensity.cpu().numpy())
                for field, tensor in zip(("amplitude", "phase"), pair):
                    np.save(common / f"{name}_{field}.npy", tensor.detach().cpu().numpy())
        write_rows(out / "evaluation.csv", rows)
        print(step, {k: round(v, 6) for k, v in values.items()},
              round(time.perf_counter()-started, 2), flush=True)
        return {name: plateau([row["mse"] for row in rows if row["condition"] == name])
                for name in arms}

    checkpoint(0)
    stop = "fixed_steps" if fixed_steps else "max_steps"
    for step in range(1, max_steps+1):
        if step in schedule:
            for opt in opts.values():
                opt.param_groups[0]["lr"] = schedule[step]
        incident = waves(M_TRAIN, N, rng, device)
        ids = subset_rng.sample(range(tile_count), half)
        masks = {}
        for keep in masked_counts:
            tile_mask = torch.tensor([i in ids[:keep] for i in range(tile_count)], device=device)
            masks[keep] = tile_mask.reshape(tile_axis, tile_axis).repeat_interleave(T, 0).repeat_interleave(T, 1)
            if step == 1 and torch.count_nonzero(masks[keep]).item() != keep*T*T:
                raise RuntimeError(f"Mask contains the wrong number of pixels for k={keep}")
        for name, (plane, gain, keep) in arms.items():
            mask = masks.get(keep)
            a, p = params[name]
            opt = opts[name]
            opt.zero_grad(set_to_none=True)
            prediction = model(a * mask if plane == "amplitude" else a, p, incident,
                               phase_mask=mask if plane == "phase" else None)
            loss = (prediction*gain-target).square().mean()
            loss.backward()
            projected_step(opt, a, p)
            accum[name].add_(loss.detach())
            del loss, prediction
        if step % INTERVAL == 0:
            for name, val in accum.items():
                train_rows.append(dict(step=step, condition=name, mse=(val/INTERVAL).item(),
                                       learning_rate=opts[name].param_groups[0]["lr"]))
                val.zero_()
            write_rows(out / "training_intervals.csv", train_rows)
            steady = checkpoint(step)
            if not fixed_steps and step >= MIN_STEPS and all(steady.values()):
                stop = "plateau"
                break

    summary = {}
    for name in arms:
        history = [row for row in rows if row["condition"] == name]
        ending = [x["mse"] for x in history[-5:]]
        summary[name] = dict(final=history[-1], mean_last_five=float(np.mean(ending)),
                             range_last_five=[min(ending), max(ending)], plateau=steady[name])
    (out / "summary.json").write_text(json.dumps(dict(steps=step, stop=stop, conditions=summary),
                                                indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--retained-counts", type=int, nargs="+",
                        help="Run compensated phase-only and amplitude-only sweeps for the given counts.")
    parser.add_argument("--fixed-steps", action="store_true",
                        help="Complete the full update budget, even if the MSE plateaus.")
    parser.add_argument("--save-steps", type=int, nargs="+", default=(),
                        help="Also retain the holograms and reconstruction at the given evaluation steps.")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check_masking(args.device), indent=2))
    elif args.output is None or args.max_steps < INTERVAL or args.max_steps % INTERVAL:
        parser.error("Provide an output folder and a positive multiple of the evaluation interval.")
    elif args.retained_counts is not None and (
        len(set(args.retained_counts)) != len(args.retained_counts)
        or not all(1 <= k <= (N//T)**2//2 for k in args.retained_counts)
    ):
        parser.error("Retained counts must be unique and between 1 and half the grid.")
    elif any(step < INTERVAL or step > args.max_steps or step % INTERVAL for step in args.save_steps):
        parser.error("Saved steps must be at evaluation intervals inside the update budget.")
    else:
        run(args.output, args.device, args.seed, args.max_steps, args.retained_counts,
            fixed_steps=args.fixed_steps, save_steps=args.save_steps)
