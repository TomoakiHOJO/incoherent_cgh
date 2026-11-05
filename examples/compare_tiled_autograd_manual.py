"""Compare tiled Shifted-ASM Autograd vs analytic-adjoint optimization.

Place in examples/compare_tiled_autograd_manual.py and run from project root.
Each method runs in a separate Python process for less biased peak-RSS measurements.
The manual method intentionally shares the exact same Forward/operator cache.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics.image_utils import load_target_intensity
from optics.shifted_asm import TiledShiftedAngularSpectrum
from utils.memory_monitor import RssSampler


def tile_view(field: torch.Tensor, tile: int) -> torch.Tensor:
    """(N,N) -> (K,T,T), ordered row-major, including a differentiable view."""
    n = field.shape[0]
    q = n // tile
    return field.reshape(q, tile, q, tile).permute(0, 2, 1, 3).reshape(q*q, tile, tile)


def assemble_tiles(tiles: torch.Tensor, n: int, tile: int) -> torch.Tensor:
    q = n // tile
    return tiles.reshape(q, q, tile, tile).permute(0, 2, 1, 3).reshape(n, n)


@torch.no_grad()
def discrete_adjoint(output_gradient: torch.Tensor, propagator: TiledShiftedAngularSpectrum) -> torch.Tensor:
    """Apply P^H using the *same cached* transfer functions as Forward.

    Input/output field and gradient convention: dL/dRe(U)+i*dL/dIm(U).
    Working set is O(K * (pad*T)^2), not O(K^2 * (pad*T)^2).
    """
    n = propagator.field_size
    t = propagator.tile_size
    q = propagator.tiles_per_axis
    k = q*q
    f = propagator.pad_factor*t
    offset = (f-t)//2
    gj = tile_view(output_gradient, t)
    padded = output_gradient.new_zeros((k, f, f))
    padded[:, offset:offset+t, offset:offset+t] = gj
    gj_spectra = torch.fft.fft2(padded)
    gradients = []
    # transfer_functions[j, i] is the multiplier in forward from input i to output j.
    for i in range(k):
        combined_spectrum = (
            gj_spectra * propagator.transfer_functions[:, i].conj()
        ).sum(dim=0)
        gi_padded = torch.fft.ifft2(combined_spectrum)
        gradients.append(gi_padded[offset:offset+t, offset:offset+t])
    return assemble_tiles(torch.stack(gradients, dim=0), n, t)


def rel_l2(actual: np.ndarray, expected: np.ndarray) -> float:
    a = np.asarray(actual, dtype=np.complex128 if np.iscomplexobj(actual) else np.float64)
    b = np.asarray(expected, dtype=a.dtype)
    return float(np.linalg.norm((a-b).ravel()) / max(float(np.linalg.norm(b.ravel())), 1e-30))


def scalar_float(x: torch.Tensor) -> float:
    return float(x.detach().cpu().item())


def run_worker(args: argparse.Namespace) -> None:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but is not available")
    if args.n % args.tile_size:
        raise ValueError("--n must be divisible by --tile-size")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    # Share the *exact same* initial tensor, independent of any target loading.
    initial_phase = 2*torch.pi*torch.rand(args.n, args.n, dtype=torch.float32, device=device)
    target = load_target_intensity(
        args.target, args.n, device, channel="red", normalization=None
    )
    prop = TiledShiftedAngularSpectrum(
        field_size=args.n, tile_size=args.tile_size,
        wavelength=args.wavelength, z=args.z, pitch=args.pitch,
        pad_factor=args.pad_factor, bandlimit=args.bandlimit,
    ).to(device)
    phi = torch.nn.Parameter(initial_phase.detach().clone())
    log_a = torch.nn.Parameter(torch.tensor(0., dtype=torch.float32, device=device))
    opt = torch.optim.Adam([phi, log_a], lr=args.lr)
    rows = []
    baseline_rss = psutil.Process().memory_info().rss
    # Start sampling after initialization: this metric is the runtime RSS peak.
    sampler = RssSampler(interval_seconds=0.002)
    sampler.start()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        init_field = torch.exp(log_a)*torch.exp(1j*phi)
        init_output = prop(init_field)
    np.save(args.output_dir / f"initial_forward_{args.method}.npy", init_output.detach().cpu().numpy())

    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        if args.method == "autograd":
            amplitude = torch.exp(log_a)
            field = amplitude*torch.exp(1j*phi)
            output = prop(field)
            loss = (output.abs().square()-target).square().mean()
        else:
            with torch.no_grad():
                amplitude = torch.exp(log_a)
                field = amplitude*torch.exp(1j*phi)
                output = prop(field)
                residual = output.abs().square()-target
                loss = residual.square().mean()
                output_grad = (4.0/(args.n*args.n))*residual*output
        if device.type == "cuda":
            torch.cuda.synchronize()
        fwd = time.perf_counter()-start

        start = time.perf_counter()
        if args.method == "autograd":
            loss.backward()
        else:
            with torch.no_grad():
                gin = discrete_adjoint(output_grad, prop)
                phi.grad = (field.conj()*gin).imag.contiguous()
                # dL/d(log(a)) = Re(sum(conj(U0)*dL/dU0))
                log_a.grad = (field.conj()*gin).real.sum().reshape_as(log_a)
        if device.type == "cuda":
            torch.cuda.synchronize()
        bwd = time.perf_counter()-start

        if step == 0:
            np.save(args.output_dir / f"first_phase_grad_{args.method}.npy", phi.grad.detach().cpu().numpy())
            np.save(args.output_dir / f"first_log_amplitude_grad_{args.method}.npy", np.array(scalar_float(log_a.grad)))
            np.save(args.output_dir / f"first_loss_{args.method}.npy", np.array(scalar_float(loss)))
        start = time.perf_counter()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        update = time.perf_counter()-start
        rows.append({
            "step": step, "loss": scalar_float(loss),
            "amplitude_after_step": scalar_float(torch.exp(log_a)),
            "forward_seconds": fwd, "backward_seconds": bwd,
            "adam_seconds": update, "total_seconds": fwd+bwd+update,
        })
        del field, output, loss
        if args.method == "manual":
            del gin, output_grad, residual
        print(f"{args.method} step={step} loss={rows[-1]['loss']:.8g}", flush=True)

    with torch.no_grad():
        final_field = torch.exp(log_a)*torch.exp(1j*phi)
        final_output = prop(final_field)
        final_intensity = final_output.abs().square()
        final_loss = (final_intensity-target).square().mean()
    sampler.stop()
    np.save(args.output_dir / f"final_phi_{args.method}.npy", phi.detach().cpu().numpy())
    np.save(args.output_dir / f"final_intensity_{args.method}.npy", final_intensity.cpu().numpy())
    with (args.output_dir / f"history_{args.method}.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "method": args.method, "initialization_rss_bytes": baseline_rss,
        "measured_baseline_rss_bytes": sampler.baseline_rss_bytes,
        "measured_peak_rss_bytes": sampler.peak_rss_bytes,
        "measured_additional_peak_rss_bytes": max(0, sampler.peak_rss_bytes-sampler.baseline_rss_bytes),
        "final_loss": scalar_float(final_loss),
        "final_amplitude": scalar_float(torch.exp(log_a)),
        "mean_forward_seconds": float(np.mean([r["forward_seconds"] for r in rows])),
        "mean_backward_seconds": float(np.mean([r["backward_seconds"] for r in rows])),
        "mean_adam_seconds": float(np.mean([r["adam_seconds"] for r in rows])),
        "mean_total_seconds": float(np.mean([r["total_seconds"] for r in rows])),
        "steps": args.steps,
        "note": "RSS sampled every 2 ms; may miss very brief peaks. Run excludes initialization and output saving.",
    }
    if device.type == "cuda":
        result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    (args.output_dir / f"metrics_{args.method}.json").write_text(json.dumps(result, indent=2))


def summarize(output_dir: Path) -> None:
    a = json.loads((output_dir/"metrics_autograd.json").read_text())
    b = json.loads((output_dir/"metrics_manual.json").read_text())
    comparisons = {}
    for key in ("initial_forward", "first_phase_grad", "first_log_amplitude_grad",
                "first_loss", "final_phi", "final_intensity"):
        x = np.load(output_dir/f"{key}_manual.npy")
        y = np.load(output_dir/f"{key}_autograd.npy")
        comparisons[key] = {"relative_l2": rel_l2(x, y), "max_abs": float(np.max(np.abs(x-y)))}
    ha = np.genfromtxt(output_dir/"history_autograd.csv", delimiter=",", names=True)
    hm = np.genfromtxt(output_dir/"history_manual.csv", delimiter=",", names=True)
    comparisons["loss_history_relative_l2"] = rel_l2(np.atleast_1d(hm["loss"]), np.atleast_1d(ha["loss"]))
    report = {"autograd": a, "manual": b, "numerical_comparison": comparisons}
    (output_dir/"comparison.json").write_text(json.dumps(report, indent=2))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, hist in (("Autograd",ha),("Manual adjoint",hm)):
        axes[0].plot(np.atleast_1d(hist["step"]), np.atleast_1d(hist["loss"]), label=name)
        axes[1].plot(np.atleast_1d(hist["step"]), np.atleast_1d(hist["amplitude_after_step"]), label=name)
    axes[0].set(yscale="log", xlabel="Iteration", ylabel="MSE", title="Loss")
    axes[1].set(xlabel="Iteration", ylabel="Amplitude", title="Global amplitude")
    for axis in axes: axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir/"comparison_history.png", dpi=170)
    plt.close(fig)
    print("\n=== Numerical differences (manual vs Autograd) ===")
    for k, v in comparisons.items(): print(k, v)
    print("\n=== Performance (separate processes) ===")
    for label, r in (("Autograd",a),("Manual",b)):
        print(f"{label}: forward={r['mean_forward_seconds']:.4f}s backward={r['mean_backward_seconds']:.4f}s "
              f"total={r['mean_total_seconds']:.4f}s peak_RSS={r['measured_peak_rss_bytes']/2**20:.2f}MiB "
              f"additional={r['measured_additional_peak_rss_bytes']/2**20:.2f}MiB")
    print("Saved:", output_dir)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("both","autograd","manual"), default="both")
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--tile-size", type=int, default=64)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--z", type=float, default=0.03)
    p.add_argument("--pitch", type=float, default=10e-6)
    p.add_argument("--wavelength", type=float, default=633e-9)
    p.add_argument("--pad-factor", type=int, default=2)
    p.add_argument("--bandlimit", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--target", type=Path, default=ROOT/"data"/"targets"/"pepper.tiff")
    p.add_argument("--output-dir", type=Path, default=ROOT/"outputs"/"compare_tiled_autograd_manual")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.steps < 1: p.error("--steps must be >= 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.worker:
        if args.method == "both": p.error("worker needs one method")
        run_worker(args)
        return
    common = ["--n",str(args.n),"--tile-size",str(args.tile_size),"--steps",str(args.steps),
              "--seed",str(args.seed),"--device",args.device,"--lr",str(args.lr),"--z",str(args.z),
              "--pitch",str(args.pitch),"--wavelength",str(args.wavelength),
              "--pad-factor",str(args.pad_factor),"--bandlimit" if args.bandlimit else "--no-bandlimit",
              "--target",str(args.target),"--output-dir",str(args.output_dir)]
    methods = ("autograd","manual") if args.method == "both" else (args.method,)
    for method in methods:
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"--worker","--method",method,*common],check=True)
    if args.method == "both": summarize(args.output_dir)


if __name__ == "__main__":
    main()
