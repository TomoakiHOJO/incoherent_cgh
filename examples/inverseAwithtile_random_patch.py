"""Optimize a CGH from one randomly positioned output patch per step."""

from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import coherent_adam_uses_fused, get_output_directory
from optics.image_metrics import (
    compute_image_metrics,
    compute_intensity_statistics,
    json_safe_number,
)
from optics.image_utils import (
    load_target_intensity,
    mean_squared_error,
    overlapping_patch_mse,
    prepare_intensity_for_display,
)
from optics.phase_utils import make_initial_phase, save_phase_hologram
from optics._tile_adjoint_fft import TileAdjointFFT
from optics.shifted_asm import ShiftedASMBaseTransfer
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_recompute import RecomputedPatchMSE
from optics.tiled_shifted_asm_sequential import (
    SequentialTiledShiftedAngularSpectrum,
)


# User-editable experiment settings for VS Code Code Runner.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 256
TILE_SIZE = 64
PATCH_SIZE = 64

PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.03

PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "hard"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 1  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = False  # opt in to averaging +/- Nyquist endpoints

NUM_ITERS = 2000
LR = 0.02
USE_LEARNING_RATE_SCHEDULE = False
SEED = 42
INITIAL_PHASE = "zero"  # "random" or "zero"
FULL_EVAL_INTERVAL = 100

TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)
PATCH_SAMPLING_DESCRIPTION = (
    "uniform independent integer top/left origins"
)


def learning_rate_for_iteration(iteration: int) -> float:
    """Return the piecewise-constant learning rate for one iteration."""
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    if iteration < 500:
        return 0.05
    if iteration < 1000:
        return 0.02
    if iteration < 1500:
        return 0.01
    return 0.005


def configured_learning_rate(iteration: int) -> float:
    """Select the scheduled or fixed learning rate for this experiment."""
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    if USE_LEARNING_RATE_SCHEDULE:
        return learning_rate_for_iteration(iteration)
    return LR


def select_random_patch(
    field_size: int,
    patch_size: int,
    generator: random.Random,
) -> tuple[int, int]:
    """Uniformly sample a valid patch origin independently on both axes."""
    if patch_size <= 0 or patch_size > field_size:
        raise ValueError("patch_size must be in [1, field_size]")
    maximum = field_size - patch_size
    return generator.randint(0, maximum), generator.randint(0, maximum)


@torch.no_grad()
def evaluate_full_field(
    phi: torch.Tensor,
    log_amplitude: torch.Tensor,
    target_intensity: torch.Tensor,
    propagation: SequentialTiledShiftedAngularSpectrum,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct the complete output and return its MSE without a graph."""
    amplitude = torch.exp(log_amplitude)
    input_field = amplitude * torch.exp(1j * phi)
    output_field = propagation(input_field)
    intensity = output_field.abs().square()
    loss = mean_squared_error(target_intensity, intensity)
    return intensity, loss


GRADIENT_MODES = ("direct", "recompute", "recompute-base-cache", "memory", "speed")


def optimize(
    target_intensity: torch.Tensor,
    patch_propagation: ShiftedASMPatchPropagator,
    full_propagation: SequentialTiledShiftedAngularSpectrum,
    *,
    patch_sampler: Callable[[int, int, random.Random], tuple[int, int]] | None = None,
    allow_partial: bool = False,
    gradient_mode: str = "direct",
) -> tuple[
    torch.nn.Parameter,
    torch.nn.Parameter,
    list[dict[str, int | float]],
    list[dict[str, int | float]],
    torch.Tensor,
    torch.Tensor,
]:
    """Run stochastic patch-MSE optimization and periodic full evaluation."""
    if NUM_ITERS <= 0:
        raise ValueError("NUM_ITERS must be positive")
    if FULL_EVAL_INTERVAL <= 0:
        raise ValueError("FULL_EVAL_INTERVAL must be positive")
    if gradient_mode not in GRADIENT_MODES:
        raise ValueError(f"gradient_mode must be one of {GRADIENT_MODES}")
    recompute = None
    speed_transfer = None
    if gradient_mode in ("memory", "speed") and not patch_propagation.bandlimit:
        raise ValueError("memory and speed modes require band limiting")
    if gradient_mode == "speed":
        speed_transfer = ShiftedASMBaseTransfer(mask_dtype=torch.float32, phase_dtype=torch.float32)
    elif gradient_mode != "direct":
        recompute = RecomputedPatchMSE(
            patch_propagation,
            cache_base_transfer=gradient_mode in ("recompute-base-cache", "memory"),
            memory_priority=gradient_mode == "memory",
        )
    sampler = select_random_patch if patch_sampler is None else patch_sampler

    phi = torch.nn.Parameter(
        make_initial_phase(N, DEVICE, INITIAL_PHASE, seed=SEED)
    )
    log_amplitude = torch.nn.Parameter(
        torch.tensor(0.0, dtype=torch.float32, device=DEVICE)
    )
    adam_fused = coherent_adam_uses_fused(gradient_mode, DEVICE)
    optimizer = torch.optim.Adam([phi, log_amplitude], lr=LR, fused=adam_fused or None)
    patch_generator = random.Random(SEED)
    patch_history: list[dict[str, int | float]] = []
    full_history: list[dict[str, int | float]] = []

    _, initial_full_loss = evaluate_full_field(
        phi, log_amplitude, target_intensity, full_propagation
    )
    full_history.append(
        {
            "iteration": -1,
            "full_field_mse": initial_full_loss.item(),
            "amplitude": torch.exp(log_amplitude).item(),
        }
    )
    print(f"initial full-field loss = {initial_full_loss.item():.6f}")

    final_intensity: torch.Tensor | None = None
    final_full_loss: torch.Tensor | None = None
    for step in range(NUM_ITERS):
        learning_rate = configured_learning_rate(step)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        top, left = sampler(N, PATCH_SIZE, patch_generator)
        optimizer.zero_grad(set_to_none=True)

        if recompute is not None:
            loss = recompute.loss_backward(phi, log_amplitude, target_intensity, (top, left))
        else:
            amplitude = torch.exp(log_amplitude)
            input_field = amplitude * torch.exp(1j * phi)
            if speed_transfer is None:
                output_patch = patch_propagation(input_field, top, left)
            else:
                output_patch = patch_propagation(input_field, top, left, base_transfer=speed_transfer)
            intensity_patch = output_patch.abs().square()
            if allow_partial or speed_transfer is not None:
                loss = overlapping_patch_mse(intensity_patch, target_intensity, top, left)
            else:
                target_patch = target_intensity[
                    top:top + PATCH_SIZE,
                    left:left + PATCH_SIZE,
                ]
                loss = (intensity_patch - target_patch).square().mean()

            loss.backward()
        optimizer.step()

        current_amplitude = torch.exp(log_amplitude).item()
        patch_history.append(
            {
                "iteration": step,
                "patch_top": top,
                "patch_left": left,
                "patch_loss": loss.item(),
                "amplitude": current_amplitude,
            }
        )

        should_evaluate = (
            (step + 1) % FULL_EVAL_INTERVAL == 0
            or step == NUM_ITERS - 1
        )
        if should_evaluate:
            final_intensity, final_full_loss = evaluate_full_field(
                phi,
                log_amplitude,
                target_intensity,
                full_propagation,
            )
            full_history.append(
                {
                    "iteration": step,
                    "full_field_mse": final_full_loss.item(),
                    "amplitude": current_amplitude,
                }
            )
            print(
                f"step {step:4d}, patch loss = {loss.item():.6f}, "
                f"full loss = {final_full_loss.item():.6f}, "
                f"amplitude = {current_amplitude:.6f}"
            )
        elif step % 100 == 0:
            print(
                f"step {step:4d}, patch loss = {loss.item():.6f}, "
                f"amplitude = {current_amplitude:.6f}"
            )

    if final_intensity is None or final_full_loss is None:
        raise AssertionError("final full-field evaluation was not performed")
    return (
        phi,
        log_amplitude,
        patch_history,
        full_history,
        final_intensity,
        final_full_loss,
    )


def write_history_csv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, int | float]],
) -> None:
    """Write one optimization history with a stable column order."""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_results(
    phi: torch.Tensor,
    log_amplitude: torch.Tensor,
    target_intensity: torch.Tensor,
    reconstructed_intensity: torch.Tensor,
    final_loss: torch.Tensor,
    patch_history: list[dict[str, int | float]],
    full_history: list[dict[str, int | float]],
    *,
    extra_run_config: dict | None = None,
) -> None:
    """Save arrays, histories, metrics, configuration, and visualizations."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_amplitude = torch.exp(log_amplitude).detach()
    target_np = target_intensity.detach().cpu().numpy()
    recon_np = reconstructed_intensity.detach().cpu().numpy()

    save_phase_hologram(
        phi,
        OUTPUT_DIR / "phase_hologram.npy",
        OUTPUT_DIR / "phase_hologram_preview.png",
    )
    np.save(OUTPUT_DIR / "reconstructed_A.npy", recon_np)
    np.save(
        OUTPUT_DIR / "optimized_amplitude.npy",
        np.array(final_amplitude.item()),
    )
    write_history_csv(
        OUTPUT_DIR / "patch_history.csv",
        ["iteration", "patch_top", "patch_left", "patch_loss", "amplitude"],
        patch_history,
    )
    write_history_csv(
        OUTPUT_DIR / "full_evaluation_history.csv",
        ["iteration", "full_field_mse", "amplitude"],
        full_history,
    )

    target_stats = compute_intensity_statistics(target_np)
    reconstructed_stats = compute_intensity_statistics(recon_np)
    metrics = compute_image_metrics(target_np, recon_np, data_range=1.0)
    quality_results = {
        "data_range": 1.0,
        "final_full_field_mse": json_safe_number(final_loss.item()),
        "planes": {
            "A": {
                "target_path": str(TARGET_IMAGE_PATH),
                "reconstructed_path": str(
                    OUTPUT_DIR / "reconstructed_A.npy"
                ),
                "target_statistics": target_stats,
                "reconstructed_statistics": reconstructed_stats,
                "metrics": {
                    name: json_safe_number(value)
                    for name, value in metrics.items()
                },
            }
        },
    }
    with (OUTPUT_DIR / "quality_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            quality_results,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    run_config = {
        "device": DEVICE,
        "n": N,
        "tile_size": TILE_SIZE,
        "patch_size": PATCH_SIZE,
        "pitch_metres": PITCH,
        "wavelength_metres": WAVELENGTH,
        "distance_metres": Z,
        "pad_factor": PAD_FACTOR,
        "bandlimit": BANDLIMIT,
        "mask_type": MASK_TYPE,
        "boundary_weight": BOUNDARY_WEIGHT,
        "mask_delta_pixels": MASK_DELTA_PIXELS,
        "nyquist_average": NYQUIST_AVERAGE,
        "num_iters": NUM_ITERS,
        "learning_rate": LR,
        "use_learning_rate_schedule": USE_LEARNING_RATE_SCHEDULE,
        "learning_rate_schedule": {
            "0-499": 0.05,
            "500-999": 0.02,
            "1000-1499": 0.01,
            "1500+": 0.005,
        } if USE_LEARNING_RATE_SCHEDULE else None,
        "seed": SEED,
        "initial_phase": INITIAL_PHASE,
        "full_evaluation_interval": FULL_EVAL_INTERVAL,
        "target_image_path": str(TARGET_IMAGE_PATH),
        "patch_sampling": PATCH_SAMPLING_DESCRIPTION,
        "initial_full_evaluation_iteration": -1,
    }
    if extra_run_config is not None:
        run_config.update(extra_run_config)
    with (OUTPUT_DIR / "run_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(run_config, file, indent=2, ensure_ascii=False)

    print("\n=== Reconstruction Quality ===")
    print(f"Final amplitude: {final_amplitude.item():.6f}")
    print(f"Final full-field loss: {final_loss.item():.6f}")
    print(f"MSE  : {metrics['mse']:.8g}")
    psnr = "inf" if np.isinf(metrics["psnr"]) else f"{metrics['psnr']:.8g}"
    print(f"PSNR : {psnr} dB")
    print(f"SSIM : {metrics['ssim']:.8g}")

    target_display = prepare_intensity_for_display(target_np, mode="clip")
    recon_display = prepare_intensity_for_display(recon_np, mode="clip")
    figure, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(target_display, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Target A")
    axes[1].imshow(recon_display, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Reconstructed A")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "inverse_result.png", dpi=150)
    plt.close(figure)

    patch_iterations = [row["iteration"] for row in patch_history]
    patch_losses = [row["patch_loss"] for row in patch_history]
    full_iterations = [row["iteration"] for row in full_history]
    full_losses = [row["full_field_mse"] for row in full_history]
    amplitudes = [row["amplitude"] for row in patch_history]
    history_figure, history_axes = plt.subplots(1, 2, figsize=(11, 4))
    history_axes[0].plot(
        patch_iterations,
        patch_losses,
        color="tab:blue",
        alpha=0.35,
        linewidth=1,
        label="Patch loss",
    )
    history_axes[0].plot(
        full_iterations,
        full_losses,
        color="tab:orange",
        marker="o",
        linewidth=2,
        label="Full-field loss",
    )
    history_axes[0].set_xlabel("Iteration")
    history_axes[0].set_ylabel("MSE loss")
    history_axes[0].set_title("Patch and full-field losses")
    history_axes[0].set_yscale("log")
    history_axes[0].legend()
    history_axes[1].plot(patch_iterations, amplitudes)
    history_axes[1].set_xlabel("Iteration")
    history_axes[1].set_ylabel("Amplitude")
    history_axes[1].set_title("Optimized amplitude")
    history_figure.tight_layout()
    history_figure.savefig(
        OUTPUT_DIR / "optimization_history.png", dpi=150
    )
    plt.close(history_figure)


def main(
    *,
    patch_sampler: Callable[[int, int, random.Random], tuple[int, int]] | None = None,
    allow_partial: bool = False,
    extra_run_config: dict | None = None,
    gradient_mode: str = "direct",
) -> None:
    """Create propagators, run stochastic optimization, and save results."""
    if N % TILE_SIZE != 0:
        raise ValueError("TILE_SIZE must divide N")
    if PATCH_SIZE != TILE_SIZE:
        raise ValueError("only PATCH_SIZE == TILE_SIZE is supported")
    target_intensity = load_target_intensity(
        TARGET_IMAGE_PATH,
        N,
        DEVICE,
        channel="red",
        normalization=None,
    )
    patch_propagation = ShiftedASMPatchPropagator(
        field_size=N,
        tile_size=TILE_SIZE,
        patch_size=PATCH_SIZE,
        wavelength=WAVELENGTH,
        z=Z,
        pitch=PITCH,
        pad_factor=PAD_FACTOR,
        bandlimit=BANDLIMIT,
        mask_type=MASK_TYPE,
        boundary_weight=BOUNDARY_WEIGHT,
        mask_delta_pixels=MASK_DELTA_PIXELS,
        nyquist_average=NYQUIST_AVERAGE,
        allow_partial=allow_partial,
    ).to(DEVICE)
    full_propagation = SequentialTiledShiftedAngularSpectrum(
        field_size=N,
        tile_size=TILE_SIZE,
        wavelength=WAVELENGTH,
        z=Z,
        pitch=PITCH,
        pad_factor=PAD_FACTOR,
        bandlimit=BANDLIMIT,
        mask_type=MASK_TYPE,
        boundary_weight=BOUNDARY_WEIGHT,
        mask_delta_pixels=MASK_DELTA_PIXELS,
        nyquist_average=NYQUIST_AVERAGE,
    ).to(DEVICE)

    results = optimize(
        target_intensity,
        patch_propagation,
        full_propagation,
        patch_sampler=patch_sampler,
        allow_partial=allow_partial,
        gradient_mode=gradient_mode,
    )
    save_results(
        results[0],
        results[1],
        target_intensity,
        results[4],
        results[5],
        results[2],
        results[3],
        extra_run_config={
            **(extra_run_config or {}),
            "gradient_mode": gradient_mode,
            "adam_fused": coherent_adam_uses_fused(gradient_mode, DEVICE),
            "transfer_phase_dtype": "float32" if gradient_mode in ("memory", "speed") else "float64",
            "patch_mask_calculation_dtype": "float32" if gradient_mode in ("memory", "speed") else "float64",
            "adjoint_fft_backend": TileAdjointFFT.backend(DEVICE) if gradient_mode == "memory" else None,
        },
    )
    print(f"Saved results to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
