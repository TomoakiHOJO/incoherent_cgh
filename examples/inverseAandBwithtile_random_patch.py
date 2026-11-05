"""Optimize a two-plane CGH using shared or independent patch origins."""

from __future__ import annotations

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

from examples.inverseAwithtile_random_patch import (
    evaluate_full_field,
    learning_rate_for_iteration,
    select_random_patch,
    write_history_csv,
)
from optics.experiment_utils import get_output_directory
from optics.image_metrics import (
    compute_image_metrics,
    compute_intensity_statistics,
    json_safe_number,
)
from optics.image_utils import (
    load_target_intensity,
    overlapping_patch_mse,
    prepare_intensity_for_display,
)
from optics.phase_utils import make_initial_phase, save_phase_hologram
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.tiled_shifted_asm_sequential import (
    SequentialTiledShiftedAngularSpectrum,
)


# User-editable settings, matching inverseAwithtile_random_patch.py.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N = 256
TILE_SIZE = 64
PATCH_SIZE = 64
PITCH = 10e-6
WAVELENGTH = 633e-9
Z_A = 0.03
Z_B = 0.05
PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "hard"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 1  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0
NYQUIST_AVERAGE = False
NUM_ITERS = 2000
LR = 0.02
USE_LEARNING_RATE_SCHEDULE = False
SEED = 42
INITIAL_PHASE = "zero"  # "random" or "zero"
FULL_EVAL_INTERVAL = 100
SHARED_PATCH_ORIGIN = True  # True: same position; False: sample each plane independently
TARGET_IMAGE_PATH_A = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
TARGET_IMAGE_PATH_B = PROJECT_ROOT / "data" / "targets" / "mandrill.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)
PATCH_SAMPLING_DESCRIPTION = "uniform independent integer top/left origins"
PLANE_LABELS = ("A", "B")


def configured_learning_rate(iteration: int) -> float:
    """Use the same fixed or scheduled learning rate as the one-plane run."""
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    if USE_LEARNING_RATE_SCHEDULE:
        return learning_rate_for_iteration(iteration)
    return LR


@torch.no_grad()
def evaluate_full_fields(
    phi: torch.Tensor,
    log_amplitude: torch.Tensor,
    targets: dict[str, torch.Tensor],
    propagations: dict[str, SequentialTiledShiftedAngularSpectrum],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Evaluate each complete plane with the existing one-plane routine."""
    intensities = {}
    losses = {}
    for label in PLANE_LABELS:
        intensities[label], losses[label] = evaluate_full_field(
            phi, log_amplitude, targets[label], propagations[label]
        )
    return intensities, losses


def full_history_row(
    iteration: int,
    losses: dict[str, torch.Tensor],
    amplitude: float,
) -> dict[str, int | float]:
    """Record both plane MSEs and their sum on the same scale as patch loss."""
    return {
        "iteration": iteration,
        "full_field_mse": sum(loss.item() for loss in losses.values()),
        **{f"full_field_mse_{label}": losses[label].item() for label in PLANE_LABELS},
        "amplitude": amplitude,
    }


def optimize(
    targets: dict[str, torch.Tensor],
    patch_propagations: dict[str, ShiftedASMPatchPropagator],
    full_propagations: dict[str, SequentialTiledShiftedAngularSpectrum],
    *,
    patch_sampler: Callable[[int, int, random.Random], tuple[int, int]] | None = None,
    allow_partial: bool = False,
) -> tuple[
    torch.nn.Parameter,
    torch.nn.Parameter,
    list[dict[str, int | float]],
    list[dict[str, int | float]],
    dict[str, torch.Tensor],
    dict[str, torch.Tensor],
]:
    """Minimize loss_A + loss_B for a common SLM phase and scalar amplitude."""
    if NUM_ITERS <= 0:
        raise ValueError("NUM_ITERS must be positive")
    if FULL_EVAL_INTERVAL <= 0:
        raise ValueError("FULL_EVAL_INTERVAL must be positive")
    sampler = select_random_patch if patch_sampler is None else patch_sampler
    phi = torch.nn.Parameter(
        make_initial_phase(N, DEVICE, INITIAL_PHASE, seed=SEED)
    )
    log_amplitude = torch.nn.Parameter(
        torch.tensor(0.0, dtype=torch.float32, device=DEVICE)
    )
    optimizer = torch.optim.Adam([phi, log_amplitude], lr=LR)
    patch_generator = random.Random(SEED)
    patch_history: list[dict[str, int | float]] = []
    full_history: list[dict[str, int | float]] = []

    _, initial_losses = evaluate_full_fields(
        phi, log_amplitude, targets, full_propagations
    )
    initial_row = full_history_row(-1, initial_losses, torch.exp(log_amplitude).item())
    full_history.append(initial_row)
    print(f"initial full-field loss = {initial_row['full_field_mse']:.6f}")

    final_intensities = None
    final_losses = None
    for step in range(NUM_ITERS):
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = configured_learning_rate(step)
        origin_a = sampler(N, PATCH_SIZE, patch_generator)
        origins = {
            "A": origin_a,
            "B": origin_a if SHARED_PATCH_ORIGIN else sampler(N, PATCH_SIZE, patch_generator),
        }
        optimizer.zero_grad(set_to_none=True)
        input_field = torch.exp(log_amplitude) * torch.exp(1j * phi)
        patch_losses = {}
        for label in PLANE_LABELS:
            top, left = origins[label]
            output_patch = patch_propagations[label](input_field, top, left)
            intensity_patch = output_patch.abs().square()
            if allow_partial:
                patch_losses[label] = overlapping_patch_mse(
                    intensity_patch, targets[label], top, left
                )
            else:
                target_patch = targets[label][
                    top:top + PATCH_SIZE, left:left + PATCH_SIZE
                ]
                patch_losses[label] = (intensity_patch - target_patch).square().mean()
        loss = patch_losses["A"] + patch_losses["B"]
        loss.backward()
        optimizer.step()

        current_amplitude = torch.exp(log_amplitude).item()
        patch_history.append({
            "iteration": step,
            # Retain the original columns as aliases for plane A.
            "patch_top": origins["A"][0],
            "patch_left": origins["A"][1],
            "patch_top_A": origins["A"][0],
            "patch_left_A": origins["A"][1],
            "patch_top_B": origins["B"][0],
            "patch_left_B": origins["B"][1],
            "patch_loss": loss.item(),
            **{f"patch_loss_{label}": patch_losses[label].item() for label in PLANE_LABELS},
            "amplitude": current_amplitude,
        })
        should_evaluate = (
            (step + 1) % FULL_EVAL_INTERVAL == 0 or step == NUM_ITERS - 1
        )
        if should_evaluate:
            final_intensities, final_losses = evaluate_full_fields(
                phi, log_amplitude, targets, full_propagations
            )
            row = full_history_row(step, final_losses, current_amplitude)
            full_history.append(row)
            print(
                f"step {step:4d}, patch loss = {loss.item():.6f}, "
                f"full loss = {row['full_field_mse']:.6f}, "
                f"full A = {row['full_field_mse_A']:.6f}, "
                f"full B = {row['full_field_mse_B']:.6f}, "
                f"amplitude = {current_amplitude:.6f}"
            )
        elif step % 100 == 0:
            print(
                f"step {step:4d}, patch loss = {loss.item():.6f}, "
                f"patch A = {patch_losses['A'].item():.6f}, "
                f"patch B = {patch_losses['B'].item():.6f}, "
                f"amplitude = {current_amplitude:.6f}"
            )

    if final_intensities is None or final_losses is None:
        raise AssertionError("final full-field evaluation was not performed")
    return phi, log_amplitude, patch_history, full_history, final_intensities, final_losses


def save_results(
    phi: torch.Tensor,
    log_amplitude: torch.Tensor,
    targets: dict[str, torch.Tensor],
    intensities: dict[str, torch.Tensor],
    losses: dict[str, torch.Tensor],
    patch_history: list[dict[str, int | float]],
    full_history: list[dict[str, int | float]],
    *,
    extra_run_config: dict | None = None,
) -> None:
    """Save the shared hologram and amplitude, plus results for both planes."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    amplitude = torch.exp(log_amplitude).item()
    target_paths = {"A": TARGET_IMAGE_PATH_A, "B": TARGET_IMAGE_PATH_B}
    distances = {"A": Z_A, "B": Z_B}
    save_phase_hologram(
        phi, OUTPUT_DIR / "phase_hologram.npy",
        OUTPUT_DIR / "phase_hologram_preview.png",
    )
    np.save(OUTPUT_DIR / "optimized_amplitude.npy", np.array(amplitude))
    write_history_csv(
        OUTPUT_DIR / "patch_history.csv",
        ["iteration", "patch_top", "patch_left",
         "patch_top_A", "patch_left_A", "patch_top_B", "patch_left_B", "patch_loss",
         "patch_loss_A", "patch_loss_B", "amplitude"],
        patch_history,
    )
    write_history_csv(
        OUTPUT_DIR / "full_evaluation_history.csv",
        ["iteration", "full_field_mse", "full_field_mse_A", "full_field_mse_B", "amplitude"],
        full_history,
    )
    total_loss = sum(loss.item() for loss in losses.values())
    quality_results = {
        "data_range": 1.0,
        "final_full_field_mse": json_safe_number(total_loss),
        "planes": {},
    }
    print("\n=== Reconstruction Quality ===")
    print(f"Final amplitude: {amplitude:.6f}")
    print(f"Final full-field loss (A + B): {total_loss:.6f}")
    figure, axes = plt.subplots(1, 4, figsize=(16, 4))
    for index, label in enumerate(PLANE_LABELS):
        target_np = targets[label].detach().cpu().numpy()
        recon_np = intensities[label].detach().cpu().numpy()
        reconstructed_path = OUTPUT_DIR / f"reconstructed_{label}.npy"
        np.save(reconstructed_path, recon_np)
        metrics = compute_image_metrics(target_np, recon_np, data_range=1.0)
        quality_results["planes"][label] = {
            "target_path": str(target_paths[label]),
            "distance_metres": distances[label],
            "reconstructed_path": str(reconstructed_path),
            "final_full_field_mse": json_safe_number(losses[label].item()),
            "target_statistics": compute_intensity_statistics(target_np),
            "reconstructed_statistics": compute_intensity_statistics(recon_np),
            "metrics": {name: json_safe_number(value) for name, value in metrics.items()},
        }
        print(f"\n[Plane {label}, z={distances[label]:g} m]")
        print(f"MSE  : {metrics['mse']:.8g}")
        print(f"PSNR : {metrics['psnr']:.8g} dB")
        print(f"SSIM : {metrics['ssim']:.8g}")
        for axis, array, title in (
            (axes[2 * index], target_np, f"Target {label}"),
            (axes[2 * index + 1], recon_np, f"Reconstructed {label}"),
        ):
            axis.imshow(
                prepare_intensity_for_display(array, mode="clip"),
                cmap="gray", vmin=0, vmax=1,
            )
            axis.set_title(title)
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "inverse_result.png", dpi=150)
    plt.close(figure)
    with (OUTPUT_DIR / "quality_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(quality_results, file, indent=2, ensure_ascii=False, allow_nan=False)

    run_config = {
        "device": DEVICE,
        "n": N,
        "tile_size": TILE_SIZE,
        "patch_size": PATCH_SIZE,
        "pitch_metres": PITCH,
        "wavelength_metres": WAVELENGTH,
        "planes": {
            label: {"distance_metres": distances[label], "target_image_path": str(target_paths[label])}
            for label in PLANE_LABELS
        },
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
            "0-499": 0.05, "500-999": 0.02, "1000-1499": 0.01, "1500+": 0.005,
        } if USE_LEARNING_RATE_SCHEDULE else None,
        "seed": SEED,
        "initial_phase": INITIAL_PHASE,
        "full_evaluation_interval": FULL_EVAL_INTERVAL,
        "patch_sampling": PATCH_SAMPLING_DESCRIPTION,
        "shared_patch_origin_between_planes": SHARED_PATCH_ORIGIN,
        "plane_loss_reduction": "sum",
        "initial_full_evaluation_iteration": -1,
    }
    if extra_run_config is not None:
        run_config.update(extra_run_config)
    with (OUTPUT_DIR / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(run_config, file, indent=2, ensure_ascii=False)

    patch_iterations = [row["iteration"] for row in patch_history]
    full_iterations = [row["iteration"] for row in full_history]
    history_figure, history_axes = plt.subplots(1, 2, figsize=(11, 4))
    history_axes[0].plot(
        patch_iterations, [row["patch_loss"] for row in patch_history],
        color="tab:blue", alpha=0.35, linewidth=1, label="Patch A + B",
    )
    for key, label in (
        ("full_field_mse", "Full A + B"),
        ("full_field_mse_A", "Full A"),
        ("full_field_mse_B", "Full B"),
    ):
        history_axes[0].plot(
            full_iterations, [row[key] for row in full_history],
            marker="o", label=label,
        )
    history_axes[0].set_xlabel("Iteration")
    history_axes[0].set_ylabel("MSE loss")
    history_axes[0].set_title("Patch and full-field losses")
    history_axes[0].set_yscale("log")
    history_axes[0].legend()
    history_axes[1].plot(patch_iterations, [row["amplitude"] for row in patch_history])
    history_axes[1].set_xlabel("Iteration")
    history_axes[1].set_ylabel("Amplitude")
    history_axes[1].set_title("Optimized amplitude")
    history_figure.tight_layout()
    history_figure.savefig(OUTPUT_DIR / "optimization_history.png", dpi=150)
    plt.close(history_figure)


def main(
    *,
    patch_sampler: Callable[[int, int, random.Random], tuple[int, int]] | None = None,
    allow_partial: bool = False,
    extra_run_config: dict | None = None,
) -> None:
    """Build two propagation distances and run the shared patch workflow."""
    if N % TILE_SIZE != 0:
        raise ValueError("TILE_SIZE must divide N")
    if PATCH_SIZE != TILE_SIZE:
        raise ValueError("only PATCH_SIZE == TILE_SIZE is supported")
    targets = {
        label: load_target_intensity(path, N, DEVICE, channel="red", normalization=None)
        for label, path in (("A", TARGET_IMAGE_PATH_A), ("B", TARGET_IMAGE_PATH_B))
    }
    patch_propagations = {}
    full_propagations = {}
    for label, distance in (("A", Z_A), ("B", Z_B)):
        options = dict(
            field_size=N, tile_size=TILE_SIZE, wavelength=WAVELENGTH,
            z=distance, pitch=PITCH, pad_factor=PAD_FACTOR,
            bandlimit=BANDLIMIT, mask_type=MASK_TYPE,
            boundary_weight=BOUNDARY_WEIGHT, mask_delta_pixels=MASK_DELTA_PIXELS,
            nyquist_average=NYQUIST_AVERAGE,
        )
        patch_propagations[label] = ShiftedASMPatchPropagator(
            patch_size=PATCH_SIZE, allow_partial=allow_partial, **options
        ).to(DEVICE)
        full_propagations[label] = SequentialTiledShiftedAngularSpectrum(**options).to(DEVICE)
    results = optimize(
        targets, patch_propagations, full_propagations,
        patch_sampler=patch_sampler, allow_partial=allow_partial,
    )
    save_results(
        results[0], results[1], targets, results[4], results[5], results[2], results[3],
        extra_run_config=extra_run_config,
    )
    print(f"Saved results to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
