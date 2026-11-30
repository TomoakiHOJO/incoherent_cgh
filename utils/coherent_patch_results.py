"""Save the established single- and two-screen patch optimization artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from optics.coherent_inverse import PLANE_LABELS
from optics.image_metrics import compute_image_metrics, compute_intensity_statistics, json_safe_number
from optics.image_utils import prepare_intensity_for_display
from optics.phase_utils import save_phase_hologram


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


def save_single_patch_results(
    settings,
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
    settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    final_amplitude = torch.exp(log_amplitude).detach()
    target_np = target_intensity.detach().cpu().numpy()
    recon_np = reconstructed_intensity.detach().cpu().numpy()

    save_phase_hologram(
        phi,
        settings.OUTPUT_DIR / "phase_hologram.npy",
        settings.OUTPUT_DIR / "phase_hologram_preview.png",
    )
    np.save(settings.OUTPUT_DIR / "reconstructed_A.npy", recon_np)
    np.save(
        settings.OUTPUT_DIR / "optimized_amplitude.npy",
        np.array(final_amplitude.item()),
    )
    write_history_csv(
        settings.OUTPUT_DIR / "patch_history.csv",
        ["iteration", "patch_top", "patch_left", "patch_loss", "amplitude"],
        patch_history,
    )
    write_history_csv(
        settings.OUTPUT_DIR / "full_evaluation_history.csv",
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
                "target_path": str(settings.TARGET_IMAGE_PATH),
                "reconstructed_path": str(
                    settings.OUTPUT_DIR / "reconstructed_A.npy"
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
    with (settings.OUTPUT_DIR / "quality_metrics.json").open(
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
        "device": settings.DEVICE,
        "n": settings.N,
        "tile_size": settings.TILE_SIZE,
        "patch_size": settings.PATCH_SIZE,
        "pitch_metres": settings.PITCH,
        "wavelength_metres": settings.WAVELENGTH,
        "distance_metres": settings.Z,
        "pad_factor": settings.PAD_FACTOR,
        "bandlimit": settings.BANDLIMIT,
        "mask_type": settings.MASK_TYPE,
        "boundary_weight": settings.BOUNDARY_WEIGHT,
        "mask_delta_pixels": settings.MASK_DELTA_PIXELS,
        "nyquist_average": settings.NYQUIST_AVERAGE,
        "num_iters": settings.NUM_ITERS,
        "learning_rate": settings.LR,
        "use_learning_rate_schedule": settings.USE_LEARNING_RATE_SCHEDULE,
        "learning_rate_schedule": {
            "name": "cosine",
            "start": settings.LR,
            "end": 0.0 if settings.NUM_ITERS > 1 else settings.LR,
            "decay_iterations": settings.NUM_ITERS,
        } if settings.USE_LEARNING_RATE_SCHEDULE else None,
        "seed": settings.SEED,
        "initial_phase": settings.INITIAL_PHASE,
        "full_evaluation_interval": settings.FULL_EVAL_INTERVAL,
        "target_image_path": str(settings.TARGET_IMAGE_PATH),
        "patch_sampling": settings.PATCH_SAMPLING_DESCRIPTION,
        "initial_full_evaluation_iteration": -1,
    }
    if extra_run_config is not None:
        run_config.update(extra_run_config)
    with (settings.OUTPUT_DIR / "run_config.json").open(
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
    figure.savefig(settings.OUTPUT_DIR / "inverse_result.png", dpi=150)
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
        settings.OUTPUT_DIR / "optimization_history.png", dpi=150
    )
    plt.close(history_figure)


def save_two_plane_patch_results(
    settings,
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
    settings.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    amplitude = torch.exp(log_amplitude).item()
    target_paths = {"A": settings.TARGET_IMAGE_PATH_A, "B": settings.TARGET_IMAGE_PATH_B}
    distances = {"A": settings.Z_A, "B": settings.Z_B}
    save_phase_hologram(
        phi, settings.OUTPUT_DIR / "phase_hologram.npy",
        settings.OUTPUT_DIR / "phase_hologram_preview.png",
    )
    np.save(settings.OUTPUT_DIR / "optimized_amplitude.npy", np.array(amplitude))
    write_history_csv(
        settings.OUTPUT_DIR / "patch_history.csv",
        ["iteration", "patch_top", "patch_left",
         "patch_top_A", "patch_left_A", "patch_top_B", "patch_left_B", "patch_loss",
         "patch_loss_A", "patch_loss_B", "amplitude"],
        patch_history,
    )
    write_history_csv(
        settings.OUTPUT_DIR / "full_evaluation_history.csv",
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
        reconstructed_path = settings.OUTPUT_DIR / f"reconstructed_{label}.npy"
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
    figure.savefig(settings.OUTPUT_DIR / "inverse_result.png", dpi=150)
    plt.close(figure)
    with (settings.OUTPUT_DIR / "quality_metrics.json").open("w", encoding="utf-8") as file:
        json.dump(quality_results, file, indent=2, ensure_ascii=False, allow_nan=False)

    run_config = {
        "device": settings.DEVICE,
        "n": settings.N,
        "tile_size": settings.TILE_SIZE,
        "patch_size": settings.PATCH_SIZE,
        "pitch_metres": settings.PITCH,
        "wavelength_metres": settings.WAVELENGTH,
        "planes": {
            label: {"distance_metres": distances[label], "target_image_path": str(target_paths[label])}
            for label in PLANE_LABELS
        },
        "pad_factor": settings.PAD_FACTOR,
        "bandlimit": settings.BANDLIMIT,
        "mask_type": settings.MASK_TYPE,
        "boundary_weight": settings.BOUNDARY_WEIGHT,
        "mask_delta_pixels": settings.MASK_DELTA_PIXELS,
        "nyquist_average": settings.NYQUIST_AVERAGE,
        "num_iters": settings.NUM_ITERS,
        "learning_rate": settings.LR,
        "use_learning_rate_schedule": settings.USE_LEARNING_RATE_SCHEDULE,
        "learning_rate_schedule": {
            "name": "cosine",
            "start": settings.LR,
            "end": 0.0 if settings.NUM_ITERS > 1 else settings.LR,
            "decay_iterations": settings.NUM_ITERS,
        } if settings.USE_LEARNING_RATE_SCHEDULE else None,
        "seed": settings.SEED,
        "initial_phase": settings.INITIAL_PHASE,
        "full_evaluation_interval": settings.FULL_EVAL_INTERVAL,
        "patch_sampling": settings.PATCH_SAMPLING_DESCRIPTION,
        "shared_patch_origin_between_planes": settings.SHARED_PATCH_ORIGIN,
        "plane_loss_reduction": "sum",
        "initial_full_evaluation_iteration": -1,
    }
    if extra_run_config is not None:
        run_config.update(extra_run_config)
    with (settings.OUTPUT_DIR / "run_config.json").open("w", encoding="utf-8") as file:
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
    history_figure.savefig(settings.OUTPUT_DIR / "optimization_history.png", dpi=150)
    plt.close(history_figure)
