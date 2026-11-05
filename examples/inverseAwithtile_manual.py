"""Optimize one CGH with RAM-resident tiled Shifted ASM and its adjoint."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.image_metrics import (
    compute_image_metrics,
    compute_intensity_statistics,
    json_safe_number,
)
from optics.image_utils import (
    load_target_intensity,
    prepare_intensity_for_display,
)
from optics.phase_utils import save_phase_hologram
from optics.tiled_inverse_ram import (
    TiledInverseRamConfig,
    backward_pass,
    forward_pass,
    loss_and_output_gradient,
)


# User-editable experiment settings for VS Code Code Runner.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

N = 256
TILE_SIZE = 64

PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.03

PAD_FACTOR = 2
BANDLIMIT = True
MASK_TYPE = "hard"  # "hard", "soft", or "inward"
BOUNDARY_WEIGHT = 0.5  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = False  # opt in to averaging +/- Nyquist endpoints

NUM_ITERS = 2000
LR = 0.05

TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)


def optimize(
    target_intensity: torch.Tensor,
    config: TiledInverseRamConfig,
) -> tuple[
    torch.nn.Parameter,
    torch.nn.Parameter,
    list[float],
    list[float],
]:
    """Run Forward, explicit-adjoint Backward, and Adam in that order."""
    phi = torch.nn.Parameter(
        2 * torch.pi * torch.rand(
            (config.n, config.n),
            dtype=torch.float32,
            device=target_intensity.device,
        )
    )
    log_amplitude = torch.nn.Parameter(
        torch.tensor(
            0.0, dtype=torch.float32, device=target_intensity.device
        )
    )
    optimizer = torch.optim.Adam([phi, log_amplitude], lr=LR)
    loss_history: list[float] = []
    amplitude_history: list[float] = []

    for step in range(NUM_ITERS):
        optimizer.zero_grad()
        with torch.no_grad():
            amplitude = torch.exp(log_amplitude)
            output_field = forward_pass(phi, amplitude, config)
            loss, output_gradient = loss_and_output_gradient(
                output_field, target_intensity
            )
            phase_gradient, log_amplitude_gradient = backward_pass(
                phi,
                amplitude,
                output_gradient,
                config,
            )

        phi.grad = phase_gradient
        log_amplitude.grad = log_amplitude_gradient
        optimizer.step()

        loss_history.append(loss.item())
        amplitude_history.append(torch.exp(log_amplitude).item())
        if step % 100 == 0 or step == NUM_ITERS - 1:
            print(
                f"step {step:4d}, "
                f"loss = {loss.item():.6f}, "
                f"amplitude = {torch.exp(log_amplitude).item():.6f}"
            )

    return phi, log_amplitude, loss_history, amplitude_history


@torch.no_grad()
def reconstruct(
    phi: torch.Tensor,
    log_amplitude: torch.Tensor,
    target_intensity: torch.Tensor,
    config: TiledInverseRamConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return final amplitude, reconstructed intensity, and MSE loss."""
    amplitude = torch.exp(log_amplitude)
    output_field = forward_pass(phi, amplitude, config)
    intensity = output_field.abs().square()
    loss = (intensity - target_intensity).square().mean()
    return amplitude, intensity, loss


def save_results(
    phi: torch.Tensor,
    amplitude: torch.Tensor,
    target_intensity: torch.Tensor,
    reconstructed_intensity: torch.Tensor,
    loss_history: list[float],
    amplitude_history: list[float],
) -> None:
    """Save arrays, quality metrics, and plots using existing conventions."""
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
        np.array(amplitude.item()),
    )

    target_stats = compute_intensity_statistics(target_np)
    reconstructed_stats = compute_intensity_statistics(recon_np)
    metrics = compute_image_metrics(target_np, recon_np, data_range=1.0)
    psnr_text = (
        "inf" if np.isinf(metrics["psnr"]) else f"{metrics['psnr']:.8g}"
    )

    print("\n=== Reconstruction Quality ===")
    print("\n[Plane A]")
    print(
        "Target stats        : "
        f"min={target_stats['min']:.8g}, "
        f"max={target_stats['max']:.8g}, "
        f"mean={target_stats['mean']:.8g}"
    )
    print(
        "Reconstructed stats : "
        f"min={reconstructed_stats['min']:.8g}, "
        f"max={reconstructed_stats['max']:.8g}, "
        f"mean={reconstructed_stats['mean']:.8g}"
    )
    print(f"MSE  : {metrics['mse']:.8g}")
    print(f"PSNR : {psnr_text} dB")
    print(f"SSIM : {metrics['ssim']:.8g}")

    quality_results = {
        "data_range": 1.0,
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

    history_figure, history_axes = plt.subplots(1, 2, figsize=(11, 4))
    history_axes[0].plot(loss_history)
    history_axes[0].set_xlabel("Iteration")
    history_axes[0].set_ylabel("Loss")
    history_axes[0].set_title("Optimization loss")
    history_axes[0].set_yscale("log")
    history_axes[1].plot(amplitude_history)
    history_axes[1].set_xlabel("Iteration")
    history_axes[1].set_ylabel("Amplitude")
    history_axes[1].set_title("Optimized amplitude")
    history_figure.tight_layout()
    history_figure.savefig(
        OUTPUT_DIR / "optimization_history.png", dpi=150
    )
    plt.show()


def main() -> None:
    """Load the target, optimize the hologram, and save final results."""
    config = TiledInverseRamConfig(
        n=N,
        tile_size=TILE_SIZE,
        pitch=PITCH,
        wavelength=WAVELENGTH,
        z=Z,
        pad_factor=PAD_FACTOR,
        bandlimit=BANDLIMIT,
        mask_type=MASK_TYPE,
        boundary_weight=BOUNDARY_WEIGHT,
        mask_delta_pixels=MASK_DELTA_PIXELS,
        nyquist_average=NYQUIST_AVERAGE,
    )
    config.validate()
    target_intensity = load_target_intensity(
        TARGET_IMAGE_PATH,
        N,
        DEVICE,
        channel="red",
        normalization=None,
    )
    print(f"target_intensity: mean={target_intensity.mean():.6f}")

    phi, log_amplitude, loss_history, amplitude_history = optimize(
        target_intensity, config
    )
    final_amplitude, final_intensity, final_loss = reconstruct(
        phi, log_amplitude, target_intensity, config
    )
    print(f"\nFinal amplitude: {final_amplitude.item():.6f}")
    print(f"Final loss: {final_loss.item():.6f}")
    save_results(
        phi,
        final_amplitude,
        target_intensity,
        final_intensity,
        loss_history,
        amplitude_history,
    )


if __name__ == "__main__":
    main()
