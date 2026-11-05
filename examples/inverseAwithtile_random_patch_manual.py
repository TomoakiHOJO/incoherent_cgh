"""Random-position patch CGH optimization with a manual adjoint."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.experiment_utils import get_output_directory
from optics.image_utils import load_target_intensity
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_manual import (
    backward_patch,
    forward_patch,
    patch_loss_and_output_gradient,
)
from optics.tiled_shifted_asm_sequential import (
    SequentialTiledShiftedAngularSpectrum,
)
from examples import inverseAwithtile_random_patch as shared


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
BOUNDARY_WEIGHT = 0.5  # hard only: 0, 0.5, or 1
MASK_DELTA_PIXELS = 16.0  # soft/inward half width in gradient/pitch units
NYQUIST_AVERAGE = False  # opt in to averaging +/- Nyquist endpoints

NUM_ITERS = 2000
LR = 0.05
USE_LEARNING_RATE_SCHEDULE = True
SEED = 42
FULL_EVAL_INTERVAL = 100

TARGET_IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "pepper.tiff"
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)
PATCH_SAMPLING_DESCRIPTION = "uniform independent integer top/left origins"


def select_patch(
    field_size: int,
    patch_size: int,
    generator: random.Random,
) -> tuple[int, int]:
    """Select one arbitrary valid patch origin uniformly on each axis."""
    return shared.select_random_patch(field_size, patch_size, generator)


def configured_learning_rate(iteration: int) -> float:
    """Return either the configured constant or scheduled learning rate."""
    if USE_LEARNING_RATE_SCHEDULE:
        return shared.learning_rate_for_iteration(iteration)
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    return LR


def optimize(
    target_intensity: torch.Tensor,
    patch_propagation: ShiftedASMPatchPropagator,
    full_propagation: SequentialTiledShiftedAngularSpectrum,
) -> tuple[
    torch.nn.Parameter,
    torch.nn.Parameter,
    list[dict[str, int | float]],
    list[dict[str, int | float]],
    torch.Tensor,
    torch.Tensor,
]:
    """Run patch Forward, manual-adjoint Backward, and Adam updates."""
    if NUM_ITERS <= 0 or FULL_EVAL_INTERVAL <= 0:
        raise ValueError("NUM_ITERS and FULL_EVAL_INTERVAL must be positive")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    initial_phase = 2 * torch.pi * torch.rand(
        (N, N), generator=generator, dtype=torch.float32, device="cpu"
    )
    phi = torch.nn.Parameter(initial_phase.to(DEVICE))
    log_amplitude = torch.nn.Parameter(
        torch.tensor(0.0, dtype=torch.float32, device=DEVICE)
    )
    optimizer = torch.optim.Adam([phi, log_amplitude], lr=LR)
    patch_generator = random.Random(SEED)
    patch_history: list[dict[str, int | float]] = []
    full_history: list[dict[str, int | float]] = []

    _, initial_full_loss = shared.evaluate_full_field(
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
        for group in optimizer.param_groups:
            group["lr"] = configured_learning_rate(step)
        top, left = select_patch(N, PATCH_SIZE, patch_generator)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            amplitude = torch.exp(log_amplitude)
            output_patch = forward_patch(
                phi, amplitude, top, left, patch_propagation
            )
            target_patch = target_intensity[
                top:top + PATCH_SIZE,
                left:left + PATCH_SIZE,
            ]
            loss, output_gradient = patch_loss_and_output_gradient(
                output_patch, target_patch
            )
            phase_gradient, log_amplitude_gradient = backward_patch(
                phi,
                amplitude,
                output_gradient,
                top,
                left,
                patch_propagation,
            )
        phi.grad = phase_gradient
        log_amplitude.grad = log_amplitude_gradient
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
            final_intensity, final_full_loss = shared.evaluate_full_field(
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


def configure_shared_output() -> None:
    """Point the established saving workflow at this experiment."""
    for name in (
        "DEVICE", "N", "TILE_SIZE", "PATCH_SIZE", "PITCH",
        "WAVELENGTH", "Z", "PAD_FACTOR", "BANDLIMIT",
        "MASK_TYPE", "BOUNDARY_WEIGHT", "MASK_DELTA_PIXELS", "NUM_ITERS",
        "NYQUIST_AVERAGE",
        "LR", "USE_LEARNING_RATE_SCHEDULE", "SEED",
        "FULL_EVAL_INTERVAL", "TARGET_IMAGE_PATH", "OUTPUT_DIR",
        "PATCH_SAMPLING_DESCRIPTION",
    ):
        setattr(shared, name, globals()[name])


def main() -> None:
    """Run random-position patch optimization with manual gradients."""
    if N % TILE_SIZE != 0 or PATCH_SIZE != TILE_SIZE:
        raise ValueError("TILE_SIZE must divide N and equal PATCH_SIZE")
    configure_shared_output()
    target_intensity = load_target_intensity(
        TARGET_IMAGE_PATH,
        N,
        DEVICE,
        channel="red",
        normalization=None,
    )
    patch_propagation = ShiftedASMPatchPropagator(
        N, TILE_SIZE, PATCH_SIZE, WAVELENGTH, Z, PITCH,
        PAD_FACTOR, BANDLIMIT,
        mask_type=MASK_TYPE, boundary_weight=BOUNDARY_WEIGHT,
        mask_delta_pixels=MASK_DELTA_PIXELS,
        nyquist_average=NYQUIST_AVERAGE,
    ).to(DEVICE)
    full_propagation = SequentialTiledShiftedAngularSpectrum(
        N, TILE_SIZE, WAVELENGTH, Z, PITCH, PAD_FACTOR, BANDLIMIT,
        mask_type=MASK_TYPE, boundary_weight=BOUNDARY_WEIGHT,
        mask_delta_pixels=MASK_DELTA_PIXELS,
        nyquist_average=NYQUIST_AVERAGE,
    ).to(DEVICE)
    results = optimize(target_intensity, patch_propagation, full_propagation)
    shared.save_results(
        results[0], results[1], target_intensity, results[4], results[5],
        results[2], results[3],
    )
    print(f"Saved results to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
