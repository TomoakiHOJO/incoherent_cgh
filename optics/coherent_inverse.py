"""Coherent CGH optimization with scalar illumination and tiled output patches."""

from __future__ import annotations

import random
from typing import Callable

import torch

from optics.experiment_utils import coherent_adam_uses_fused
from optics.image_utils import mean_squared_error, overlapping_patch_mse
from optics.patch_sampling import sample_inside_patch
from optics.phase_utils import make_initial_phase, wrap_phase_in_place_
from optics.shifted_asm import ShiftedASMBaseTransfer
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_manual import backward_patch, forward_patch, patch_loss_and_output_gradient
from optics.shifted_asm_patch_recompute import RecomputedPatchMSE
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum

GRADIENT_MODES = ("direct", "recompute", "recompute-base-cache", "memory", "speed")
PLANE_LABELS = ("A", "B")


def configured_learning_rate(iteration, learning_rate, use_schedule):
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    return learning_rate_for_iteration(iteration) if use_schedule else learning_rate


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


def optimize_single_patch(
    settings,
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
    if settings.NUM_ITERS <= 0:
        raise ValueError("NUM_ITERS must be positive")
    if settings.FULL_EVAL_INTERVAL <= 0:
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
    sampler = sample_inside_patch if patch_sampler is None else patch_sampler

    phi = torch.nn.Parameter(
        make_initial_phase(settings.N, settings.DEVICE, settings.INITIAL_PHASE, seed=settings.SEED)
    )
    log_amplitude = torch.nn.Parameter(
        torch.tensor(0.0, dtype=torch.float32, device=settings.DEVICE)
    )
    adam_fused = coherent_adam_uses_fused(gradient_mode, settings.DEVICE)
    optimizer = torch.optim.Adam([phi, log_amplitude], lr=settings.LR, fused=adam_fused or None)
    patch_generator = random.Random(settings.SEED)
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
    for step in range(settings.NUM_ITERS):
        learning_rate = configured_learning_rate(step, settings.LR, settings.USE_LEARNING_RATE_SCHEDULE)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        top, left = sampler(settings.N, settings.PATCH_SIZE, patch_generator)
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
                    top:top + settings.PATCH_SIZE,
                    left:left + settings.PATCH_SIZE,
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
            (step + 1) % settings.FULL_EVAL_INTERVAL == 0
            or step == settings.NUM_ITERS - 1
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


def optimize_two_plane_patches(
    settings,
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
    if settings.NUM_ITERS <= 0:
        raise ValueError("NUM_ITERS must be positive")
    if settings.FULL_EVAL_INTERVAL <= 0:
        raise ValueError("FULL_EVAL_INTERVAL must be positive")
    sampler = sample_inside_patch if patch_sampler is None else patch_sampler
    phi = torch.nn.Parameter(
        make_initial_phase(settings.N, settings.DEVICE, settings.INITIAL_PHASE, seed=settings.SEED)
    )
    log_amplitude = torch.nn.Parameter(
        torch.tensor(0.0, dtype=torch.float32, device=settings.DEVICE)
    )
    optimizer = torch.optim.Adam([phi, log_amplitude], lr=settings.LR)
    patch_generator = random.Random(settings.SEED)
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
    for step in range(settings.NUM_ITERS):
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = configured_learning_rate(step, settings.LR, settings.USE_LEARNING_RATE_SCHEDULE)
        origin_a = sampler(settings.N, settings.PATCH_SIZE, patch_generator)
        origins = {
            "A": origin_a,
            "B": origin_a if settings.SHARED_PATCH_ORIGIN else sampler(settings.N, settings.PATCH_SIZE, patch_generator),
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
                    top:top + settings.PATCH_SIZE, left:left + settings.PATCH_SIZE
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
            (step + 1) % settings.FULL_EVAL_INTERVAL == 0 or step == settings.NUM_ITERS - 1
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


def optimize_manual_patch(
    settings,
    target_intensity: torch.Tensor,
    patch_propagation: ShiftedASMPatchPropagator,
    full_propagation: SequentialTiledShiftedAngularSpectrum,
    *,
    patch_sampler=sample_inside_patch,
) -> tuple[
    torch.nn.Parameter,
    torch.nn.Parameter,
    list[dict[str, int | float]],
    list[dict[str, int | float]],
    torch.Tensor,
    torch.Tensor,
]:
    """Run patch Forward, manual-adjoint Backward, and Adam updates."""
    if settings.NUM_ITERS <= 0 or settings.FULL_EVAL_INTERVAL <= 0:
        raise ValueError("NUM_ITERS and FULL_EVAL_INTERVAL must be positive")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(settings.SEED)
    initial_phase = 2 * torch.pi * torch.rand(
        (settings.N, settings.N), generator=generator, dtype=torch.float32, device="cpu"
    )
    phi = torch.nn.Parameter(initial_phase.to(settings.DEVICE))
    log_amplitude = torch.nn.Parameter(
        torch.tensor(0.0, dtype=torch.float32, device=settings.DEVICE)
    )
    optimizer = torch.optim.Adam([phi, log_amplitude], lr=settings.LR)
    patch_generator = random.Random(settings.SEED)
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
    for step in range(settings.NUM_ITERS):
        for group in optimizer.param_groups:
            group["lr"] = configured_learning_rate(step, settings.LR, settings.USE_LEARNING_RATE_SCHEDULE)
        top, left = patch_sampler(settings.N, settings.PATCH_SIZE, patch_generator)
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            amplitude = torch.exp(log_amplitude)
            output_patch = forward_patch(
                phi, amplitude, top, left, patch_propagation
            )
            target_patch = target_intensity[
                top:top + settings.PATCH_SIZE,
                left:left + settings.PATCH_SIZE,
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
            (step + 1) % settings.FULL_EVAL_INTERVAL == 0
            or step == settings.NUM_ITERS - 1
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


def coherent_mse_step(optimizer, phase, log_amplitude, propagator, target, buffers, *,
                      release_intermediates=False, recompute=None, set_to_none=None):
    """Apply one update, retaining forward buffers at the original boundaries."""
    if set_to_none is None:
        optimizer.zero_grad()
    else:
        optimizer.zero_grad(set_to_none=set_to_none)
    if recompute is not None:
        loss = recompute.full_loss_backward(phase, log_amplitude, target)
    else:
        buffers.amplitude = torch.exp(log_amplitude)
        buffers.field = buffers.amplitude * torch.exp(1j * phase)
        buffers.screen = propagator(buffers.field)
        if release_intermediates:
            del buffers.field
        buffers.intensity = torch.abs(buffers.screen) ** 2
        loss = mean_squared_error(target, buffers.intensity)
        if release_intermediates:
            del buffers.screen, buffers.intensity
        loss.backward()
    optimizer.step()
    return loss


def coherent_two_screen_step(optimizer, phase, propagator_a, propagator_b, target_a, target_b,
                             buffers, *, amplitude=None, log_amplitude=None, wrap_phase=False):
    """Complete both screen gradients before updating the shared phase."""
    optimizer.zero_grad()
    if log_amplitude is not None:
        buffers.amplitude = torch.exp(log_amplitude)
        amplitude = buffers.amplitude
    buffers.field = amplitude * torch.exp(1j * phase)
    buffers.screen_a = propagator_a(buffers.field)
    buffers.screen_b = propagator_b(buffers.field)
    buffers.intensity_a = torch.abs(buffers.screen_a) ** 2
    buffers.intensity_b = torch.abs(buffers.screen_b) ** 2
    loss_a = mean_squared_error(target_a, buffers.intensity_a)
    loss_b = mean_squared_error(target_b, buffers.intensity_b)
    loss = loss_a + loss_b
    loss.backward()
    optimizer.step()
    if wrap_phase:
        wrap_phase_in_place_(phase)
    return loss, loss_a, loss_b


def coherent_patch_loss(propagation, phase, log_amplitude, target, origin):
    """Patch intensity MSE using the original, potentially partial, origin."""
    field = log_amplitude.exp() * torch.exp(1j * phase)
    output = propagation(field, *origin)
    return overlapping_patch_mse(output.abs().square(), target, *origin)
