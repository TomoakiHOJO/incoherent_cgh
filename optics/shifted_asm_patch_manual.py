"""Manual-adjoint gradients for arbitrary shifted-ASM output patches."""

from __future__ import annotations

import torch

from optics.shifted_asm_adjoint import shifted_asm_tile_adjoint
from optics.shifted_asm_patch import ShiftedASMPatchPropagator


def _validate_phase_and_amplitude(
    phase: torch.Tensor,
    amplitude: torch.Tensor,
    propagation: ShiftedASMPatchPropagator,
) -> None:
    expected = (propagation.field_size, propagation.field_size)
    if tuple(phase.shape) != expected:
        raise ValueError(
            f"phase must have shape {expected}, got {tuple(phase.shape)}"
        )
    if torch.is_complex(phase) or not phase.is_floating_point():
        raise TypeError("phase must be a real floating-point tensor")
    if amplitude.numel() != 1 or torch.is_complex(amplitude):
        raise ValueError("amplitude must be a real scalar tensor")
    if phase.device != amplitude.device:
        raise ValueError("phase and amplitude must be on the same device")


@torch.no_grad()
def forward_patch(
    phase: torch.Tensor,
    amplitude: torch.Tensor,
    patch_top: int,
    patch_left: int,
    propagation: ShiftedASMPatchPropagator,
) -> torch.Tensor:
    r"""Compute :math:`U_R=\sum_iP_{R,i}U_{0,i}` without a graph."""
    _validate_phase_and_amplitude(phase, amplitude, propagation)
    input_field = (amplitude * torch.exp(1j * phase)).to(torch.complex64)
    return propagation(input_field, patch_top, patch_left)


@torch.no_grad()
def patch_loss_and_output_gradient(
    output_patch: torch.Tensor,
    target_patch: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return patch MSE and its real-complex field gradient.

    For :math:`L_R=P^{-2}\sum(|U_R|^2-I_R)^2`, the returned gradient is
    :math:`G_R=4P^{-2}(|U_R|^2-I_R)U_R`.
    """
    if output_patch.ndim != 2 or output_patch.shape[0] != output_patch.shape[1]:
        raise ValueError("output_patch must be a square 2D tensor")
    if not torch.is_complex(output_patch):
        raise TypeError("output_patch must be complex")
    if target_patch.shape != output_patch.shape:
        raise ValueError("target_patch and output_patch shapes must match")
    if torch.is_complex(target_patch):
        raise TypeError("target_patch must be real")
    if target_patch.device != output_patch.device:
        raise ValueError("target_patch and output_patch devices must match")
    residual = output_patch.abs().square() - target_patch
    loss = residual.square().mean()
    output_gradient = (
        (4.0 / output_patch.numel()) * residual * output_patch
    ).to(torch.complex64)
    return loss, output_gradient


@torch.no_grad()
def backward_patch(
    phase: torch.Tensor,
    amplitude: torch.Tensor,
    output_gradient: torch.Tensor,
    patch_top: int,
    patch_left: int,
    propagation: ShiftedASMPatchPropagator,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return phase and log-amplitude gradients using the exact adjoint.

    For every input tile, :math:`G_{0,i}=P_{R,i}^{\mathrm H}G_R` is computed
    by :func:`optics.shifted_asm_adjoint.shifted_asm_tile_adjoint`.  The
    returned gradients are
    :math:`\operatorname{Im}(U_{0,i}^*G_{0,i})` and
    :math:`a\sum_i\operatorname{Re}(e^{-i\phi_i}G_{0,i})`.
    """
    _validate_phase_and_amplitude(phase, amplitude, propagation)
    patch_size = propagation.patch_size
    if tuple(output_gradient.shape) != (patch_size, patch_size):
        raise ValueError(
            "output_gradient must have shape "
            f"{(patch_size, patch_size)}"
        )
    if not torch.is_complex(output_gradient):
        raise TypeError("output_gradient must be complex")
    if output_gradient.device != phase.device:
        raise ValueError("output_gradient and phase must be on the same device")
    maximum = propagation.field_size - patch_size
    if not 0 <= patch_top <= maximum or not 0 <= patch_left <= maximum:
        raise ValueError("patch origin is outside the output field")

    tile_size = propagation.tile_size
    phase_gradient = torch.empty_like(phase, dtype=torch.float32)
    amplitude_gradient = torch.zeros(
        (), dtype=torch.float32, device=phase.device
    )
    for input_top in range(0, propagation.field_size, tile_size):
        for input_left in range(0, propagation.field_size, tile_size):
            input_gradient = shifted_asm_tile_adjoint(
                output_gradient,
                wavelength=propagation.wavelength,
                z=propagation.z,
                pitch=propagation.pitch,
                shift_x=(patch_top - input_top) * propagation.pitch,
                shift_y=(patch_left - input_left) * propagation.pitch,
                pad_factor=propagation.pad_factor,
                bandlimit=propagation.bandlimit,
                mask_type=propagation.mask_type,
                boundary_weight=propagation.boundary_weight,
                mask_delta_pixels=propagation.mask_delta_pixels,
                nyquist_average=propagation.nyquist_average,
            )
            tile_slice = (
                slice(input_top, input_top + tile_size),
                slice(input_left, input_left + tile_size),
            )
            unit_phasor = torch.exp(1j * phase[tile_slice])
            input_field = amplitude * unit_phasor
            phase_gradient[tile_slice].copy_(
                (input_field.conj() * input_gradient).imag
            )
            amplitude_gradient.add_(
                (unit_phasor.conj() * input_gradient).real.sum()
            )

    log_amplitude_gradient = amplitude * amplitude_gradient
    return phase_gradient, log_amplitude_gradient.reshape(amplitude.shape)
