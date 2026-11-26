"""RAM-resident tiled Shifted ASM with explicit-adjoint gradients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch

from optics.shifted_asm import shifted_asm_tile, validate_shifted_asm_mask_options
from optics.shifted_asm_adjoint import shifted_asm_tile_adjoint


@dataclass(frozen=True)
class TiledInverseRamConfig:
    """Numerical settings shared by the forward and adjoint operators."""

    n: int
    tile_size: int
    pitch: float
    wavelength: float
    z: float
    pad_factor: int = 2
    bandlimit: bool = True
    mask_type: str = "hard"
    boundary_weight: float = 0.5
    mask_delta_pixels: float = 16.0
    nyquist_average: bool = False

    def validate(self) -> None:
        """Validate dimensions and physical parameters."""
        if self.n <= 0:
            raise ValueError("n must be positive")
        if self.tile_size <= 0 or self.n % self.tile_size != 0:
            raise ValueError("tile_size must be positive and divide n")
        if self.pitch <= 0 or self.wavelength <= 0 or self.z <= 0:
            raise ValueError("pitch, wavelength, and z must be positive")
        if not isinstance(self.pad_factor, int) or self.pad_factor < 1:
            raise ValueError("pad_factor must be an integer >= 1")
        if self.bandlimit:
            validate_shifted_asm_mask_options(
                self.mask_type, self.boundary_weight, self.mask_delta_pixels,
                nyquist_average=self.nyquist_average,
            )


def tile_origins(config: TiledInverseRamConfig) -> Iterator[tuple[int, int]]:
    """Yield all tile origins in row-major pixel coordinates."""
    for row in range(0, config.n, config.tile_size):
        for column in range(0, config.n, config.tile_size):
            yield row, column


def _tile_slices(
    row: int,
    column: int,
    tile_size: int,
) -> tuple[slice, slice]:
    return (
        slice(row, row + tile_size),
        slice(column, column + tile_size),
    )


def _propagation_kwargs(
    config: TiledInverseRamConfig,
    output_row: int,
    output_column: int,
    input_row: int,
    input_column: int,
) -> dict[str, float | int | bool | str]:
    return {
        "wavelength": config.wavelength,
        "z": config.z,
        "pitch": config.pitch,
        "shift_x": (output_row - input_row) * config.pitch,
        "shift_y": (output_column - input_column) * config.pitch,
        "pad_factor": config.pad_factor,
        "bandlimit": config.bandlimit,
        "mask_type": config.mask_type,
        "boundary_weight": config.boundary_weight,
        "mask_delta_pixels": config.mask_delta_pixels,
        "nyquist_average": config.nyquist_average,
    }


def _validate_real_image(
    image: torch.Tensor,
    config: TiledInverseRamConfig,
    name: str,
) -> None:
    if image.shape != (config.n, config.n):
        raise ValueError(
            f"{name} must have shape {(config.n, config.n)}, "
            f"got {tuple(image.shape)}"
        )
    if torch.is_complex(image) or not image.is_floating_point():
        raise TypeError(f"{name} must be a real floating-point tensor")


def _validate_scalar_amplitude(amplitude: torch.Tensor) -> None:
    if amplitude.numel() != 1:
        raise ValueError("amplitude must be a scalar tensor")
    if torch.is_complex(amplitude) or not amplitude.is_floating_point():
        raise TypeError("amplitude must be a real floating-point tensor")


@torch.no_grad()
def forward_pass(
    phase: torch.Tensor,
    amplitude: torch.Tensor,
    config: TiledInverseRamConfig,
) -> torch.Tensor:
    r"""Compute the tiled forward model entirely in RAM.

    The input is :math:`U_0=a\exp(i\phi)`.  For every output tile ``j``,
    contributions are coherently accumulated as
    :math:`v_j=\sum_i P_{ji}u_i`.  Only each tile FFT workspace and the full
    input/output wavefronts are retained; individual propagated
    contributions are not stored.
    """
    config.validate()
    _validate_real_image(phase, config, "phase")
    _validate_scalar_amplitude(amplitude)
    if amplitude.device != phase.device:
        raise ValueError("phase and amplitude must be on the same device")

    input_field = (amplitude * torch.exp(1j * phase)).to(torch.complex64)
    output_field = torch.empty_like(input_field)
    size = config.tile_size

    for output_row, output_column in tile_origins(config):
        output_tile = torch.zeros(
            (size, size),
            dtype=torch.complex64,
            device=phase.device,
        )
        for input_row, input_column in tile_origins(config):
            input_slice = _tile_slices(input_row, input_column, size)
            output_tile.add_(
                shifted_asm_tile(
                    input_field[input_slice],
                    **_propagation_kwargs(
                        config,
                        output_row,
                        output_column,
                        input_row,
                        input_column,
                    ),
                )
            )
        output_field[
            _tile_slices(output_row, output_column, size)
        ].copy_(output_tile)

    return output_field


@torch.no_grad()
def loss_and_output_gradient(
    output_field: torch.Tensor,
    target_intensity: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Return the intensity MSE and its real-complex output gradient.

    For :math:`L=N^{-2}\sum(|U_z|^2-I_t)^2`, the returned complex gradient
    uses the convention
    :math:`G_z=\partial L/\partial\Re U_z+i\partial L/\partial\Im U_z`
    and is
    :math:`G_z=4N^{-2}(|U_z|^2-I_t)U_z`.
    """
    if output_field.ndim != 2 or output_field.shape[0] != output_field.shape[1]:
        raise ValueError("output_field must be a square 2D tensor")
    if not torch.is_complex(output_field):
        raise TypeError("output_field must be complex")
    if target_intensity.shape != output_field.shape:
        raise ValueError("target_intensity and output_field shapes must match")
    if torch.is_complex(target_intensity):
        raise TypeError("target_intensity must be real")
    if target_intensity.device != output_field.device:
        raise ValueError("target_intensity and output_field devices must match")

    intensity = output_field.abs().square()
    residual = intensity - target_intensity
    loss = residual.square().mean()
    output_gradient = (
        (4.0 / output_field.numel()) * residual * output_field
    ).to(torch.complex64)
    return loss, output_gradient


@torch.no_grad()
def backward_pass(
    phase: torch.Tensor,
    amplitude: torch.Tensor,
    output_gradient: torch.Tensor,
    config: TiledInverseRamConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute phase and log-amplitude gradients with the exact adjoint.

    Each input-tile field gradient is
    :math:`G_{0,i}=\sum_jP_{ji}^{\mathrm H}G_{z,j}` using
    :func:`shifted_asm_tile_adjoint`.  The returned gradients are
    :math:`\partial L/\partial\phi_i=\operatorname{Im}(U_{0,i}^*G_{0,i})`
    and
    :math:`\partial L/\partial s=a\sum_i\operatorname{Re}
    (\exp(-i\phi_i)G_{0,i})`, where :math:`a=\exp(s)`.
    """
    config.validate()
    _validate_real_image(phase, config, "phase")
    _validate_scalar_amplitude(amplitude)
    if output_gradient.shape != (config.n, config.n):
        raise ValueError(
            "output_gradient must have shape "
            f"{(config.n, config.n)}"
        )
    if not torch.is_complex(output_gradient):
        raise TypeError("output_gradient must be complex")
    if not (
        phase.device == amplitude.device == output_gradient.device
    ):
        raise ValueError("all tensors must be on the same device")

    size = config.tile_size
    phase_gradient = torch.empty_like(phase, dtype=torch.float32)
    amplitude_gradient = torch.zeros(
        (), dtype=torch.float32, device=phase.device
    )

    for input_row, input_column in tile_origins(config):
        input_gradient = torch.zeros(
            (size, size),
            dtype=torch.complex64,
            device=phase.device,
        )
        for output_row, output_column in tile_origins(config):
            output_slice = _tile_slices(
                output_row, output_column, size
            )
            input_gradient.add_(
                shifted_asm_tile_adjoint(
                    output_gradient[output_slice],
                    **_propagation_kwargs(
                        config,
                        output_row,
                        output_column,
                        input_row,
                        input_column,
                    ),
                )
            )

        input_slice = _tile_slices(input_row, input_column, size)
        unit_phasor = torch.exp(1j * phase[input_slice])
        input_field = amplitude * unit_phasor
        phase_gradient[input_slice].copy_(
            (input_field.conj() * input_gradient).imag
        )
        amplitude_gradient.add_(
            (unit_phasor.conj() * input_gradient).real.sum()
        )

    log_amplitude_gradient = amplitude * amplitude_gradient
    return phase_gradient, log_amplitude_gradient.reshape(amplitude.shape)


def optimize_manual_full_field(
    target_intensity: torch.Tensor,
    config: TiledInverseRamConfig,
    *, learning_rate, steps,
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
    optimizer = torch.optim.Adam([phi, log_amplitude], lr=learning_rate)
    loss_history: list[float] = []
    amplitude_history: list[float] = []

    for step in range(steps):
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
        if step % 100 == 0 or step == steps - 1:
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
