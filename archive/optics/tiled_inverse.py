"""Tile-wise forward and explicit-adjoint gradients for one-plane CGH."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from optics.shifted_asm import shifted_asm_tile
from optics.shifted_asm_adjoint import shifted_asm_tile_adjoint
from archive.utils.direct_npy import DirectNpy2D


class TiledInverseConfig(Protocol):
    """Configuration attributes required by tiled propagation."""

    device: str
    n: int
    tile_size: int
    pitch: float
    wavelength: float
    z: float
    pad_factor: int
    bandlimit: bool
    warmup: int


def tile_origins(config: TiledInverseConfig):
    """Yield the pixel origin of every tile in row-major order."""
    for row in range(0, config.n, config.tile_size):
        for column in range(0, config.n, config.tile_size):
            yield row, column


def synchronize(device: str) -> None:
    """Synchronize CUDA kernels while remaining a no-op on CPU."""
    if device == "cuda":
        torch.cuda.synchronize()


def propagation_kwargs(
    config: TiledInverseConfig, shift_x: float, shift_y: float
) -> dict[str, float | int | bool | str]:
    """Build the common forward/adjoint tile propagation arguments."""
    return {
        "wavelength": config.wavelength,
        "z": config.z,
        "pitch": config.pitch,
        "shift_x": shift_x,
        "shift_y": shift_y,
        "pad_factor": config.pad_factor,
        "bandlimit": config.bandlimit,
        "mask_type": getattr(config, "mask_type", "hard"),
        "boundary_weight": getattr(config, "boundary_weight", 0.5),
        "mask_delta_pixels": getattr(config, "mask_delta_pixels", 16.0),
        "nyquist_average": getattr(config, "nyquist_average", False),
    }


def forward_pass(
    config: TiledInverseConfig,
    paths: dict[str, Path],
    amplitude: float,
    reconstructed_path: Path | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute ``v_j = sum_i P_ji u_i`` and save each output gradient.

    After coherent summation, this writes
    ``g_j = 4/N^2 (|v_j|^2 - t_j) v_j`` as complex64 Direct I/O.
    """
    started = time.perf_counter()
    input_read_seconds = 0.0
    fft_seconds = 0.0
    output_write_seconds = 0.0
    loss_sum = 0.0
    phase_store = DirectNpy2D(paths["phase"], "rb")
    target_store = DirectNpy2D(paths["target"], "rb")
    gradient_store = DirectNpy2D(paths["output_grad"])
    reconstructed = (
        DirectNpy2D.create(
            reconstructed_path,
            shape=(config.n, config.n),
            dtype=np.float32,
        )
        if reconstructed_path is not None
        else None
    )
    try:
        with torch.no_grad():
            for output_row, output_column in tile_origins(config):
                output = torch.zeros(
                    (config.tile_size, config.tile_size),
                    dtype=torch.complex64,
                    device=config.device,
                )
                for input_row, input_column in tile_origins(config):
                    section = time.perf_counter()
                    phase_np = phase_store.read_tile(
                        input_row,
                        input_column,
                        config.tile_size,
                        config.tile_size,
                    )
                    phase = torch.from_numpy(phase_np).to(config.device)
                    field = amplitude * torch.exp(1j * phase)
                    input_read_seconds += time.perf_counter() - section
                    synchronize(config.device)
                    section = time.perf_counter()
                    output.add_(
                        shifted_asm_tile(
                            field,
                            **propagation_kwargs(
                                config,
                                (output_row - input_row) * config.pitch,
                                (output_column - input_column) * config.pitch,
                            ),
                        )
                    )
                    synchronize(config.device)
                    fft_seconds += time.perf_counter() - section
                    del phase_np, phase, field

                target_np = target_store.read_tile(
                    output_row,
                    output_column,
                    config.tile_size,
                    config.tile_size,
                )
                target = torch.from_numpy(target_np).to(config.device)
                intensity = output.abs().square()
                residual = intensity - target
                loss_sum += float(residual.double().square().sum().item())
                output_gradient = (
                    (4.0 / config.n**2) * residual * output
                ).to(torch.complex64)
                section = time.perf_counter()
                gradient_store.write_tile(
                    output_row,
                    output_column,
                    output_gradient.cpu().numpy(),
                )
                if reconstructed is not None:
                    reconstructed.write_tile(
                        output_row,
                        output_column,
                        intensity.cpu().numpy(),
                    )
                output_write_seconds += time.perf_counter() - section
                del output, target_np, target, intensity, residual
                del output_gradient
        gradient_store.flush()
        if reconstructed is not None:
            reconstructed.flush()
    finally:
        phase_store.close()
        target_store.close()
        gradient_store.close()
        if reconstructed is not None:
            reconstructed.close()
    return loss_sum / config.n**2, {
        "total_seconds": time.perf_counter() - started,
        "input_read_seconds": input_read_seconds,
        "fft_seconds": fft_seconds,
        "output_write_seconds": output_write_seconds,
    }


def backward_pass(
    config: TiledInverseConfig,
    paths: dict[str, Path],
    amplitude: float,
) -> tuple[float, dict[str, float]]:
    """Compute ``g0_i = sum_j P_ji^H g_j`` without autograd.

    For each completed input tile this writes
    ``dL/dphi_i = Im(conj(u_i) * g0_i)`` and accumulates
    ``dL/ds = a sum Re(exp(-1j phi_i) * g0_i)`` for ``a = exp(s)``.
    """
    started = time.perf_counter()
    gradient_read_seconds = 0.0
    adjoint_seconds = 0.0
    gradient_write_seconds = 0.0
    amplitude_gradient = 0.0
    phase_store = DirectNpy2D(paths["phase"], "rb")
    output_gradient_store = DirectNpy2D(paths["output_grad"], "rb")
    phase_gradient_store = DirectNpy2D(paths["phase_grad"])
    try:
        with torch.no_grad():
            for input_row, input_column in tile_origins(config):
                input_gradient = torch.zeros(
                    (config.tile_size, config.tile_size),
                    dtype=torch.complex64,
                    device=config.device,
                )
                for output_row, output_column in tile_origins(config):
                    section = time.perf_counter()
                    output_gradient_np = output_gradient_store.read_tile(
                        output_row,
                        output_column,
                        config.tile_size,
                        config.tile_size,
                    )
                    output_gradient = torch.from_numpy(
                        output_gradient_np
                    ).to(config.device)
                    gradient_read_seconds += time.perf_counter() - section
                    synchronize(config.device)
                    section = time.perf_counter()
                    input_gradient.add_(
                        shifted_asm_tile_adjoint(
                            output_gradient,
                            **propagation_kwargs(
                                config,
                                (output_row - input_row) * config.pitch,
                                (output_column - input_column) * config.pitch,
                            ),
                        )
                    )
                    synchronize(config.device)
                    adjoint_seconds += time.perf_counter() - section
                    del output_gradient_np, output_gradient

                phase_np = phase_store.read_tile(
                    input_row,
                    input_column,
                    config.tile_size,
                    config.tile_size,
                )
                phase = torch.from_numpy(phase_np).to(config.device)
                unit_phasor = torch.exp(1j * phase)
                input_field = amplitude * unit_phasor
                phase_gradient = (input_field.conj() * input_gradient).imag
                amplitude_gradient += float(
                    (unit_phasor.conj() * input_gradient).real.sum().item()
                )
                section = time.perf_counter()
                phase_gradient_store.write_tile(
                    input_row,
                    input_column,
                    phase_gradient.cpu().numpy(),
                )
                gradient_write_seconds += time.perf_counter() - section
                del phase_np, phase, unit_phasor, input_field
                del phase_gradient, input_gradient
        phase_gradient_store.flush()
    finally:
        phase_store.close()
        output_gradient_store.close()
        phase_gradient_store.close()
    return amplitude * amplitude_gradient, {
        "total_seconds": time.perf_counter() - started,
        "gradient_read_seconds": gradient_read_seconds,
        "adjoint_seconds": adjoint_seconds,
        "gradient_write_seconds": gradient_write_seconds,
    }


def run_warmup(config: TiledInverseConfig) -> None:
    """Warm one forward/adjoint tile pair outside measured iterations."""
    with torch.no_grad():
        for _ in range(config.warmup):
            value = torch.zeros(
                (config.tile_size, config.tile_size),
                dtype=torch.complex64,
                device=config.device,
            )
            shifted_asm_tile(
                value, **propagation_kwargs(config, 0.0, 0.0)
            )
            shifted_asm_tile_adjoint(
                value, **propagation_kwargs(config, 0.0, 0.0)
            )
            synchronize(config.device)


@dataclass(frozen=True)
class OutOfCoreInverseConfig:
    """Complete experiment configuration shared with reusable modules."""

    device: str
    n: int
    tile_size: int
    pitch: float
    wavelength: float
    z: float
    pad_factor: int
    bandlimit: bool
    num_iters: int
    lr: float
    beta1: float
    beta2: float
    eps: float
    output_mode: str
    warmup: int
    seed: int | None
    preview_max_size: int
    target_path: Path
    output_dir: Path
    mask_type: str = "hard"
    boundary_weight: float = 0.5
    mask_delta_pixels: float = 16.0
    nyquist_average: bool = False
