"""Exact adjoint of the tile operator in :mod:`optics.shifted_asm`.

The forward tile operator is ``C F^-1 D_h F E``, where ``E`` center-pads,
``C`` center-crops, and ``D_h`` multiplies by the shifted-ASM transfer
function.  With PyTorch's default FFT normalization its adjoint is
``C F^-1 D_conj(h) F E``; the FFT normalization factors cancel.
"""

from __future__ import annotations

import math

import torch

from optics.shifted_asm import TiledShiftedAngularSpectrum
from optics.shifted_asm import (
    center_pad_shifted_asm_tile,
    shifted_asm_bandlimit_mask,
    shifted_asm_frequency_grid,
)


def shifted_asm_tile_adjoint(
    grad_output_tile: torch.Tensor,
    *,
    wavelength: float,
    z: float,
    pitch: float,
    shift_x: float,
    shift_y: float,
    pad_factor: int = 2,
    bandlimit: bool = True,
    mask_type: str = "hard",
    boundary_weight: float = 0.5,
    mask_delta_pixels: float = 16.0,
    nyquist_average: bool = False,
) -> torch.Tensor:
    """Apply the Hermitian adjoint of ``shifted_asm_tile``.

    ``grad_output_tile`` uses the real-complex gradient convention
    ``dL/dRe(U) + 1j*dL/dIm(U)``.  The returned tensor has the same shape,
    complex dtype, and device.
    Pass the same mask options as the corresponding forward operator.
    """
    if not torch.is_complex(grad_output_tile):
        raise TypeError("grad_output_tile must be complex")
    if wavelength <= 0 or pitch <= 0 or z <= 0:
        raise ValueError("wavelength, pitch, z must be positive")

    padded, offset = center_pad_shifted_asm_tile(
        grad_output_tile, pad_factor
    )
    n = grad_output_tile.shape[0]
    fft_size = padded.shape[0]
    FX, FY = shifted_asm_frequency_grid(
        fft_size, pitch, device=grad_output_tile.device
    )
    radicand = wavelength**(-2) - FX.square() - FY.square()
    propagating = radicand > 0
    fz = torch.sqrt(torch.clamp(radicand, min=0))
    phase = 2 * math.pi * (z * fz + shift_x * FX + shift_y * FY)
    transfer = torch.exp(-1j * phase).to(grad_output_tile.dtype)
    if bandlimit:
        mask = shifted_asm_bandlimit_mask(
            FX,
            FY,
            wavelength=wavelength,
            z=z,
            pitch=pitch,
            shift_x=shift_x,
            shift_y=shift_y,
            mask_type=mask_type,
            boundary_weight=boundary_weight,
            mask_delta_pixels=mask_delta_pixels,
            nyquist_average=nyquist_average,
        )
        transfer = transfer * mask
    else:
        transfer = transfer * propagating

    adjoint = torch.fft.ifft2(torch.fft.fft2(padded) * transfer)
    return adjoint[offset:offset + n, offset:offset + n]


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
