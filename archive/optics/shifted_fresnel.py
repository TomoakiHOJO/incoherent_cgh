"""Differentiable shifted Fresnel propagation between same-pitch tiles.

Save as archive/optics/shifted_fresnel.py. No extra packages beyond PyTorch.

This implements the *Fresnel impulse-response (convolution)* formulation:
    U_out(x,y) ~= p**2 * sum_in U_in(x',y') * h_z(x-x', y-y')
    h_z(dx,dy) = exp(i*k*z)/(i*lambda*z) * exp(i*pi*(dx**2+dy**2)/(lambda*z)).

Unlike the single-FFT scaled/shifted Fresnel transform, this is a same-pitch
convolution for arbitrary translated input/output tiles. It does not perform
band-limited ASM masking. Its sampled chirp can ALIAS at small z or large
lateral shifts; it is NOT an exact Rayleigh-Sommerfeld propagator.

Rows are y, columns x. Tiles and output pixels have the SAME pitch.

The tiled layer precomputes each input FFT once per forward, multiplies by
cached offset-specific Fresnel kernels, sums spectra, and performs ONE IFFT
per output tile. All of this remains differentiable by torch.autograd.
"""

from __future__ import annotations

import math
import torch
from torch import nn


def _check_complex_square(field: torch.Tensor) -> None:
    if field.ndim != 2 or field.shape[0] != field.shape[1] or not torch.is_complex(field):
        raise ValueError("expected a square 2D complex tensor")


def _kernel_fft(
    tile_size: int,
    fft_size: int,
    wavelength: float,
    z: float,
    pitch: float,
    shift_y: float,
    shift_x: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """FFT of a sampled, shifted Fresnel Green function (with p**2 area)."""
    t = tile_size
    # Difference of output/input *local* pixel indices in [-(t-1), t-1].
    differences = torch.arange(-(t-1), t, device=device, dtype=torch.float64)
    dy = shift_y + differences * pitch
    dx = shift_x + differences * pitch
    phase = (math.pi / (wavelength * z)) * (dy[:, None]**2 + dx[None, :]**2)
    # Global phase formed in float64 before conversion to avoid loss at long z.
    global_phase = (2 * math.pi * z / wavelength) % (2 * math.pi)
    global_complex = complex(math.cos(global_phase), math.sin(global_phase))
    chirp = torch.exp(1j * phase).to(dtype)
    vals = chirp * (global_complex * (pitch * pitch / (1j * wavelength * z)))

    # Embed negative lags at the end of the FFT array. For output-local
    # indices r,c < t, the resulting circular convolution equals the
    # nonperiodic discrete sum, provided fft_size >= 2*t-1.
    indices = torch.remainder(torch.arange(-(t-1), t, device=device), fft_size)
    kernel = torch.zeros((fft_size, fft_size), dtype=dtype, device=device)
    kernel[indices[:, None], indices[None, :]] = vals
    return torch.fft.fft2(kernel)


def shifted_fresnel_tile(
    tile: torch.Tensor,
    *,
    wavelength: float,
    z: float,
    pitch: float,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    pad_factor: int = 2,
    bandlimit: bool = False,
) -> torch.Tensor:
    """One input tile -> one output tile using shifted Fresnel convolution.

    ``shift_x`` denotes the shift along columns, ``shift_y`` along rows.
    The ``bandlimit`` argument is accepted for API compatibility but is not
    used: the sampled impulse-response chirp must be checked for aliasing.
    """
    _check_complex_square(tile)
    if min(wavelength, z, pitch) <= 0 or not isinstance(pad_factor, int) or pad_factor < 2:
        raise ValueError("wavelength/z/pitch must be positive and pad_factor >= 2")
    t = tile.shape[0]
    m = t * pad_factor
    with torch.no_grad():
        kernel_spectrum = _kernel_fft(
            t, m, wavelength, z, pitch, shift_y, shift_x,
            device=tile.device, dtype=tile.dtype,
        )
    spectrum = torch.fft.fft2(tile, s=(m, m))
    return torch.fft.ifft2(spectrum * kernel_spectrum)[:t, :t]


class TiledShiftedFresnel(nn.Module):
    """Differentiable all-input/all-output tile Fresnel propagation.

    Drop-in construction signature for TiledShiftedAngularSpectrum.
    Geometry/optical parameters are fixed at construction. If they change,
    create a new instance; caches will not be valid otherwise.
    """

    def __init__(
        self,
        field_size: int,
        tile_size: int,
        wavelength: float,
        z: float,
        pitch: float,
        pad_factor: int = 2,
        bandlimit: bool = False,
    ) -> None:
        super().__init__()
        if (field_size <= 0 or tile_size <= 0 or field_size % tile_size != 0):
            raise ValueError("tile_size must be a positive divisor of field_size")
        if min(wavelength, z, pitch) <= 0:
            raise ValueError("wavelength, z, pitch must be positive")
        if not isinstance(pad_factor, int) or pad_factor < 2:
            raise ValueError("pad_factor must be an integer >= 2")
        self.field_size = field_size
        self.tile_size = tile_size
        self.wavelength = wavelength
        self.z = z
        self.pitch = pitch
        self.pad_factor = pad_factor
        self.bandlimit = bandlimit  # API compatibility only, not applied
        self._kernel_cache: dict[tuple[int,int,torch.device,torch.dtype], torch.Tensor] = {}

    def _apply(self, fn):
        # Clear tensors on .to(device), .to(dtype), etc.
        self._kernel_cache.clear()
        return super()._apply(fn)

    @torch.no_grad()
    def _transfer(self, dr: int, dc: int, field: torch.Tensor) -> torch.Tensor:
        key = (dr, dc, field.device, field.dtype)
        cached = self._kernel_cache.get(key)
        if cached is None:
            t = self.tile_size
            cached = _kernel_fft(
                t, t * self.pad_factor, self.wavelength, self.z, self.pitch,
                dr * t * self.pitch, dc * t * self.pitch,
                device=field.device, dtype=field.dtype,
            )
            self._kernel_cache[key] = cached
        return cached

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        _check_complex_square(field)
        if tuple(field.shape) != (self.field_size, self.field_size):
            raise ValueError(f"expected field shape {(self.field_size, self.field_size)}")
        t, m = self.tile_size, self.tile_size * self.pad_factor
        k = self.field_size // t

        # The source field changes on every optimizer update, so input spectra
        # cannot be cached across iterations. Compute only k**2 FFTs here.
        source_spectra = [
            torch.fft.fft2(field[r*t:(r+1)*t, c*t:(c+1)*t], s=(m, m))
            for r in range(k) for c in range(k)
        ]
        output_rows = []
        for out_r in range(k):
            output_tiles = []
            for out_c in range(k):
                accumulated = None
                for in_r in range(k):
                    for in_c in range(k):
                        h = self._transfer(out_r-in_r, out_c-in_c, field)
                        term = source_spectra[in_r*k+in_c] * h
                        accumulated = term if accumulated is None else accumulated + term
                # Linearity allows one IFFT per output tile (not one per pair).
                output_tiles.append(torch.fft.ifft2(accumulated)[:t, :t])
            output_rows.append(torch.cat(output_tiles, dim=1))
        return torch.cat(output_rows, dim=0)


# Alias allows minimal changes when using a previous naming convention.
TiledShiftedFresnelPropagation = TiledShiftedFresnel
