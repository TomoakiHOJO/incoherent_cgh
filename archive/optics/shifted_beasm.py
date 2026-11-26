"""Differentiable 2-D Shift-BEASM (Zhang et al., Optics Express 29, 10089, 2021).

Drop into archive/optics/shifted_beasm.py. No third-party NUFFT dependency: a chirp-z
transform (CZT, implemented via FFT convolution) evaluates Fourier transforms
on the shifted/scaled uniform frequency grids of the paper (Eqs. 15-16, 28).

This is a reference implementation, NOT an optimized batched NUFFT implementation.
It can be slow for all-to-all tile propagation and large optimization iteration
counts. Axis 0 is x, axis 1 is y, matching optics.shifted_asm.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class FrequencyBand:
    lower: float
    spacing: float
    size: int


def _frequency_band(m: int, pitch: float, wavelength: float, z: float,
                    shift: float, *, band_extended: bool) -> FrequencyBand:
    """Paper Eqs. (9)-(16), 1-D paraxial bounds for the 2-D grid.

    m denotes the PADDED size (2N in the paper's notation). In the limiting
    case R=1, uses the standard FFT grid (when band_extended=False).
    """
    if not band_extended:
        return FrequencyBand(-0.5 / pitch, 1 / (m * pitch), m)
    r = max(1.0, math.sqrt(wavelength * z / (m * pitch * pitch)))
    half_window = r * m * pitch / 2.0

    def directional_limit(displacement: float) -> float:
        return displacement / (wavelength * math.hypot(z, displacement))

    # The phase derivative is shift - z*lambda*f/sqrt(1-(lambda*f)^2).
    # Require its magnitude <= R*m*p/2, giving the following bounds.
    low = directional_limit(shift - half_window)
    high = directional_limit(shift + half_window)
    nyquist = 0.5 / pitch
    low = max(low, -nyquist)
    high = min(high, nyquist)
    if not low < high:
        raise ValueError("effective frequency band is empty")
    return FrequencyBand(low, (high - low) / m, m)


def _chirp_sum(v: torch.Tensor, coeff: float, *, dim: int, out_count: int) -> torch.Tensor:
    """Evaluate y[k]=sum_j v[j]*exp(i*2*pi*coeff*j*k) with Bluestein FFT.

    Arbitrary signed coeff and arbitrary transform dimension. The chirp phase
    is formed in float64 to keep long-distance propagation stable.
    """
    n = v.shape[dim]
    fft_len = 1 << (n + out_count - 2).bit_length()
    j = torch.arange(n, device=v.device, dtype=torch.float64)
    k = torch.arange(out_count, device=v.device, dtype=torch.float64)
    t = torch.arange(-(n-1), out_count, device=v.device, dtype=torch.float64)
    # exp(i*2pi*a*j*k) = exp(i*pi*a*j²) exp(i*pi*a*k²)
    #                         exp(-i*pi*a*(k-j)²).
    c_j = torch.exp(1j * math.pi * coeff * j.square()).to(v.dtype)
    c_k = torch.exp(1j * math.pi * coeff * k.square()).to(v.dtype)
    kernel = torch.exp(-1j * math.pi * coeff * t.square()).to(v.dtype)
    shape_j = [1] * v.ndim
    shape_j[dim] = n
    shape_k = [1] * v.ndim
    shape_k[dim] = out_count
    left = torch.fft.fft(v * c_j.reshape(shape_j), n=fft_len, dim=dim)
    right = torch.fft.fft(kernel, n=fft_len)
    shape_kernel = [1] * v.ndim
    shape_kernel[dim] = fft_len
    conv = torch.fft.ifft(left * right.reshape(shape_kernel), n=fft_len, dim=dim)
    conv = conv.narrow(dim, n - 1, out_count)
    return conv * c_k.reshape(shape_k)


def _forward_axis(u: torch.Tensor, band: FrequencyBand, pitch: float, dim: int) -> torch.Tensor:
    """Samples of continuous FT / pitch, using centered spatial coordinates."""
    n = u.shape[dim]
    center = n // 2
    idx = torch.arange(n, device=u.device, dtype=torch.float64)
    freqs = band.lower + band.spacing * torch.arange(band.size, device=u.device, dtype=torch.float64)
    mod = torch.exp(-2j * math.pi * band.lower * pitch * idx).to(u.dtype)
    shape = [1] * u.ndim
    shape[dim] = n
    val = _chirp_sum(u * mod.reshape(shape), -pitch * band.spacing, dim=dim, out_count=band.size)
    out_shape = [1] * u.ndim
    out_shape[dim] = band.size
    return val * torch.exp(2j * math.pi * pitch * center * freqs).to(u.dtype).reshape(out_shape)


def _inverse_axis(s: torch.Tensor, band: FrequencyBand, pitch: float, dim: int) -> torch.Tensor:
    """Approximate inverse Fourier integral evaluated on centered spatial grid."""
    n = s.shape[dim]
    center = n // 2
    k = torch.arange(n, device=s.device, dtype=torch.float64)
    x = (torch.arange(n, device=s.device, dtype=torch.float64) - center) * pitch
    pre = torch.exp(-2j * math.pi * band.spacing * pitch * center * k).to(s.dtype)
    shape = [1] * s.ndim
    shape[dim] = n
    val = _chirp_sum(s * pre.reshape(shape), pitch * band.spacing, dim=dim, out_count=n)
    post = torch.exp(2j * math.pi * band.lower * x).to(s.dtype)
    return val * post.reshape(shape) * (pitch * band.spacing)


def shifted_beasm_tile(
    tile: torch.Tensor, *, wavelength: float, z: float, pitch: float,
    shift_x: float, shift_y: float, pad_factor: int = 2,
    band_extended: bool = True,
) -> torch.Tensor:
    """Propagate one input tile to a shifted same-pitch output tile.

    CZT implements the paper's resampled spectrum. Spatial frequencies are
    restricted to the propagating circle, and the 2-D sampling bounds employ
    the paper's independent-axis approximation (pitch >= 2*wavelength).
    """
    if tile.ndim != 2 or tile.shape[0] != tile.shape[1] or not torch.is_complex(tile):
        raise ValueError("tile must be square, two-dimensional, and complex")
    if min(wavelength, z, pitch) <= 0 or not isinstance(pad_factor, int) or pad_factor < 2:
        raise ValueError("positive wavelength/z/pitch and pad_factor>=2 required")
    if pitch < 2 * wavelength:
        raise ValueError("2-D axis-independent approximation requires pitch >= 2*wavelength")
    n = tile.shape[0]
    m = pad_factor * n
    offset = (m - n) // 2
    padded = F.pad(tile, (offset, m-n-offset, offset, m-n-offset))
    bx = _frequency_band(m, pitch, wavelength, z, shift_x, band_extended=band_extended)
    by = _frequency_band(m, pitch, wavelength, z, shift_y, band_extended=band_extended)
    spectrum = _forward_axis(_forward_axis(padded, bx, pitch, 0), by, pitch, 1)
    fx = bx.lower + bx.spacing * torch.arange(m, device=tile.device, dtype=torch.float64)
    fy = by.lower + by.spacing * torch.arange(m, device=tile.device, dtype=torch.float64)
    FX, FY = torch.meshgrid(fx, fy, indexing="ij")
    radicand = wavelength**(-2) - FX.square() - FY.square()
    fz = torch.sqrt(torch.clamp(radicand, min=0.0))
    # Correct shifted ASM phase: shift_x along axis 0, shift_y along axis 1.
    phase = 2 * math.pi * (z * fz + shift_x * FX + shift_y * FY)
    H = torch.exp(1j * phase).to(tile.dtype) * (radicand > 0)
    propagated = _inverse_axis(_inverse_axis(spectrum * H, bx, pitch, 0), by, pitch, 1)
    return propagated[offset:offset+n, offset:offset+n]


class TiledShiftedBEASM(nn.Module):
    """Drop-in forward interface for TiledShiftedAngularSpectrum (unbatched).

    All-to-all tile propagation. Gradient passes through CZT and transfer
    multiplication using torch.autograd. This scales poorly for large N.
    """
    def __init__(self, field_size: int, tile_size: int, wavelength: float,
                 z: float, pitch: float, pad_factor: int = 2,
                 bandlimit: bool = True) -> None:
        super().__init__()
        if field_size <= 0 or tile_size <= 0 or field_size % tile_size:
            raise ValueError("field_size must be divisible by tile_size")
        self.field_size = field_size
        self.tile_size = tile_size
        self.wavelength = wavelength
        self.z = z
        self.pitch = pitch
        self.pad_factor = pad_factor
        # bandlimit parameter retained for compatibility; BEASM uses extended band.
        self.bandlimit = bandlimit

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        if field.shape != (self.field_size, self.field_size) or not torch.is_complex(field):
            raise ValueError("input field shape/dtype mismatch")
        t = self.tile_size
        n_tiles = self.field_size // t
        rows = []
        for r in range(n_tiles):
            pieces = []
            for c in range(n_tiles):
                combined = None
                for a in range(n_tiles):
                    for b in range(n_tiles):
                        contribution = shifted_beasm_tile(
                            field[a*t:(a+1)*t, b*t:(b+1)*t],
                            wavelength=self.wavelength, z=self.z,
                            pitch=self.pitch, shift_x=(r-a)*t*self.pitch,
                            shift_y=(c-b)*t*self.pitch,
                            pad_factor=self.pad_factor,
                        )
                        combined = contribution if combined is None else combined + contribution
                pieces.append(combined)
            rows.append(torch.cat(pieces, dim=1))
        return torch.cat(rows, dim=0)


# Alternative naming mirroring existing code.
TiledShiftedBEAngularSpectrum = TiledShiftedBEASM
