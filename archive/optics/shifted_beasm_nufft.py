"""Autograd-compatible tiled Shift-BEASM using external torchkbnufft.

Place at archive/optics/shifted_beasm_nufft.py; requires torchkbnufft.

This evaluates the SAME discrete extended-band Fourier quadrature as the
reference CZT implementation in archive/optics/shifted_beasm.py, but uses NUFFT
interpolation/adjoint instead of Bluestein convolution. Unlike the 2021 paper's
Type-3 NUFFT, this leverages the uniformly spaced input/output pixel grids:
Type-2-style sampling (KbNufft) + its adjoint (KbNufftAdjoint).

It is a research prototype, not a claimed exact reproduction of all of Zhang
et al.'s 2-D bandwidth formulas. For scientific use, validate against the CZT
reference and a converged diffraction reference at each geometry.

Axis 0 is x and axis 1 is y, as in the existing shifted_beasm.py.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

try:
    import torchkbnufft as tkbn
except ImportError as exc:
    raise ImportError(
        "shifted_beasm_nufft requires torchkbnufft; install with "
        "'python -m pip install torchkbnufft' using the project's venv"
    ) from exc


@dataclass(frozen=True)
class FrequencyBand:
    lower: float
    spacing: float
    size: int


def _frequency_band(m: int, pitch: float, wavelength: float, z: float,
                    shift: float, *, band_extended: bool) -> FrequencyBand:
    """Match the prior CZT module's approximate separable frequency bounds."""
    if not band_extended:
        return FrequencyBand(-0.5 / pitch, 1.0 / (m * pitch), m)
    r = max(1.0, math.sqrt(wavelength * z / (m * pitch * pitch)))
    half_window = r * m * pitch / 2.0

    def directional_limit(displacement: float) -> float:
        return displacement / (wavelength * math.hypot(z, displacement))

    lower = max(directional_limit(shift - half_window), -0.5 / pitch)
    upper = min(directional_limit(shift + half_window), 0.5 / pitch)
    if lower >= upper:
        raise ValueError(f"empty extended bandwidth at shift={shift:g}, z={z:g}")
    return FrequencyBand(lower, (upper - lower) / m, m)


def _complex_dtype(real_dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if real_dtype == torch.float64 else torch.complex64


class ShiftedBEASMNUFFT(nn.Module):
    """One padded input tile -> arbitrary shifted output tile, using external NUFFT.

    Caches frequency trajectories and transfer functions per relative shift.
    Cache is bounded so growing field sizes do not require all-to-all storage.
    Cache values are immutable, non-differentiable geometry tensors.
    """

    def __init__(self, tile_size: int, wavelength: float, z: float,
                 pitch: float, pad_factor: int = 2, band_extended: bool = True,
                 *, cache_size: int = 32, grid_oversamp: float = 2.0,
                 numpoints: int = 6) -> None:
        super().__init__()
        if tile_size < 1 or pad_factor < 2 or min(wavelength, z, pitch) <= 0:
            raise ValueError("positive physical parameters and pad_factor >= 2 required")
        if pitch < 2 * wavelength:
            raise ValueError("axis-independent frequency approximation requires pitch >= 2*wavelength")
        if cache_size < 0 or grid_oversamp < 1.0 or numpoints < 2:
            raise ValueError("invalid cache_size, grid_oversamp or numpoints")
        self.tile_size = int(tile_size)
        self.m = int(tile_size * pad_factor)
        self.wavelength = float(wavelength)
        self.z = float(z)
        self.pitch = float(pitch)
        self.band_extended = bool(band_extended)
        self.cache_size = int(cache_size)
        self._cache: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor, float]] = OrderedDict()
        # n_shift ensures the input/output coordinates are (j - m//2)*pitch.
        common = dict(im_size=(self.m, self.m),
                      grid_size=(int(math.ceil(self.m * grid_oversamp)),) * 2,
                      numpoints=numpoints, n_shift=(self.m // 2, self.m // 2))
        self.nufft = tkbn.KbNufft(**common)
        self.adjoint = tkbn.KbNufftAdjoint(**common)

    def _apply(self, fn):
        # torch.nn.Module.to() / .cpu() / .cuda() change device/dtype.
        self._cache.clear()
        return super()._apply(fn)

    def _geometry(self, shift_x: float, shift_y: float, *, device: torch.device,
                  real_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, float]:
        # Pixel offsets are exact integers in the tile-grid use case.
        key = (round(shift_x / self.pitch, 8), round(shift_y / self.pitch, 8),
               str(device), real_dtype)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        m = self.m
        bx = _frequency_band(m, self.pitch, self.wavelength, self.z,
                             shift_x, band_extended=self.band_extended)
        by = _frequency_band(m, self.pitch, self.wavelength, self.z,
                             shift_y, band_extended=self.band_extended)
        # Generate H in double precision to limit accumulated phase errors.
        fx = bx.lower + bx.spacing * torch.arange(m, dtype=torch.float64, device=device)
        fy = by.lower + by.spacing * torch.arange(m, dtype=torch.float64, device=device)
        FX, FY = torch.meshgrid(fx, fy, indexing="ij")
        radicand = 1.0 / self.wavelength**2 - FX.square() - FY.square()
        fz = torch.sqrt(radicand.clamp(min=0.0))
        phase = 2.0 * math.pi * (self.z * fz + shift_x * FX + shift_y * FY)
        transfer = torch.exp(1j * torch.remainder(phase, 2.0 * math.pi))
        transfer = (transfer * (radicand > 0)).to(_complex_dtype(real_dtype))
        # torchkbnufft omega is angular frequency in rad / voxel.
        omega = torch.stack((2.0 * math.pi * self.pitch * FX.reshape(-1),
                             2.0 * math.pi * self.pitch * FY.reshape(-1)), dim=0)
        omega = omega.to(real_dtype).contiguous()
        # NUFFT adjoint performs a frequency sample SUM, not the continuous
        # inverse FT integral. Multiply by df_x*df_y*pitch² to match CZT.
        quadrature_weight = (self.pitch * bx.spacing) * (self.pitch * by.spacing)
        result = (omega, transfer.reshape(1, 1, -1).contiguous(), quadrature_weight)
        if self.cache_size:
            self._cache[key] = result
            if len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return result

    def forward(self, tile: torch.Tensor, shift_x: float, shift_y: float) -> torch.Tensor:
        if tile.ndim != 2 or tile.shape != (self.tile_size, self.tile_size):
            raise ValueError("tile must be square and match tile_size")
        if tile.dtype not in (torch.complex64, torch.complex128):
            raise TypeError("tile must have complex64 or complex128 dtype")
        rdtype = torch.float64 if tile.dtype == torch.complex128 else torch.float32
        omega, transfer, weight = self._geometry(
            float(shift_x), float(shift_y), device=tile.device, real_dtype=rdtype)
        m, t = self.m, self.tile_size
        offset = (m - t) // 2
        padded = F.pad(tile, (offset, m-t-offset, offset, m-t-offset))
        spectrum = self.nufft(padded[None, None], omega)
        output = self.adjoint(spectrum * transfer, omega) * weight
        return output[0, 0, offset:offset+t, offset:offset+t]


class TiledShiftedBEASM(nn.Module):
    """Drop-in for existing inverseAwithtile.py propagation.

    All input tiles -> all output tiles. No full-field loss outside this module;
    the caller controls optimization and measurements.
    """

    def __init__(self, field_size: int, tile_size: int, wavelength: float,
                 z: float, pitch: float, pad_factor: int = 2,
                 bandlimit: bool = True, *, cache_size: int = 32,
                 grid_oversamp: float = 2.0, numpoints: int = 6) -> None:
        super().__init__()
        if field_size <= 0 or tile_size <= 0 or field_size % tile_size:
            raise ValueError("field_size must be divisible by tile_size")
        self.field_size = int(field_size)
        self.tile_size = int(tile_size)
        # API compatibility: in BEASM bandlimit=True enables band extension.
        self.bandlimit = bool(bandlimit)
        self.propagator = ShiftedBEASMNUFFT(
            tile_size, wavelength, z, pitch, pad_factor,
            band_extended=bandlimit, cache_size=cache_size,
            grid_oversamp=grid_oversamp, numpoints=numpoints,
        )
        self.pitch = pitch

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        if field.shape != (self.field_size, self.field_size) or not torch.is_complex(field):
            raise ValueError("field shape or dtype mismatch")
        t, k = self.tile_size, self.field_size // self.tile_size
        rows = []
        for r in range(k):
            pieces = []
            for c in range(k):
                accumulated = None
                for a in range(k):
                    for b in range(k):
                        contribution = self.propagator(
                            field[a*t:(a+1)*t, b*t:(b+1)*t],
                            (r-a)*t*self.pitch, (c-b)*t*self.pitch,
                        )
                        accumulated = contribution if accumulated is None else accumulated + contribution
                pieces.append(accumulated)
            rows.append(torch.cat(pieces, dim=1))
        return torch.cat(rows, dim=0)


TiledShiftedBEAngularSpectrum = TiledShiftedBEASM
