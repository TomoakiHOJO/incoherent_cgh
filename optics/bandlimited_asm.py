"""Full-window ASM with the existing shifted-ASM mask evaluated at zero shift."""
from __future__ import annotations

import math
from numbers import Real
from types import SimpleNamespace

import torch

from optics.propagation import AngularSpectrum
from optics.shifted_asm import shifted_asm_transfer_function


class BandLimitedAngularSpectrum(AngularSpectrum):
    """Propagate a square field, with optional phase-gradient band limiting.

    Padding and central cropping are inherited from ``AngularSpectrum``.
    The mask uses the *full padded window*, never the tile width, with
    shift_x=shift_y=0. Transfer phase is evaluated in float64 before casting
    to ``dtype``. ``bandlimit=False`` provides a matching unmasked control.
    Leading wavefront dimensions are supported by the inherited forward.

    The soft mask uses the existing centered transition (1/2 at the
    phase-gradient boundary), with width in pitch units, not frequency bins.
    Band limiting can discard physical spectral content. It does not make
    a small padded window universally equivalent to a converged large one.
    """

    def __init__(self, field_size: int, wavelength: float, z: float,
                 pitch: float, pad_factor: int = 2, *, bandlimit: bool = True,
                 mask_type: str = "soft", boundary_weight: float = 0.5,
                 mask_delta_pixels: float = 16.0, nyquist_average: bool = True,
                 dtype: torch.dtype = torch.complex64,
                 device: torch.device | str | None = None):
        for name, value in (("field_size", field_size), ("pad_factor", pad_factor)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        for name, value in (("wavelength", wavelength), ("z", z), ("pitch", pitch)):
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")
        if dtype not in (torch.complex64, torch.complex128):
            raise ValueError("dtype must be complex64 or complex128")
        self.bandlimit = bandlimit
        self.mask_type = mask_type
        self.boundary_weight = boundary_weight
        self.mask_delta_pixels = mask_delta_pixels
        self.nyquist_average = nyquist_average
        self.transfer_dtype = dtype
        self.transfer_device = device
        cfg = SimpleNamespace(nx=field_size, ny=field_size, lambdas=wavelength)
        super().__init__(cfg, z, pitch, pitch, pad_factor)

    def _make_otf(self):
        return shifted_asm_transfer_function(
            self.cfg.nx * self.pad_factor, wavelength=self.cfg.lambdas,
            z=self.z, pitch=self.pitch_x, shift_x=0, shift_y=0,
            dtype=self.transfer_dtype, device=self.transfer_device,
            bandlimit=self.bandlimit, mask_type=self.mask_type,
            boundary_weight=self.boundary_weight,
            mask_delta_pixels=self.mask_delta_pixels,
            nyquist_average=self.nyquist_average,
        )
