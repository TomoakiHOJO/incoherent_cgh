"""Shifted-ASM propagation from a tiled field to one arbitrary patch."""

from __future__ import annotations

import torch
from torch import nn

from optics.shifted_asm import shifted_asm_tile, validate_shifted_asm_mask_options


def _validate_geometry(
    field_size: int,
    tile_size: int,
    patch_size: int,
    patch_top: int,
    patch_left: int,
    *,
    allow_partial: bool = False,
) -> None:
    if field_size <= 0 or tile_size <= 0 or patch_size <= 0:
        raise ValueError("field_size, tile_size, and patch_size must be positive")
    if field_size % tile_size != 0:
        raise ValueError("tile_size must divide field_size")
    if patch_size != tile_size:
        raise ValueError(
            "only patch_size == tile_size is currently supported"
        )
    if not isinstance(patch_top, int) or not isinstance(patch_left, int):
        raise TypeError("patch_top and patch_left must be integers")
    minimum = 1 - patch_size if allow_partial else 0
    maximum = field_size - 1 if allow_partial else field_size - patch_size
    if not minimum <= patch_top <= maximum or not minimum <= patch_left <= maximum:
        raise ValueError(
            "patch origin must satisfy "
            f"{minimum} <= top,left <= {maximum}; got {(patch_top, patch_left)}"
        )


def propagate_to_patch(
    field: torch.Tensor,
    patch_top: int,
    patch_left: int,
    *,
    tile_size: int,
    patch_size: int,
    wavelength: float,
    z: float,
    pitch: float,
    pad_factor: int = 2,
    bandlimit: bool = True,
    mask_type: str = "hard",
    boundary_weight: float = 0.5,
    mask_delta_pixels: float = 16.0,
    nyquist_average: bool = False,
    allow_partial: bool = False,
) -> torch.Tensor:
    r"""Coherently propagate all input tiles to one output patch.

    For an input tile whose pixel origin is ``(input_top, input_left)``,
    :func:`shifted_asm_tile` receives
    :math:`\Delta x=(patch\_top-input\_top)pitch` and
    :math:`\Delta y=(patch\_left-input\_left)pitch`.  Axis 0 therefore maps
    to ``shift_x`` and axis 1 maps to ``shift_y``, matching
    :mod:`optics.shifted_asm`.

    Contributions remain complex until the coherent sum is complete.  The
    out-of-place additions preserve the PyTorch graph for every input tile.
    With ``allow_partial=True``, the requested patch may extend beyond the
    output field, but must overlap it. Its original top/left coordinate is
    retained for the shifted propagation; no coordinate clipping occurs.
    """
    if field.ndim != 2 or field.shape[0] != field.shape[1]:
        raise ValueError("field must be a square 2D tensor")
    if not torch.is_complex(field):
        raise TypeError("field must be complex")
    field_size = field.shape[0]
    _validate_geometry(
        field_size,
        tile_size,
        patch_size,
        patch_top,
        patch_left,
        allow_partial=allow_partial,
    )

    output_patch: torch.Tensor | None = None
    for input_top in range(0, field_size, tile_size):
        for input_left in range(0, field_size, tile_size):
            input_tile = field[
                input_top:input_top + tile_size,
                input_left:input_left + tile_size,
            ]
            contribution = shifted_asm_tile(
                input_tile,
                wavelength=wavelength,
                z=z,
                pitch=pitch,
                shift_x=(patch_top - input_top) * pitch,
                shift_y=(patch_left - input_left) * pitch,
                pad_factor=pad_factor,
                bandlimit=bandlimit,
                mask_type=mask_type,
                boundary_weight=boundary_weight,
                mask_delta_pixels=mask_delta_pixels,
                nyquist_average=nyquist_average,
            )
            output_patch = (
                contribution
                if output_patch is None
                else output_patch + contribution
            )

    if output_patch is None:
        raise AssertionError("validated geometry produced no input tiles")
    return output_patch


class ShiftedASMPatchPropagator(nn.Module):
    """Differentiable propagator from a full tiled field to one patch."""

    def __init__(
        self,
        field_size: int,
        tile_size: int,
        patch_size: int,
        wavelength: float,
        z: float,
        pitch: float,
        pad_factor: int = 2,
        bandlimit: bool = True,
        *,
        mask_type: str = "hard",
        boundary_weight: float = 0.5,
        mask_delta_pixels: float = 16.0,
        nyquist_average: bool = False,
        allow_partial: bool = False,
    ) -> None:
        super().__init__()
        _validate_geometry(field_size, tile_size, patch_size, 0, 0)
        if wavelength <= 0 or z <= 0 or pitch <= 0:
            raise ValueError("wavelength, z, and pitch must be positive")
        if not isinstance(pad_factor, int) or pad_factor < 1:
            raise ValueError("pad_factor must be an integer >= 1")
        if bandlimit:
            validate_shifted_asm_mask_options(
                mask_type, boundary_weight, mask_delta_pixels,
                nyquist_average=nyquist_average,
            )
        self.field_size = field_size
        self.tile_size = tile_size
        self.patch_size = patch_size
        self.wavelength = wavelength
        self.z = z
        self.pitch = pitch
        self.pad_factor = pad_factor
        self.bandlimit = bandlimit
        self.mask_type = mask_type
        self.boundary_weight = boundary_weight
        self.mask_delta_pixels = mask_delta_pixels
        self.nyquist_average = nyquist_average
        self.allow_partial = allow_partial

    def forward(
        self,
        field: torch.Tensor,
        patch_top: int,
        patch_left: int,
    ) -> torch.Tensor:
        """Propagate ``field`` to the requested pixel-aligned patch."""
        expected = (self.field_size, self.field_size)
        if tuple(field.shape) != expected:
            raise ValueError(
                f"field must have shape {expected}, got {tuple(field.shape)}"
            )
        return propagate_to_patch(
            field,
            patch_top,
            patch_left,
            tile_size=self.tile_size,
            patch_size=self.patch_size,
            wavelength=self.wavelength,
            z=self.z,
            pitch=self.pitch,
            pad_factor=self.pad_factor,
            bandlimit=self.bandlimit,
            mask_type=self.mask_type,
            boundary_weight=self.boundary_weight,
            mask_delta_pixels=self.mask_delta_pixels,
            nyquist_average=self.nyquist_average,
            allow_partial=self.allow_partial,
        )
