"""Shifted-ASM propagation from a tiled field to one arbitrary patch."""

from __future__ import annotations

from itertools import product

import torch
from torch import nn

from optics.shifted_asm import (
    ShiftedASMBaseTransfer, shifted_asm_tile, shifted_asm_transfer_function, validate_shifted_asm_mask_options,
)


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
    """Propagate (..., N, N) fields using one bounded, shared patch-transfer cache."""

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
        self.register_buffer("_cached_transfers", torch.empty(0), persistent=False)
        self._cache_key = None

    def clear_cache(self) -> None:
        """Release the last patch's transfer functions without changing geometry."""
        self._cached_transfers = self._cached_transfers.new_empty(0)
        self._cache_key = None

    def _patch_input_origins(self, origin):
        axis = range(0, self.field_size, self.tile_size)
        return tuple(product(axis, repeat=2))

    def _transfers(self, field, patch_top, patch_left, base_transfer=None, *, input_origins=None):
        if input_origins is None:
            input_origins = self._patch_input_origins((patch_top, patch_left))
        key = (patch_top, patch_left, input_origins, field.device, field.dtype,
               self.field_size, self.tile_size, self.patch_size, self.wavelength,
               self.z, self.pitch, self.pad_factor, self.bandlimit, self.mask_type,
               self.boundary_weight, self.mask_delta_pixels, self.nyquist_average, base_transfer)
        if (key != self._cache_key or self._cached_transfers.device != field.device
                or self._cached_transfers.dtype != field.dtype):
            # Drop the module's reference first. A pending backward still owns
            # any old transfer views it needs, so build a fresh buffer.
            self.clear_cache()
            tile_size = self.tile_size
            fft_size = self.pad_factor * tile_size
            if base_transfer is None:
                build_transfer = shifted_asm_transfer_function
                bandlimit_option = {"bandlimit": self.bandlimit}
            else:
                if not self.bandlimit:
                    raise ValueError("the base transfer requires band limiting")
                build_transfer = base_transfer.transfer
                bandlimit_option = {}
            # A cache built during inference must also be safe for later backward.
            with torch.inference_mode(False), torch.no_grad():
                transfers = field.new_empty((len(input_origins), fft_size, fft_size))
                for index, (top, left) in enumerate(input_origins):
                    transfers[index].copy_(build_transfer(
                        fft_size, wavelength=self.wavelength, z=self.z,
                        pitch=self.pitch,
                        shift_x=(patch_top - top) * self.pitch,
                        shift_y=(patch_left - left) * self.pitch,
                        dtype=field.dtype, device=field.device,
                        **bandlimit_option, mask_type=self.mask_type,
                        boundary_weight=self.boundary_weight,
                        mask_delta_pixels=self.mask_delta_pixels,
                        nyquist_average=self.nyquist_average,
                    ))
                self._cached_transfers = transfers
            self._cache_key = key
        return self._cached_transfers

    def forward(
        self,
        field: torch.Tensor,
        patch_top: int,
        patch_left: int,
        *,
        base_transfer: ShiftedASMBaseTransfer | None = None,
    ) -> torch.Tensor:
        """Share transfer functions across leading wavefront dimensions and calls."""
        expected = (self.field_size, self.field_size)
        if field.ndim < 2 or tuple(field.shape[-2:]) != expected:
            raise ValueError(
                f"field must have spatial shape {expected}, got {tuple(field.shape)}"
            )
        if not torch.is_complex(field):
            raise TypeError("field must be complex")
        _validate_geometry(self.field_size, self.tile_size, self.patch_size,
                           patch_top, patch_left, allow_partial=self.allow_partial)
        n = self.tile_size
        input_origins = self._patch_input_origins((patch_top, patch_left))
        if not input_origins:
            # Keep a differentiable zero patch when every transfer vanishes.
            return field[..., :n, :n].clone().zero_()
        transfers = self._transfers(field, patch_top, patch_left, base_transfer,
                                    input_origins=input_origins)
        m = self.pad_factor * n
        offset = (m - n) // 2
        result = None
        # Retain the original coherent summation order across input tiles.
        # FFTs batch all leading wavefront dimensions, sharing the same H.
        for index, (top, left) in enumerate(input_origins):
            padded = field.new_zeros((*field.shape[:-2], m, m))
            padded[..., offset:offset+n, offset:offset+n] = field[..., top:top+n, left:left+n]
            propagated = torch.fft.ifft2(torch.fft.fft2(padded) * transfers[index])
            contribution = propagated[..., offset:offset+n, offset:offset+n]
            result = contribution if result is None else result + contribution
        return result
