"""Sequential, differentiable all-to-all shifted ASM.

Place in optics/tiled_shifted_asm_sequential.py. Unlike the batched
TiledShiftedAngularSpectrum, there is no K x K transfer-function buffer and
no simultaneous K x K stack of propagated fields. Each pair is evaluated in
turn, with its contribution added to the current output tile.

This is ordinary torch autograd, NOT a custom backward or out-of-core method.
The autograd graph can still retain data from all tile-pair operations until
backward(), so memory scaling must be measured rather than assumed.
"""
from __future__ import annotations

import torch
from torch import nn

from optics.shifted_asm import shifted_asm_tile, validate_shifted_asm_mask_options


class SequentialTiledShiftedAngularSpectrum(nn.Module):
    def __init__(
        self,
        field_size: int,
        tile_size: int,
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
    ) -> None:
        super().__init__()
        if field_size < 1 or tile_size < 1 or field_size % tile_size:
            raise ValueError("field_size must be divisible by positive tile_size")
        if wavelength <= 0 or z <= 0 or pitch <= 0 or pad_factor < 1:
            raise ValueError("invalid propagation parameters")
        if bandlimit:
            validate_shifted_asm_mask_options(
                mask_type, boundary_weight, mask_delta_pixels,
                nyquist_average=nyquist_average,
            )
        self.field_size = field_size
        self.tile_size = tile_size
        self.wavelength = wavelength
        self.z = z
        self.pitch = pitch
        self.pad_factor = pad_factor
        self.bandlimit = bandlimit
        self.mask_type = mask_type
        self.boundary_weight = boundary_weight
        self.mask_delta_pixels = mask_delta_pixels
        self.nyquist_average = nyquist_average

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        n = self.field_size
        t = self.tile_size
        if field.ndim != 2 or field.shape != (n, n):
            raise ValueError(f"field must have shape {(n, n)}")
        if not torch.is_complex(field):
            raise TypeError("field must be complex")

        count = n // t
        rows = []
        for output_row in range(count):
            columns = []
            for output_col in range(count):
                accumulator = None
                for input_row in range(count):
                    for input_col in range(count):
                        input_tile = field[
                            input_row * t:(input_row + 1) * t,
                            input_col * t:(input_col + 1) * t,
                        ]
                        contribution = shifted_asm_tile(
                            input_tile,
                            wavelength=self.wavelength,
                            z=self.z,
                            pitch=self.pitch,
                            shift_x=(output_row - input_row) * t * self.pitch,
                            shift_y=(output_col - input_col) * t * self.pitch,
                            pad_factor=self.pad_factor,
                            bandlimit=self.bandlimit,
                            mask_type=self.mask_type,
                            boundary_weight=self.boundary_weight,
                            mask_delta_pixels=self.mask_delta_pixels,
                            nyquist_average=self.nyquist_average,
                        )
                        # Out-of-place addition preserves differentiability.
                        # Do not detach, use no_grad, or copy via assignment.
                        accumulator = (
                            contribution if accumulator is None
                            else accumulator + contribution
                        )
                columns.append(accumulator)
            rows.append(torch.cat(columns, dim=1))
        return torch.cat(rows, dim=0)
