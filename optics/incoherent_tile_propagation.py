"""Matched sequential and batched implementations of linear tiled shifted ASM."""
from itertools import product

import torch
from torch.autograd.function import once_differentiable

from optics._tile_adjoint_fft import (
    TileAdjointFFT, owned_tile_adjoint_inplace, propagate_inplace,
)
from optics.shifted_asm import ShiftedASMBaseTransfer, shifted_asm_transfer_function
from optics.shifted_asm_patch import ShiftedASMPatchPropagator, _validate_geometry
from optics.tile_support import supported_inputs


class _SequentialTilePropagation(torch.autograd.Function):
    """Save geometry only. The adjoint of a fixed linear map needs no input field."""

    @staticmethod
    def forward(ctx, field, propagator, origin):
        ctx.propagator = propagator
        ctx.origin = origin
        return propagator.sequential(field, origin)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        return ctx.propagator.sequential(gradient, ctx.origin, adjoint=True), None, None


class IncoherentTilePropagation(ShiftedASMPatchPropagator):
    """One output patch or a complete grid, with identical transfers in both modes."""

    def __init__(self, *, execution_mode, transfer_phase_dtype=torch.float64,
                 cache_transfer=False, skip_zero=False, **options):
        super().__init__(patch_size=options["tile_size"], allow_partial=True,  **options)
        self.execution_mode = execution_mode
        self.skip_zero = skip_zero
        self.base = (ShiftedASMBaseTransfer(mask_dtype=torch.float32, phase_dtype=transfer_phase_dtype)
                     if self.bandlimit else None)
        self.fft = TileAdjointFFT() if execution_mode == "memory" else None
        n = self.tile_size
        self.origins = tuple(product(range(0, self.field_size, n), repeat=2))
        self.windows = tuple(self._window(origin) for origin in self.origins)
        self.fft_size = self.pad_factor * n
        offset = (self.fft_size - n) // 2
        self.crop = self._window((offset, offset))
        self._transfer_key = None
        self._shift_cache = {}
        self.cache_transfer = cache_transfer
        self._pair_transfer_cache = {}

    def _window(self, origin):
        top, left = origin
        n = self.tile_size
        return slice(top, top+n), slice(left, left+n)

    def input_tiles(self, output_origin):
        if self.skip_zero:
            return supported_inputs(self, output_origin)
        return zip(self.origins, self.windows)

    def _patch_input_origins(self, origin):
        if self.skip_zero:
            return tuple(tile for tile, _ in self.input_tiles(origin))
        return self.origins

    def _transfer(self, shift, value):
        top, left = shift
        options = dict(
            wavelength=self.wavelength, z=self.z, pitch=self.pitch,
            shift_x=top * self.pitch, shift_y=left * self.pitch,
            dtype=value.dtype, device=value.device, mask_type=self.mask_type,
            boundary_weight=self.boundary_weight, mask_delta_pixels=self.mask_delta_pixels,
            nyquist_average=self.nyquist_average,
        )
        if self.base is None:
            with torch.inference_mode(False), torch.no_grad():
                return shifted_asm_transfer_function(self.fft_size, bandlimit=False, **options)
        return self.base.transfer(self.fft_size, **options)

    def _pair_transfer(self, shift, value):
        if not self.cache_transfer:
            return self._transfer(shift, value)

        key = (shift, value.device, value.dtype)

        if key not in self._pair_transfer_cache:
            self._pair_transfer_cache[key] = self._transfer(
                shift, value
            )

        return self._pair_transfer_cache[key]

    def clear_pair_transfer_cache(self):
        self._pair_transfer_cache.clear()

    def tile_pair(self, value, input_origin,
                output_origin, *, adjoint=False):

        shift = (
            output_origin[0] - input_origin[0],
            output_origin[1] - input_origin[1]
        )

        transfer = self._pair_transfer(shift, value)

        if adjoint:
            if self.cache_transfer:
                transfer = transfer.clone()

            return owned_tile_adjoint_inplace(
                value, transfer, self.crop, self.fft
            )

        return propagate_inplace(
            value, transfer, self.crop, self.fft
        )

    def add_pair_forward_and_adjoint(
            self, forward_sum, value, gradient,
            input_origin, output_origin):

        shift = (
            output_origin[0] - input_origin[0],
            output_origin[1] - input_origin[1]
        )

        transfer = self._pair_transfer(shift, value)

        forward_sum.add_(
            propagate_inplace(
                value, transfer, self.crop, self.fft
            )
        )

        if self.cache_transfer:
            transfer = transfer.clone()

        return owned_tile_adjoint_inplace(
            gradient, transfer, self.crop, self.fft
        )

    def sequential(self, value, origin, *, adjoint=False):
        n = self.tile_size
        shape = (self.field_size,)*2 if adjoint or origin is None else (n, n)
        result = value.new_zeros(shape)
        output_origins = self.origins if origin is None else (origin,)
        for output_origin in output_origins:
            output_window = self._window(output_origin) if origin is None else (...,)
            output = value[output_window] if adjoint else result[output_window]
            for input_origin, input_window in self.input_tiles(output_origin):
                if adjoint:
                    result[input_window].add_(self.tile_pair(output, input_origin, output_origin, adjoint=True))
                else:
                    output.add_(self.tile_pair(value[input_window], input_origin, output_origin))
        return result

    def _batched_full(self, fields):
        key = fields.device, fields.dtype
        if key != self._transfer_key:
            self._shift_cache.clear()
            self._transfer_key = key
        n = self.tile_size
        tiles = torch.stack([fields[..., *window] for window in self.windows], dim=-3)
        padded = fields.new_zeros((*tiles.shape[:-2], self.fft_size, self.fft_size))
        padded[..., *self.crop] = tiles
        spectra = torch.fft.fft2(padded)
        outputs = []
        axis = self.field_size // n
        for top, left in self.origins:
            input_origins = self._patch_input_origins((top, left))
            transfers = []
            for input_top, input_left in input_origins:
                shift = top - input_top, left - input_left
                if shift not in self._shift_cache:
                    self._shift_cache[shift] = self._transfer(shift, fields)
                transfers.append(self._shift_cache[shift])
            if len(input_origins) == len(self.origins):
                propagated = torch.fft.ifft2(spectra * torch.stack(transfers))
                outputs.append(propagated[..., *self.crop].sum(dim=-3))
                continue

            # The support bound selects a rectangle of the row-major lattice.
            first_row, first_col = input_origins[0]
            last_row, last_col = input_origins[-1]
            rows = slice(first_row // n, last_row // n + 1)
            cols = slice(first_col // n, last_col // n + 1)
            grid = spectra.unflatten(-3, (axis, axis))
            selected = grid[..., rows, cols, :, :]
            propagated = torch.fft.ifft2(selected.flatten(-4, -3) * torch.stack(transfers))
            # Restore the original reduction shape and strides: the sum
            # kernel can change rounding even for identical cropped values.
            # Only cropped pixels are written; skipped lanes never enter FFT.
            crops = torch.empty_strided((*grid.shape[:-2], n, n), grid.stride(),
                                        dtype=fields.dtype, device=fields.device).zero_()
            crops[..., rows, cols, :, :] = propagated[..., *self.crop].unflatten(-3, selected.shape[-4:-2])
            outputs.append(crops.flatten(-4, -3).sum(dim=-3))
            del crops, propagated
        return (torch.stack(outputs, dim=-3).unflatten(-3, (axis, axis))
                .transpose(-3, -2).flatten(-4, -3).flatten(-2))

    def forward(self, fields, patch_top=None, patch_left=None):
        origin = None if patch_top is None else (patch_top, patch_left)
        if fields.ndim < 2 or fields.shape[-2:] != (self.field_size,)*2 or not fields.is_complex():
            raise ValueError("Expected complex wavefronts with the configured spatial shape")
        if origin is not None:
            _validate_geometry(self.field_size, self.tile_size, self.patch_size,
                               *origin, allow_partial=True)
        if self.execution_mode == "memory":
            if fields.ndim == 2:
                return _SequentialTilePropagation.apply(fields, self, origin)
            return torch.stack([_SequentialTilePropagation.apply(field, self, origin)
                                for field in fields.unbind()])
        if origin is None:
            return self._batched_full(fields)
        return super().forward(fields, *origin, base_transfer=self.base)
