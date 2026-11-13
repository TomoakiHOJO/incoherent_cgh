"""Coherent patch-MSE gradients with one input-tile graph at a time."""
from __future__ import annotations

import torch

from optics.image_utils import overlapping_patch_mse
from optics.shifted_asm import (
    ShiftedASMBaseTransfer, center_pad_shifted_asm_tile, shifted_asm_tile,
)
from optics.shifted_asm_patch import ShiftedASMPatchPropagator, _validate_geometry


class RecomputedPatchMSE:
    """Recompute each contribution with the gradient of the coherent sum.

    An optimizer should step only after all tile gradients have accumulated.
    The default builds one transfer function at a time in both passes.
    With band limiting, cache_base_transfer reuses the unshifted propagation
    factor while rebuilding the phase ramps and mask for each tile.
    """

    def __init__(
        self, propagation: ShiftedASMPatchPropagator, *,
        cache_transfers: bool = False, cache_base_transfer: bool = False,
    ):
        if cache_base_transfer and (cache_transfers or not propagation.bandlimit):
            raise ValueError("the base cache requires band limiting and no per-patch cache")
        self.base_transfer = ShiftedASMBaseTransfer() if cache_base_transfer else None
        self.propagation = propagation
        self.cache_transfers = cache_transfers
        tile = propagation.tile_size
        size = propagation.field_size
        self.origins = tuple(
            (top, left) for top in range(0, size, tile) for left in range(0, size, tile)
        )

    def _tile(self, field, origin, top, left, transfer=None):
        op = self.propagation
        if transfer is None and self.base_transfer is not None:
            transfer = self.base_transfer.transfer(
                op.pad_factor * op.tile_size, wavelength=op.wavelength, z=op.z,
                pitch=op.pitch, shift_x=(origin[0] - top) * op.pitch,
                shift_y=(origin[1] - left) * op.pitch, dtype=field.dtype,
                device=field.device, mask_type=op.mask_type,
                boundary_weight=op.boundary_weight, mask_delta_pixels=op.mask_delta_pixels,
                nyquist_average=op.nyquist_average,
            )
        if transfer is None:
            return shifted_asm_tile(
                field, wavelength=op.wavelength, z=op.z, pitch=op.pitch,
                shift_x=(origin[0] - top) * op.pitch, shift_y=(origin[1] - left) * op.pitch,
                pad_factor=op.pad_factor, bandlimit=op.bandlimit, mask_type=op.mask_type,
                boundary_weight=op.boundary_weight, mask_delta_pixels=op.mask_delta_pixels,
                nyquist_average=op.nyquist_average,
            )
        padded, offset = center_pad_shifted_asm_tile(field, op.pad_factor)
        propagated = torch.fft.ifft2(torch.fft.fft2(padded) * transfer)
        end = offset + op.tile_size
        return propagated[offset:end, offset:end]

    def forward_loss(self, phase, log_amplitude, target, origin):
        """Return the loss and its complex gradient at the selected output patch."""
        op = self.propagation
        expected = (op.field_size, op.field_size)
        if phase.shape != expected or target.shape != expected:
            raise ValueError(f"phase and target must have shape {expected}")
        if phase.dtype not in (torch.float32, torch.float64) or torch.is_complex(target):
            raise TypeError("phase must be float32 or float64 and target must be real")
        if log_amplitude.ndim != 0 or log_amplitude.dtype != phase.dtype:
            raise ValueError("log amplitude must be a scalar with the phase dtype")
        if phase.device != log_amplitude.device or phase.device != target.device:
            raise ValueError("phase, log amplitude and target must share a device")
        _validate_geometry(op.field_size, op.tile_size, op.patch_size, *origin,
                           allow_partial=op.allow_partial)

        with torch.no_grad():
            amplitude = log_amplitude.exp()
            if self.cache_transfers:
                output = op(amplitude * torch.exp(1j * phase), *origin)
            else:
                if op._cached_transfers.numel():
                    op.clear_cache()
                tile = op.tile_size
                dtype = torch.complex64 if phase.dtype == torch.float32 else torch.complex128
                output = torch.zeros((tile, tile), dtype=dtype, device=phase.device)
                for top, left in self.origins:
                    field = amplitude * torch.exp(1j * phase[top:top+tile, left:left+tile])
                    output.add_(self._tile(field, origin, top, left))
        with torch.enable_grad():
            leaf = output.detach().requires_grad_()
            loss = overlapping_patch_mse(leaf.abs().square(), target.detach(), *origin)
            (gradient,) = torch.autograd.grad(loss, leaf)
        return loss.detach(), gradient

    @torch.enable_grad()
    def backward(self, phase, log_amplitude, origin, output_gradient):
        """Accumulate gradients in the phase and scalar log-amplitude leaves."""
        if not (phase.is_leaf and phase.requires_grad and
                log_amplitude.is_leaf and log_amplitude.requires_grad):
            raise ValueError("phase and log amplitude must be trainable leaf tensors")
        op = self.propagation
        tile = op.tile_size
        if output_gradient.shape != (tile, tile):
            raise ValueError("output gradient must have the output patch shape")
        gradient = output_gradient.detach()
        transfers = op._transfers(gradient, *origin) if self.cache_transfers else None
        if phase.grad is None:
            phase.grad = torch.zeros_like(phase)
        for index, (top, left) in enumerate(self.origins):
            window = (slice(top, top+tile), slice(left, left+tile))
            tile_phase = phase[window].detach().requires_grad_()
            field = log_amplitude.exp() * torch.exp(1j * tile_phase)
            transfer = None if transfers is None else transfers[index]
            contribution = self._tile(field, origin, top, left, transfer)
            contribution.backward(gradient)
            phase.grad[window].add_(tile_phase.grad)
            # A crop is a view of the full padded IFFT storage.
            del contribution, field, tile_phase

    def loss_backward(self, phase, log_amplitude, target, origin):
        loss, gradient = self.forward_loss(phase, log_amplitude, target, origin)
        self.backward(phase, log_amplitude, origin, gradient)
        return loss
