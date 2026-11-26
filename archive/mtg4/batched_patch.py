"""Batched execution of the existing legacy tiled/patched optical model.

Transfers are taken from the reference operators unchanged. Linearity moves
coherent input-tile summation before IFFT; no mask or sampling rule changes.
This is an accuracy/speed path, separate from memory comparison benchmarks.
"""
import torch
from torch import nn
from optics.incoherent import screen_mse_terms
from optics.incoherent_subsampled import SubsampledIncoherentPropagation


class BatchedLegacyIncoherentPatch(nn.Module):
    def __init__(self, reference, *, zh):
        super().__init__()
        self.reference = reference
        legacy = reference.ph.propagation
        patch = reference.screens['Z1'].patch
        self.core = SubsampledIncoherentPropagation(
            legacy.field_size, legacy.tile_size, patch.wavelength, patch.pitch,
            zh, patch.z, mask_type=legacy.mask_type,
            mask_delta_pixels=legacy.mask_delta_pixels,
            boundary_weight=legacy.boundary_weight, nyquist_average=legacy.nyquist_average)
        self.register_buffer('zh_transfers', legacy.transfer_functions.transpose(0, 1).contiguous())
        self.shape = reference.shape

    def complex_fields(self, amplitude, phase, waves, origin):
        if waves.ndim != 3 or waves.shape[-2:] != self.shape:
            raise ValueError('Expected batched full-window wavefronts')
        core = self.core
        inputs = core._as_tiles(amplitude * waves)
        phase_input = core._propagate(inputs, self.zh_transfers, core.zh)
        modulated = phase_input * torch.exp(1j * core._as_tiles(phase))
        # Reuse the exact legacy arbitrary-patch transfer generator and cache.
        transfer = self.reference.screens['Z1'].patch._transfers(waves, *origin)
        return core._propagate(modulated, transfer.unsqueeze(1), core.screen).squeeze(1)

    def forward(self, amplitude, phase, waves, origin):
        return self.complex_fields(amplitude, phase, waves, origin).abs().square().mean(0)


def batched_patch_gradient(model, amplitude, phase, waves, target, origin, *, scale):
    """Differentiate one wave-averaged output patch, checking finite intermediates."""
    intensity = model(amplitude, phase, waves, origin)
    loss = screen_mse_terms(intensity, target, origin, scale=scale)[0]
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("Nonfinite loss")
    loss.backward()
    if not all(bool(torch.isfinite(value.grad).all()) for value in (amplitude, phase)):
        raise RuntimeError("Nonfinite gradient")
    return loss, intensity
