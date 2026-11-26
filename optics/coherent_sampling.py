"""Unbiased coherent intensity-MSE from independent input-tile masks.

The incident field is deterministic. Mask estimates z_r=(Q/k) P(mask_r*u)
have E[z_r]=P(u), including k=1. Distinct-mask second/fourth products estimate
|P(u)|^2 and |P(u)|^4 without the mask-variance penalty of a plug-in MSE.
"""
import math
from types import SimpleNamespace

import torch
from torch import nn

from optics.propagation import AngularSpectrum
from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.incoherent_phase_estimators import residual_u_statistic
from optics.incoherent_sampling_moments import unbiased_subset_intensity


def coherent_mask_moments(fields):
    """Second/fourth ordered distinct-index U moments, O(B * pixels).

    The complex128/float64 *statistical* reductions limit cancellation. Optical
    propagation retains its own precision. No negative estimate is clamped.
    """
    if not fields.is_complex() or fields.ndim < 2 or len(fields) < 4:
        raise ValueError('Need at least4 independent complex-field estimates')
    b = len(fields)
    z = fields.to(torch.complex128)
    power = z.abs().square()
    s = z.sum(0)
    s11 = power.sum(0)
    s20 = z.square().sum(0)
    s21 = (z * power).sum(0)
    s22 = power.square().sum(0)
    sabs = s.abs().square()
    second = (sabs - s11) / (b * (b-1))
    fourth = (sabs.square() - 2*(s20*s.conj().square()).real - 4*s11*sabs
              + s20.abs().square() + 2*s11.square()
              + 8*(s21*s.conj()).real - 6*s22) / (b*(b-1)*(b-2)*(b-3))
    return second, fourth


def coherent_unbiased_mse(fields, target):
    if fields.shape[1:] != target.shape:
        raise ValueError('Expected [B, ...target.shape] field estimates')
    second, fourth = coherent_mask_moments(fields)
    target = target.to(torch.float64)
    return (fourth - 2*target*second + target.square()).mean()


class CoherentTileMaskEstimator(nn.Module):
    """One phase hologram, fixed coherent incidence, full screen at distance z.

    Tile contributions are shared among masks by linearity. Only the union of
    selected tiles is propagated. This is a speed path, not a memory benchmark.
    Full-k loss uses one deterministic full-field propagation instead of repeats.
    """
    def __init__(self, n=256, tile_size=64, wavelength=633e-9, pitch=1e-5, z=.05,
                 *, propagation='asm', pad_factor=2, mask_halfwidth=None,
                 field_batch=16, device='cpu'):
        super().__init__()
        if n < 1 or tile_size < 1 or n % tile_size or field_batch < 1:
            raise ValueError('Need T dividing N and positive field_batch')
        if propagation not in ('asm', 'shifted') or pad_factor != 2:
            raise ValueError('Need asm/shifted and padding2')
        self.n, self.tile_size, self.total_tiles = n, tile_size, (n//tile_size)**2
        self.propagation, self.field_batch = propagation, field_batch
        self.reference = AngularSpectrum(SimpleNamespace(nx=n, ny=n, lambdas=wavelength),
            z, pitch, pitch, pad_factor, transfer_phase_dtype=torch.float32)
        self.shifted = (IncoherentTilePropagation(execution_mode='speed',
            transfer_phase_dtype=torch.float32, field_size=n, tile_size=tile_size,
            wavelength=wavelength, pitch=pitch, z=z, pad_factor=pad_factor,
            bandlimit=True, mask_type='soft', boundary_weight=.5,
            mask_delta_pixels=tile_size/4 if mask_halfwidth is None else mask_halfwidth,
            nyquist_average=True) if propagation == 'shifted' else None)
        axis = n//tile_size
        masks = torch.eye(self.total_tiles, dtype=torch.bool).reshape(self.total_tiles, axis, axis)
        self.register_buffer('tile_masks', masks.repeat_interleave(tile_size, -2).repeat_interleave(tile_size, -1))
        self.counts = dict(training_forward=0, training_adjoint=0, evaluation_forward=0)
        self.to(device)

    def _propagate(self, field, *, evaluation=False):
        count = math.prod(field.shape[:-2])
        self.counts['evaluation_forward' if evaluation else 'training_forward'] += count
        operator = self.reference if evaluation or self.shifted is None else self.shifted
        result = operator(field).contiguous()
        if result.requires_grad and not evaluation:
            def adjoint(gradient):
                self.counts['training_adjoint'] += count
                return gradient
            result.register_hook(adjoint)
        return result

    def field(self, phase, log_amplitude=None):
        if phase.shape != (self.n, self.n):
            raise ValueError('Phase has the wrong shape')
        value = torch.exp(1j*phase)
        return value if log_amplitude is None else value*log_amplitude.exp()

    def _ids(self, phase, selected):
        ids = torch.as_tensor(selected, dtype=torch.long, device=phase.device)
        if ids.ndim != 2 or len(ids) < 1 or not 1 <= ids.shape[1] <= self.total_tiles:
            raise ValueError('Need [independent_masks, retained_tiles] IDs')
        if bool(((ids < 0) | (ids >= self.total_tiles)).any()) or bool((ids.sort(1).values.diff(dim=1) == 0).any()):
            raise ValueError('Each mask must contain distinct valid tile IDs')
        return ids

    def field_estimates(self, phase, selected, log_amplitude=None):
        return self._field_estimates(phase, self._ids(phase, selected), log_amplitude)

    def _field_estimates(self, phase, ids, log_amplitude):
        unique, inverse = ids.flatten().unique(sorted=True, return_inverse=True)
        masked = self.field(phase, log_amplitude)[None]*self.tile_masks[unique]
        contributions = torch.cat([self._propagate(chunk) for chunk in masked.split(self.field_batch)])
        weights = torch.zeros((len(ids), len(unique)), device=phase.device, dtype=phase.dtype)
        weights.scatter_(1, inverse.reshape_as(ids), self.total_tiles/ids.shape[1])
        return (weights.to(contributions.dtype) @ contributions.flatten(1)).reshape(len(ids), self.n, self.n)

    def objective(self, phase, target, selected, log_amplitude=None):
        ids = self._ids(phase, selected)
        if ids.shape[1] == self.total_tiles:
            # A full mask is deterministic; its exact MSE is already unbiased.
            image = self._propagate(self.field(phase, log_amplitude)).abs().square()
            return (image.to(torch.float64)-target).square().mean()
        return coherent_unbiased_mse(self._field_estimates(phase, ids, log_amplitude), target)

    def corrected_intensity_estimates(self, phase, selected, log_amplitude=None, *,
                                      share_tile_fields=False):
        """Self/interference corrected intensities, one per independent mask.

        This is separate from the complex-field fourth-moment experiment.
        With sharing disabled, exactly B*k input-tile fields are propagated,
        even if different masks select the same tile. This gives an equal
        *actual* propagation budget when B*updates is fixed. All differentiable
        contributions remain in the graph until the one global loss/backward.
        """
        ids = self._ids(phase, selected)
        b, k = ids.shape
        if k < 2:raise ValueError('Self/interference correction needs k>=2')
        incident = self.field(phase, log_amplitude)
        if share_tile_fields:
            unique, inverse = ids.flatten().unique(sorted=True, return_inverse=True)
            masked = incident[None]*self.tile_masks[unique]
            outputs = torch.cat([self._propagate(chunk) for chunk in masked.split(self.field_batch)])
            fields = outputs[inverse].reshape(b, k, self.n, self.n)
        else:
            masked = (incident[None, None]*self.tile_masks[ids]).flatten(0, 1)
            fields = torch.cat([self._propagate(chunk) for chunk in masked.split(self.field_batch)])
            fields = fields.reshape(b, k, self.n, self.n)
        intensity = fields.sum(1).abs().to(torch.float64).square()
        diagonal = fields.abs().to(torch.float64).square().sum(1)
        return unbiased_subset_intensity(intensity, diagonal, self.total_tiles, k)

    @torch.no_grad()
    def reference_intensity(self, phase, log_amplitude=None):
        return self._propagate(self.field(phase, log_amplitude), evaluation=True).abs().square()


def sample_coherent_masks(rng, count, retained, *, tile_count):
    """Draw masks in historical order, with no RNG use for full retention."""
    if retained == tile_count:
        return [list(range(tile_count))] * count
    return [rng.sample(range(tile_count), tile_count)[:retained] for _ in range(count)]


def mask_estimation_loss(model, phase, target, masks, log_amplitude, method):
    """Evaluate the selected coherent mask objective with its original reduction."""
    if method == 'corrected_u2' or method == 'corrected_mse':
        images = model.corrected_intensity_estimates(
            phase, masks, log_amplitude, share_tile_fields=False,
        )
        loss = residual_u_statistic(images, target) if method == 'corrected_u2' else (images[0] - target).square().mean()
        return loss, images
    return model.objective(phase, target, masks, log_amplitude), None
