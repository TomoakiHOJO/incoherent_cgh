"""Differentiable intensity estimators for phase-plane tile subsampling.

Uses ordinary full-window ASM at both distances. No shifted-ASM approximation,
manual derivative, intensity clipping, or detached estimator is introduced.
"""
from contextlib import contextmanager
import math
from types import SimpleNamespace

import torch
from torch import nn

from optics.propagation import AngularSpectrum
from optics.incoherent_sampling_moments import unbiased_subset_intensity


def independent_residual_product(first, second, target):
    """Both estimates contribute gradients; negative values are intentional."""
    return ((first - target) * (second - target)).mean()


def residual_u_statistic(estimates, target):
    """Ordered off-diagonal residual products, averaged over samples and pixels.

    Float64 reduction limits cancellation in the difference of quadratic sums;
    optical fields and parameter gradients retain their original dtypes.
    """
    if estimates.ndim != target.ndim + 1 or estimates.shape[1:] != target.shape:
        raise ValueError("Expected [B, ...target.shape] intensity estimates")
    b = estimates.shape[0]
    if b < 2:
        raise ValueError("U statistic needs at least two independent estimates")
    residual = (estimates - target).to(torch.float64)
    total = residual.sum(0)
    return (total.square().sum() - residual.square().sum()) / (b * (b - 1) * target.numel())


def residual_shared_mask_u_statistic(estimates, target):
    """All unordered residual pairs plus same-mask pairs counted once more.

    Expects two equal halves [2H, ...target.shape] where estimates[a] and
    estimates[a + H] share the same tile mask with independent wavefronts.
    Summing all C(2H, 2) off-diagonal pairs and adding the H same-mask pairs
    once more yields 2H^2 pairs total (e.g. 780 + 20 = 800 for 2H = 40).
    With a pair-balanced mask set of size H, this is an exact unbiased
    estimator of ||mean_I - target||_2^2 / N^2 conditioned on the mask set.
    """
    if estimates.ndim != target.ndim + 1 or estimates.shape[1:] != target.shape:
        raise ValueError("Expected [B, ...target.shape] intensity estimates")
    b = estimates.shape[0]
    if b < 2 or b % 2:
        raise ValueError("Shared-mask U statistic requires an even batch size >= 2")
    half = b // 2
    residual = (estimates - target).to(torch.float64)
    total = residual.sum(0)
    paired_diff = residual[:half] - residual[half:]
    return (total.square().sum() - paired_diff.square().sum()) / (b * b * target.numel())


class PhaseTileIntensityEstimator(nn.Module):
    def __init__(self, n, tile_size, wavelength, pitch, zh, z1, *,
                 device="cpu", pad_factor=2, transfer_phase_dtype=torch.float32):
        super().__init__()
        if n < 1 or tile_size < 1 or n % tile_size:
            raise ValueError("tile_size must divide n")
        self.n, self.tile_size = n, tile_size
        self.total_tiles = (n // tile_size) ** 2
        cfg = SimpleNamespace(nx=n, ny=n, lambdas=wavelength)
        self.zh = AngularSpectrum(cfg, zh, pitch, pitch, pad_factor,
                                  transfer_phase_dtype=transfer_phase_dtype)
        self.z1 = AngularSpectrum(cfg, z1, pitch, pitch, pad_factor,
                                  transfer_phase_dtype=transfer_phase_dtype)
        axis = n // tile_size
        masks = torch.eye(self.total_tiles, dtype=torch.bool).reshape(self.total_tiles, axis, axis)
        masks = masks.repeat_interleave(tile_size, -2).repeat_interleave(tile_size, -1)
        self.register_buffer("tile_masks", masks)
        self.to(device)
        self.counts = {}
        self._scope = "training"

    @contextmanager
    def count_scope(self, name):
        previous, self._scope = self._scope, name
        try:
            yield
        finally:
            self._scope = previous

    def reset_counts(self):
        self.counts = {}

    def _apply_propagator(self, name, value):
        return getattr(self, name)(value)

    def _propagate(self, name, value):
        bucket = self.counts.setdefault(self._scope, dict(zh_forward=0, z1_forward=0,
            zh_adjoint=0, z1_adjoint=0, forward_batch_calls=0, adjoint_batch_calls=0))
        count = math.prod(value.shape[:-2])
        bucket[name + "_forward"] += count
        bucket["forward_batch_calls"] += 1
        # Copying the crop prevents an abs() derivative from retaining its
        # larger padded backing array. The ordinary ASM graph is preserved.
        result = self._apply_propagator(name, value).contiguous()
        if result.requires_grad:
            def count_adjoint(gradient):
                bucket[name + "_adjoint"] += count
                bucket["adjoint_batch_calls"] += 1
                return gradient
            result.register_hook(count_adjoint)
        return result

    def _ids(self, selected):
        ids = torch.as_tensor(selected, dtype=torch.long, device=self.tile_masks.device)
        if ids.ndim != 1 or len(ids) < 1 or len(ids) > self.total_tiles:
            raise ValueError("selected must be a nonempty 1D tile list")
        if torch.unique(ids).numel() != ids.numel() or bool(((ids < 0) | (ids >= self.total_tiles)).any()):
            raise ValueError("Each mask must contain distinct valid tile IDs")
        return ids

    def phase_input(self, amplitude, phase, waves):
        return self._propagate("zh", amplitude * waves) * torch.exp(1j * phase)

    def full_intensity(self, amplitude, phase, waves):
        return self._propagate("z1", self.phase_input(amplitude, phase, waves)).abs().square().mean(0)

    def tile_fields(self, amplitude, phase, waves, selected):
        ids = self._ids(selected)
        value = self.phase_input(amplitude, phase, waves)
        masked = value.unsqueeze(0) * self.tile_masks.index_select(0, ids).unsqueeze(1)
        return self._propagate("z1", masked)

    def moments_per_wave(self, amplitude, phase, waves, selected):
        fields = self.tile_fields(amplitude, phase, waves, selected)
        summed = fields.sum(0)
        diagonal = fields.abs().square().sum(0)
        intensity = summed.abs().square()
        return intensity, diagonal, intensity - diagonal

    def estimate_per_wave(self, amplitude, phase, waves, selected, *, correction="pair", full_fastpath=True):
        ids = self._ids(selected)
        k = len(ids)
        if correction not in ("legacy", "pair"):
            raise ValueError("correction must be legacy or pair")
        if correction == "pair" and k < 2:
            raise ValueError("Pair correction requires at least two selected tiles")
        if correction == "legacy" or (k == self.total_tiles and full_fastpath):
            value = self.phase_input(amplitude, phase, waves)
            mask = self.tile_masks.index_select(0, ids).any(0)
            result = self._propagate("z1", value * mask).abs().square()
            return result * (self.total_tiles / k)
        intensity, diagonal, _ = self.moments_per_wave(amplitude, phase, waves, ids)
        return unbiased_subset_intensity(intensity, diagonal, self.total_tiles, k)

    def estimate(self, amplitude, phase, waves, selected, **kwargs):
        return self.estimate_per_wave(amplitude, phase, waves, selected, **kwargs).mean(0)

    def estimates_independent_masks(self, amplitude, phase, waves, selected):
        """One independently selected phase-tile list per incident wavefront.

        Uses the same full-window ASM and self/cross estimator as the shared-mask
        path. Each row must contain distinct IDs; overlap between rows is allowed.
        """
        ids = torch.as_tensor(selected, dtype=torch.long, device=self.tile_masks.device)
        if waves.ndim != 3 or ids.ndim != 2 or len(ids) != len(waves):
            raise ValueError("Need [B,N,N] waves and [B,k] selected tile IDs")
        k = ids.shape[1]
        if not 2 <= k <= self.total_tiles:
            raise ValueError("Pair correction needs 2 <= k <= total_tiles")
        if bool(((ids < 0) | (ids >= self.total_tiles)).any()) or bool((ids.sort(1).values.diff(dim=1) == 0).any()):
            raise ValueError("Each mask must contain distinct valid tile IDs")
        if k == self.total_tiles:
            return self._propagate("z1", self.phase_input(amplitude, phase, waves)).abs().square()
        value = self.phase_input(amplitude, phase, waves)
        masks = self.tile_masks[ids].permute(1, 0, 2, 3)
        fields = self._propagate("z1", value.unsqueeze(0) * masks)
        intensity = fields.sum(0).abs().square()
        diagonal = fields.abs().square().sum(0)
        return unbiased_subset_intensity(intensity, diagonal, self.total_tiles, k)

    def objective(self, amplitude, phase, first_waves, target, first_ids, *,
                  method="pair_mse", second_waves=None, second_ids=None):
        if method not in ("legacy", "pair_mse", "pair_cross"):
            raise ValueError("Unknown intensity/loss method")
        correction = "legacy" if method == "legacy" else "pair"
        first = self.estimate(amplitude, phase, first_waves, first_ids, correction=correction)
        if method == "pair_cross":
            if second_waves is None or second_ids is None:
                raise ValueError("pair_cross needs an independent second wave/mask group")
            second = self.estimate(amplitude, phase, second_waves, second_ids, correction="pair")
            return independent_residual_product(first, second, target), (first, second)
        return (first - target).square().mean(), (first,)
