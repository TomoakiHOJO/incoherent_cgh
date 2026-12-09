"""U-statistic thinning with selected-tile shifted ASM and full ASM evaluation.

Reuses existing transfer grids, tile transforms and propagation. This is an
accuracy/speed path; caches both full tile-transfer grids. All screen tiles
are observed, not a stochastic C-method output patch.
"""
import math
import torch

from optics.incoherent_two_plane_estimators import TwoPlaneTileIntensityEstimator
from optics.incoherent_subsampled import SubsampledIncoherentPropagation
from optics.incoherent_sampling_moments import unbiased_subset_intensity, unbiased_two_plane_intensity


class ShiftedTwoPlaneTileIntensityEstimator(TwoPlaneTileIntensityEstimator):
    """Estimate per-wave intensity with optional ensemble amplitude correction.

    Ensemble correction assumes zero mutual coherence across amplitude tiles
    and applies the inverse retention factor to their summed field's intensity.
    """

    def __init__(self, n, tile_size, wavelength, pitch, zh, z1, *, device='cpu',
                 pad_factor=2, transfer_phase_dtype=torch.float32,
                 mask_delta_pixels=None, fft_batch=16, amplitude_incoherent=False):
        if pad_factor != 2 or transfer_phase_dtype != torch.float32:
            raise ValueError('Selected shifted ASM requires padding2 and float32 transfer phase')
        if not isinstance(fft_batch, int) or fft_batch < 1:
            raise ValueError('fft_batch must be a positive integer')
        halfwidth = tile_size / 4 if mask_delta_pixels is None else mask_delta_pixels
        if not math.isfinite(halfwidth) or halfwidth <= 0:
            raise ValueError('Mask half-width must be finite and positive')
        super().__init__(n, tile_size, wavelength, pitch, zh, z1, device=device,
                         pad_factor=pad_factor, transfer_phase_dtype=transfer_phase_dtype)
        self.fft_batch = fft_batch
        self.amplitude_incoherent = amplitude_incoherent
        self.mask_delta_pixels = float(halfwidth)
        self.shifted = SubsampledIncoherentPropagation(n, tile_size, wavelength, pitch, zh, z1,
            transfer_phase_dtype=transfer_phase_dtype, mask_type='soft',
            mask_delta_pixels=halfwidth, boundary_weight=.5, nyquist_average=True).to(device)
        self._shifted_cache = {}

    def _apply(self, fn, recurse=True):
        if hasattr(self, '_shifted_cache'):
            self._shifted_cache.clear()
        return super()._apply(fn, recurse=recurse)

    def _grids(self, value):
        key = value.device, value.dtype
        if key not in self._shifted_cache:
            self._shifted_cache.clear()
            self._shifted_cache[key] = tuple(self.shifted._grid(prop, value)
                                            for prop in (self.shifted.zh, self.shifted.screen))
        return self._shifted_cache[key]

    def _dense(self, tiles, transfer, prop):
        return torch.cat([self.shifted._propagate(chunk, transfer, prop)
                          for chunk in tiles.split(self.fft_batch)], dim=0).contiguous()

    def _individual(self, tiles, input_ids, output_ids, transfer, prop):
        # Preserve each source's contribution. Tile FFTs are shared across all
        # destinations. Split only the leading source dimension, not the FFT.
        spectra = self.shifted._fft(tiles, prop)
        result = []
        for start in range(0, tiles.shape[1], self.fft_batch):
            end = start + self.fft_batch
            h = transfer[input_ids[:, start:end, None], output_ids[:, None, :]]
            out = torch.fft.ifft2(spectra[:, start:end, None] * h)[..., *prop.crop]
            result.append(out.contiguous())
        return torch.cat(result, dim=1)

    def _summed(self, tiles, input_ids, output_ids, transfer, prop):
        spectra = self.shifted._fft(tiles, prop)
        h = transfer[input_ids[:, :, None], output_ids[:, None, :]]
        return torch.fft.ifft2((spectra[:, :, None] * h).sum(1))[..., *prop.crop].contiguous()

    def _tracked(self, name, count, operation):
        bucket = self.counts.setdefault(self._scope, dict(zh_forward=0, z1_forward=0,
            zh_adjoint=0, z1_adjoint=0, forward_batch_calls=0, adjoint_batch_calls=0))
        bucket[name + '_forward'] += count
        bucket['forward_batch_calls'] += 1
        result = operation()
        if result.requires_grad:
            def adjoint(gradient):
                bucket[name + '_adjoint'] += count
                bucket['adjoint_batch_calls'] += 1
                return gradient
            result.register_hook(adjoint)
        return result

    def _apply_propagator(self, name, value):
        if self._scope == 'evaluation':
            return super()._apply_propagator(name, value)
        h, s = self._grids(value)
        prop, transfer = (self.shifted.zh, h) if name == 'zh' else (self.shifted.screen, s)
        tiles = self.shifted._as_tiles(value.reshape(-1, self.n, self.n))
        return self.shifted._as_field(self._dense(tiles, transfer, prop)).reshape(value.shape)

    def estimates(self, amplitude, phase, waves, *, amplitude_ids=None, phase_ids=None,
                  amplitude_batch=1):
        if not isinstance(amplitude_batch, int) or amplitude_batch < 1:
            raise ValueError('amplitude_batch must be positive')
        if amplitude_ids is None and phase_ids is None:
            return super().estimates(amplitude, phase, waves)
        core = self.shifted
        b = len(waves)
        all_ids = torch.arange(self.total_tiles, device=waves.device).expand(b, -1)
        ai = all_ids if amplitude_ids is None else self._rows(amplitude_ids, waves)
        pi = all_ids if phase_ids is None else self._rows(phase_ids, waves)
        ka, kp = ai.shape[1], pi.shape[1]
        h, s = self._grids(waves)
        batch = torch.arange(b, device=waves.device)[:, None]
        a = core._as_tiles(amplitude)[ai]
        w = core._as_tiles(waves)[batch, ai]
        q = torch.exp(1j * core._as_tiles(phase)[pi])
        if amplitude_ids is None or self.amplitude_incoherent:
            # Independent, zero-mean tile illumination cancels cross-amplitude
            # terms in expectation. Keep the coherent sum for each sampled wave.
            amplitude_gain = self.total_tiles / ka
            v = self._tracked('zh', b, lambda: self._summed(w*a, ai, pi, h, core.zh))
            if phase_ids is None:
                fields = self._tracked('z1', b, lambda: self._dense(v*q, s, core.screen))
                return amplitude_gain * core._as_field(fields).abs().square()
            fields = self._tracked('z1', b*kp, lambda:
                self._individual(v*q, pi, all_ids, s, core.screen))
            fields = core._as_field(fields).transpose(0, 1)
            return amplitude_gain * unbiased_subset_intensity(fields.sum(0).abs().square(),
                fields.abs().square().sum(0), self.total_tiles, kp)
        v = self._tracked('zh', b*ka, lambda: self._individual(w*a, ai, pi, h, core.zh))
        value = v * q[:, None]
        if phase_ids is None:
            fields = self._tracked('z1', b*ka, lambda:
                self._dense(value.flatten(0, 1), s, core.screen))
            fields = core._as_field(fields).reshape(b, ka, self.n, self.n).transpose(0, 1)
            return unbiased_subset_intensity(fields.sum(0).abs().to(torch.float64).square(),
                fields.abs().to(torch.float64).square().sum(0), self.total_tiles, ka)
        def screen_fields():
            chunks = []
            for part in value.split(amplitude_batch, dim=1):
                out = self._individual(part.flatten(1, 2), pi[:, None].expand(-1, part.shape[1], -1).flatten(1),
                                       all_ids, s, core.screen)
                chunks.append(core._as_field(out).reshape(b, part.shape[1], kp, self.n, self.n))
            return torch.cat(chunks, dim=1).permute(1, 2, 0, 3, 4)
        fields = self._tracked('z1', b*ka*kp, screen_fields)
        return unbiased_two_plane_intensity(fields, self.total_tiles, self.total_tiles)

    def full_intensity(self, amplitude, phase, waves):
        """Held-out reconstruction always uses unmasked ordinary ASM/ASM."""
        with self.count_scope('evaluation'):
            return super().full_intensity(amplitude, phase, waves)
