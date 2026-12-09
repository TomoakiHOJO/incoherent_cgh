"""Manual U objective for the frozen matched-native-RNG shifted GPU model.

Imported by benchmark_matched_thinning after the frozen optics package is selected.
"""
import math
import random

import torch

from optics.asm_memory_comparison import MatchedIncoherentComparison
from optics.tile_support import window_at

MASK_SEEDS = (46, 47)
CONDITIONS = {"full": (16, 16), "phase_only": (16, 4),
              "amplitude_only": (4, 16), "both_planes": (8, 8)}


def coefficients(total, retained):
    return total / retained, total * (total - 1) / (retained * (retained - 1))


def add_power(destination, field, weight=1.):
    destination.addcmul_(field.real, field.real, value=weight)
    destination.addcmul_(field.imag, field.imag, value=weight)


class MatchedThinning(MatchedIncoherentComparison):
    """Sum selected amplitude fields on the phase plane and replay phase tiles."""

    def __init__(self, config, device, condition):
        super().__init__(config, "shifted_gpu", device)
        self.keep_a, self.keep_p = CONDITIONS[condition]
        total = len(self.origins)
        if total != 16 or condition == "full":
            raise ValueError("Thinning requires a 4 x 4 tile grid and a thinning condition")
        amplitude_gain = total / self.keep_a
        phase_diagonal, phase_pair = coefficients(total, self.keep_p)
        self.total_weight = amplitude_gain * phase_pair
        self.phase_self_weight = amplitude_gain * (phase_diagonal - phase_pair)
        self.shape = (config.tile, config.tile)
        self.reset_masks()
        self.z1_inputs = {origin: tuple(self.stream._inputs(self.stages[1], origin))
                          for origin in self.origins}
        self.zh_inputs = {origin: dict(self.stream._inputs(self.stages[0], origin))
                          for origin in self.origins}

    def reset_masks(self):
        self.mask_rng_a, self.mask_rng_p = (random.Random(seed) for seed in MASK_SEEDS)

    def source(self, generator):
        source = super().source(generator)
        source.masks = tuple((self._draw(self.mask_rng_a, self.keep_a),
                              self._draw(self.mask_rng_p, self.keep_p)) for _ in range(len(source)))
        return source

    def _draw(self, rng, count):
        return None if count == len(self.origins) else tuple(sorted(rng.sample(self.origins, count)))

    def _phase_links(self, origin, phase_ids):
        return tuple((position, window) for position, window in self.z1_inputs[origin]
                     if phase_ids is None or position in phase_ids)

    def _amplitude_links(self, p_origin, a_ids):
        inputs = self.zh_inputs[p_origin]
        if a_ids is None:
            return inputs.items()
        return ((position, inputs[position]) for position in a_ids if position in inputs)

    def _phase_value(self, wave, a_ids, p_origin, p_window):
        if a_ids is None:
            value = self.stream._phase_input(self.state.amplitude, wave, p_origin)
        else:
            value = torch.zeros(self.shape, dtype=torch.complex64, device=self.device)
            for position, window in self._amplitude_links(p_origin, a_ids):
                incident = wave[window]
                incident.mul_(self.state.amplitude[window])
                value.add_(self.stages[0].tile_pair(incident, position, p_origin))
                del incident
        modulation = torch.exp(1j * self.state.phase[p_window])
        return value.mul_(modulation), modulation

    def _wave_stats(self, wave, origin, mask, target):
        a_ids, p_ids = mask
        links = self._phase_links(origin, p_ids)
        total = torch.zeros(self.shape, dtype=torch.complex64, device=self.device)
        moment = torch.zeros(self.shape, dtype=torch.float64, device=self.device)
        for p_origin, p_window in links:
            value, modulation = self._phase_value(wave, a_ids, p_origin, p_window)
            del modulation
            field = self.stages[1].tile_pair(value, p_origin, origin)
            del value
            total.add_(field)
            if self.phase_self_weight:
                add_power(moment, field, self.phase_self_weight)
            del field
        add_power(moment, total, self.total_weight)
        # Reuse the intensity accumulator as the current residual.
        return total, moment.sub_(target), links

    @torch.no_grad()
    def forward(self, source, origin):
        if origin is None:
            raise ValueError("Use one aligned observation patch")
        self._observations(origin)
        self.state.begin_gradients()
        target = self.state.read("target", window_at(origin, self.config.tile))
        residual_sum = torch.zeros(self.shape, dtype=torch.float64, device=self.device)
        diagonal = residual_sum.new_zeros(())
        for (wave,), mask in zip(source.batches(1, self.device), source.masks, strict=True):
            total, residual, _ = self._wave_stats(wave, origin, mask, target)
            del total
            residual_sum.add_(residual)
            # The residual has reached its last use after accumulation.
            diagonal.add_(residual.square_().sum())
            del residual, wave
        denominator = len(source) * (len(source)-1) * self.config.tile**2
        loss = (residual_sum.square().sum() - diagonal) / denominator
        return loss, residual_sum

    def _add_derivatives(self, wave, origin, a_ids, p_origin, p_window, value, modulation, patch_grad):
        gradient = self.stages[1].tile_pair(patch_grad, p_origin, origin, adjoint=True)
        value.imag.neg_()
        value.mul_(gradient)
        self.state.add(1, p_window, value.imag)
        modulation.imag.neg_()
        gradient.mul_(modulation)
        for position, window in self._amplitude_links(p_origin, a_ids):
            contribution = self.stages[0].tile_pair(gradient, position, p_origin, adjoint=True)
            contribution.imag.neg_()
            contribution.mul_(wave[window])
            self.state.add(0, window, contribution.real)
            del contribution

    @torch.no_grad()
    def backward(self, source, origin, residual):
        self._observations(origin)
        if self.state.stage != "accumulating":
            raise RuntimeError("Call forward before backward")
        target = self.state.read("target", window_at(origin, self.config.tile))
        # dL/dr_i = 2(R - r_i) / [M(M-1)T2]. The complex derivative of |F|2 adds 2.
        scale = 4 / (len(source) * (len(source)-1) * self.config.tile**2)
        for (wave,), mask in zip(source.batches(1, self.device), source.masks, strict=True):
            base, derivative, links = self._wave_stats(wave, origin, mask, target)
            derivative.neg_().add_(residual).mul_(scale)
            base.mul_(self.total_weight)
            if not self.phase_self_weight:
                # A single screen derivative applies to every phase tile.
                base.mul_(derivative)
            for p_origin, p_window in links:
                value, modulation = self._phase_value(wave, mask[0], p_origin, p_window)
                patch_grad = base
                if self.phase_self_weight:
                    patch_grad = self.stages[1].tile_pair(value, p_origin, origin)
                    patch_grad.mul_(self.phase_self_weight).add_(base).mul_(derivative)
                self._add_derivatives(wave, origin, mask[0], p_origin, p_window, value, modulation, patch_grad)
                del value, modulation, patch_grad
            del base, derivative, wave
        self.state.finish_gradients()

    def buffer_layout(self):
        def layout(name, dtype, shape, lifetime):
            return dict(name=name, dtype=dtype, shape=list(shape), lifetime=lifetime,
                        theoretical_bytes=torch.empty((), dtype=getattr(torch, dtype)).element_size()
                        * math.prod(shape))

        buffers = [
            layout("residual_sum_R", "float64", self.shape, "forward through backward; replaces mean patch"),
            layout("sum_squared_residual_A", "float64", (), "forward only"),
            layout("total_complex_field", "complex64", self.shape, "one wave; reused as weighted base"),
            layout("moment_then_residual_then_U_derivative", "float64", self.shape, "one wave"),
        ]
        if self.phase_self_weight:
            buffers.append(layout("weighted_screen_derivative", "complex64", self.shape, "one selected phase tile"))
        return buffers

    def recomputation(self):
        return ("Replay moments, sum incident amplitude contributions on each phase tile, then apply the two "
                "adjoints. Replay a separate screen field only when phase thinning requires its self term.")
