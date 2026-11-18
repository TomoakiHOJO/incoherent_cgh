"""Exact tilewise gradients with deferred Adam writes for full tiled CGH."""
from __future__ import annotations

import math

import torch

from optics.incoherent import RandomTiledWavefrontReplay
from optics.incoherent_streamed import StreamedIncoherentPatches
from optics.incoherent_tile_propagation import IncoherentTilePropagation


def update_adam_moments(moment, variance, gradient):
    """Adam's default beta values, applied to a completed tile gradient."""
    moment.lerp_(gradient, .1)
    variance.mul_(.999).addcmul_(gradient, gradient, value=.001)


def apply_adam_tile(parameter, moment, variance, iteration, rate):
    """Apply the bias-corrected update without a full-screen denominator."""
    bias1 = 1 - .9**iteration
    bias2 = math.sqrt(1 - .999**iteration)
    denominator = variance.sqrt().div_(bias2).add_(1e-8)
    parameter.addcdiv_(moment, denominator, value=-rate / bias1)


class TilewiseIncoherentAdam:
    """Keep only one parameter-gradient tile on the accelerator.

    The model and all holograms are frozen during the sweep. Adam's first and
    second moments are updated in place as gradients complete, then a second
    tile sweep writes the parameters. This reference schedule recomputes each
    output-patch gradient for each parameter tile, trading time for memory.
    """

    def __init__(self, model, amplitude, phase, targets, *, lr_amplitude=.05, lr_phase=.05,
                 amplitude_max=4.0):
        stages = [model.ph, *(screen.full for screen in model.screens.values())]
        if any(not isinstance(stage, IncoherentTilePropagation) or stage.execution_mode != "memory"
               for stage in stages):
            raise ValueError("Tilewise Adam requires the memory tiled propagator at every plane")
        if set(targets) != set(model.screens) or not targets:
            raise ValueError("Provide one target for each active screen")
        arrays = (amplitude, phase, *targets.values())
        if any(t.shape != model.shape or t.dtype != torch.float32 or t.device != amplitude.device
               for t in arrays):
            raise ValueError("Holograms and targets must be same-sized float32 tensors on one device")
        if amplitude.grad is not None or phase.grad is not None:
            raise ValueError("Tilewise Adam owns gradient accumulation; clear existing gradients")
        if any(stage.tile_size != model.ph.tile_size for stage in stages):
            raise ValueError("Use one common tile size across the optical stages")
        self.targets = targets
        self.amplitude = amplitude
        self.phase = phase
        self.rate = (lr_amplitude, lr_phase)
        self.amplitude_max = amplitude_max
        self.step_count = 0
        self.valid = True
        self.windows = model.ph.windows
        self.origins = model.ph.origins
        self.shape = (model.ph.tile_size,) * 2
        self.screens = {label: screen.full for label, screen in model.screens.items()}
        first = self.origins[0]
        self.optics = StreamedIncoherentPatches(model.ph, self.screens, dict.fromkeys(self.screens, first))
        self.m = tuple(torch.zeros_like(t) for t in (amplitude, phase))
        self.v = tuple(torch.zeros_like(t) for t in (amplitude, phase))

    def _wavefronts(self, source):
        for (wave,) in source.batches(1, self.amplitude.device):
            yield wave

    def _residual(self, source, screen, origin, target):
        mean = self.amplitude.new_zeros(self.shape)
        for wave in self._wavefronts(source):
            field = self.optics._output_field(self.amplitude, self.phase, wave, screen, origin)
            mean.add_(field.abs().square_(), alpha=1 / len(source))
            del field
        mean.sub_(target)
        loss = mean.square().sum() / self.amplitude.numel()
        return loss, mean.mul_(2 / self.amplitude.numel())

    def _patch_gradient(self, wave, screen, origin, residual, count):
        output = self.optics._output_field(self.amplitude, self.phase, wave, screen, origin)
        return output.mul_(residual).mul_(2 / count)

    def _phase_contribution(self, gradient, wave, screen, origin, phase_origin, window, output_gradient):
        g = screen.tile_pair(output_gradient, phase_origin, origin, adjoint=True)
        wave_at_phase = self.optics._phase_input(self.amplitude, wave, phase_origin)
        wave_at_phase.mul_(torch.exp(1j * self.phase[window]))
        wave_at_phase.imag.neg_()
        wave_at_phase.mul_(g)
        gradient.add_(wave_at_phase.imag)

    def _amplitude_contribution(self, gradient, wave, screen, origin, input_origin, window, output_gradient):
        for phase_origin, phase_window in zip(self.origins, self.windows):
            g = screen.tile_pair(output_gradient, phase_origin, origin, adjoint=True)
            mask = torch.exp(-1j * self.phase[phase_window])
            g.mul_(mask)
            del mask
            contribution = self.optics.zh.tile_pair(g, input_origin, phase_origin, adjoint=True)
            contribution.imag.neg_()
            contribution.mul_(wave[window])
            gradient.add_(contribution.real)
            del g, contribution

    _update_moments = staticmethod(update_adam_moments)

    def _apply_parameters(self, iteration):
        for index, parameter in enumerate((self.amplitude, self.phase)):
            for window in self.windows:
                tile = parameter[window]
                apply_adam_tile(tile, self.m[index][window], self.v[index][window], iteration, self.rate[index])
                if index == 0:
                    tile.clamp_(0, self.amplitude_max)
                else:
                    tile.remainder_(2 * torch.pi)

    @torch.no_grad()
    def step(self, source: RandomTiledWavefrontReplay):
        """Complete one full-screen MSE update across all configured screens."""
        if not self.valid:
            raise RuntimeError("A previous update did not complete; restore parameters and moments")
        if (not isinstance(source, RandomTiledWavefrontReplay)
                or (source.size, source.tile_size) != (self.amplitude.shape[0], self.shape[0])):
            raise ValueError("Use a tiled wavefront replay matching this model")
        self.valid = False
        total_loss = self.amplitude.new_zeros(())
        pieces = (self._amplitude_contribution, self._phase_contribution)
        for index, contribute in enumerate(pieces):
            for tile_index, (tile_origin, tile_window) in enumerate(zip(self.origins, self.windows)):
                gradient = self.amplitude.new_zeros(self.shape)
                for label, screen in self.screens.items():
                    for origin, window in zip(self.origins, self.windows):
                        loss, residual = self._residual(source, screen, origin, self.targets[label][window])
                        if index == 0 and tile_index == 0:
                            total_loss.add_(loss)
                        for wave in self._wavefronts(source):
                            g = self._patch_gradient(wave, screen, origin, residual, len(source))
                            contribute(gradient, wave, screen, origin, tile_origin, tile_window, g)
                            del g, wave
                        del residual
                self._update_moments(self.m[index][tile_window], self.v[index][tile_window], gradient)
                del gradient
        self._apply_parameters(self.step_count + 1)
        self.step_count += 1
        self.valid = True
        return total_loss
