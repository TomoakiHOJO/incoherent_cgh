"""Memory-priority chained tile propagation for sampled incoherent screens."""

import torch

from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.shifted_asm_patch import _validate_geometry


class StreamedIncoherentPatches:
    """Propagate through amplitude and phase masks without a full phase-plane field."""

    @classmethod
    def for_model(cls, model, patches):
        if not patches or not isinstance(model.ph, IncoherentTilePropagation):
            return None
        if model.ph.execution_mode != "memory" or set(patches) != set(model.screens):
            return None
        screens = {label: screen.patch for label, screen in model.screens.items()}
        if any(not isinstance(screen, IncoherentTilePropagation)
               or screen.execution_mode != "memory"
               or (screen.field_size, screen.tile_size) != (model.ph.field_size, model.ph.tile_size)
               for screen in screens.values()):
            return None
        return cls(model.ph, screens, patches)

    def __init__(self, zh, screens, patches, *, input_tiles=None):
        self.zh = zh
        self.screens = screens
        self.patches = patches
        self.shape = (zh.tile_size, zh.tile_size)
        self._input_tiles = input_tiles
        for label, origin in patches.items():
            screen = screens[label]
            _validate_geometry(screen.field_size, screen.tile_size, screen.patch_size,
                               *origin, allow_partial=True)

    def _inputs(self, propagator, output_origin):
        if self._input_tiles is not None:
            return self._input_tiles(propagator, output_origin)
        return zip(propagator.origins, propagator.windows)

    def _phase_input(self, amplitude, wave, phase_origin):
        field = amplitude.new_zeros(self.shape, dtype=torch.promote_types(wave.dtype, amplitude.dtype))
        for input_origin, window in self._inputs(self.zh, phase_origin):
            input_tile = wave[window]
            if isinstance(wave, torch.Tensor) or input_tile.dtype != field.dtype:
                input_tile = input_tile * amplitude[window]
            else:
                input_tile.mul_(amplitude[window])
            field.add_(self.zh.tile_pair(input_tile, input_origin, phase_origin))
            del input_tile
        return field

    def _output_field(self, amplitude, phase, wave, screen, origin):
        output = amplitude.new_zeros(self.shape, dtype=torch.promote_types(wave.dtype, amplitude.dtype))
        for phase_origin, window in self._inputs(screen, origin):
            field = self._phase_input(amplitude, wave, phase_origin)
            field.mul_(torch.exp(1j * phase[window]))
            output.add_(screen.tile_pair(field, phase_origin, origin))
            del field
        return output

    @torch.no_grad()
    def intensities(self, amplitude, phase, wave):
        return {
            label: self._output_field(amplitude, phase, wave, screen, self.patches[label]).abs().square_()
            for label, screen in self.screens.items()
        }

    @torch.no_grad()
    def accumulate(self, amplitude, phase, wave, residuals, count, *, add=None):
        if add is None:
            if amplitude.grad is None:
                amplitude.grad = torch.zeros_like(amplitude)
            if phase.grad is None:
                phase.grad = torch.zeros_like(phase)
            gradients = (amplitude.grad, phase.grad)

            def add(index, window, value):
                gradients[index][window].add_(value)
        for label, screen in self.screens.items():
            origin = self.patches[label]
            output = self._output_field(amplitude, phase, wave, screen, origin)
            # dL/dU in PyTorch's real-complex convention, for mean intensity.
            output.mul_(residuals[label]).mul_(2 / count)
            for phase_origin, window in self._inputs(screen, origin):
                grad = screen.tile_pair(output, phase_origin, origin, adjoint=True)
                field = self._phase_input(amplitude, wave, phase_origin)
                modulation = torch.exp(1j * phase[window])
                field.mul_(modulation)
                field.imag.neg_()
                field.mul_(grad)
                add(1, window, field.imag)
                del field
                modulation.imag.neg_()
                grad.mul_(modulation)
                del modulation
                for input_origin, input_window in self._inputs(self.zh, phase_origin):
                    contribution = self.zh.tile_pair(grad, input_origin, phase_origin, adjoint=True)
                    # Re(conj(w) * contribution) = Re(w * conj(contribution)).
                    contribution.imag.neg_()
                    contribution.mul_(wave[input_window])
                    add(0, input_window, contribution.real)
                    del contribution
                del grad
            del output

    @torch.no_grad()
    def accumulate_paired(self, amplitude, phase, wave, residuals, count, *, add):
        """Recompute each input pair and apply its adjoint before releasing the tile."""
        for label, screen in self.screens.items():
            origin = self.patches[label]
            output = self._output_field(amplitude, phase, wave, screen, origin)
            output.mul_(residuals[label]).mul_(2 / count)
            for phase_origin, window in self._inputs(screen, origin):
                gradient = screen.tile_pair(output, phase_origin, origin, adjoint=True)
                gradient.mul_(torch.exp(-1j * phase[window]))
                field = torch.zeros_like(gradient)
                for input_origin, input_window in self._inputs(self.zh, phase_origin):
                    illumination = wave[input_window]
                    contribution = self.zh.add_pair_forward_and_adjoint(
                        field, illumination * amplitude[input_window], gradient,
                        input_origin, phase_origin,
                    )
                    contribution.imag.neg_()
                    contribution.mul_(illumination)
                    add(0, input_window, contribution.real)
                    del illumination, contribution

                # Re(conj(g) * i*v) = Im(conj(v) * g).
                field.imag.neg_()
                field.mul_(gradient)
                add(1, window, field.imag)
                del field, gradient
            del output
