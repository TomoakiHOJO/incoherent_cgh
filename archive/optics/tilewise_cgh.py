"""Gradient sweeps for coherent and incoherent CGH with tiled Adam writes."""
from itertools import product
from types import SimpleNamespace

import torch

from optics.image_utils import load_target_intensity
from optics.phase_utils import make_initial_phase
from optics._tile_adjoint_fft import owned_tile_adjoint_inplace, propagate_inplace
from optics.incoherent import screen_mse_terms
from optics.incoherent_streamed import StreamedIncoherentPatches
from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.incoherent_tilewise_adam import apply_adam_tile, update_adam_moments
from optics.propagation import MemoryEfficientAngularSpectrum
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_recompute import RecomputedPatchMSE
from optics.tile_support import window_at


class DeferredAdam:
    """Store moments on the accelerator and apply parameter writes at the end."""
    def __init__(self, parameters, windows, rate):
        self.parameters = parameters
        self.windows = windows
        self.rate = rate
        self.iteration = 0
        self.m = tuple(torch.zeros_like(p) for p in parameters)
        self.v = tuple(torch.zeros_like(p) for p in parameters)

    def moment(self, index, window, gradient):
        update_adam_moments(self.m[index][window], self.v[index][window], gradient)

    @torch.no_grad()
    def apply(self, *, project=False):
        self.iteration += 1
        for index, parameter in enumerate(self.parameters):
            for window in self.windows if parameter.ndim else ((),):
                tile = parameter[window]
                apply_adam_tile(tile, self.m[index][window], self.v[index][window],
                                self.iteration, self.rate)
                if project:
                    if index == 0:
                        tile.clamp_(0, 4)
                    else:
                        tile.remainder_(2 * torch.pi)


def make_full_asm(size, wavelength, distance, pitch, device):
    return MemoryEfficientAngularSpectrum(
        SimpleNamespace(nx=size, ny=size, lambdas=wavelength),
        distance, pitch, pitch, pad_factor=2, transfer_phase_dtype=torch.float32,
    ).to(device)


def asm_adjoint(propagator, gradient):
    offset = (propagator.otf.shape[0] - gradient.shape[0]) // 2
    window = window_at((offset, offset), gradient.shape[0])
    return propagate_inplace(gradient, propagator.otf, window, propagator.fft, adjoint=True)


def optics_options(size, tile, distance):
    return dict(field_size=size, tile_size=tile, wavelength=633e-9, z=distance, pitch=1e-5,
                pad_factor=2, mask_type="soft", mask_delta_pixels=16, nyquist_average=True)


class CoherentTilewiseUpdate:
    def __init__(self, phase, log_amplitude, target, tile, method):
        self.phase, self.log_amplitude, self.target = phase, log_amplitude, target
        self.tile = tile
        n = phase.shape[0]
        self.origins = tuple(product(range(0, n, tile), repeat=2))
        self.windows = tuple(window_at(origin, tile) for origin in self.origins)
        self.adam = DeferredAdam((phase, log_amplitude), self.windows, .02)
        self.asm = make_full_asm(n, 633e-9, .03, 1e-5, phase.device) if method == "asm" else None
        if self.asm is None:
            patch = ShiftedASMPatchPropagator(patch_size=tile, allow_partial=True,
                                              **optics_options(n, tile, .03)).to(phase.device)
            self.patch = RecomputedPatchMSE(patch, cache_base_transfer=True, memory_priority=True)

    @torch.no_grad()
    def forward(self, origin):
        if self.asm is None:
            return self.patch.forward_loss(self.phase, self.log_amplitude, self.target, origin)
        field = torch.exp(1j * self.phase).mul_(self.log_amplitude.exp())
        output = self.asm(field)
        del field
        loss, residual = screen_mse_terms(output.abs().square_(), self.target)
        return loss, output.mul_(residual).mul_(2)

    @torch.no_grad()
    def backward(self, origin, output_gradient):
        if self.asm is not None:
            spatial_gradient = asm_adjoint(self.asm, output_gradient)
        amplitude = self.log_amplitude.exp()
        gradient_alpha = torch.zeros_like(self.log_amplitude)
        for inp, window in zip(self.origins, self.windows):
            if self.asm is not None:
                gradient = spatial_gradient[window]
            else:
                transfer = self.patch._base_tile_transfer(origin, *inp, output_gradient.dtype, output_gradient.device)
                offset = self.tile // 2
                gradient = owned_tile_adjoint_inplace(output_gradient, transfer,
                    window_at((offset, offset), self.tile), self.patch.adjoint_fft)
                del transfer
            field = torch.exp(-1j * self.phase[window]).mul_(amplitude).mul_(gradient)
            self.adam.moment(0, window, field.imag)
            gradient_alpha.add_(field.real.sum())
            del field, gradient
        self.adam.moment(1, (), gradient_alpha)


class IncoherentTilewiseUpdate:
    """Accumulate real gradients on the selected device, then apply one Adam update."""
    def __init__(self, amplitude, phase, target, tile, zh_method, z1_method, *,
                 gradient_storage="device"):
        if gradient_storage not in ("device", "host"):
            raise ValueError("gradient_storage must be device or host")
        self.gradient_storage = gradient_storage
        self.gradient_device = amplitude.device if gradient_storage == "device" else torch.device("cpu")
        self.amplitude, self.phase, self.target = amplitude, phase, target
        self.tile = tile
        n, device = phase.shape[0], phase.device
        self.origins = tuple(product(range(0, n, tile), repeat=2))
        self.windows = tuple(window_at(origin, tile) for origin in self.origins)
        self.adam = DeferredAdam((amplitude, phase), self.windows, .05)
        self.zh = (make_full_asm(n, 633e-9, .03, 1e-5, device) if zh_method == "asm" else
                   IncoherentTilePropagation(execution_mode="memory", transfer_phase_dtype=torch.float32, **optics_options(n, tile, .03)).to(device))
        self.screen = (make_full_asm(n, 633e-9, .05, 1e-5, device) if z1_method == "asm" else
                       IncoherentTilePropagation(execution_mode="memory", transfer_phase_dtype=torch.float32, **optics_options(n, tile, .05)).to(device))
        self.stream = (StreamedIncoherentPatches(self.zh, {"Z1": self.screen}, {"Z1": (0, 0)})
                       if zh_method == "tiled" else None)
        self.full_screen = z1_method == "asm"

    def _dense_input(self, wave):
        full_wave = self.amplitude.new_empty(self.amplitude.shape, dtype=torch.complex64)
        for window in self.windows:
            full_wave[window].copy_(wave[window])
        phase_input = self.zh(full_wave * self.amplitude)
        return full_wave, phase_input

    def _dense_screen(self, phase_input, origin):
        modulation = torch.exp(1j * self.phase).mul_(phase_input)
        return self.screen(modulation) if self.full_screen else self.screen(modulation, *origin)

    @torch.no_grad()
    def forward(self, origin, source):
        shape = self.phase.shape if self.full_screen else (self.tile, self.tile)
        mean = self.phase.new_zeros(shape)
        if self.stream is not None:
            self.stream.patches["Z1"] = origin
        for (wave,) in source.batches(1, self.phase.device):
            if self.stream is None:
                full_wave, phase_input = self._dense_input(wave)
                del full_wave
                intensity = self._dense_screen(phase_input, origin).abs().square_()
                del phase_input
            else:
                intensity = self.stream.intensities(self.amplitude, self.phase, wave)["Z1"]
            mean.add_(intensity, alpha=1 / len(source))
            del intensity, wave
        scale = ((self.phase.shape[0] + self.tile - 1) / self.phase.shape[0])**2
        return screen_mse_terms(mean, self.target, origin, scale=1. if self.full_screen else scale)

    @torch.no_grad()
    def backward(self, origin, source, residual):
        gradients = tuple(
            torch.zeros_like(p, device=self.gradient_device)
            for p in (self.amplitude, self.phase)
        )

        def add(index, window, value):
            gradients[index][window].add_(value.to(self.gradient_device))

        for (wave,) in source.batches(1, self.phase.device):
            if self.stream is not None:
                self.stream.accumulate(self.amplitude, self.phase, wave, {"Z1": residual},
                                       len(source), add=add)
            else:
                full_wave, phase_input = self._dense_input(wave)
                output = self._dense_screen(phase_input, origin).mul_(residual).mul_(2 / len(source))
                if self.full_screen:
                    g = asm_adjoint(self.screen, output)
                else:
                    g = self.screen.sequential(output, origin, adjoint=True)
                del output
                for window in self.windows:
                    g_tile = g[window]
                    g_tile.mul_(torch.exp(-1j * self.phase[window]))
                    add(1, window, (phase_input[window].conj() * g_tile).imag)
                del phase_input, g_tile
                amplitude_gradient = asm_adjoint(self.zh, g)
                del g
                for window in self.windows:
                    add(0, window, (amplitude_gradient[window].conj() * full_wave[window]).real)
                del full_wave, amplitude_gradient
            del wave
        return gradients

    @torch.no_grad()
    def update(self, gradients):
        for index, gradient in enumerate(gradients):
            for window in self.windows:
                self.adam.moment(index, window, gradient[window].to(self.phase.device))
        self.adam.apply(project=True)


def make_tilewise_benchmark_model(n, t, mode, device, target_path):
    phase = make_initial_phase(n,device,"random",seed=42)
    target = load_target_intensity(target_path,n,device,channel="red",normalization="max")
    if len(_BENCHMARK_METHODS[mode]) == 1:
        alpha = torch.zeros((),dtype=torch.float32,device=device)
        return CoherentTilewiseUpdate(phase,alpha,target,t,*_BENCHMARK_METHODS[mode])
    return IncoherentTilewiseUpdate(
        torch.ones_like(phase),phase,target,t,*_BENCHMARK_METHODS[mode],
        gradient_storage="device" if mode == "inc_asm_asm" else "host",
    )


_BENCHMARK_METHODS = {"coh_asm": ("asm",), "coh_c": ("c",),
         "inc_asm_asm": ("asm","asm"), "inc_asm_c": ("asm","c"), "inc_tiled_c": ("tiled","c")}
