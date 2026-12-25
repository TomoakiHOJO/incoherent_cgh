"""Matched M-wavefront batched ASM / shifted-ASM memory comparison.

Mirrors optics/asm_memory_comparison.py (same nine float32 state planes,
optical parameters, RNG seeds, zero-skip support test, and global Adam
barriers), but processes all M incident wavefronts simultaneously as a batch:
- asm_gpu: full N×N propagation batched over M wavefronts, O(M N^2) working memory.
- shifted_gpu / shifted_ssd: sequential tile-pair propagation batched over M
  wavefronts, O(M T^2) working memory (independent of N).
"""
from itertools import product
from types import SimpleNamespace

import torch

from optics.asm_memory_comparison import ComparisonConfig
from optics.cgh_comparison_state import ComparisonState
from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.propagation import AngularSpectrum
from optics.region_wavefront_replay import RegionWavefrontReplay
from optics.tile_support import support_radius, supported_inputs, window_at


def _propagate_batched(fields, transfer, crop, *, adjoint=False):
    """Apply fixed 2D zero-padded transfer to a batch of (M, h, w) fields."""
    count = fields.shape[0]
    fft_h, fft_w = transfer.shape
    padded = torch.zeros((count, fft_h, fft_w), dtype=fields.dtype, device=fields.device)
    padded[:, crop[0], crop[1]] = fields
    spectrum = torch.fft.fft2(padded)
    del padded
    spectrum.mul_(transfer.conj() if adjoint else transfer)
    propagated = torch.fft.ifft2(spectrum)
    del spectrum
    output = propagated[:, crop[0], crop[1]].clone()
    del propagated
    return output


def _wave_batch(source, window, device):
    """Regenerate all M incident wavefronts on the requested spatial window."""
    rows, cols = window
    height = rows.stop - rows.start
    width = cols.stop - cols.start
    batch = torch.empty((len(source), height, width), dtype=torch.complex64, device=device)
    for index, (wave,) in enumerate(source.batches(1, device)):
        batch[index].copy_(wave[window])
        del wave
    return batch


class BatchedIncoherentComparison:
    """M-wavefront batched comparison for asm_gpu, shifted_gpu, shifted_ssd."""

    def __init__(self, config: ComparisonConfig, method: str, device, *, directory=None):
        if method not in ("asm_gpu", "shifted_gpu", "shifted_ssd"):
            raise ValueError("Unknown comparison method")
        if (method == "shifted_ssd") != (directory is not None):
            raise ValueError("Only shifted_ssd requires an SSD scratch directory")
        self.config, self.method, self.device = config, method, torch.device(device)
        processing_side = config.size if method == "asm_gpu" else config.tile
        self.wavefront_region_size = config.region if config.region is not None else processing_side
        self.state = ComparisonState(
            config.size, processing_side, device, directory=directory,
            rate=config.rate, amplitude_max=config.amplitude_max,
        )
        self.origins = tuple(product(range(0, config.size, config.tile), repeat=2))
        self.windows = self.state.windows
        if method == "asm_gpu":
            self.stages = tuple(
                AngularSpectrum(
                    SimpleNamespace(nx=config.size, ny=config.size, lambdas=config.wavelength),
                    distance, config.pitch, config.pitch, pad_factor=2,
                    transfer_phase_dtype=torch.float32,
                ).to(device)
                for distance in (config.zh, config.z1)
            )
            offset = (2 * config.size - config.size) // 2
            self._full_crop = (slice(offset, offset + config.size), slice(offset, offset + config.size))
            self.is_shifted = False
        else:
            self.stages = tuple(
                IncoherentTilePropagation(
                    execution_mode="memory", transfer_phase_dtype=torch.float32,
                    cache_transfer=config.cache_transfer,
                    field_size=config.size, tile_size=config.tile, wavelength=config.wavelength,
                    z=distance, pitch=config.pitch, pad_factor=2, bandlimit=config.bandlimit,
                    mask_type=config.mask_type, mask_delta_pixels=config.mask_delta_pixels,
                    boundary_weight=config.boundary_weight, nyquist_average=config.nyquist_average,
                ).to(device)
                for distance in (config.zh, config.z1)
            )
            self.is_shifted = True

    def source(self, generator):
        c = self.config
        return RegionWavefrontReplay(
            c.wavefronts, c.size, generator, region_size=self.wavefront_region_size,
        )

    def _observations(self, origin):
        if origin is None:
            return self.origins
        if not self.is_shifted:
            n, t = self.config.size, self.config.tile
            valid = (
                len(origin) == 2
                and all(isinstance(x, int) and 0 <= x <= n - t and x % t == 0 for x in origin)
            )
        else:
            valid = origin in self.origins
        if not valid:
            raise ValueError("Use an aligned, in-bounds T×T observation patch")
        return (origin,)

    def _input_tiles(self, stage, output_origin):
        if self.config.skip_zero:
            return supported_inputs(stage, output_origin)
        return zip(stage.origins, stage.windows)

    @torch.no_grad()
    def prepare(self):
        """Build read-only caches and warm up batched 2D FFT plans."""
        m = self.config.wavefronts
        side = 2 * (self.config.tile if self.is_shifted else self.config.size)
        if self.is_shifted:
            dummy = torch.zeros((self.config.tile, self.config.tile), dtype=torch.complex64, device=self.device)
            for stage in self.stages:
                transfer = stage._transfer((0, 0), dummy)
                del transfer
            del dummy
        work = torch.zeros((m, side, side), dtype=torch.complex64, device=self.device)
        spec = torch.fft.fft2(work)
        del work
        inv = torch.fft.ifft2(spec)
        del spec, inv

    @property
    def workspace_sizes(self):
        return [[0], [0]]

    def resident_tensors(self):
        result = {}
        if self.state.directory is None:
            result.update({"common." + name: value for name, value in self.state.arrays.items()})
        for label, stage in zip(("Zh", "Z1"), self.stages):
            if not self.is_shifted:
                result[label + ".H"] = stage.otf
            elif stage.base._base is not None:
                result[label + ".H0"] = stage.base._base
                result[label + ".frequency"] = stage.base._frequency
            if self.is_shifted:
                for i, value in enumerate(stage._pair_transfer_cache.values()):
                    result[f"{label}.cached_H.{i}"] = value
        return result

    @torch.no_grad()
    def _tile_pair_batched(self, stage, fields, input_origin, output_origin, *, adjoint=False):
        shift = (output_origin[0] - input_origin[0], output_origin[1] - input_origin[1])
        transfer = stage._pair_transfer(shift, fields)
        output = _propagate_batched(fields, transfer, stage.crop, adjoint=adjoint)
        if not stage.cache_transfer:
            del transfer
        return output

    @torch.no_grad()
    def _shifted_phase_input(self, source, phase_origin):
        zh = self.stages[0]
        t = self.config.tile
        phase_input = torch.zeros((len(source), t, t), dtype=torch.complex64, device=self.device)
        for amp_origin, amp_window in self._input_tiles(zh, phase_origin):
            waves = _wave_batch(source, amp_window, self.device)
            waves.mul_(self.state.read("amplitude", amp_window))
            contribution = self._tile_pair_batched(zh, waves, amp_origin, phase_origin)
            del waves
            phase_input.add_(contribution)
            del contribution
        return phase_input

    @torch.no_grad()
    def _shifted_output_fields(self, source, output_origin):
        z1 = self.stages[1]
        t = self.config.tile
        output = torch.zeros((len(source), t, t), dtype=torch.complex64, device=self.device)
        for phase_origin, phase_window in self._input_tiles(z1, output_origin):
            phase_field = self._shifted_phase_input(source, phase_origin)
            mod = torch.exp(1j * self.state.read("phase", phase_window))
            phase_field.mul_(mod)
            del mod
            contribution = self._tile_pair_batched(z1, phase_field, phase_origin, output_origin)
            del phase_field
            output.add_(contribution)
            del contribution
        return output

    @torch.no_grad()
    def _dense_output(self, source, *, retain_phase=False):
        n = self.config.size
        full = (slice(0, n), slice(0, n))
        waves = _wave_batch(source, full, self.device)
        waves.mul_(self.state.read("amplitude", full))
        phase_input = _propagate_batched(waves, self.stages[0].otf, self._full_crop)
        del waves
        modulated = phase_input.clone() if retain_phase else phase_input
        mod = torch.exp(1j * self.state.read("phase", full))
        modulated.mul_(mod)
        del mod
        output = _propagate_batched(modulated, self.stages[1].otf, self._full_crop)
        del modulated
        return (output, phase_input) if retain_phase else output

    @torch.no_grad()
    def _loss(self, mean, origin, pixels):
        difference = mean.sub_(self.state.read("target", window_at(origin, self.config.tile)))
        loss = difference.square().sum() / pixels
        return loss, difference.mul_(2 / pixels)

    @torch.no_grad()
    def forward(self, source, origin):
        self._observations(origin)
        if self.is_shifted and self.config.cache_transfer:
            if origin is None:
                raise ValueError("Cache experiment requires patch observation")
            self.stages[1].clear_pair_transfer_cache()
        self.state.begin_gradients()
        n, t = self.config.size, self.config.tile
        pixels = n * n if origin is None else t * t
        if self.is_shifted:
            loss = torch.zeros((), device=self.device)
            residual = None
            for position in self._observations(origin):
                fields = self._shifted_output_fields(source, position)
                mean = fields.abs().square_().mean(dim=0)
                del fields
                value, patch_residual = self._loss(mean, position, pixels)
                loss.add_(value)
                if origin is None:
                    del patch_residual
                else:
                    residual = patch_residual
            return loss, residual

        output = self._dense_output(source)
        if origin is not None:
            selected = output[:, *window_at(origin, t)]
            mean = selected.abs().square_().mean(dim=0)
            del selected, output
            return self._loss(mean, origin, pixels)
        mean = output.abs().square_().mean(dim=0)
        del output
        mean.sub_(self.state.arrays["target"])
        loss = mean.square().sum() / pixels
        return loss, mean.mul_(2 / pixels)

    @torch.no_grad()
    def backward(self, source, origin, residual):
        self._observations(origin)
        if self.state.stage != "accumulating":
            raise RuntimeError("Call forward to start this iteration before backward")
        n, t = self.config.size, self.config.tile
        m = len(source)
        if self.is_shifted:
            zh, z1 = self.stages
            for position in self._observations(origin):
                output_fields = self._shifted_output_fields(source, position)
                if origin is None:
                    mean = output_fields.abs().square().mean(dim=0)
                    _, patch_residual = self._loss(mean, position, n * n)
                    del mean
                else:
                    patch_residual = residual
                # Reuse output_fields as output complex gradient: 2/M * residual * y
                output_fields.mul_(patch_residual).mul_(2 / m)
                if origin is None:
                    del patch_residual
                for phase_origin, phase_window in self._input_tiles(z1, position):
                    phase_grad = self._tile_pair_batched(
                        z1, output_fields, phase_origin, position, adjoint=True,
                    )
                    inv_mod = torch.exp(-1j * self.state.read("phase", phase_window))
                    phase_grad.mul_(inv_mod)
                    del inv_mod
                    phase_input = self._shifted_phase_input(source, phase_origin)
                    phase_input.imag.neg_()
                    phase_input.mul_(phase_grad)
                    self.state.add(1, phase_window, phase_input.imag.sum(dim=0))
                    del phase_input
                    for amp_origin, amp_window in self._input_tiles(zh, phase_origin):
                        amp_grad = self._tile_pair_batched(
                            zh, phase_grad, amp_origin, phase_origin, adjoint=True,
                        )
                        waves = _wave_batch(source, amp_window, self.device)
                        waves.mul_(amp_grad.conj())
                        self.state.add(0, amp_window, waves.real.sum(dim=0))
                        del waves, amp_grad
                    del phase_grad
                del output_fields
        else:
            output, phase_input = self._dense_output(source, retain_phase=True)
            if origin is None:
                output.mul_(residual).mul_(2 / m)
            else:
                window = window_at(origin, t)
                patch_gradient = output[:, *window].clone().mul_(residual).mul_(2 / m)
                output.zero_()
                output[:, *window].copy_(patch_gradient)
                del patch_gradient
            gradient = _propagate_batched(output, self.stages[1].otf, self._full_crop, adjoint=True)
            del output
            full = (slice(0, n), slice(0, n))
            inv_mod = torch.exp(-1j * self.state.read("phase", full))
            gradient.mul_(inv_mod)
            del inv_mod
            phase_input.imag.neg_()
            phase_input.mul_(gradient)
            self.state.add(1, full, phase_input.imag.sum(dim=0))
            del phase_input
            amplitude_gradient = _propagate_batched(
                gradient, self.stages[0].otf, self._full_crop, adjoint=True,
            )
            del gradient
            waves = _wave_batch(source, full, self.device)
            waves.mul_(amplitude_gradient.conj())
            self.state.add(0, full, waves.real.sum(dim=0))
            del waves, amplitude_gradient
        self.state.finish_gradients()

    def skip_statistics(self, origin):
        if not self.is_shifted:
            return {"enabled": False, "method": "not applicable to full ASM"}
        observations = self._observations(origin)
        zh, screen = self.stages
        enumerate_inputs = supported_inputs if self.config.skip_zero else (
            lambda p, o: zip(p.origins, p.windows)
        )
        j_origins = [j for k in observations for j, _ in enumerate_inputs(screen, k)]
        possible_z1 = len(observations) * len(self.origins)
        possible_zh = len(j_origins) * len(self.origins)
        used_zh = sum(sum(1 for _ in enumerate_inputs(zh, j)) for j in j_origins)
        return dict(
            enabled=self.config.skip_zero,
            method="conservative soft-mask support; exact-zero only",
            applicable={
                label: support_radius(stage) is not None
                for label, stage in zip(("Zh", "Z1"), self.stages)
            },
            radius_pixels={
                label: support_radius(stage)
                for label, stage in zip(("Zh", "Z1"), self.stages)
            },
            Z1=dict(candidates=possible_z1, used=len(j_origins), skipped=possible_z1 - len(j_origins)),
            Zh=dict(candidates=possible_zh, used=used_zh, skipped=possible_zh - used_zh),
            note="per batched field evaluation; Zh candidates are conditional on retained Z1 tiles",
        )
