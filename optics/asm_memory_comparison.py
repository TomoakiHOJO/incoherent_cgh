"""Matched ASM/shifted-ASM comparison defined by asm_memory_comparison_policy.md.

Both paths use manual first-order adjoints and recompute each incident wave.
Only the storage policy changes between the resident and SSD shifted paths.
Existing general inverse experiments keep their independent execution policies.
"""
from dataclasses import dataclass
from itertools import product
import math
from types import SimpleNamespace

import torch

from optics.cgh_comparison_state import ComparisonState
from optics.incoherent_streamed import StreamedIncoherentPatches
from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.propagation import MemoryEfficientAngularSpectrum
from optics.region_wavefront_replay import RegionWavefrontReplay
from optics.tile_support import supported_inputs, support_radius
from optics.tile_support import window_at


@dataclass(frozen=True)
class ComparisonConfig:
    size: int
    tile: int
    region: int | None = None
    wavefronts: int = 30
    wavelength: float = 633e-9
    pitch: float = 1e-5
    zh: float = .03
    z1: float = .05
    rate: float = .05
    amplitude_max: float = 4.
    mask_type: str = "soft"
    mask_delta_pixels: float = 16.
    boundary_weight: float = .5
    nyquist_average: bool = True
    bandlimit: bool = True
    phase_seed: int = 42
    noise_seed: int = 43
    patch_seed: int = 45
    paired: bool = False
    skip_zero: bool = True
    paired: bool = False
    skip_zero: bool = True
    cache_transfer: bool = False

    def __post_init__(self):
        if any(not isinstance(x, int) or isinstance(x, bool) or x < 1
               for x in (self.size, self.tile, self.wavefronts)):
            raise ValueError("N, T and M must be positive integers")
        if self.size % self.tile:
            raise ValueError("T must divide N")
        if self.region is not None and (
            not isinstance(self.region, int) or isinstance(self.region, bool)
            or self.region < 1 or self.size % self.region
        ):
            raise ValueError("The legacy RNG region must be a positive divisor of N")
        if any(not math.isfinite(x) or x <= 0 for x in (
                self.wavelength, self.pitch, self.zh, self.z1, self.rate, self.amplitude_max)):
            raise ValueError("Optical and optimizer scales must be finite and positive")
        # The comparison requires the fixed H0 plus a transient masked shift.
        if not self.bandlimit:
            raise ValueError("Use bandlimit=True; this comparison requires resident H0 caches")


class MatchedIncoherentComparison:
    """Three configurations: asm_gpu, shifted_gpu, shifted_ssd.

    Full observation is supported separately from one aligned in-bounds patch.
    For full shifted observation, backward regenerates each patch's mean rather
    than retaining an N² mean/residual. No holograms/moments change in that pass.
    """

    def __init__(self, config, method, device, *, directory=None):
        if method not in ("asm_gpu", "shifted_gpu", "shifted_ssd"):
            raise ValueError("Unknown comparison method")
        if (method == "shifted_ssd") != (directory is not None):
            raise ValueError("Only shifted_ssd requires an SSD scratch directory")
        self.config, self.method, self.device = config, method, torch.device(device)
        # Full ASM has no propagation/optimizer tile. T selects observations only.
        processing_side = config.size if method == "asm_gpu" else config.tile
        self.wavefront_region_size = config.region if config.region is not None else processing_side
        self.state = ComparisonState(config.size, processing_side, device, directory=directory,
                                     rate=config.rate, amplitude_max=config.amplitude_max)
        self.origins = tuple(product(range(0, config.size, config.tile), repeat=2))
        self.windows = self.state.windows
        if method == "asm_gpu":
            self.stages = tuple(MemoryEfficientAngularSpectrum(
                SimpleNamespace(nx=config.size, ny=config.size, lambdas=config.wavelength),
                distance, config.pitch, config.pitch, pad_factor=2,
                transfer_phase_dtype=torch.float32,
            ).to(device) for distance in (config.zh, config.z1))
            self.stream = None
        else:
            self.stages = tuple(IncoherentTilePropagation(
                execution_mode="memory", transfer_phase_dtype=torch.float32, cache_transfer=config.cache_transfer,
                field_size=config.size, tile_size=config.tile, wavelength=config.wavelength,
                z=distance, pitch=config.pitch, pad_factor=2, bandlimit=config.bandlimit,
                mask_type=config.mask_type, mask_delta_pixels=config.mask_delta_pixels,
                boundary_weight=config.boundary_weight, nyquist_average=config.nyquist_average,
            ).to(device) for distance in (config.zh, config.z1))
            self.stream = StreamedIncoherentPatches(
                self.stages[0], {"Z1": self.stages[1]}, {"Z1": (0, 0)},
                input_tiles=supported_inputs if config.skip_zero else None,
            )

    def source(self, generator):
        c = self.config
        return RegionWavefrontReplay(c.wavefronts, c.size, generator, region_size=self.wavefront_region_size)

    def _observations(self, origin):
        if origin is None:
            return self.origins
        if self.stream is None:
            n, t = self.config.size, self.config.tile
            valid = (len(origin) == 2 and all(isinstance(x, int) and 0 <= x <= n-t and x % t == 0
                                             for x in origin))
        else:
            valid = origin in self.origins
        if not valid:
            raise ValueError("Use an aligned, in-bounds T×T observation patch")
        return (origin,)

    @torch.no_grad()
    def prepare(self):
        """Build both read-only caches and FFT plans before timing an iteration."""
        for stage in self.stages:
            side = 2 * (self.config.size if self.stream is None else self.config.tile)
            if self.stream is not None:
                value = torch.zeros((self.config.tile,)*2, dtype=torch.complex64, device=self.device)
                transfer = stage._transfer((0, 0), value)
                del transfer, value
            work = torch.zeros((side, side), dtype=torch.complex64, device=self.device)
            stage.fft.transform_(work)
            stage.fft.transform_(work, inverse=True)
            del work

    @property
    def workspace_sizes(self):
        return [list(stage.fft.workspace_sizes) for stage in self.stages]

    def resident_tensors(self):
        """Independent retained arrays only; views are deduplicated by storage."""
        result = {}
        if self.state.directory is None:
            result.update({"common."+name: value for name, value in self.state.arrays.items()})
        for label, stage in zip(("Zh", "Z1"), self.stages):
            if self.stream is None:
                result[label+".H"] = stage.otf
            elif stage.base._base is not None:
                result[label+".H0"] = stage.base._base
                result[label+".frequency"] = stage.base._frequency
            if self.stream is not None:
                for i, value in enumerate(
                    stage._pair_transfer_cache.values()
                ):
                    result[f"{label}.cached_H.{i}"] = value
        return result

    @torch.no_grad()
    def _dense_phase(self, wave):
        # Request the full incident field and reuse its storage for a*w.
        full = (slice(0, self.config.size), slice(0, self.config.size))
        field = wave[full]
        field.mul_(self.state.read("amplitude", full))
        result = self.stages[0].propagate_manual(field)
        del field
        return result

    @torch.no_grad()
    def _modulate(self, field):
        full = (slice(None), slice(None))
        value = torch.exp(1j * self.state.read("phase", full))
        field.mul_(value)
        del value

    @torch.no_grad()
    def _dense_output(self, wave, *, retain_phase=False):
        phase_input = self._dense_phase(wave)
        modulated = phase_input.clone() if retain_phase else phase_input
        self._modulate(modulated)
        output = self.stages[1].propagate_manual(modulated)
        del modulated
        return (output, phase_input) if retain_phase else output

    @torch.no_grad()
    def _shifted_mean(self, source, origin):
        self.stream.patches["Z1"] = origin
        mean = torch.zeros((self.config.tile,)*2, device=self.device)
        for (wave,) in source.batches(1, self.device):
            value = self.stream.intensities(self.state.amplitude, self.state.phase, wave)["Z1"]
            mean.add_(value, alpha=1 / len(source))
            del value, wave
        return mean

    @torch.no_grad()
    def _loss(self, mean, origin, pixels):
        difference = mean.sub_(self.state.read("target", window_at(origin, self.config.tile)))
        loss = difference.square().sum() / pixels
        return loss, difference.mul_(2 / pixels)

    @torch.no_grad()
    def forward(self, source, origin):
        self._observations(origin)

        if self.stream is not None and self.config.cache_transfer:
            if origin is None:
                raise ValueError(
                    "Cache experiment requires patch observation"
                )
            self.stages[1].clear_pair_transfer_cache()
        self.state.begin_gradients()
        n, t = self.config.size, self.config.tile
        pixels = n*n if origin is None else t*t
        if self.stream is not None:
            loss = torch.zeros((), device=self.device)
            for position in self._observations(origin):
                value, residual = self._loss(self._shifted_mean(source, position), position, pixels)
                loss.add_(value)
                if origin is None:
                    del residual
            # No full-screen residual is retained by tiled propagation.
            return loss, residual if origin is not None else None

        mean = torch.zeros((n, n) if origin is None else (t, t), device=self.device)
        for (wave,) in source.batches(1, self.device):
            output = self._dense_output(wave)
            selected = output if origin is None else output[window_at(origin, t)]
            mean.add_(selected.abs().square_(), alpha=1 / len(source))
            del selected, output, wave
        if origin is not None:
            return self._loss(mean, origin, pixels)
        mean.sub_(self.state.arrays["target"])
        loss = mean.square().sum() / pixels
        return loss, mean.mul_(2 / pixels)

    @torch.no_grad()
    def backward(self, source, origin, residual):
        self._observations(origin)
        if self.state.stage != "accumulating":
            raise RuntimeError("Call forward to start this iteration before backward")
        n, t = self.config.size, self.config.tile
        if self.stream is not None:
            accumulate = self.stream.accumulate_paired if self.config.paired else self.stream.accumulate
            for position in self._observations(origin):
                if origin is None:
                    _, patch_residual = self._loss(self._shifted_mean(source, position), position, n*n)
                else:
                    patch_residual = residual
                self.stream.patches["Z1"] = position
                for (wave,) in source.batches(1, self.device):
                    accumulate(self.state.amplitude, self.state.phase, wave,
                               {"Z1": patch_residual}, len(source), add=self.state.add)
                    del wave
                del patch_residual
        else:
            for (wave,) in source.batches(1, self.device):
                output, phase_input = self._dense_output(wave, retain_phase=True)
                if origin is None:
                    output.mul_(residual).mul_(2 / len(source))
                else:
                    window = window_at(origin, t)
                    patch_gradient = output[window].clone().mul_(residual).mul_(2 / len(source))
                    output.zero_()
                    output[window].copy_(patch_gradient)
                    del patch_gradient
                gradient = self.stages[1].propagate_manual(output, adjoint=True)
                del output
                full = (slice(None), slice(None))
                # All elementwise derivatives operate on the whole N×N field.
                gradient.mul_(torch.exp(-1j * self.state.read("phase", full)))
                # phase_input has reached its last use: reuse it for conj(u)*g.
                phase_input.imag.neg_()
                phase_input.mul_(gradient)
                self.state.add(1, full, phase_input.imag)
                del phase_input
                amplitude_gradient = self.stages[0].propagate_manual(gradient, adjoint=True)
                del gradient
                # Regenerate the forward incident field and reuse its storage.
                value = wave[(slice(0, n), slice(0, n))]
                value.mul_(amplitude_gradient.conj())
                self.state.add(0, full, value.real)
                del value, amplitude_gradient, wave
        self.state.finish_gradients()

    def skip_statistics(self, origin):
        """CPU geometry counts per output evaluation (not inferred FFT counts)."""
        if self.stream is None:
            return {"enabled": False, "method": "not applicable to full ASM"}
        observations = self._observations(origin)
        zh, screen = self.stages
        enumerate_inputs = supported_inputs if self.config.skip_zero else (
            lambda p, o: zip(p.origins, p.windows))
        j_origins = [j for k in observations for j, _ in enumerate_inputs(screen, k)]
        possible_z1 = len(observations)*len(self.origins)
        possible_zh = len(j_origins)*len(self.origins)
        used_zh = sum(sum(1 for _ in enumerate_inputs(zh, j)) for j in j_origins)
        return dict(enabled=self.config.skip_zero, method="conservative soft-mask support; exact-zero only",
                    applicable={label: support_radius(stage) is not None
                                for label, stage in zip(("Zh", "Z1"), self.stages)},
                    radius_pixels={label: support_radius(stage)
                                   for label, stage in zip(("Zh", "Z1"), self.stages)},
                    Z1=dict(candidates=possible_z1, used=len(j_origins), skipped=possible_z1-len(j_origins)),
                    Zh=dict(candidates=possible_zh, used=used_zh, skipped=possible_zh-used_zh),
                    note="per field evaluation; Zh candidates are conditional on retained Z1 tiles")
