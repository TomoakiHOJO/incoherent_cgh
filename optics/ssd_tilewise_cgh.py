"""SSD-backed CGH updates using the existing in-place 2D propagation kernels."""

from itertools import product
import math
from weakref import proxy

import numpy as np
import torch

from optics.incoherent_streamed import StreamedIncoherentPatches
from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.incoherent_tilewise_adam import apply_adam_tile, update_adam_moments
from optics.ssd_asm import SSDAngularSpectrum
from optics.tilewise_cgh import optics_options, window_at


def supported_inputs(propagator, origin):
    """Cull only pairs whose soft band-limit is identically zero.

    At every admissible frequency and Nyquist alias, |fx| and |fy| are at
    most 1/(2*pitch). Bounding |z*fx/fz| and |z*fy/fz| gives a conservative
    rectangular bound on supported shifts. The extra pixel covers rounding.
    """
    pitch = propagator.pitch
    nyquist = 0.5 / pitch
    minimum_fz_sq = propagator.wavelength**(-2) - 2 * nyquist**2
    if propagator.mask_type != "soft" or not propagator.bandlimit or minimum_fz_sq <= 0:
        return zip(propagator.origins, propagator.windows)

    radius = math.ceil(
        propagator.fft_size / 2 + propagator.mask_delta_pixels
        + propagator.z * nyquist / (math.sqrt(minimum_fz_sq) * pitch) + 1
    )
    tile = propagator.tile_size

    def grid(center):
        first = max(0, math.ceil((center - radius) / tile) * tile)
        last = min(propagator.field_size - tile, center + radius)
        return range(first, last + 1, tile)

    return ((pair, window_at(pair, tile)) for pair in product(grid(origin[0]), grid(origin[1])))


class _DiskParameter:
    """Read only the requested parameter tile into the streamed optical code."""

    dtype = torch.float32

    def __init__(self, array, device):
        self.array, self.device = array, device

    def __getitem__(self, window):
        return torch.from_numpy(self.array[window]).to(self.device, copy=True)

    def new_zeros(self, shape, *, dtype):
        return torch.zeros(shape, dtype=dtype, device=self.device)


class _DiskAdam:
    def __init__(self, owner, parameters):
        self.owner = proxy(owner)
        self.parameters = parameters
        self.gradients = tuple(owner.plane(f"gradient_{i}") for i in range(len(parameters)))
        self.moments = tuple(owner.plane(f"first_moment_{i}") for i in range(len(parameters)))
        self.variances = tuple(owner.plane(f"second_moment_{i}") for i in range(len(parameters)))
        self.touched = [set() for _ in parameters]
        self.active = [set() for _ in parameters]
        self.iteration = 0

    def begin_gradients(self):
        for touched in self.touched:
            touched.clear()

    def add(self, index, window, value):
        origin = (window[0].start, window[1].start)
        cpu = value.detach().cpu().numpy()
        gradient = self.gradients[index][window]
        if origin in self.touched[index]:
            gradient += cpu
        else:
            gradient[:] = cpu
            self.touched[index].add(origin)

    def flush_gradients(self):
        for gradient in self.gradients:
            gradient.flush()

    def step(self, rate, projections):
        self.iteration += 1
        owner = self.owner
        for index, (parameter, moment, variance, projection) in enumerate(zip(
                self.parameters, self.moments, self.variances, projections)):
            self.active[index].update(self.touched[index])
            for origin in sorted(self.active[index]):
                window = window_at(origin, owner.tile)
                p, m, v = (owner.read(array, window) for array in (parameter, moment, variance))
                gradient = (owner.read(self.gradients[index], window)
                            if origin in self.touched[index] else torch.zeros_like(p))
                update_adam_moments(m, v, gradient)
                apply_adam_tile(p, m, v, self.iteration, rate)
                if projection is not None:
                    projection(p)
                for array, value in ((parameter, p), (moment, m), (variance, v)):
                    owner.write(array, window, value)
                del p, m, v, gradient, value
            for array in (parameter, moment, variance):
                array.flush()


class _DiskCGH:
    def __init__(self, directory, size, tile, device):
        if size <= 0 or tile <= 0 or size % tile:
            raise ValueError("tile must divide the plane size")
        self.directory, self.size, self.tile = directory, size, tile
        self.device = torch.device(device)
        self.strips = tuple(slice(i, i+tile) for i in range(0, size, tile))
        self.phase, self.target = self.plane("phase"), self.plane("target")

    def plane(self, name, dtype=np.float32):
        return np.lib.format.open_memmap(
            self.directory / f"{name}.npy", "w+", dtype, (self.size, self.size),
        )

    def read(self, array, window):
        return torch.from_numpy(array[window]).to(self.device, copy=True)

    @staticmethod
    def write(array, window, value):
        array[window] = value.detach().cpu().numpy()

    def initialize(self, target, *, phase_seed=42):
        rng = torch.Generator().manual_seed(phase_seed)
        for rows in self.strips:
            self.phase[rows] = (torch.rand(self.tile, self.size, generator=rng) * (2 * torch.pi)).numpy()
            self.target[rows] = target[rows]
        for array in (self.phase, self.target):
            array.flush()

    def patch_loss(self, intensity, origin, *, scale=1.0):
        top, left = origin
        x0, y0 = max(0, top), max(0, left)
        x1, y1 = min(self.size, top+self.tile), min(self.size, left+self.tile)
        if x0 >= x1 or y0 >= y1:
            raise ValueError("patch must overlap target")
        patch = (slice(x0-top, x1-top), slice(y0-left, y1-left))
        difference = torch.zeros_like(intensity)
        difference[patch] = intensity[patch] - self.read(
            self.target, (slice(x0, x1), slice(y0, y1)),
        )
        return scale * difference.square().mean(), difference.mul_(scale * 2 / intensity.numel())


class SSDCoherentUpdate(_DiskCGH):
    """Coherent optimization with either full ASM or one Shifted ASM patch."""

    def __init__(self, directory, size, tile, device, *, method, distance=.03, rate=.02):
        super().__init__(directory, size, tile, device)
        if method not in ("asm", "c"):
            raise ValueError("method must be asm or c")
        self.distance, self.rate = distance, rate
        self.adam = _DiskAdam(self, (self.phase,))
        self.alpha, self.first, self.second = (torch.zeros((), device=device) for _ in range(3))
        if method == "asm":
            self.asm = SSDAngularSpectrum(size, tile, device, wavelength=633e-9, pitch=1e-5)
            self.field = self.plane("field", np.complex64)
        else:
            self.asm = None
            self.patch = IncoherentTilePropagation(
                execution_mode="memory", transfer_phase_dtype=torch.float32,
                **optics_options(size, tile, distance),
            ).to(device)

    @property
    def workspace_sizes(self):
        return (self.asm.fft if self.asm is not None else self.patch.fft).workspace_sizes

    @torch.no_grad()
    def forward(self, origin):
        amplitude = self.alpha.exp()
        if self.asm is None:
            field = torch.zeros((self.tile, self.tile), dtype=torch.complex64, device=self.device)
            for inp, window in supported_inputs(self.patch, origin):
                input_tile = torch.exp(1j * self.read(self.phase, window)).mul_(amplitude)
                field.add_(self.patch.tile_pair(input_tile, inp, origin))
                del input_tile
            loss, residual = self.patch_loss(field.abs().square_(), origin)
            self.output_gradient = field.mul_(residual).mul_(2)
            return loss

        for rows in self.strips:
            window = (rows, slice(None))
            self.write(self.field, window, torch.exp(1j * self.read(self.phase, window)).mul_(amplitude))
        self.asm.propagate(self.field, self.field, self.distance)
        loss = torch.zeros((), device=self.device)
        for rows in self.strips:
            window = (rows, slice(None))
            field = self.read(self.field, window)
            difference = field.abs().square_().sub_(self.read(self.target, window))
            loss.add_(difference.square().sum() / self.size**2)
            self.write(self.field, window, field.mul_(difference).mul_(4 / self.size**2))
        self.field.flush()
        return loss

    @torch.no_grad()
    def backward(self, origin):
        self.adam.begin_gradients()
        amplitude = self.alpha.exp()
        self.alpha_gradient = torch.zeros_like(self.alpha)
        if self.asm is None:
            tiles = supported_inputs(self.patch, origin)
        else:
            self.asm.propagate(self.field, self.field, self.distance, adjoint=True)
            tiles = ((None, win) for win in product(self.strips, repeat=2))

        for inp, window in tiles:
            g = (self.patch.tile_pair(self.output_gradient, inp, origin, adjoint=True)
                 if self.asm is None else self.read(self.field, window))
            g.mul_(torch.exp(-1j * self.read(self.phase, window))).mul_(amplitude)
            self.adam.add(0, window, g.imag)
            self.alpha_gradient.add_(g.real.sum())
            del g
        if self.asm is None:
            del self.output_gradient
        self.adam.flush_gradients()

    @torch.no_grad()
    def update(self):
        self.adam.step(self.rate, (None,))
        update_adam_moments(self.first, self.second, self.alpha_gradient)
        apply_adam_tile(self.alpha, self.first, self.second, self.adam.iteration, self.rate)


class SSDFullTilesCUpdate(_DiskCGH):
    """Full tiled Zh and one sampled Shifted ASM output patch at Z1."""

    def __init__(self, directory, size, tile, device, *, zh=.03, z1=.05, rate=.05, paired=False):
        super().__init__(directory, size, tile, device)
        self.amplitude = self.plane("amplitude")
        self.parameters = tuple(_DiskParameter(p, self.device) for p in (self.amplitude, self.phase))
        self.adam = _DiskAdam(self, (self.amplitude, self.phase))
        self.rate = rate
        self.paired = paired
        self.stages = tuple(IncoherentTilePropagation(
            execution_mode="memory", transfer_phase_dtype=torch.float32,
            **optics_options(size, tile, distance),
        ).to(device) for distance in (zh, z1))
        self.stream = StreamedIncoherentPatches(
            self.stages[0], {"Z1": self.stages[1]}, {"Z1": (0, 0)}, input_tiles=supported_inputs,
        )

    @property
    def workspace_sizes(self):
        return tuple(size for stage in self.stages for size in stage.fft.workspace_sizes)

    def initialize(self, target, *, phase_seed=42):
        super().initialize(target, phase_seed=phase_seed)
        self.amplitude[:] = 1
        self.amplitude.flush()

    @torch.no_grad()
    def forward(self, source, origin):
        self.stream.patches["Z1"] = origin
        mean = torch.zeros((self.tile, self.tile), device=self.device)
        for (wave,) in source.batches(1, self.device):
            mean.add_(self.stream.intensities(*self.parameters, wave)["Z1"], alpha=1 / len(source))
        scale = ((self.size + self.tile - 1) / self.size)**2
        loss, self.residual = self.patch_loss(mean, origin, scale=scale)
        return loss

    @torch.no_grad()
    def backward(self, source):
        self.adam.begin_gradients()
        accumulate = self.stream.accumulate_paired if self.paired else self.stream.accumulate
        for (wave,) in source.batches(1, self.device):
            accumulate(*self.parameters, wave, {"Z1": self.residual},
                       len(source), add=self.adam.add)
        del self.residual
        self.adam.flush_gradients()

    @torch.no_grad()
    def update(self):
        self.adam.step(self.rate, (lambda p: p.clamp_(0, 4), lambda p: p.remainder_(2*torch.pi)))
