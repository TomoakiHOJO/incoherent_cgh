"""Manual coherent ASM/C comparison with matched five-plane retained state."""
from itertools import product
from types import SimpleNamespace

import torch

from optics.cgh_comparison_state import CoherentComparisonState
from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.propagation import MemoryEfficientAngularSpectrum
from optics.tile_support import supported_inputs, support_radius
from optics.tile_support import window_at


class MatchedCoherentComparison:
    """Optimize exp(alpha) exp(i theta); no random incident wave or autograd API."""

    def __init__(self, config, method, device, *, directory=None):
        if method not in ("asm_gpu", "shifted_gpu", "shifted_ssd"):
            raise ValueError("Unknown comparison method")
        if (method == "shifted_ssd") != (directory is not None):
            raise ValueError("Only shifted_ssd requires an SSD scratch directory")
        self.config, self.method, self.device = config, method, torch.device(device)
        processing_side = config.size if method == "asm_gpu" else config.tile
        self.state = CoherentComparisonState(config.size, processing_side, device,
                                             directory=directory, rate=config.rate)
        self.origins = tuple(product(range(0, config.size, config.tile), repeat=2))
        self.windows = self.state.windows
        if method == "asm_gpu":
            self.stage = MemoryEfficientAngularSpectrum(
                SimpleNamespace(nx=config.size, ny=config.size, lambdas=config.wavelength),
                config.z1, config.pitch, config.pitch, pad_factor=2,
                transfer_phase_dtype=torch.float32,
            ).to(device)
        else:
            self.stage = IncoherentTilePropagation(
                execution_mode="memory", transfer_phase_dtype=torch.float32,
                field_size=config.size, tile_size=config.tile, wavelength=config.wavelength,
                z=config.z1, pitch=config.pitch, pad_factor=2, bandlimit=config.bandlimit,
                mask_type=config.mask_type, mask_delta_pixels=config.mask_delta_pixels,
                boundary_weight=config.boundary_weight, nyquist_average=config.nyquist_average,
            ).to(device)
        self.stages = (self.stage,)

    def source(self, generator):
        return None

    def _observations(self, origin):
        if origin is None:
            return self.origins
        if self.method == "asm_gpu":
            n, t = self.config.size, self.config.tile
            valid = (len(origin) == 2 and all(isinstance(x, int) and 0 <= x <= n-t and x % t == 0
                                             for x in origin))
        else:
            valid = origin in self.origins
        if not valid:
            raise ValueError("Use an aligned, in-bounds T×T patch")
        return (origin,)

    def _inputs(self, origin):
        return supported_inputs(self.stage, origin) if self.config.skip_zero else zip(self.origins, self.windows)

    @torch.no_grad()
    def prepare(self):
        n, t = self.config.size, self.config.tile
        if self.method != "asm_gpu":
            value = torch.zeros((t, t), dtype=torch.complex64, device=self.device)
            transfer = self.stage._transfer((0, 0), value)
            del transfer, value
        side = 2*(n if self.method == "asm_gpu" else t)
        work = torch.zeros((side, side), dtype=torch.complex64, device=self.device)
        self.stage.fft.transform_(work)
        self.stage.fft.transform_(work, inverse=True)

    @property
    def workspace_sizes(self):
        return [list(self.stage.fft.workspace_sizes)]

    def resident_tensors(self):
        arrays = ({"common."+name: value for name, value in self.state.arrays.items()}
                  if self.state.directory is None else {})
        if self.method == "asm_gpu":
            arrays["Z1.H"] = self.stage.otf
        elif self.stage.base._base is not None:
            arrays.update({"Z1.H0": self.stage.base._base, "Z1.frequency": self.stage.base._frequency})
        return arrays

    @torch.no_grad()
    def _output(self, origin):
        n, t = self.config.size, self.config.tile
        amplitude = self.state.read("log_amplitude", ()).exp()
        if self.method == "asm_gpu":
            full = (slice(None), slice(None))
            field = torch.exp(1j*self.state.read("phase", full)).mul_(amplitude)
            return self.stage.propagate_manual(field)
        field = torch.zeros((t, t), dtype=torch.complex64, device=self.device)
        for inp, window in self._inputs(origin):
            value = torch.exp(1j*self.state.read("phase", window)).mul_(amplitude)
            field.add_(self.stage.tile_pair(value, inp, origin))
            del value
        return field

    @torch.no_grad()
    def _loss(self, field, origin, pixels):
        window = (slice(None), slice(None)) if origin is None else window_at(origin, self.config.tile)
        difference = field.abs().square_().sub_(self.state.read("target", window))
        return difference.square().sum()/pixels, difference.mul_(2/pixels)

    @torch.no_grad()
    def forward(self, source, origin):
        self._observations(origin)
        self.state.begin_gradients()
        pixels = self.config.size**2 if origin is None else self.config.tile**2
        if self.method == "asm_gpu":
            field = self._output(None)
            return self._loss(field if origin is None else field[window_at(origin, self.config.tile)], origin, pixels)
        loss = torch.zeros((), device=self.device)
        for position in self._observations(origin):
            field = self._output(position)
            value, residual = self._loss(field, position, pixels)
            loss.add_(value)
            del field
            if origin is None:
                del residual
        return loss, residual if origin is not None else None

    @torch.no_grad()
    def backward(self, source, origin, residual):
        if self.state.stage != "accumulating":
            raise RuntimeError("Call forward before backward")
        t = self.config.tile
        amplitude = self.state.read("log_amplitude", ()).exp()
        if self.method == "asm_gpu":
            output = self._output(None)
            if origin is None:
                output.mul_(residual).mul_(2)
            else:
                window = window_at(origin, t)
                piece = output[window].clone().mul_(residual).mul_(2)
                output.zero_()
                output[window].copy_(piece)
                del piece
            gradient = self.stage.propagate_manual(output, adjoint=True)
            del output
            full = (slice(None), slice(None))
            value = torch.exp(-1j*self.state.read("phase", full)).mul_(amplitude).mul_(gradient)
            self.state.add(0, full, value.imag)
            self.state.add(1, (), value.real.sum())
            del gradient, value
            self.state.finish_gradients()
            return
        else:
            groups = ((position, residual, self._inputs(position)) for position in self._observations(origin))
        for position, patch_residual, inputs in groups:
            if self.method != "asm_gpu":
                output = self._output(position)
                if origin is None:
                    _, patch_residual = self._loss(output, position, self.config.size**2)
                output.mul_(patch_residual).mul_(2)
            for inp, window in inputs:
                g = self.stage.tile_pair(output, inp, position, adjoint=True)
                value = torch.exp(-1j*self.state.read("phase", window)).mul_(amplitude).mul_(g)
                self.state.add(0, window, value.imag)
                self.state.add(1, (), value.real.sum())
                del g, value
            if self.method != "asm_gpu":
                del output, patch_residual
        self.state.finish_gradients()

    def skip_statistics(self, origin):
        if self.method == "asm_gpu":
            return {"enabled": False, "method": "not applicable to full ASM"}
        origins = self._observations(origin)
        total = len(origins)*len(self.origins)
        used = sum(sum(1 for _ in self._inputs(position)) for position in origins)
        return dict(enabled=self.config.skip_zero, applicable=support_radius(self.stage) is not None,
                    method="conservative exact-zero soft-mask support", candidates=total, used=used,
                    skipped=total-used)
