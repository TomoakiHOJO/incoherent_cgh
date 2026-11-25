"""Nine independent float32 state planes, resident or file-backed.

Only I/O uses NumPy: gradient addition, moments and projection run on the
execution device. No optimizer state or parameter is mutated during backward.
"""
from itertools import product
from pathlib import Path

import numpy as np
import torch

from optics.incoherent_tilewise_adam import apply_adam_tile, update_adam_moments


NAMES = ("amplitude", "phase", "target", "grad_a", "grad_theta",
         "m_a", "m_theta", "v_a", "v_theta")


class StoredPlane:
    dtype = torch.float32

    def __init__(self, array, device):
        self.array, self.device = array, torch.device(device)

    def __getitem__(self, window):
        if isinstance(self.array, torch.Tensor):
            return self.array[window]
        value = self.array if self.array.ndim == 0 else self.array[window]
        return torch.from_numpy(value).to(self.device, copy=True)

    def new_zeros(self, shape, *, dtype):
        return torch.zeros(shape, dtype=dtype, device=self.device)


class ComparisonState:
    """Exactly nine retained state planes, with an explicit global Adam barrier."""

    names = NAMES
    scalar_names = ()
    parameter_specs = (("amplitude", "grad_a", "m_a", "v_a"),
                       ("phase", "grad_theta", "m_theta", "v_theta"))

    def __init__(self, size, tile, device, *, directory=None, rate=.05, amplitude_max=4.):
        self.size, self.tile, self.device = size, tile, torch.device(device)
        self.directory = Path(directory) if directory is not None else None
        self.rate, self.amplitude_max = rate, amplitude_max
        self.windows = tuple((slice(x, x+tile), slice(y, y+tile))
                             for x, y in product(range(0, size, tile), repeat=2))
        self.arrays = {}
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            if any((self.directory / f"{name}.npy").exists() for name in self.names):
                raise FileExistsError("Use a new scratch directory; existing state is protected")
        for name in self.names:
            shape = () if name in self.scalar_names else (size, size)
            self.arrays[name] = (
                torch.zeros(shape, device=self.device, dtype=torch.float32)
                if self.directory is None else np.lib.format.open_memmap(
                    self.directory / f"{name}.npy", "w+", np.float32, shape,
                )
            )
        self.amplitude = (StoredPlane(self.arrays["amplitude"], self.device)
                          if "amplitude" in self.arrays else None)
        self.phase = StoredPlane(self.arrays["phase"], self.device)
        self.iteration, self.stage = 0, "ready"

    def read(self, name, window):
        return StoredPlane(self.arrays[name], self.device)[window]

    def write(self, name, window, value):
        array = self.arrays[name]
        if isinstance(array, torch.Tensor):
            array[window].copy_(value)
        else:
            array[window] = value.detach().cpu().numpy()

    def flush(self, names):
        if self.directory is not None:
            for name in names:
                self.arrays[name].flush()

    def windows_for(self, name):
        return ((),) if name in self.scalar_names else self.windows

    @property
    def logical_bytes(self):
        return sum(value.numel()*value.element_size() if isinstance(value, torch.Tensor)
                   else value.nbytes for value in self.arrays.values())

    @torch.no_grad()
    def initialize(self, target, *, seed=42):
        """Reset in place, including warmup state; retain no initialization inputs.

        Phase is generated in row order, independently of the propagation tile.
        CPU rows exist only during initialization and are freed before measuring.
        """
        generator = torch.Generator().manual_seed(seed)
        for row in range(self.size):
            window = (slice(row, row+1), slice(None))
            phase = torch.rand((1, self.size), generator=generator).mul_(2 * torch.pi)
            for name in self.names:
                if name in self.scalar_names:
                    continue
                if name == "phase":
                    value = phase
                elif name == "target":
                    value = torch.as_tensor(np.array(target[window], dtype=np.float32, copy=True))
                else:
                    value = torch.full((1, self.size), 1. if name == "amplitude" else 0.)
                self.write(name, window, value.to(self.device))
        for name in self.scalar_names:
            self.write(name, (), torch.zeros((), device=self.device))
        self.flush(self.names)
        self.iteration, self.stage = 0, "ready"

    @torch.no_grad()
    def begin_gradients(self):
        if self.stage != "ready":
            raise RuntimeError("Finish the previous update before starting gradients")
        for _, name, _, _ in self.parameter_specs:
            if self.directory is None:
                self.arrays[name].zero_()
            else:
                for window in self.windows_for(name):
                    shape = () if name in self.scalar_names else (self.tile, self.tile)
                    value = torch.zeros(shape, device=self.device)
                    self.write(name, window, value)
        self.stage = "accumulating"

    @torch.no_grad()
    def add(self, index, window, contribution):
        if self.stage != "accumulating":
            raise RuntimeError("Gradient contributions are allowed only during accumulation")
        name = self.parameter_specs[index][1]
        value = self.read(name, window)
        value.add_(contribution)
        if self.directory is not None:
            self.write(name, window, value)

    def finish_gradients(self):
        if self.stage != "accumulating":
            raise RuntimeError("No active accumulation")
        self.flush(tuple(spec[1] for spec in self.parameter_specs))
        self.stage = "gradients_complete"

    @torch.no_grad()
    def update_moments(self):
        if self.stage != "gradients_complete":
            raise RuntimeError("Both full gradients must be complete before updating moments")
        for parameter, gradient, moment, variance in self.parameter_specs:
            for window in self.windows_for(parameter):
                g, m, v = (self.read(name, window) for name in (gradient, moment, variance))
                update_adam_moments(m, v, g)
                if self.directory is not None:
                    self.write(moment, window, m)
                    self.write(variance, window, v)
                del g, m, v
        self.flush(tuple(name for spec in self.parameter_specs for name in spec[2:]))
        self.stage = "moments_complete"

    @torch.no_grad()
    def update_parameters(self):
        if self.stage != "moments_complete":
            raise RuntimeError("All moments must be complete before updating parameters")
        iteration = self.iteration + 1
        for parameter, _, moment, variance in self.parameter_specs:
            for window in self.windows_for(parameter):
                p, m, v = (self.read(name, window)
                           for name in (parameter, moment, variance))
                apply_adam_tile(p, m, v, iteration, self.rate)
                self.project(parameter, p)
                if self.directory is not None:
                    self.write(parameter, window, p)
                del p, m, v
        self.flush(tuple(spec[0] for spec in self.parameter_specs))
        self.iteration, self.stage = iteration, "ready"

    def project(self, name, value):
        if name == "amplitude":
            value.clamp_(0, self.amplitude_max)
        elif name == "phase":
            value.remainder_(2 * torch.pi)


class CoherentComparisonState(ComparisonState):
    """Five N² planes plus log-amplitude/gradient/m/v scalars, same Adam barriers."""

    names = ("phase", "target", "grad_theta", "m_theta", "v_theta",
             "log_amplitude", "grad_alpha", "m_alpha", "v_alpha")
    scalar_names = ("log_amplitude", "grad_alpha", "m_alpha", "v_alpha")
    parameter_specs = (("phase", "grad_theta", "m_theta", "v_theta"),
                       ("log_amplitude", "grad_alpha", "m_alpha", "v_alpha"))

    def project(self, name, value):
        # Match the established coherent experiment: unconstrained phase and
        # log-amplitude. Incoherent amplitude projection is a different model.
        pass
