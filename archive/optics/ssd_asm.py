"""SSD-backed incoherent CGH using whole-grid, in-place 2D FFTs."""

import numpy as np
import torch

from optics._tile_adjoint_fft import TileAdjointFFT
from optics.incoherent_tilewise_adam import apply_adam_tile, update_adam_moments


class SSDAngularSpectrum:
    """Apply full ASM or its adjoint to disk-backed complex64 planes."""

    def __init__(self, size, tile, device, *, wavelength, pitch):
        if size <= 0 or tile <= 0 or size % tile:
            raise ValueError("tile must divide the plane size")
        self.size = size
        self.device = torch.device(device)
        self.strips = tuple(slice(i, i + tile) for i in range(0, size, tile))
        self.fft_size = 2 * size
        self.center = slice(size // 2, size // 2 + size)
        self.fft = TileAdjointFFT()
        self.freq_sq = torch.fft.fftfreq(
            self.fft_size, d=pitch, device=device, dtype=torch.float32,
        ).square_()
        self.k_squared_minus_fx_squared = (1 / wavelength)**2 - self.freq_sq

    def read(self, array, rows, columns=slice(None)):
        return torch.from_numpy(array[rows, columns]).to(self.device, copy=True)

    @staticmethod
    def write(array, rows, value, columns=slice(None)):
        array[rows, columns] = value.detach().cpu().numpy()

    @torch.no_grad()
    def propagate(self, source, destination, distance, *, adjoint=False):
        expected = (self.size, self.size)
        if source.shape != expected or destination.shape != expected:
            raise ValueError("source and destination must match the square plane")
        if source.dtype != np.complex64 or destination.dtype != np.complex64:
            raise TypeError("source and destination must use complex64")

        work = torch.zeros((self.fft_size, self.fft_size), dtype=torch.complex64, device=self.device)
        center = work[self.center, self.center]
        for rows in self.strips:
            center[rows].copy_(self.read(source, rows))
        self.fft.transform_(work)

        # Generate the transfer in small strips. Each FFT still transforms the
        # entire padded grid in a single two-dimensional cuFFT invocation.
        for start in range(0, self.fft_size, 32):
            rows = slice(start, start + 32)
            angle = self.k_squared_minus_fx_squared[rows, None] - self.freq_sq[None, :]
            angle.clamp_min_(0).sqrt_().mul_(2 * torch.pi * (-distance if adjoint else distance))
            work[rows].mul_(torch.exp(1j * angle))
        del angle
        self.fft.transform_(work, inverse=True)
        normalization = 1 / work.numel()
        for rows in self.strips:
            self.write(destination, rows, center[rows].mul_(normalization))


class SSDIncoherentASM:
    """One-screen CGH with disk-backed holograms, fields, gradients and Adam."""

    def __init__(self, directory, size, tile, device, *, wavelength=633e-9,
                 pitch=1e-5, zh=.03, z1=.05, rate=.05):
        self.asm = SSDAngularSpectrum(size, tile, device, wavelength=wavelength, pitch=pitch)
        self.device, self.size, self.tile = torch.device(device), size, tile
        self.zh, self.z1, self.rate = zh, z1, rate
        self.iteration = 0

        def plane(name, dtype=np.float32):
            return np.lib.format.open_memmap(directory / (name + ".npy"), "w+", dtype, (size, size))

        self.amplitude, self.phase = plane("amplitude"), plane("phase")
        self.parameters = (self.amplitude, self.phase)
        self.target, self.residual = plane("target"), plane("residual")
        self.gradients = tuple(plane(name) for name in ("amplitude_grad", "phase_grad"))
        self.moments = tuple(plane(name) for name in ("amplitude_m", "phase_m"))
        self.variances = tuple(plane(name) for name in ("amplitude_v", "phase_v"))
        self.phase_input = plane("phase_input", np.complex64)
        self.field = plane("field", np.complex64)

    def initialize(self, target, *, phase_seed=42):
        rng = torch.Generator().manual_seed(phase_seed)
        for rows in self.asm.strips:
            self.amplitude[rows] = 1
            self.phase[rows] = (torch.rand((self.tile, self.size), generator=rng) * (2 * torch.pi)).numpy()
            self.target[rows] = target[rows]
        for array in (*self.parameters, self.target):
            array.flush()

    def _forward_wave(self, wave):
        asm = self.asm
        for rows in asm.strips:
            for columns in asm.strips:
                tile = wave[rows, columns].mul_(asm.read(self.amplitude, rows, columns))
                asm.write(self.field, rows, tile, columns)
                del tile
        asm.propagate(self.field, self.phase_input, self.zh)
        for rows in asm.strips:
            modulation = torch.exp(1j * asm.read(self.phase, rows))
            asm.write(self.field, rows, modulation.mul_(asm.read(self.phase_input, rows)))
            del modulation
        asm.propagate(self.field, self.field, self.z1)

    @torch.no_grad()
    def forward(self, source):
        asm = self.asm
        for index, (wave,) in enumerate(source.batches(1, self.device)):
            self._forward_wave(wave)
            for rows in asm.strips:
                mean = asm.read(self.field, rows).abs().square_().mul_(1 / len(source))
                if index:
                    mean.add_(asm.read(self.residual, rows))
                asm.write(self.residual, rows, mean)
                del mean

        loss = torch.zeros((), device=self.device)
        for rows in asm.strips:
            difference = asm.read(self.residual, rows).sub_(asm.read(self.target, rows))
            loss.add_(difference.square().sum() / self.size**2)
            asm.write(self.residual, rows, difference.mul_(2 / self.size**2))
        for array in (self.residual, self.phase_input, self.field):
            array.flush()
        return loss

    @torch.no_grad()
    def backward(self, source):
        asm = self.asm
        for index, (wave,) in enumerate(source.batches(1, self.device)):
            if len(source) != 1:
                self._forward_wave(wave)
            for rows in asm.strips:
                g = asm.read(self.field, rows).mul_(asm.read(self.residual, rows)).mul_(2 / len(source))
                asm.write(self.field, rows, g)
            del g
            asm.propagate(self.field, self.field, self.z1, adjoint=True)

            for rows in asm.strips:
                g = asm.read(self.field, rows)
                g.mul_(torch.exp(-1j * asm.read(self.phase, rows)))
                value = asm.read(self.phase_input, rows).conj().mul(g).imag
                if index:
                    value.add_(asm.read(self.gradients[1], rows))
                asm.write(self.gradients[1], rows, value)
                asm.write(self.field, rows, g)
            del g, value
            asm.propagate(self.field, self.field, self.zh, adjoint=True)

            for rows in asm.strips:
                for columns in asm.strips:
                    g = asm.read(self.field, rows, columns)
                    value = g.conj().mul(wave[rows, columns]).real
                    if index:
                        value.add_(asm.read(self.gradients[0], rows, columns))
                    asm.write(self.gradients[0], rows, value, columns)
            del g, value
        for gradient in self.gradients:
            gradient.flush()

    @torch.no_grad()
    def update(self):
        asm = self.asm
        iteration = self.iteration + 1
        for index, (param, grad, moment, variance) in enumerate(
                zip(self.parameters, self.gradients, self.moments, self.variances)):
            for rows in asm.strips:
                for columns in asm.strips:
                    p, g, m, v = (
                        asm.read(array, rows, columns) for array in (param, grad, moment, variance)
                    )
                    update_adam_moments(m, v, g)
                    apply_adam_tile(p, m, v, iteration, self.rate)
                    if index == 0:
                        p.clamp_(0, 4)
                    else:
                        p.remainder_(2 * torch.pi)
                    for array, tile in ((param, p), (moment, m), (variance, v)):
                        asm.write(array, rows, tile, columns)
                    del p, g, m, v, tile
            for array in (param, moment, variance):
                array.flush()
        self.iteration = iteration
