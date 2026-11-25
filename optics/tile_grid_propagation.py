"""Cached full tiled shifted ASM using linear convolution on the tile lattice.

This is a speed path, not a memory benchmark. Local FFTs and the exact existing
shift-dependent transfers are unchanged. Translation invariance permits summing
all input-to-output tile pairs by a zero-padded convolution on tile indices.
"""
import math
from types import SimpleNamespace

import torch

from optics.propagation import AngularSpectrum
from optics.shifted_asm import ShiftedASMBaseTransfer, shifted_asm_bandlimit_mask
from optics.incoherent_subsampled import SubsampledIncoherentPropagation


class CachedFullASM:
    def __init__(self, n, wavelength, pitch, z, device):
        self.n = n
        self.model = AngularSpectrum(SimpleNamespace(nx=n, ny=n, lambdas=wavelength),
                                     z, pitch, pitch, 2,
                                     transfer_phase_dtype=torch.float32).to(device)

    def __call__(self, value, *, adjoint=False):
        n = self.n
        offset = n // 2
        work = value.new_zeros((*value.shape[:-2], 2*n, 2*n))
        work[..., offset:offset+n, offset:offset+n] = value
        h = self.model.otf.conj() if adjoint else self.model.otf
        out = torch.fft.ifft2(torch.fft.fft2(work) * h)
        return out[..., offset:offset+n, offset:offset+n].contiguous()


class CachedLatticeShiftedASM:
    def __init__(self, n, t, wavelength, pitch, z, device, *, chunk=256,
                 mask_type="soft", mask_delta_pixels=16., boundary_weight=.5,
                 nyquist_average=True):
        if n < 1 or t < 1 or n % t:
            raise ValueError("T must divide N")
        self.n, self.t, self.axis = n, t, n//t
        self.m, self.offset = 2*t, t//2
        a, m = self.axis, self.m
        frequency = torch.fft.fftfreq(m, d=pitch, device=device, dtype=torch.float32)
        fx, fy = torch.meshgrid(frequency, frequency, indexing="ij")
        base = ShiftedASMBaseTransfer(mask_dtype=torch.float32, phase_dtype=torch.float32)
        base.transfer(m, wavelength=wavelength, z=z, pitch=pitch,
                      shift_x=0., shift_y=0., dtype=torch.complex64,
                      device=torch.device(device), mask_type=mask_type, boundary_weight=boundary_weight,
                      mask_delta_pixels=mask_delta_pixels, nyquist_average=nyquist_average)
        # All shifts below are integer multiples of T pixels, validated here.
        shifts = torch.arange(1-a, a, device=device)
        sx, sy = torch.meshgrid(shifts, shifts, indexing="ij")
        indices = torch.stack((sx.flatten(), sy.flatten()), dim=1)
        kernel = torch.zeros((2*a, 2*a, m, m), device=device, dtype=torch.complex64)

        def transfer(shift):
            x, y = shift[0]*t*pitch, shift[1]*t*pitch
            mask = shifted_asm_bandlimit_mask(
                fx, fy, wavelength=wavelength, z=z, pitch=pitch, shift_x=x, shift_y=y,
                mask_type=mask_type, boundary_weight=boundary_weight,
                mask_delta_pixels=mask_delta_pixels, nyquist_average=nyquist_average,
                _integer_shifts_validated=True)
            rx = torch.exp(1j * (2*math.pi*(x*frequency)))
            ry = torch.exp(1j * (2*math.pi*(y*frequency)))
            return base._base * rx[:, None] * ry[None, :] * mask

        with torch.no_grad():
            for batch in indices.split(chunk):
                h = torch.vmap(transfer)(batch)
                kernel[batch[:, 0] % (2*a), batch[:, 1] % (2*a)] = h
            self.kernel_fft = torch.fft.fft2(kernel, dim=(0, 1))

    def __call__(self, field, *, adjoint=False):
        if field.shape[-2:] != (self.n, self.n):
            raise ValueError("Expected N by N field")
        a, t, m, o = self.axis, self.t, self.m, self.offset
        tiles = (field.unflatten(-2, (a, t)).unflatten(-1, (a, t))
                 .transpose(-2, -3))
        padded = field.new_zeros((*field.shape[:-2], 2*a, 2*a, m, m))
        padded[..., :a, :a, o:o+t, o:o+t] = tiles
        spectra = torch.fft.fft2(padded)
        grid_spectra = torch.fft.fft2(spectra, dim=(-4, -3))
        kernel = self.kernel_fft.conj() if adjoint else self.kernel_fft
        summed = torch.fft.ifft2(grid_spectra * kernel, dim=(-4, -3))
        tiles_out = torch.fft.ifft2(summed[..., :a, :a, :, :])[..., o:o+t, o:o+t]
        return tiles_out.transpose(-2, -3).flatten(-4, -3).flatten(-2).contiguous()


class ManualTwoPlane:
    """Batched analytic first derivatives; one loss of mean wavefront intensity."""
    def __init__(self, zh, z1):
        self.zh, self.z1 = zh, z1

    def fields(self, amplitude, phase, waves, amplitude_mask=1., phase_mask=1.):
        phase_factor = torch.exp(1j*phase) * phase_mask
        v = self.zh(amplitude * amplitude_mask * waves)
        u = self.z1(v * phase_factor)
        return v, u, phase_factor

    def intensity(self, amplitude, phase, waves, amplitude_mask=1., phase_mask=1.):
        return self.fields(amplitude, phase, waves, amplitude_mask, phase_mask)[1].abs().square().mean(0)

    @torch.no_grad()
    def loss_gradients(self, amplitude, phase, waves, target, *, amplitude_mask=1.,
                       phase_mask=1., gain=1.):
        v, u, q = self.fields(amplitude, phase, waves, amplitude_mask, phase_mask)
        intensity = u.abs().square().mean(0)
        residual = gain * intensity - target
        loss = residual.square().mean()
        gu = u * (4*gain/(target.numel()*len(waves))) * residual
        gv_phase = self.z1(gu, adjoint=True)
        grad_phase = (gv_phase.conj() * (v*q)).imag.neg().sum(0)
        gv = gv_phase * q.conj()
        grad_amplitude = (self.zh(gv, adjoint=True).conj() * waves).real.sum(0) * amplitude_mask
        return loss, grad_amplitude, grad_phase

    @torch.no_grad()
    def loss_gradients_batched(self, amplitude, phase, waves, target, *, batch_size=2):
        """The same full-plane loss, with wavefront FFTs executed in chunks.

        Retain only the cropped intermediate/output fields for backward. All
        chunks share the residual of the global mean intensity; no per-chunk
        MSE or optimizer update is introduced. This is a speed/accuracy path,
        not the tile-sized-memory benchmark.
        """
        if batch_size < 1 or len(waves) < 1:
            raise ValueError("batch_size and wavefront count must be positive")
        q = torch.exp(1j * phase)
        intensity = torch.zeros_like(target)
        saved = []
        for incident in waves.split(batch_size):
            v = self.zh(amplitude * incident)
            u = self.z1(v * q)
            intensity.add_(u.abs().square().sum(0), alpha=1 / len(waves))
            saved.append((incident, v, u))
        residual = intensity - target
        ag, pg = torch.zeros_like(amplitude), torch.zeros_like(phase)
        scale = 4 / (target.numel() * len(waves))
        for incident, v, u in saved:
            gj = self.z1(u * residual * scale, adjoint=True)
            pg.add_((gj.conj() * (v * q)).imag.neg().sum(0))
            gi = self.zh(gj * q.conj(), adjoint=True)
            ag.add_((gi.conj() * incident).real.sum(0))
        return residual.square().mean(), ag, pg


class SelectedManualShifted:
    """Speed path using the existing cached transfer matrix and selected tiles."""
    def __init__(self, n, t, wavelength, pitch, zh, z1, device, **mask_options):
        self.model = SubsampledIncoherentPropagation(n,t,wavelength,pitch,zh,z1,**mask_options).to(device)
        probe = torch.empty((),device=device,dtype=torch.complex64)
        self.h = self.model._grid(self.model.zh,probe)
        self.s = self.model._grid(self.model.screen,probe)
        self.all_ids = torch.arange((n//t)**2,device=device)

    @torch.no_grad()
    def loss_gradients(self, amplitude, phase, waves, target, *, amplitude_ids=None,
                       phase_ids=None, gain=1.):
        model = self.model
        ii = self.all_ids if amplitude_ids is None else amplitude_ids
        jj = self.all_ids if phase_ids is None else phase_ids
        a = model._as_tiles(amplitude).index_select(0,ii)
        p = model._as_tiles(phase).index_select(0,jj)
        w = model._as_tiles(waves).index_select(1,ii)
        h = self.h.index_select(0,ii).index_select(1,jj)
        s = self.s.index_select(0,jj)
        v = model._propagate(w*a,h,model.zh)
        q = torch.exp(1j*p)
        u = model._propagate(v*q,s,model.screen)
        residual = gain*u.abs().square().mean(0)-model._as_tiles(target)
        loss = residual.square().mean()
        gu = u * (4*gain/(target.numel()*len(waves))) * residual
        gj = model._propagate(gu,s.transpose(0,1).conj(),model.screen)
        pg = (gj.conj()*(v*q)).imag.neg().sum(0)
        gi = model._propagate(gj*q.conj(),h.transpose(0,1).conj(),model.zh)
        ag = (gi.conj()*w).real.sum(0)
        afull = torch.zeros_like(model._as_tiles(amplitude))
        pfull = torch.zeros_like(model._as_tiles(phase))
        afull.index_copy_(0,ii,ag)
        pfull.index_copy_(0,jj,pg)
        return loss,model._as_field(afull),model._as_field(pfull)
