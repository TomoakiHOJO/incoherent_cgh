"""Coherent shifted ASM with a uniformly selected subset of input tiles."""

import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from optics.image_utils import overlapping_patch_mse
from optics.patch_sampling import sample_overlapping_patch
from optics.shifted_asm import (
    TiledShiftedAngularSpectrum, shifted_asm_bandlimit_mask, shifted_asm_frequency_grid,
)


def compensate_complex_field(field, total_inputs, selected_inputs, mode):
    """Unbiased complex-field estimator; intensity/loss need not be unbiased."""
    if not 1 <= selected_inputs <= total_inputs:
        raise ValueError("selected_inputs must be in [1,total_inputs]")
    if mode == 'none':
        return field
    if mode != 'field':
        raise ValueError("mode must be none or field")
    return field * (total_inputs / selected_inputs)


def sample_sequences(steps, tile_count, keep, field_size, tile_size, seed):
    """Use independent patch and permutation RNGs, with smaller selections nested."""
    if not 1 <= keep <= tile_count:
        raise ValueError("keep must be in [1,tile_count]")
    rng = random.Random(seed + 10000)
    permutations = np.array([rng.sample(range(tile_count), tile_count)
                             for _ in range(steps)], dtype=np.int64)
    selected = np.sort(permutations[:, :keep], axis=1)
    patch_rng = random.Random(seed)
    patches = np.array([sample_overlapping_patch(field_size, tile_size, patch_rng)
                        for _ in range(steps)], dtype=np.int64)
    return selected, patches, permutations


class SampledInputPropagation(nn.Module):
    """Subset the existing transfer functions; sum spectra before the IFFT.

    IFFT linearity gives the same coherent sum as pair-by-pair propagation.
    Only the selected input tile spectra and transfer products are evaluated.
    This cached implementation is for the present N=256 experiment, not a
    claim of out-of-core memory scaling.
    """
    def __init__(self, n=256, tile=64, *, wavelength=633e-9, z=.03,
                 pitch=1e-5, mask_delta=16):
        super().__init__()
        self.n,self.tile,self.count = n,tile,(n//tile)**2
        self.wavelength,self.z,self.pitch = wavelength,z,pitch
        self.mask_delta = mask_delta
        self.fft_size,self.offset = 2*tile,tile//2
        self.reference = TiledShiftedAngularSpectrum(
            field_size=n,tile_size=tile,wavelength=wavelength,z=z,pitch=pitch,
            pad_factor=2,bandlimit=True,mask_type='soft',boundary_weight=.5,
            mask_delta_pixels=mask_delta,nyquist_average=True)
        fx,fy = shifted_asm_frequency_grid(self.fft_size,pitch)
        self.register_buffer('fx',fx)
        self.register_buffer('fy',fy)
        self.register_buffer('fz',torch.sqrt(wavelength**-2-fx**2-fy**2))
        self.register_buffer('origins',torch.tensor(
            [(r*tile,c*tile) for r in range(n//tile) for c in range(n//tile)],
            dtype=torch.int64))

    def spectra(self,field,selected):
        k = self.n//self.tile
        tiles = field.reshape(k,self.tile,k,self.tile).permute(0,2,1,3).reshape(
            self.count,self.tile,self.tile).index_select(0,selected)
        after = self.fft_size-self.tile-self.offset
        return torch.fft.fft2(F.pad(tiles,(self.offset,after,self.offset,after)))

    def full(self,field,selected):
        spectra = self.spectra(field,selected)
        transfers = self.reference.transfer_functions.index_select(1,selected)
        output = torch.fft.ifft2((spectra.unsqueeze(0)*transfers).sum(dim=1))
        output = output[:,self.offset:self.offset+self.tile,self.offset:self.offset+self.tile]
        k=self.n//self.tile
        return output.reshape(k,k,self.tile,self.tile).permute(0,2,1,3).reshape(self.n,self.n)

    def patch(self,field,selected,top,left):
        spectra = self.spectra(field,selected)
        origins = self.origins.index_select(0,selected)
        sx = (top-origins[:,0]).to(torch.float64)*self.pitch
        sy = (left-origins[:,1]).to(torch.float64)*self.pitch
        phase = 2*math.pi*(self.z*self.fz.unsqueeze(0)+
                          sx[:,None,None]*self.fx+sy[:,None,None]*self.fy)
        h = torch.exp(1j*phase).to(field.dtype)
        masks = torch.stack([shifted_asm_bandlimit_mask(
            self.fx,self.fy,wavelength=self.wavelength,z=self.z,pitch=self.pitch,
            shift_x=float(x),shift_y=float(y),mask_type='soft',
            mask_delta_pixels=self.mask_delta,nyquist_average=True)
            for x,y in zip(sx,sy)])
        output = torch.fft.ifft2((spectra*h*masks).sum(dim=0))
        return output[self.offset:self.offset+self.tile,self.offset:self.offset+self.tile]


@torch.no_grad()
def evaluate_sampled_input(phi,log_amplitude,model,target,full_asm,all_inputs):
    field=log_amplitude.exp()*torch.exp(1j*phi)
    tiled=model.full(field,all_inputs)
    full=full_asm(field)
    return tiled,full,dict(tiled_target_mse=float((tiled.abs().square()-target).square().mean()),
                          full_asm_target_mse=float((full.abs().square()-target).square().mean()),
                          tiled_full_intensity_mse=float((tiled.abs().square()-full.abs().square()).square().mean()),
                          amplitude=float(log_amplitude.exp()))


def sampled_input_gradient(model, phase, log_amplitude, target, indices, origin,
                           total_inputs, selected_inputs, compensation, buffers):
    """Differentiate either the full-screen or partial-patch sampled objective."""
    buffers.field = log_amplitude.exp() * torch.exp(1j * phase)
    if origin is None:
        buffers.predicted = model.full(buffers.field, indices)
    else:
        buffers.predicted = model.patch(buffers.field, indices, *origin)
    buffers.predicted = compensate_complex_field(
        buffers.predicted, total_inputs, selected_inputs, compensation,
    )
    if origin is None:
        loss = (buffers.predicted.abs().square() - target).square().mean()
    else:
        loss = overlapping_patch_mse(buffers.predicted.abs().square(), target, *origin)
    loss.backward()
    return loss
