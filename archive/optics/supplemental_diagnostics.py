"""Numerical helpers for the dated stripe and asymmetric-mask probes."""

import numpy as np
import torch

from optics.image_utils import overlapping_patch_mse


def asymmetric_cosine_weight(offset_pixels,inner,outer,*,fixed_outer=False):
    """C1 coordinate warp of the existing centered cosine.

    t_left = a*x^2 + b*x, x=clip(offset/inner,-1,0),
    t_right= a*y^2 + c*y, y=clip(offset/outer,0,1),
    a=(inner-outer)/(inner+outer), b=2inner/(inner+outer), c=2outer/(inner+outer).
    Both dt/doffset=2/(inner+outer) at 0. For inner=outer this is the old cosine.
    """
    x=(offset_pixels/inner).clamp(-1,0)
    y=(offset_pixels/outer).clamp(0,1)
    if fixed_outer:
        # Preserve the existing outer cosine exactly. Only warp the inner
        # coordinate; derivative=1/outer on both sides of the boundary.
        b=inner/outer
        left=(b-1)*x.square()+b*x
        right=y
    else:
        a=(inner-outer)/(inner+outer)
        left=a*x.square()+2*inner/(inner+outer)*x
        right=a*y.square()+2*outer/(inner+outer)*y
    t=torch.where(offset_pixels<=0,left,right).clamp(-1,1)
    return (.5*(1-torch.sin(torch.pi*t/2))).float()


def nyquist_residual_metrics(intensity, target_i, *, minimum_high_bin=112, maximum_cross_bin=32):
    error = intensity.astype(np.float64)-target_i.astype(np.float64)
    n = error.shape[0]
    spectrum = np.fft.fftshift(np.fft.fft2(error))
    power = abs(spectrum)**2/n**4
    ky, kx = np.meshgrid(np.arange(-n//2, n//2), np.arange(-n//2, n//2), indexing="ij")
    horizontal = (abs(ky)>=minimum_high_bin)&(abs(kx)<=maximum_cross_bin)
    vertical = (abs(kx)>=minimum_high_bin)&(abs(ky)<=maximum_cross_bin)
    total = float(np.mean(error**2))
    np.testing.assert_allclose(power.sum(), total, rtol=1e-12)
    return dict(mse=total, horizontal_nyquist_mse=float(power[horizontal].sum()),
                vertical_nyquist_mse=float(power[vertical].sum()),
                horizontal_band_fraction=float(power[horizontal].sum()/total),
                mean=float(intensity.mean()), maximum=float(intensity.max()))


def nyquist_input_band(n, device='cpu', *, minimum_high_bin=126, maximum_cross_bin=24):
    bins=torch.fft.fftfreq(n,device=device)*n
    row,col=torch.meshgrid(bins,bins,indexing='ij')
    # Previous saved-SLM notch ablation; distinct from the output stripe metric.
    return (row.abs()>=minimum_high_bin)&(col.abs()<=maximum_cross_bin)


def spectral_power_penalty(unit_field,band):
    n=unit_field.shape[-1]
    return torch.fft.fft2(unit_field).abs().square()[band].sum()/n**4


def regularized_patch_step(phase, log_amplitude, target, propagation, optimizer, origin, *,
                           allow_partial, patch_size, penalty, weight, buffers):
    """Optimize the complex output patch with an optional phase-spectrum penalty."""
    optimizer.zero_grad(set_to_none=True)
    amplitude = log_amplitude.exp()
    buffers.unit = torch.exp(1j * phase)
    buffers.output = propagation(amplitude * buffers.unit, *origin)
    buffers.intensity = buffers.output.abs().square()
    top, left = origin
    if allow_partial:
        loss = overlapping_patch_mse(buffers.intensity, target, top, left)
    else:
        target_patch = target[top:top + patch_size, left:left + patch_size]
        loss = (buffers.intensity - target_patch).square().mean()
    regularizer = penalty(buffers.unit)
    objective = loss + weight * regularizer if weight else loss
    objective.backward()
    optimizer.step()
    return loss, regularizer, objective
