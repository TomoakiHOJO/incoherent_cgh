"""Evaluation of wave-averaged intensities and intermediate optical fields."""

import torch

from optics.incoherent import random_wavefronts_on_device


@torch.no_grad()
def mean_image(model, a, p, *, count=300, batch=4, seed=44):
    rng = torch.Generator(device=a.device).manual_seed(seed)
    image = torch.zeros_like(a)
    for start in range(0, count, batch):
        m = min(batch, count-start)
        w = random_wavefronts_on_device(m, len(a), rng, a.device)
        image.add_(model.intensity(a, p, w), alpha=m/count)
    return image


def image_diagnostics(predicted, reference):
    x, y = predicted.double(), reference.double()
    gain = (x*y).sum() / x.square().sum().clamp_min(1e-30)
    scale = y.square().sum().clamp_min(1e-30)
    return dict(mean_ratio=float(x.mean()/y.mean()),
                nmse=float((x-y).square().sum()/scale),
                best_scalar_gain=float(gain),
                scalar_matched_nmse=float((gain*x-y).square().sum()/scale))


@torch.no_grad()
def fixed_fields_diagnostic(model, full, a, p, batch=4, count=30):
    rng = torch.Generator(device=a.device).manual_seed(44)
    values = dict(zh_num=0., zh_den=0., z1_num=0., z1_den=0., final_num=0., final_den=0.)
    for start in range(0, count, batch):
        w = random_wavefronts_on_device(min(batch,count-start), len(a), rng, a.device)
        v, u, q = model.fields(a,p,w)
        vr, ur, _ = full.fields(a,p,w)
        isolated = model.z1(vr*q)
        for key,x,y in (('zh',v,vr),('z1',isolated,ur),('final',u,ur)):
            values[key+'_num'] += float((x-y).abs().square().double().sum())
            values[key+'_den'] += float(y.abs().square().double().sum())
    return {key+'_field_nmse':values[key+'_num']/values[key+'_den'] for key in ('zh','z1','final')}


@torch.no_grad()
def stage_powers(model,a,p,batch=4,count=30):
    rng=torch.Generator(device=a.device).manual_seed(44)
    power=dict(input=0.,zh=0.,screen=0.)
    for start in range(0,count,batch):
        w=random_wavefronts_on_device(min(batch,count-start),len(a),rng,a.device)
        v,u,_=model.fields(a,p,w)
        for key,x in [('input',a*w),('zh',v),('screen',u)]:
            power[key]+=float(x.abs().square().double().sum())/(count*a.numel())
    return {key+'_mean_intensity_30':value for key,value in power.items()}


def accumulate_wavefront_intensity(image, intensity, amplitude, phase, wavefronts, batch_size):
    """Accumulate batch means by their sample counts into the existing image."""
    for batch in wavefronts.split(batch_size):
        image.add_(intensity(amplitude, phase, batch), alpha=len(batch) / len(wavefronts))
    return image


def squared_relative_error(value, reference):
    return ((value - reference).abs().square().sum() / reference.abs().square().sum()).item()
