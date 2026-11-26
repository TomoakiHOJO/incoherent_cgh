"""Test literal <, <=, half-open and half-weight BL-ASM boundaries.

Only the mask callback is temporarily substituted in this diagnostic process
and restored. Each rule is explicit so the legacy comparison remains valid
after the production mask adopts half-weight boundaries.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import contextlib
import hashlib
import io
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
OUT = ROOT / 'diagnostics' / Path(__file__).parent.name
sys.path.insert(0,str(ROOT))
import optics.shifted_asm as asm
from optics.shifted_asm import assemble_shifted_sequential
from optics.image_utils import load_target_intensity
from optics.propagation import AngularSpectrum

ORIGINAL=asm.shifted_asm_bandlimit_mask
MODES=['inclusive','strict','lower_closed','upper_closed','half_weight']


def mask_for(mode):
    def mask(fx,fy,**kw):
        rad=kw['wavelength']**-2-fx.square()-fy.square()
        propagating=rad>0
        fz=rad.clamp(min=0).sqrt()
        fz=torch.where(propagating,fz,torch.ones_like(fz))
        s=fx.shape[0]*kw['pitch']/2
        result=propagating
        for f,shift in [(fx,kw['shift_x']),(fy,kw['shift_y'])]:
            g=shift-kw['z']*f/fz
            if mode=='inclusive':one=g.abs()<=s
            elif mode=='strict':one=g.abs()<s
            elif mode=='lower_closed':one=(g>=-s)&(g<s)
            elif mode=='upper_closed':one=(g>-s)&(g<=s)
            else:
                # Exact boundary values: no tolerance changes the passband.
                one=(g.abs()<s).float()+.5*(g.abs()==s).float()
            result=result*one
        return result
    return mask


def load_field(folder):
    a=float(np.load(folder/'optimized_amplitude.npy').item())
    phi=torch.tensor(np.load(folder/'phase_hologram.npy'),dtype=torch.float32)
    return a*torch.exp(1j*phi)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    source_paths=[ROOT/'optics/shifted_asm.py',ROOT/'examples/tiled_shifted_asm.py']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    fields={'flat':torch.ones((256,256),dtype=torch.complex64),
            'B_zero':load_field(OUT/'optimization'),
            'current_random_patch_folder':load_field(ROOT/'outputs/inverseAwithtile_random_patch')}
    target=load_target_intensity(ROOT/'data/targets/pepper.tiff',256,'cpu',channel='red',normalization=None)
    cfg=SimpleNamespace(nx=256,ny=256,lambdas=633e-9)
    prop=AngularSpectrum(cfg,.03,1e-5,1e-5)
    fx,fy=asm.shifted_asm_frequency_grid(128,1e-5)
    result={'cases':[],'central_dc_weight_sum':{},'production_source_hashes':hashes}
    images={}
    for mode in MODES:
        func=mask_for(mode)
        weights=[]
        for it in range(0,256,64):
            for il in range(0,256,64):
                m=func(fx,fy,wavelength=633e-9,z=.03,pitch=1e-5,
                       shift_x=(64-it)*1e-5,shift_y=(64-il)*1e-5)
                weights.append(float(m[0,0]))
        result['central_dc_weight_sum'][mode]=sum(weights)
    for name,u in fields.items():
        reference=prop(u)
        pin=float(u.abs().square().sum())
        result['cases'].append(dict(case=name,mode='full_ASM',energy_ratio=float(reference.abs().square().sum())/pin,
            mse_to_target=float((reference.abs().square()-target).square().mean())))
        if name=='B_zero':images['full_ASM']=reference.abs().square().numpy()
        for mode in MODES:
            with patch.object(asm,'shifted_asm_bandlimit_mask',mask_for(mode)),contextlib.redirect_stdout(io.StringIO()):
                v = assemble_shifted_sequential(
                    u, tile_size=64, wavelength=633e-9, z=.03, pitch=1e-5,
                    mask_type="soft", mask_delta_pixels=16, nyquist_average=True,
                )
            row=dict(case=name,mode=mode,energy_ratio=float(v.abs().square().sum())/pin,
                     mse_to_target=float((v.abs().square()-target).square().mean()),
                     field_error_to_full=float(torch.linalg.vector_norm(v-reference)/torch.linalg.vector_norm(reference)))
            if name=='flat':
                row['central_window_mean_intensity']=float(v[64:128,64:128].abs().square().mean())
            if name=='B_zero':images[mode]=v.abs().square().numpy()
            result['cases'].append(row);print(row,flush=True)
    assert asm.shifted_asm_bandlimit_mask is ORIGINAL
    for p in source_paths:assert hashes[str(p)]==hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT/'boundary_rule_comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(1,4,figsize=(14,4),constrained_layout=True)
    for ax,mode,title in zip(axes,['full_ASM','inclusive','strict','half_weight'],
                             ['Full ASM','Original: <=','Literal change: <','Boundary weight 1/2']):
        ax.imshow(images[mode],cmap='gray',vmin=0,vmax=1);ax.set_title(title);ax.axis('off')
    fig.savefig(OUT/'boundary_rules_B_zero.png',dpi=160);plt.close(fig)
    print('Central DC weight sums:',result['central_dc_weight_sum'],flush=True)


if __name__=='__main__':main()
