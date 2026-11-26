"""Reproduce B, zero separately; compare training windows and display grids.

Production code, current SLM outputs, and the original shifted BL-ASM formula
are not modified. Only this diagnostic's optimization directory is written.
Output-grid offsets are controls, NOT proposed fixes.
"""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import contextlib
import hashlib
import io
import json
import math
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
OUT = ROOT / 'diagnostics' / Path(__file__).parent.name
RUN=OUT/'optimization'
sys.path.insert(0,str(ROOT))
from optics.shifted_asm import assemble_shifted_sequential
from utils.coherent_patch_runs import run_single_patch
from optics.propagation import AngularSpectrum
from optics.shifted_asm import shifted_asm_frequency_grid,shifted_asm_bandlimit_mask
from optics.shifted_asm_patch import propagate_to_patch
from optics.image_utils import load_target_intensity

N,T,M,PITCH,WL,Z=256,64,128,1e-5,633e-9,.03
KW=dict(wavelength=WL,z=Z,pitch=PITCH)


def norm2(u):return u.abs().square().sum().double().item()


@torch.no_grad()
def assemble_offset(u,origin):
    """Same input tiling and BL-ASM; offset only the output tiling, then clip."""
    fx,fy=shifted_asm_frequency_grid(M,PITCH)
    fz=(WL**-2-fx.square()-fy.square()).sqrt()
    inputs=[]
    for it in range(0,N,T):
        for il in range(0,N,T):
            f=torch.fft.fft2(torch.nn.functional.pad(u[it:it+T,il:il+T],(32,32,32,32)))
            inputs.append((it,il,f))
    result=torch.zeros_like(u)
    coverage=torch.zeros((N,N),dtype=torch.int32)
    cache={}
    start=origin-T if origin else 0
    for top in range(start,N,T):
        for left in range(start,N,T):
            acc=torch.zeros((T,T),dtype=u.dtype)
            for it,il,f in inputs:
                key=top-it,left-il
                if key not in cache:
                    sx,sy=key[0]*PITCH,key[1]*PITCH
                    h=torch.exp(2j*math.pi*(Z*fz+sx*fx+sy*fy)).to(u.dtype)
                    mask=shifted_asm_bandlimit_mask(fx,fy,shift_x=sx,shift_y=sy,**KW)
                    cache[key]=h*mask
                acc+=torch.fft.ifft2(f*cache[key])[32:96,32:96]
            r0,r1=max(0,top),min(N,top+T)
            c0,c1=max(0,left),min(N,left+T)
            result[r0:r1,c0:c1]=acc[r0-top:r1-top,c0-left:c1-left]
            coverage[r0:r1,c0:c1]+=1
    assert bool((coverage==1).all())
    return result


def main():
    torch.set_num_threads(1)
    paths=[ROOT/'examples/tiled_shifted_asm.py',ROOT/'examples/inverseAwithtile_random_patch.py',ROOT/'optics/shifted_asm.py']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if not (RUN/'phase_hologram.npy').exists():
        settings=dict(DEVICE='cpu',N=N,TILE_SIZE=T,PATCH_SIZE=T,PITCH=PITCH,WAVELENGTH=WL,Z=Z,
                      PAD_FACTOR=2,BANDLIMIT=True,NUM_ITERS=2000,LR=.05,
                      USE_LEARNING_RATE_SCHEDULE=True,SEED=42,INITIAL_PHASE='zero',
                      FULL_EVAL_INTERVAL=100,OUTPUT_DIR=RUN,
                      TARGET_IMAGE_PATH=ROOT/'data/targets/pepper.tiff')
        settings.update(
            MASK_TYPE="hard", BOUNDARY_WEIGHT=1, MASK_DELTA_PIXELS=16, NYQUIST_AVERAGE=False,
            PATCH_SAMPLING_DESCRIPTION="uniform independent integer top/left origins",
        )
        run_single_patch(SimpleNamespace(**settings))
    cfg=json.loads((RUN/'run_config.json').read_text())
    assert cfg['initial_phase']=='zero' and cfg['num_iters']==2000
    a=float(np.load(RUN/'optimized_amplitude.npy').item())
    u=a*torch.exp(1j*torch.tensor(np.load(RUN/'phase_hologram.npy'),dtype=torch.float32))
    target=load_target_intensity(ROOT/'data/targets/pepper.tiff',N,'cpu',channel='red',normalization=None)
    report=dict(scope='B, zero reproduction; unchanged original shifted BL-ASM',amplitude=a,
                dc_fraction=float(u.sum().abs().square()/(N*N*u.abs().square().sum())),grids=[],patches=[])
    with torch.no_grad():
        full=AngularSpectrum(SimpleNamespace(nx=N,ny=N,lambdas=WL),Z,PITCH,PITCH)(u)
        grid = assemble_shifted_sequential(
            u, tile_size=T, wavelength=WL, z=Z, pitch=PITCH,
            mask_type="soft", mask_delta_pixels=16, nyquist_average=True,
        )
        grids={0:assemble_offset(u,0),1:assemble_offset(u,1),32:assemble_offset(u,32)}
        assert float(torch.linalg.vector_norm(grids[0]-grid)/torch.linalg.vector_norm(grid))<2e-6
        for origin,v in grids.items():
            row=dict(output_grid_offset=[origin,origin],energy_over_input=norm2(v)/norm2(u),
                     mse_to_target=float((v.abs().square()-target).square().mean()),
                     field_error_to_full=float(torch.linalg.vector_norm(v-full)/torch.linalg.vector_norm(full)))
            report['grids'].append(row);print(row,flush=True)
            np.save(OUT/f'grid_offset_{origin}_field.npy',v.numpy())
        report['full_asm']=dict(energy_over_input=norm2(full)/norm2(u),mse_to_target=float((full.abs().square()-target).square().mean()))
        for top,left in [(64,64),(65,65),(96,96),(1,1),(63,63),(64,65)]:
            direct=propagate_to_patch(u,top,left,tile_size=T,patch_size=T,**KW)
            f=full[top:top+T,left:left+T];g=grid[top:top+T,left:left+T];tg=target[top:top+T,left:left+T]
            row=dict(origin=[top,left],direct_mse_to_target=float((direct.abs().square()-tg).square().mean()),
                     full_crop_mse_to_target=float((f.abs().square()-tg).square().mean()),
                     grid_crop_mse_to_target=float((g.abs().square()-tg).square().mean()),
                     direct_field_error_to_full_crop=float(torch.linalg.vector_norm(direct-f)/torch.linalg.vector_norm(f)),
                     direct_field_error_to_grid_crop=float(torch.linalg.vector_norm(direct-g)/torch.linalg.vector_norm(g)))
            report['patches'].append(row);print(row,flush=True)
        history=np.genfromtxt(RUN/'patch_history.csv',delimiter=',',names=True)
        aligned=((history['patch_top']%T)==0)&((history['patch_left']%T)==0)
        report['sampling']=dict(iterations=len(history),both_origins_grid_aligned_count=int(aligned.sum()),
                                aligned_origin_probability=(4/193)**2)
        np.save(OUT/'full_asm_field.npy',full.numpy())
        fig,axes=plt.subplots(1,4,figsize=(14,4),constrained_layout=True)
        for ax,img,title in zip(axes,[target,full.abs().square(),grid.abs().square(),grids[32].abs().square()],
                               ['Target','Full ASM','Shifted BL-ASM: grid origin 0','Same BL-ASM: grid origin 32']):
            ax.imshow(img.numpy(),cmap='gray',vmin=0,vmax=1);ax.set_title(title,fontsize=11);ax.axis('off')
        fig.savefig(OUT/'same_slm_different_output_grid.png',dpi=160);plt.close(fig)
    for p in paths:assert hashes[str(p)]==hashlib.sha256(p.read_bytes()).hexdigest()
    report['production_source_hashes_unchanged']=hashes
    (OUT/'comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Full ASM:',report['full_asm'],'Sampling:',report['sampling'],flush=True)


if __name__=='__main__':main()
