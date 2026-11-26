"""Original shifted BL-ASM, amplitude fixed; vary only phase disorder.

This is a forward-only control, not an optimization-initialization experiment.
No production source or existing experiment output is modified.
"""
from pathlib import Path
from types import SimpleNamespace
import contextlib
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
sys.path.insert(0,str(ROOT))
from optics.shifted_asm import assemble_shifted_sequential
from optics.propagation import AngularSpectrum


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    reference=AngularSpectrum(SimpleNamespace(nx=256,ny=256,lambdas=633e-9),.03,1e-5,1e-5)
    rows=[]
    for seed in [42,43,44]:
        generator=torch.Generator().manual_seed(seed)
        theta=2*math.pi*torch.rand((256,256),generator=generator)-math.pi
        for alpha in [0.,.1,.25,.5,.75,1.]:
            u=torch.exp(1j*alpha*theta)
            tiled = assemble_shifted_sequential(
                u, tile_size=64, wavelength=633e-9, z=.03, pitch=1e-5,
                mask_type="soft", mask_delta_pixels=16, nyquist_average=True,
            )
            full=reference(u)
            pin=u.abs().square().sum()
            rows.append(dict(seed=seed,alpha=alpha,
                dc_fraction=float(u.sum().abs().square()/(u.numel()*pin)),
                tiled_energy_ratio=float(tiled.abs().square().sum()/pin),
                full_energy_ratio=float(full.abs().square().sum()/pin)))
    grouped=[]
    for alpha in [0.,.1,.25,.5,.75,1.]:
        group=[x for x in rows if x['alpha']==alpha]
        row=dict(alpha=alpha,
                 **{f'{key}_mean':float(np.mean([x[key] for x in group]))
                    for key in ['dc_fraction','tiled_energy_ratio','full_energy_ratio']},
                 tiled_std=float(np.std([x['tiled_energy_ratio'] for x in group],ddof=1)))
        grouped.append(row)
        print(row,flush=True)
    result=dict(parameters=dict(n=256,tile=64,pitch=1e-5,wavelength=633e-9,z=.03,pad_factor=2),
                experiment='Original shifted BL-ASM; u=exp(i*alpha*theta), theta iid uniform[-pi,pi]',
                scope='Forward-only control; does not establish optimization trajectory causation',
                rows=rows,summary=grouped)
    (OUT/'phase_coherence_sweep.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(7,4.5),constrained_layout=True)
    eta=[x['dc_fraction_mean'] for x in grouped]
    ax.errorbar(eta,[x['tiled_energy_ratio_mean'] for x in grouped],
                yerr=[x['tiled_std'] for x in grouped],fmt='o-',label='Tiled shifted BL-ASM')
    ax.plot(eta,[x['full_energy_ratio_mean'] for x in grouped],'s-',label='Full ASM')
    ax.axhline(1,color='gray',linestyle='--',linewidth=1,label='Input energy')
    ax.set(xlabel='Fraction of input spectral power in DC',ylabel='Output / input energy',
           title='Amplitude fixed; only phase disorder is changed')
    ax.grid(alpha=.25);ax.legend()
    fig.savefig(OUT/'phase_coherence_sweep.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':main()
