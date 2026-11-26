"""Intensity/power correction under hologram thinning, with exact mask enumeration."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from optics.incoherent_gain_analysis import enumerate_masks as compute_mask_statistics, error_metrics
from utils.study_io import metadata,save_json,write_csv
from optics.incoherent import random_wavefronts_on_device as waves
from optics.phase_utils import make_initial_phase
from optics.tile_grid_propagation import CachedFullASM
from optics.incoherent_sampling_moments import expected_subset_intensity, real_wavefront_gram, tile_screen_contributions


def enumerate_masks(out, case, plane, gram, powers, target):
    def save_mean(k, method, mean):
        np.save(out / f'{case}_{plane}_k{k}_{method}_mean.npy', mean.cpu().numpy())

    rows = compute_mask_statistics(
        case, plane, gram, powers, target, retained_counts=(16, 8, 4, 2, 1), save_mean=save_mean,
    )
    for k in (16, 8, 4, 2, 1):
        print('enumerated', case, plane, k, next(row['all_masks'] for row in rows if row['k'] == k), flush=True)
    return rows


@torch.no_grad()
def run(out,max_waves=3000):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    out.mkdir(parents=True,exist_ok=False)
    n,t=256,64;device='cuda'
    source=ROOT/'outputs_inc/asm_matched_tile_exposure_300_20261117'
    target=torch.tensor(np.load(source/'target.npy'),device=device)
    cases={'uniform':(torch.ones(n,n,device=device),make_initial_phase(n,device,'random',seed=42)),
           'optimized_full':tuple(torch.tensor(np.load(source/f'full_{x}.npy'),device=device) for x in ('amplitude','phase'))}
    checkpoints=[m for m in (30,300,3000) if m<=max_waves]
    assert checkpoints and checkpoints[-1]==max_waves
    cfg=dict(metadata(),n=n,t=t,total_tiles=16,wavelength_nm=633.,pitch_um=10.,zh_mm=30.,z1_mm=50.,pad=2,
             propagation='Conventional ASM / conventional ASM, float32 transfer, complex64 fields, no frequency mask',
             hologram_source=str(source),cases=list(cases),wavefront_counts=checkpoints,wavefront_seed=44,
             sampling='All 16 choose k masks enumerated exactly, same mask on all wavefronts; k=16,8,4,2,1',
             objective='Fixed-hologram intensity/power estimator validation, not a new optimization comparison',
             plane_power='Average power at the actually masked plane over the fixed wavefront ensemble',
             pair_corrected='D_selected/p + (I_selected-D_selected)/pair_probability; k=1 not identifiable',
             oracle='screen_mean_oracle and mse_scalar_oracle use the full reference, diagnostic only',
             tf32=False,reference_note='Full reference uses exactly the same finite wavefront ensemble; infinite-wavefront assertions are theoretical')
    cfg['source_sha256']['example_inc/study_incoherent_thinning_gain.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cfg['source_sha256']['optics/incoherent_sampling_moments.py']=hashlib.sha256((ROOT/'optics/incoherent_sampling_moments.py').read_bytes()).hexdigest()
    save_json(out/'config.json',cfg);np.save(out/'target.npy',target.cpu().numpy())
    zh=CachedFullASM(n,633e-9,1e-5,.03,device);z1=CachedFullASM(n,633e-9,1e-5,.05,device)
    convergence=[];statistics=[];validation=[];started=time.perf_counter()
    for case,(a,phase) in cases.items():
        for label,x in [('amplitude',a),('phase',phase)]:np.save(out/f'{case}_{label}.npy',x.cpu().numpy())
        for plane in ('amplitude','phase'):
            generator=torch.Generator(device=device).manual_seed(44)
            gram_sum=torch.zeros(16,16,n,n,device=device,dtype=torch.float64)
            power_sum=torch.zeros(16,device=device,dtype=torch.float64)
            full_sum=torch.zeros(n,n,device=device,dtype=torch.float64)
            for start in range(0,max_waves,30):
                w=waves(30,n,generator,device)
                fields,powers=tile_screen_contributions(a,phase,w,zh,z1,t,plane)
                gram_sum.add_(real_wavefront_gram(fields))
                power_sum.add_(powers*len(w))
                direct=z1(zh(a*w)*torch.exp(1j*phase)).abs().square().sum(0)
                full_sum.add_(direct)
                count=start+len(w)
                if count in checkpoints:
                    gram=(gram_sum/count).float();powers=(power_sum/count).float()
                    full=gram.sum((0,1));diag=gram.diagonal(dim1=0,dim2=1).sum(-1)
                    relative=((full-full_sum/count).norm()/(full_sum/count).norm()).item()
                    assert relative<3e-5,(case,plane,count,relative)
                    validation.append(dict(case=case,plane=plane,wavefronts=count,gram_vs_direct_relative_l2=relative))
                    for label,x in [('full',full),('diagonal',diag),('cross',full-diag)]:
                        np.save(out/f'{case}_{plane}_m{count}_{label}.npy',x.cpu().numpy())
                    for k in (16,8,4,2,1):
                        mean=expected_subset_intensity(full,diag,16,k)*(16/k)
                        convergence.append(dict(case=case,plane=plane,wavefronts=count,k=k,
                                                cross_relative_l2=((full-diag).norm()/full.norm()).item(),
                                                **error_metrics(mean,full)))
                    write_csv(out/'wavefront_convergence.csv',convergence)
                    print('wavefronts',case,plane,count,'elapsed',round(time.perf_counter()-started,1),flush=True)
            statistics.extend(enumerate_masks(out,case,plane,gram,powers,target))
            write_csv(out/'correction_comparison.csv',statistics)
            save_json(out/'validation.json',validation)
            del gram_sum,gram,fields
    save_json(out/'summary.json',dict(seconds=time.perf_counter()-started,statistics=statistics,
                                     convergence=convergence,validation=validation))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--wavefronts',type=int,choices=(30,300,3000),default=3000)
    args=p.parse_args();run(args.output,args.wavefronts)
