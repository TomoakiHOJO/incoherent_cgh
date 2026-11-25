"""Intensity/power correction under hologram thinning, with exact mask enumeration."""
import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from example_inc.compare_two_plane_subsampling_study import metadata,save_json,write_csv
from example_inc.compare_asm_plane_subsampling import waves
from optics.phase_utils import make_initial_phase
from optics.tile_grid_propagation import CachedFullASM
from optics.incoherent_sampling_moments import (
    expected_subset_intensity,inclusion_probabilities,intensity_from_real_gram,
    real_wavefront_gram,tile_screen_contributions,unbiased_subset_intensity,
)


def error_metrics(image,reference):
    residual=image-reference
    return dict(mse=residual.square().mean().item(),
                nmse=(residual.square().sum()/reference.square().sum()).item(),
                mean_ratio=(image.mean()/reference.mean()).item())


@torch.no_grad()
def enumerate_masks(out,case,plane,gram,powers,target):
    q=gram.shape[0]
    full=gram.sum((0,1));diagonal=gram.diagonal(dim1=0,dim2=1).movedim(-1,0)
    diag=diagonal.sum(0);fullpower=powers.sum()
    rows=[]
    for k in (16,8,4,2,1):
        ids=list(itertools.combinations(range(q),k));count=len(ids)
        masks=torch.zeros(count,q,device=gram.device)
        for start in range(0,count,256):
            batch=torch.tensor(ids[start:start+256],device=gram.device)
            masks[torch.arange(start,start+len(batch),device=gram.device)[:,None],batch]=1
        p,pair=inclusion_probabilities(q,k)
        methods=['none','inverse_p','plane_power']+(['pair_corrected'] if k>1 else [])
        accum={m:dict(image=torch.zeros_like(full,dtype=torch.float64),squared_error=full.new_zeros((),dtype=torch.float64),
                      target_error=full.new_zeros((),dtype=torch.float64),negative=full.new_zeros((),dtype=torch.float64),
                      gain=full.new_zeros((),dtype=torch.float64),power_ratio=full.new_zeros((),dtype=torch.float64)) for m in methods}
        raw_inner=full.new_zeros((),dtype=torch.float64);raw_norm=raw_inner.clone()
        for mask in masks.split(64):
            intensity=intensity_from_real_gram(gram,mask)
            ds=(mask@diagonal.flatten(1)).reshape_as(intensity)
            selectedpower=mask@powers
            if torch.any(selectedpower<=0):raise RuntimeError('Zero selected power requires an explicit physical policy')
            gains=dict(none=torch.ones_like(selectedpower),inverse_p=torch.ones_like(selectedpower)/p,
                       plane_power=fullpower/selectedpower)
            raw_inner.add_((intensity*full).mean((-2,-1)).sum(dtype=torch.float64))
            raw_norm.add_(intensity.square().mean((-2,-1)).sum(dtype=torch.float64))
            for method in methods:
                image=(unbiased_subset_intensity(intensity,ds,q,k) if method=='pair_corrected' else
                       intensity*gains[method][:,None,None])
                item=accum[method]
                item['image'].add_(image.sum(0,dtype=torch.float64))
                item['squared_error'].add_((image-full).square().mean((-2,-1)).sum(dtype=torch.float64))
                item['target_error'].add_((image-target).square().mean((-2,-1)).sum(dtype=torch.float64))
                item['negative'].add_((image<0).sum(dtype=torch.float64))
                if method!='pair_corrected':
                    item['gain'].add_(gains[method].sum(dtype=torch.float64))
                    item['power_ratio'].add_((gains[method]*selectedpower/fullpower).sum(dtype=torch.float64))
        rawmean=accum['none']['image']/count
        expected=expected_subset_intensity(full,diag,q,k)
        torch.testing.assert_close(rawmean.float(),expected,atol=4e-6,rtol=3e-5)
        for method,item in accum.items():
            mean=(item['image']/count).float()
            m=error_metrics(mean,full)
            e_mse=(item['squared_error']/count).item()
            variance=e_mse-m['mse']
            assert variance>=-1e-5,(case,plane,k,method,variance)
            row=dict(case=case,plane=plane,k=k,method=method,all_masks=count,
                     intensity_gain_mean=None if method=='pair_corrected' else (item['gain']/count).item(),
                     plane_power_ratio=None if method=='pair_corrected' else (item['power_ratio']/count).item(),
                     mean_image_mse_vs_full=m['mse'],mean_image_nmse_vs_full=m['nmse'],mean_intensity_ratio=m['mean_ratio'],
                     expected_sample_mse_vs_full=e_mse,mask_variance_mean=variance,
                     expected_sample_mse_vs_target=(item['target_error']/count).item(),
                     negative_pixel_fraction=(item['negative']/(count*full.numel())).item())
            rows.append(row)
            np.save(out/f'{case}_{plane}_k{k}_{method}_mean.npy',mean.cpu().numpy())
            if method=='pair_corrected':
                torch.testing.assert_close(mean,full,rtol=3e-5,atol=5e-6)
        # Diagnostic scalar estimates use the full reference and are not practical defaults.
        for method,gain in [('screen_mean_oracle',(full.mean()/rawmean.mean()).item()),
                            ('mse_scalar_oracle',(raw_inner/raw_norm).item())]:
            mean=(rawmean*gain).float();m=error_metrics(mean,full)
            e_mse=(gain*gain*raw_norm/count-2*gain*raw_inner/count+full.square().mean()).item()
            rows.append(dict(case=case,plane=plane,k=k,method=method,all_masks=count,
                             intensity_gain_mean=gain,plane_power_ratio=gain*p,
                             mean_image_mse_vs_full=m['mse'],mean_image_nmse_vs_full=m['nmse'],mean_intensity_ratio=m['mean_ratio'],
                             expected_sample_mse_vs_full=e_mse,mask_variance_mean=e_mse-m['mse'],
                             expected_sample_mse_vs_target=None,negative_pixel_fraction=0.))
            np.save(out/f'{case}_{plane}_k{k}_{method}_mean.npy',mean.cpu().numpy())
        print('enumerated',case,plane,k,count,flush=True)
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
