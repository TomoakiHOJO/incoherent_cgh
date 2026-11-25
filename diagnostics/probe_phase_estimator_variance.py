"""Fixed-hologram variance diagnostic, with no optimizer updates."""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from example_inc.study_phase_intensity_losses import make_model,draw_mask,SOURCE,COUNTS,waves
from optics.incoherent_sampling_moments import unbiased_subset_intensity


class Moments:
    def __init__(self):self.count=0;self.mean=None;self.m2=None
    def add(self,value):
        value=value.detach().double()
        self.count+=1
        if self.mean is None:
            self.mean=value.clone();self.m2=torch.zeros_like(value);return
        delta=value-self.mean;self.mean.add_(delta/self.count);self.m2.add_(delta*(value-self.mean))
    def variance(self):return self.m2/(self.count-1)


def main(args):
    if not 2<=args.gradient_trials<=args.trials:
        raise ValueError('Need 2 <= gradient_trials <= trials')
    torch.set_num_threads(4)
    model=make_model()
    a=torch.tensor(np.load(SOURCE/'full_amplitude.npy'),device='cuda',requires_grad=True)
    p=torch.tensor(np.load(SOURCE/'full_phase.npy'),device='cuda',requires_grad=True)
    target=torch.tensor(np.load(SOURCE/'target.npy'),device='cuda')
    result=[]
    for k in COUNTS:
        rng1=torch.Generator(device='cuda').manual_seed(2043)
        rng2=torch.Generator(device='cuda').manual_seed(3043)
        mask1,mask2=random.Random(2046),random.Random(2047)
        intensity={name:Moments() for name in ('legacy_30','pair_30','pair_15')}
        gradient={name:Moments() for name in ('legacy','pair_mse','pair_cross')}
        losses={name:Moments() for name in gradient}
        for trial in range(args.trials):
            with torch.set_grad_enabled(trial<args.gradient_trials):
                ids1,ids2=draw_mask(mask1,k),draw_mask(mask2,k)
                w=torch.cat((waves(15,256,rng1,'cuda'),waves(15,256,rng2,'cuda')))
                value=model.phase_input(a,p,w)
                if k==16:
                    full=model._propagate('z1',value).abs().square()
                    legacy=pair=full.mean(0);first=full[:15].mean(0);second=full[15:].mean(0)
                else:
                    fields=model._propagate('z1',value.unsqueeze(0)*model.tile_masks[ids1].unsqueeze(1))
                    total=fields.sum(0).abs().square();diagonal=fields.abs().square().sum(0)
                    corrected=unbiased_subset_intensity(total,diagonal,16,k)
                    legacy=(16/k)*total.mean(0);pair=corrected.mean(0);first=corrected[:15].mean(0)
                    fields2=model._propagate('z1',value[15:].unsqueeze(0)*model.tile_masks[ids2].unsqueeze(1))
                    second=unbiased_subset_intensity(fields2.sum(0).abs().square(),fields2.abs().square().sum(0),16,k).mean(0)
                for name,value_est in [('legacy_30',legacy),('pair_30',pair),('pair_15',first)]:intensity[name].add(value_est)
                objectives={'legacy':(legacy-target).square().mean(),
                            'pair_mse':(pair-target).square().mean(),
                            'pair_cross':((first-target)*(second-target)).mean()}
                if trial<args.gradient_trials:
                    for index,(name,loss) in enumerate(objectives.items()):
                        grads=torch.autograd.grad(loss,(a,p),retain_graph=index<2)
                        gradient[name].add(torch.cat([g.flatten() for g in grads]));losses[name].add(loss)
            del value,w,legacy,pair,first,second,objectives
            if k==16:
                del full
            else:
                del fields,fields2,total,diagonal,corrected
        row=dict(k=k,intensity_trials=args.trials,gradient_trials=args.gradient_trials,
            mean_pixel_intensity_variance={name:float(m.variance().mean()) for name,m in intensity.items()},
            gradient_noise_l2={name:float(m.variance().sum().sqrt()) for name,m in gradient.items()},
            mean_gradient_l2={name:float(m.mean.norm()) for name,m in gradient.items()},
            loss_standard_deviation={name:float(m.variance().sqrt()) for name,m in losses.items()})
        row['pair_vs_legacy_intensity_variance_ratio']=row['mean_pixel_intensity_variance']['pair_30']/row['mean_pixel_intensity_variance']['legacy_30']
        result.append(row);print(row,flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(reference_holograms=dict(amplitude=str(SOURCE/'full_amplitude.npy'),phase=str(SOURCE/'full_phase.npy')),
        scope='Fixed archived full-tile optimized hologram; no optimization. Sample variances, not a complete variance history over training.',
        n=256,t=64,source_seeds=[2043,3043],mask_seeds=[2046,2047],
        wavefronts='30 independent waves per trial, assembled from two independent groups of 15; paired across estimators',
        note='pair_15 describes one cross-loss branch; it is not a 30-wavefront MSE objective. Loss standard deviations refer to different objectives and are not quality rankings.',
        conditions=result),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--trials',type=int,default=128);parser.add_argument('--gradient-trials',type=int,default=32)
    main(parser.parse_args())
