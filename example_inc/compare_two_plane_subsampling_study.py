"""Joint hologram thinning and shifted/full-ASM matched-exposure accuracy study."""
import argparse
import csv
import hashlib
import json
import math
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from example_inc.compare_asm_plane_subsampling import make_model, waves, evaluate
from optics.image_utils import load_target_intensity
from optics.incoherent import projected_step
from optics.phase_utils import make_initial_phase
from optics.tile_grid_propagation import CachedFullASM, ManualTwoPlane, SelectedManualShifted


def metadata():
    sources=[Path(__file__),ROOT/'optics/tile_grid_propagation.py',ROOT/'optics/shifted_asm.py',
             ROOT/'optics/incoherent_subsampled.py',ROOT/'optics/propagation.py']
    return dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                git_status=subprocess.check_output(['git','status','--short'],text=True),
                source_sha256={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},
                environment=platform.platform(),python=platform.python_version(),torch=str(torch.__version__),
                cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
                driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip())


def save_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)


def run(args):
    torch.set_num_threads(4)
    device='cuda'
    n,t=256,64
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    previous=ROOT/'outputs_inc/asm_matched_tile_exposure_300_20261117'
    cfg=json.loads((previous/'config.json').read_text())
    cfg.update(metadata())
    cfg.update(study=args.study,reference_source=str(previous),training_gradient='manual analytic derivatives',
               expected_selections=args.selections,evaluation_interval_in_selections=args.eval_every,
               both_plane_sampling='Independent amplitude seed 46 and phase seed 47; same mask per wavefront batch',
               pair_selection_note='Each plane has 2000 expected selections per tile; joint tile-pair exposure is NOT matched',
               evaluation='Both intervals full ASM, full unmasked learned holograms, no gain, same 300 independent waves',
               shifted_mask=dict(type='soft',delta_pixels=16.,nyquist_average=True),
               frequency_mask='none for ASM; soft for shifted')
    if args.study=='joint':
        names={f'both_{k}':('both',k) for k in (8,4,2,1)}
    else:
        names={'full':('full',16)}
        names.update({f'{p}_{k}':(p,k) for k in (8,4,2,1) for p in ('phase','amplitude')})
    cfg['conditions']={name:dict(plane=p,retained_tiles=k,updates=args.selections*16//k,
                              training_intensity_gain=(16/k)**(2 if p=='both' else 1))
                       for name,(p,k) in names.items()}
    cfg['training']=('Both intervals conventional full ASM; both planes masked independently; gain (16/k)^2'
                     if args.study=='joint' else
                     'Both intervals full tiled shifted ASM; one plane masked; gain 16/k; no output sampling')
    cfg['optics']['frequency_mask']='none' if args.study=='joint' else 'soft, delta 16, Nyquist averaging'
    cfg['seeds']['phase_tile_sampling']=47 if args.study=='joint' else 46
    cfg['historical_reference_validation']=cfg.pop('validation')
    save_json(root/'config.json',cfg)
    target=load_target_intensity(ROOT/'data/targets/pepper.tiff',n,device,channel='red',normalization='max')
    np.save(root/'target.npy',target.cpu().numpy())
    initial=make_initial_phase(n,device,'random',seed=42)
    evaluation=waves(300,n,torch.Generator(device=device).manual_seed(44),device)
    evaluator=make_model(n,device)
    if args.study=='joint':
        model=ManualTwoPlane(*[CachedFullASM(n,633e-9,1e-5,z,device) for z in (.03,.05)])
    else:
        model=SelectedManualShifted(n,t,633e-9,1e-5,.03,.05,device)
    results={}
    for name,(plane,k) in names.items():
        endpoint=root/f'{name}_result.json'
        if endpoint.exists():
            results[name]=json.loads(endpoint.read_text());continue
        a=torch.ones_like(initial);p=initial.clone()
        optimizer=torch.optim.Adam([a,p],lr=.05,fused=True)
        rng=torch.Generator(device=device).manual_seed(43)
        arng,prng=random.Random(46),random.Random(47)
        counts_a=np.zeros(16,dtype=int);counts_p=np.zeros(16,dtype=int)
        budget=args.selections*16//k
        interval=args.eval_every*16//k
        gain=(16/k)**(2 if plane=='both' else 1)
        rows=[];train_sum=target.new_zeros(())
        torch.cuda.synchronize();started=time.perf_counter()

        def checkpoint(step,train_mean,rate):
            image,mse=evaluate(evaluator,(a,p),evaluation,target)
            row=dict(condition=name,plane=plane,retained_tiles=k,updates=step,
                     expected_selections=step*k/16,training_mse_window_mean=train_mean,
                     eval_mse=mse,learning_rate=rate,mean_intensity=image.mean().item())
            rows.append(row);write_csv(root/f'{name}_history.csv',rows)
            if step==budget:
                for key,x in dict(amplitude=a,phase=p,intensity=image,difference=image-target).items():
                    np.save(root/f'{name}_{key}.npy',x.detach().cpu().numpy())
                row.update(actual_amplitude_selections=counts_a.tolist(),actual_phase_selections=counts_p.tolist(),
                           seconds=time.perf_counter()-started)
                results[name]=row.copy();save_json(endpoint,row)
                save_json(root/'summary.json',dict(conditions=results))
            print(args.study,name,step,'MSE',round(mse,7),'seconds',round(time.perf_counter()-started,1),flush=True)

        checkpoint(0,None,.05)
        for step in range(1,budget+1):
            w=waves(30,n,rng,device)
            drawn=arng.sample(range(16),8)
            ii=drawn[:k] if plane in ('amplitude','both') else list(range(16))
            jj=(prng.sample(range(16),8)[:k] if plane=='both' else
                drawn[:k] if plane=='phase' else list(range(16)))
            counts_a[ii]+=1;counts_p[jj]+=1
            rate=.025*(1+math.cos(math.pi*(step-1)/(budget-1))) if budget>1 else .05
            optimizer.param_groups[0]['lr']=rate
            optimizer.zero_grad(set_to_none=True)
            if args.study=='joint':
                def mask(ids):
                    coarse=torch.zeros(16,device=device);coarse[ids]=1
                    return coarse.reshape(4,4).repeat_interleave(t,0).repeat_interleave(t,1)
                loss,ag,pg=model.loss_gradients(a,p,w,target,amplitude_mask=mask(ii),phase_mask=mask(jj),gain=gain)
            else:
                loss,ag,pg=model.loss_gradients(a,p,w,target,
                    amplitude_ids=None if plane!='amplitude' else torch.tensor(ii,device=device),
                    phase_ids=None if plane!='phase' else torch.tensor(jj,device=device),gain=gain)
            if not torch.isfinite(loss):
                raise RuntimeError(f'Nonfinite loss: {name}, step {step}')
            a.grad=ag;p.grad=pg
            projected_step(optimizer,a,p)
            train_sum.add_(loss)
            if step%interval==0 or step==budget:
                checkpoint(step,(train_sum/min(interval,step)).item(),rate);train_sum.zero_()
        del optimizer,a,p
    # Preserve the prior results as explicitly historical reference data.
    refs=root/'previous_asm_reference';refs.mkdir(exist_ok=True)
    for path in previous.glob('*'):
        if path.suffix in ('.npy','.csv','.json'):
            shutil.copy2(path,refs/path.name)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--study',choices=('joint','shifted'),required=True)
    parser.add_argument('--selections',type=int,default=2000)
    parser.add_argument('--eval-every',type=int,default=50)
    args=parser.parse_args()
    run(args)
