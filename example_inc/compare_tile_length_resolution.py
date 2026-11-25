"""Separate absolute tile length from T/N at fixed physical sampling/geometry.

Full holograms, full output, manual derivatives, 30 illumination wavefronts per
Adam update. Chunking changes execution only: MSE uses the global mean intensity.
"""
import argparse
import gc
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from example_inc.compare_asm_plane_subsampling import waves
from example_inc.compare_two_plane_subsampling_study import metadata, save_json, write_csv
from optics.image_utils import load_target_intensity
from optics.incoherent import projected_step
from optics.phase_utils import make_initial_phase
from optics.tile_grid_propagation import CachedFullASM, CachedLatticeShiftedASM, ManualTwoPlane


@torch.no_grad()
def mean_image(model, a, p, *, count=300, batch=4, seed=44):
    rng = torch.Generator(device=a.device).manual_seed(seed)
    image = torch.zeros_like(a)
    for start in range(0, count, batch):
        m = min(batch, count-start)
        w = waves(m, len(a), rng, a.device)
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
        w = waves(min(batch,count-start), len(a), rng, a.device)
        v, u, q = model.fields(a,p,w)
        vr, ur, _ = full.fields(a,p,w)
        isolated = model.z1(vr*q)
        for key,x,y in (('zh',v,vr),('z1',isolated,ur),('final',u,ur)):
            values[key+'_num'] += float((x-y).abs().square().double().sum())
            values[key+'_den'] += float(y.abs().square().double().sum())
    return {key+'_field_nmse':values[key+'_num']/values[key+'_den'] for key in ('zh','z1','final')}


@torch.no_grad()
def run(args):
    torch.set_num_threads(4)
    n, out = args.n, args.output
    if any(n % t for t in args.tiles):
        raise ValueError('Every T must divide N')
    out.mkdir(parents=True, exist_ok=False)
    target = load_target_intensity(ROOT/'data/targets/pepper.tiff',n,'cuda',channel='red',normalization='max')
    np.save(out/'target.npy', target.cpu().numpy())
    initial = make_initial_phase(n,'cuda','random',seed=42)
    full = ManualTwoPlane(*[CachedFullASM(n,633e-9,1e-5,z,'cuda') for z in (.03,.05)])
    cfg = dict(metadata(), n=n,tile_lengths=args.tiles,updates=args.updates,
               train_wavefronts=30,evaluation_wavefronts=300,field_diagnostic_wavefronts=30,
               execution_batch=args.batch, execution='cached lattice convolution, manual derivatives; cropped forward fields retained',
               wavelength_nm=633.,pitch_um=10.,zh_mm=30.,z1_mm=50.,pad_factor=2,
               mask='soft',mask_halfwidth='T/4 phase-gradient/pitch units',nyquist_average=True,
               dtypes='transfer phase float32; complex64 fields; float32 parameters and Adam',
               seeds=dict(initial=42,training=43,evaluation=44),initial_amplitude=1.,
               amplitude_bounds=[0.,4.],learning_rate='0.05 to 0 cosine',
               training='full tiled shifted/shifted, no hologram or output sampling; baseline full ASM/ASM',
               evaluation='full ASM/ASM; full learned holograms; no gain or clipping; same held-out 300 waves',
               historical_comparison='outputs_inc/2026-11-24_shifted_tile_length_accuracy/mask_width_T_over_4',
               diagnostic_gain='least-squares scalar to compare propagation images only; NEVER used in training or primary MSE')
    for path in (Path(__file__),ROOT/'optics/tile_grid_propagation.py'):
        cfg['source_sha256'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    cfg['target_sha256'] = hashlib.sha256((ROOT/'data/targets/pepper.tiff').read_bytes()).hexdigest()
    save_json(out/'config.json',cfg)
    summary=[]
    for name,t in [('asm',None)]+[(f't{t}',t) for t in args.tiles]:
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        started=time.perf_counter()
        model = (full if t is None else ManualTwoPlane(*[
            CachedLatticeShiftedASM(n,t,633e-9,1e-5,z,'cuda',mask_delta_pixels=t/4)
            for z in (.03,.05)]))
        a=torch.ones_like(target);p=initial.clone()
        optimizer=torch.optim.Adam([a,p],lr=.05,fused=True)
        rng=torch.Generator(device='cuda').manual_seed(43)
        rows=[];running=target.new_zeros(());since=0
        def checkpoint(step):
            image=mean_image(full,a,p,batch=args.batch)
            own=image if t is None else mean_image(model,a,p,batch=args.batch)
            row=dict(condition=name,n=n,t=t,updates=step,eval_mse=float((image-target).square().mean()),
                     own_model_mse=float((own-target).square().mean()),
                     train_mse_window=float(running/since) if since else None,
                     mean_intensity=float(image.mean()),own_mean_intensity=float(own.mean()),
                     mean_amplitude_squared=float(a.square().mean()),
                     seconds=time.perf_counter()-started,
                     peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
            row.update(image_diagnostics(own,image))
            rows.append(row);write_csv(out/f'{name}_history.csv',rows)
            print(row,flush=True)
            if step==args.updates:
                for key,x in dict(amplitude=a,phase=p,intensity=image,own_intensity=own,
                                  difference=image-target,model_difference=own-image).items():
                    np.save(out/f'{name}_{key}.npy',x.cpu().numpy())
                row.update(fixed_fields_diagnostic(model,full,a,p,batch=args.batch))
                summary.append(row.copy());save_json(out/f'{name}_result.json',row)
                save_json(out/'summary.json',dict(conditions=summary))
        checkpoint(0)
        for step in range(1,args.updates+1):
            w=waves(30,n,rng,'cuda')
            optimizer.param_groups[0]['lr']=.025*(1+math.cos(math.pi*(step-1)/max(1,args.updates-1)))
            optimizer.zero_grad(set_to_none=True)
            loss,ag,pg=model.loss_gradients_batched(a,p,w,target,batch_size=args.batch)
            if not torch.isfinite(loss) or not torch.isfinite(ag).all() or not torch.isfinite(pg).all():
                raise RuntimeError(f'Nonfinite {name} step {step}')
            a.grad=ag;p.grad=pg;projected_step(optimizer,a,p)
            running.add_(loss);since+=1
            if step % args.eval_every == 0 or step==args.updates:
                checkpoint(step);running.zero_();since=0
            elif step % 50 == 0:
                print('progress',name,step,'seconds',round(time.perf_counter()-started,1),flush=True)
        del model,optimizer,a,p,w,ag,pg,loss
        gc.collect();torch.cuda.empty_cache()
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--n',type=int,default=1024)
    parser.add_argument('--tiles',type=int,nargs='+',default=[64,32,16,8])
    parser.add_argument('--updates',type=int,default=2000)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--eval-every',type=int,default=200)
    run(parser.parse_args())
