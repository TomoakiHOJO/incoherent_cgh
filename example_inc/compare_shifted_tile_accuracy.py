"""Optimize separately at every tile length; evaluate with conventional ASM."""
import argparse
import hashlib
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
from optics.tile_grid_propagation import CachedFullASM,CachedLatticeShiftedASM,ManualTwoPlane,SelectedManualShifted
from optics.phase_utils import make_initial_phase
from optics.incoherent import projected_step


@torch.no_grad()
def run(out,mask_policy='fixed16'):
    torch.set_num_threads(4)
    out.mkdir(parents=True,exist_ok=False)
    source=ROOT/'outputs_inc/asm_matched_tile_exposure_300_20261117'
    a=torch.tensor(np.load(source/'full_amplitude.npy'),device='cuda')
    p=torch.tensor(np.load(source/'full_phase.npy'),device='cuda')
    n=256
    w=waves(300,n,torch.Generator(device='cuda').manual_seed(44),'cuda')
    full=ManualTwoPlane(*[CachedFullASM(n,633e-9,1e-5,z,'cuda') for z in (.03,.05)])
    ref=full.intensity(a,p,w[:30]).new_zeros(n,n)
    for b in w.split(30):
        ref.add_(full.intensity(a,p,b),alpha=len(b)/len(w))
    vref,uref,_=full.fields(a,p,w[:30])
    q=torch.exp(1j*p)
    target=np.load(source/'target.npy')
    for name,value in dict(asm_intensity=ref,amplitude=a,phase=p).items():
        np.save(out/f'{name}.npy',value.cpu().numpy())
    np.save(out/'target.npy',target)
    config=dict(metadata(),n=n,tile_lengths=[1,2,4,8,16,32,64,128],wavefronts=300,
                field_error_wavefronts=30,seed=44,fixed_hologram_source=str(source),
                wavelength_nm=633.,pitch_um=10.,zh_mm=30.,z1_mm=50.,pad_factor=2,
                transfer_phase_dtype='float32',mask='soft' if mask_policy=='fixed16' else 'see per_t_mask',
                mask_delta_pixels=16. if mask_policy=='fixed16' else 'T/4 for soft masks',nyquist_average=True,
                mask_policy=mask_policy,
                per_t_mask={str(t):dict(mask_type='hard' if mask_policy=='scaled_quarter' and t<=2 else 'soft',
                                       mask_delta_pixels=t/4 if mask_policy=='scaled_quarter' else 16.,
                                       boundary_weight=.5,nyquist_average=True) for t in (1,2,4,8,16,32,64,128)},
                purpose='Independent optimization for each T, plus a separate fixed-hologram forward diagnostic',
                updates=2000,training_wavefronts=30,learning_rate='0.05 to 0 cosine, same Adam and projection',
                seeds=dict(initial_phase=42,training=43,evaluation=44),
                evaluation='Full holograms, full ASM/ASM, no gain, held-out common 300 waves',
                execution_modes={str(t):('cached matrix, manual derivatives' if t>=64 else
                                         'tile-grid convolution, manual derivatives') for t in (1,2,4,8,16,32,64,128)},
                timing='Forward intensity only, excluding transfer construction, 300 waves in batches of 30',
                note=('Fixed mask half width 16 pixels can exceed the local half period T for small T; this is retained, not renormalized'
                      if mask_policy=='fixed16' else
                      'Soft transition half width T/4; hard masks at T=1,2. Hard endpoints retain weight 0.5 per axis; Nyquist averaging retained.'))
    config['source_sha256']['example_inc/compare_shifted_tile_accuracy.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save_json(out/'config.json',config)
    rows=[];optimized=[]
    for t in config['tile_lengths']:
        start=time.perf_counter()
        mask_options=config['per_t_mask'][str(t)]
        stages=[CachedLatticeShiftedASM(n,t,633e-9,1e-5,z,'cuda',**mask_options) for z in (.03,.05)]
        model=ManualTwoPlane(*stages)
        torch.cuda.synchronize();build_seconds=time.perf_counter()-start
        image=torch.zeros_like(ref)
        start=time.perf_counter()
        for batch in w.split(30):
            image.add_(model.intensity(a,p,batch),alpha=len(batch)/len(w))
        torch.cuda.synchronize();seconds=time.perf_counter()-start
        v,u,_=model.fields(a,p,w[:30])
        u_isolated=stages[1](vref*q)
        def nmse(x,y):return ((x-y).abs().square().sum()/y.abs().square().sum()).item()
        error=(image-ref).square().mean().item()
        row=dict(t=t,zh_field_nmse=nmse(v,vref),z1_isolated_field_nmse=nmse(u_isolated,uref),
                 final_field_nmse=nmse(u,uref),intensity_mse_vs_asm=error,
                 intensity_nmse_vs_asm=nmse(image,ref),mean_intensity_ratio=(image.mean()/ref.mean()).item(),
                 target_mse=(image-torch.tensor(target,device='cuda')).square().mean().item(),
                 build_seconds=build_seconds,forward_300_seconds=seconds)
        rows.append(row);write_csv(out/'accuracy.csv',rows)
        np.save(out/f't{t}_intensity.npy',image.cpu().numpy())
        np.save(out/f't{t}_difference_vs_asm.npy',(image-ref).cpu().numpy())
        print(row,flush=True)
        del v,u,u_isolated
        training_model=(SelectedManualShifted(n,t,633e-9,1e-5,.03,.05,'cuda',**mask_options) if t>=64 else model)
        amp=torch.ones_like(a)
        phase=make_initial_phase(n,'cuda','random',seed=42)
        opt=torch.optim.Adam([amp,phase],lr=.05,fused=True)
        rng=torch.Generator(device='cuda').manual_seed(43)
        history=[];running=torch.zeros((),device='cuda')
        started=time.perf_counter()
        def checkpoint(step):
            reconstruction=torch.zeros_like(ref)
            for batch in w.split(30):
                reconstruction.add_(full.intensity(amp,phase,batch),alpha=len(batch)/len(w))
            eval_mse=((reconstruction-torch.tensor(target,device='cuda'))**2).mean().item()
            record=dict(t=t,updates=step,expected_selections=step,
                        training_mse_window_mean=(running/50).item() if step else None,
                        eval_mse=eval_mse,learning_rate=opt.param_groups[0]['lr'])
            history.append(record);write_csv(out/f't{t}_history.csv',history)
            print('optimize',t,step,'MSE',eval_mse,'seconds',round(time.perf_counter()-started,1),flush=True)
            if step==2000:
                own=torch.zeros_like(ref)
                for batch in w.split(30):
                    own.add_(model.intensity(amp,phase,batch),alpha=len(batch)/len(w))
                record.update(training_model_eval_mse=((own-torch.tensor(target,device='cuda'))**2).mean().item(),
                              seconds=time.perf_counter()-started)
                optimized.append(record)
                for key,val in dict(amplitude=amp,phase=phase,intensity=reconstruction,
                                    difference=reconstruction-torch.tensor(target,device='cuda'),
                                    training_model_intensity=own).items():
                    np.save(out/f'optimized_t{t}_{key}.npy',val.cpu().numpy())
                save_json(out/f'optimized_t{t}_result.json',record)
            running.zero_()
        checkpoint(0)
        train_target=torch.tensor(target,device='cuda')
        for step in range(1,2001):
            incident=waves(30,n,rng,'cuda')
            opt.param_groups[0]['lr']=.025*(1+math.cos(math.pi*(step-1)/1999))
            opt.zero_grad(set_to_none=True)
            loss,ag,pg=training_model.loss_gradients(amp,phase,incident,train_target)
            if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite T={t} step={step}')
            amp.grad=ag;phase.grad=pg
            projected_step(opt,amp,phase);running.add_(loss)
            if step%50==0:checkpoint(step)
        save_json(out/'summary.json',dict(asm_target_mse=float(np.mean((ref.cpu().numpy()-target)**2)),
                                         fixed_hologram_diagnostic=rows,optimized=optimized))
        del model,training_model,stages,opt,amp,phase


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--mask-policy',choices=('fixed16','scaled_quarter'),default='fixed16')
    args=parser.parse_args();run(args.output,args.mask_policy)
