"""Matched phase-thinning study: historical MSE, pair MSE, independent product."""
import argparse
import csv
import gc
import hashlib
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from example_inc.compare_asm_plane_subsampling import waves
from example_inc.compare_two_plane_subsampling_study import metadata,save_json,write_csv
from optics.image_utils import load_target_intensity
from optics.incoherent import projected_step
from optics.incoherent_phase_estimators import PhaseTileIntensityEstimator
from optics.phase_utils import make_initial_phase

SOURCE=ROOT/'outputs_inc/asm_matched_tile_exposure_300_20261117'
METHODS={'legacy':'experiment1_legacy','pair_mse':'experiment2_pair_mse','pair_cross':'experiment3_pair_cross'}
COUNTS=(16,8,4,2)


def make_model(device='cuda'):
    return PhaseTileIntensityEstimator(256,64,633e-9,1e-5,.03,.05,device=device)


def draw_mask(rng,k):
    # Match the historical uniform prefix-of-eight stream for k <= 8.
    drawn=rng.sample(range(16),8)
    return list(range(16)) if k==16 else drawn[:k]


@torch.no_grad()
def evaluate(model,a,p,evaluation,target):
    image=torch.zeros_like(target)
    with model.count_scope('evaluation'):
        for batch in evaluation.split(30):
            image.add_(model.full_intensity(a,p,batch),alpha=len(batch)/len(evaluation))
    return image,float((image-target).square().mean())


def setup_study(root, *, cross_group_wavefronts=15, counts=COUNTS):
    if cross_group_wavefronts < 1:
        raise ValueError('cross_group_wavefronts must be positive')
    root.mkdir(parents=True,exist_ok=True)
    cfgpath=root/'config.json'
    if cfgpath.exists():
        cfg=json.loads(cfgpath.read_text())
        if cfg['cross_groups'] != [cross_group_wavefronts]*2 or cfg['retained_tiles'] != list(counts):
            raise ValueError('Existing study has different wavefront or tile counts; use a separate output directory')
        return cfg
    cfg=dict(metadata(),n=256,t=64,total_tiles=16,retained_tiles=list(counts),seed=42,
        seeds=dict(initial_phase=42,first_wavefront_stream=43,second_wavefront_stream=1043,
                   evaluation=44,first_mask_stream=46,second_mask_stream=47),
        requested_seed_count=1,seed_scope='User chose seed42 only; no across-seed standard deviation is available.',
        wavelength_nm=633.,pitch_um=10.,zh_mm=30.,z1_mm=50.,pad_factor=2,
        transfer_phase_dtype='float32',field_dtype='complex64',frequency_mask='none',
        amplitude_bounds=[0.,4.],initial_amplitude=1.,initial_phase='random, existing CPU generator seed42',
        optimizer='Adam, fused=True; default betas=(0.9,0.999), eps=1e-8, weight_decay=0',
        learning_rate='0.025*(1+cos(pi*(update-1)/(32000/k-1)))',updates='32000/k',
        training_wavefronts=2*cross_group_wavefronts,cross_groups=[cross_group_wavefronts]*2,
        evaluation_wavefronts=300,evaluation_interval_updates=50,
        observation='Full screen; amplitude hologram full; phase hologram uniformly sampled without replacement',
        masks='One mask shared across all wavefronts in each group; two groups have independent streams and overlap is allowed',
        evaluation='Full unmasked learned holograms, ordinary ASM/ASM, common fixed held-out seed44 300 waves; no intensity gain or clipping',
        loss_definitions=dict(legacy='mean(((16/k)*I_S-target)^2)',pair_mse='mean((alpha*D_S+beta*(I_S-D_S)-target)^2)',
                              pair_cross='mean((I1-target)*(I2-target)); independent masks and wavefront groups; both branches differentiate'),
        coefficients='alpha=16/k; beta=240/(k*(k-1))',
        full_fastpath='At k=16 alpha=beta=1: I_corrected=I_full. Skip tile decomposition without changing values/gradients.',
        timing='Measured training wall time excludes warmup, resource probes, evaluation and serialization. Historical condition times are unavailable; time-axis baseline uses a short measured per-update proxy.',
        memory='PyTorch max_memory_allocated and max_memory_reserved, including retained common evaluation wavefronts; not an NVML device-wide peak',
        propagation_counts='Counted logical single-wavefront linear propagations and autograd adjoints, not CUDA kernel launches. Each ordinary ASM uses one FFT2 and one IFFT2. Evaluation and probes counted separately.',
        historical_source=str(SOURCE))
    for path in [Path(__file__),ROOT/'optics/incoherent_phase_estimators.py',ROOT/'optics/incoherent_sampling_moments.py']:
        cfg['source_sha256'][str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    cfg['target_source_sha256']=hashlib.sha256((ROOT/'data/targets/pepper.tiff').read_bytes()).hexdigest()
    save_json(cfgpath,cfg)
    for method,folder in METHODS.items():
        if cross_group_wavefronts != 15 and method != 'pair_cross':continue
        dest=root/folder;dest.mkdir(exist_ok=True)
        save_json(dest/'config.json',dict(cfg,method=method))
        shutil.copyfile(SOURCE/'target.npy',dest/'target.npy')
    if cross_group_wavefronts == 15:
        shutil.copyfile(SOURCE/'config.json',root/METHODS['legacy']/'historical_config.json')
    shutil.copyfile(SOURCE/'target.npy',root/'target.npy')
    return cfg


def reuse_legacy(root,target_mean):
    original=json.loads((SOURCE/'summary.json').read_text())
    with (SOURCE/'history.csv').open() as f:history=list(csv.DictReader(f))
    for k in COUNTS:
        key='full' if k==16 else f'phase_{k}'
        dest=root/METHODS['legacy']/'seed42'/f'k{k}';dest.mkdir(parents=True,exist_ok=True)
        if (dest/'result.json').exists():continue
        old=original['conditions'][key]
        result=dict(old,method='legacy',k=k,seed=42,status='complete',origin='historical_reuse',
            source=str(SOURCE),source_condition=key,training_seconds=None,wall_seconds=None,
            peak_training_allocated_mib=None,peak_training_reserved_mib=None,
            intensity_ratio=old['mean_intensity']/target_mean,
            mask_appearances=old['actual_tile_selections'],
            wavefront_tile_uses=[30*x for x in old['actual_tile_selections']],
            update_tile_appearances=old['actual_tile_selections'],
            counts_source='Analytic counts from saved settings; historical runtime counters are unavailable',
            counts=dict(training=dict(zh_forward=30*old['updates'],z1_forward=30*old['updates'],
                                     zh_adjoint=30*old['updates'],z1_adjoint=30*old['updates'])))
        save_json(dest/'result.json',result)
        rows=[]
        for h in history:
            if h['condition']!=key:continue
            rows.append(dict(updates=int(h['updates']),eval_mse=float(h['eval_mse']),
                mean_intensity=float(h['mean_intensity']),intensity_ratio=float(h['mean_intensity'])/target_mean,
                training_loss_window=float(h['training_mse_window_mean']) if h['training_mse_window_mean'] else None,
                training_seconds=None,learning_rate=float(h['learning_rate'])))
        write_csv(dest/'history.csv',rows)
        for label in ('amplitude','phase','intensity','difference'):
            shutil.copyfile(SOURCE/f'{key}_{label}.npy',dest/f'{label}.npy')
    # Experiment 2 at k=16 is exactly the archived full-ASM objective.
    dest=root/METHODS['pair_mse']/'seed42'/'k16';dest.mkdir(parents=True,exist_ok=True)
    if not (dest/'result.json').exists():
        src=root/METHODS['legacy']/'seed42'/'k16'
        for path in src.iterdir():
            if path.is_file():shutil.copyfile(path,dest/path.name)
        result=json.loads((dest/'result.json').read_text())
        result.update(method='pair_mse',origin='equivalent_k16_historical_reuse',
                      equivalence='alpha=beta=1; same 30-wavefront MSE and optimizer; tested values and gradients')
        save_json(dest/'result.json',result)


def resource_probe(model,target,evaluation,method,k,repeats=12,*,cross_group_wavefronts=15):
    a=torch.ones_like(target).requires_grad_();p=make_initial_phase(256,'cuda','random',seed=42).requires_grad_()
    opt=torch.optim.Adam([a,p],lr=.05,fused=True)
    rng1=torch.Generator(device='cuda').manual_seed(9043);rng2=torch.Generator(device='cuda').manual_seed(10043)
    mask1,mask2=random.Random(9046),random.Random(9047)
    durations=[];stages=[]
    with model.count_scope('resource_probe'):
        for step in range(3+repeats):
            if step==3:torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize();started=time.perf_counter()
            i1,i2=draw_mask(mask1,k),draw_mask(mask2,k)
            w1=waves(cross_group_wavefronts if method=='pair_cross' else 30,256,rng1,'cuda')
            w2=waves(cross_group_wavefronts,256,rng2,'cuda') if method=='pair_cross' else None
            opt.zero_grad(set_to_none=True)
            events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
            events[0].record()
            loss,est=model.objective(a,p,w1,target,i1,method=method,second_waves=w2,second_ids=i2)
            events[1].record();loss.backward();events[2].record();projected_step(opt,a,p);events[3].record()
            torch.cuda.synchronize()
            if step>=3:
                durations.append(time.perf_counter()-started)
                stages.append([events[j].elapsed_time(events[j+1])/1000 for j in range(3)])
    record=dict(method=method,k=k,warmup_updates=3,measured_updates=repeats,
        cross_groups=[cross_group_wavefronts]*2 if method=='pair_cross' else None,
        training_wavefronts=2*cross_group_wavefronts if method=='pair_cross' else 30,
        mean_update_seconds=float(np.mean(durations)),std_update_seconds=float(np.std(durations,ddof=1)),
        median_update_seconds=float(np.median(durations)),
        stage_seconds=dict(zip(('forward_gpu','backward_gpu','adam_gpu'),np.mean(stages,axis=0).tolist())),
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        retained_evaluation_wavefronts=len(evaluation),
        status='new short resource measurement, not historical optimization time')
    del a,p,opt,w1,w2,loss,est
    gc.collect();torch.cuda.empty_cache()
    return record


def run_case(root,model,evaluation,target,method,k,*,cross_group_wavefronts=15):
    dest=root/METHODS[method]/'seed42'/f'k{k}';dest.mkdir(parents=True,exist_ok=True)
    endpoint=dest/'result.json'
    if endpoint.exists():return json.loads(endpoint.read_text())
    group_size=cross_group_wavefronts if method=='pair_cross' else 30
    budget=32000//k
    a=torch.ones_like(target).requires_grad_();p=make_initial_phase(256,'cuda','random',seed=42).requires_grad_()
    opt=torch.optim.Adam([a,p],lr=.05,fused=True)
    g1=torch.Generator(device='cuda').manual_seed(43);g2=torch.Generator(device='cuda').manual_seed(1043)
    m1,m2=random.Random(46),random.Random(47)
    appearances=np.zeros(16,dtype=np.int64);uses=np.zeros(16,dtype=np.int64);unions=np.zeros(16,dtype=np.int64)
    overlap=0;rows=[];train_seconds=0.;start_step=0
    peak_train=peak_train_reserved=peak_eval=peak_eval_reserved=0.
    wall_start=time.perf_counter();model.reset_counts()
    checkpoints=root/'_checkpoints';checkpoints.mkdir(exist_ok=True)
    checkpoint=checkpoints/f'{method}_k{k}.pt'
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if saved['method']!=method or saved['k']!=k or saved.get('cross_group_wavefronts',15)!=cross_group_wavefronts:
            raise RuntimeError('Checkpoint setting mismatch')
        with torch.no_grad():a.copy_(saved['a']);p.copy_(saved['p'])
        opt.load_state_dict(saved['optimizer']);g1.set_state(saved['g1']);g2.set_state(saved['g2'])
        m1.setstate(saved['m1']);m2.setstate(saved['m2'])
        appearances=saved['appearances'];uses=saved['uses'];unions=saved['unions'];overlap=saved['overlap']
        rows=saved['rows'];train_seconds=saved['train_seconds'];start_step=saved['step'];model.counts=saved['counts']
        peak_train=saved['peak_train'];peak_train_reserved=saved['peak_train_reserved']
        peak_eval=saved['peak_eval'];peak_eval_reserved=saved['peak_eval_reserved']
    running=torch.zeros(5,device='cuda');window=0

    def record(step):
        nonlocal peak_eval,peak_eval_reserved
        torch.cuda.reset_peak_memory_stats()
        image,mse=evaluate(model,a,p,evaluation,target)
        peak_eval=max(peak_eval,torch.cuda.max_memory_allocated()/2**20)
        peak_eval_reserved=max(peak_eval_reserved,torch.cuda.max_memory_reserved()/2**20)
        stats=(running/max(window,1)).detach().cpu().tolist()
        row=dict(updates=step,eval_mse=mse,mean_intensity=float(image.mean()),
            intensity_ratio=float(image.mean()/target.mean()),
            training_loss_window=stats[0] if window else None,
            training_negative_loss_fraction=stats[1] if window else None,
            training_negative_intensity_fraction=stats[2] if window else None,
            gradient_l2_window=stats[3] if window else None,
            corrected_mean_intensity_window=stats[4] if window else None,
            training_seconds=train_seconds,learning_rate=opt.param_groups[0]['lr'],
            amplitude_at_lower_bound=float((a==0).float().mean()),
            amplitude_at_upper_bound=float((a==4).float().mean()))
        rows.append(row);write_csv(dest/'history.csv',rows)
        print(method,k,step,'MSE',round(mse,7),'I ratio',round(row['intensity_ratio'],4),
              'train seconds',round(train_seconds,1),flush=True)
        if step==budget:
            for label,value in dict(amplitude=a,phase=p,intensity=image,difference=image-target).items():
                np.save(dest/f'{label}.npy',value.detach().cpu().numpy())
            result=dict(row,method=method,k=k,seed=42,status='complete',origin='new_optimization',
                wall_seconds=time.perf_counter()-wall_start,peak_training_allocated_mib=peak_train,
                peak_training_reserved_mib=peak_train_reserved,peak_evaluation_allocated_mib=peak_eval,
                peak_evaluation_reserved_mib=peak_eval_reserved,
                mask_appearances=appearances.tolist(),wavefront_tile_uses=uses.tolist(),
                update_tile_appearances=unions.tolist(),mask_overlap_total=overlap,
                mask_groups_per_update=2 if method=='pair_cross' else 1,
                masks_drawn=step*(2 if method=='pair_cross' else 1),
                cross_groups=[cross_group_wavefronts]*2 if method=='pair_cross' else None,
                wavefronts_generated=step*group_size*(2 if method=='pair_cross' else 1),counts=model.counts,
                counts_source='Forward calls and autograd output hooks; logical wavefront propagations')
            save_json(endpoint,result)
        torch.cuda.reset_peak_memory_stats()

    if start_step==0:record(0)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();block_start=time.perf_counter()
    for step in range(start_step+1,budget+1):
        ids1=draw_mask(m1,k);ids2=draw_mask(m2,k) if method=='pair_cross' else None
        for tile in ids1:appearances[tile]+=1;uses[tile]+=group_size
        if ids2 is not None:
            for tile in ids2:appearances[tile]+=1;uses[tile]+=group_size
            overlap+=len(set(ids1)&set(ids2))
        for tile in set(ids1)|set(ids2 or []):unions[tile]+=1
        w1=waves(group_size,256,g1,'cuda')
        w2=waves(group_size,256,g2,'cuda') if method=='pair_cross' else None
        opt.param_groups[0]['lr']=.025*(1+math.cos(math.pi*(step-1)/(budget-1)))
        opt.zero_grad(set_to_none=True)
        loss,est=model.objective(a,p,w1,target,ids1,method=method,second_waves=w2,second_ids=ids2)
        loss.backward()
        finite=torch.isfinite(loss)&torch.isfinite(a.grad).all()&torch.isfinite(p.grad).all()
        if not bool(finite):raise RuntimeError(f'Nonfinite {method} k={k} update={step}')
        norm=(a.grad.square().sum()+p.grad.square().sum()).sqrt()
        detached=[image.detach() for image in est]
        running[0].add_(loss.detach());running[1].add_((loss.detach()<0).float())
        running[2].add_(sum((image<0).float().mean() for image in detached)/len(detached))
        running[3].add_(norm);running[4].add_(sum(image.mean() for image in detached)/len(detached));window+=1
        projected_step(opt,a,p)
        if step%50==0:
            torch.cuda.synchronize();train_seconds+=time.perf_counter()-block_start
            peak_train=max(peak_train,torch.cuda.max_memory_allocated()/2**20)
            peak_train_reserved=max(peak_train_reserved,torch.cuda.max_memory_reserved()/2**20)
            record(step);running.zero_();window=0
            if step%1000==0 and step<budget:
                torch.save(dict(method=method,k=k,cross_group_wavefronts=cross_group_wavefronts,
                    step=step,a=a.detach().cpu(),p=p.detach().cpu(),
                    optimizer=opt.state_dict(),g1=g1.get_state(),g2=g2.get_state(),m1=m1.getstate(),m2=m2.getstate(),
                    appearances=appearances,uses=uses,unions=unions,overlap=overlap,rows=rows,
                    train_seconds=train_seconds,counts=model.counts,peak_train=peak_train,
                    peak_train_reserved=peak_train_reserved,peak_eval=peak_eval,peak_eval_reserved=peak_eval_reserved),checkpoint)
            torch.cuda.synchronize();block_start=time.perf_counter()
    return json.loads(endpoint.read_text())


def main(args):
    torch.set_num_threads(4)
    if args.cross_group_wavefronts != 15 and (args.methods != ['pair_cross'] or args.prepare):
        raise ValueError('Changed wavefront counts apply to pair_cross only; use --methods pair_cross without --prepare')
    setup_study(args.output,cross_group_wavefronts=args.cross_group_wavefronts,counts=args.counts)
    target=load_target_intensity(ROOT/'data/targets/pepper.tiff',256,'cuda',channel='red',normalization='max')
    np.testing.assert_array_equal(target.cpu().numpy(),np.load(SOURCE/'target.npy'))
    if args.cross_group_wavefronts == 15:reuse_legacy(args.output,float(target.mean()))
    model=make_model()
    evaluation=waves(300,256,torch.Generator(device='cuda').manual_seed(44),'cuda')
    if args.prepare:
        validation=[]
        for k in args.counts:
            dest=args.output/METHODS['legacy']/'seed42'/f'k{k}'
            a=torch.as_tensor(np.load(dest/'amplitude.npy'),device='cuda')
            p=torch.as_tensor(np.load(dest/'phase.npy'),device='cuda')
            image,mse=evaluate(model,a,p,evaluation,target)
            archived=np.load(dest/'intensity.npy');error=float(np.max(np.abs(image.cpu().numpy()-archived)))
            assert error<2e-6
            validation.append(dict(k=k,replayed_mse=mse,max_abs_vs_archived=error))
            del a,p,image
            probe=resource_probe(model,target,evaluation,'legacy',k)
            save_json(dest/'resource_probe.json',probe)
        save_json(args.output/'historical_replay_validation.json',validation)
        model.reset_counts()
    for method in args.methods:
        for k in args.counts:
            dest=args.output/METHODS[method]/'seed42'/f'k{k}';dest.mkdir(parents=True,exist_ok=True)
            if not (dest/'resource_probe.json').exists():
                save_json(dest/'resource_probe.json',resource_probe(model,target,evaluation,method,k,
                    cross_group_wavefronts=args.cross_group_wavefronts))
            if method=='legacy':continue
            result=run_case(args.output,model,evaluation,target,method,k,
                cross_group_wavefronts=args.cross_group_wavefronts)
            print('COMPLETE',method,k,result['eval_mse'],flush=True)
            gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--methods',nargs='+',choices=tuple(METHODS),default=['pair_mse','pair_cross'])
    parser.add_argument('--prepare',action='store_true',help='Replay historical outputs and profile legacy without reoptimizing')
    parser.add_argument('--counts',nargs='+',type=int,choices=COUNTS,default=list(COUNTS))
    parser.add_argument('--cross-group-wavefronts',type=int,default=15,
                        help='Independent wavefront count in each residual-product branch')
    main(parser.parse_args())
