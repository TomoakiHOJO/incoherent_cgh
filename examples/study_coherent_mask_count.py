"""Self/cross corrected intensity + second-order U loss: fixed mask budget.

Preflight, fixed-hologram gradient diagnostics, timing, optimization, reports,
checkpoints and final Drive copy run without interactive supervision.
"""
import argparse
import copy
import fcntl
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics.coherent_mask_study import mask_gradient_statistics
from utils.coherent_mask_figures import report
from optics.coherent_mask_study import make_mask_count_model as model
from utils.study_io import release
from optics.incoherent_phase_estimators import residual_u_statistic
from optics.image_utils import load_target_intensity
from optics.phase_utils import make_initial_phase
from utils.coherent_sampling_run import run_case
from utils.study_io import digest, sync
from utils.study_io import save, read, status, stamp, copy_to_drive
from utils.study_io import write_csv


def mask_rows(rng, b):
    return [rng.sample(range(16),16)[:4] for _ in range(b)]


def setup(args, root, device):
    settings = {k:v for k,v in vars(args).items() if k not in ('output','no_drive_copy','device')}
    settings['target'] = str(args.target.resolve())
    settings.update(updates_by_b={str(b):args.total_masks//b for b in args.bs},
        propagation='asm',retained_tiles=4,padding=2,amplitude='global exp(log_amplitude), initial1, no clamp',
        illumination='fixed uniform coherent field; no random wavefronts',
        correction='alpha4,beta20; alpha*D+beta*(|sum(b)|^2-D)',
        loss='SECOND-order residual U statistic; no fourth-order statistic',
        sharing='disabled across masks to match actual forward/adjoint propagation budgets',
        expected_forward=args.total_masks*4,expected_adjoint=args.total_masks*4,
        target_sha256=digest(args.target))
    if (root/'config.json').exists():
        cfg=read(root/'config.json')
        if cfg['settings']!=settings:raise ValueError('Existing settings differ; select a new folder')
        return cfg
    sources=[Path(__file__),ROOT/'examples/study_coherent_phase_thinning.py',ROOT/'optics/coherent_sampling.py',
             ROOT/'optics/incoherent_sampling_moments.py',ROOT/'optics/incoherent_phase_estimators.py',
             ROOT/'optics/propagation.py']
    cfg=dict(settings=settings,created_utc=stamp(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],text=True),
        source_sha256={str(p.relative_to(ROOT)):digest(p) for p in sources},
        environment=platform.platform(),python=platform.python_version(),torch=str(torch.__version__),
        numpy=str(np.__version__),cuda=torch.version.cuda,device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).strip() if device.type=='cuda' else None,
        seeds=dict(initial_phase_cpu=args.seed,training_masks=args.seed+10000,diagnostic_masks=args.seed+20000,timing=args.seed+30000),
        precision='float32 transfer phase/complex64 propagation; float64 corrected intensity, U reduction and variance accumulation',
        evaluation='full16 tiles, ordinary ASM, coherent fixed incidence; no gain or intensity normalization',
        timing='training wall time includes mask sampling, forward/backward, finite checks and Adam; excludes evaluation/checkpoint IO',
        memory='PyTorch peak allocated/reserved after initialized model; includes tracked FFT allocations; not total GPU/process memory or isolated cuFFT workspace')
    save(root/'config.json',cfg)
    target=load_target_intensity(args.target,args.n,'cpu',channel='red',normalization='max')
    np.save(root/'target.npy',target.numpy())
    np.save(root/'initial_phase.npy',make_initial_phase(args.n,'cpu','random',seed=args.seed).numpy())
    masks=np.asarray(mask_rows(random.Random(args.seed+10000),args.total_masks),dtype=np.int16)
    np.save(root/'training_masks.npy',masks)
    return cfg


def preflight(root):
    sources=[ROOT/'optics/coherent_sampling.py',ROOT/'optics/incoherent_phase_estimators.py',
             ROOT/'optics/incoherent_sampling_moments.py',ROOT/'tests/test_coherent_mask_count.py']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in sources}
    path=root/'preflight.json'
    if path.exists() and read(path).get('source_sha256')==hashes:return
    status(root,'numerical_preflight')
    result=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_coherent_mask_count.py'],cwd=ROOT,capture_output=True,text=True)
    (root/'tests.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Numerical preflight failed; see tests.log')
    save(path,dict(status='passed',source_sha256=hashes,completed_utc=stamp(),output=result.stdout))


def gradient_diagnostic(args, root, device):
    path=root/'gradient_diagnostic.json'
    if path.exists():return read(path)
    status(root,'fixed_hologram_gradient_diagnostic',trials=args.trials)
    optics=model(args,device)
    phase=torch.tensor(np.load(root/'initial_phase.npy'),device=device,requires_grad=True)
    scale=torch.tensor(0.,device=device,requires_grad=True)
    target=torch.tensor(np.load(root/'target.npy'),device=device)
    masks=np.asarray([mask_rows(random.Random(args.seed+20000+trial),max(args.bs))
                      for trial in range(args.trials)],dtype=np.int16)
    np.save(root/'diagnostic_masks.npy',masks)
    truth, v1, v2, rows, vectors = mask_gradient_statistics(
        optics, phase, scale, target, masks, args.bs,
        progress=lambda count, trace: print('DIAGNOSTIC', count, trace, flush=True),
    )
    np.savez_compressed(root/'diagnostic_gradients.npz',**vectors)
    result=dict(fixed_hologram='initial phase seed42 and amplitude1, no optimizer updates',
        parameter_vector='flattened phase then scalar log_amplitude',trials_per_b=args.trials,
        variance='sample covariance trace, ddof1, no parameter normalization',
        true_gradient_l2=float(truth.norm()),v1=v1,v2=v2,
        theory='4*V1/B+2*V2/(B*(B-1)); V1/V2 estimated from B2 conditional projections, not fitted to variance curve',
        uncertainty='finite16-trial estimates; theory coefficients also sampled; agreement is not claimed exact',
        rows=rows,completed_utc=stamp())
    save(path,result);write_csv(root/'gradient_diagnostic.csv',rows)
    return result


def speed_profile(args, root, device):
    path=root/'speed_profile.json'
    if path.exists():return read(path)
    status(root,'short_timing_profile')
    rows=[]
    for b in args.bs:
        release(device);optics=model(args,device)
        phase=torch.tensor(np.load(root/'initial_phase.npy'),device=device,requires_grad=True)
        scale=torch.tensor(0.,device=device,requires_grad=True)
        target=torch.tensor(np.load(root/'target.npy'),device=device)
        optimizer=torch.optim.Adam([phase,scale],lr=args.lr,fused=device.type=='cuda')
        rng=random.Random(args.seed+30000);times=[]
        for step in range(5):
            sync(device);start=time.perf_counter()
            masks=mask_rows(rng,b);optimizer.zero_grad(set_to_none=True)
            estimates=optics.corrected_intensity_estimates(phase,masks,scale)
            loss=residual_u_statistic(estimates,target);loss.backward();optimizer.step();sync(device)
            if step>=2:times.append(time.perf_counter()-start)
        q=dict(independent_masks=b,median_update_seconds=float(np.median(times)),warmup=2,repeats=3,
               updates=args.total_masks//b,estimated_training_seconds=float(np.median(times))*args.total_masks/b)
        rows.append(q);print('TIMING',q,flush=True)
        del optics,phase,scale,target,optimizer,estimates,loss
    out=dict(rows=rows,estimated_total_training_seconds=sum(q['estimated_training_seconds'] for q in rows))
    save(path,out);return out


def train(args,root,cfg,device):
    for b in args.bs:
        release(device)
        status(root,'optimization',independent_masks=b,updates=args.total_masks//b)
        folder=root/f'B{b}';folder.mkdir(exist_ok=True)
        for name in ['target.npy','initial_phase.npy']:
            if not (folder/name).exists():
                import shutil;shutil.copyfile(root/name,folder/name)
        case_args=copy.copy(args)
        case_args.mask_samples=b;case_args.fixed_amplitude=False
        case_args.propagation='asm';case_args.mask_halfwidth=None
        case_args.eval_every=max(1,args.eval_masks//b)
        case_args.checkpoint_every=max(1,args.checkpoint_masks//b)
        case_cfg=dict(settings=dict(updates_by_k={'4':args.total_masks//b}))
        run_case(case_args,folder,case_cfg,device,4,loss_method='corrected_u2')
    results=[read(root/f'B{b}/k4/result.json') for b in args.bs]
    expected=np.bincount(np.load(root/'training_masks.npy').ravel(),minlength=16)
    for b,q in zip(args.bs,results):
        assert q['updates']*b==args.total_masks
        assert q['cumulative_masks']==args.total_masks
        assert q['cumulative_forward']==q['cumulative_adjoint']==4*args.total_masks
        np.testing.assert_array_equal(q['phase_tile_mask_counts'],expected)
    save(root/'budget_validation.json',dict(status='passed',masks_per_condition=args.total_masks,
        forward_per_condition=4*args.total_masks,adjoint_per_condition=4*args.total_masks,
        same_ordered_mask_stream=True,mask_stream_sha256=digest(root/'training_masks.npy')))
    return results


def main(args):
    os.chdir(ROOT);torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else torch.device(args.device)
    if device.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            cfg=setup(args,root,device);preflight(root)
            diagnostic=gradient_diagnostic(args,root,device);release(device)
            speed_profile(args,root,device);release(device)
            results=train(args,root,cfg,device);release(device)
            report(args,root,results,diagnostic)
            if not args.no_drive_copy:copy_to_drive(root)
            status(root,'complete',research_results_complete=True,cloud_sync='disabled' if args.no_drive_copy else 'not independently verified')
        except Exception:
            (root/'error.txt').write_text(traceback.format_exc());status(root,'error',error=traceback.format_exc());raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--bs',nargs='+',type=int,choices=(2,4,8,16,32),default=[2,4,8,16,32])
    p.add_argument('--total-masks',type=int,default=16000);p.add_argument('--trials',type=int,default=16)
    p.add_argument('--n',type=int,default=256);p.add_argument('--tile',type=int,default=64)
    p.add_argument('--z1',type=float,default=.05);p.add_argument('--wavelength',type=float,default=633e-9);p.add_argument('--pitch',type=float,default=1e-5)
    p.add_argument('--lr',type=float,default=.05);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--field-batch',type=int,default=16);p.add_argument('--eval-masks',type=int,default=128)
    p.add_argument('--checkpoint-masks',type=int,default=1024)
    p.add_argument('--target',type=Path,default=ROOT/'data/targets/pepper.tiff')
    p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto');p.add_argument('--no-drive-copy',action='store_true')
    args=p.parse_args()
    if args.n!=4*args.tile or args.tile<1:p.error('Need N=4*T and positive T')
    if 2 not in args.bs or len(set(args.bs))!=len(args.bs):p.error('Need distinct conditions includingB2 for projection diagnostic')
    if args.trials<2:p.error('Need at least2 diagnostic trials')
    for b in args.bs:
        if args.total_masks%b or args.total_masks//b<2:p.error('Mask budget must give integer >=2 updates for eachB')
        if args.eval_masks%b or args.checkpoint_masks%b:p.error('Evaluation/checkpoint mask intervals must divide into eachB')
    if args.checkpoint_masks%args.eval_masks:p.error('Checkpoint interval must be a multiple of evaluation interval')
    for name in ('field_batch','lr','z1','pitch','wavelength','eval_masks','checkpoint_masks'):
        if not math.isfinite(getattr(args,name)) or getattr(args,name)<=0:p.error(name+' must be finite and positive')
    main(args)
