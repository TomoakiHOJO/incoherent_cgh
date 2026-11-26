"""Add a biased B1 corrected-intensity-MSE reference to an existing U2 study."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from optics.coherent_mask_study import make_mask_count_model as model
from utils.coherent_mask_figures import report
from utils.study_io import release
from utils.coherent_sampling_run import run_case
from utils.study_io import digest
from optics.sampling_statistics import Moments
from utils.study_io import read, save, status, stamp, copy_to_drive


def protected_files(root, bs):
    files=[root/'config.json',root/'gradient_diagnostic.json',root/'training_masks.npy',
           root/'initial_phase.npy',root/'target.npy']
    for b in bs:
        files.extend(p for p in (root/f'B{b}').rglob('*') if p.is_file() and '_checkpoints' not in p.parts)
    return {str(p.relative_to(root)):digest(p) for p in files}


def prepare(root, bs, args):
    path=root/'extension_B1.json'
    settings=dict(parent_config_sha256=digest(root/'config.json'),retained_tiles=4,independent_masks=1,
        updates=args.total_masks,cumulative_masks=args.total_masks,learning_rate=args.lr,
        schedule='cosine to0 at final update',loss='mean((alpha4*D+beta20*C-target)^2)',
        gradient_unbiased=False,seed=args.seed,initial_state='same stored phase and global amplitude1',
        forward=args.total_masks*4,adjoint=args.total_masks*4)
    if path.exists():
        existing=read(path)
        if existing['settings']!=settings:raise ValueError('B1 extension settings differ')
        return existing
    archive=root/'comparison_before_B1';archive.mkdir(exist_ok=True)
    for p in [root/name for name in ['summary.json','summary.csv','conclusions.json','budget_validation.json','README.md']]+list((root/'images').glob('*')):
        relative=p.relative_to(root);out=archive/relative
        out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():raise RuntimeError('Pre-B1 archive already exists without extension metadata')
        shutil.copyfile(p,out)
    sources=[Path(__file__),ROOT/'examples/study_coherent_mask_count.py',
             ROOT/'examples/study_coherent_phase_thinning.py',ROOT/'optics/coherent_sampling.py']
    source_hashes={str(p.relative_to(ROOT)):digest(p) for p in sources}
    for p in sources:
        out=root/'source_snapshot_B1'/p.relative_to(ROOT)
        out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
    cfg=dict(settings=settings,started_utc=stamp(),source_sha256=source_hashes,
             protected_original_files=protected_files(root,bs))
    save(path,cfg);return cfg


def diagnostic(args,root,device):
    path=root/'B1/gradient_diagnostic.json'
    if path.exists():return read(path)
    optics=model(args,device)
    phase=torch.tensor(np.load(root/'initial_phase.npy'),device=device,requires_grad=True)
    scale=torch.tensor(0.,device=device,requires_grad=True)
    target=torch.tensor(np.load(root/'target.npy'),device=device)
    full=optics.reference(optics.field(phase,scale)).abs().square().to(torch.float64)
    def gradient(loss):
        return torch.cat([v.flatten() for v in torch.autograd.grad(loss,(phase,scale))]).detach()
    truth=gradient((full-target).square().mean())
    archived=np.load(root/'diagnostic_gradients.npz')['true_gradient']
    torch.testing.assert_close(truth.cpu(),torch.from_numpy(archived),atol=1e-6,rtol=1e-5)
    masks=np.load(root/'diagnostic_masks.npy')[:,:1]
    moments=Moments();vectors=[];errors=[];cosines=[]
    for ids in masks:
        image=optics.corrected_intensity_estimates(phase,ids,scale)[0]
        g=gradient((image-target).square().mean())
        moments.add(g);vectors.append(g.cpu().numpy())
        errors.append(float((g-truth).double().square().sum()))
        cosines.append(float(torch.dot(g,truth)/(g.norm()*truth.norm()).clamp_min(1e-30)))
    variance=moments.variance()
    row=dict(independent_masks=1,trials=len(masks),gradient_covariance_trace=float(variance.sum()),
        phase_covariance_trace=float(variance[:-1].sum()),log_amplitude_variance=float(variance[-1]),
        mean_squared_gradient_error=float(np.mean(errors)),mean_gradient_error_l2=float((moments.mean-truth).norm()),
        relative_mean_gradient_error=float((moments.mean-truth).norm()/truth.norm()),
        mean_cosine_similarity=float(np.mean(cosines)),std_cosine_similarity=float(np.std(cosines,ddof=1)),
        per_trial_squared_error=errors,per_trial_cosine_similarity=cosines,
        theory_variance=None,measured_over_theory=None,loss_method='corrected_mse',gradient_unbiased=False)
    np.save(root/'B1/diagnostic_gradients.npy',np.asarray(vectors))
    save(path,row);return row


def main(cli):
    os.chdir(ROOT);torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':torch.backends.cuda.matmul.allow_tf32=False
    root=cli.root.resolve()
    with (root/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            original=read(root/'config.json');bs=original['settings']['bs']
            if 1 in bs:raise ValueError('Expected original B>=2 study')
            for b in bs:
                if read(root/f'B{b}/k4/result.json')['status']!='complete':raise ValueError('Original study incomplete')
            args=SimpleNamespace(**original['settings'])
            metadata=prepare(root,bs,args)
            if not (root/'B1_validation.json').exists():
                r=subprocess.run([sys.executable,'-m','pytest','-q','tests/test_coherent_sampling.py',
                    'tests/test_coherent_mask_count.py','-k','checkpoint_resume or single_mask_mse'],
                    capture_output=True,text=True,cwd=ROOT)
                (root/'B1_tests.log').write_text(r.stdout+r.stderr)
                if r.returncode:raise RuntimeError('B1 validation failed')
                save(root/'B1_validation.json',dict(status='passed',completed_utc=stamp(),output=r.stdout))
            folder=root/'B1';folder.mkdir(exist_ok=True)
            for name in ['initial_phase.npy','target.npy']:
                if not (folder/name).exists():shutil.copyfile(root/name,folder/name)
            status(root,'optimization',independent_masks=1,updates=args.total_masks,loss='corrected MSE reference')
            run_args=copy.copy(args)
            run_args.mask_samples=1;run_args.fixed_amplitude=False
            run_args.propagation='asm';run_args.mask_halfwidth=None
            run_args.eval_every=args.eval_masks;run_args.checkpoint_every=args.checkpoint_masks
            run_case(run_args,folder,dict(settings=dict(updates_by_k={'4':args.total_masks})),device,4,loss_method='corrected_mse')
            result=read(folder/'k4/result.json')
            assert result['cumulative_masks']==args.total_masks
            assert result['cumulative_forward']==result['cumulative_adjoint']==args.total_masks*4
            np.testing.assert_array_equal(result['phase_tile_mask_counts'],
                np.bincount(np.load(root/'training_masks.npy').ravel(),minlength=16))
            release(device);row=diagnostic(args,root,device);release(device)
            combined=copy.deepcopy(read(root/'gradient_diagnostic.json'))
            combined['rows']=[row]+combined['rows']
            combined['b1_reference_note']='B1 uses corrected-intensity ordinary MSE; no unbiasedness guarantee and no U2 variance formula atB1'
            save(root/'gradient_diagnostic_with_B1.json',combined)
            plot_args=copy.copy(args);plot_args.bs=[1]+bs
            results=[read(root/f'B{b}/k4/result.json') for b in plot_args.bs]
            report(plot_args,root,results,combined)
            for name,expected in metadata['protected_original_files'].items():
                if digest(root/name)!=expected:raise RuntimeError('Original raw result changed: '+name)
            metadata.update(status='complete',completed_utc=stamp(),result=result,original_results_unchanged=True)
            save(root/'extension_B1.json',metadata)
            if not cli.no_drive_copy:copy_to_drive(root)
            status(root,'complete',research_results_complete=True,b1_reference_complete=True,
                   cloud_sync='disabled' if cli.no_drive_copy else 'not independently verified')
            print('B1_COMPLETE',result['eval_mse'],result['intensity_ratio'],flush=True)
        except Exception:
            (root/'error_B1.txt').write_text(traceback.format_exc());status(root,'error_B1',error=traceback.format_exc());raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    parser.add_argument('--no-drive-copy',action='store_true');main(parser.parse_args())
