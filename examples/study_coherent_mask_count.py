"""Self/cross corrected intensity + second-order U loss: fixed mask budget.

Preflight, fixed-hologram gradient diagnostics, timing, optimization, reports,
checkpoints and final Drive copy run without interactive supervision.
"""
import argparse
import copy
import csv
import fcntl
import gc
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
from optics.coherent_sampling import CoherentTileMaskEstimator
from optics.incoherent_phase_estimators import residual_u_statistic
from optics.image_utils import load_target_intensity
from optics.phase_utils import make_initial_phase
from diagnostics.probe_phase_estimator_variance import Moments
from examples.study_coherent_phase_thinning import run_case, digest, sync
from example_inc.study_phase_u_statistic import save, read, status, stamp, copy_to_drive
from example_inc.compare_two_plane_subsampling_study import write_csv


def release(device):
    gc.collect()
    if device.type == 'cuda':torch.cuda.empty_cache()


def model(args, device):
    return CoherentTileMaskEstimator(args.n,args.tile,z=args.z1,device=device,
        wavelength=args.wavelength,pitch=args.pitch,propagation='asm',field_batch=args.field_batch)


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
    full=optics._propagate(optics.field(phase,scale))
    mean_intensity=full.abs().square().to(torch.float64)
    residual=mean_intensity-target
    def gradient(loss, retain=False):
        return torch.cat([g.flatten() for g in torch.autograd.grad(loss,(phase,scale),retain_graph=retain)])
    truth=gradient(residual.square().mean(),True).detach()
    masks=np.asarray([mask_rows(random.Random(args.seed+20000+trial),max(args.bs))
                      for trial in range(args.trials)],dtype=np.int16)
    np.save(root/'diagnostic_masks.npy',masks)
    v1_samples,v2_samples=Moments(),Moments()
    rows=[];vectors={'true_gradient':truth.cpu().numpy()}
    for b in args.bs:
        moments=Moments();raw=[];errors=[];cosines=[]
        for trial in range(args.trials):
            estimates=optics.corrected_intensity_estimates(phase,masks[trial,:b],scale,share_tile_fields=False)
            loss=residual_u_statistic(estimates,target)
            g=gradient(loss,retain=b==2).detach()
            if not bool(torch.isfinite(g).all()):raise RuntimeError('Nonfinite diagnostic gradient')
            moments.add(g);raw.append(g.cpu().numpy())
            errors.append(float((g-truth).double().square().sum()))
            cosines.append(float(torch.dot(g,truth)/(g.norm()*truth.norm()).clamp_min(1e-30)))
            if b==2:
                # Conditional Hoeffding projections of the *gradient kernel*.
                # Both corrected and full intensity branches differentiate.
                first=gradient(((estimates[0]-target)*residual).mean(),True).detach()
                second=gradient(((estimates[1]-target)*residual).mean(),True).detach()
                v1_samples.add(first-truth);v1_samples.add(second-truth)
                v2_samples.add(g-first-second+truth)
            del estimates,loss,g
        variance=moments.variance()
        row=dict(independent_masks=b,trials=args.trials,gradient_covariance_trace=float(variance.sum()),
            phase_covariance_trace=float(variance[:-1].sum()),log_amplitude_variance=float(variance[-1]),
            mean_squared_gradient_error=float(np.mean(errors)),mean_gradient_error_l2=float((moments.mean-truth).norm()),
            relative_mean_gradient_error=float((moments.mean-truth).norm()/truth.norm()),
            mean_cosine_similarity=float(np.mean(cosines)),std_cosine_similarity=float(np.std(cosines,ddof=1)),
            per_trial_squared_error=errors,per_trial_cosine_similarity=cosines)
        rows.append(row);vectors[f'B{b}']=np.asarray(raw)
        print('DIAGNOSTIC',b,row['gradient_covariance_trace'],flush=True)
    v1=float(v1_samples.variance().sum());v2=float(v2_samples.variance().sum())
    for row in rows:
        b=row['independent_masks'];row['theory_variance']=4*v1/b+2*v2/(b*(b-1))
        row['measured_over_theory']=row['gradient_covariance_trace']/row['theory_variance']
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


def reference_search(root, args):
    path=root/'saved_reference_search.json'
    if path.exists():return read(path)
    accepted=[];searched=[]
    for config in (ROOT/'outputs').rglob('config.json'):
        if root in config.parents:continue
        try:cfg=read(config)
        except Exception:continue
        settings=cfg.get('settings',{})
        if settings.get('n')==args.n and settings.get('tile')==args.tile and settings.get('z1')==args.z1:
            searched.append(str(config))
            if settings.get('seed')!=args.seed or settings.get('lr')!=args.lr:continue
            if not (config.parent/'initial_phase.npy').exists() or not (config.parent/'target.npy').exists():continue
            if digest(config.parent/'initial_phase.npy')!=digest(root/'initial_phase.npy'):continue
            if digest(config.parent/'target.npy')!=digest(root/'target.npy'):continue
            for result in config.parent.glob('k*/result.json'):
                q=read(result)
                full=q.get('retained_tiles')==16 and settings.get('propagation','asm')=='asm'
                legacy=q.get('independent_masks')==1 and q.get('loss_method')=='ordinary_mse'
                if q.get('status')=='complete' and (full or legacy):
                    accepted.append(dict(source=str(result),result=q,config=str(config),
                        label='保存済み参考：全タイル通常ASM' if full else '保存済み参考：1マスクMSE（不偏性なし）'))
    out=dict(accepted=accepted,matching_configurations=searched,
        status='compatible saved references found' if accepted else 'no compatible completed single-mask ordinary-MSE or unmasked coherent reference found locally',
        excluded='Incoherent/two-plane or z!=5cm memory benchmarks; no additional long baseline run was performed')
    save(path,out);return out


def report(args,root,results,diagnostic):
    from example_inc.summarize_hologram_sampling_study import plt
    from matplotlib import ticker
    status(root,'generating_figures')
    dest=root/'images';dest.mkdir(exist_ok=True)
    references=reference_search(root,args)
    reference_curves=[]
    for reference in references['accepted']:
        folder=Path(reference['source']).parent
        if (folder/'history.csv').exists():
            with (folder/'history.csv').open() as f:
                reference_curves.append((reference,list(csv.DictReader(f))))
    histories={}
    for b in args.bs:
        with (root/f'B{b}/k4/history.csv').open() as f:histories[b]=list(csv.DictReader(f))
    colors={1:'#8C564B',2:'#245B85',4:'#C46A21',8:'#267760',16:'#914C92',32:'#000000'}
    has_b1 = 1 in args.bs
    def condition_label(b):
        return f'B=1・補正MSE参考（{args.total_masks:,}更新）' if b==1 else f'B={b}、{args.total_masks//b:,}更新'
    summaries=[dict(independent_masks=b,**{key:q[key] for key in ['updates','eval_mse','intensity_ratio',
        'amplitude','cumulative_masks','cumulative_forward','cumulative_adjoint','cumulative_propagations',
        'training_seconds','peak_allocated_mib','peak_reserved_mib']},
        loss_method=q.get('loss_method','corrected_u2'),gradient_unbiased=b>=2) for b,q in zip(args.bs,results)]
    write_csv(root/'summary.csv',summaries);save(root/'summary.json',summaries)
    for x,title,name in [('updates','更新回数','01_mse_vs_updates'),
                         ('cumulative_propagations','累積伝播回数（順伝播＋随伴）','02_mse_vs_propagations'),
                         ('training_seconds','累積学習時間（秒）','03_mse_vs_time'),
                         ('cumulative_masks','累積マスク数','04_mse_vs_masks')]:
        fig,ax=plt.subplots(figsize=(11,6.5))
        for b in args.bs:
            rows=histories[b];ax.plot([float(q[x]) for q in rows],[float(q['eval_mse']) for q in rows],
                                     color=colors[b],label=condition_label(b),ls='--' if b==1 else '-')
        for reference,rows in reference_curves:
            if rows and all(q.get(x) not in ('',None) for q in rows):
                ax.plot([float(q[x]) for q in rows],[float(q['eval_mse']) for q in rows],
                        ls='--',color='#666666',label=reference['label']+'（予算別）')
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10,subs=(1,2,5)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v,_:f'{v:.3g}'))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel(title);ax.set_ylabel('全16タイル・通常ASM再生MSE');ax.grid(alpha=.15)
        ax.set_title('コヒーレント：自己項・干渉項補正＋2次U統計量'+('／B=1はMSE参考' if has_b1 else ''))
        handles,labels=ax.get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,fontsize=10,frameon=False)
        fig.tight_layout(rect=(0,.19,1,1));fig.savefig(dest/(name+'.png'),dpi=170);plt.close(fig)
    for key,label,name in [('eval_mse','最終再生MSE','05_final_mse_vs_B'),
                           ('peak_allocated_mib','ピークGPU allocated（MiB）','07_peak_memory_vs_B')]:
        fig,ax=plt.subplots(figsize=(9,5.5));values=[q[key] if q[key] is not None else float('nan') for q in summaries]
        ax.plot(args.bs,values,'o-',color='#245B85');ax.set_xscale('log',base=2)
        if key=='eval_mse':
            for reference in references['accepted']:
                ax.axhline(reference['result']['eval_mse'],ls='--',color='#666666',label=reference['label']+'（予算別）')
            if references['accepted']:ax.legend(fontsize=10)
        ax.set_xticks(args.bs,labels=[str(b) for b in args.bs]);ax.set_xlabel('独立マスク数 B');ax.set_ylabel(label)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(alpha=.15);fig.tight_layout();fig.savefig(dest/(name+'.png'),dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    unbiased_rows=[q for q in diagnostic['rows'] if q['independent_masks']>=2]
    xs=[q['independent_masks'] for q in unbiased_rows]
    ax.loglog(xs,[q['gradient_covariance_trace'] for q in unbiased_rows],'o-',label=f'U統計量・実測（各{args.trials}試行）')
    ax.loglog(xs,[q['theory_variance'] for q in unbiased_rows],'s--',label='4V1/B + 2V2/[B(B−1)]（B≥2）')
    if has_b1:
        q=next(q for q in diagnostic['rows'] if q['independent_masks']==1)
        ax.scatter([1],[q['gradient_covariance_trace']],color=colors[1],marker='x',s=80,label='B=1：補正MSE参考（勾配は不偏でない）')
    ax.set_xscale('log',base=2);ax.set_xticks(args.bs,labels=[str(b) for b in args.bs])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel('独立マスク数 B');ax.set_ylabel('全パラメータの勾配共分散trace')
    ax.legend();ax.grid(alpha=.15);ax.set_title('固定初期ホログラム。V1・V2も有限試行で推定。')
    fig.tight_layout();fig.savefig(dest/'06_gradient_variance_vs_B.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    for b in args.bs:
        rows=histories[b];ax.plot([float(q['cumulative_propagations']) for q in rows],
                                  [float(q['learning_rate']) for q in rows],label=condition_label(b),color=colors[b],ls='--' if b==1 else '-')
    ax.set_xlabel('累積伝播回数（順伝播＋随伴）');ax.set_ylabel('学習率');ax.grid(alpha=.15)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,fontsize=10,frameon=False)
    fig.tight_layout(rect=(0,.19,1,1));fig.savefig(dest/'08_learning_rate_vs_propagations.png',dpi=170);plt.close(fig)
    target=np.load(root/'target.npy');fig,axs=plt.subplots(2,len(args.bs)+1,figsize=(3.3*(len(args.bs)+1),7.5),squeeze=False)
    axs[0,0].imshow(target,cmap='gray',vmin=0,vmax=1);axs[0,0].set_title('ターゲット')
    axs[1,0].text(.5,.5,'差分：再生−target\n表示 ±0.6',ha='center',va='center',transform=axs[1,0].transAxes)
    for col,(b,q) in enumerate(zip(args.bs,results),1):
        image=np.load(root/f'B{b}/k4/intensity.npy');assert abs(float(((image-target)**2).mean())-q['eval_mse'])<1e-6
        axs[0,col].imshow(image,cmap='gray',vmin=0,vmax=1);axs[0,col].set_title(f'B={b}'+('（MSE参考）' if b==1 else '')+f'\nMSE={q["eval_mse"]:.6f}')
        axs[1,col].imshow(image-target,cmap='coolwarm',vmin=-.6,vmax=.6)
    for ax in axs.flat:ax.axis('off')
    fig.suptitle(f'N={args.n}, T={args.tile}, k=4, z1=5cm。全16タイル・通常ASM評価。',fontsize=13)
    fig.tight_layout();fig.savefig(dest/'09_reconstructions_and_differences.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,len(args.bs),figsize=(3.5*len(args.bs),4),squeeze=False)
    for ax,b,q in zip(axs.flat,args.bs,results):
        ax.imshow(np.load(root/f'B{b}/k4/phase.npy')%(2*np.pi),cmap='twilight',vmin=0,vmax=2*np.pi)
        ax.set_title(f'B={b}、振幅倍率{q["amplitude"]:.3f}');ax.axis('off')
    fig.tight_layout();fig.savefig(dest/'10_phase_holograms.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5.5))
    rows=diagnostic['rows']
    axs[0].loglog(args.bs,[math.sqrt(q['mean_squared_gradient_error']) for q in rows],'o-')
    axs[0].set_ylabel('真の勾配に対するRMS推定誤差')
    axs[1].plot(args.bs,[q['mean_cosine_similarity'] for q in rows],'o-')
    axs[1].set_xscale('log',base=2);axs[1].set_ylabel('真の勾配との平均cosine similarity')
    for ax in axs:
        ax.set_xticks(args.bs,labels=[str(b) for b in args.bs]);ax.set_xlabel('独立マスク数 B');ax.grid(alpha=.15)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
    fig.tight_layout();fig.savefig(dest/'11_gradient_error_and_cosine.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    for field,label in [('phase_covariance_trace','位相の勾配分散trace'),('log_amplitude_variance','全体振幅log倍率の勾配分散')]:
        ax.loglog(args.bs,[q[field] for q in rows],'o-',label=label)
    ax.set_xscale('log',base=2);ax.set_xticks(args.bs,labels=[str(b) for b in args.bs])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel('独立マスク数 B');ax.set_ylabel('勾配分散')
    ax.legend();ax.grid(alpha=.15);fig.tight_layout();fig.savefig(dest/'12_gradient_variance_components.png',dpi=170);plt.close(fig)
    best_variance=min(unbiased_rows,key=lambda q:q['gradient_covariance_trace'])['independent_masks']
    best_mse=min((q for q in summaries if q['independent_masks']>=2),key=lambda q:q['eval_mse'])['independent_masks']
    save(root/'conclusions.json',dict(lowest_measured_variance_b=best_variance,lowest_final_mse_b=best_mse,
        same_condition=best_variance==best_mse,single_seed=True,
        variance_scope=f'fixed initial hologram, {args.trials} trials; no claim about all training stages',
        b1_reference_included=has_b1,lowest_final_mse_including_reference_b=min(summaries,key=lambda q:q['eval_mse'])['independent_masks']))
    lines=['# コヒーレントCGH：独立マスク数と最適化性能','',
        f'N={args.n}, T={args.tile}, k=4/16, z1=5cm, 通常ASM, 633nm, 10µm, padding2。固定コヒーレント照明。',
        '初期位相CPU seed42・全体振幅倍率1、位相とlog_amplitudeを最適化。Adam0.05→0 cosineを各条件の最終更新に合わせる。',
        '自己項alpha4・干渉項beta20で補正した強度を使用。B≥2の損失は独立残差の2次U統計量。4次U統計量は使用しない。',
        '全項を微分し、全Bマスクの処理後にAdamを1回だけ更新する。負の推定強度・損失はclampしない。',
        f'B={args.bs}。各条件の累積マスク数={args.total_masks}。同じ順序の独立マスク列をB個ずつグループ化する。',
        f'マスク間で波面を使い回さず、各条件とも学習の順伝播{4*args.total_masks}回・随伴{4*args.total_masks}回を実行した（budget_validation.json）。',
        '伝播1回は1入力タイルだけを残した全画面ASM。FFTはpadding後2N×2Nであり、T×T FFTではない。評価用の伝播は学習予算に含めない。',
        '学習率は更新ごとのcosine。履歴に累積マスク数・実際の伝播数・適用学習率を保存。Bごとの個別調整なし。',
        f'勾配診断は固定初期ホログラムで各{args.trials}試行。ベクトルは全位相画素とlog_amplitude。共分散traceはddof1で、座標の正規化なし。',
        'V1,V2はB2の条件付き勾配カーネルから推定し、実測曲線へのフィットで合わせていない。有限試行のため理論曲線・実測値とも不確かさがある。',
        f'最小の実測分散：B={best_variance}。最終MSE最小：B={best_mse}。一致={best_variance==best_mse}。単一seed・固定1状態の診断として解釈する。',
        '同条件の保存済み参照：'+references['status'],
        ('B=1は新たに追加した参考条件。1マスクの補正強度に通常MSEを適用し、全タイルMSEの勾配の不偏性は保証しない。2次U統計量とその分散理論式はB=1では定義されない。条件・実行履歴はextension_B1.json。' if has_b1 else '追加の長時間ベースライン実験は行っていない。')+'過去の4次U統計量結果を1マスクMSEとして流用しない。',
        'allocated/reservedはPyTorch指標。追跡されるFFT割当も含むが、GPU全体やcuFFT workspace単独の測定ではない。',
        '画像01〜04：MSE履歴、05：最終MSE対B、06：勾配分散、07：ピークallocated、08：学習率、09：再生像と差分、10：位相ホログラム。',
        '元配列・履歴・結果はB別/k4。診断の生勾配はdiagnostic_gradients.npz。設定・seed・環境・Git・ソースhashはconfig.json。',
        '同じコマンドでcheckpointから再開。最終ファイルだけDriveへコピーし、checkpointはローカルに残す。cloud同期は別途確認が必要。','',
        '|B|更新|MSE|強度比|振幅倍率|学習秒|ピークMiB|','|---|---|---|---|---|---|---|']
    lines.extend(f'|{q["independent_masks"]}|{q["updates"]}|{q["eval_mse"]:.8f}|{q["intensity_ratio"]:.6f}|{q["amplitude"]:.6f}|{q["training_seconds"]:.2f}|{q["peak_allocated_mib"]}|' for q in summaries)
    (root/'README.md').write_text('\n'.join(lines)+'\n')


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
