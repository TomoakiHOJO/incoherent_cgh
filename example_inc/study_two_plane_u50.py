"""M=50 U-statistic experiments: thin amplitude, phase, or both planes.

Profiles equivalent FFT batch sizes once, then runs only the requested
conditions. Progress/checkpoints, final comparisons and Drive copy are automatic.
"""
import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from example_inc.study_phase_u_statistic import save,read,status,stamp,metadata,copy_to_drive
from example_inc.study_phase_intensity_losses import evaluate,waves,draw_mask
from example_inc.compare_two_plane_subsampling_study import write_csv
from optics.incoherent import projected_step
from optics.phase_utils import make_initial_phase
from optics.incoherent_phase_estimators import residual_u_statistic
from optics.incoherent_two_plane_estimators import TwoPlaneTileIntensityEstimator

K=4
PROPAGATION="asm"
MASK_HALFWIDTH=16.
SHIFTED_FFT_BATCH=16
WAVE_BATCH_OVERRIDE=None
AMPLITUDE_BATCH_OVERRIDE=None
CASES={'amplitude_only':8000,'phase_only':8000,'both_planes':32000}
LABELS={'amplitude_only':'振幅面のみ4枚','phase_only':'位相面のみ4枚','both_planes':'両面4枚ずつ'}
PREVIOUS=ROOT/'outputs_inc/2026-11-24_u_statistic_phase_thinning'


def model():
    if PROPAGATION=='shifted':
        from optics.incoherent_shifted_estimators import ShiftedTwoPlaneTileIntensityEstimator
        return ShiftedTwoPlaneTileIntensityEstimator(256,64,633e-9,1e-5,.03,.05,device='cuda',
            mask_delta_pixels=MASK_HALFWIDTH,fft_batch=SHIFTED_FFT_BATCH)
    return TwoPlaneTileIntensityEstimator(256,64,633e-9,1e-5,.03,.05,device='cuda')


def ids_for(case,g1,g2,m=50):
    a=[draw_mask(g1,K) for _ in range(m)] if case!='phase_only' else None
    p=[draw_mask(g2 if case=='both_planes' else g1,K) for _ in range(m)] if case!='amplitude_only' else None
    return a,p


def estimates(optics,a,p,w,ids,batch,wave_batch=None):
    if wave_batch is not None:
        return optics.estimates_checkpointed(a,p,w,amplitude_ids=ids[0],phase_ids=ids[1],amplitude_batch=batch,wave_batch=wave_batch)
    return optics.estimates(a,p,w,amplitude_ids=ids[0],phase_ids=ids[1],amplitude_batch=batch)


def setup(root):
    root.mkdir(parents=True,exist_ok=True)
    if (root/'config.json').exists():
        cfg=read(root/'config.json')
        expected=dict(cases=CASES,training_wavefronts=50,k=K,training_propagation=PROPAGATION,
            requested_wave_batch=WAVE_BATCH_OVERRIDE,requested_amplitude_batch=AMPLITUDE_BATCH_OVERRIDE)
        for key,value in expected.items():
            default='asm' if key=='training_propagation' else None
            if cfg.get(key,default)!=value:raise ValueError(f'Existing config differs at {key}; use a new output directory')
        if PROPAGATION=='shifted' and (cfg['mask_halfwidth']!=MASK_HALFWIDTH or cfg['shifted_fft_batch']!=SHIFTED_FFT_BATCH):
            raise ValueError('Existing shifted mask/batch differs; use a new output directory')
        return
    cfg=dict(metadata(),n=256,t=64,k=K,training_wavefronts=50,cases=CASES,
        training_propagation=PROPAGATION,
        requested_wave_batch=WAVE_BATCH_OVERRIDE,requested_amplitude_batch=AMPLITUDE_BATCH_OVERRIDE,
        mask_halfwidth=MASK_HALFWIDTH if PROPAGATION=='shifted' else None,
        shifted_fft_batch=SHIFTED_FFT_BATCH if PROPAGATION=='shifted' else None,
        optical_model=('tiled shifted ASM/shifted ASM; full screen at both stages; cached selected tile-transfer grids; soft mask, boundary0.5, Nyquist averaging, tile padding2'
                       if PROPAGATION=='shifted' else 'ordinary ASM/ASM; full-window2D FFTs; padding2; no frequency window'),
        propagation_count_unit='One full-field application or adjoint. A shifted application contains multiple tile FFTs; not an individual FFT count.',
        wavelength_nm=633,pitch_um=10,zh_mm=30,z1_mm=50,
        initial_amplitude=1,amplitude_bounds=[0,4],initial_phase='random seed42',
        seeds=dict(initial=42,waves=43,masks_primary=46,masks_phase_for_both=47,evaluation=44),
        optimizer='fused Adam; .05-to-zero cosine over each case\'s full requested update budget',
        masks=f'Independent{K}-of16 masks per wavefront. Independent masks at the two planes. Overlap across masks allowed.',
        correction=f'One plane: alpha={16/K},beta={240/(K*(K-1))}. Both: tensor-product inclusion weights, not a global gain.',
        both_formula=f'{(240/(K*(K-1)))**2}*Qtotal +{(16/K-240/(K*(K-1)))*240/(K*(K-1))}*(Qsame_amplitude+Qsame_phase) +{(16/K-240/(K*(K-1)))**2}*Qsame_both',
        loss='U statistic over50 independent corrected intensity estimates; all terms differentiate; no loss/intensity clamp',
        precision='transfer phase float32; complex64 propagation; power/moment and U reductions float64',
        evaluation='full unmasked learned holograms, ordinary ASM/ASM, common independent300 waves seed44, no gain',
        execution=('checkpointed autograd in incident-wave batches; same fixed masks/waves replayed; global50-sample U loss; measured batch size' if PROPAGATION=='shifted' or WAVE_BATCH_OVERRIDE is not None or (K==8 and 'both_planes' in CASES) else 'direct autograd; measured leading-batch size'),
        checkpoint_interval=250,evaluation_interval=50,
        timing='Training wall time includes random generation, mask draws, forward/backward, finite checks and Adam; excludes evaluation/checkpoint writing.',
        memory='PyTorch allocated/reserved only, not GPU total or isolated FFT workspace. Memory is not the comparison objective.',
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),ROOT/'optics/incoherent_two_plane_estimators.py',ROOT/'optics/incoherent_sampling_moments.py',ROOT/'optics/incoherent_phase_estimators.py',ROOT/'optics/incoherent_shifted_estimators.py',ROOT/'optics/tile_grid_propagation.py',ROOT/'optics/shifted_asm.py')})
    save(root/'config.json',cfg);shutil.copyfile(PREVIOUS/'target.npy',root/'target.npy')


def probe_one(root,case,batch,wave_batch=None):
    optics=model();target=torch.tensor(np.load(root/'target.npy'),device='cuda')
    a=torch.ones_like(target).requires_grad_();p=make_initial_phase(256,'cuda','random',seed=42).requires_grad_()
    opt=torch.optim.Adam([a,p],lr=.05,fused=True)
    g=torch.Generator(device='cuda').manual_seed(9043);m1,m2=random.Random(9046),random.Random(9047)
    durations=[];sample=None
    for step in range(7):
        if step==2:torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize();started=time.perf_counter()
        ids=ids_for(case,m1,m2);w=waves(50,256,g,'cuda');opt.zero_grad(set_to_none=True)
        y=estimates(optics,a,p,w,ids,batch,wave_batch);loss=residual_u_statistic(y,target);loss.backward()
        if step==0:
            sample=(y.detach().cpu(),a.grad.detach().cpu(),p.grad.detach().cpu())
        projected_step(opt,a,p);torch.cuda.synchronize()
        if step>=2:durations.append(time.perf_counter()-started)
    out=dict(amplitude_batch=batch,wave_batch=wave_batch,status='ok',warmup=2,repeats=5,
        median_update_seconds=float(np.median(durations)),mean_update_seconds=float(np.mean(durations)),
        measured_seconds=durations,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    return out,sample


def profile(root):
    path=root/'speed_profile.json'
    if path.exists():return read(path)
    status(root,'profiling_equivalent_batch_sizes')
    profiles={}
    for case in CASES:
        rows=[];reference=None
        candidates=((1,5),(1,10),(1,20),(2,20),(4,10),(8,10)) if K==8 and case=='both_planes' else tuple((b,None) for b in ((1,2,4) if case=='both_planes' else (4,)))
        if PROPAGATION=='shifted':
            candidates=((K,1),(K,2),(K,5))
        if WAVE_BATCH_OVERRIDE is not None or AMPLITUDE_BATCH_OVERRIDE is not None:
            candidates=tuple(dict.fromkeys((AMPLITUDE_BATCH_OVERRIDE or batch,
                WAVE_BATCH_OVERRIDE if WAVE_BATCH_OVERRIDE is not None else wb) for batch,wb in candidates))
        for batch,wave_batch in candidates:
            try:
                q,values=probe_one(root,case,batch,wave_batch)
                if reference is None:reference=values;q['numerical_reference']=True
                else:
                    q['max_absolute_difference_vs_reference']=[float((x-y).abs().max()) for x,y in zip(values,reference)]
                    if PROPAGATION=='shifted':
                        # Batched float32 tile FFTs can differ by a few ulps;
                        # the inclusion weights amplify near-zero intensities.
                        # Check absolute error plus global relative L2, rather
                        # than only pointwise relative errors near zero.
                        q['relative_l2_difference_vs_reference']=[float((x-y).norm()/y.norm().clamp_min(1e-30)) for x,y in zip(values,reference)]
                        for j,(x,y) in enumerate(zip(values,reference)):
                            torch.testing.assert_close(x,y,atol=5e-6 if j==0 else 5e-9,rtol=1e-3)
                        if max(q['relative_l2_difference_vs_reference'])>2e-5:
                            raise AssertionError('Shifted batch changes exceed relative L2 tolerance')
                    else:
                        for x,y in zip(values,reference):torch.testing.assert_close(x,y,atol=5e-7,rtol=5e-4)
                rows.append(q)
            except torch.OutOfMemoryError:
                rows.append(dict(amplitude_batch=batch,wave_batch=wave_batch,status='CUDA OOM; not used'))
            finally:
                gc.collect();torch.cuda.empty_cache()
        valid=[q for q in rows if q['status']=='ok']
        if not valid:raise RuntimeError('No tested execution batch fits GPU for '+case)
        best=min(valid,key=lambda q:q['median_update_seconds'])
        profiles[case]=dict(candidates=rows,selected=best,updates=CASES[case],
            estimated_training_seconds=best['median_update_seconds']*CASES[case])
        print('PROFILE',case,profiles[case],flush=True)
    profiles['estimated_training_total_seconds']=sum(profiles[c]['estimated_training_seconds'] for c in CASES)
    save(path,profiles);return profiles


def train_case(root,case,profile):
    dest=root/case;dest.mkdir(exist_ok=True)
    if (dest/'result.json').exists():return
    budget=CASES[case];batch=profile['selected']['amplitude_batch'];wave_batch=profile['selected'].get('wave_batch')
    status(root,'optimization',condition=case,updates=budget,amplitude_batch=batch)
    optics=model();target=torch.tensor(np.load(root/'target.npy'),device='cuda')
    evaluation=waves(300,256,torch.Generator(device='cuda').manual_seed(44),'cuda')
    a=torch.ones_like(target).requires_grad_();p=make_initial_phase(256,'cuda','random',seed=42).requires_grad_()
    opt=torch.optim.Adam([a,p],lr=.05,fused=True)
    g=torch.Generator(device='cuda').manual_seed(43);m1,m2=random.Random(46),random.Random(47)
    count_a=np.zeros(16,dtype=np.int64);count_p=np.zeros(16,dtype=np.int64)
    rows=[];start=0;seconds=0.;peak=reserved=0.
    cps=root/'_checkpoints';cps.mkdir(exist_ok=True);cp=cps/(case+'.pt')
    if cp.exists():
        d=torch.load(cp,map_location='cpu',weights_only=False)
        assert d['case']==case and d['budget']==budget and d['batch']==batch and d.get('wave_batch')==wave_batch
        assert d.get('training_propagation','asm')==PROPAGATION
        with torch.no_grad():a.copy_(d['a']);p.copy_(d['p'])
        opt.load_state_dict(d['optimizer']);g.set_state(d['g']);m1.setstate(d['m1']);m2.setstate(d['m2'])
        rows=d['rows'];start=d['step'];seconds=d['seconds'];count_a=d['count_a'];count_p=d['count_p']
        peak=d['peak'];reserved=d['reserved'];optics.counts=d['counts']
    running=torch.zeros(3,device='cuda');window=0
    def record(step):
        torch.cuda.reset_peak_memory_stats()
        image,mse=evaluate(optics,a,p,evaluation,target)
        summary=(running/max(window,1)).detach().cpu().tolist()
        counts=optics.counts.get('training',{})
        row=dict(updates=step,eval_mse=mse,mean_intensity=float(image.mean()),intensity_ratio=float(image.mean()/target.mean()),
            training_seconds=seconds,learning_rate=opt.param_groups[0]['lr'],training_loss_window=summary[0] if window else None,
            negative_loss_fraction=summary[1] if window else None,gradient_norm_window=summary[2] if window else None,
            cumulative_propagations=sum(counts.get(key,0) for key in ('zh_forward','z1_forward','zh_adjoint','z1_adjoint'))+sum(optics.counts.get('recompute',{}).get(key,0) for key in ('zh_forward','z1_forward','zh_adjoint','z1_adjoint')),
            peak_allocated_mib=peak,peak_reserved_mib=reserved)
        rows.append(row);write_csv(dest/'history.csv',rows);save(dest/'progress.json',row)
        if step==budget:
            ka=K if case!='phase_only' else 1;kp=K if case!='amplitude_only' else 1
            assert counts['zh_forward']==counts['zh_adjoint']==step*50*ka
            assert counts['z1_forward']==counts['z1_adjoint']==step*50*ka*kp
            if case!='phase_only':assert count_a.sum()==step*50*K
            if case!='amplitude_only':assert count_p.sum()==step*50*K
            for label,tensor in dict(amplitude=a,phase=p,intensity=image,difference=image-target).items():
                np.save(dest/(label+'.npy'),tensor.detach().cpu().numpy())
            save(dest/'result.json',dict(row,status='complete',case=case,k=K,wavefronts=50,seed=42,amplitude_batch=batch,wave_batch=wave_batch,training_propagation=PROPAGATION,
                amplitude_mask_counts=count_a.tolist() if case!='phase_only' else None,
                phase_mask_counts=count_p.tolist() if case!='amplitude_only' else None,
                counts=optics.counts,completed_utc=stamp()))
        torch.cuda.reset_peak_memory_stats()
    if start==0:record(0)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();block=time.perf_counter()
    for step in range(start+1,budget+1):
        ids=ids_for(case,m1,m2)
        if ids[0] is not None:count_a+=np.bincount(np.asarray(ids[0]).ravel(),minlength=16)
        if ids[1] is not None:count_p+=np.bincount(np.asarray(ids[1]).ravel(),minlength=16)
        w=waves(50,256,g,'cuda');opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=.025*(1+math.cos(math.pi*(step-1)/(budget-1)))
        y=estimates(optics,a,p,w,ids,batch,wave_batch);loss=residual_u_statistic(y,target);loss.backward()
        if not bool(torch.isfinite(loss)&torch.isfinite(a.grad).all()&torch.isfinite(p.grad).all()):
            raise RuntimeError(f'Nonfinite {case} at{step}')
        running[0]+=loss.detach().float();running[1]+=(loss.detach()<0).float()
        running[2]+=(a.grad.square().sum()+p.grad.square().sum()).sqrt();window+=1
        projected_step(opt,a,p)
        if step%50==0 or step==budget:
            torch.cuda.synchronize();seconds+=time.perf_counter()-block
            peak=max(peak,torch.cuda.max_memory_allocated()/2**20);reserved=max(reserved,torch.cuda.max_memory_reserved()/2**20)
            record(step);running.zero_();window=0
            if step%250==0 or step==budget:
                temp=cp.with_suffix('.tmp')
                torch.save(dict(case=case,budget=budget,batch=batch,wave_batch=wave_batch,training_propagation=PROPAGATION,step=step,a=a.detach().cpu(),p=p.detach().cpu(),
                    optimizer=opt.state_dict(),g=g.get_state(),m1=m1.getstate(),m2=m2.getstate(),rows=rows,seconds=seconds,
                    count_a=count_a,count_p=count_p,peak=peak,reserved=reserved,counts=optics.counts),temp)
                temp.replace(cp)
            print(case,step,'/',budget,'MSE',rows[-1]['eval_mse'],flush=True)
            torch.cuda.synchronize();block=time.perf_counter()
    del optics,a,p,opt,evaluation,target,y,loss,w
    gc.collect();torch.cuda.empty_cache()


def report(root):
    from example_inc.summarize_hologram_sampling_study import plt
    status(root,'generating_results_and_figures')
    images=root/'images';images.mkdir(exist_ok=True);target=np.load(root/'target.npy')
    results=[];histories={}
    for case in CASES:
        q=read(root/case/'result.json');assert q['status']=='complete' and q['updates']==CASES[case]
        image=np.load(root/case/'intensity.npy');a=np.load(root/case/'amplitude.npy');p=np.load(root/case/'phase.npy')
        assert all(x.shape==(256,256) and np.isfinite(x).all() for x in (a,p,image)) and a.min()>=0 and a.max()<=4
        assert abs(float(((image-target)**2).mean())-q['eval_mse'])<1e-7
        results.append({k:q[k] for k in ('case','updates','wavefronts','eval_mse','intensity_ratio','training_seconds','peak_allocated_mib','peak_reserved_mib','amplitude_batch','cumulative_propagations')})
        import csv
        with (root/case/'history.csv').open() as f:histories[case]=list(csv.DictReader(f))
    write_csv(root/'summary.csv',results);save(root/'summary.json',results)
    fig,axs=plt.subplots(2,len(CASES)+1,figsize=(3.3*(len(CASES)+1),7.5),squeeze=False)
    for col,case in enumerate([None,*CASES]):
        image=target if case is None else np.load(root/case/'intensity.npy')
        label='ターゲット' if case is None else LABELS[case]+f'\nMSE={read(root/case/"result.json")["eval_mse"]:.6f}'
        axs[0,col].imshow(image,cmap='gray',vmin=0,vmax=1);axs[0,col].set_title(label,fontsize=12)
        if case is not None:axs[1,col].imshow(image-target,cmap='coolwarm',vmin=-.6,vmax=.6)
    for ax in axs.flat:ax.axis('off')
    fig.suptitle('M=50 U統計量。'+ '、'.join(f'{LABELS[c]} {CASES[c]}更新' for c in CASES)+'。全ホログラム300波面評価。',fontsize=12)
    fig.tight_layout();fig.savefig(images/'01_reconstruction_and_difference.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,len(CASES),figsize=(max(5,3.7*len(CASES)),7),squeeze=False)
    for col,case in enumerate(CASES):
        axs[0,col].imshow(np.load(root/case/'amplitude.npy'),cmap='gray',vmin=0,vmax=4);axs[0,col].set_title(LABELS[case])
        axs[1,col].imshow(np.load(root/case/'phase.npy')%(2*np.pi),cmap='twilight',vmin=0,vmax=2*np.pi)
    for ax in axs.flat:ax.axis('off')
    fig.suptitle('振幅0黒〜4白（上）、位相0〜2π（下）。');fig.tight_layout();fig.savefig(images/'02_holograms.png',dpi=180);plt.close(fig)
    for index,(x,y) in enumerate([('updates','eval_mse'),('training_seconds','eval_mse'),('cumulative_propagations','eval_mse'),('updates','intensity_ratio')],3):
        fig,ax=plt.subplots(figsize=(10,5.5))
        for case in CASES:
            h=histories[case];ax.plot([float(q[x]) for q in h],[float(q[y]) for q in h],label=LABELS[case])
        if y=='eval_mse':ax.set_yscale('log')
        else:ax.axhline(1,color='black',ls='--',lw=.8)
        ax.set_xlabel({'updates':'更新回数','training_seconds':'累積学習時間（秒）','cumulative_propagations':'累積伝播回数（順伝播＋随伴）'}[x]);ax.set_ylabel('全タイル再生MSE' if y=='eval_mse' else '平均再生強度比')
        ax.legend();ax.grid(alpha=.15);fig.tight_layout();fig.savefig(images/f'{index:02d}_{x}_{y}.png',dpi=170);plt.close(fig)
    text=['# U統計量M=50：振幅面・位相面・両面の間引き','',
        f'N256/T64、位相random42、振幅1（制約0〜4）、λ633nm、10µm、Zh30mm/Z1 50mm、padding2。学習伝播：{PROPAGATION}/{PROPAGATION}。' + (f'ソフトマスク半幅{MASK_HALFWIDTH}、境界0.5、Nyquist端点補正あり。出力は全面（C方式ではない）。' if PROPAGATION=='shifted' else '周波数マスクなし。'),
        f'1更新は合計50波面。各波面に独立な{K}-of16マスクを使用。両面では2面のマスクも独立。全標本のU損失を微分してから1回だけAdam更新。',
        f'更新回数：{CASES}。学習率0.05から各条件の最終更新で0へcosine減衰。初期seed42・波面43・マスク46（両面の位相は47）。',
        f'片面は自己項{16/K}・干渉項{240/(K*(K-1))}。両面は2軸の包含確率の積で補正する（config.jsonのboth_formula）。',
        '光学計算はcomplex64、伝播位相float32。パワーとモーメント、U損失の累積のみfloat64。負の推定強度・損失は非負化しない。',
        'autograd実行方法はconfig.jsonとspeed_profile.json参照。checkpoint時も同一マスク・波面を再利用し、全50標本のU損失を計算する。再計算も伝播回数と学習時間に含む。学習時の伝播方法はconfig.jsonのtraining_propagationに記録。shiftedでは既存の伝達関数・タイルFFT計算を再利用。',
        '評価は両ホログラムとも間引かず全16タイル・通常ASM/ASM・共通独立300波面（seed44）。強度補正・再正規化なし。', '',
        '|条件|更新回数|MSE|平均強度比|学習時間 秒|','|---|---|---|---|---|']
    for q in results:text.append(f'|{LABELS[q["case"]]}|{q["updates"]}|{q["eval_mse"]:.8f}|{q["intensity_ratio"]:.6f}|{q["training_seconds"]:.1f}|')
    text += ['', '単一seedの結果。異なるk・更新数との比較は同じ計算予算ではない。時間は評価・checkpoint保存を除く。',
        '小規模な全マスク平均・勾配の検証はtests/test_incoherent_*estimators.py。実測バッチ選択と推定時間はspeed_profile.json。環境・Git commit・未コミット状態・ソースハッシュはconfig.json。',
        '画像は01再生像/符号付き差分（±0.6）、02ホログラム（振幅0〜4、位相2π折り返し）、03〜06履歴。MSEは表示範囲で切り詰める前の値。',
        '計算環境：Windows WSL2 Ubuntu、RTX3070Ti8GB。rawデータは各条件のnpy/json/csv。最終ファイルだけDriveへコピーし、checkpointはローカルに保持。',
        '同じ実行コマンドで再開可能。既存の完了条件・プロファイルは再実行しない。cloud同期の独立確認状態はdrive_copy_status.json。']
    (root/'README.md').write_text('\n'.join(text)+'\n')


def main(args):
    os.chdir(ROOT);torch.set_num_threads(4);root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            setup(root);profiles=profile(root)
            if args.profile_only:status(root,'profile_complete');return
            for case in CASES:train_case(root,case,profiles[case])
            report(root)
            if not args.no_drive_copy:copy_to_drive(root)
            status(root,'complete',research_results_complete=True,cloud_sync='copy disabled by option' if args.no_drive_copy else 'not independently verified')
        except Exception:
            (root/'error.txt').write_text(traceback.format_exc());status(root,'error',error=traceback.format_exc());raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    parser.add_argument('--profile-only',action='store_true')
    parser.add_argument('--k',type=int,choices=(2,4,8),default=4)
    parser.add_argument('--cases',nargs='+',choices=tuple(CASES),default=list(CASES))
    parser.add_argument('--updates',type=int,help='Override update budget for each selected case')
    parser.add_argument('--propagation',choices=('asm','shifted'),default='asm',help='Training at both stages; evaluation always ASM/ASM')
    parser.add_argument('--mask-halfwidth',type=float,default=16.,help='Soft-mask half-width in phase-gradient/pitch units; T/4=16 here')
    parser.add_argument('--shifted-fft-batch',type=int,default=16,help='Leading source-tile batch in selected shifted propagation')
    parser.add_argument('--wave-batch',type=int,help='Fixed activation-checkpoint wave batch; U loss still combines all50 waves')
    parser.add_argument('--amplitude-batch',type=int,help='Fixed leading amplitude-tile batch')
    parser.add_argument('--no-drive-copy',action='store_true',help='Keep results local only')
    args=parser.parse_args()
    for name in ('wave_batch','amplitude_batch','shifted_fft_batch','mask_halfwidth'):
        value=getattr(args,name)
        if value is not None and (not math.isfinite(value) or value<=0):parser.error('--'+name.replace('_','-')+' must be positive')
    PROPAGATION=args.propagation;MASK_HALFWIDTH=args.mask_halfwidth;SHIFTED_FFT_BATCH=args.shifted_fft_batch
    WAVE_BATCH_OVERRIDE=args.wave_batch;AMPLITUDE_BATCH_OVERRIDE=args.amplitude_batch
    if args.updates is not None and args.updates<2:parser.error('--updates must be >=2')
    K=args.k
    CASES={case:args.updates if args.updates is not None else CASES[case] for case in args.cases}
    LABELS={case:label.replace('4枚',f'{K}枚') for case,label in LABELS.items()}
    main(args)
