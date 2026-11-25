"""Resumable one-command U-statistic study; no interactive progress monitoring.

Preflight, a fixed 16-trial diagnostic, only two new optimization conditions,
historical-data aggregation, figures and final Drive copying run in sequence.
"""
import argparse
import csv
import fcntl
import gc
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diagnostics.probe_phase_estimator_variance import Moments
from example_inc.compare_two_plane_subsampling_study import metadata, write_csv
from example_inc.study_phase_intensity_losses import make_model, evaluate, draw_mask, waves, SOURCE
from optics.incoherent import projected_step
from optics.incoherent_phase_estimators import independent_residual_product, residual_u_statistic
from optics.phase_utils import make_initial_phase

PREVIOUS = ROOT/'outputs_inc/2026-11-24_incoherent_phase_intensity_loss_study'
SETTINGS = dict(n=256, t=64, k=4, initial_seed=42, wave_seed=43, mask_seed=46,
    evaluation_seed=44, evaluation_wavefronts=300, evaluation_interval=50,
    checkpoint_interval=250, trials=16, cosine_horizon=8000,
    conditions={'IV_A': dict(wavefronts=30, updates=8000),
                'IV_B': dict(wavefronts=100, updates=2400)},
    optical_model='ordinary ASM/ASM; no frequency mask; f32 transfer phase and complex64 fields',
    geometry=dict(wavelength_nm=633, pitch_um=10, zh_mm=30, z1_mm=50, padding=2),
    amplitude_bounds=[0, 4], initial_amplitude=1,
    optimizer='fused Adam; lr=.05 cosine to zero at update8000; betas .9/.999, eps1e-8',
    loss='ordered off-diagonal U statistic / B(B-1) / pixel count; float64 reduction only',
    masks='one independent uniform k-subset per wavefront; overlap across masks allowed',
    differentiation='direct autograd; recompute disabled; all sample contributions before one Adam step')


def stamp():return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temp.replace(path)


def read(path):return json.loads(path.read_text())


def status(root, stage, **extra):
    save(root/'status.json', dict(stage=stage, updated_utc=stamp(), pid=os.getpid(), **extra))


def hashes():
    paths = [Path(__file__), ROOT/'optics/incoherent_phase_estimators.py',
        ROOT/'optics/incoherent_sampling_moments.py', ROOT/'optics/propagation.py',
        ROOT/'example_inc/study_phase_intensity_losses.py',
        ROOT/'tests/test_incoherent_u_statistic.py']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def setup(root):
    root.mkdir(parents=True, exist_ok=True)
    if (root/'config.json').exists():
        assert read(root/'config.json')['settings'] == SETTINGS, 'Existing study settings differ'
    else:
        cfg = dict(metadata(), settings=SETTINGS, source_sha256_u_study=hashes(),
            started_utc=stamp(), historical_study=str(PREVIOUS), independent_optimization_seeds=[42],
            evaluation='full unmasked learned holograms, ordinary ASM/ASM, fixed independent300 waves; no gain or clamp',
            budget='30*8000 == 100*2400; each U step counts 2*B*(1+k) forward+adjoint propagations',
            schedule_caveat='IV_B and reused III_B prefix both stop at2400 while cosine horizon remains8000; learning rate has not reached zero',
            no_recompute='Direct batched autograd; therefore replay is not used and no recompute RNG matching claim is needed',
            memory='PyTorch max_memory_allocated and max_memory_reserved separately; retained300 evaluation waves included; not NVML GPU total or isolated FFT workspace',
            timing='Training wall time includes wave/mask generation and checks, excludes evaluations and checkpoint serialization; resumed curves exclude discarded steps after the last checkpoint')
        save(root/'config.json', cfg)
        shutil.copyfile(PREVIOUS/'target.npy', root/'target.npy')
    save(root/'latest_source_hashes.json', hashes())


def preflight(root):
    if (root/'preflight.json').exists():return
    status(root, 'preflight')
    cmd = [sys.executable, '-m', 'pytest', 'tests/test_incoherent_u_statistic.py',
           'tests/test_incoherent_phase_estimators.py', 'tests/test_incoherent_sampling_moments.py', '-q']
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    (root/'tests.log').write_text(result.stdout+result.stderr)
    if result.returncode:raise RuntimeError('Numerical tests failed; see tests.log')
    model = make_model(); target = torch.tensor(np.load(root/'target.npy'), device='cuda')
    a = torch.ones_like(target).requires_grad_()
    p = make_initial_phase(256, 'cuda', 'random', seed=42).requires_grad_()
    w = waves(100, 256, torch.Generator(device='cuda').manual_seed(4043), 'cuda')
    rng = random.Random(4046); ids = [draw_mask(rng, 4) for _ in range(100)]
    torch.cuda.reset_peak_memory_stats()
    estimates = model.estimates_independent_masks(a, p, w, ids)
    loss = residual_u_statistic(estimates, target); loss.backward(); torch.cuda.synchronize()
    assert torch.isfinite(loss) and torch.isfinite(a.grad).all() and torch.isfinite(p.grad).all()
    counts = model.counts['training']
    assert counts['zh_forward'] == counts['zh_adjoint'] == 100
    assert counts['z1_forward'] == counts['z1_adjoint'] == 400
    save(root/'preflight.json', dict(tests=result.stdout.strip(), gpu_wavefronts=100,
        loss=float(loss.detach()), amplitude_gradient_norm=float(a.grad.norm()),
        phase_gradient_norm=float(p.grad.norm()), counts=counts,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        recompute_used=False, completed_utc=stamp()))
    del model, target, a, p, w, estimates, loss
    gc.collect(); torch.cuda.empty_cache()


def diagnostic(root):
    if (root/'gradient_variance.json').exists():return
    status(root, 'fixed_hologram_gradient_variance', trials=16)
    model = make_model()
    a = torch.tensor(np.load(SOURCE/'full_amplitude.npy'), device='cuda', requires_grad=True)
    p = torch.tensor(np.load(SOURCE/'full_phase.npy'), device='cuda', requires_grad=True)
    target = torch.tensor(np.load(root/'target.npy'), device='cuda')
    g = torch.Generator(device='cuda').manual_seed(2043); rng = random.Random(2046)
    names = ('shared2_product', 'independent30_product', 'independent30_u')
    stats = {name:Moments() for name in names}; losses = {name:[] for name in names}
    masks = []; started = time.perf_counter()
    for trial in range(16):
        w = waves(30, 256, g, 'cuda'); ids = [draw_mask(rng, 4) for _ in range(30)]; masks.append(ids)
        loss, _ = model.objective(a, p, w[:15], target, ids[0], method='pair_cross',
                                  second_waves=w[15:], second_ids=ids[15])
        grads = torch.autograd.grad(loss, (a, p))
        stats[names[0]].add(torch.stack(grads)); losses[names[0]].append(float(loss.detach()))
        estimates = model.estimates_independent_masks(a, p, w, ids)
        pair = independent_residual_product(estimates[:15].mean(0), estimates[15:].mean(0), target)
        u = residual_u_statistic(estimates, target)
        for name, obj, retain in [(names[1], pair, True), (names[2], u, False)]:
            grads = torch.autograd.grad(obj, (a, p), retain_graph=retain)
            stats[name].add(torch.stack(grads)); losses[name].append(float(obj.detach()))
        del loss, pair, u, estimates, grads, w
    result = {}
    for name in names:
        variance = stats[name].variance()
        np.save(root/(name+'_gradient_variance.npy'), variance.cpu().numpy())
        np.save(root/(name+'_mean_gradient.npy'), stats[name].mean.cpu().numpy())
        result[name] = dict(trials=16, variance_trace=float(variance.sum()),
            mean_component_variance=float(variance.mean()), gradient_noise_l2=float(variance.sum().sqrt()),
            mean_gradient_l2=float(stats[name].mean.norm()),
            amplitude_variance_trace=float(variance[0].sum()), phase_variance_trace=float(variance[1].sum()),
            loss_mean=float(np.mean(losses[name])), loss_std=float(np.std(losses[name], ddof=1)))
    save(root/'gradient_variance.json', dict(fixed_hologram_source=str(SOURCE),
        source_hashes={name:hashlib.sha256((SOURCE/f'full_{name}.npy').read_bytes()).hexdigest() for name in ('amplitude','phase')},
        trials=16, wave_seed=2043, mask_seed=2046, masks=masks,
        pairing='All methods share each trial\'s30 waves. Shared2 uses the first and16th independent masks; independent product and U share the same30 independent wave/mask samples.',
        note='Sample variance with ddof1, not optimization-seed variability.16 trials only; no repeated diagnostic extension.',
        seconds=time.perf_counter()-started, conditions=result))
    del model, a, p, target, stats
    gc.collect(); torch.cuda.empty_cache()


def train(root, name, setting, *, replay_reference=None):
    dest = root/name; dest.mkdir(exist_ok=True)
    if (dest/'result.json').exists():return
    status(root, 'optimization', condition=name, updates=setting['updates'])
    model = make_model(); target = torch.tensor(np.load(root/'target.npy'), device='cuda')
    evaluation = waves(300, 256, torch.Generator(device='cuda').manual_seed(44), 'cuda')
    a = torch.ones_like(target).requires_grad_()
    p = make_initial_phase(256, 'cuda', 'random', seed=42).requires_grad_()
    opt = torch.optim.Adam([a, p], lr=.05, fused=True)
    g = torch.Generator(device='cuda').manual_seed(43); rng = random.Random(46)
    rows = []; start = 0; seconds = 0.; peak = reserved = eval_peak = 0.
    selections = np.zeros(16, dtype=np.int64); model.reset_counts()
    cpdir = root/'_checkpoints'; cpdir.mkdir(exist_ok=True); cp = cpdir/(name+'.pt')
    if cp.exists():
        saved = torch.load(cp, map_location='cpu', weights_only=False)
        assert saved['setting'] == setting and saved['cosine_horizon'] == 8000
        with torch.no_grad():a.copy_(saved['a']); p.copy_(saved['p'])
        opt.load_state_dict(saved['optimizer']); g.set_state(saved['g']); rng.setstate(saved['rng'])
        start=saved['step']; rows=saved['rows']; seconds=saved['seconds']; selections=saved['selections']
        model.counts=saved['counts']; peak=saved['peak']; reserved=saved['reserved']; eval_peak=saved['eval_peak']
    running = torch.zeros(3, device='cuda'); window = 0
    reference = read(replay_reference/'result.json') if replay_reference is not None else None

    def record(step):
        nonlocal eval_peak
        torch.cuda.reset_peak_memory_stats(); image, mse = evaluate(model, a, p, evaluation, target)
        eval_peak = max(eval_peak, torch.cuda.max_memory_allocated()/2**20)
        summary = (running/max(window,1)).detach().cpu().tolist()
        count = model.counts.get('training', {})
        row = dict(updates=step, eval_mse=mse, mean_intensity=float(image.mean()),
            intensity_ratio=float(image.mean()/target.mean()), training_seconds=seconds,
            learning_rate=opt.param_groups[0]['lr'], training_loss_window=summary[0] if window else None,
            gradient_norm_window=summary[1] if window else None,
            negative_loss_fraction=summary[2] if window else None,
            cumulative_propagations=sum(count.get(key,0) for key in ('zh_forward','z1_forward','zh_adjoint','z1_adjoint')),
            peak_allocated_mib=peak, peak_reserved_mib=reserved)
        rows.append(row); write_csv(dest/'history.csv', rows)
        save(dest/'progress.json', row)
        if reference is not None and step == reference['updates']:
            errors = {}
            for label,tensor in dict(amplitude=a,phase=p,intensity=image).items():
                original = np.load(replay_reference/(label+'.npy'))
                errors[label] = float(np.max(np.abs(tensor.detach().cpu().numpy()-original)))
            errors['eval_mse'] = abs(mse-reference['eval_mse'])
            valid = errors['amplitude']<1e-5 and errors['phase']<1e-5 and errors['intensity']<2e-6 and errors['eval_mse']<1e-7
            save(root/'replay_validation.json',dict(step=step,reference=str(replay_reference),
                max_absolute_errors=errors,passed=valid))
            if not valid:raise RuntimeError('Checkpoint replay did not reproduce saved2400-update result')
        if step == setting['updates']:
            expected = step*setting['wavefronts']
            assert count['zh_forward'] == count['zh_adjoint'] == expected
            assert count['z1_forward'] == count['z1_adjoint'] == expected*4
            assert selections.sum() == expected*4
            for label, tensor in dict(amplitude=a, phase=p, intensity=image, difference=image-target).items():
                np.save(dest/(label+'.npy'), tensor.detach().cpu().numpy())
            save(dest/'result.json', dict(row, status='complete', condition=name, **setting,
                seed=42, cosine_horizon=8000, counts=model.counts, mask_appearances=selections.tolist(),
                wavefront_tile_uses=selections.tolist(), mean_wavefront_tile_uses=float(selections.mean()),
                peak_evaluation_allocated_mib=eval_peak, completed_utc=stamp()))
        torch.cuda.reset_peak_memory_stats()
    if start == 0:record(0)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); block = time.perf_counter()
    for step in range(start+1, setting['updates']+1):
        b = setting['wavefronts']; ids = [draw_mask(rng, 4) for _ in range(b)]
        selections += np.bincount(np.asarray(ids).ravel(), minlength=16)
        w = waves(b, 256, g, 'cuda'); opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = .025*(1+math.cos(math.pi*(step-1)/7999))
        estimates = model.estimates_independent_masks(a, p, w, ids)
        loss = residual_u_statistic(estimates, target); loss.backward()
        if not bool(torch.isfinite(loss)&torch.isfinite(a.grad).all()&torch.isfinite(p.grad).all()):
            raise RuntimeError(f'Nonfinite loss/gradient in {name} at{step}')
        running[0] += loss.detach().float()
        running[1] += (a.grad.square().sum()+p.grad.square().sum()).sqrt()
        running[2] += (loss.detach()<0).float(); window += 1
        projected_step(opt, a, p)
        if step % 50 == 0:
            torch.cuda.synchronize(); seconds += time.perf_counter()-block
            peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
            reserved=max(reserved,torch.cuda.max_memory_reserved()/2**20)
            record(step); running.zero_(); window=0
            if step % 250 == 0 or step == setting['updates']:
                temp=cp.with_suffix('.tmp')
                torch.save(dict(setting=setting,cosine_horizon=8000,step=step,a=a.detach().cpu(),p=p.detach().cpu(),
                    optimizer=opt.state_dict(),g=g.get_state(),rng=rng.getstate(),rows=rows,seconds=seconds,
                    selections=selections,counts=model.counts,peak=peak,reserved=reserved,eval_peak=eval_peak),temp)
                temp.replace(cp)
            print(name,step,'/',setting['updates'],'MSE',rows[-1]['eval_mse'],flush=True)
            torch.cuda.synchronize(); block=time.perf_counter()
    del model, a, p, opt, evaluation, target, estimates, loss, w
    gc.collect(); torch.cuda.empty_cache()


def load_curve(path, cap, propagations_per_update, seconds_proxy=None):
    with (path/'history.csv').open() as f:rows=list(csv.DictReader(f))
    rows=[q for q in rows if int(q['updates']) <= cap]
    out=[]
    for q in rows:
        step=int(q['updates']); secs=q.get('training_seconds')
        out.append(dict(updates=step,eval_mse=float(q['eval_mse']),intensity_ratio=float(q['intensity_ratio']),
            training_seconds=float(secs) if secs else (step*seconds_proxy if seconds_proxy else None),
            cumulative_propagations=step*propagations_per_update,
            learning_rate=float(q['learning_rate']),time_estimated=not bool(secs)))
    assert out[-1]['updates'] == cap
    return out


def aggregate(root):
    status(root,'aggregation_and_figures')
    from example_inc.summarize_hologram_sampling_study import plt
    specs=[('I','① 従来',PREVIOUS/'experiment1_legacy/seed42/k4',8000,30),
           ('II','② 項別補正＋MSE',PREVIOUS/'experiment2_pair_mse/seed42/k4',8000,30),
           ('III_A','③-A 15+15波面',PREVIOUS/'experiment3_pair_cross/seed42/k4',8000,30),
           ('III_B','③-B 50+50波面・2400更新',PREVIOUS/'experiment3_pair_cross/wavefronts50_study/experiment3_pair_cross/seed42/k4',2400,100),
           ('IV_A','④-A U統計量30波面',root/'IV_A',8000,30),
           ('IV_B','④-B U統計量100波面',root/'IV_B',2400,100)]
    figures=root/'figures'; figures.mkdir(exist_ok=True); curves={}; metrics=[]
    for key,label,path,cap,b in specs:
        r=read(path/'result.json'); counts=r['counts']['training']
        per=sum(counts[q] for q in ('zh_forward','z1_forward','zh_adjoint','z1_adjoint'))/r['updates']
        proxy=read(path/'resource_probe.json')['mean_update_seconds'] if key=='I' else None
        curve=load_curve(path,cap,per,proxy);curves[key]=curve
        row=curve[-1]
        metrics.append(dict(condition=key,label=label,source=str(path),budget_updates=cap,total_wavefronts=b,
            **row,peak_allocated_mib=r.get('peak_training_allocated_mib',r.get('peak_allocated_mib')),
            peak_reserved_mib=r.get('peak_training_reserved_mib',r.get('peak_reserved_mib')),
            memory_scope='whole saved optimization, may extend beyond2400' if key=='III_B' else 'saved optimization',
            final_image_matches_budget=r['updates']==cap))
    write_csv(root/'comparison_metrics.csv',metrics);save(root/'comparison_metrics.json',metrics)
    colors=['#28628A','#A56336','#8567A1','#A27B31','#39846F','#C54B50']
    for xfield,title,xlabel,yfield,ylabel in [
        ('updates','更新回数と再生MSE','Adam更新回数','eval_mse','全タイル通常ASM再生MSE'),
        ('training_seconds','累積学習時間と再生MSE','累積学習時間 (秒)','eval_mse','全タイル通常ASM再生MSE'),
        ('cumulative_propagations','伝播計算回数と再生MSE','累積論理伝播回数（順伝播＋随伴）','eval_mse','全タイル通常ASM再生MSE'),
        ('updates','平均再生強度比の推移','Adam更新回数','intensity_ratio','平均再生強度 / ターゲット平均強度')]:
        fig,ax=plt.subplots(figsize=(11,6))
        for (key,label,*_),color in zip(specs,colors):
            h=curves[key];ax.plot([q[xfield] for q in h],[q[yfield] for q in h],label=label,color=color,
                ls='--' if key=='I' and xfield=='training_seconds' else '-')
        if yfield=='eval_mse':ax.set_yscale('log')
        else:ax.axhline(1,color='black',ls='--',lw=.8)
        ax.set_title(title);ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.grid(alpha=.15);ax.legend(fontsize=11)
        fig.tight_layout();fig.savefig(figures/(xfield+'_'+yfield+'.png'),dpi=170);plt.close(fig)
    diagnostic=read(root/'gradient_variance.json')['conditions'];keys=list(diagnostic)
    fig,axs=plt.subplots(1,2,figsize=(12,4.8))
    labels=['共通2マスク\n残差積','独立30マスク\n残差積','独立30マスク\nU統計量']
    for ax,field,ylabel in [(axs[0],'variance_trace','勾配分散の総和（trace）'),(axs[1],'gradient_noise_l2','勾配ノイズ √ΣVar(g)')]:
        ax.bar(labels,[diagnostic[k][field] for k in keys],color=colors[:3]);ax.set_yscale('log');ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.15)
    fig.suptitle('固定ホログラム・30波面・16試行（最適化は行わない）');fig.tight_layout()
    fig.savefig(figures/'gradient_variance.png',dpi=170);plt.close(fig)
    target=np.load(root/'target.npy'); fig,axs=plt.subplots(2,4,figsize=(14,7.5))
    axs.flat[0].imshow(target,cmap='gray',vmin=0,vmax=1);axs.flat[0].set_title('ターゲット')
    for index,(key,label,path,cap,_) in enumerate(specs,1):
        image=np.load(path/'intensity.npy');r=read(path/'result.json')
        axs.flat[index].imshow(image,cmap='gray',vmin=0,vmax=1)
        suffix=f'\n保存画像は{r["updates"]}更新（予算外）' if r['updates']!=cap else f'\n{cap}更新 MSE={r["eval_mse"]:.5f}'
        axs.flat[index].set_title(label+suffix,fontsize=10)
    for ax in axs.flat:ax.axis('off')
    fig.tight_layout();fig.savefig(figures/'reconstruction_comparison.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(2,6,figsize=(15,5.8))
    for col,(key,label,path,cap,_) in enumerate(specs):
        axs[0,col].imshow(np.load(path/'amplitude.npy'),cmap='gray',vmin=0,vmax=4)
        axs[1,col].imshow(np.load(path/'phase.npy')%(2*np.pi),cmap='twilight',vmin=0,vmax=2*np.pi)
        extra='\n8000更新・予算外' if key=='III_B' else f'\n{cap}更新'
        axs[0,col].set_title(label+extra,fontsize=9)
        for row in (0,1):axs[row,col].axis('off')
    fig.suptitle('振幅0〜4（上）・位相0〜2π（下）。③-Bの画像のみ予算外の保存最終像。')
    fig.tight_layout();fig.savefig(figures/'hologram_comparison.png',dpi=170);plt.close(fig)
    primary={q['condition']:q for q in metrics}; a=primary['IV_A'];b=primary['III_B']
    ratio=a['eval_mse']/b['eval_mse']
    threshold=b['eval_mse']; h=curves['IV_A']
    first=next((q for q in h if q['eval_mse']<=threshold),None)
    sustained=next((q for i,q in enumerate(h) if max(x['eval_mse'] for x in h[i:])<=threshold),None)
    save(root/'budget_assessment.json',dict(reference=b,iv_a_final_mse_ratio=ratio,
        first_recorded_threshold_crossing=first,sustained_at_all_later_recorded_evaluations=sustained,
        note='Threshold is the saved III_B2400-update MSE. No interpolation. A crossing is not a convergence proof or a multiple-seed comparison.'))
    lines=['# U統計量による不偏損失：k=4、seed42', '',
        '全計算終了後に自動集計。実際の数値はcomparison_metrics.csv、診断はgradient_variance.json。',
        '## 同じ論理伝播予算での結果', '', '|条件|更新回数|全タイル再生MSE|平均強度比|学習時間 秒|累積伝播回数|',
        '|---|---|---|---|---|---|']
    for q in metrics:lines.append(f'|{q["label"]}|{q["updates"]}|{q["eval_mse"]:.8f}|{q["intensity_ratio"]:.6f}|{q["training_seconds"]:.2f}|{q["cumulative_propagations"]:,.0f}|')
    lines += ['',f'④-A / ③-B（同じ予算時点）のMSE比は{ratio:.4f}。比が1以下なら④-AのMSEが同等以下。曖昧な「同程度」のしきい値は事後に設定しない。',
        '④-Aの波面数/更新は30、③-Bは100だが、比較時点の総波面数とZh/Z1の論理伝播回数は同じ。少ない計算量という主張には、同じMSEへ到達した時点の時間・回数の曲線を参照する。',
        '全条件は同じ0.05始動・8000更新cosine horizon。③-Bと④-Bは2400更新で止めた比較であり、この時点の学習率は約0.0397。30波面条件は8000更新で0。完全収束を要求せず、スケジュール終点の違いを含む計算予算比較とする。',
        '③-Bは既存100波面実験の2400更新の履歴を再利用。2400更新のホログラムは保存されていない。画像・ホログラム比較図では保存最終8000更新の画像を予算外と明記して示す。2400更新の像を捏造・再最適化していない。③-Bのピークメモリも全8000更新の保存値であり、2400更新だけの測定ではない。',
        '①の条件別実時間は欠測。時間軸のみ現在の保存済み短時間プローブ×更新回数の推定（破線）。②③の時間は保存済み実測、④は新規実測。①は自己項計算をしないため、1更新あたりの伝播回数も他条件と異なる。',
        '## 分散診断の読み方', '',
        '固定した全タイル最適化済みホログラムに対して16試行。3条件は同じ30波面、独立残差積とU統計量は同じ30個の波面・マスクを共有。共通2マスク→独立30マスクの比較でマスク独立化、独立残差積→Uで全組合せ利用の効果を見る。',
        '各方法の勾配分散・平均勾配・パラメータ別traceはJSONとnpyへ保存。16試行の標本分散で、母分散の厳密値や複数最適化seedのばらつきではない。平均勾配が小さい時の相対ノイズだけを品質順位に使わない。']
    if first:
        lines.append(f'④-Aで③-B2400更新のMSE以下へ初めて到達した保存点は{first["updates"]}更新、{first["training_seconds"]:.2f}秒、{first["cumulative_propagations"]:,.0f}伝播。揺らぎによる一時的到達の可能性がある。')
    if sustained:
        lines.append(f'その後の全保存評価点でも基準MSE以下を維持した最初の記録点は{sustained["updates"]}更新、{sustained["training_seconds"]:.2f}秒。保存点の間や複数seedでの保証ではない。')
    for key,value in diagnostic.items():lines.append(f'- {key}: trace={value["variance_trace"]:.8g}, noise L2={value["gradient_noise_l2"]:.8g}')
    lines += ['', '## 条件・限界・実行', '',
        'N256、T64、位相面k4、振幅面全タイル。通常ASM/ASM、633nm、10µm、Zh30mm、Z1 50mm、padding2、初期振幅1・random位相42、振幅[0,4]、fused Adam。評価は全ホログラム・共通独立300波面seed44、再正規化なし。新規学習波面43、独立マスク46。',
        'U損失は残差累積和二乗と二乗和の差で計算し、B(B−1)と画素数で除算。相殺誤差を抑える累積のみfloat64、光学位相float32・波面complex64、最適化変数float32。全項をautogradで微分し、負の強度・損失を保持。振幅射影以外のclampなし。',
        '直接の自動微分を使う。recomputeは使用しないため、再伝播時の乱数再現は今回の計算経路には該当しない。26件の事前テストと100波面GPU preflightの結果を保存。',
        'allocated/reservedピークは別記し、300評価波面の常駐分を含む。NVML全GPU使用量やFFT workspace単独の値ではない。累積伝播回数は1波面・1区間を1回とし、順伝播と随伴を含む。各1回はFFT2とIFFT2。評価・診断は学習回数へ加算しない。',
        '学習時間は波面/マスク生成と数値確認を含み、評価・保存を除外。再開時は最新checkpointから軌跡を復元するため、最後のcheckpoint以降に破棄した計算時間は曲線に含めない。',
        'seed42のみ。新規長時間最適化は④-Aと④-Bの2条件だけ。①②③は出典と範囲を明示して再利用。26テスト等の実行出力が正とし、将来テストが増えた場合はpreflight.json参照。',
        'Windows WSL2 Ubuntu・RTX3070Tiで実行。環境・バージョン・Git commit・未コミット状態・ソースハッシュはconfig.json。チェックポイントと計算はローカルで、最終ファイルのみDriveへコピー。同期の確認状態はdrive_copy_status.jsonを参照。', '',
        '```sh', '.venv/bin/python example_inc/study_phase_u_statistic.py outputs_inc/2026-11-24_u_statistic_phase_thinning', '```',
        '同じコマンドで再開可能。完了済みの診断・最適化は再実行せず、結果がなければ最新checkpointから再開する。status.jsonとrun.logに進捗・異常を記録。']
    (root/'README.md').write_text('\n'.join(lines)+'\n')


def copy_to_drive(root, *, destination_parent_name=None):
    """Use the active Windows G: mount; never create a substitute /mnt/g tree."""
    status(root,'copying_final_results_to_drive')
    runtime='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1118-904-0_26.1118.904.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe'
    winroot=subprocess.check_output(['wslpath','-w',str(root)],text=True).strip()
    if destination_parent_name is not None:
        if destination_parent_name in ('.','..') or '/' in destination_parent_name or '\\' in destination_parent_name:
            raise ValueError('Drive parent must be a single experiment folder name')
    code='''from pathlib import Path
import hashlib,json,shutil
r=Path(ROOT_LITERAL)
parent=Path('G:/マイドライブ/堀崎研/incoherent_cgh/experiments')
if not parent.is_dir():raise RuntimeError('Google Drive G: is not mounted; no replacement folder created')
d=parent/r.name
files=[]
for p in r.rglob('*'):
 if not p.is_file() or '_checkpoints' in p.parts or p.name in ('run.log','status.json','.run.lock','drive_copy.ps1','drive_copy.py','drive_copy_status.json') or p.suffix=='.tmp':continue
 rel=p.relative_to(r);out=d/rel;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,out)
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 if hashlib.sha256(out.read_bytes()).hexdigest()!=h:raise RuntimeError('Drive copy hash mismatch')
 files.append(dict(path=rel.as_posix(),bytes=p.stat().st_size,sha256=h))
s=dict(local_copy='verified SHA256',cloud_sync='not verified by background process; Drive API verification requires a later connected check',files=files,destination=str(d))
(r/'drive_copy_status.json').write_text(json.dumps(s,ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copyfile(r/'drive_copy_status.json',d/'drive_copy_status.json')
'''.replace('ROOT_LITERAL',repr(winroot))
    if destination_parent_name is not None:
        code=code.replace("if not parent.is_dir():",'parent=parent/'+repr(destination_parent_name)+"\nif not parent.is_dir():")
    script=root/'drive_copy.py';script.write_text(code,encoding='utf-8')
    winscript=subprocess.check_output(['wslpath','-w',str(script)],text=True).strip()
    ps="& '"+runtime+"' '"+winscript.replace("'","''")+"'; exit $LASTEXITCODE"
    result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',ps],capture_output=True,text=True)
    if result.returncode:
        save(root/'drive_copy_status.json',dict(local_copy='failed',cloud_sync='not verified',error=result.stdout+result.stderr))
        raise RuntimeError('Final Drive copy failed; local results retained')


def main(args):
    os.chdir(ROOT); torch.set_num_threads(4); root=args.output.resolve(); root.mkdir(parents=True,exist_ok=True)
    with (root/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        setup(root)
        if not args.preflight_only:
            save(root/'execution_metadata.json',dict(started_utc=stamp(),source_sha256=hashes(),
                pid=os.getpid(),arguments=sys.argv))
        try:
            preflight(root)
            if args.preflight_only:
                status(root,'preflight_complete');return
            diagnostic(root)
            for name,setting in SETTINGS['conditions'].items():train(root,name,setting)
            aggregate(root)
            copy_to_drive(root)
            status(root,'complete',research_results_complete=True,drive_local_copy='verified',cloud_sync='not independently verified')
            print('COMPLETE: local results, figures and Drive copy ready; see status.json',flush=True)
        except Exception:
            (root/'error.txt').write_text(traceback.format_exc());status(root,'error',error=traceback.format_exc())
            raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path);parser.add_argument('--preflight-only',action='store_true')
    main(parser.parse_args())
