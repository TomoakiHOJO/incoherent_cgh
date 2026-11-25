"""Coherent phase-tile thinning with unbiased intensity-MSE gradients.

One phase hologram plus one global amplitude scalar; fixed coherent incidence.
Independent masks replace the independent illuminations of incoherent studies.
No long experiment is launched on import. See --help for resumable execution.
"""
import argparse
import csv
import fcntl
import hashlib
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
from optics.image_utils import load_target_intensity
from optics.phase_utils import make_initial_phase
from optics.incoherent_phase_estimators import residual_u_statistic
from example_inc.study_phase_u_statistic import save, read, status, stamp, copy_to_drive
from example_inc.compare_two_plane_subsampling_study import write_csv


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync(device):
    if device.type == 'cuda':torch.cuda.synchronize(device)


def setup(args, root, device):
    settings = {k: v for k, v in vars(args).items()
                if k not in ('output', 'no_drive_copy', 'device')}
    settings['target'] = str(args.target.resolve())
    settings['updates_by_k'] = {str(k): args.updates or args.base_updates*16//k for k in args.counts}
    settings['incident_field'] = 'fixed spatially uniform coherent illumination; no random waves'
    settings['padding'] = 2
    settings['effective_mask_halfwidth'] = ((args.tile/4 if args.mask_halfwidth is None else args.mask_halfwidth)
                                           if args.propagation == 'shifted' else None)
    settings['objective'] = 'full-screen intensity MSE of full hologram under training propagator'
    settings['optimizer'] = 'Adam, betas0.9/0.999, eps1e-8, cosine lr to0 at each requested endpoint'
    settings['target_sha256'] = digest(args.target)
    if (root/'config.json').exists():
        cfg = read(root/'config.json')
        if cfg['settings'] != settings:
            raise ValueError('Settings differ from existing results; select a new output directory')
        return cfg
    sources = [Path(__file__), ROOT/'optics/coherent_sampling.py', ROOT/'optics/propagation.py',
               ROOT/'optics/incoherent_tile_propagation.py', ROOT/'optics/shifted_asm.py',
               ROOT/'optics/image_utils.py', ROOT/'optics/phase_utils.py']
    driver = None
    if device.type == 'cuda':
        info = subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],
                              capture_output=True, text=True)
        driver = info.stdout.strip() if info.returncode == 0 else 'query failed: '+info.stderr.strip()
    cfg = dict(settings=settings, created_utc=stamp(), commit=subprocess.check_output(
        ['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'], cwd=ROOT, text=True),
        source_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
        environment=platform.platform(), python=platform.python_version(), torch=str(torch.__version__),
        numpy=str(np.__version__), cuda=torch.version.cuda, execution_device=str(device),
        nvidia_driver=driver,
        gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        precision='optical transfer phase float32, propagation complex64; statistical moments complex128/float64',
        loss='fourth-order distinct-mask U moment -2*target*second-order U moment +target^2; no clamp',
        evaluation='all16 phase tiles, ordinary ASM, fixed coherent illumination; no intensity renormalization',
        mask_sampling='independent uniform k-subsets, overlap across masks allowed; prefix of independent16-permutations',
        seeds=dict(initial_phase_cpu=args.seed, masks=args.seed+10000),
        trainable='phase and scalar log_amplitude' if not args.fixed_amplitude else 'phase; amplitude fixed1',
        implementation='share selected-tile fields across masks by linearity; propagate only union of selected tiles',
        timing='training wall time includes mask sampling, forward/backward, finite checks and Adam; excludes evaluation/checkpoint writing',
        unbiasedness='loss and raw gradients conditional on current parameters; Adam updates are not asserted unbiased')
    save(root/'config.json', cfg)
    np.save(root/'target.npy', load_target_intensity(args.target, args.n, 'cpu',
                                                    channel='red', normalization='max').numpy())
    np.save(root/'initial_phase.npy', make_initial_phase(args.n, 'cpu', 'random', seed=args.seed).numpy())
    return cfg


def run_case(args, root, cfg, device, k, *, loss_method='field_u4'):
    if loss_method not in ('field_u4', 'corrected_u2', 'corrected_mse'):
        raise ValueError('Unknown coherent loss method')
    corrected = loss_method in ('corrected_u2', 'corrected_mse')
    if loss_method == 'corrected_mse' and args.mask_samples != 1:
        raise ValueError('The corrected-MSE reference uses exactly one mask')
    folder = root/f'k{k}'
    folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():
        if read(folder/'result.json')['status'] != 'complete':raise RuntimeError('Invalid existing result')
        return
    steps = cfg['settings']['updates_by_k'][str(k)]
    status(root, 'optimization', retained_tiles=k, updates=steps)
    model = CoherentTileMaskEstimator(args.n, args.tile, z=args.z1,
        wavelength=args.wavelength, pitch=args.pitch, propagation=args.propagation,
        mask_halfwidth=args.mask_halfwidth, field_batch=args.field_batch, device=device)
    phase = torch.tensor(np.load(root/'initial_phase.npy'), device=device, requires_grad=True)
    log_amplitude = torch.tensor(0., device=device, requires_grad=not args.fixed_amplitude)
    parameters = [phase] if args.fixed_amplitude else [phase, log_amplitude]
    optimizer = torch.optim.Adam(parameters, lr=args.lr, fused=device.type == 'cuda')
    target = torch.tensor(np.load(root/'target.npy'), device=device)
    rng = random.Random(args.seed+10000)
    rows, seconds, start = [], 0., 0
    selections = np.zeros(16, dtype=np.int64)
    peak = reserved = 0.
    cps = root/'_checkpoints';cps.mkdir(exist_ok=True)
    checkpoint = cps/f'k{k}.pt'
    if checkpoint.exists():
        d = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert d['steps'] == steps and d['k'] == k
        assert d.get('loss_method', 'field_u4') == loss_method
        with torch.no_grad():phase.copy_(d['phase']);log_amplitude.copy_(d['log_amplitude'])
        optimizer.load_state_dict(d['optimizer']);rng.setstate(d['rng'])
        rows, seconds, start = d['rows'], d['seconds'], d['step']
        selections = d['selections'];model.counts = d['counts']
        peak, reserved = d['peak'], d['reserved']
    running = torch.zeros(2, device=device)
    window = 0

    @torch.no_grad()
    def record(step):
        image = model.reference_intensity(phase, log_amplitude)
        mse = float((image-target).square().mean())
        counts = model.counts
        summary = (running/max(window, 1)).detach().cpu().tolist()
        row = dict(updates=step, eval_mse=mse, mean_intensity=float(image.mean()),
            intensity_ratio=float(image.mean()/target.mean()), amplitude=float(log_amplitude.exp()),
            training_seconds=seconds, learning_rate=optimizer.param_groups[0]['lr'],
            training_unbiased_loss=summary[0] if window else None,
            negative_loss_fraction=summary[1] if window else None,
            cumulative_propagations=counts['training_forward']+counts['training_adjoint'],
            mask_selections=int(selections.sum()), expected_selections_per_tile=step*args.mask_samples*k/16,
            peak_allocated_mib=peak if device.type == 'cuda' else None,
            peak_reserved_mib=reserved if device.type == 'cuda' else None)
        if corrected:
            row.update(independent_masks=args.mask_samples, cumulative_masks=step*args.mask_samples,
                       cumulative_forward=counts['training_forward'],
                       cumulative_adjoint=counts['training_adjoint'])
        if loss_method == 'corrected_mse':
            row.update(training_loss=summary[0] if window else None, training_unbiased_loss=None,
                       loss_method=loss_method, gradient_unbiased=False)
        rows.append(row);write_csv(folder/'history.csv', rows);save(folder/'progress.json', row)
        if step == steps:
            assert selections.sum() == step*args.mask_samples*k
            for name, value in dict(phase=phase, intensity=image, difference=image-target,
                                    input_amplitude=torch.ones_like(phase)*log_amplitude.exp()).items():
                np.save(folder/(name+'.npy'), value.detach().cpu().numpy())
            save(folder/'result.json', dict(row, status='complete', retained_tiles=k,
                independent_masks=args.mask_samples, training_propagation=args.propagation,
                loss_method=loss_method,
                phase_tile_mask_counts=selections.tolist(), counts=counts, completed_utc=stamp()))
        if device.type == 'cuda':torch.cuda.reset_peak_memory_stats(device)

    if not start:record(0)
    if device.type == 'cuda':torch.cuda.reset_peak_memory_stats(device)
    sync(device);block = time.perf_counter()
    for step in range(start+1, steps+1):
        masks = ([list(range(16))]*args.mask_samples if k == 16 else
                 [rng.sample(range(16), 16)[:k] for _ in range(args.mask_samples)])
        selections += np.bincount(np.asarray(masks).ravel(), minlength=16)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr'] = .5*args.lr*(1+math.cos(math.pi*(step-1)/(steps-1)))
        if corrected:
            images = model.corrected_intensity_estimates(phase, masks, log_amplitude,
                                                        share_tile_fields=False)
            loss = (residual_u_statistic(images, target) if loss_method == 'corrected_u2'
                    else (images[0]-target).square().mean())
        else:
            loss = model.objective(phase, target, masks, log_amplitude)
        loss.backward()
        if corrected:del images
        if not bool(torch.isfinite(loss) & torch.isfinite(phase.grad).all() &
                    (torch.isfinite(log_amplitude.grad) if log_amplitude.requires_grad else True)):
            raise RuntimeError(f'Nonfinite loss/gradient at k{k}, update{step}; no result fabricated')
        running[0] += loss.detach().float();running[1] += (loss.detach()<0).float();window += 1
        optimizer.step()
        if step%args.eval_every == 0 or step == steps:
            sync(device);seconds += time.perf_counter()-block
            if device.type == 'cuda':
                peak = max(peak, torch.cuda.max_memory_allocated(device)/2**20)
                reserved = max(reserved, torch.cuda.max_memory_reserved(device)/2**20)
            record(step);running.zero_();window = 0
            if step%args.checkpoint_every == 0 or step == steps:
                temp = checkpoint.with_suffix('.tmp')
                torch.save(dict(k=k, steps=steps, step=step, phase=phase.detach().cpu(),
                    loss_method=loss_method,
                    log_amplitude=log_amplitude.detach().cpu(), optimizer=optimizer.state_dict(), rng=rng.getstate(),
                    rows=rows, seconds=seconds, selections=selections, counts=model.counts, peak=peak, reserved=reserved), temp)
                temp.replace(checkpoint)
            print(f'k={k} {step}/{steps} full-ASM MSE={rows[-1]["eval_mse"]:.7f} '
                  f'amplitude={rows[-1]["amplitude"]:.4f} training={seconds:.1f}s', flush=True)
            sync(device);block = time.perf_counter()


def report(args, root, cfg):
    from example_inc.summarize_hologram_sampling_study import plt
    from matplotlib import ticker
    status(root, 'generating_figures')
    dest = root/'images';dest.mkdir(exist_ok=True)
    target = np.load(root/'target.npy')
    curves, results = {}, []
    for k in args.counts:
        folder = root/f'k{k}'
        q = read(folder/'result.json');assert q['status'] == 'complete'
        image = np.load(folder/'intensity.npy')
        assert abs(float(((image-target)**2).mean())-q['eval_mse']) < 1e-6
        results.append(q)
        with (folder/'history.csv').open() as f:curves[k] = list(csv.DictReader(f))
    save(root/'summary.json', results)
    write_csv(root/'summary.csv', [{name:q[name] for name in ('retained_tiles','updates','eval_mse',
        'intensity_ratio','amplitude','training_seconds','cumulative_propagations')} for q in results])
    colors = {16:'#000000', 8:'#245B85', 4:'#C46A21', 2:'#267760'}
    for x,y,name in [('updates','eval_mse','03_mse_vs_updates'),
                     ('training_seconds','eval_mse','04_mse_vs_training_time'),
                     ('cumulative_propagations','eval_mse','05_mse_vs_propagations'),
                     ('updates','intensity_ratio','06_mean_intensity_ratio'),
                     ('updates','amplitude','07_global_amplitude')]:
        fig, ax = plt.subplots(figsize=(10.5, 6))
        for k in args.counts:
            h = curves[k]
            ax.plot([float(q[x]) for q in h], [float(q[y]) for q in h], color=colors[k],
                    label=f'{k}枚・{cfg["settings"]["updates_by_k"][str(k)]:,}更新')
        if y == 'eval_mse':
            ax.set_yscale('log')
            ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1,2,5)))
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f'{value:.3g}'))
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        if y == 'intensity_ratio':ax.axhline(1, color='black', ls='--', lw=.8)
        ax.set_xlabel({'updates':'更新回数','training_seconds':'累積学習時間（秒）',
                       'cumulative_propagations':'実際の伝播回数（順伝播＋随伴）'}[x])
        ax.set_ylabel({'eval_mse':'全タイル・通常ASM再生MSE','intensity_ratio':'平均再生強度比',
                       'amplitude':'全体の振幅倍率'}[y])
        ax.set_title(f'コヒーレント・位相タイル間引き：z={args.z1*100:g} cm')
        ax.grid(alpha=.15);ax.legend();fig.tight_layout();fig.savefig(dest/(name+'.png'), dpi=170);plt.close(fig)
    fig, axes = plt.subplots(2, len(args.counts)+1, figsize=(3.5*(len(args.counts)+1), 7.5), squeeze=False)
    axes[0,0].imshow(target, cmap='gray', vmin=0, vmax=1);axes[0,0].set_title('ターゲット')
    axes[1,0].text(.5,.5,'下段：再生 − target\n差分表示 ±0.6', ha='center', va='center', transform=axes[1,0].transAxes)
    for col, q in enumerate(results,1):
        k = q['retained_tiles'];image = np.load(root/f'k{k}/intensity.npy')
        axes[0,col].imshow(image, cmap='gray', vmin=0, vmax=1)
        axes[0,col].set_title(f'{k}枚・{q["updates"]:,}更新\nMSE={q["eval_mse"]:.6f}')
        axes[1,col].imshow(image-target, cmap='coolwarm', vmin=-.6, vmax=.6)
    for ax in axes.flat:ax.axis('off')
    fig.suptitle(f'固定コヒーレント入射光、全16タイル・通常ASM評価、z={args.z1*100:g} cm。学習={args.propagation}。', fontsize=12)
    fig.tight_layout();fig.savefig(dest/'01_reconstruction_and_difference.png', dpi=170);plt.close(fig)
    fig, axes = plt.subplots(1,len(args.counts),figsize=(3.6*len(args.counts),4),squeeze=False)
    for ax,q in zip(axes.flat,results):
        ax.imshow(np.load(root/f'k{q["retained_tiles"]}/phase.npy')%(2*np.pi), cmap='twilight', vmin=0,vmax=2*np.pi)
        ax.set_title(f'{q["retained_tiles"]}枚、振幅倍率{q["amplitude"]:.3f}');ax.axis('off')
    fig.suptitle('最適化した位相ホログラム（0〜2π）');fig.tight_layout()
    fig.savefig(dest/'02_phase_holograms.png',dpi=170);plt.close(fig)
    text = ['# コヒーレント・位相ホログラムの間引き','',
        f'N={args.n}, T={args.tile}, 各面16タイル、z1={args.z1}m、波長{args.wavelength}m、pitch={args.pitch}m、padding2。',
        f'固定一様コヒーレント入射光。最適化：位相'+('のみ、振幅1固定。' if args.fixed_amplitude else 'と全体の振幅倍率exp(log_amplitude)。'),
        f'学習伝播={args.propagation}、評価は全タイル・通常ASM。ランダム入射波面や300波面平均は使わない。',
        f'間引く条件では1更新につき独立マスク{args.mask_samples}個。各マスクはk枚を重複なしで一様抽出し、マスク間の重複を許す。',
        'z_r=(16/k)*P(mask_r*u) は全タイル複素波面の不偏推定量。単一マスクの強度補正やMSEの不偏性とは異なる。',
        'U2=mean_{r!=s} Re(z_r conj(z_s))。U4=mean_{r,s,t,u distinct} Re(z_r conj(z_s) z_t conj(z_u))。',
        '学習損失=mean_pixels(U4−2*target*U2+target²)。固定パラメータで、学習伝播法による全タイルMSEとその位相・振幅倍率の勾配が不偏。',
        '異なるマスク間の干渉を使う。4次U統計量は累積モーメントで計算し、4重ループ・全組み合わせテンソルを作らない。',
        '負のモーメント・損失をclampしない。16枚ではマスクが確定するため、全画面1回の伝播による厳密MSEを使用する。',
        '同じ入射光のため、選択タイルの波面を一度ずつ伝播して全マスクで共有する。kは1マスクの残存数であり、50マスクの和集合は全16タイルを含む場合が多い。実際の伝播数とマスク内の延べ使用回数を区別する。',
        '既定の更新回数は2000*16/k。マスク数一定ならタイルの期待選択回数を揃える。実際の計算量・学習時間を揃えるものではない。',
        '全条件の初期位相・振幅は共通。学習率は指定値から各条件の最終更新で0へcosine減衰する。Adamの更新自体の不偏性は主張しない。',
        '不偏性は低分散・安定性・最終精度を保証しない。独立マスク数を増やすと分散を減らせるが、計算量も変わる。',
        '光学計算はfloat32→complex64、統計モーメントの累積だけcomplex128/float64。学習U損失と評価MSEを区別する。',
        '環境・seed・Git commit・ソースハッシュ・設定はconfig.json。PNGはimages、元配列と履歴はk別、再開用データは_checkpoints。',
        '同一コマンドで最後のcheckpointから再開できる。設定を変える場合は別フォルダ。checkpointは既定250更新ごと。',
        'U統計量の一般的枠組み：Hoeffding (1948), doi:10.1214/aoms/1177730196。本実装の複素4次モーメント式は直接展開と数値検証に基づく。', '',
        '|残す枚数|更新回数|MSE|平均強度比|振幅倍率|学習秒|','|---|---|---|---|---|---|']
    text.extend(f'|{q["retained_tiles"]}|{q["updates"]}|{q["eval_mse"]:.8f}|{q["intensity_ratio"]:.6f}|{q["amplitude"]:.6f}|{q["training_seconds"]:.2f}|' for q in results)
    (root/'README.md').write_text('\n'.join(text)+'\n')


def main(args):
    os.chdir(ROOT);torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    if device.type == 'cuda':torch.backends.cuda.matmul.allow_tf32 = False
    root = args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    with (root/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            cfg = setup(args,root,device)
            for k in args.counts:run_case(args,root,cfg,device,k)
            report(args,root,cfg)
            if not args.no_drive_copy:copy_to_drive(root)
            status(root,'complete',research_results_complete=True,
                   cloud_sync='copy disabled' if args.no_drive_copy else 'not independently verified')
        except Exception:
            (root/'error.txt').write_text(traceback.format_exc());status(root,'error',error=traceback.format_exc());raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--counts',type=int,nargs='+',choices=(16,8,4,2),default=[16,8,4,2])
    p.add_argument('--n',type=int,default=256);p.add_argument('--tile',type=int,default=64)
    p.add_argument('--z1',type=float,default=.05);p.add_argument('--wavelength',type=float,default=633e-9)
    p.add_argument('--pitch',type=float,default=1e-5)
    p.add_argument('--propagation',choices=('asm','shifted'),default='asm')
    p.add_argument('--mask-halfwidth',type=float,default=None)
    p.add_argument('--mask-samples',type=int,default=50)
    p.add_argument('--base-updates',type=int,default=2000)
    p.add_argument('--updates',type=int,help='Override all selected update budgets')
    p.add_argument('--lr',type=float,default=.05);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--fixed-amplitude',action='store_true',help='Disable optimization of global amplitude')
    p.add_argument('--field-batch',type=int,default=16)
    p.add_argument('--eval-every',type=int,default=50);p.add_argument('--checkpoint-every',type=int,default=250)
    p.add_argument('--target',type=Path,default=ROOT/'data/targets/pepper.tiff')
    p.add_argument('--device',choices=('auto','cuda','cpu'),default='auto')
    p.add_argument('--no-drive-copy',action='store_true')
    args = p.parse_args()
    if args.n < 1 or args.tile < 1 or args.n != 4*args.tile:p.error('Need N=4*T (16 tiles)')
    if args.mask_samples < 4:p.error('--mask-samples must be >=4')
    if len(args.counts) != len(set(args.counts)):p.error('Repeated retained-tile conditions')
    for name in ('base_updates','updates','eval_every','checkpoint_every','field_batch','lr','z1','pitch','wavelength','mask_halfwidth'):
        value = getattr(args,name)
        if value is not None and (not math.isfinite(value) or value <= 0):p.error(name+' must be finite and positive')
    if (args.updates is not None and args.updates < 2) or args.base_updates < 2:p.error('Need at least2 updates')
    if args.checkpoint_every % args.eval_every:p.error('--checkpoint-every must be a multiple of --eval-every')
    main(args)
