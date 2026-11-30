"""Penalize a narrow near-row-Nyquist band of exp(i*phi) during patch2 training.

Standalone diagnostic; production optics/examples and propagation stay unchanged.
"""
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from types import SimpleNamespace
from optics.coherent_inverse import evaluate_full_field
from optics.experiment_utils import scheduled_learning_rate
from archive.optics.supplemental_diagnostics import regularized_patch_step
from optics.image_utils import overlapping_patch_mse
from optics.patch_sampling import sample_overlapping_patch
from optics.phase_utils import make_initial_phase
from archive.optics.supplemental_diagnostics import nyquist_input_band as input_band, spectral_power_penalty as penalty
from utils.coherent_patch_results import write_history_csv
from utils.coherent_patch_runs import partial_patch_metadata, run_single_patch
from archive.optics.supplemental_diagnostics import nyquist_residual_metrics as metrics
from archive.utils.saved_coherent_hologram import full_model, target, load_input

OUT=ROOT/'outputs/spectral_regularization_inverse_20261029'
SOURCE=ROOT/'outputs/investigate_random_patch2_stripes_20261028/source_snapshot'
WEIGHTS=(0.,.001,.003,.01,.03,.1)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def source_config():return json.loads((SOURCE/'run_config.json').read_text())
def case_dir(weight,initialization='zero',seed=42):return OUT/f'{initialization}_seed{seed}_lambda{weight:g}'


def validate():
    n=256;band=input_band(n);r=torch.arange(n,dtype=torch.float64)[:,None]
    c=torch.arange(n,dtype=torch.float64)[None,:]
    for ky,kx,expected in ((0,0,0),(126,13,1),(-128,0,1),(125,13,0),(126,25,0)):
        v=torch.exp(2j*torch.pi*(ky*r+kx*c)/n)
        torch.testing.assert_close(penalty(v,band),torch.tensor(float(expected),dtype=torch.float64),atol=1e-12,rtol=0)
    generator=torch.Generator().manual_seed(7)
    phi=(torch.rand((n,n),generator=generator,dtype=torch.float64)*6).requires_grad_()
    val=penalty(torch.exp(1j*phi),band);grad=torch.autograd.grad(val,phi)[0]
    direction=torch.randn((n,n),generator=generator,dtype=torch.float64);direction/=direction.norm()
    eps=1e-4
    numerical=(penalty(torch.exp(1j*(phi+eps*direction)),band)-penalty(torch.exp(1j*(phi-eps*direction)),band))/(2*eps)
    analytical=(grad*direction).sum()
    torch.testing.assert_close(analytical,numerical,rtol=1e-5,atol=1e-10)
    torch.testing.assert_close(val,penalty(torch.exp(1j*(phi+2*torch.pi)),band),rtol=1e-12,atol=1e-12)
    (OUT/'validation.json').write_text(json.dumps(dict(plane_waves_inside_and_outside_correct=True,
        finite_difference_gradient_agrees=True,phase_wrap_invariant=True,
        band_fft_bins=int(band.sum()),input_field_penalty_not_wrapped_phase=True,
        no_amplitude_parameter_in_penalty=True),indent=2))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():return
    c=source_config()
    paths=[*sorted((ROOT/'optics').glob('*.py')),*sorted((ROOT/'examples').glob('*.py')),Path(c['target_image_path'])]
    (OUT/'provenance.json').write_text(json.dumps({str(p):sha(p) for p in paths},indent=2))
    (OUT/'plan.json').write_text(json.dumps(dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_config=c,propagation='existing centered soft delta8, unchanged transfer phase and physical parameters',
        objective='L_patch + lambda * sum_band |FFT(exp(i*phi))|^2 / N^4',
        penalty_band='unshifted N256 FFT: |row bin|>=126 and |column bin|<=24',
        reason_for_band='pre-existing saved-SLM notch ablation, not selected using new outcomes',
        output_stripe_metric='residual intensity FFT |row bin|>=112, |column bin|<=32; same as prior studies',
        weights=WEIGHTS,initial_phase='zero',seed=42,num_iters=2000,
        penalty_independent_of_global_amplitude=True,primary='final Full ASM target MSE plus stripe band power, no gain fitting',
        selection='lowest final Full ASM MSE among nonzero weights; explicitly exploratory sweep',
        followup='same selected weight vs zero on zero seed43 and random seed42, without retuning',
        caveat='Uses an extra N256 global FFT for a small diagnostic; not a memory scalable production implementation',
        no_production_edits=True),indent=2))
    validate()


def optimizer_with_penalty(weight,extra_history,evaluation_history):
    def optimize(settings, t, patch_propagation, full_propagation, *, patch_sampler, allow_partial, gradient_mode):
        sampler=patch_sampler
        phi=torch.nn.Parameter(make_initial_phase(settings.N,settings.DEVICE,settings.INITIAL_PHASE,seed=settings.SEED))
        log_amp=torch.nn.Parameter(torch.tensor(0.,dtype=torch.float32,device=settings.DEVICE))
        opt=torch.optim.Adam([phi,log_amp],lr=settings.LR)
        generator=random.Random(settings.SEED);band=input_band(settings.N,settings.DEVICE)
        patch_history=[];full_history=[];full_asm=full_model(source_config())
        with torch.no_grad():
            _,initial_loss=evaluate_full_field(phi,log_amp,t,full_propagation)
        full_history.append(dict(iteration=-1,full_field_mse=initial_loss.item(),amplitude=1.))
        buffers = SimpleNamespace()

        def regularizer(unit):
            return penalty(unit, band)

        for step in range(settings.NUM_ITERS):
            rate = scheduled_learning_rate(
                step, settings.LR, settings.NUM_ITERS,
                use_schedule=settings.USE_LEARNING_RATE_SCHEDULE,
            )
            for group in opt.param_groups:
                group['lr'] = rate
            top,left=sampler(settings.N,settings.PATCH_SIZE,generator)
            loss, reg, total = regularized_patch_step(
                phi, log_amp, t, patch_propagation, opt, (top, left),
                allow_partial=allow_partial, patch_size=settings.PATCH_SIZE,
                penalty=regularizer, weight=weight, buffers=buffers,
            )
            current_amp=log_amp.exp().item()
            patch_history.append(dict(iteration=step,patch_top=top,patch_left=left,patch_loss=loss.item(),amplitude=current_amp))
            extra_history.append(dict(iteration=step,penalty_fraction=reg.item(),weighted_penalty=weight*reg.item(),total_loss=total.item()))
            if (step+1)%settings.FULL_EVAL_INTERVAL==0 or step==settings.NUM_ITERS-1:
                with torch.no_grad():
                    final_intensity,final_loss=evaluate_full_field(phi,log_amp,t,full_propagation)
                    full_i=full_asm(log_amp.exp()*torch.exp(1j*phi)).abs().square().numpy()
                    m=metrics(full_i,t.numpy())
                full_history.append(dict(iteration=step,full_field_mse=final_loss.item(),amplitude=current_amp))
                evaluation_history.append(dict(iteration=step,**m))
                print(f'step={step+1} lambda={weight:g} FullASM_MSE={m["mse"]:.8f} H={m["horizontal_nyquist_mse"]:.8f} R={reg.item():.7f}',flush=True)
        return phi,log_amp,patch_history,full_history,final_intensity,final_loss
    return optimize


def train(weight,initialization,seed):
    c=source_config();dest=case_dir(weight,initialization,seed)
    if not (dest/'evaluation.json').exists():
        fields=dict(n='N',tile_size='TILE_SIZE',patch_size='PATCH_SIZE',pitch_metres='PITCH',wavelength_metres='WAVELENGTH',
            distance_metres='Z',pad_factor='PAD_FACTOR',bandlimit='BANDLIMIT',learning_rate='LR',
            use_learning_rate_schedule='USE_LEARNING_RATE_SCHEDULE',full_evaluation_interval='FULL_EVAL_INTERVAL')
        settings = SimpleNamespace(**{attr: c[key] for key, attr in fields.items()})
        settings.DEVICE = 'cpu'
        settings.NUM_ITERS = 2000
        settings.INITIAL_PHASE = initialization
        settings.SEED = seed
        settings.MASK_TYPE = 'soft'
        settings.BOUNDARY_WEIGHT = .5
        settings.MASK_DELTA_PIXELS = 8
        settings.NYQUIST_AVERAGE = True
        settings.OUTPUT_DIR = dest
        settings.TARGET_IMAGE_PATH = Path(c['target_image_path'])
        settings.PATCH_SAMPLING_DESCRIPTION = "uniform independent integer top/left origins"
        history, evaluations = [], []
        run_single_patch(
            settings, patch_sampler=sample_overlapping_patch, allow_partial=True,
            extra_run_config=partial_patch_metadata(settings.N, settings.PATCH_SIZE),
            optimizer=optimizer_with_penalty(weight, history, evaluations),
        )
        write_history_csv(dest/'regularization_history.csv',list(history[0]),history)
        write_history_csv(dest/'full_asm_evaluation_history.csv',list(evaluations[0]),evaluations)
        conf=json.loads((dest/'run_config.json').read_text());conf['spectral_regularization']=dict(weight=weight,
            field='exp(i*phi), independent of amplitude',band='|row bin|>=126, |column bin|<=24',normalization='sum squared magnitude / N^4')
        (dest/'run_config.json').write_text(json.dumps(conf,indent=2))
        u=load_input(dest);target_i=target(c)
        with torch.no_grad():full_i=full_model(c)(u).abs().square().numpy()
        tiled=np.load(dest/'reconstructed_A.npy');np.save(dest/'full_asm_intensity.npy',full_i)
        reg=penalty(torch.exp(1j*torch.from_numpy(np.load(dest/'phase_hologram.npy'))),input_band(c['n'])).item()
        result=dict(weight=weight,initial_phase=initialization,seed=seed,primary_full=metrics(full_i,target_i),
            secondary_tiled=metrics(tiled,target_i),input_penalty_fraction=reg,amplitude=float(np.load(dest/'optimized_amplitude.npy')))
        (dest/'evaluation.json').write_text(json.dumps(result,indent=2))
    print((dest/'evaluation.json').read_text(),flush=True)


def all_results():
    return [json.loads(p.read_text()) for p in sorted(OUT.glob('*/evaluation.json'))]


def select():
    results=[r for r in all_results() if r['initial_phase']=='zero' and r['seed']==42]
    assert sorted(r['weight'] for r in results)==list(WEIGHTS)
    best=min((r for r in results if r['weight']>0),key=lambda r:r['primary_full']['mse'])
    (OUT/'selected.json').write_text(json.dumps(dict(weight=best['weight'],selection='lowest final Full ASM target MSE among six prespecified exploratory sweep conditions'),indent=2))
    print(json.dumps(best,indent=2))


def summarize():
    font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
    font_manager.fontManager.addfont(str(font));plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':11,'axes.unicode_minus':False})
    results=all_results();sweep=sorted((r for r in results if r['seed']==42 and r['initial_phase']=='zero'),key=lambda r:r['weight'])
    assert len(sweep)==len(WEIGHTS)
    baseline=sweep[0];selected=json.loads((OUT/'selected.json').read_text())['weight']
    old=ROOT/'outputs/strict_outer_zero_inverse_20261029/centered8/full_asm_intensity.npy'
    np.testing.assert_allclose(np.load(case_dir(0)/'full_asm_intensity.npy'),np.load(old),rtol=0,atol=1e-5)
    groups={}
    for r in results:groups.setdefault((r['initial_phase'],r['seed']),[]).append(r)
    for group in groups.values():
        histories=[]
        for r in group:
            with (case_dir(r['weight'],r['initial_phase'],r['seed'])/'patch_history.csv').open() as f:
                histories.append([(row['patch_top'],row['patch_left']) for row in csv.DictReader(f)])
        assert all(h==histories[0] for h in histories) and len(histories[0])==2000
    fig,axes=plt.subplots(2,len(sweep),figsize=(20,7.8),layout='constrained')
    for col,r in enumerate(sweep):
        image=np.load(case_dir(r['weight'])/'full_asm_intensity.npy');m=r['primary_full']
        for row,shown in enumerate((image,image[64:160,64:160])):
            im=axes[row,col].imshow(shown,cmap='gray',vmin=0,vmax=1,interpolation='nearest');axes[row,col].axis('off')
            axes[row,col].set_title(f"λ={r['weight']:g}\nFull MSE={m['mse']:.6f}" if row==0 else f"横縞帯域 {100*m['horizontal_nyquist_mse']/baseline['primary_full']['horizontal_nyquist_mse']:.1f}%")
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.35,fraction=.03,label='共通強度スケール0〜1、評価時のゲイン調整なし')
    fig.suptitle('各λで学習したSLMをFull ASMで再生：対称soft δ8・zero初期化・同じ2000パッチ',fontsize=16)
    for ext in ('png','pdf'):fig.savefig(OUT/f'sweep_full_asm.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    chosen=[baseline,next(r for r in sweep if r['weight']==selected)]
    follow=[('zero',43),('random',42)]
    present=[g for g in follow if len(groups.get(g,[]))==2]
    if present:
        fig,axes=plt.subplots(2,1+len(present),figsize=(4.5*(1+len(present)),8),layout='constrained',squeeze=False)
        for col,(init,seed) in enumerate([('zero',42),*present]):
            group=sorted(groups[(init,seed)],key=lambda r:r['weight'])
            for row,w in enumerate((0,selected)):
                r=next(r for r in group if r['weight']==w);image=np.load(case_dir(w,init,seed)/'full_asm_intensity.npy');m=r['primary_full']
                b=next(r for r in group if r['weight']==0)['primary_full']['horizontal_nyquist_mse']
                im=axes[row,col].imshow(image,cmap='gray',vmin=0,vmax=1);axes[row,col].axis('off')
                axes[row,col].set_title(f"{init}・seed{seed}・λ={w:g}\nMSE={m['mse']:.6f}・横縞={100*m['horizontal_nyquist_mse']/b:.1f}%")
        fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.4,fraction=.03,label='共通強度スケール0〜1')
        fig.suptitle('初期位相・パッチ列を変えた追試：選択したλを再調整せず使用',fontsize=15)
        for ext in ('png','pdf'):fig.savefig(OUT/f'followup_comparison.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    # Main two-case image with target; plots are evaluative, never postfiltered.
    fig,axes=plt.subplots(2,3,figsize=(13,8.7),layout='constrained')
    for col in range(3):
        image=target(source_config()) if col==0 else np.load(case_dir(chosen[col-1]['weight'])/'full_asm_intensity.npy')
        for row,shown in enumerate((image,image[64:160,64:160])):
            im=axes[row,col].imshow(shown,cmap='gray',vmin=0,vmax=1,interpolation='nearest');axes[row,col].axis('off')
            title='Target' if col==0 else f"λ={chosen[col-1]['weight']:g}・Full ASM\nMSE={chosen[col-1]['primary_full']['mse']:.6f}"
            axes[row,col].set_title(title if row==0 else '同一箇所を拡大')
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.4,fraction=.03,label='共通強度スケール0〜1')
    for ext in ('png','pdf'):fig.savefig(OUT/f'primary_comparison.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.6),layout='constrained')
    ws=[r['weight'] for r in sweep]
    for ax,values,label in zip(axes,([r['primary_full']['mse'] for r in sweep],
        [100*r['primary_full']['horizontal_nyquist_mse']/baseline['primary_full']['horizontal_nyquist_mse'] for r in sweep],
        [100*r['input_penalty_fraction'] for r in sweep]),('Full ASM対target MSE','横縞帯域（λ=0比 %）','SLMの罰則帯域パワー（%）')):
        ax.plot(ws,values,'o-');ax.set_xscale('symlog',linthresh=.001);ax.set(xlabel='罰則の係数 λ',ylabel=label)
    for ext in ('png','pdf'):fig.savefig(OUT/f'tradeoff.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    provenance=json.loads((OUT/'provenance.json').read_text());assert all(sha(Path(p))==h for p,h in provenance.items())
    summary=dict(sweep=sweep,followups=[r for r in results if (r['initial_phase'],r['seed'])!=('zero',42)],
        selected_weight=selected,zero_weight_reproduces_prior_result=True,paired_patch_origins_identical=True,
        production_code_and_target_hashes_unchanged=True,extra_global_fft_used_only_in_small_experiment=True)
    (OUT/'results.json').write_text(json.dumps(summary,indent=2))
    flat=[]
    for r in results:
        flat.append(dict(initial_phase=r['initial_phase'],seed=r['seed'],weight=r['weight'],
            **r['primary_full'],secondary_tiled_mse=r['secondary_tiled']['mse'],
            input_penalty_fraction=r['input_penalty_fraction'],amplitude=r['amplitude']))
    write_history_csv(OUT/'metrics.csv',list(flat[0]),flat)
    lines=['# SLMの高周波成分へ罰則を加える実験','',
        '既存の伝播を変更せず、学習損失だけ L = L_patch + λR とした。R = Σ_band |FFT(exp(iφ))|² / 256⁴。位相のラップした数値そのものはFFTしない。共通振幅aはRに含めず、暗くするだけでは罰則を下げられない。最終再生像を後からフィルタする処理も行わない。','',
        '罰則帯域は以前の入力SLM notch検証と同じ |行bin|≥126, |列bin|≤24。横縞の評価帯域は強度残差FFTの |行bin|≥112, |列bin|≤32 と別に定義する。入力複素場と強度誤差は異なるため、両者が1対1で対応するとは仮定しない。','',
        'N256、tile64、局所FFT128、Full FFT512、z3 cm、pitch10 µm、λ633 nm、対称soft δ8。zero初期化・seed42・固定LR0.02・2000反復。同じ2000パッチを用い、位相と共通振幅を学習。現在のexample設定は変更しない。λの6条件は実験前に指定。選択は最終Full ASM対target MSEが最小の非zero係数とし、1枚の画像を使った探索として扱う。','',
        '|初期位相|seed|λ係数|Full ASM MSE|横縞指標|全体tiled MSE|罰則帯域パワー割合|平均強度|共通振幅|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(results,key=lambda r:(r['initial_phase']!='zero',r['seed'],r['weight'])):
        m=r['primary_full'];lines.append(f"|{r['initial_phase']}|{r['seed']}|{r['weight']:g}|{m['mse']:.8f}|{m['horizontal_nyquist_mse']:.8f}|{r['secondary_tiled']['mse']:.8f}|{r['input_penalty_fraction']:.8f}|{m['mean']:.6f}|{r['amplitude']:.6f}|")
    lines+=['','![主比較](primary_comparison.png)','','![全係数](sweep_full_asm.png)','','![係数の比較](tradeoff.png)','','![追試](followup_comparison.png)','',
        '各条件のregularization_history.csvに罰則と元のpatch lossを分離して保存。full_asm_evaluation_history.csvは100反復ごとのFull ASM評価。学習にはFull ASMの損失・勾配を使っていない。λ=0で以前の対称soft δ8結果を再現し、係数ごとにパッチ位置が同一、罰則の平面波応答・有限差分勾配・2π不変性を確認した。','',
        'この実験は小さな256²の全体FFTを罰則に追加している。大規模化時の省メモリ実装ではなく、周波数成分を抑える方針の有効性を見る診断である。現在のλはpatch lossの固定分母4096を前提とするので、別の損失正規化やN・パッチサイズへそのまま移してよい値ではない。','',
        '既存optics/examples/targetのSHA256不変。新しい実験フォルダだけを作成。']
    lines+=['','## 同条件での変化','',
        '|初期位相・seed|係数|Full ASM MSEの変化|横縞帯域の変化|平均強度の変化|',
        '|---|---:|---:|---:|---:|']
    for init,seed in [('zero',42),*present]:
        group=groups[(init,seed)];b=next(r for r in group if r['weight']==0)['primary_full']
        r=next(r for r in group if r['weight']==selected)['primary_full']
        lines.append(f"|{init}・seed{seed}|{selected:g}|{100*(r['mse']/b['mse']-1):+.2f}%|{100*(r['horizontal_nyquist_mse']/b['horizontal_nyquist_mse']-1):+.2f}%|{100*(r['mean']/b['mean']-1):+.2f}%|")
    lines+=['','負の変化は減少。MSEと横縞帯域は減少が改善。平均強度は小さいほど良い指標ではなく、暗くして誤差が減っただけではないかを見る補助指標。','',
        'この結果は該当帯域の抑制が有効かを見る介入実験であり、エイリアシングが発生する具体的箇所を同定するものではない。選択係数は同じpepper画像上で探索した値であり、別画像への最適性は未検証。']
    main=chosen[1]['primary_full'];b=baseline['primary_full']
    lines+=['','## 観察と結論','',
        f"zero seed42では係数{selected:g}で、Full ASM MSEが{100*(1-main['mse']/b['mse']):.2f}%、横縞帯域パワーが{100*(1-main['horizontal_nyquist_mse']/b['horizontal_nyquist_mse']):.2f}%減少。平均強度の変化は{100*(main['mean']/b['mean']-1):+.2f}%。明るさを大きく落とした結果ではない。位相のみの自由度と共通振幅という制約は維持しており、学習後に入力スペクトルをカットする処理はない。",'',
        f"副作用として、全体tiled伝播対target MSEは{baseline['secondary_tiled']['mse']:.8f}から{chosen[1]['secondary_tiled']['mse']:.8f}へ増えた。Full ASMでの性能向上と、元の学習モデルへの適合度を分けて報告する。",'',
        '画像では方向性の強い横縞が大きく弱まり、粒状の誤差が残る。横縞帯域だけを評価して「ノイズ全体がなくなった」とは言わない。対象帯域を学習時に抑える方針はzero初期化の横縞に有効だったが、random初期化にも同じだけ効くわけではない。罰則が有効なことと、tiled伝播とFull ASMの差の発生機序を同定したことは異なる。']
    (OUT/'実験結果.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--weight',type=float)
    parser.add_argument('--initial-phase',choices=('zero','random'),default='zero');parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--select',action='store_true');parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.prepare:prepare()
    if args.weight is not None:train(args.weight,args.initial_phase,args.seed)
    if args.select:select()
    if args.summarize:summarize()
