"""Make figures and a measured, qualified report for the patch2 stripe study."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from archive.optics.supplemental_diagnostics import nyquist_residual_metrics as metrics
from archive.utils.saved_coherent_hologram import full_model, load_input, sha

OUT = ROOT / "outputs/investigate_random_patch2_stripes_20261028"


def load_config():
    return json.loads((OUT / "source_snapshot/run_config.json").read_text())


def finish(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=180,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size':11,'axes.unicode_minus':False})
    cfg=load_config(); fixed=OUT/'fixed_slm'; t=np.load(fixed/'target.npy')
    fixed_metrics=json.loads((fixed/'metrics.json').read_text())
    widths=(4,8,16,24,32)
    runs=[json.loads((OUT/f'train_zero_delta_{w}/analysis_metrics.json').read_text()) for w in widths]
    random_run=json.loads((OUT/'train_random_delta_16/analysis_metrics.json').read_text())
    baseline=next(r for r in runs if r['width']==16)
    best=min(runs,key=lambda r:r['full']['mse']); best_width=int(best['width'])
    baseline_band=baseline['full']['horizontal_nyquist_mse']
    source_full=np.load(fixed/'full_intensity.npy')
    # Validate the learning controls: only mask width or initial phase differs.
    histories=[]
    for record in [*runs,random_run]:
        folder=OUT/f"train_{record['initialization']}_delta_{record['width']:g}"
        c=json.loads((folder/'run_config.json').read_text())
        for k in ('n','tile_size','patch_size','pitch_metres','wavelength_metres','distance_metres',
                  'pad_factor','num_iters','learning_rate','seed','target_image_path','patch_loss_denominator'):
            assert c[k]==cfg[k],(folder,k)
        with (folder/'patch_history.csv').open() as f:
            histories.append([(int(row['patch_top']),int(row['patch_left'])) for row in csv.DictReader(f)])
    assert all(h==histories[0] and len(h)==2000 for h in histories)
    repeat_i=np.load(OUT/'train_zero_delta_16/full_intensity.npy')
    assert abs(baseline['full']['mse']-fixed_metrics['full']['mse'])<1e-8
    # Fixed-SLM forward sweep.
    items=[('Target',t,None),('Full ASM',source_full,fixed_metrics['full']),
           ('Hard・境界1/2',np.load(fixed/'hard_half_intensity.npy'),fixed_metrics['hard_half'])]
    for w in (1,2,4,8,12,16,24,32,48):
        items.append((f'Soft δ={w}',np.load(fixed/f'soft_{w}_intensity.npy'),fixed_metrics['widths'][str(float(w))]))
    fig,axes=plt.subplots(3,4,figsize=(15,12),layout='constrained')
    for ax,(label,image,m) in zip(axes.flat,items):
        im=ax.imshow(image,cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.axis('off')
        ax.set_title(label+('' if m is None else f"\nMSE={m['mse']:.6f}"))
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.5,fraction=.025,label='強度（全画像共通0〜1）')
    fig.suptitle('保存SLMを固定し、評価時のδだけを変更（SLMはすべて同じ）',fontsize=16)
    finish(fig,'fixed_slm_width_sweep')
    # Matched training widths, both physical/full and tiled evaluation.
    fig,axes=plt.subplots(2,5,figsize=(19,8),layout='constrained')
    for col,r in enumerate(runs):
        w=int(r['width']);folder=OUT/f'train_zero_delta_{w}'
        for row,(kind,file,label) in enumerate((('full','full_intensity.npy','Full ASM'),
                                               ('tiled','reconstructed_A.npy','Tiled ASM'))):
            im=axes[row,col].imshow(np.load(folder/file),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axes[row,col].axis('off')
            axes[row,col].set_title(f"学習δ={w} / {label}\nMSE={r[kind]['mse']:.6f}")
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.45,fraction=.03,label='強度（共通0〜1）')
    fig.suptitle('学習時のδを変更して各2000反復：zero初期化・seed42・同一パッチ列',fontsize=16)
    finish(fig,'training_width_sweep')
    # Compact comparison emphasizing the same crop and no gain fitting.
    cases=[('zero・δ=16（現在の条件）',source_full,fixed_metrics['full']),
           (f'zero・δ={best_width}（今回の最小MSE）',np.load(OUT/f'train_zero_delta_{best_width}/full_intensity.npy'),best['full']),
           ('random・δ=16',np.load(OUT/'train_random_delta_16/full_intensity.npy'),random_run['full'])]
    fig,axes=plt.subplots(2,3,figsize=(13,9),layout='constrained')
    for col,(label,image,m) in enumerate(cases):
        for row,shown in enumerate((image,image[64:160,64:160])):
            im=axes[row,col].imshow(shown,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axes[row,col].axis('off')
            axes[row,col].set_title(f"{label}\nFull ASM MSE={m['mse']:.6f}" if row==0
                                   else f"同一箇所を拡大（96×96）\n横縞帯域の大きさ：{100*m['horizontal_nyquist_mse']/baseline_band:.1f}%")
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.55,fraction=.035,label='強度（共通0〜1、振幅の後調整なし）')
    fig.suptitle('2000反復後のSLMをFull ASMで再生：δ変更と初期位相の対照',fontsize=16)
    finish(fig,'comparison_and_crop')
    # Causal spectral ablation is diagnostic, not a new phase-only hologram.
    notch=np.load(fixed/'ablation_row_nyquist_narrow_intensity.npy')
    tile=np.load(fixed/'soft_16_intensity.npy')
    images=(source_full,tile,notch)
    spectra=[abs(np.fft.fftshift(np.fft.fft2(i.astype(float)-t.astype(float))))**2 for i in images]
    reference=max(float(s.max()) for s in spectra)
    fig,axes=plt.subplots(2,3,figsize=(14,9),layout='constrained')
    for col,(image,spec,label) in enumerate(zip(images,spectra,
            ('現在のSLM → Full ASM','同じSLM → Tiled soft δ16','SLMの該当帯域だけ除く → Full ASM\n原因切り分け用：振幅も変わる対照'))):
        axes[0,col].imshow(image[64:160,64:160],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        axes[0,col].axis('off');axes[0,col].set_title(label)
        im=axes[1,col].imshow(10*np.log10(np.maximum(spec/reference,1e-12)),origin='lower',
                             extent=(-128.5,127.5,-128.5,127.5),cmap='magma',vmin=-60,vmax=0,interpolation='nearest')
        axes[1,col].set_xlabel('列方向のFFT周波数番号');axes[1,col].set_ylabel('行方向のFFT周波数番号')
        axes[1,col].set_title('再生強度 − target の誤差スペクトル')
    fig.colorbar(im,ax=axes[1,:],orientation='horizontal',shrink=.6,fraction=.06,label='誤差パワー [dB]（共通最大値が0 dB）')
    finish(fig,'spectral_evidence')
    # Match the earlier sampler as an observational before/after control.
    old_source=ROOT/'outputs/inverseAwithtile_random_patch';old_dest=OUT/'old_random_patch_snapshot'
    if not old_dest.exists():shutil.copytree(old_source,old_dest)
    old_cfg=json.loads((old_dest/'run_config.json').read_text())
    for k in ('n','tile_size','patch_size','mask_type','mask_delta_pixels','initial_phase','seed',
              'learning_rate','num_iters','distance_metres','pitch_metres','wavelength_metres'):
        assert old_cfg[k]==cfg[k],k
    with torch.no_grad():old_i=full_model(old_cfg)(load_input(old_dest)).abs().square().numpy()
    old_metrics=metrics(old_i,t);np.save(old_dest/'full_intensity.npy',old_i)
    ablation=json.loads((fixed/'input_notch_ablation_metrics.json').read_text())
    patch_control=json.loads((fixed/'patch_objective_notch_control.json').read_text())
    reductions=dict(best_width=best_width,
        best_full_mse_reduction_percent=100*(1-best['full']['mse']/baseline['full']['mse']),
        best_horizontal_reduction_percent=100*(1-best['full']['horizontal_nyquist_mse']/baseline_band),
        random_horizontal_reduction_percent=100*(1-random_run['full']['horizontal_nyquist_mse']/baseline_band),
        notch_horizontal_reduction_percent=100*(1-ablation['row_nyquist_narrow']['horizontal_nyquist_mse']/fixed_metrics['full']['horizontal_nyquist_mse']),
        notch_full_mse_reduction_percent=100*(1-ablation['row_nyquist_narrow']['mse']/fixed_metrics['full']['mse']),
        notch_patch_loss_increase_percent=100*(patch_control['notched_mean_patch_loss']/patch_control['original_mean_patch_loss']-1))
    report=dict(training=runs,random_control=random_run,fixed_slm=fixed_metrics,
        input_notch_ablation=ablation,patch_objective_control=patch_control,old_sampler=old_metrics,
        reductions=reductions,training_origins_identical=True,
        repeated_delta16_full_max_absolute_difference=float(abs(source_full-repeat_i).max()))
    provenance=json.loads((OUT/'provenance.json').read_text())
    assert all(sha(Path(p))==h for p,h in provenance['original_output_sha256'].items())
    assert all(sha(Path(p))==h for p,h in provenance['code_and_target_sha256'].items())
    report['original_outputs_and_optics_code_unchanged']=True
    (OUT/'results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    lines=['# random_patch2の横縞：切り分け結果','',
      '## 結論','',
      '今回の横縞は、主に縦方向約2画素周期の成分が最適化後のSLMに作られたもの。タイル伝播ではその再生誤差が弱く見えるため、Full ASMより学習時に有利となるモデル差が確認された。',
      '単に再生時のsoftマスク境界を滑らかにすれば消える、という現象ではない。δ変更だけでは解消せず、zero/random初期化にも強く依存した。',
      'この観測は「滑らかな窓によるリンギングが唯一の原因」という説明を支持しない。既存のタイル分割・有限FFT・パッチ原点ごとの伝播の差のうち、どれが支配的かを完全に分離した結果ではない。','',
      '## 条件','',
      '保存SLMを固定した評価：hard境界1/2、soft δ=1,2,4,8,12,16,24,32,48。',
      '再最適化：zero初期化でδ=4,8,16,24,32、random初期化でδ=16。各2000反復、N256、tile64、FFT128、z3 cm、λ633 nm、pitch10 µm、LR0.02固定、seed42。同じパッチ原点列で比較。元のコード・保存SLMは変更していない。',
      'MSEは強度のクリッピング・ゲイン補正前。図は共通の0〜1表示。',
      '横縞指標は強度誤差スペクトルの |行周波数番号|≥112, |列周波数番号|≤32 のパワー和/N^4。縞だけの完全分離ではなく、ほぼ2画素周期の横縞を追う帯域指標である。 δ16zeroを100%とする。','',
      '## 学習時のδを変えた結果','',
      '|初期位相|δ|Full ASM対target MSE|Tiled対target MSE|Fullの横縞帯域（基準比）|',
      '|---|---:|---:|---:|---:|']
    for r in [*runs,random_run]:
        lines.append(f"|{r['initialization']}|{r['width']:g}|{r['full']['mse']:.8f}|{r['tiled']['mse']:.8f}|{100*r['full']['horizontal_nyquist_mse']/baseline_band:.1f}%|")
    lines+=['',f"今回のzero初期化でFull MSEが最小なのはδ={best_width}。Full MSEは{reductions['best_full_mse_reduction_percent']:.1f}%減ったが、横縞は残る。δ=4では横縞指標はさらに下がる一方、総MSEはδ=8とほぼ同程度で、タイル再生MSEは悪化した。",'',
      '![再最適化比較](comparison_and_crop.png)','',
      '## 原因を示す対照','',
      f"1. 同じSLMでは、Full ASMの横縞帯域パワーは{fixed_metrics['full']['horizontal_nyquist_mse']:.7f}、Tiled δ16は{fixed_metrics['widths']['16.0']['horizontal_nyquist_mse']:.7f}。評価時のマスク変更だけではSLMとFull ASM像は変わらない。",
      f"2. Full ASMの伝達位相をfloat64で計算しても、Full MSEは{fixed_metrics['full']['mse']:.7f}から{fixed_metrics['full_float64_phase']['mse']:.7f}への小さな差で、横縞は残った。",
      f"3. 入力SLMスペクトルの狭い帯域（|行番号|≥126, |列番号|≤24）のみ除くと、入力スペクトルパワーの{100*ablation['row_nyquist_narrow']['removed_input_spectral_power_fraction']:.2f}%の除去で、横縞指標が{reductions['notch_horizontal_reduction_percent']:.1f}%減少し、Full MSEも{reductions['notch_full_mse_reduction_percent']:.1f}%改善した。これは原因切り分け用で、振幅も変わるためphase-onlyの修正案としては扱わない。",
      f"4. 同じ帯域除去で、512個の独立な原点（seed4242）の平均学習patch lossは{patch_control['original_mean_patch_loss']:.7f}から{patch_control['notched_mean_patch_loss']:.7f}へ{reductions['notch_patch_loss_increase_percent']:.1f}%悪化。一方でFull ASMは改善する。学習モデルとFull ASMの評価が、当該成分について逆向きになることを確認した。paired差の標準誤差={patch_control['paired_mean_change_standard_error']:.7f}。",
      f"5. δ16のrandom初期化では横縞指標が{reductions['random_horizontal_reduction_percent']:.1f}%減った。ただし全体MSEの改善は小さく、横縞が減ることと総誤差が大幅に減ることは同義ではない。",
      f"6. 以前のrandom_patchの保存結果は、他の条件が一致し、Full MSE={old_metrics['mse']:.7f}、横縞指標={old_metrics['horizontal_nyquist_mse']:.7f}。patch2では総MSEと周辺の明るさが改善した一方、今回のzero初期化の軌道では横縞帯域が強くなった。1試行同士の比較なので全seedに一般化しない。",'',
      '![周波数と帯域除去の対照](spectral_evidence.png)','',
      '## 今回言える対処と限界','',
      f'設定を試すなら、zeroを保つ場合はδ={best_width}が今回のFull MSEの最小。横縞を優先する場合はrandom初期化が有効な対照だった。どちらも全入力・全seedへの最適値の保証ではない。',
      'δを広げるだけで解決するという結果ではなかった。モデル差により有利になる高周波成分を抑えるには、初期化・最適化軌道や、高周波を含む伝播モデルの整合性を別途検討する必要がある。入力帯域除去やFull ASM損失の追加を本体に実装したわけではない。','',
      '![固定SLMのδ比較](fixed_slm_width_sweep.png)','',
      '![学習δの全比較](training_width_sweep.png)','',
      '検証：δ16の再実行は保存結果のFull MSEを1e-8以内で再現。全6学習のパッチ原点2000個が完全一致。入力ファイル・標的・光学本体のハッシュ不変を確認。']
    (OUT/'調査結果.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(reductions,indent=2));print(OUT/'調査結果.md')


if __name__=='__main__':main()
