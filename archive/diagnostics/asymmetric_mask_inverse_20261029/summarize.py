"""Report inverse-design transfer performance separately from forward fidelity."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from archive.optics.supplemental_diagnostics import asymmetric_cosine_weight as weight
from utils.study_io import digest as sha

OUT = ROOT / 'outputs/asymmetric_mask_inverse_20261029'
CASES={'centered16':(16.,16.),'centered8':(8.,8.),
       'in2_out8':(2.,8.),'in4_out8':(4.,8.),
       'in4_out16':(4.,16.),'in8_out16':(8.,16.),
       'in2_out8_fixed':(2.,8.),'in4_out8_fixed':(4.,8.),'in4_out16_fixed':(4.,16.)}

LABELS={'centered16':'対称soft δ=16（現行）','centered8':'対称soft δ=8（参考）',
        'in2_out8':'非対称：内2・外8','in4_out8':'非対称：内4・外8',
        'in4_out16':'非対称：内4・外16','in8_out16':'非対称：内8・外16',
        'in2_out8_fixed':'内2・外8（外側cos固定）',
        'in4_out8_fixed':'内4・外8（外側cos固定）',
        'in4_out16_fixed':'内4・外16（外側cos固定）'}


def save(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=180,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


def main():
    font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size':11,'axes.unicode_minus':False})
    results={name:json.loads((OUT/name/'evaluation.json').read_text()) for name in CASES}
    baseline=results['centered16']['primary_full_asm']
    baseline_hv=baseline['horizontal_nyquist_mse']+baseline['vertical_nyquist_mse']
    asymmetric=[name for name in CASES if not name.startswith('centered')]
    best=min(asymmetric,key=lambda k:results[k]['primary_full_asm']['mse'])
    best_stripe=min(asymmetric,key=lambda k:results[k]['primary_full_asm']['horizontal_nyquist_mse'])
    # All trials must have identical optimization settings and sample origins.
    configs={name:json.loads((OUT/name/'run_config.json').read_text()) for name in CASES}
    origin_lists=[]
    for name in CASES:
        c=configs[name]
        assert c['initial_phase']=='zero' and c['num_iters']==2000 and c['seed']==42
        for key in ('n','tile_size','patch_size','pitch_metres','wavelength_metres','distance_metres',
                    'pad_factor','learning_rate','target_image_path','patch_loss_denominator'):
            assert c[key]==configs['centered16'][key],(name,key)
        with (OUT/name/'patch_history.csv').open() as stream:
            rows=list(csv.DictReader(stream))
        origin_lists.append([(int(r['patch_top']),int(r['patch_left'])) for r in rows])
    assert all(len(x)==2000 and x==origin_lists[0] for x in origin_lists)
    prior=ROOT/'outputs/investigate_random_patch2_stripes_20261028/train_zero_delta_16'
    prior_full=np.load(prior/'full_intensity.npy')
    new_full=np.load(OUT/'centered16/full_asm_intensity.npy')
    np.testing.assert_allclose(new_full,prior_full,rtol=0,atol=1e-5)
    # Profiles of the actual C1 interpolation.
    x=torch.linspace(-24,24,2001,dtype=torch.float64)
    fig,profile_axes=plt.subplots(2,1,figsize=(10,9),layout='constrained')
    for ax,keys,title in ((profile_axes[0],[k for k in CASES if not k.endswith('_fixed')],
            '最初の候補：内外とも滑らかに変形'),
            (profile_axes[1],[k for k in CASES if k.startswith('centered') or k.endswith('_fixed')],
            '追加対照：外側cosは対称マスクと同じ、内側のみ変更')):
        for name in keys:
            inner,outer=CASES[name]
            ax.plot(x.numpy(),weight(x,inner,outer,fixed_outer=name.endswith('_fixed')).numpy(),lw=2,label=LABELS[name])
        ax.set(xlabel='硬い境界からの距離 / pitch（負：内側、正：外側）',ylabel='各軸の振幅重み',
               ylim=(-.03,1.03),title=title)
        ax.legend(fontsize=9,ncol=2)
    save(fig,'candidate_profiles')
    # Primary endpoint: every image is Full ASM of that case's optimized SLM.
    fig,axes=plt.subplots(3,3,figsize=(14,14),layout='constrained')
    for ax,name in zip(axes.flat,CASES):
        m=results[name]['primary_full_asm']
        im=ax.imshow(np.load(OUT/name/'full_asm_intensity.npy'),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        ax.axis('off');ax.set_title(f"{LABELS[name]}\nFull ASM対target MSE={m['mse']:.6f}\n"
                                 f"横縞帯域：{100*m['horizontal_nyquist_mse']/baseline['horizontal_nyquist_mse']:.1f}%")
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.5,fraction=.03,label='強度：全画像共通0〜1（後からの振幅調整なし）')
    fig.suptitle('主評価：各マスクで2000反復したSLMを、変更していないFull ASMで再生\nzero初期化・seed42・同一パッチ列',fontsize=16)
    save(fig,'primary_full_asm_all_cases')
    # Compact full/crop comparison; selection uses Full ASM metrics only.
    selected=['centered16','centered8',best]
    fig,axes=plt.subplots(2,3,figsize=(13,9),layout='constrained')
    for col,name in enumerate(selected):
        image=np.load(OUT/name/'full_asm_intensity.npy');m=results[name]['primary_full_asm']
        for row,values in enumerate((image,image[64:160,64:160])):
            im=axes[row,col].imshow(values,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axes[row,col].axis('off')
            axes[row,col].set_title(f"{LABELS[name]}\nFull ASM MSE={m['mse']:.6f}" if row==0
                else f"同一箇所96×96を拡大\n横縞帯域：{100*m['horizontal_nyquist_mse']/baseline['horizontal_nyquist_mse']:.1f}%")
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.5,fraction=.035,label='強度（共通0〜1）')
    fig.suptitle('Full ASMでの性能比較：右列は非対称候補のうちFull MSEが最小のもの',fontsize=15)
    save(fig,'primary_comparison_and_crop')
    # The mask-sum diagnostic is separate from image quality.
    fig,axes=plt.subplots(3,3,figsize=(13,13),layout='constrained')
    for ax,name in zip(axes.flat,CASES):
        image=np.load(OUT/f'{name}_mask_sum.npy')
        im=ax.imshow(image,cmap='viridis',vmin=0,vmax=6,origin='lower',
                     extent=(-64.5,63.5,-64.5,63.5),interpolation='nearest')
        ax.set_title(LABELS[name]);ax.set_xlabel('列FFT周波数番号');ax.set_ylabel('行FFT周波数番号')
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.5,fraction=.035,label='振幅マスク重み合計（全候補のDC値は4）')
    save(fig,'auxiliary_mask_sums')
    auxiliary=json.loads((OUT/'auxiliary_fixed_slm_forward.json').read_text())
    validations=json.loads((OUT/'mask_validation.json').read_text())
    rows=[]
    for name,m in results.items():
        f=m['primary_full_asm']
        rows.append(dict(case=name,inner=CASES[name][0],outer=CASES[name][1],full_target_mse=f['mse'],
            horizontal_percent=100*f['horizontal_nyquist_mse']/baseline['horizontal_nyquist_mse'],
            vertical_percent=100*f['vertical_nyquist_mse']/baseline['vertical_nyquist_mse'],
            combined_hv_percent=100*(f['horizontal_nyquist_mse']+f['vertical_nyquist_mse'])/baseline_hv,
            mean_intensity=f['mean'],edge_mse=m['full_edge_mse'],edge_mean=m['full_edge_mean'],
            amplitude=m['amplitude'],tiled_target_mse=m['training_model_tiled']['mse']))
    with (OUT/'primary_results.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    provenance=json.loads((OUT/'provenance.json').read_text())
    changed=[p for p,h in provenance['existing_code_and_target_sha256'].items() if sha(Path(p))!=h]
    assert not changed,changed
    assert all(sha(Path(p))==h for p,h in provenance['historical_input_sha256'].items())
    summary=dict(primary_results=rows,best_asymmetric_by_full_mse=best,
        best_asymmetric_by_horizontal_band=best_stripe,
        fixed_input_forward_auxiliary=auxiliary,mask_validation=validations,
        all_patch_origins_identical=True,existing_code_unchanged=True,historical_input_unchanged=True,
        centered16_reproduction_max_error=float(abs(new_full-prior_full).max()))
    summary['comparison_to_controls']=dict(
        best_asymmetric_full_mse_reduction_vs_centered16_percent=100*(1-results[best]['primary_full_asm']['mse']/baseline['mse']),
        best_asymmetric_full_mse_change_vs_centered8_percent=100*(results[best]['primary_full_asm']['mse']/results['centered8']['primary_full_asm']['mse']-1),
        any_asymmetric_full_mse_beats_centered8=any(results[k]['primary_full_asm']['mse']<results['centered8']['primary_full_asm']['mse'] for k in asymmetric))
    (OUT/'results.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    lines=['# 非対称softマスク：逆問題で作ったSLMのFull ASM性能','',
      '## 主評価での結果','',
      f"非対称候補でFull ASM対target MSEが最小なのは{LABELS[best]}。現行δ16より{summary['comparison_to_controls']['best_asymmetric_full_mse_reduction_vs_centered16_percent']:.1f}%改善したが、対称δ8より{summary['comparison_to_controls']['best_asymmetric_full_mse_change_vs_centered8_percent']:.1f}%悪かった。今回の7非対称候補では、対称δ8をFull MSEで上回るものはなく、横縞も解消しなかった。",'',
      '## 今回の目的','',
      '主目的は、タイル伝播を用いて最適化したSLMを、変更していないFull ASMに通したときのtargetとの誤差と横縞を改善できるか。順伝播演算子の一致度は別の補助評価とし、候補の順位には使わない。',
      'この2つの問題の優劣は同じとは限らない。学習後の各SLMについてFull ASMで評価することを主評価とした。','',
      '## 条件とマスク','',
      '横縞が出た前回に合わせ、zero初期化・2000反復・seed42・N256・tile64・FFT128・z3 cm・LR0.02固定。全候補で2000個のパッチ原点は完全一致。位相と共通振幅aを学習し、評価時のゲイン調整なし。現在のexampleのrandom初期化・10000反復の設定は編集していない。',
      '対称cosの内外幅8/8、16/16を対照とし、非対称の内2/外8、内4/外8、内4/外16、内8/外16を試した。幅の単位は位相勾配座標/pitchであり、FFT周波数点数ではない。',
      '追加対照は内2/外8、内4/外8、内4/外16の3条件。こちらは外側曲線を対称cosと完全一致させ、内側だけを変形した。必要帯域内の減衰を減らす効果を、外側曲線の変更から切り分けるために追加した。',
      '境界は0.5、内側は1、外側は0へ単調に遷移。内外の幅が違っても境界で傾きが一致するよう、既存cosの横軸を区分2次関数で変形したC1曲線を使用。内外幅が等しい場合は従来cosへ戻る。式はexperiment.pyのweight関数に記載。',
      'すべての候補で出力(1,1)のDC重み合計4を確認。ただし非対称候補はDC近傍で合計が4を超えることを許容した設計で、その影響も含む実験。合計を4に正規化する補正は入れていない。','',
      '![実験マスク](candidate_profiles.png)','',
      '## 主評価：学習後のSLMをFull ASMで再生','',
      'MSEはクリッピング前の強度から計算。横縞指標は強度誤差スペクトルの |行番号|≥112, |列番号|≤32 のパワー和。対称δ16を100%とする。縦縞指標も軸を入れ替えて記録し、向きが変わっただけの改善を区別する。','',
      '|学習マスク|Full対target MSE|横縞帯域|縦横帯域合計|Full平均強度|',
      '|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"|{LABELS[row['case']]}|{row['full_target_mse']:.8f}|{row['horizontal_percent']:.1f}%|{row['combined_hv_percent']:.1f}%|{row['mean_intensity']:.5f}|")
    lines+=['','![主評価の全比較](primary_full_asm_all_cases.png)','',
      f"非対称候補のFull MSE最小は {LABELS[best]}。この順位は固定SLMでの順伝播誤差や学習モデルでのMSEによって決めていない。実際に改善したかは、上表で対称δ16およびδ8とのMSE・縞の両方を比較する。",'',
      '![主評価の拡大](primary_comparison_and_crop.png)','',
      '## 補助評価：共通の固定SLMで順伝播を比較','',
      '全マスクへ前回の同じ保存SLMを入力し、タイル伝播とFull ASMの複素場の相対差を測った。こちらは逆問題の性能とは別の実験であり、主評価を置き換えない。','',
      '|マスク|固定SLMでのfield relative error|マスク重み合計の最大|',
      '|---|---:|---:|']
    for name in CASES:lines.append(f"|{LABELS[name]}|{auxiliary[name]['field_relative_error']:.6f}|{validations[name]['max_mask_sum']:.6f}|")
    lines+=['','![重み合計の補助図](auxiliary_mask_sums.png)','',
      '## 限界と保存','',
      'この実験は横縞が出た条件・seed42での比較であり、すべての画像やseedへの一般化はしない。必要帯域の内側減衰を減らす仮説だけでなく、外側の寄与・DC近傍の重複重み・最適化軌道も同時に変わるため、改善または悪化を単一要因に断定しない。',
      '既存のoptics・examplesのpyファイル、標的画像、過去の入力スナップショットのSHA256不変を確認。変更は実験専用プロセス内の関数差し替えのみで、既存ソースへ反映していない。各候補の位相・振幅・再生強度・学習履歴・条件を各サブフォルダへ保存。カスタムマスクの再現にはexperiment.pyを使う。',
      '実行：experiment.py --prepare --validate --aux-forward、その後 --case <case名> で各候補を実行し、summarize.pyで図表を作る。']
    (OUT/'実験結果.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False));print(OUT/'実験結果.md')


if __name__=='__main__':main()
