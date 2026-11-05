"""Inverse-design test: inner soft delta8, half boundary, exactly zero outside.

No production source edits. Full ASM of each trained SLM is the primary endpoint.
"""
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import optics.shifted_asm as shifted
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum
from examples import inverseAwithtile_random_patch2 as optimizer
from examples.investigate_random_patch2_stripes import metrics,full_model,target,load_input

OUT=ROOT/'outputs/strict_outer_zero_inverse_20261029'
SOURCE=ROOT/'outputs/investigate_random_patch2_stripes_20261028/source_snapshot'
ORIGINAL=shifted.shifted_asm_bandlimit_mask
CASES=('centered8','inner8_half_outer0','hard_half')
LABELS={'centered8':'対称soft δ=8（従来）','inner8_half_outer0':'内側soft δ=8・境界1/2・外側0',
        'hard_half':'Hard：内側1・境界1/2・外側0'}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def cfg():return json.loads((OUT/'source_snapshot/run_config.json').read_text())


def make_mask(name):
    def mask(fx,fy,**kw):
        if name=='hard_half':
            return ORIGINAL(fx,fy,**{**kw,'mask_type':'hard','boundary_weight':.5})
        soft=ORIGINAL(fx,fy,**{**kw,'mask_type':'soft','mask_delta_pixels':8})
        if name=='centered8':return soft
        # Inclusive hard support keeps the original soft boundary value .5
        # per axis (corner .25) while setting every outside sample to zero.
        support=ORIGINAL(fx,fy,**{**kw,'mask_type':'hard','boundary_weight':1})
        return soft*support
    return mask


def tile_model(c):
    return SequentialTiledShiftedAngularSpectrum(field_size=c['n'],tile_size=c['tile_size'],
        wavelength=c['wavelength_metres'],z=c['distance_metres'],pitch=c['pitch_metres'],
        pad_factor=c['pad_factor'],bandlimit=True,mask_type='soft',mask_delta_pixels=8)


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():return
    shutil.copytree(SOURCE,OUT/'source_snapshot')
    paths=[*sorted((ROOT/'optics').glob('*.py')),*sorted((ROOT/'examples').glob('*.py'))]
    paths.append(Path(cfg()['target_image_path']))
    (OUT/'provenance.json').write_text(json.dumps(dict(code_and_target_sha256={str(p):sha(p) for p in paths},
        original_input_sha256={str(p):sha(p) for p in SOURCE.iterdir() if p.is_file()}),indent=2))
    (OUT/'plan.json').write_text(json.dumps(dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        hypothesis='The relaxed outer band may permit alias components that contribute to stripes after inverse design.',
        exact_new_mask='existing centered soft delta8 multiplied by inclusive hard support; inner and boundary weights unchanged, outside exactly zero',
        cases=CASES,primary='Full ASM target MSE and horizontal/vertical near-Nyquist residual after learning',
        settings=cfg(),training_steps=2000,initial_phase='zero',seed=42,
        same_patch_origins=True,no_output_gain_fitting=True,no_production_source_edits=True,
        caveat='The proposed mask has a .5-to-0 jump just outside the boundary; it is not the existing inward mask and is not claimed to eliminate all aliasing.'),indent=2))


def validate():
    c=cfg();fx,fy=shifted.shifted_asm_frequency_grid(128,c['pitch_metres'])
    base=dict(wavelength=c['wavelength_metres'],z=c['distance_metres'],pitch=c['pitch_metres'])
    totals={name:torch.zeros_like(fx,dtype=torch.float32) for name in CASES}
    for row in range(4):
        for col in range(4):
            kw=dict(**base,shift_x=(1-row)*64*c['pitch_metres'],shift_y=(1-col)*64*c['pitch_metres'])
            soft=make_mask('centered8')(fx,fy,**kw)
            clipped=make_mask('inner8_half_outer0')(fx,fy,**kw)
            support=ORIGINAL(fx,fy,**kw,mask_type='hard',boundary_weight=1)>0
            torch.testing.assert_close(clipped[support],soft[support],rtol=0,atol=0)
            assert bool(torch.all(clipped[~support]==0))
            for name in CASES:totals[name]+=make_mask(name)(fx,fy,**kw)
    for name,total in totals.items():
        assert total[0,0]==4
        np.save(OUT/f'{name}_mask_sum.npy',torch.fft.fftshift(total).numpy())
    (OUT/'mask_validation.json').write_text(json.dumps(dict(
        all_16_shifts_inner_and_boundary_bit_exact_to_centered8=True,
        every_outside_fft_sample_zero=True,dc_sums={name:float(v[0,0]) for name,v in totals.items()},
        strict_mask_is_not_existing_inward=True),indent=2))


def train(name):
    c=cfg();dest=OUT/name
    fields=dict(n='N',tile_size='TILE_SIZE',patch_size='PATCH_SIZE',pitch_metres='PITCH',
        wavelength_metres='WAVELENGTH',distance_metres='Z',pad_factor='PAD_FACTOR',bandlimit='BANDLIMIT',
        learning_rate='LR',use_learning_rate_schedule='USE_LEARNING_RATE_SCHEDULE',seed='SEED',
        full_evaluation_interval='FULL_EVAL_INTERVAL')
    for key,attr in fields.items():setattr(optimizer,attr,c[key])
    optimizer.DEVICE='cpu';optimizer.NUM_ITERS=2000;optimizer.INITIAL_PHASE='zero'
    optimizer.MASK_TYPE='soft';optimizer.BOUNDARY_WEIGHT=.5;optimizer.MASK_DELTA_PIXELS=8
    optimizer.TARGET_IMAGE_PATH=Path(c['target_image_path']);optimizer.OUTPUT_DIR=dest
    if not (dest/'run_config.json').exists():
        with patch.object(shifted,'shifted_asm_bandlimit_mask',make_mask(name)):optimizer.main()
    (dest/'experimental_mask.json').write_text(json.dumps(dict(name=name,
        description=LABELS[name],actual_mask='soft8 times inclusive hard support' if name=='inner8_half_outer0' else name,
        boundary_per_axis=.5,outside_zero=name!='centered8',
        reproduce_with='this experimental script; no production mask mode added'),indent=2,ensure_ascii=False))
    u=load_input(dest);t=target(c)
    with torch.no_grad():
        full=full_model(c)(u)
        with patch.object(shifted,'shifted_asm_bandlimit_mask',make_mask(name)):tiled=tile_model(c)(u)
    f=full.abs().square().numpy();i=tiled.abs().square().numpy()
    np.testing.assert_allclose(i,np.load(dest/'reconstructed_A.npy'),rtol=2e-5,atol=3e-6)
    np.save(dest/'full_asm_intensity.npy',f)
    record=dict(name=name,primary_full=metrics(f,t),secondary_tiled=metrics(i,t),
        amplitude=float(np.load(dest/'optimized_amplitude.npy')))
    (dest/'evaluation.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))


def summarize():
    font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
    font_manager.fontManager.addfont(str(font));plt.rcParams.update({
        'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':12,'axes.unicode_minus':False})
    results={name:json.loads((OUT/name/'evaluation.json').read_text()) for name in CASES}
    baseline=results['centered8']['primary_full']
    histories=[]
    for name in CASES:
        with (OUT/name/'patch_history.csv').open() as f:rows=list(csv.DictReader(f))
        histories.append([(int(r['patch_top']),int(r['patch_left'])) for r in rows])
        assert len(rows)==2000
    assert all(x==histories[0] for x in histories)
    previous=ROOT/'outputs/asymmetric_mask_inverse_20261029/centered8/full_asm_intensity.npy'
    np.testing.assert_allclose(np.load(OUT/'centered8/full_asm_intensity.npy'),np.load(previous),rtol=0,atol=1e-5)
    fig,axes=plt.subplots(2,3,figsize=(13.5,9),layout='constrained')
    for col,name in enumerate(CASES):
        image=np.load(OUT/name/'full_asm_intensity.npy');m=results[name]['primary_full']
        for row,shown in enumerate((image,image[64:160,64:160])):
            im=axes[row,col].imshow(shown,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axes[row,col].axis('off')
            axes[row,col].set_title(f"{LABELS[name]}\nFull ASM対target MSE={m['mse']:.6f}" if row==0 else
                f"同一箇所96×96を拡大\n横縞帯域：{100*m['horizontal_nyquist_mse']/baseline['horizontal_nyquist_mse']:.1f}%")
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.5,fraction=.035,label='強度：共通0〜1、評価時の振幅調整なし')
    fig.suptitle('主評価：各マスクで2000反復したSLMをFull ASMで再生\nzero初期化・seed42・全ケース同じパッチ列',fontsize=15)
    for ext in ('png','pdf'):fig.savefig(OUT/f'full_asm_comparison.{ext}',dpi=180,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
    x=np.linspace(-16,16,6401)
    soft=.5*(1-np.sin(np.pi*np.clip(x/8,-1,1)/2))
    clipped=soft*(x<=0);hard=np.where(x<0,1,np.where(x==0,.5,0))
    fig,ax=plt.subplots(figsize=(9,4.5),layout='constrained')
    ax.plot(x,hard,lw=2,ls=':',color='tab:green',label=LABELS['hard_half'],zorder=1)
    ax.plot(x,soft,lw=2,color='tab:blue',label=LABELS['centered8'],zorder=2)
    ax.plot(x,clipped,lw=2,ls='--',color='tab:orange',label=LABELS['inner8_half_outer0'],zorder=3)
    ax.scatter([0],[.5],color='tab:orange',s=25,zorder=4)
    ax.set(xlabel='境界からの距離 / pitch（負：内側、正：外側）',ylabel='各軸の振幅重み',
        title='今回の切り分け：内側の曲線と境界1/2を保ち、外側だけ完全に0')
    ax.legend(fontsize=10)
    for ext in ('png','pdf'):fig.savefig(OUT/f'profiles.{ext}',dpi=180,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13.5,9),layout='constrained')
    for col,name in enumerate(CASES):
        for row,(filename,key,label) in enumerate((('full_asm_intensity.npy','primary_full','Full ASM'),
                                                   ('reconstructed_A.npy','secondary_tiled','全体のtiled伝播'))):
            im=axes[row,col].imshow(np.load(OUT/name/filename),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axes[row,col].axis('off')
            axes[row,col].set_title(f"{LABELS[name]}\n{label} 対target MSE={results[name][key]['mse']:.6f}")
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.5,fraction=.035,label='共通強度スケール0〜1')
    fig.suptitle('各列は同じ学習済みSLM：Full ASMと全体のtiled伝播を区別',fontsize=15)
    for ext in ('png','pdf'):fig.savefig(OUT/f'full_and_tiled_secondary.{ext}',dpi=180,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
    dc_neighborhood={name:np.load(OUT/f'{name}_mask_sum.npy')[63:66,63:66].tolist() for name in CASES}
    (OUT/'mask_sum_dc_neighborhood.json').write_text(json.dumps(dc_neighborhood,indent=2))
    # Fixed-input forward fidelity is auxiliary, kept in its own file.
    c=cfg();u=load_input(OUT/'source_snapshot')
    with torch.no_grad():
        reference=full_model(c)(u);aux={}
        for name in CASES:
            with patch.object(shifted,'shifted_asm_bandlimit_mask',make_mask(name)):v=tile_model(c)(u)
            aux[name]=float(torch.linalg.vector_norm(v-reference)/torch.linalg.vector_norm(reference))
    (OUT/'auxiliary_fixed_input_forward.json').write_text(json.dumps(aux,indent=2))
    provenance=json.loads((OUT/'provenance.json').read_text())
    assert all(sha(Path(p))==h for group in provenance.values() for p,h in group.items())
    summary=dict(results=results,all_patch_origins_identical=True,existing_code_unchanged=True,
        primary_question='inverse designed SLM performance through unmodified Full ASM',
        horizontal_band_relative_to_centered8={name:results[name]['primary_full']['horizontal_nyquist_mse']/baseline['horizontal_nyquist_mse'] for name in CASES})
    (OUT/'results.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    lines=['# 内側soft δ8・境界1/2・外側0の実験','',
        '主評価は、各マスクで最適化したSLMを変更していないFull ASMへ通したときのtarget MSEと横縞。順伝播演算子の一致度は別の補助ファイルへ記録し、主評価と混同しない。','',
        '前回と同じN256、tile64、FFT128、z3 cm、λ633 nm、pitch10 µm、zero初期化、seed42、2000反復、固定LR0.02。全ケースでパッチ原点2000個は完全一致。振幅と位相を学習し、評価時のゲイン調整なし。現在のexampleの設定は変更していない。','',
        '新マスクは既存centered soft δ8に、境界を含むhard supportを乗算したもの。全16シフトで、帯域内と境界の値は対称soft δ8とビット単位で一致、外側の全FFT点が0、DC重み合計4を確認。境界が0の既存inwardとは異なる。境界直後に0.5から0の段差が残る。','',
        '|学習マスク|Full ASM対target MSE|横縞帯域（対称δ8比）|縦縞帯域パワー|Full平均強度|',
        '|---|---:|---:|---:|---:|']
    for name in CASES:
        m=results[name]['primary_full']
        lines.append(f"|{LABELS[name]}|{m['mse']:.8f}|{100*m['horizontal_nyquist_mse']/baseline['horizontal_nyquist_mse']:.1f}%|{m['vertical_nyquist_mse']:.8f}|{m['mean']:.6f}|")
    lines+=['','横縞帯域の定義は従来と同じ：強度誤差FFTの |行周波数番号|≥112, |列周波数番号|≤32 のパワー和/N^4。これはほぼ2画素周期の誤差を追う指標であり、全横縞を厳密に分離した量ではない。','',
        '## 結果の解釈','',
        '今回の新マスクは対称soft δ8よりFull ASM MSEが2.11%低く、横縞帯域パワーは15.72%低い。ただし目視でも横縞は明確に残った。Hardは横縞帯域が43.12%低い一方、Full ASM MSEは3.57%高い。横縞だけが減ることと画像全体が良くなることは一致しない。','',
        '従って「外側の成分が縞に寄与する可能性」は残るが、「外側の漏れさえ除けば横縞が消える」という説明では今回の結果を説明できない。エイリアシングそのものを否定した結果でもない。境界に1/2→0の不連続を残すため、切断に伴う振動の可能性も残る。','',
        '## 全体tiled再生での副作用（主評価とは別）','',
        '|学習マスク|全体tiled伝播対target MSE|', '|---|---:|']
    for name in CASES:lines.append(f"|{LABELS[name]}|{results[name]['secondary_tiled']['mse']:.8f}|")
    lines+=['',
        '新マスクでは全体tiled伝播のMSEが0.00784646から0.09608338に増大した。Full ASMの小幅な改善だけから採用を勧める結果ではない。','',
        '実測のマスク重み合計は、DCそのものでは全条件4。しかしDCから縦横に1FFT点ずつ離れた場所では、対称soft δ8は約4、新マスクは約2.70142。片軸だけ1点離れた場所では新マスクは約3.28720。外側の裾だけを切ると隣り合うマスクの補完関係が崩れ、DC以外で不足が生じる。これは重み合計の診断であり、そのまま全体電場の倍率になると主張するものではない。','',
        '![全体伝播の副作用](full_and_tiled_secondary.png)','',
        '![主評価](full_asm_comparison.png)','',
        '![マスク](profiles.png)','',
        '外側を完全に0にしても有限FFTでのすべてのエイリアシングがなくなったことを保証する実験ではない。外側の漏れだけを対称δ8から除き、学習後のFull ASM再生へどう影響するかを調べた。1画像・seed42の結果であり、他の初期値や画像への一般化はしない。',
        '既存optics/examplesのソース、標的、過去の入力スナップショットはSHA256不変。実験プロセス内だけ関数を差し替え、新しい出力フォルダだけに保存。再現はexperiment.py --prepare --validate、--case <case名>、最後に--summarize。']
    (OUT/'実験結果.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--validate',action='store_true')
    parser.add_argument('--case',choices=CASES);parser.add_argument('--summarize',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.prepare:prepare()
    if args.validate:validate()
    if args.case:train(args.case)
    if args.summarize:summarize()
