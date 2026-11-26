"""Exploratory soft-bandlimit tests; production optics files remain unchanged.

Run: MPLCONFIGDIR=/private/tmp/codex-mpl-cache .venv/bin/python examples/assess_soft_shifted_asm.py

The centered cosine relaxes the original phase-slope boundary by a small
transition width. It preserves its half weight but is not strictly confined
to the original alias-avoidance region. No input or output is optimized.
"""
from contextlib import nullcontext
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import optics.shifted_asm as shifted
from verify_dc_nine_quarters import full_asm,relative_error

PLAN=ROOT/'diagnostics/soft_mask_feasibility_20261028/experiment_plan.json'
OUT=ROOT/'outputs/assess_soft_shifted_asm'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def soft_mask(width_pixels,kind='centered'):
    def mask(fx,fy,**kw):
        rad=kw['wavelength']**-2-fx.square()-fy.square();valid=rad>0
        fz=torch.where(valid,rad.clamp(min=0).sqrt(),torch.ones_like(rad))
        S=fx.shape[0]*kw['pitch']/2;delta=width_pixels*kw['pitch']
        def one_axis(g):
            r=g.abs()
            if kind=='centered':
                v=((r-S)/delta).clamp(-1,1)
                return (.5*(1-torch.sin(math.pi*v/2))).float()
            v=((r-(S-2*delta))/(2*delta)).clamp(0,1)
            return (.5*(1+torch.cos(math.pi*v))).float()
        return valid*one_axis(kw['shift_x']-kw['z']*fx/fz)*one_axis(kw['shift_y']-kw['z']*fy/fz)
    return mask


def measure(v,reference,control,energy):
    intensity=v.abs().square();sl=(slice(64,128),slice(64,128))
    return dict(field_relative_error=relative_error(v,reference),intensity_relative_error=relative_error(intensity,reference.abs().square()),
                output_input_energy=float(intensity.sum()/energy),selected_mean_intensity=float(intensity[sl].mean()),
                field_error_to_float64_full=relative_error(v,control))


def make_plots(report):
    font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc');font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':12,'axes.unicode_minus':False})
    widths=report['plan']['parameters']['soft_transition_half_width_pixels']
    chosen=report['selection']['chosen_method']
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    cases=('uniform','random_existing','single_tile')
    for ax,name in zip(axes,cases):
        for z,color in ((.03,'#145DA0'),(.05,'#D68132')):
            records=[c for c in report['cases'] if c['z_metres']==z and c['input_name']==name]
            hard=next(c for c in records if c['method']=='hard')
            soft=[next(c for c in records if c['method']==f'centered_{w:g}') for w in widths]
            ax.plot(widths,[c['metrics']['field_relative_error'] for c in soft],'o-',color=color,label=f'{z*100:g} cm ソフト')
            ax.axhline(hard['metrics']['field_relative_error'],ls='--',color=color,label=f'{z*100:g} cm 現行')
        ax.set(xscale='log',xlabel='遷移の半幅 δ [画素相当]',ylabel='Full ASMとの複素場相対誤差',title={'uniform':'一様位相0','random_existing':'全面ランダム位相','single_tile':'単一入力タイル'}[name])
        ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('マスクの滑らかさと順伝播誤差（入力・振幅・FFTサイズは固定）')
    fig.savefig(OUT/'width_sweep.png',dpi=180,bbox_inches='tight');plt.close(fig)

    x=np.linspace(44,84,1000)
    fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
    ax.plot([44,64,64,84],[1,1,0,0],ls='--',color='#526170',label='現行（境界だけ1/2）')
    ax.scatter([64],[.5],color='#526170',s=35)
    for width,color in ((2,'#145DA0'),(8,'#0F766E'),(16,'#7C3FA0')):
        v=np.clip((x-64)/width,-1,1)
        ax.plot(x,.5*(1-np.sin(np.pi*v/2)),color=color,label=f'対称ソフト δ={width}')
    v=np.clip((x-(64-4))/4,0,1)
    ax.plot(x,.5*(1+np.cos(np.pi*v)),color='#B33D33',label='内側だけの減衰（対照）')
    ax.axvline(64,color='#526170',ls=':');ax.set(xlabel='位相勾配の絶対値 / pitch [画素相当]',ylabel='各軸の振幅重み',ylim=(-.05,1.05))
    ax.legend(fontsize=10);ax.grid(alpha=.2)
    fig.savefig(OUT/'mask_profiles.png',dpi=180,bbox_inches='tight');plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12,4.6),layout='constrained')
    name='optimized_B_zero';folder=OUT/'z_0.03'/name
    arrays=[np.load(folder/f'{m}_field.npy') for m in ('full_ASM','hard',chosen)]
    vmax=max(float(np.abs(a).max()**2) for a in arrays)
    for ax,a,label in zip(axes,arrays,('Full ASM','現行 境界1/2',f'共有幅のソフト {chosen}')):
        im=ax.imshow(np.abs(a)**2,cmap='gray',vmin=0,vmax=vmax);ax.set_title(label,fontsize=12);ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(im,ax=axes,shrink=.75,label='強度（3枚共通）')
    fig.suptitle('確認用の最適化済みSLM（3 cm、共有幅の選択には未使用）')
    fig.savefig(OUT/'optimized_holdout_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)


def write_report(report):
    selection=report['selection'];chosen=selection['chosen_method']
    lines=['# ソフトマスクによる順伝播差の予備検討','',
           '本体コードを変更せず、現在の半重みマスクと、境界の両側で滑らかに遷移するマスクを比較した。先行研究のsmooth band-limitingと同一実装を再現したものではなく、現在の位相勾配座標に対する対称コサイン遷移の探索。','',
           '## 方法と事前の選択規則','',
           '現在と同じg_x=s_x−z f_x/f_z、g_y=s_y−z f_y/f_zを使い、各軸で|g|≤S−δなら1、|g|≥S+δなら0、その間を[1−sin(π(|g|−S)/(2δ))]/2でつなぐ。元の境界|g|=Sでは1/2。2軸の積を振幅伝達関数に掛ける。δは画素相当0.25、0.5、1、2、4、8、16、32。','',
           '対称ソフトは元のNyquist境界の外にも弱い重みを付ける。厳密な帯域制限を緩める実験であり、エイリアシングが必ず消えるという方法ではない。FFT128、tile64、入力256、Full FFT512は固定。振幅や位相のフィッティング、出力の明るさ正規化、SLMの再最適化は行わない。','',
           '共有幅は3cmの一様位相・既存ランダム・単一タイルの複素場相対誤差の等重み平均で選ぶ。最適化済みB_zeroのSLM、seed100〜104のランダム入力、距離5cmは選択に使わず検証する。全幅の結果はresults.jsonに保存。','',
           f"選択結果：`{chosen}`。選択用平均誤差は現行{selection['baseline_discovery_mean_error']:.6f}、選択法{selection['chosen_discovery_mean_error']:.6f}。これはこの小規模な比較での選択で、一般的な最適幅ではない。",'',
           '## 同じ幅を使った比較','','| 距離 | 入力 | 現行の複素場誤差 | 選択法の複素場誤差 | 相対的な誤差減少 | 現行 Eout/Ein | 選択法 Eout/Ein |','|---|---|---:|---:|---:|---:|---:|']
    for z in report['plan']['parameters']['distances_metres']:
        for name in ('uniform','random_existing','single_tile','optimized_B_zero'):
            before=next(c['metrics'] for c in report['cases'] if c['z_metres']==z and c['input_name']==name and c['method']=='hard')
            after=next(c['metrics'] for c in report['cases'] if c['z_metres']==z and c['input_name']==name and c['method']==chosen)
            reduction=1-after['field_relative_error']/before['field_relative_error']
            lines.append(f"| {z*100:g} cm | {name} | {before['field_relative_error']*100:.3f}% | {after['field_relative_error']*100:.3f}% | {reduction*100:.2f}% | {before['output_input_energy']:.6f} | {after['output_input_energy']:.6f} |")
    lines += ['','![幅と誤差](width_sweep.png)','','## 独立ランダム入力での検証','','| 距離 | 現行の平均誤差 | 選択法の平均誤差 | 改善した乱数の数 |','|---|---:|---:|---:|']
    for item in selection['independent_random_validation']:
        lines.append(f"| {item['z_metres']*100:g} cm | {item['hard_mean_error']*100:.3f}% | {item['chosen_mean_error']*100:.3f}% | {item['improved_count']} / 5 |")
    lines += ['','## DCと内側だけの減衰','','対称ソフトの全幅で、同じ位置のDC重み1、隣接1/2、斜め隣接1/4が維持される。帯域の内側だけで0まで落とす対照では境界のDCが消え、一様入力の中央DC強度は1/16=0.0625へ落ちる。これは滑らかさとは別に、重なりの重みを保つ必要があることを示す。','',
              '![マスク形状](mask_profiles.png)','','## 制限と次の判断','','位相勾配の境界を外側へ緩めているので、改善を単にGibbs現象の除去だけに帰属させない。元のマスクが切った寄与を回復する効果も混ざる。出力エネルギーだけをFullに合わせても正しい場とは限らないため、複素場と強度の誤差を評価した。','',
              'Fullの主参照は既存AngularSpectrum。倍精度伝達位相の同じFFT512による対照の誤差もresults.jsonへ保存。今回の探索では入力・距離・画素ピッチが限られ、汎用の改善や最適化時の安定性は保証しない。','',
              '![選択に未使用の最適化済みSLM](optimized_holdout_comparison.png)','','## 文献','','Falaggis, Kozacki, Kujawinska (2013), Computation of highly off-axis diffracted fields using the band-limited angular spectrum method with suppressed Gibbs related artifacts, Applied Optics 52, 3288–3297. https://doi.org/10.1364/AO.52.003288 。出版社抄録で、急な矩形帯域制限によるリンギングと滑らかなフィルタによる対処を確認。今回のタイル合成法や対称コサイン窓への一般保証としては扱わない。','',
              '実行：`MPLCONFIGDIR=/private/tmp/codex-mpl-cache .venv/bin/python examples/assess_soft_shifted_asm.py`。予測・選択基準はdiagnostics/soft_mask_feasibility_20261028/experiment_plan.json。光学本体ソース・入力ファイルは変更していない。','']
    (OUT/'検討結果.md').write_text('\n'.join(lines),encoding='utf-8')


@torch.no_grad()
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    plan_bytes=PLAN.read_bytes();plan=json.loads(plan_bytes);p=plan['parameters'];n=p['field_size'];t=p['tile_size']
    source_paths=[ROOT/'optics/shifted_asm.py',ROOT/'optics/propagation.py'];hashes={str(f):sha(f) for f in source_paths}
    random_path=ROOT/'data/random_phase/random_phase_256.npy';saved=ROOT/'diagnostics/zero_patch_display_20261027/optimization'
    input_paths=[random_path,saved/'phase_hologram.npy',saved/'optimized_amplitude.npy'];input_hashes={str(f):sha(f) for f in input_paths}
    fields={'uniform':torch.ones((n,n),dtype=torch.complex64),
            'random_existing':torch.exp(1j*torch.from_numpy(np.load(random_path))),
            'single_tile':torch.zeros((n,n),dtype=torch.complex64),
            'optimized_B_zero':float(np.load(saved/'optimized_amplitude.npy'))*torch.exp(1j*torch.from_numpy(np.load(saved/'phase_hologram.npy')))}
    fields['single_tile'][64:128,64:128]=1
    for seed in p['independent_random_validation_seeds']:
        phase=np.random.Generator(np.random.PCG64(seed)).uniform(0,2*np.pi,(n,n)).astype(np.float32)
        fields[f'random_seed_{seed}']=torch.exp(1j*torch.from_numpy(phase))
    methods=[('hard',None)]+[(f'centered_{w:g}',soft_mask(w)) for w in p['soft_transition_half_width_pixels']]+[('inward_2',soft_mask(2,'inward'))]
    fx,fy=shifted.shifted_asm_frequency_grid(t*p['tile_pad_factor'],p['pitch_metres']);original=shifted.shifted_asm_bandlimit_mask
    report=dict(plan=plan,plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),started_at_utc=datetime.now(timezone.utc).isoformat(),
                production_source_sha256=hashes,input_file_sha256=input_hashes,cases=[],mask_support=[])
    assert PLAN.stat().st_mtime<datetime.fromisoformat(report['started_at_utc']).timestamp()
    (OUT/'experiment_plan_at_run.json').write_bytes(plan_bytes)
    for z in p['distances_metres']:
        references={name:full_asm(field,z,p)[:2] for name,field in fields.items()}
        for name,(reference,_) in references.items():
            dest=OUT/f'z_{z:g}'/name;dest.mkdir(parents=True,exist_ok=True);np.save(dest/'full_ASM_field.npy',reference.numpy())
        hard_support=None
        for method,mask in methods:
            with (nullcontext() if mask is None else patch.object(shifted,'shifted_asm_bandlimit_mask',mask)):
                model=shifted.TiledShiftedAngularSpectrum(field_size=n,tile_size=t,wavelength=p['wavelength_metres'],z=z,pitch=p['pitch_metres'],pad_factor=p['tile_pad_factor'],bandlimit=True)
            current_power=model.transfer_functions.abs().square()
            if method=='hard':hard_support=current_power>0
            else:
                report['mask_support'].append(dict(z_metres=z,method=method,
                    additional_nonzero_samples=int(((current_power>0)&~hard_support).sum()),
                    fraction_transfer_power_outside_hard=float(current_power[~hard_support].sum()/current_power.sum())))
            dc_coeff=model.transfer_functions[5,:,0,0].sum()/4
            expected_dc=.0625 if method.startswith('inward') else 1.
            torch.testing.assert_close(dc_coeff.abs().square(),torch.tensor(expected_dc),rtol=2e-6,atol=2e-6)
            for name,field in fields.items():
                value=model(field);reference,control=references[name]
                report['cases'].append(dict(z_metres=z,input_name=name,method=method,metrics=measure(value,reference,control,float(field.abs().square().sum()))))
                np.save(OUT/f'z_{z:g}'/name/f'{method}_field.npy',value.numpy())
            print(json.dumps(dict(z=z,method=method,errors={c['input_name']:round(c['metrics']['field_relative_error'],5) for c in report['cases'] if c['z_metres']==z and c['method']==method and c['input_name'] in ('uniform','random_existing','single_tile','optimized_B_zero')})),flush=True)
    candidates=[name for name,_ in methods if not name.startswith('inward')]
    objectives={method:float(np.mean([c['metrics']['field_relative_error'] for c in report['cases'] if c['method']==method and c['z_metres']==.03 and c['input_name'] in ('uniform','random_existing','single_tile')])) for method in candidates}
    chosen=min(objectives,key=objectives.get)
    report['selection']=dict(chosen_method=chosen,discovery_objectives=objectives,baseline_discovery_mean_error=objectives['hard'],chosen_discovery_mean_error=objectives[chosen],independent_random_validation=[])
    for z in p['distances_metres']:
        hard=[c['metrics']['field_relative_error'] for c in report['cases'] if c['z_metres']==z and c['method']=='hard' and c['input_name'].startswith('random_seed_')]
        after=[c['metrics']['field_relative_error'] for c in report['cases'] if c['z_metres']==z and c['method']==chosen and c['input_name'].startswith('random_seed_')]
        report['selection']['independent_random_validation'].append(dict(z_metres=z,hard_mean_error=float(np.mean(hard)),chosen_mean_error=float(np.mean(after)),improved_count=sum(b<a for a,b in zip(hard,after))))
    chosen_mask=dict(methods)[chosen]
    field=fields['random_existing'];pair_sum=torch.zeros((t,t),dtype=field.dtype)
    with (nullcontext() if chosen_mask is None else patch.object(shifted,'shifted_asm_bandlimit_mask',chosen_mask)):
        for row in range(4):
            for col in range(4):
                pair_sum+=shifted.shifted_asm_tile(field[row*t:(row+1)*t,col*t:(col+1)*t],wavelength=p['wavelength_metres'],z=.03,pitch=p['pitch_metres'],shift_x=(1-row)*t*p['pitch_metres'],shift_y=(1-col)*t*p['pitch_metres'],pad_factor=p['tile_pad_factor'],bandlimit=True)
    torch.testing.assert_close(pair_sum,torch.from_numpy(np.load(OUT/'z_0.03'/'random_existing'/f'{chosen}_field.npy'))[64:128,64:128],rtol=2e-5,atol=4e-6)
    assert shifted.shifted_asm_bandlimit_mask is original
    assert all(sha(Path(f))==h for f,h in hashes.items()) and all(sha(Path(f))==h for f,h in input_hashes.items()) and PLAN.read_bytes()==plan_bytes
    report['production_sources_unchanged']=True;report['inputs_unchanged']=True
    (OUT/'results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    make_plots(report);write_report(report)
    print(json.dumps(report['selection']),flush=True)


if __name__=='__main__':main()
