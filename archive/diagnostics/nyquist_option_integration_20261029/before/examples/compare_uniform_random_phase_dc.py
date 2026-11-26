"""Compare uniform and per-pixel random phase using the production optics.

Run: MPLCONFIGDIR=/private/tmp/codex-mpl-cache .venv/bin/python examples/compare_uniform_random_phase_dc.py

Amplitude is one in every input pixel. Main outputs are produced by the
existing optics classes. The inclusive mask is a process-local historical
control. DC diagnostics retain each input tile's actual, distinct FFT.
"""
from __future__ import annotations

from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import optics.shifted_asm as shifted
from optics.propagation import AngularSpectrum
from verify_dc_nine_quarters import inclusive_mask, relative_error, output_tiles_to_plane

PLAN=ROOT/"diagnostics/random_phase_dc_20261028/experiment_plan.json"
OUT=ROOT/"outputs/compare_uniform_random_phase_dc"
UNIFORM=ROOT/"outputs/verify_dc_nine_quarters"
MODES=("full_ASM","inclusive","half_weight")
LABELS={"full_ASM":"Full ASM","inclusive":"従来：境界1","half_weight":"修正後：境界1/2"}
COLORS={"full_ASM":"#145DA0","inclusive":"#B33D33","half_weight":"#0F766E"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def statistics(values):
    a=np.asarray(values,dtype=np.float64)
    return dict(n=len(a),mean=float(a.mean()),sd=float(a.std(ddof=1)),sem=float(a.std(ddof=1)/np.sqrt(len(a))),minimum=float(a.min()),maximum=float(a.max()))


def local_spectra(field,t,pad_factor):
    nt=field.shape[0]//t; m=t*pad_factor; off=(m-t)//2
    tiles=field.reshape(nt,t,nt,t).permute(0,2,1,3).reshape(nt*nt,t,t)
    padded=field.new_zeros((nt*nt,m,m));padded[:,off:off+t,off:off+t]=tiles
    return torch.fft.fft2(padded)


def decomposition(value,dc,region):
    a,b=dc[region],(value-dc)[region]
    dc_power=float(a.abs().square().mean());other=float(b.abs().square().mean())
    cross=float((2*(a.conj()*b).real).mean());total=float(value[region].abs().square().mean())
    assert abs(dc_power+other+cross-total)<5e-6
    return dict(dc_mean_intensity=dc_power,non_dc_mean_intensity=other,interference=cross,total_mean_intensity=total,
                net_non_dc_effect=other+cross,dc_only_power_over_total=dc_power/total)


def measurements(value,reference,selected,energy):
    a=value.abs().square();b=reference.abs().square()
    return dict(whole_output_input_energy=float(a.sum()/energy),selected_mean_intensity=float(a[selected].mean()),
                selected_intensity_ratio_to_full=float(a[selected].mean()/b[selected].mean()),
                whole_energy_ratio_to_full=float(a.sum()/b.sum()),field_relative_error_to_full=relative_error(value,reference),
                selected_intensity_relative_error_to_full=relative_error(a[selected],b[selected]))


def make_figures(report):
    font=Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':12})
    vmax=math.ceil(max(float(np.load(OUT/f'z_{z:g}'/name/f'{mode}_intensity.npy').max())
                       for z in report['parameters']['distances_metres'] for name in ('uniform_zero','random_existing') for mode in MODES))
    for z in report['parameters']['distances_metres']:
        fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained')
        for row,name in enumerate(('uniform_zero','random_existing')):
            for col,mode in enumerate(MODES):
                values=np.load(OUT/f'z_{z:g}'/name/f'{mode}_intensity.npy')
                plt.imsave(OUT/f'z_{z:g}'/name/f'{mode}_display_intensity.png',values,cmap='gray',vmin=0,vmax=vmax)
                im=axes[row,col].imshow(values,cmap='gray',vmin=0,vmax=vmax)
                axes[row,col].set_title(LABELS[mode] if row==0 else '')
                axes[row,col].set_xticks([]);axes[row,col].set_yticks([])
                if col==0: axes[row,col].set_ylabel(('一様位相0','全面ランダム位相')[row],fontsize=14)
                axes[row,col].set_xlabel(f'中央タイル平均 {values[64:128,64:128].mean():.6f}')
                axes[row,col].plot([63.5,127.5,127.5,63.5,63.5],[63.5,63.5,127.5,127.5,63.5],color='#3399FF',lw=.7)
        fig.colorbar(im,ax=axes,shrink=.7,label=f'強度（全距離・全方式共通 0〜{vmax}）')
        fig.suptitle(f'振幅1を固定して位相だけを変更（z = {z*100:g} cm）\nランダム位相は既存のrandom_phase_256.npy、個別の明るさ正規化なし',fontsize=14)
        fig.savefig(OUT/f'z_{z:g}'/'uniform_random_intensity.png',dpi=170);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    ordered=sorted(report['ensemble'],key=lambda x:x['z_metres']);distances=[c['z_metres']*100 for c in ordered]
    for mode in ('inclusive','half_weight'):
        ensemble_key='selected_intensity_ratio_to_full';whole_key='whole_energy_ratio_to_full'
        zero=[next(c for c in report['cases'] if c['input_name']=='uniform_zero' and c['z_metres']==d/100) for d in distances]
        for ax,key in zip(axes,(ensemble_key,whole_key)):
            ax.plot(distances,[c['methods'][mode][key] for c in zero],'s--',color=COLORS[mode],label=f'一様位相 {LABELS[mode]}')
            ax.errorbar(distances,[c['methods'][mode][key]['mean'] for c in ordered],
                        yerr=[c['methods'][mode][key]['sd'] for c in ordered],fmt='o-',capsize=4,color=COLORS[mode],label=f'ランダム20種 {LABELS[mode]}')
    for ax,title in zip(axes,('中央タイルの平均強度比','全出力面のエネルギー比')):
        ax.axhline(1,color='#526170',ls=':');ax.set(title=title,xlabel='伝播距離 [cm]',ylabel='各位相に対応するFull ASMとの比')
        ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.savefig(OUT/'uniform_random_ratios.png',dpi=180);plt.close(fig)

    ordered_cases=[next(c for c in report['cases'] if c['z_metres']==.03 and c['input_name']==name) for name in ('uniform_zero','random_existing')]
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for ax,c in zip(axes,ordered_cases):
        for i,mode in enumerate(('inclusive','half_weight')):
            a=c['methods'][mode]['decomposition']['selected']
            values=[a['dc_mean_intensity'],a['non_dc_mean_intensity'],a['interference']]
            ax.bar(np.arange(3)+i*.35,values,width=.35,label=LABELS[mode],color=COLORS[mode])
        ax.set(xticks=np.arange(3)+.175,xticklabels=['DCだけ','非DCだけ','干渉項'],ylabel='平均強度',title='一様位相0' if c['input_name']=='uniform_zero' else '全面ランダム位相')
        ax.axhline(0,color='#526170',lw=.7);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=10)
    fig.suptitle('出力タイル(1,1)の強度分解（z = 3 cm、左右で縦軸範囲は異なる）')
    fig.savefig(OUT/'dc_decomposition_comparison.png',dpi=180);plt.close(fig)


def write_report(report):
    lines=['# 一様位相と全面ランダム位相の比較','',
           '振幅は全画素で1。位相だけを変更して、同じopticsの実装でFull ASM・従来の境界1・現在の境界1/2を比較した。入力256²、tile64²、タイルFFT128²、Full FFT512²、λ633nm、pitch10μm。評価タイルは0始まり(1,1)。距離2/3/4/5cm。','',
           '代表例は既存のdata/random_phase/random_phase_256.npy。追加の20種はNumPy PCG64のseed0〜19、各画素独立に位相を0〜2πから生成した。同じ入力を全方式・全距離に使う。最適化や振幅調整、画像別の正規化は行わない。','',
           '## 実行前の予測','',
           '局所FFTのDCパワー割合は、一様位相25%、独立ランダム位相の期待値0.0061035%。ランダム入力のDCだけの強度期待値は従来0.000137329、半重み0.0000343323。比は4であり、一様入力の5.0625倍という強度比とは異なる。','',
           '全周波数の従来／Fullの中央平均強度比は1程度で、約5倍より小さいと予測した。実行前に20乱数の平均比2未満を記述的な判定基準とし、全結果・SD・SEM・範囲を報告する。一般の入力への保証ではない。','',
           '## 代表例の明るさ','',
           '| 距離 | 入力位相 | Fullの中央平均 | 従来の中央平均 | 半重みの中央平均 | 従来／Full | 半重み／Full |','|---|---|---:|---:|---:|---:|---:|']
    for z in report['parameters']['distances_metres']:
        for name in ('uniform_zero','random_existing'):
            c=next(c for c in report['cases'] if c['input_name']==name and c['z_metres']==z);m=c['methods']
            lines.append(f"| {z*100:g} cm | {'一様位相0' if name=='uniform_zero' else 'ランダム代表例'} | {m['full_ASM']['selected_mean_intensity']:.6f} | {m['inclusive']['selected_mean_intensity']:.6f} | {m['half_weight']['selected_mean_intensity']:.6f} | {m['inclusive']['selected_intensity_ratio_to_full']:.4f} | {m['half_weight']['selected_intensity_ratio_to_full']:.4f} |")
    lines += ['', '![3cmの画像](z_0.03/uniform_random_intensity.png)','','## 20乱数での再現性','','| 距離 | 従来／Full 平均±SD | 従来／Full 範囲 | 半重み／Full 平均±SD | 半重み／Full 範囲 |','|---|---:|---:|---:|---:|']
    for c in report['ensemble']:
        a=c['methods']['inclusive']['selected_intensity_ratio_to_full'];b=c['methods']['half_weight']['selected_intensity_ratio_to_full']
        lines.append(f"| {c['z_metres']*100:g} cm | {a['mean']:.6f} ± {a['sd']:.6f} | {a['minimum']:.6f}〜{a['maximum']:.6f} | {b['mean']:.6f} ± {b['sd']:.6f} | {b['minimum']:.6f}〜{b['maximum']:.6f} |")
    lines += ['', '![Fullとの比](uniform_random_ratios.png)','','## DC・非DC・干渉の比較（3 cm）','',
              '各128FFTの局所DCを合成した場をDC、それ以外を非DCと定義する。Full FFT512のDC1点とは同じ分解ではない。強度はDCだけ＋非DCだけ＋干渉項。平均強度が一致しても、場や画素分布が一致するとは限らない。','']
    for scope,title in (('selected','出力タイル(1,1)'),('whole','全出力面256×256')):
        lines += [f'### {title}','','| 位相 | 方式 | DCだけ | 非DCだけ | 干渉項 | 合計 |','|---|---|---:|---:|---:|---:|']
        for name in ('uniform_zero','random_existing'):
            c=next(c for c in report['cases'] if c['input_name']==name and c['z_metres']==.03)
            for mode in ('inclusive','half_weight'):
                a=c['methods'][mode]['decomposition'][scope]
                lines.append(f"| {'一様位相0' if name=='uniform_zero' else 'ランダム代表例'} | {LABELS[mode]} | {a['dc_mean_intensity']:.9f} | {a['non_dc_mean_intensity']:.9f} | {a['interference']:.9f} | {a['total_mean_intensity']:.9f} |")
        lines.append('')
    lines += ['## 局所FFTのDCパワー割合','','| 入力 | DCパワー／総スペクトルパワー |','|---|---:|']
    for name in ('uniform_zero','random_existing'):
        value=report['input_statistics'][name]['local_dc_spectral_power_fraction']
        lines.append(f"| {'一様位相0' if name=='uniform_zero' else 'ランダム代表例'} | {value*100:.7f}% |")
    a=report['input_random_ensemble']['local_dc_spectral_power_fraction']
    lines += [f"| ランダム20種の平均±SD | {a['mean']*100:.7f}% ± {a['sd']*100:.7f}% |",'| ランダムの理論期待値 | 0.0061035% |','',
              'ランダム位相ではDC自体の振幅が小さく、タイル間のDC位相もそろわない。半重みで変わるのはDC1点だけではなく、境界に乗る非DC周波数も含むため、従来と修正版の残差をDCだけに帰属させない。','',
              '代表例では従来のDCだけの強度が半重みより小さい。位相が異なる複素振幅に重みを掛けると打ち消し方も変わるため、個々の乱数での大小は逆転し得る。DC強度の比4は独立ランダム位相に対する期待値の比であり、単一例ごとの固定倍率ではない。','',
              '20種については入力位相を固定した各コヒーレント伝播の結果を比較した。ランダム位相1枚を入れること自体をインコヒーレント照明とは解釈しない。','',
              '## 再現・検証','','実行：`MPLCONFIGDIR=/private/tmp/codex-mpl-cache .venv/bin/python examples/compare_uniform_random_phase_dc.py`。事前計画はdiagnostics/random_phase_dc_20261028。results.jsonに全88条件、入力統計、20種の統計、元ソースと位相ファイルのハッシュを保存。代表例と一様入力の複素場・強度・DC・非DCを保存。','',
              'opticsの本体と既存ランダム位相は不変。通常の出力はAngularSpectrumとTiledShiftedAngularSpectrumを呼び出す。従来境界は実験プロセス内のみで差替え・復元。DC分解の独立な逆FFT、単一タイルAPIとの一致、既存一様入力結果との一致、512²全域のFullエネルギー保存を確認。','']
    (OUT/'結果まとめ.md').write_text('\n'.join(lines),encoding='utf-8')


@torch.no_grad()
def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    plan_bytes=PLAN.read_bytes();plan=json.loads(plan_bytes);p=plan['parameters'];n=p['field_size'];t=p['tile_size'];nt=n//t;m=t*p['tile_pad_factor']
    started=datetime.now(timezone.utc).isoformat();assert PLAN.stat().st_mtime<datetime.fromisoformat(started).timestamp()
    (OUT/'experiment_plan_at_run.json').write_bytes(plan_bytes)
    source_files=[ROOT/'optics/shifted_asm.py',ROOT/'optics/propagation.py'];hashes={str(f):sha(f) for f in source_files}
    uniform_report=json.loads((UNIFORM/'results.json').read_text());assert hashes==uniform_report['production_source_sha256']
    phase_path=ROOT/p['representative_random_phase'];phase_hash=sha(phase_path)
    phase_existing=np.load(phase_path);assert phase_existing.shape==(n,n) and np.isfinite(phase_existing).all()
    phases={'uniform_zero':np.zeros((n,n),np.float32),'random_existing':phase_existing}
    for seed in p['independent_numpy_PCG64_seeds']:
        phases[f'random_seed_{seed}']=np.random.Generator(np.random.PCG64(seed)).uniform(0,2*np.pi,(n,n)).astype(np.float32)
    fields={name:torch.exp(1j*torch.from_numpy(phase)) for name,phase in phases.items()}
    spectra={name:local_spectra(field,t,p['tile_pad_factor']) for name,field in fields.items()}
    inputs={}
    for name,field in fields.items():
        torch.testing.assert_close(field.abs(),torch.ones_like(field.real),rtol=1e-6,atol=1e-6)
        sp=spectra[name];torch.testing.assert_close(sp.abs().square().sum(),field.abs().square().sum()*m*m,rtol=2e-6,atol=.1)
        inputs[name]=dict(local_dc_spectral_power_fraction=float(sp[:,0,0].abs().square().sum()/sp.abs().square().sum()),
            tile_dc_complex_real=sp[:,0,0].real.tolist(),tile_dc_complex_imag=sp[:,0,0].imag.tolist())
    selected=(slice(t,2*t),slice(t,2*t));whole=(slice(None),slice(None));target=5;off=(m-t)//2
    report=dict(parameters=p,plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),started_at_utc=started,
                production_source_sha256=hashes,representative_phase_sha256=phase_hash,script_sha256=sha(Path(__file__)),
                input_statistics=inputs,cases=[],ensemble=[])
    original_mask=shifted.shifted_asm_bandlimit_mask
    for z in p['distances_metres']:
        folder=OUT/f'z_{z:g}';folder.mkdir(exist_ok=True)
        full_model=AngularSpectrum(SimpleNamespace(nx=n,ny=n,lambdas=p['wavelength_metres']),z,p['pitch_metres'],p['pitch_metres'],pad_factor=p['full_pad_factor'])
        models={}
        for rule in p['boundary_rules']:
            with (nullcontext() if rule=='half_weight' else patch.object(shifted,'shifted_asm_bandlimit_mask',inclusive_mask)):
                models[rule]=shifted.TiledShiftedAngularSpectrum(field_size=n,tile_size=t,wavelength=p['wavelength_metres'],z=z,pitch=p['pitch_metres'],pad_factor=p['tile_pad_factor'],bandlimit=True)
        for name,field in fields.items():
            reference=full_model(field);values={'full_ASM':reference};item=dict(z_metres=z,input_name=name,methods={})
            item['methods']['full_ASM']=measurements(reference,reference,selected,float(field.abs().square().sum()))
            save=name in ('uniform_zero','random_existing')
            if save:
                dest=folder/name;dest.mkdir(exist_ok=True)
                # Main Full output remains the production class above.
                fm=n*p['full_pad_factor'];foff=(fm-n)//2;padded=field.new_zeros((fm,fm));padded[foff:foff+n,foff:foff+n]=field
                full_padded=torch.fft.ifft2(torch.fft.fft2(padded)*full_model.otf)
                torch.testing.assert_close(full_padded.abs().square().sum(),field.abs().square().sum(),rtol=2e-6,atol=.01)
                np.save(dest/'input_phase_radians.npy',phases[name]);np.save(dest/'input_field.npy',field.numpy())
            for rule,model in models.items():
                value=model(field);values[rule]=value
                coeffs=model.transfer_functions[:,:,0,0]@spectra[name][:,0,0]/(m*m)
                dc=output_tiles_to_plane(coeffs[:,None,None].expand(-1,t,t),nt,t)
                a=measurements(value,reference,selected,float(field.abs().square().sum()))
                a['decomposition']={scope:decomposition(value,dc,region) for scope,region in (('selected',selected),('whole',whole))}
                if save:
                    sp_rest=spectra[name].clone();sp_rest[:,0,0]=0
                    rest_independent=torch.fft.ifft2(sp_rest*model.transfer_functions[target])[:,off:off+t,off:off+t].sum(0)
                    torch.testing.assert_close(rest_independent+dc[selected],value[selected],rtol=2e-5,atol=4e-6)
                    a['independent_decomposition_max_error']=float((rest_independent+dc[selected]-value[selected]).abs().max())
                    for suffix,v in (('dc_field',dc),('non_dc_field',value-dc)):np.save(dest/f'{rule}_{suffix}.npy',v.numpy())
                item['methods'][rule]=a
            if name=='uniform_zero':
                for mode in MODES:torch.testing.assert_close(values[mode],torch.from_numpy(np.load(UNIFORM/f'z_{z:g}'/f'{mode}_field.npy')),rtol=2e-5,atol=4e-6)
            if name=='random_existing' and z==.03:
                pair_sum=torch.zeros((t,t),dtype=field.dtype)
                for row in range(nt):
                    for col in range(nt):
                        pair_sum+=shifted.shifted_asm_tile(field[row*t:(row+1)*t,col*t:(col+1)*t],wavelength=p['wavelength_metres'],z=z,pitch=p['pitch_metres'],shift_x=(1-row)*t*p['pitch_metres'],shift_y=(1-col)*t*p['pitch_metres'],pad_factor=p['tile_pad_factor'],bandlimit=True)
                torch.testing.assert_close(pair_sum,values['half_weight'][selected],rtol=2e-5,atol=4e-6)
            if save:
                for mode,value in values.items():np.save(dest/f'{mode}_field.npy',value.numpy());np.save(dest/f'{mode}_intensity.npy',value.abs().square().numpy())
                print(json.dumps(dict(z=z,input=name,selected={mode:a['selected_mean_intensity'] for mode,a in item['methods'].items()})),flush=True)
            report['cases'].append(item)
        subset=[c for c in report['cases'] if c['z_metres']==z and c['input_name'].startswith('random_seed_')]
        ensemble=dict(z_metres=z,methods={})
        for mode in MODES:
            keys=('selected_mean_intensity','whole_output_input_energy','selected_intensity_ratio_to_full','whole_energy_ratio_to_full','field_relative_error_to_full')
            ensemble['methods'][mode]={key:statistics([c['methods'][mode][key] for c in subset]) for key in keys}
            if mode!='full_ASM':
                ensemble['methods'][mode]['dc_selected_intensity']=statistics([c['methods'][mode]['decomposition']['selected']['dc_mean_intensity'] for c in subset])
        ensemble['descriptive_non_fivefold_criterion_passed']=ensemble['methods']['inclusive']['selected_intensity_ratio_to_full']['mean']<2
        report['ensemble'].append(ensemble)
        print(json.dumps(dict(z=z,random20_old_full_ratio=ensemble['methods']['inclusive']['selected_intensity_ratio_to_full'],random20_half_full_ratio=ensemble['methods']['half_weight']['selected_intensity_ratio_to_full'])),flush=True)
        del models
    report['input_random_ensemble']={'local_dc_spectral_power_fraction':statistics([v['local_dc_spectral_power_fraction'] for name,v in inputs.items() if name.startswith('random_seed_')])}
    assert shifted.shifted_asm_bandlimit_mask is original_mask
    assert all(sha(Path(f))==value for f,value in hashes.items()) and sha(phase_path)==phase_hash and PLAN.read_bytes()==plan_bytes
    report['production_sources_unchanged']=True;report['existing_phase_unchanged']=True
    report['all_non_fivefold_criteria_passed']=all(c['descriptive_non_fivefold_criterion_passed'] for c in report['ensemble'])
    report['completed_at_utc']=datetime.now(timezone.utc).isoformat()
    (OUT/'results.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    with (OUT/'summary.csv').open('w',newline='') as f:
        keys=['z_metres','input_name','method','selected_mean_intensity','whole_output_input_energy','selected_intensity_ratio_to_full','whole_energy_ratio_to_full']
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for c in report['cases']:
            for mode,a in c['methods'].items():w.writerow(dict(z_metres=c['z_metres'],input_name=c['input_name'],method=mode,**{k:a[k] for k in keys[3:]}))
    make_figures(report);write_report(report)
    print(f'Completed: {OUT}',flush=True)


if __name__=='__main__':main()
