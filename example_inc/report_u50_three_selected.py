"""Package three completed incoherent U50 runs, without new optimization."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from matplotlib import ticker

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.u50_report_data import load_u50_runs, u50_specs

OLD = ROOT / 'outputs_inc/2026-11-24_u_statistic_50waves_plane_thinning'
NEW = ROOT / 'outputs_inc/2026-11-24_u_statistic_50waves_both_k8'
SPECS = u50_specs(OLD, NEW)
from utils.study_figures import plt
from utils.study_io import copy_to_drive, status

ORDER=['phase4','amplitude4','both8']
LABELS={'phase4':'位相面4枚（振幅面16枚）',
        'amplitude4':'振幅面4枚（位相面16枚）','both8':'両面8枚ずつ'}
COLORS={'phase4':'#245B85','amplitude4':'#C46A21','both8':'#914C92'}
CONDITIONS='N=256、T=64、学習50波面・8,000更新、seed42。学習伝播：通常ASM / 通常ASM。'
EVALUATION='再生・評価は両面とも全16タイル、通常ASM / 通常ASM、共通の独立300波面。'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main(args):
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    images=root/'images';images.mkdir(exist_ok=True)
    specs={row[0]:row for row in SPECS}
    runs=load_u50_runs(OLD, NEW, [specs[key] for key in ORDER])
    target=np.load(runs[0]['root']/'target.npy')
    summary=[];histories=[];hashes={};configs={}
    for run in runs:
        assert run['result']['updates']==8000 and run['result']['wavefronts']==50
        source=run['source'];out=root/run['key'];out.mkdir(exist_ok=True)
        arrays={name:np.load(source/(name+'.npy')) for name in ['intensity','amplitude','phase']}
        assert all(a.shape==(256,256) and np.isfinite(a).all() for a in arrays.values())
        assert arrays['amplitude'].min()>=0 and arrays['amplitude'].max()<=4
        np.testing.assert_array_equal(np.load(run['root']/'target.npy'),target)
        assert abs(float(((arrays['intensity']-target)**2).mean())-run['result']['eval_mse'])<1e-7
        for name,array,cmap,lo,hi in [('reconstruction',arrays['intensity'],'gray',0,1),
                                     ('amplitude',arrays['amplitude'],'gray',0,4),
                                     ('phase',arrays['phase']%(2*np.pi),'twilight',0,2*np.pi)]:
            plt.imsave(out/(name+'.png'),array,cmap=cmap,vmin=lo,vmax=hi)
        for name in ['intensity.npy','amplitude.npy','phase.npy','history.csv','result.json']:
            p=source/name;hashes[str(p.relative_to(ROOT))]=sha(p);shutil.copyfile(p,out/name)
        config_path=run['root']/'config.json';hashes[str(config_path.relative_to(ROOT))]=sha(config_path)
        configs[run['key']]=json.loads(config_path.read_text())
        run['arrays']=arrays
        result=run['result']
        summary.append(dict(condition=run['key'],label=LABELS[run['key']],retained_amplitude=run['ka'],
            retained_phase=run['kp'],updates=result['updates'],training_wavefronts=50,evaluation_wavefronts=300,
            mse=result['eval_mse'],intensity_ratio=result['intensity_ratio'],source=str(source)))
        histories.extend(dict(condition=run['key'],label=LABELS[run['key']],**q) for q in run['history'])
    np.save(root/'target.npy',target);plt.imsave(root/'target.png',target,cmap='gray',vmin=0,vmax=1)

    def save_figure(fig,name):
        for text in fig.findobj(plt.matplotlib.text.Text):text.set_color('#000000')
        fig.savefig(images/name,dpi=180,facecolor='white');plt.close(fig)

    fig,axs=plt.subplots(1,4,figsize=(15,5.8))
    for col,run in enumerate([None,*runs]):
        image=target if run is None else run['arrays']['intensity']
        im=axs[col].imshow(image,cmap='gray',vmin=0,vmax=1)
        axs[col].set_title('ターゲット' if run is None else LABELS[run['key']]+f'\nMSE={run["result"]["eval_mse"]:.6f}',fontsize=13)
        axs[col].axis('off')
    fig.suptitle('インコヒーレントCGH：3条件の再生像',fontsize=19,y=.98)
    fig.text(.5,.9,CONDITIONS,ha='center',fontsize=11)
    fig.text(.5,.08,EVALUATION,ha='center',fontsize=11)
    fig.text(.5,.035,'強度の共通表示範囲0〜1。表示前の強度からMSEを計算し、再生強度の再正規化は行わない。',ha='center',fontsize=10)
    fig.subplots_adjust(left=.015,right=.9,top=.8,bottom=.16,wspace=.12)
    cax=fig.add_axes([.925,.25,.013,.44]);fig.colorbar(im,cax=cax,ticks=[0,.5,1]).set_label('再生強度',fontsize=11)
    save_figure(fig,'01_reconstructions.png')

    fig,axs=plt.subplots(2,3,figsize=(12,9.5))
    for col,run in enumerate(runs):
        amp=axs[0,col].imshow(run['arrays']['amplitude'],cmap='gray',vmin=0,vmax=4)
        phase=axs[1,col].imshow(run['arrays']['phase']%(2*np.pi),cmap='twilight',vmin=0,vmax=2*np.pi)
        axs[0,col].set_title(LABELS[run['key']],fontsize=14)
        for ax in axs[:,col]:ax.axis('off')
    fig.suptitle('最適化された振幅・位相ホログラム',fontsize=19,y=.98)
    fig.text(.5,.925,'学習中の間引きマスクは毎回変化。ここでは評価に使用した全面のホログラムを表示。',ha='center',fontsize=11)
    fig.text(.022,.68,'振幅ホログラム',rotation=90,ha='center',va='center',fontsize=14)
    fig.text(.022,.29,'位相ホログラム',rotation=90,ha='center',va='center',fontsize=14)
    fig.subplots_adjust(left=.065,right=.9,top=.86,bottom=.075,wspace=.12,hspace=.15)
    ca=fig.add_axes([.925,.54,.016,.29]);cp=fig.add_axes([.925,.13,.016,.29])
    fig.colorbar(amp,cax=ca,ticks=[0,2,4]).set_label('振幅：0黒〜4白',fontsize=11)
    bar=fig.colorbar(phase,cax=cp,ticks=[0,np.pi,2*np.pi]);bar.set_ticklabels(['0','π','2π']);bar.set_label('位相',fontsize=11)
    save_figure(fig,'02_optimized_holograms.png')

    fig,axs=plt.subplots(1,2,figsize=(14,6.7),gridspec_kw={'width_ratios':[1.4,1]})
    for run in runs:
        x=np.array([q['updates'] for q in run['history']]);y=np.array([q['eval_mse'] for q in run['history']])
        for ax in axs:ax.plot(x,y,color=COLORS[run['key']],label=LABELS[run['key']],lw=1.8)
        axs[0].plot(x[-1],y[-1],'o',color=COLORS[run['key']],ms=5)
    axs[0].set_yscale('log')
    axs[0].yaxis.set_major_locator(ticker.LogLocator(base=10,subs=(1,2,5)))
    axs[0].yaxis.set_major_formatter(ticker.FuncFormatter(lambda value,_:f'{value:.3g}'))
    axs[0].yaxis.set_minor_formatter(ticker.NullFormatter())
    axs[0].set_xlim(0,8000);axs[0].set_title('全更新（MSEは対数軸）',fontsize=14)
    axs[1].set_xlim(5000,8000);axs[1].set_title('終盤の拡大（線形軸）',fontsize=14)
    tail=[q['eval_mse'] for run in runs for q in run['history'] if q['updates']>=5000]
    margin=(max(tail)-min(tail))*.12
    axs[1].set_ylim(min(tail)-margin,max(tail)+margin)
    axs[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda value,_:f'{value:.4f}'))
    for ax in axs:
        ax.set_xlabel('更新回数');ax.set_ylabel('全タイル再生MSE');ax.grid(color='#D9D9D9',lw=.6);ax.set_axisbelow(True)
    fig.suptitle('インコヒーレントCGH：MSEと更新回数の推移',fontsize=19,y=.98)
    fig.text(.5,.915,CONDITIONS,ha='center',fontsize=11)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.085),ncol=3,fontsize=11,frameon=False)
    fig.text(.5,.035,'MSEは全タイル・共通300波面による評価値。学習U損失とは区別する。平滑化・再実験なし。',ha='center',fontsize=10)
    fig.subplots_adjust(left=.075,right=.98,top=.82,bottom=.26,wspace=.3)
    save_figure(fig,'03_mse_vs_updates.png')

    for name,rows in [('summary.csv',summary),('history.csv',histories)]:
        with (root/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader();writer.writerows(rows)
    metadata=dict(generated_utc=datetime.now(timezone.utc).isoformat(),aggregation_only=True,new_optimization=False,
        sources=summary,original_experiment_configs=configs,source_sha256=hashes,
        aggregation_environment=dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
            execution='Windows WSL2 Ubuntu, CPU-only aggregation; source experiments RTX3070Ti'),
        report_source_sha256=sha(Path(__file__)),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        notes=['Saved2026-11-24 experiments; original arrays/history/results unchanged',
               'All8000 updates; computational cost and per-plane tile exposure are not matched',
               'All training ASM/ASM, U-statistic over50 independent wave/mask samples; no shifted-ASM run mixed in'])
    (root/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    for name,expected in hashes.items():assert sha(ROOT/name)==expected
    lines=['2026-11-24 インコヒーレントCGH：指定3条件のまとめ（再実験なし）','',CONDITIONS,EVALUATION,
        '位相面4枚：振幅面は全16枚。振幅面4枚：位相面は全16枚。両面8枚：両面それぞれ8枚。',
        '波長633nm、pixel pitch10µm、Zh30mm、Z1 50mm、padding2。初期振幅1、初期位相random seed42、振幅制約0〜4。',
        '全条件で振幅・位相の両ホログラムを最適化。学習率0.05→0のcosine。自己項・干渉項補正とU統計量を使用。',
        '表示したホログラムは最適化後の全面。学習時の間引きマスクは各波面・各更新で変化するため、固定した使用タイルの図ではない。',
        'images/01：ターゲットと再生像、02：振幅（0黒〜4白）・位相（0〜2π）ホログラム、03：MSEと更新回数（全区間と終盤拡大）。',
        '各条件フォルダにも再生像・振幅・位相の個別PNGと元配列・履歴を保存。MSEは表示クリップ前の生強度で計算する。',
        '評価は両面全タイル・通常ASM/ASM・独立300波面(seed44)。強度補正や再正規化なし。学習U損失と区別する。',
        '原データと元実験の設定・環境・seedはmetadata.json。単一seed。全条件8000更新だが計算量・タイル使用回数は揃っていない。','']
    lines.extend(f'{r["label"]}：MSE={r["mse"]:.8f}、平均強度比={r["intensity_ratio"]:.6f}。' for r in summary)
    (root/'README.txt').write_text('\n'.join(lines)+'\n')
    if not args.no_drive_copy:copy_to_drive(root)
    status(root,'complete',aggregation_only=True,cloud_sync='disabled' if args.no_drive_copy else 'not independently verified')
    print(json.dumps(dict(folder=str(root),results=summary),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs_inc/2026-11-25_incoherent_u50_three_conditions')
    parser.add_argument('--no-drive-copy',action='store_true');main(parser.parse_args())
