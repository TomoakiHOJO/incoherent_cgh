"""CPU-only packaging of completed U50 cases; never touches the running job."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime,timezone
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from example_inc.summarize_hologram_sampling_study import plt


LABELS={'amplitude_only':'振幅面のみ4枚','phase_only':'位相面のみ4枚','both_planes':'両面4枚ずつ'}


def main(root):
    root=root.resolve()
    cases={}
    for case,label in LABELS.items():
        p=root/case/'result.json'
        if p.exists():
            q=json.loads(p.read_text())
            if q.get('status')=='complete':cases[case]=q
    if not cases:raise RuntimeError('No completed conditions available')
    dest=root/'completed_results';dest.mkdir(exist_ok=True)
    images=dest/'images';images.mkdir(exist_ok=True)
    target=np.load(root/'target.npy');curves={};summary=[]
    for case,q in cases.items():
        source=root/case;out=dest/case;out.mkdir(exist_ok=True)
        arrays={name:np.load(source/(name+'.npy')) for name in ('amplitude','phase','intensity','difference')}
        assert all(v.shape==(256,256) and np.isfinite(v).all() for v in arrays.values())
        assert arrays['amplitude'].min()>=0 and arrays['amplitude'].max()<=4
        assert abs(float(((arrays['intensity']-target)**2).mean())-q['eval_mse'])<1e-7
        assert abs(float(arrays['intensity'].mean()/target.mean())-q['intensity_ratio'])<2e-6
        np.testing.assert_allclose(arrays['difference'],arrays['intensity']-target,atol=1e-7)
        for name in ('result.json','history.csv','amplitude.npy','phase.npy','intensity.npy','difference.npy'):
            shutil.copyfile(source/name,out/name)
        with (source/'history.csv').open() as f:curves[case]=list(csv.DictReader(f))
        for name,array,cmap,lo,hi in [('reconstruction',arrays['intensity'],'gray',0,1),
            ('difference',arrays['difference'],'coolwarm',-.6,.6),('amplitude',arrays['amplitude'],'gray',0,4),
            ('phase',arrays['phase']%(2*np.pi),'twilight',0,2*np.pi)]:
            plt.imsave(out/(name+'.png'),array,cmap=cmap,vmin=lo,vmax=hi)
        summary.append(dict(condition=case,label=LABELS[case],updates=q['updates'],wavefronts=q['wavefronts'],
            eval_mse=q['eval_mse'],intensity_ratio=q['intensity_ratio'],training_seconds=q['training_seconds'],
            cumulative_propagations=q['cumulative_propagations'],source=str(source)))
    n=len(cases)+1;fig,axs=plt.subplots(2,n,figsize=(4*n,7.5),squeeze=False)
    for col,case in enumerate([None,*cases]):
        image=target if case is None else np.load(root/case/'intensity.npy')
        label='ターゲット' if case is None else LABELS[case]+f'\nMSE={cases[case]["eval_mse"]:.6f}'
        axs[0,col].imshow(image,cmap='gray',vmin=0,vmax=1);axs[0,col].set_title(label,fontsize=13)
        if case:axs[1,col].imshow(image-target,cmap='coolwarm',vmin=-.6,vmax=.6)
        else:axs[1,col].text(.5,.5,'下段：再生強度 − ターゲット\n符号付き差分 ±0.6',ha='center',va='center',transform=axs[1,col].transAxes)
    for ax in axs.flat:ax.axis('off')
    fig.suptitle('完了済み条件のみ：M=50、U統計量、N=256/T=64、seed42。全ホログラム・共通300波面評価。',fontsize=12)
    fig.tight_layout();fig.savefig(images/'01_reconstruction_and_difference.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(2,len(cases),figsize=(4*len(cases),7.5),squeeze=False)
    for col,case in enumerate(cases):
        axs[0,col].imshow(np.load(root/case/'amplitude.npy'),cmap='gray',vmin=0,vmax=4);axs[0,col].set_title(LABELS[case]+'\n振幅：0黒〜4白',fontsize=12)
        axs[1,col].imshow(np.load(root/case/'phase.npy')%(2*np.pi),cmap='twilight',vmin=0,vmax=2*np.pi);axs[1,col].set_title('位相：0〜2π',fontsize=12)
    for ax in axs.flat:ax.axis('off')
    fig.tight_layout();fig.savefig(images/'02_hologram_comparison.png',dpi=170);plt.close(fig)
    for index,(x,y) in enumerate([('updates','eval_mse'),('training_seconds','eval_mse'),('cumulative_propagations','eval_mse'),('updates','intensity_ratio')],3):
        fig,ax=plt.subplots(figsize=(10,5.5))
        for case,h in curves.items():ax.plot([float(q[x]) for q in h],[float(q[y]) for q in h],label=LABELS[case])
        if y=='eval_mse':ax.set_yscale('log')
        else:ax.axhline(1,color='black',ls='--',lw=.8)
        ax.set_xlabel({'updates':'更新回数','training_seconds':'累積学習時間（秒）','cumulative_propagations':'累積伝播回数（順伝播＋随伴）'}[x])
        ax.set_ylabel('全タイル再生MSE' if y=='eval_mse' else '平均再生強度比');ax.legend();ax.grid(alpha=.15)
        fig.tight_layout();fig.savefig(images/f'{index:02d}_{x}_{y}.png',dpi=170);plt.close(fig)
    plt.imsave(images/'target.png',target,cmap='gray',vmin=0,vmax=1)
    with (dest/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0].keys());writer.writeheader();writer.writerows(summary)
    for name in ('config.json','speed_profile.json','tests.log','target.npy'):
        shutil.copyfile(root/name,dest/name)
    meta=dict(packaged_utc=datetime.now(timezone.utc).isoformat(),completed_cases=list(cases),
        excluded_incomplete_cases=[k for k in LABELS if k not in cases],results=summary,
        new_optimization=False,live_job_changed=False,
        packaging_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (dest/'summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    text=['完了済み結果の先行共有（この時点のスナップショット）','',
        'M=50のU統計量。N=256、T=64、残す枚数k=4、seed42。通常ASM/ASM。',
        '片面のみを間引く場合、もう一方の面は全16枚。両ホログラムのパラメータを最適化する。',
        '各波面ごとに独立なマスク。評価時は両面とも全16枚・通常ASM/ASM・共通独立300波面（seed44）。強度の再正規化なし。',
        '波長633nm、10µm、Zh30mm/Z1 50mm、padding2。振幅0〜4、初期振幅1・random位相42、Adam0.05から最終更新で0へcosine。', '']
    for q in summary:text.append(f'{q["label"]}：{q["updates"]}更新、MSE={q["eval_mse"]:.8f}、平均強度比={q["intensity_ratio"]:.6f}、学習時間={q["training_seconds"]:.1f}秒。')
    text+=['', '未完了の条件：'+', '.join(LABELS[k] for k in meta['excluded_incomplete_cases']),
        '未完了条件の途中MSEや画像を、完成結果として含めていない。進行中の計算・checkpoint・statusは変更していない。',
        'images/01はターゲット・再生像・符号付き差分、02は振幅・位相ホログラム、03〜06は学習履歴。各条件フォルダに個別PNG、元配列、履歴、最終指標を保存。',
        '表示のみ：再生強度0〜1、差分±0.6、振幅0黒〜4白、位相は2πで折り返す。MSEは表示クリップ前。',
        '単一seed。2条件は同じ更新回数だが、必要な伝播回数は異なる。学習時間は評価・保存を除く。',
        '実計算：Windows WSL2 Ubuntu・RTX3070Ti。環境・ソフトウェア・Git commit・ソースハッシュはconfig.json。新たな最適化は行わず、CPUで完成ファイルだけを整理した。']
    (dest/'00_README.txt').write_text('\n'.join(text)+'\n')
    print(json.dumps(dict(folder=str(dest),completed_cases=list(cases),results=summary),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
