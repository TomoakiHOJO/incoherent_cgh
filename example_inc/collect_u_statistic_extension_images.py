"""Curate final extension images without rerunning optimization."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from example_inc.summarize_hologram_sampling_study import plt


def main(root):
    root=root.resolve()
    assert json.loads((root/'status.json').read_text())['research_results_complete']
    result=json.loads((root/'comparison.json').read_text())
    cases={q['condition']:q for q in result}
    old,new=cases['III_B_100'],cases['IV_B_100']
    assert old['updates']==new['updates']==8000
    assert old['cumulative_propagations']==new['cumulative_propagations']==8000000
    target=np.load(root/'target.npy')
    for q in (old,new):
        p=Path(q['source']);a=np.load(p/'amplitude.npy');phase=np.load(p/'phase.npy');image=np.load(p/'intensity.npy')
        assert all(x.shape==(256,256) and np.isfinite(x).all() for x in (a,phase,image))
        assert a.min()>=0 and a.max()<=4
        assert abs(float(((image-target)**2).mean())-q['eval_mse'])<1e-7
        assert abs(float(image.mean()/target.mean())-q['intensity_ratio'])<2e-6
    dest=root/'images';dest.mkdir(exist_ok=True)
    fig,axs=plt.subplots(2,3,figsize=(12,8))
    for col,(label,q) in enumerate([('ターゲット',None),('独立残差積 50+50波面',old),('U統計量 100波面',new)]):
        image=target if q is None else np.load(Path(q['source'])/'intensity.npy')
        axs[0,col].imshow(image,cmap='gray',vmin=0,vmax=1)
        axs[0,col].set_title(label+('' if q is None else f'\nMSE={q["eval_mse"]:.6f}'))
        if q is None:axs[1,col].text(.5,.5,'下段：再生強度 − ターゲット\n符号付き差分、共通範囲 ±0.6',ha='center',va='center',transform=axs[1,col].transAxes)
        else:axs[1,col].imshow(image-target,cmap='coolwarm',vmin=-.6,vmax=.6)
    for ax in axs.flat:ax.axis('off')
    fig.suptitle('N=256、T=64、位相4/16枚、seed42。両方8000更新・共通の独立300波面で評価。',fontsize=13)
    fig.tight_layout();fig.savefig(dest/'01_reconstruction_and_difference.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(9,8))
    for col,(label,q) in enumerate([('独立残差積 50+50波面',old),('U統計量 100波面',new)]):
        p=Path(q['source'])
        axs[0,col].imshow(np.load(p/'amplitude.npy'),cmap='gray',vmin=0,vmax=4);axs[0,col].set_title(label+'\n振幅：0（黒）〜4（白）')
        axs[1,col].imshow(np.load(p/'phase.npy')%(2*np.pi),cmap='twilight',vmin=0,vmax=2*np.pi);axs[1,col].set_title('位相：0〜2π')
    for ax in axs.flat:ax.axis('off')
    fig.tight_layout();fig.savefig(dest/'02_hologram_comparison.png',dpi=180);plt.close(fig)
    for src,name in [('updates_eval_mse','03_mse_vs_updates'),('training_seconds_eval_mse','04_mse_vs_training_time'),
                     ('cumulative_propagations_eval_mse','05_mse_vs_propagation_count'),('updates_intensity_ratio','06_mean_intensity_history')]:
        shutil.copyfile(root/'figures'/(src+'.png'),dest/(name+'.png'))
    p=Path(new['source'])
    for filename,label,array,cmap,hi in [
        ('07_U100_final_reconstruction','U統計量100波面・8000更新：最終再生像',np.load(p/'intensity.npy'),'gray',1),
        ('08_U100_final_amplitude','U統計量100波面・8000更新：振幅（0黒〜4白）',np.load(p/'amplitude.npy'),'gray',4),
        ('09_U100_final_phase','U統計量100波面・8000更新：位相',np.load(p/'phase.npy')%(2*np.pi),'twilight',2*np.pi)]:
        fig,ax=plt.subplots(figsize=(7,6.5));im=ax.imshow(array,cmap=cmap,vmin=0,vmax=hi)
        ax.set_title(label,fontsize=13);ax.axis('off')
        cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
        if hi==2*np.pi:cb.set_ticks([0,np.pi,2*np.pi],labels=['0','π','2π'])
        fig.tight_layout();fig.savefig(dest/(filename+'.png'),dpi=170);plt.close(fig)
    improvement=100*(1-new['eval_mse']/old['eval_mse'])
    summary=dict(mse_improvement_percent=improvement,conditions=result,
        scope='100-wavefront/8000-update comparison has matched8-million propagation budget. U30 is reference with2.4 million.',
        validated_saved_arrays=True,report_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (dest/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    shutil.copyfile(root/'comparison.csv',dest/'summary.csv')
    lines=['100波面・8000更新の結果（N=256、T=64、位相面4/16枚、seed42）','',
        f'独立残差積（50+50）：MSE {old["eval_mse"]:.8f}、平均強度比 {old["intensity_ratio"]:.6f}、学習時間 {old["training_seconds"]:.1f}秒。',
        f'U統計量（100独立マスク）：MSE {new["eval_mse"]:.8f}、平均強度比 {new["intensity_ratio"]:.6f}、学習時間 {new["training_seconds"]:.1f}秒。',
        f'同じ100波面・8000更新でMSEは{improvement:.1f}%低下。両方とも800万回伝播。',
        '同じ初期値・8000更新cosineスケジュール。振幅面は全16枚。再生は全ホログラム・通常ASM/ASM・共通独立300波面。強度の再正規化なし。',
        '単一seedの比較であり、改善はマスク独立化とU統計量導入を合わせた効果。両者の個別寄与を最終MSEからは分離できない。',
        '03〜06のグラフには30波面Uも参考表示。30波面Uの伝播は240万回であり、100波面と同じ計算予算ではない。',
        '表示：再生強度0〜1、差分は再生強度−targetの符号付き±0.6、振幅0黒〜4白、位相は2πで折り返す。評価MSEはクリップ前の値。',
        '01：再生像・差分の比較、02：両ホログラム、03：更新回数、04：学習時間、05：伝播回数、06：平均光量、07〜09：U100最終像。',
        '実計算環境：Windows WSL2 Ubuntu、RTX3070Ti。詳細条件・環境・Git情報は親のconfig.json。元の配列・履歴・2400更新結果は保持。']
    (dest/'00_README.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(folder=str(dest),images=9,mse_improvement_percent=improvement),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
