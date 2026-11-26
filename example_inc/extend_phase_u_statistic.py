"""Continue only the completed100-wavefront U case to8000; preserve budget study."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from optics.incoherent_phase_estimators import PhaseTileIntensityEstimator
from utils.phase_u_statistic_run import train_phase_u_statistic
from utils.study_io import copy_to_drive, load_curve, metadata, read, save, stamp, status, write_csv

PREVIOUS = ROOT / 'outputs_inc/2026-11-24_incoherent_phase_intensity_loss_study'


def make_model():
    return PhaseTileIntensityEstimator(256, 64, 633e-9, 1e-5, .03, .05, device='cuda')


def prepare(parent,root):
    root.mkdir(parents=True,exist_ok=True)
    setting=dict(wavefronts=100,updates=8000)
    previous=read(parent/'execution_metadata.json')['source_sha256']
    for name in ('optics/incoherent_phase_estimators.py','optics/incoherent_sampling_moments.py','optics/propagation.py'):
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==previous[name], 'Optical/loss source changed: '+name
    if not (root/'config.json').exists():
        cfg=dict(metadata(),parent_study=str(parent),setting=setting,k=4,n=256,t=64,seed=42,
            cosine_horizon=8000,learning_rate='same .05-to-zero8000-update cosine; no restart',
            continuation='Saved2250 checkpoint; replay150 updates and validate against saved2400 amplitudes,phases,intensity,MSE',
            old2400_result_preserved=True,source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__),ROOT/'example_inc/study_phase_u_statistic.py',ROOT/'optics/incoherent_phase_estimators.py')},
            evaluation='same full holograms,ordinary ASM/ASM,fixed independent300 waves seed44; no gain',
            timing='Cumulative retained-trajectory training time; excludes evaluation/checkpoint IO; replay replaces old2250-2400 segment time, not added twice')
        save(root/'config.json',cfg);shutil.copyfile(parent/'target.npy',root/'target.npy')
    else:
        cfg=read(root/'config.json');assert cfg['setting']==setting and cfg['cosine_horizon']==8000
    checkpoint=root/'_checkpoints/IV_B.pt'
    if not checkpoint.exists() and not (root/'IV_B/result.json').exists():
        original=parent/'_checkpoints/IV_B.pt';saved=torch.load(original,map_location='cpu',weights_only=False)
        assert saved['step']==2250 and saved['setting']==dict(wavefronts=100,updates=2400) and saved['cosine_horizon']==8000
        saved['setting']=setting
        checkpoint.parent.mkdir(exist_ok=True);torch.save(saved,checkpoint)
        save(root/'continuation_metadata.json',dict(source_checkpoint=str(original),
            sha256=hashlib.sha256(original.read_bytes()).hexdigest(),step=2250,
            unchanged_state='Parameters,Adam states,RNG states,mask counts,history and8000 cosine horizon',
            changed_metadata_only='Stop update limit2400 to8000'))
    return setting


def report(parent,root):
    from utils.study_figures import plt
    sources=[('III_B_100','③-B 50+50波面・8000更新',PREVIOUS/'experiment3_pair_cross/wavefronts50_study/experiment3_pair_cross/seed42/k4'),
             ('IV_A_30','④-A U30波面・8000更新',parent/'IV_A'),
             ('IV_B_100','④-B U100波面・8000更新',root/'IV_B')]
    figures=root/'figures';figures.mkdir(exist_ok=True)
    rows=[];curves={}
    for key,label,path in sources:
        r=read(path/'result.json');counts=r['counts']['training']
        per=sum(counts[k] for k in ('zh_forward','z1_forward','zh_adjoint','z1_adjoint'))/r['updates']
        curves[key]=load_curve(path,8000,per)
        rows.append(dict(condition=key,label=label,updates=8000,eval_mse=r['eval_mse'],intensity_ratio=r['intensity_ratio'],
            training_seconds=r['training_seconds'],cumulative_propagations=8000*per,
            peak_allocated_mib=r.get('peak_training_allocated_mib',r.get('peak_allocated_mib')),
            peak_reserved_mib=r.get('peak_training_reserved_mib',r.get('peak_reserved_mib')),source=str(path)))
    write_csv(root/'comparison.csv',rows);save(root/'comparison.json',rows)
    for x,y in [('updates','eval_mse'),('training_seconds','eval_mse'),('cumulative_propagations','eval_mse'),('updates','intensity_ratio')]:
        fig,ax=plt.subplots(figsize=(10,5.5))
        for key,label,_ in sources:
            h=curves[key];ax.plot([q[x] for q in h],[q[y] for q in h],label=label)
        if y=='eval_mse':ax.set_yscale('log')
        else:ax.axhline(1,color='black',ls='--',lw=.8)
        ax.set_xlabel(dict(updates='Adam更新回数',training_seconds='累積学習時間（秒）',cumulative_propagations='累積伝播回数（順伝播＋随伴）')[x])
        ax.set_ylabel('全タイル再生MSE' if y=='eval_mse' else '平均再生強度 / ターゲット平均強度')
        ax.grid(alpha=.15);ax.legend(fontsize=11);fig.tight_layout();fig.savefig(figures/(x+'_'+y+'.png'),dpi=170);plt.close(fig)
    target=np.load(root/'target.npy');fig,axs=plt.subplots(2,4,figsize=(13,7))
    for col,(label,path) in enumerate([('ターゲット',None),*[(label,path) for _,label,path in sources]]):
        image=target if path is None else np.load(path/'intensity.npy')
        axs[0,col].imshow(image,cmap='gray',vmin=0,vmax=1);axs[0,col].set_title(label,fontsize=10)
        axs[1,col].imshow(image-target,cmap='coolwarm',vmin=-.6,vmax=.6)
    for ax in axs.flat:ax.axis('off')
    fig.tight_layout();fig.savefig(figures/'reconstruction_and_difference.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(11,7))
    for col,(_,label,path) in enumerate(sources):
        axs[0,col].imshow(np.load(path/'amplitude.npy'),cmap='gray',vmin=0,vmax=4);axs[0,col].set_title(label,fontsize=11)
        axs[1,col].imshow(np.load(path/'phase.npy')%(2*np.pi),cmap='twilight',vmin=0,vmax=2*np.pi)
    for ax in axs.flat:ax.axis('off')
    fig.tight_layout();fig.savefig(figures/'holograms.png',dpi=170);plt.close(fig)
    new=rows[-1];old=rows[0];budget=read(parent/'IV_B/result.json')
    assert read(root/'replay_validation.json')['passed']
    image=np.load(root/'IV_B/intensity.npy');assert abs(float(((image-target)**2).mean())-new['eval_mse'])<1e-7
    text=['# U統計量100波面：8000更新までの延長結果','',
        '位相面k=4、N256/T64、振幅面全タイル、通常ASM/ASM、初期値seed42。マスクは波面ごとに独立。',
        '光学条件・損失・乱数・Adamを維持し、既存の8000更新cosineスケジュールを続行。2250更新checkpointから150更新を再生し、2400更新の両ホログラム・再生像・MSEの一致を確認。',
        '旧2400更新の結果は親フォルダに保持。完了した対照実験や分散診断は再実行していない。', '',
        '|条件|MSE|平均強度比|学習時間 秒|伝播回数|','|---|---|---|---|---|']
    for q in rows:text.append(f'|{q["label"]}|{q["eval_mse"]:.8f}|{q["intensity_ratio"]:.6f}|{q["training_seconds"]:.2f}|{q["cumulative_propagations"]:,.0f}|')
    text += ['',f'U100の2400更新MSE={budget["eval_mse"]:.8f}、8000更新MSE={new["eval_mse"]:.8f}。',
        f'同じ100波面・8000更新の独立残差積に対するMSE比={new["eval_mse"]/old["eval_mse"]:.6f}（1未満なら改善）。',
        'U100と独立残差積100は同じ8000更新・同じ800万回伝播。U30の伝播は240万回で、同じ計算予算ではない。',
        '評価は共通独立300波面seed44、全ホログラム・全面、通常ASM/ASM、強度再正規化なし。単一seedの結果。',
        '保存像の上限は表示のみ：強度0〜1、符号付き差分±0.6、振幅0〜4、位相を2πで折り返す。',
        '計算はWindows WSL2 Ubuntu・RTX3070Ti。allocated/reservedは別記し、GPU全体使用量やFFT workspaceと混同しない。',
        '時間は2250までの保存累積時間と、再生150更新を含む今回の継続時間。旧2250-2400の時間を二重加算していない。評価・保存は除外。',
        '進捗はstatus.json、IV_B/progress.json、run.log。最終画像・両ホログラムはIV_B/*.npy、図はfigures/、数値はcomparison.csv/json。',
        'Driveコピーは最終成果物のみ。クラウド同期の独立確認状態はdrive_copy_status.json。']
    (root/'README.md').write_text('\n'.join(text)+'\n')


def main(parent):
    os.chdir(ROOT);torch.set_num_threads(4);parent=parent.resolve();root=parent/'extended_100_wavefronts_8000'
    root.mkdir(exist_ok=True)
    with (root/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            setting=prepare(parent,root)
            train_phase_u_statistic(root, 'IV_B', setting, make_model=make_model, replay_reference=parent/'IV_B')
            status(root,'generating_comparisons');report(parent,root)
            copy_to_drive(root,destination_parent_name=parent.name)
            status(root,'complete',research_results_complete=True,cloud_sync='not independently verified')
        except Exception:
            (root/'error.txt').write_text(traceback.format_exc());status(root,'error',error=traceback.format_exc());raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('parent',type=Path)
    main(parser.parse_args().parent)
