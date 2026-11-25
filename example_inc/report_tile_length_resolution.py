"""Compare N=1024 optimization with the historical N=256 T/4-mask study."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from example_inc.summarize_hologram_sampling_study import Report,plt,read
from example_inc.compare_tile_length_resolution import mean_image,image_diagnostics,fixed_fields_diagnostic,waves
from example_inc.compare_two_plane_subsampling_study import save_json,write_csv
from optics.tile_grid_propagation import CachedFullASM,CachedLatticeShiftedASM,ManualTwoPlane
from optics.phase_utils import make_initial_phase


@torch.no_grad()
def stage_powers(model,a,p,batch=4,count=30):
    rng=torch.Generator(device=a.device).manual_seed(44)
    power=dict(input=0.,zh=0.,screen=0.)
    for start in range(0,count,batch):
        w=waves(min(batch,count-start),len(a),rng,a.device)
        v,u,_=model.fields(a,p,w)
        for key,x in [('input',a*w),('zh',v),('screen',u)]:
            power[key]+=float(x.abs().square().double().sum())/(count*a.numel())
    return {key+'_mean_intensity_30':value for key,value in power.items()}


@torch.no_grad()
def initial_diagnostics(folder,cfg):
    n=cfg['n'];batch=cfg['execution_batch']
    full=ManualTwoPlane(*[CachedFullASM(n,633e-9,1e-5,z,'cuda') for z in (.03,.05)])
    a=torch.ones(n,n,device='cuda');p=make_initial_phase(n,'cuda','random',seed=42)
    ref=mean_image(full,a,p,batch=batch)
    np.save(folder/'initial_asm_intensity.npy',ref.cpu().numpy())
    rows=[]
    for t in cfg['tile_lengths']:
        model=ManualTwoPlane(*[CachedLatticeShiftedASM(n,t,633e-9,1e-5,z,'cuda',mask_delta_pixels=t/4) for z in (.03,.05)])
        own=mean_image(model,a,p,batch=batch)
        np.save(folder/f'initial_t{t}_intensity.npy',own.cpu().numpy())
        row=dict(t=t,input_mean_intensity=1.,own_mean_intensity=float(own.mean()),asm_mean_intensity=float(ref.mean()),**image_diagnostics(own,ref),**fixed_fields_diagnostic(model,full,a,p,batch=batch),**stage_powers(model,a,p,batch=batch))
        rows.append(row);print('initial propagation',row,flush=True)
        del model;torch.cuda.empty_cache()
    write_csv(folder/'initial_propagation.csv',rows)
    save_json(folder/'initial_propagation.json',rows)
    del full,a,p,ref,own
    torch.cuda.empty_cache()
    small=256
    full=ManualTwoPlane(*[CachedFullASM(small,633e-9,1e-5,z,'cuda') for z in (.03,.05)])
    a=torch.ones(small,small,device='cuda');p=make_initial_phase(small,'cuda','random',seed=42)
    ref=mean_image(full,a,p,batch=batch)
    np.save(folder/'initial_n256_asm_intensity.npy',ref.cpu().numpy())
    rows256=[]
    for t in cfg['tile_lengths']:
        model=ManualTwoPlane(*[CachedLatticeShiftedASM(small,t,633e-9,1e-5,z,'cuda',mask_delta_pixels=t/4) for z in (.03,.05)])
        own=mean_image(model,a,p,batch=batch)
        np.save(folder/f'initial_n256_t{t}_intensity.npy',own.cpu().numpy())
        row=dict(n=small,t=t,input_mean_intensity=1.,own_mean_intensity=float(own.mean()),asm_mean_intensity=float(ref.mean()),**image_diagnostics(own,ref),**fixed_fields_diagnostic(model,full,a,p,batch=batch),**stage_powers(model,a,p,batch=batch))
        rows256.append(row);print('new initial N256 propagation',row,flush=True)
        del model;torch.cuda.empty_cache()
    write_csv(folder/'initial_N256_propagation.csv',rows256)
    save_json(folder/'initial_N256_propagation.json',rows256)


def history(folder,name):
    with (folder/f'{name}_history.csv').open() as f:return list(csv.DictReader(f))


def report(folder):
    cfg=read(folder/'config.json');summary=read(folder/'summary.json')['conditions']
    by={r['condition']:r for r in summary};ts=cfg['tile_lengths'];n=cfg['n']
    oldfolder=ROOT/cfg['historical_comparison']
    old=read(oldfolder/'summary.json');oldby={r['t']:r for r in old['optimized']}
    r=Report(folder,'tile_resolution')
    def load(name,key='intensity'):return np.load(folder/f'{name}_{key}.npy')
    s=r.slide('タイル長と画面サイズの依存性',f'N={n}、T='+ '・'.join(map(str,ts)) +'。各条件を初期状態から2,000更新。')
    for y,text in [(205,'学習：両区間とも全タイルshifted ASM。比較基準は通常ASM / 通常ASM。'),
                   (285,'再生：全条件とも通常ASM / 通常ASM、全面、独立した共通300波面。'),
                   (365,'固定条件：633 nm、10 µm、Zh=30 mm、Z1=50 mm、各軸2倍パディング。'),
                   (445,'ソフト半幅T/4、Nyquist平均あり。全ホログラム使用、光量補正なし。'),
                   (525,'Adam：学習率0.05→0のコサイン減衰、各更新30波面、初期位相random。')]:
        r.text(s,text,64,y,1152,60,25,y in (205,285))
    r.text(s,'最適化比較のN=256は前回実測。開口辺長2.56→10.24 mm、同じ画像を各Nへ標本化。',64,630,1152,40,19)
    s=r.slide('最終再生MSEと学習モデルとの差','MSEは再生強度を再正規化せず計算。N=1024の通常ASM基準も今回新規に最適化。')
    table=[['学習法','通常ASM再生MSE','学習モデル再生MSE','通常ASM基準に対する比']]
    for name in ['asm']+[f't{t}' for t in ts]:
        q=by[name];table.append(['ASM' if name=='asm' else f'T={q["t"]}',f'{q["eval_mse"]:.6f}',f'{q["own_model_mse"]:.6f}',f'{q["eval_mse"]/by["asm"]["eval_mse"]:.2f}'])
    r.table(s,table,64,220,[180,310,310,352],65,24)
    s=r.slide('同じTと、同じ分割数での比較','左：絶対タイル長T。右：1辺の分割数N/T。同じ色が同じN。')
    fig,axs=plt.subplots(1,2,figsize=(13,4.6))
    for nn,records,base,color in [(256,oldby,old['asm_target_mse'],'#28628A'),(n,{t:by[f't{t}'] for t in ts},by['asm']['eval_mse'],'#A56336')]:
        xx=sorted(set([4,8]+ts)) if nn==256 else sorted(ts);yy=[records[t]['eval_mse']/base for t in xx]
        axs[0].plot(xx,yy,'o-',label=f'N={nn}',color=color)
        pairs=sorted([(nn/t,y) for t,y in zip(xx,yy)])
        axs[1].plot([p[0] for p in pairs],[p[1] for p in pairs],'o-',label=f'N={nn}',color=color)
    for ax in axs:
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.axhline(1,color='black',ls='--');ax.grid(alpha=.15);ax.legend();ax.set_ylabel('通常ASM再生MSE / 同じNのASM基準MSE')
    axs[0].set_xlabel('タイル長T (px)');axs[1].set_xlabel('1辺の分割数N/T')
    for ax in axs:
        ax.set_xticks([4,8,16,32,64],['4','8','16','32','64']);ax.tick_params(axis='x',which='minor',bottom=False,labelbottom=False)
    r.figure(s,'absolute_vs_relative',fig,y=205,h=420)
    r.text(s,'基準MSEで割っても条件の完全な同一化ではない。2つのN・1初期シードでの比較。',64,635,1152,40,19)
    s=r.slide('同じ1辺の分割数での対応', '同じN/Tでも、局所FFTのサイズと物理的なタイル幅は4倍異なる。')
    table=[['N/T','N=256のT','再生MSE / ASM基準','N=1024のT','再生MSE / ASM基準']]
    for division in (16,32,64):
        t0,t1=256//division,n//division
        table.append([division,t0,f'{oldby[t0]["eval_mse"]/old["asm_target_mse"]:.2f}',t1,f'{by[f"t{t1}"]["eval_mse"]/by["asm"]["eval_mse"]:.2f}'])
    r.table(s,table,64,235,[100,220,306,220,306],80,23)
    r.text(s,'N=256・T=4は、前回の半幅T/4で得た実測値を追加参照。今回は再実行していない。',64,595,1152,60,20)
    s=r.slide('N=1024：再生像とターゲットとの差','上段：再生強度0〜1。下段：再生強度−ターゲット、±0.6。')
    target=np.load(folder/'target.npy')
    for col,name in enumerate(['target','asm']+[f't{t}' for t in ts]):
        slots=2+len(ts);x=64+col*1152/slots+(1152/slots-170)/2
        r.text(s,'ターゲット' if name=='target' else '通常ASM基準' if name=='asm' else name.replace('t','T='),x,175,170,40,22,True,'center')
        image=target if name=='target' else load(name)
        r.image(s,image,f'reconstruction_{name}',x,225,170)
        if name!='target':
            r.text(s,f'MSE {by[name]["eval_mse"]:.5f}',x,399,170,35,18,False,'center')
            r.image(s,image-target,f'difference_{name}',x,445,170,cmap='coolwarm',lo=-.6,hi=.6)
    r.text(s,'青：不足 / 赤：過大。画像表示のみ0〜1にクリップし、数値は元の強度から計算。',64,640,1152,40,19)
    s=r.slide('同じホログラムの再生モデル比較','各Tで最適化した同じホログラムを、2つの伝播モデルで再生。独立300波面は共通。')
    for col,t in enumerate(ts):
        name=f't{t}';slot=960/len(ts);x=240+col*slot+(slot-210)/2
        r.text(s,f'T={t}',x,175,210,40,25,True,'center')
        r.image(s,load(name,'own_intensity'),f'own_{name}',x,225,210)
        r.image(s,load(name),f'physical_{name}',x,465,210)
    r.text(s,'学習モデル',64,300,160,50,25,True);r.text(s,'通常ASM',64,540,160,50,25,True)
    s=r.slide('中央256×256画素で見る再生モデルの差', '上：通常ASM。中：学習モデル。下：通常ASM−学習モデル（±0.25）。同じホログラム。')
    roi=slice(n//2-128,n//2+128)
    for col,t in enumerate(ts):
        name=f't{t}';slot=960/len(ts);x=240+col*slot+(slot-150)/2
        r.text(s,f'T={t}',x,173,155,35,23,True,'center')
        image,own=load(name),load(name,'own_intensity')
        r.image(s,image[roi,roi],f'center_asm_{name}',x,215,150)
        r.image(s,own[roi,roi],f'center_own_{name}',x,375,150)
        r.image(s,(image-own)[roi,roi],f'center_difference_{name}',x,535,150,cmap='coolwarm',lo=-.25,hi=.25)
    for y,text in [(265,'通常ASM'),(425,'学習モデル'),(585,'両モデルの差')]:r.text(s,text,64,y,180,50,23,True)
    s=r.slide('最適化された振幅・位相ホログラム','振幅0（黒）〜4（白）。位相0〜2πの循環カラーマップ。')
    for col,t in enumerate(ts):
        name=f't{t}';slot=960/len(ts);x=240+col*slot+(slot-210)/2
        r.text(s,f'T={t}',x,175,210,40,25,True,'center')
        r.image(s,load(name,'amplitude'),f'amplitude_{name}',x,225,210,hi=4)
        r.image(s,load(name,'phase'),f'phase_{name}',x,465,210,cmap='twilight',hi=2*np.pi)
    r.text(s,'振幅面',64,300,160,50,25,True);r.text(s,'位相面',64,540,160,50,25,True)
    s=r.slide('2,000更新の損失履歴','左：30波面の学習MSEの区間平均。右：独立300波面・通常ASMでの再生MSE。')
    fig,axs=plt.subplots(1,2,figsize=(13,4.6))
    for name in ['asm']+[f't{t}' for t in ts]:
        h=history(folder,name);label='通常ASM基準' if name=='asm' else name.replace('t','T=')
        axs[0].plot([int(x['updates']) for x in h[1:]],[float(x['train_mse_window']) for x in h[1:]],label=label)
        axs[1].plot([int(x['updates']) for x in h],[float(x['eval_mse']) for x in h],label=label)
    for ax in axs:ax.set_yscale('log');ax.set_xlabel('Adam更新回数');ax.set_ylabel('MSE');ax.grid(alpha=.15);ax.legend(fontsize=10)
    r.figure(s,'histories',fig,y=205,h=430)
    s=r.slide('平均光量と倍率調整後の画像差','同じホログラムの学習モデル再生像を通常ASM像へ最小二乗の単一倍率で合わせる診断。')
    table=[['T','平均I比\nshifted/ASM','最適倍率','元の画像NMSE','倍率調整後NMSE']]
    for t in ts:
        q=by[f't{t}'];table.append([t,f'{q["mean_ratio"]:.4f}',f'{q["best_scalar_gain"]:.4f}',f'{q["nmse"]:.6f}',f'{q["scalar_matched_nmse"]:.6f}'])
    r.table(s,table,64,215,[90,250,230,280,302],70,22)
    r.text(s,'倍率調整後にも残る誤差は、画像全体の明るさの違いだけでは説明できない。',64,590,1152,50,24,True)
    r.text(s,'この倍率は診断用で学習・主MSEには不使用。局所的な減光まで除去したことにはならない。',64,640,1152,35,19)
    s=r.slide('学習した振幅と平均光量', '振幅は0〜4に制約。全条件で初期振幅1、強度の再正規化や追加の光量補正は行わない。')
    table=[['学習法','平均a²','学習モデル平均I','通常ASM平均I','ターゲット平均I']]
    for name in ['asm']+[f't{t}' for t in ts]:
        q=by[name];table.append(['ASM' if name=='asm' else name.replace('t','T='),f'{q['mean_amplitude_squared']:.4f}',f'{q['own_mean_intensity']:.4f}',f'{q['mean_intensity']:.4f}',f'{target.mean():.4f}'])
    r.table(s,table,64,220,[160,200,264,264,264],60,22)
    r.text(s,'伝播モデルの光量予測が違うと、最適化する振幅も適応する。モデルを切り替えた再生を別に評価する。',64,610,1152,60,22)
    s=r.slide('タイル境界に沿った再生モデルの差','縦軸：通常ASM再生−学習モデル再生。各Tで最適化した同じホログラム・同じ波面。')
    fig,axs=plt.subplots(1,2,figsize=(13,4.6))
    boundary=[]
    for t in ts:
        d=load(f't{t}')-load(f't{t}','own_intensity')
        folded=d.reshape(n//t,t,n//t,t).mean(axis=(0,2))
        profile=(folded.mean(0)+folded.mean(1))/2
        axs[0].plot(np.arange(t)/t,profile,label=f'T={t}')
        distance=np.minimum(np.arange(n),np.arange(n)[::-1]);outer=[]
        dist=np.minimum(distance[:,None],distance[None,:])
        for left in range(0,n//2,8):outer.append(d[(dist>=left)&(dist<left+8)].mean())
        axs[1].plot(np.arange(len(outer))*8,outer,label=f'T={t}')
        boundary.extend([dict(t=t,local_pixel=i,relative_position=i/t,asm_minus_shifted=float(v)) for i,v in enumerate(profile)])
    axs[0].set_xlabel('タイル内の相対位置 (0=境界)');axs[1].set_xlabel('画面の外周からの距離 (px)')
    for ax in axs:ax.set_ylabel('平均強度差');ax.axhline(0,color='black',lw=.7);ax.grid(alpha=.15);ax.legend()
    r.figure(s,'boundary_and_outer_profiles',fig,y=205,h=430);write_csv(folder/'boundary_profiles.csv',boundary)
    s=r.slide('最適化前の同じホログラムでの伝播差','振幅1・random初期位相。最適化による振幅増減と切り分けるための順伝播診断。')
    initial=read(folder/'initial_propagation.json')
    table=[['T','平均I比\nshifted/ASM','Zh後の平均I','Z1後の平均I','Zh波面NMSE','Z1単独波面NMSE']]
    for q in initial:table.append([q['t'],f'{q["mean_ratio"]:.4f}',f'{q["zh_mean_intensity_30"]:.5f}',f'{q["screen_mean_intensity_30"]:.5f}',f'{q["zh_field_nmse"]:.5f}',f'{q["z1_field_nmse"]:.5f}'])
    r.table(s,table,64,220,[70,170,210,230,230,242],70,20)
    r.text(s,'入射平均強度1。強度比は300波面、段階別光量・波面誤差は30波面。Z1単独は通常ASMのZh波面を入力。',64,610,1152,55,20)
    s=r.slide('最適化前の伝播差：N=256と1024', '両方とも今回新規に計算。振幅1・random位相seed42、300波面seed44。同じ統計条件。')
    init256=read(folder/'initial_N256_propagation.json')
    fig,axs=plt.subplots(1,2,figsize=(13,4.6))
    for nn,rr in [(256,init256),(n,initial)]:
        rr=sorted(rr,key=lambda q:q['t'])
        axs[0].plot([q['t'] for q in rr],[q['mean_ratio'] for q in rr],'o-',label=f'N={nn}')
        axs[1].plot([q['t'] for q in rr],[q['scalar_matched_nmse'] for q in rr],'o-',label=f'N={nn}')
    axs[0].axhline(1,color='black',ls='--');axs[0].set_ylabel('平均強度比：shifted / ASM')
    axs[1].set_yscale('log');axs[1].set_ylabel('単一倍率を合わせた後の画像NMSE')
    for ax in axs:ax.set_xscale('log',base=2);ax.set_xticks(sorted(ts),sorted(ts));ax.set_xlabel('タイル長T (px)');ax.legend();ax.grid(alpha=.15)
    r.figure(s,'initial_N256_N1024',fig,y=205,h=420)
    q16=next(q for q in initial if q['t']==16)
    r.text(s,f'入射平均強度1。N=1024・T=16の出力平均：shifted {q16["own_mean_intensity"]:.3f}、ASM {q16["asm_mean_intensity"]:.3f}。',64,635,1152,40,19)
    s=r.slide('初期状態：タイル内部の光量分布', '振幅1・random位相、同じ300波面。中央半分の領域を、タイル内の同じ位置で平均。')
    fig,axs=plt.subplots(1,len(ts),figsize=(13,4.2),sharey=True)
    ref=np.load(folder/'initial_asm_intensity.npy');a0=n//4;a1=3*n//4;length=a1-a0;profile_rows=[]
    for ax,t in zip(axs.flat,ts):
        own=np.load(folder/f'initial_t{t}_intensity.npy')
        def profile(z):
            folded=z[a0:a1,a0:a1].reshape(length//t,t,length//t,t).mean(axis=(0,2))
            return (folded.mean(0)+folded.mean(1))/2
        pp,rr=profile(own),profile(ref);ratio=pp/rr
        ax.plot(np.arange(t)/t,ratio,'o-',markersize=3);ax.axhline(1,color='black',ls='--');ax.set_title(f'T={t}');ax.set_xlabel('タイル内の相対位置 (0=境界)');ax.set_ylabel('平均強度比 shifted / ASM');ax.grid(alpha=.15)
        profile_rows.extend([dict(n=n,t=t,local_pixel=i,relative_position=i/t,shifted_intensity=float(x),asm_intensity=float(y),ratio=float(x/y)) for i,(x,y) in enumerate(zip(pp,rr))])
    for ax in list(axs.flat)[len(ts):]:ax.axis('off')
    fig.tight_layout();r.figure(s,'initial_tile_profiles',fig,y=180,h=470);write_csv(folder/'initial_tile_profiles.csv',profile_rows)
    r.text(s,'最適化前の局所的な明暗を示す診断。最適化後の格子の原因を、この図だけで確定するものではない。',64,652,1152,28,18)
    s=r.slide('局所FFTの標本化とT', '近軸近似で、隣接する周波数点の位相勾配の移動量を、局所窓の半幅で割った尺度。')
    fig,ax=plt.subplots(figsize=(10,.85));ax.axis('off')
    ax.text(.02,.5,r'$\Delta f=\frac{1}{2T\Delta},\qquad \rho\simeq\frac{z\lambda}{2T^2\Delta^2}$',fontsize=27,va='center',ha='left',color='black')
    r.figure(s,'sampling_equations',fig,x=64,y=195,w=800,h=75)
    r.text(s,'Nはこの局所的な\n尺度に入らない。',900,200,316,70,22,True)
    table=[['T','FFT辺長','ρ：Zh=30 mm','ρ：Z1=50 mm']]
    for t in ts:table.append([t,2*t,f'{.03*633e-9/(2*t*t*1e-10):.4f}',f'{.05*633e-9/(2*t*t*1e-10):.4f}'])
    r.table(s,table,64,300,[160,240,376,376],54,23)
    r.text(s,'Tが小さいほど周波数方向の標本化が粗くなる。ただしρだけで再構成MSEは決まらない。',64,590,1152,60,21)
    r.text(s,'この式は局所的な近軸の尺度。今回のマスクを最適とする主張や、普遍的なTの閾値ではない。',64,645,1152,35,18)
    s=r.slide('今回の比較から分かること')
    r.text(s,f'同じT=16：N=256のMSE {oldby[16]["eval_mse"]:.5f}、N=1024のMSE {by["t16"]["eval_mse"]:.5f}。',64,180,1152,85,27,True)
    r.text(s,f'同じN/T=16：N=256・T=16は {oldby[16]["eval_mse"]:.5f}、N=1024・T=64は {by["t64"]["eval_mse"]:.5f}。',64,295,1152,85,25,True)
    r.text(s,'N/16だけで決まる現象ではない。\n今回の条件では、Tと局所FFT・マスク設計に対応した差が見られる。',64,410,1152,95,26,True)
    r.text(s,'T=64でも境界の格子は残る。MSEの近さだけで、通常ASMと同じ伝播精度とは判断しない。',64,545,1152,85,25)
    s=r.slide('この比較で判断できる範囲','絶対的な「T=16以下」という普遍的な境界を定める実験ではない。')
    r.text(s,'同じTでNだけ変えたときと、同じN/TでTが変わるときを比較した。',64,215,1152,70,28,True)
    r.text(s,'波長・画素ピッチ・距離を固定しているので、今回のT依存性はこの光学条件に対する結果。',64,325,1152,70,25)
    r.text(s,'今回だけでは、局所的な減光と位相・標本化の影響を完全には分離できない。',64,435,1152,70,25)
    r.text(s,'平均光量とMSEに加え、画像差・境界の分布を確認する。MSEが近くても格子は残り得る。',64,545,1152,90,25)
    manifest=r.finish();manifest['output_title']='2026-11-24_N1024_タイル長と画面サイズの依存性'
    (folder/'slide_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    compare=[]
    for nn,records,base in [(256,oldby,old['asm_target_mse']),(n,{t:by[f't{t}'] for t in ts},by['asm']['eval_mse'])]:
        for t in (sorted(set([4,8]+ts)) if nn==256 else ts):compare.append(dict(n=nn,t=t,tiles_per_axis=nn//t,eval_mse=records[t]['eval_mse'],asm_baseline_mse=base,relative_mse=records[t]['eval_mse']/base))
    write_csv(folder/'N256_N1024_comparison.csv',compare)
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path)
    parser.add_argument('--initial-diagnostics',action='store_true');args=parser.parse_args()
    if args.initial_diagnostics:initial_diagnostics(args.folder,read(args.folder/'config.json'))
    report(args.folder)
