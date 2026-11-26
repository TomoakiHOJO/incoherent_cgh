"""Common report for the coherent mask-count study and its B1 extension."""

import csv
import math
from pathlib import Path

import numpy as np

from utils.study_io import digest, read, save, status, write_csv

ROOT = Path(__file__).resolve().parents[1]


def reference_search(root, args):
    path=root/'saved_reference_search.json'
    if path.exists():return read(path)
    accepted=[];searched=[]
    for config in (ROOT/'outputs').rglob('config.json'):
        if root in config.parents:continue
        try:cfg=read(config)
        except Exception:continue
        settings=cfg.get('settings',{})
        if settings.get('n')==args.n and settings.get('tile')==args.tile and settings.get('z1')==args.z1:
            searched.append(str(config))
            if settings.get('seed')!=args.seed or settings.get('lr')!=args.lr:continue
            if not (config.parent/'initial_phase.npy').exists() or not (config.parent/'target.npy').exists():continue
            if digest(config.parent/'initial_phase.npy')!=digest(root/'initial_phase.npy'):continue
            if digest(config.parent/'target.npy')!=digest(root/'target.npy'):continue
            for result in config.parent.glob('k*/result.json'):
                q=read(result)
                full=q.get('retained_tiles')==16 and settings.get('propagation','asm')=='asm'
                legacy=q.get('independent_masks')==1 and q.get('loss_method')=='ordinary_mse'
                if q.get('status')=='complete' and (full or legacy):
                    accepted.append(dict(source=str(result),result=q,config=str(config),
                        label='保存済み参考：全タイル通常ASM' if full else '保存済み参考：1マスクMSE（不偏性なし）'))
    out=dict(accepted=accepted,matching_configurations=searched,
        status='compatible saved references found' if accepted else 'no compatible completed single-mask ordinary-MSE or unmasked coherent reference found locally',
        excluded='Incoherent/two-plane or z!=5cm memory benchmarks; no additional long baseline run was performed')
    save(path,out);return out


def report(args,root,results,diagnostic):
    from utils.study_figures import plt
    from matplotlib import ticker
    status(root,'generating_figures')
    dest=root/'images';dest.mkdir(exist_ok=True)
    references=reference_search(root,args)
    reference_curves=[]
    for reference in references['accepted']:
        folder=Path(reference['source']).parent
        if (folder/'history.csv').exists():
            with (folder/'history.csv').open() as f:
                reference_curves.append((reference,list(csv.DictReader(f))))
    histories={}
    for b in args.bs:
        with (root/f'B{b}/k4/history.csv').open() as f:histories[b]=list(csv.DictReader(f))
    colors={1:'#8C564B',2:'#245B85',4:'#C46A21',8:'#267760',16:'#914C92',32:'#000000'}
    has_b1 = 1 in args.bs
    def condition_label(b):
        return f'B=1・補正MSE参考（{args.total_masks:,}更新）' if b==1 else f'B={b}、{args.total_masks//b:,}更新'
    summaries=[dict(independent_masks=b,**{key:q[key] for key in ['updates','eval_mse','intensity_ratio',
        'amplitude','cumulative_masks','cumulative_forward','cumulative_adjoint','cumulative_propagations',
        'training_seconds','peak_allocated_mib','peak_reserved_mib']},
        loss_method=q.get('loss_method','corrected_u2'),gradient_unbiased=b>=2) for b,q in zip(args.bs,results)]
    write_csv(root/'summary.csv',summaries);save(root/'summary.json',summaries)
    for x,title,name in [('updates','更新回数','01_mse_vs_updates'),
                         ('cumulative_propagations','累積伝播回数（順伝播＋随伴）','02_mse_vs_propagations'),
                         ('training_seconds','累積学習時間（秒）','03_mse_vs_time'),
                         ('cumulative_masks','累積マスク数','04_mse_vs_masks')]:
        fig,ax=plt.subplots(figsize=(11,6.5))
        for b in args.bs:
            rows=histories[b];ax.plot([float(q[x]) for q in rows],[float(q['eval_mse']) for q in rows],
                                     color=colors[b],label=condition_label(b),ls='--' if b==1 else '-')
        for reference,rows in reference_curves:
            if rows and all(q.get(x) not in ('',None) for q in rows):
                ax.plot([float(q[x]) for q in rows],[float(q['eval_mse']) for q in rows],
                        ls='--',color='#666666',label=reference['label']+'（予算別）')
        ax.set_yscale('log')
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10,subs=(1,2,5)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v,_:f'{v:.3g}'))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel(title);ax.set_ylabel('全16タイル・通常ASM再生MSE');ax.grid(alpha=.15)
        ax.set_title('コヒーレント：自己項・干渉項補正＋2次U統計量'+('／B=1はMSE参考' if has_b1 else ''))
        handles,labels=ax.get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,fontsize=10,frameon=False)
        fig.tight_layout(rect=(0,.19,1,1));fig.savefig(dest/(name+'.png'),dpi=170);plt.close(fig)
    for key,label,name in [('eval_mse','最終再生MSE','05_final_mse_vs_B'),
                           ('peak_allocated_mib','ピークGPU allocated（MiB）','07_peak_memory_vs_B')]:
        fig,ax=plt.subplots(figsize=(9,5.5));values=[q[key] if q[key] is not None else float('nan') for q in summaries]
        ax.plot(args.bs,values,'o-',color='#245B85');ax.set_xscale('log',base=2)
        if key=='eval_mse':
            for reference in references['accepted']:
                ax.axhline(reference['result']['eval_mse'],ls='--',color='#666666',label=reference['label']+'（予算別）')
            if references['accepted']:ax.legend(fontsize=10)
        ax.set_xticks(args.bs,labels=[str(b) for b in args.bs]);ax.set_xlabel('独立マスク数 B');ax.set_ylabel(label)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.grid(alpha=.15);fig.tight_layout();fig.savefig(dest/(name+'.png'),dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    unbiased_rows=[q for q in diagnostic['rows'] if q['independent_masks']>=2]
    xs=[q['independent_masks'] for q in unbiased_rows]
    ax.loglog(xs,[q['gradient_covariance_trace'] for q in unbiased_rows],'o-',label=f'U統計量・実測（各{args.trials}試行）')
    ax.loglog(xs,[q['theory_variance'] for q in unbiased_rows],'s--',label='4V1/B + 2V2/[B(B−1)]（B≥2）')
    if has_b1:
        q=next(q for q in diagnostic['rows'] if q['independent_masks']==1)
        ax.scatter([1],[q['gradient_covariance_trace']],color=colors[1],marker='x',s=80,label='B=1：補正MSE参考（勾配は不偏でない）')
    ax.set_xscale('log',base=2);ax.set_xticks(args.bs,labels=[str(b) for b in args.bs])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel('独立マスク数 B');ax.set_ylabel('全パラメータの勾配共分散trace')
    ax.legend();ax.grid(alpha=.15);ax.set_title('固定初期ホログラム。V1・V2も有限試行で推定。')
    fig.tight_layout();fig.savefig(dest/'06_gradient_variance_vs_B.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    for b in args.bs:
        rows=histories[b];ax.plot([float(q['cumulative_propagations']) for q in rows],
                                  [float(q['learning_rate']) for q in rows],label=condition_label(b),color=colors[b],ls='--' if b==1 else '-')
    ax.set_xlabel('累積伝播回数（順伝播＋随伴）');ax.set_ylabel('学習率');ax.grid(alpha=.15)
    handles,labels=ax.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,fontsize=10,frameon=False)
    fig.tight_layout(rect=(0,.19,1,1));fig.savefig(dest/'08_learning_rate_vs_propagations.png',dpi=170);plt.close(fig)
    target=np.load(root/'target.npy');fig,axs=plt.subplots(2,len(args.bs)+1,figsize=(3.3*(len(args.bs)+1),7.5),squeeze=False)
    axs[0,0].imshow(target,cmap='gray',vmin=0,vmax=1);axs[0,0].set_title('ターゲット')
    axs[1,0].text(.5,.5,'差分：再生−target\n表示 ±0.6',ha='center',va='center',transform=axs[1,0].transAxes)
    for col,(b,q) in enumerate(zip(args.bs,results),1):
        image=np.load(root/f'B{b}/k4/intensity.npy');assert abs(float(((image-target)**2).mean())-q['eval_mse'])<1e-6
        axs[0,col].imshow(image,cmap='gray',vmin=0,vmax=1);axs[0,col].set_title(f'B={b}'+('（MSE参考）' if b==1 else '')+f'\nMSE={q["eval_mse"]:.6f}')
        axs[1,col].imshow(image-target,cmap='coolwarm',vmin=-.6,vmax=.6)
    for ax in axs.flat:ax.axis('off')
    fig.suptitle(f'N={args.n}, T={args.tile}, k=4, z1=5cm。全16タイル・通常ASM評価。',fontsize=13)
    fig.tight_layout();fig.savefig(dest/'09_reconstructions_and_differences.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,len(args.bs),figsize=(3.5*len(args.bs),4),squeeze=False)
    for ax,b,q in zip(axs.flat,args.bs,results):
        ax.imshow(np.load(root/f'B{b}/k4/phase.npy')%(2*np.pi),cmap='twilight',vmin=0,vmax=2*np.pi)
        ax.set_title(f'B={b}、振幅倍率{q["amplitude"]:.3f}');ax.axis('off')
    fig.tight_layout();fig.savefig(dest/'10_phase_holograms.png',dpi=170);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,5.5))
    rows=diagnostic['rows']
    axs[0].loglog(args.bs,[math.sqrt(q['mean_squared_gradient_error']) for q in rows],'o-')
    axs[0].set_ylabel('真の勾配に対するRMS推定誤差')
    axs[1].plot(args.bs,[q['mean_cosine_similarity'] for q in rows],'o-')
    axs[1].set_xscale('log',base=2);axs[1].set_ylabel('真の勾配との平均cosine similarity')
    for ax in axs:
        ax.set_xticks(args.bs,labels=[str(b) for b in args.bs]);ax.set_xlabel('独立マスク数 B');ax.grid(alpha=.15)
        ax.xaxis.set_minor_locator(ticker.NullLocator())
    fig.tight_layout();fig.savefig(dest/'11_gradient_error_and_cosine.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    for field,label in [('phase_covariance_trace','位相の勾配分散trace'),('log_amplitude_variance','全体振幅log倍率の勾配分散')]:
        ax.loglog(args.bs,[q[field] for q in rows],'o-',label=label)
    ax.set_xscale('log',base=2);ax.set_xticks(args.bs,labels=[str(b) for b in args.bs])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.set_xlabel('独立マスク数 B');ax.set_ylabel('勾配分散')
    ax.legend();ax.grid(alpha=.15);fig.tight_layout();fig.savefig(dest/'12_gradient_variance_components.png',dpi=170);plt.close(fig)
    best_variance=min(unbiased_rows,key=lambda q:q['gradient_covariance_trace'])['independent_masks']
    best_mse=min((q for q in summaries if q['independent_masks']>=2),key=lambda q:q['eval_mse'])['independent_masks']
    save(root/'conclusions.json',dict(lowest_measured_variance_b=best_variance,lowest_final_mse_b=best_mse,
        same_condition=best_variance==best_mse,single_seed=True,
        variance_scope=f'fixed initial hologram, {args.trials} trials; no claim about all training stages',
        b1_reference_included=has_b1,lowest_final_mse_including_reference_b=min(summaries,key=lambda q:q['eval_mse'])['independent_masks']))
    lines=['# コヒーレントCGH：独立マスク数と最適化性能','',
        f'N={args.n}, T={args.tile}, k=4/16, z1=5cm, 通常ASM, 633nm, 10µm, padding2。固定コヒーレント照明。',
        '初期位相CPU seed42・全体振幅倍率1、位相とlog_amplitudeを最適化。Adam0.05→0 cosineを各条件の最終更新に合わせる。',
        '自己項alpha4・干渉項beta20で補正した強度を使用。B≥2の損失は独立残差の2次U統計量。4次U統計量は使用しない。',
        '全項を微分し、全Bマスクの処理後にAdamを1回だけ更新する。負の推定強度・損失はclampしない。',
        f'B={args.bs}。各条件の累積マスク数={args.total_masks}。同じ順序の独立マスク列をB個ずつグループ化する。',
        f'マスク間で波面を使い回さず、各条件とも学習の順伝播{4*args.total_masks}回・随伴{4*args.total_masks}回を実行した（budget_validation.json）。',
        '伝播1回は1入力タイルだけを残した全画面ASM。FFTはpadding後2N×2Nであり、T×T FFTではない。評価用の伝播は学習予算に含めない。',
        '学習率は更新ごとのcosine。履歴に累積マスク数・実際の伝播数・適用学習率を保存。Bごとの個別調整なし。',
        f'勾配診断は固定初期ホログラムで各{args.trials}試行。ベクトルは全位相画素とlog_amplitude。共分散traceはddof1で、座標の正規化なし。',
        'V1,V2はB2の条件付き勾配カーネルから推定し、実測曲線へのフィットで合わせていない。有限試行のため理論曲線・実測値とも不確かさがある。',
        f'最小の実測分散：B={best_variance}。最終MSE最小：B={best_mse}。一致={best_variance==best_mse}。単一seed・固定1状態の診断として解釈する。',
        '同条件の保存済み参照：'+references['status'],
        ('B=1は新たに追加した参考条件。1マスクの補正強度に通常MSEを適用し、全タイルMSEの勾配の不偏性は保証しない。2次U統計量とその分散理論式はB=1では定義されない。条件・実行履歴はextension_B1.json。' if has_b1 else '追加の長時間ベースライン実験は行っていない。')+'過去の4次U統計量結果を1マスクMSEとして流用しない。',
        'allocated/reservedはPyTorch指標。追跡されるFFT割当も含むが、GPU全体やcuFFT workspace単独の測定ではない。',
        '画像01〜04：MSE履歴、05：最終MSE対B、06：勾配分散、07：ピークallocated、08：学習率、09：再生像と差分、10：位相ホログラム。',
        '元配列・履歴・結果はB別/k4。診断の生勾配はdiagnostic_gradients.npz。設定・seed・環境・Git・ソースhashはconfig.json。',
        '同じコマンドでcheckpointから再開。最終ファイルだけDriveへコピーし、checkpointはローカルに残す。cloud同期は別途確認が必要。','',
        '|B|更新|MSE|強度比|振幅倍率|学習秒|ピークMiB|','|---|---|---|---|---|---|---|']
    lines.extend(f'|{q["independent_masks"]}|{q["updates"]}|{q["eval_mse"]:.8f}|{q["intensity_ratio"]:.6f}|{q["amplitude"]:.6f}|{q["training_seconds"]:.2f}|{q["peak_allocated_mib"]}|' for q in summaries)
    (root/'README.md').write_text('\n'.join(lines)+'\n')
