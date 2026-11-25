"""Figures and one presentation per intensity/loss experiment."""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from example_inc.summarize_hologram_sampling_study import Report,plt
from example_inc.study_phase_intensity_losses import METHODS,COUNTS
from example_inc.compare_two_plane_subsampling_study import save_json,write_csv

LABELS={'legacy':'① 従来','pair_mse':'② 項別補正＋MSE','pair_cross':'③ 項別補正＋残差積'}
SHORT={'legacy':'① 従来','pair_mse':'② 項別補正','pair_cross':'③ 残差積'}
COLORS={'legacy':'#28628A','pair_mse':'#A56336','pair_cross':'#39846F'}


def read(path):return json.loads(path.read_text())


def load_results(root):
    data={}
    for method,folder in METHODS.items():
        data[method]={}
        for k in COUNTS:
            path=root/folder/'seed42'/f'k{k}'
            result=read(path/'result.json')
            assert result['status']=='complete' and result['updates']==32000//k
            with (path/'history.csv').open() as f:history=list(csv.DictReader(f))
            data[method][k]=dict(result=result,history=history,path=path,probe=read(path/'resource_probe.json'))
    return data


def savefig(folder,name,fig):
    fig.savefig(folder/(name+'.png'),dpi=170,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


def make_figures(root,data):
    folder=root/'comparison';folder.mkdir(exist_ok=True)
    final=[]
    for method in METHODS:
        for k in COUNTS:
            q=data[method][k]['result'];probe=data[method][k]['probe']
            final.append(dict(method=method,k=k,updates=q['updates'],eval_mse=q['eval_mse'],
                mean_intensity=q['mean_intensity'],intensity_ratio=q['intensity_ratio'],
                origin=q['origin'],training_seconds=q.get('training_seconds'),
                resource_probe_update_seconds=probe['mean_update_seconds'],
                resource_probe_peak_allocated_mib=probe['peak_allocated_mib'],
                actual_training_peak_allocated_mib=q.get('peak_training_allocated_mib')))
    write_csv(folder/'final_metrics.csv',final)
    save_json(folder/'final_metrics.json',final)
    for name,field,label,log in [('final_mse','eval_mse','全タイル通常ASM再生MSE',True),
                                  ('final_brightness','intensity_ratio','再生平均強度 / ターゲット平均強度',False)]:
        fig,ax=plt.subplots(figsize=(11,4.4))
        for method,marker in zip(METHODS,('o','s','^')):
            ax.plot(COUNTS,[data[method][k]['result'][field] for k in COUNTS],marker+'-',
                color=COLORS[method],label=LABELS[method],markersize=7)
        ax.set_xscale('log',base=2);ax.set_xticks(COUNTS,[str(k) for k in COUNTS]);ax.invert_xaxis()
        if log:ax.set_yscale('log')
        else:ax.axhline(1,color='black',ls='--',lw=1)
        ax.set_xlabel('残す位相タイル数 k');ax.set_ylabel(label);ax.grid(alpha=.15);ax.legend(fontsize=12)
        savefig(folder,name,fig)
    for name,field,axislabel,log in [('mse_updates','eval_mse','全タイル通常ASM再生MSE',True),
                                    ('brightness_updates','intensity_ratio','平均強度比',False),
                                    ('mse_time','eval_mse','全タイル通常ASM再生MSE',True)]:
        fig,axs=plt.subplots(2,2,figsize=(13,6.5),sharey=log)
        for ax,k in zip(axs.flat,COUNTS):
            for method in METHODS:
                case=data[method][k];h=case['history'];y=[float(q[field]) for q in h]
                estimated=not case['result'].get('training_seconds')
                if name=='mse_time':
                    if estimated:
                        dt=data['legacy'][k]['probe']['mean_update_seconds']
                        x=[int(q['updates'])*dt for q in h]
                    else:x=[float(q['training_seconds']) for q in h]
                else:x=[int(q['updates']) for q in h]
                ax.plot(x,y,color=COLORS[method],label=SHORT[method],
                    ls='--' if name=='mse_time' and estimated else '-',
                    marker='.' if method=='legacy' else None,markersize=3)
            ax.set_title(f'k={k}、{32000//k:,}更新');ax.grid(alpha=.15)
            if log:ax.set_yscale('log')
            else:ax.axhline(1,color='black',ls='--',lw=.7)
            ax.set_xlabel('学習時間 (秒)' if name=='mse_time' else 'Adam更新回数');ax.set_ylabel(axislabel)
        axs.flat[0].legend(fontsize=10)
        fig.tight_layout();savefig(folder,name,fig)
    fig,axs=plt.subplots(1,2,figsize=(13,4.5))
    x=np.arange(len(COUNTS));width=.24
    for index,method in enumerate(METHODS):
        probes=[data[method][k]['probe'] for k in COUNTS]
        axs[0].bar(x+(index-1)*width,[1000*q['mean_update_seconds'] for q in probes],width,color=COLORS[method],label=SHORT[method])
        axs[1].bar(x+(index-1)*width,[q['peak_allocated_mib'] for q in probes],width,color=COLORS[method],label=SHORT[method])
    for ax in axs:
        ax.set_xticks(x,[str(k) for k in COUNTS]);ax.set_xlabel('残す位相タイル数 k');ax.set_ylim(bottom=0);ax.legend(fontsize=10);ax.grid(axis='y',alpha=.15)
    axs[0].set_ylabel('1更新の実時間 (ms)');axs[1].set_ylabel('PyTorch割当ピーク (MiB)')
    fig.tight_layout();savefig(folder,'resources',fig)
    for method in METHODS:
        fig,axs=plt.subplots(2,2,figsize=(13,6.3))
        for ax,k in zip(axs.flat,COUNTS):
            h=[q for q in data[method][k]['history'] if q.get('training_loss_window')]
            ax.plot([int(q['updates']) for q in h],[float(q['training_loss_window']) for q in h],color=COLORS[method])
            if method=='pair_cross':ax.axhline(0,color='black',lw=.7);ax.set_yscale('symlog',linthresh=.01)
            else:ax.set_yscale('log')
            ax.set_title(f'k={k}');ax.set_xlabel('Adam更新回数');ax.set_ylabel('残差積損失' if method=='pair_cross' else '学習MSE');ax.grid(alpha=.15)
        fig.tight_layout();savefig(folder,'training_loss_'+method,fig)
    fig,axs=plt.subplots(1,2,figsize=(13,4.5))
    for k in COUNTS:
        h=data['pair_cross'][k]['history'][1:]
        axs[0].plot([int(q['updates']) for q in h],[float(q['training_negative_loss_fraction']) for q in h],label=f'k={k}')
        axs[1].plot([int(q['updates']) for q in h],[float(q['training_negative_intensity_fraction']) for q in h],label=f'k={k}')
    for ax in axs:ax.set_xlabel('Adam更新回数');ax.set_ylim(0,1);ax.grid(alpha=.15);ax.legend(fontsize=11)
    axs[0].set_ylabel('負の残差積損失となった更新の割合');axs[1].set_ylabel('平均補正像の負画素率')
    fig.tight_layout();savefig(folder,'signed_stability',fig)
    theory=read(root/'theory_validation.json');rows=theory['monte_carlo']
    fig,axs=plt.subplots(1,2,figsize=(13,4.2))
    axs[0].errorbar([q['trials'] for q in rows],[q['loss'] for q in rows],
                   yerr=[2*q['loss_standard_error'] for q in rows],fmt='o-',capsize=4)
    axs[0].axhline(theory['reference_loss'],color='black',ls='--',label='厳密な基準値');axs[0].legend()
    axs[0].set_ylabel('独立残差積の平均損失 (±2 SE)')
    axs[1].loglog([q['trials'] for q in rows],[q['gradient_relative_l2'] for q in rows],'o-');axs[1].set_ylabel('平均勾配の相対L2誤差')
    for ax in axs:ax.set_xscale('log');ax.set_xlabel('独立試行数');ax.grid(alpha=.15)
    fig.tight_layout();savefig(folder,'theory_validation',fig)
    variance=read(root/'variance_diagnostic.json')
    fig,axs=plt.subplots(1,2,figsize=(13,4.4))
    values=variance['conditions']
    axs[0].plot(COUNTS,[q['pair_vs_legacy_intensity_variance_ratio'] for q in values],'o-',color=COLORS['pair_mse'])
    axs[0].axhline(1,color='black',ls='--');axs[0].set_ylabel('補正像分散の比：② / ① (各30波面)')
    for method in METHODS:axs[1].plot(COUNTS,[q['gradient_noise_l2'][method] for q in values],'o-',color=COLORS[method],label=SHORT[method])
    for ax in axs:
        ax.set_xscale('log',base=2);ax.set_xticks(COUNTS,[str(k) for k in COUNTS]);ax.invert_xaxis();ax.set_yscale('log');ax.set_xlabel('残す位相タイル数 k');ax.grid(alpha=.15)
    axs[1].set_ylabel('勾配ノイズのL2尺度 √ΣVar(g)');axs[1].legend(fontsize=10)
    fig.tight_layout();savefig(folder,'fixed_hologram_variance',fig)
    return final


def shared(report,slide,root,name,*,y=190,h=440):
    filename=name+'.png';shutil.copyfile(root/'comparison'/filename,report.assets/filename)
    slide['images'].append(dict(file=filename,x=64,y=y,w=1152,h=h))


def equation(report,slide,name,text,*,y=200,height=130,size=28):
    fig,ax=plt.subplots(figsize=(12,1.6));ax.axis('off')
    ax.text(.5,.5,text,fontsize=size,ha='center',va='center',color='black')
    report.figure(slide,name,fig,y=y,h=height)


def build_deck(root,data,method):
    report=Report(root/METHODS[method],'phase_loss_'+method)
    number={'legacy':'①','pair_mse':'②','pair_cross':'③'}[method]
    s=report.slide(f'実験{number}：'+{'legacy':'従来補正と通常MSE','pair_mse':'自己項・干渉項の補正','pair_cross':'独立残差積による学習'}[method],
        'N=256、T=64。振幅面は全16タイル、位相面からk枚を選択。seed42のみ。')
    report.table(s,[['残すk',16,8,4,2],['Adam更新回数',2000,4000,8000,16000]],64,205,[272,220,220,220,220],58,24)
    report.text(s,'通常ASM / 通常ASM、633 nm、10 µm、Zh=30 mm、Z1=50 mm、各軸2倍パディング。',64,355,1152,70,23)
    report.text(s,'初期振幅1・random位相。振幅0〜4、Adam学習率0.05→0のcosine減衰。',64,440,1152,65,24)
    report.text(s,'学習は合計30波面。評価は全ホログラム・共通の独立300波面、強度補正なし。',64,525,1152,65,24,True)
    report.text(s,'①と②のk=16は保存済み結果を再利用。①の条件別時間は欠測のため、短時間測定による推定を区別。',64,620,1152,55,19)
    if method=='legacy':
        s=report.slide('従来の補正と損失関数','選択したk枚を通る波面を合成してから強度を計算し、16/k倍する。')
        equation(report,s,'legacy_objective',r'$\widehat I=\frac{16}{k}\,\frac{1}{30}\sum_{m=1}^{30}\left|\sum_{\ell\in S}b_{\ell,m}\right|^2$'+'\n'+
                 r'$L=\operatorname{mean}[(\widehat I-T)^2]$',y=210,height=190,size=29)
        report.text(s,'位相面では自己項と干渉項の選択確率が異なるため、この一律補正は一般には不偏ではない。',64,460,1152,90,26,True)
        report.text(s,'本デッキの最適化結果は過去の保存結果を再利用。計算時間・メモリの短時間プローブのみ新規測定。',64,590,1152,65,22)
    if method!='legacy':
        s=report.slide('自己項と干渉項の補正','波面の和Uと強度和Dを再利用し、タイル間の複素積を個別には計算しない。')
        equation(report,s,'pair_estimator',r'$D_S=\sum_{\ell\in S}|b_\ell|^2,\quad C_S=\left|\sum_{\ell\in S}b_\ell\right|^2-D_S$'+'\n'+
                 r'$\widehat I=\alpha D_S+\beta C_S,\quad\alpha=\frac{16}{k},\quad\beta=\frac{240}{k(k-1)}$',y=190,height=170,size=26)
        report.table(s,[['k',16,8,4,2],['α',1,2,4,8],['β',1,'4.285714',20,120]],64,390,[272,220,220,220,220],52,23)
        report.text(s,'Z1は選択タイルごとに全画面の通常ASM（512² FFT）。同じ出力をUとDへ再利用。',64,565,1152,50,22,True)
        report.text(s,'自己項・干渉項の両方を自動微分。負の補正強度は非負化しない。k=1は対象外。',64,625,1152,45,20)
    if method=='pair_cross':
        s=report.slide('独立な2推定量から損失を作る','S1とS2は独立に抽出し、重複を許す。波面も独立な15枚ずつ。パラメータは共通。')
        equation(report,s,'cross_objective',r'$L=\operatorname{mean}[(\widehat I_1-T)(\widehat I_2-T)]$',y=205,height=100,size=32)
        equation(report,s,'cross_gradient',r'$\nabla L=\operatorname{mean}[(\widehat I_2-T)\nabla\widehat I_1+(\widehat I_1-T)\nabla\widehat I_2]$',y=330,height=110,size=25)
        report.text(s,'両枝の勾配を足してから、1回だけAdam更新する。平均してからMSEを取る方法ではない。',64,475,1152,80,25,True)
        report.text(s,'負の損失もそのまま扱う。学習損失の値を①②のMSEと直接比較しない。',64,595,1152,60,23)
        s=report.slide('分散項の除去が保証する範囲','独立かつ不偏な強度推定量なら、残差積の期待値は無限波面平均像のMSEになる。')
        equation(report,s,'variance_identity',r'$\mathbb{E}L_{\rm MSE}=\operatorname{mean}[(I_\infty-T)^2]+\operatorname{mean}[\operatorname{Var}(\widehat I)]$'+'\n'+
                 r'$\mathbb{E}L_{\rm cross}=\operatorname{mean}[(I_\infty-T)^2]$',y=210,height=180,size=26)
        report.text(s,'期待損失・期待勾配の性質であり、1回の推定値や有限回の最適化が良くなる保証ではない。',64,460,1152,90,25,True)
        report.text(s,'共通300波面で測る再生MSEは有限標本の評価。無限波面の理論基準と区別する。',64,595,1152,60,22)
    if method!='legacy':
        theory=read(root/'theory_validation.json')
        s=report.slide('小規模な数値検証','固定有限波面での全マスク平均と、共分散Iを満たす波面集合での独立残差積を別々に検証。')
        shared(report,s,root,'theory_validation',y=195,h=360)
        report.text(s,f'独立全組合せでの損失誤差 {theory["exact_loss_absolute_error"]:.1e}、勾配最大誤差 {theory["exact_gradient_max_abs"]:.2e}。',64,565,1152,50,23,True)
        report.text(s,'N=2・4タイル・k=2の検証。勾配は理論式・有限差分とも照合。学習はfloat32 / complex64。',64,620,1152,50,20)
    s=report.slide('全タイル再生時の最終MSE','各条件を最後の更新で評価。①は過去の保存結果、②のk=16は同値な①を再利用。')
    table=[['k','更新回数','① 従来','② 項別補正＋MSE','③ 残差積']]
    for k in COUNTS:table.append([k,32000//k,*[f'{data[m][k]["result"]["eval_mse"]:.6f}' for m in METHODS]])
    report.table(s,table,64,220,[90,150,304,304,304],65,24)
    report.text(s,'全条件：全16タイル、通常ASM / 通常ASM、共通300波面、再生強度の再正規化なし。',64,605,1152,60,23)
    for title,name,subtitle in [
        ('残すタイル数と最終再生MSE','final_mse','seed42のみ。理論的不偏性と、実際の再構成品質の改善は区別する。'),
        ('残すタイル数と平均再生強度','final_brightness','縦軸1がターゲットと同じ平均強度。画像を表示用にクリップする前の値。')]:
        s=report.slide(title,subtitle);shared(report,s,root,name,y=200,h=430)
        report.text(s,'①：従来補正＋MSE、②：項別補正＋MSE、③：項別補正＋独立残差積。誤差棒なし（1 seed）。',64,640,1152,35,18)
    s=report.slide(f'実験{number}：通常ASMでの再生像', '上：再生強度0〜1。下：再生強度−ターゲット（±0.6）。MSEは元の強度から計算。')
    target=np.load(root/'target.npy')
    for col,k in enumerate([None,*COUNTS]):
        x=90+col*232
        report.text(s,'ターゲット' if k is None else f'k={k}',x,180,180,40,24,True,'center')
        image=target if k is None else np.load(data[method][k]['path']/'intensity.npy')
        report.image(s,image,f'reconstruction_{k}',x,235,180)
        if k is not None:
            q=data[method][k]['result'];report.text(s,f'MSE {q["eval_mse"]:.5f}',x,418,180,35,19,False,'center')
            report.image(s,image-target,f'difference_{k}',x,475,180,cmap='coolwarm',lo=-.6,hi=.6)
    s=report.slide(f'実験{number}：振幅・位相ホログラム','振幅0（黒）〜4（白）。位相0〜2πの循環カラーマップ。最適化後の全ホログラム。')
    for col,k in enumerate(COUNTS):
        x=240+col*240
        report.text(s,f'k={k}',x,180,210,40,24,True,'center')
        report.image(s,data[method][k]['path']/'amplitude.npy',f'amplitude_{k}',x,235,200,hi=4)
        report.image(s,data[method][k]['path']/'phase.npy',f'phase_{k}',x,470,200,cmap='twilight',hi=2*np.pi)
    report.text(s,'振幅面',64,305,150,50,25,True);report.text(s,'位相面',64,540,150,50,25,True)
    for title,name,subtitle in [
        ('更新回数と全タイル再生MSE','mse_updates','②③は50更新ごと。①は保存済みの記録点をそのまま使用（k=8/4/2は100/200/400更新ごと）。'),
        ('学習時間と全タイル再生MSE','mse_time','実線：測定した学習時間。破線：①および再利用条件の時間推定。評価・保存時間は除外。')]:
        s=report.slide(title,subtitle);shared(report,s,root,name,y=185,h=470)
        if name=='mse_time':report.text(s,'①の条件別実時間は欠測。現在の短時間測定×更新回数による推定であり、厳密な時間比ではない。',64,658,1152,28,17)
    if method!='legacy':
        s=report.slide('更新回数と平均再生強度','全タイル通常ASMでの再生像の平均強度比。点線1がターゲットと同じ平均強度。')
        shared(report,s,root,'brightness_updates',y=185,h=470)
    s=report.slide(f'実験{number}：学習損失の履歴',
        '③は符号付きの残差積損失であり、①②のMSEと数値を直接比較しない。' if method=='pair_cross' else
        'このスライドは当該手法の学習MSEのみ。再構成品質の比較には全タイル再生MSEを使用する。')
    shared(report,s,root,'training_loss_'+method,y=185,h=470)
    s=report.slide('計算時間とGPUメモリ','全手法を新しく短時間測定。3更新ウォームアップ後の12更新平均。学習用の合計波面数は30。')
    shared(report,s,root,'resources',y=195,h=400)
    report.text(s,'メモリはPyTorch allocatedのピーク。reservedはJSONへ別記。共通300評価波面をGPUへ保持した条件。',64,610,1152,60,20)
    if method!='legacy':
        s=report.slide('同じホログラムでの推定量の分散','全タイル最適化済みホログラムを固定。128回の独立試行、勾配は最初の32回。最適化は行わない。')
        shared(report,s,root,'fixed_hologram_variance',y=200,h=410)
        report.text(s,'左は各30波面の補正像分散の比。右は異なる目的関数それぞれの勾配ノイズで、品質の順位ではない。',64,620,1152,55,19)
    if method=='pair_cross':
        s=report.slide('マスク回数と波面付き利用回数','位相タイルの光学的な利用回数。選ばれなかった位相にもAdamの過去モーメントによる更新はあり得る。')
        table=[['k','更新回数','①②の平均\nマスク出現','③の平均\nマスク出現','平均波面付き利用\n①②③共通']]
        for k in COUNTS:
            q=data[method][k]['result']
            table.append([k,32000//k,'2,000',f'{np.mean(q["mask_appearances"]):,.0f}',f'{np.mean(q["wavefront_tile_uses"]):,.0f}'])
        report.table(s,table,64,220,[90,180,270,270,342],65,22)
        report.text(s,'③は15波面×2マスクのため出現回数は倍になるが、波面数を掛けた平均利用は揃う。',64,585,1152,75,24,True)
        s=report.slide('全更新における伝播計算回数','1波面・1区間の通常ASMを1回とする。各セルはZh / Z1。自動微分の随伴回数も同数。')
        table=[['k','① 従来','② 項別補正＋MSE','③ 残差積']]
        for k in COUNTS:
            cells=[]
            for m in METHODS:
                c=data[m][k]['result']['counts']['training'];cells.append(f'{c["zh_forward"]:,} / {c["z1_forward"]:,}')
            table.append([k,*cells])
        report.table(s,table,64,220,[90,354,354,354],65,20)
        report.text(s,'②③のZ1は選択タイル別に計算。k=16は係数が相殺するため全画面1回へ簡約。評価の伝播は別に記録。',64,600,1152,65,20)
        s=report.slide('負の推定量・負の損失と学習の安定性','③のみ。50更新の区間平均。補正像・損失にはclampや絶対値を適用していない。')
        shared(report,s,root,'signed_stability',y=200,h=420)
    s=report.slide('結果の考察と限界','理論的不偏性と有限回の最適化結果を分けて読む。今回の本実験はseed42のみ。')
    improved2=[str(k) for k in COUNTS if data['pair_mse'][k]['result']['eval_mse']<data['legacy'][k]['result']['eval_mse']*.999]
    improved3=[str(k) for k in COUNTS if data['pair_cross'][k]['result']['eval_mse']<data['legacy'][k]['result']['eval_mse']*.999]
    report.text(s,'②が①より低い最終MSE：'+('k='+', '.join(improved2) if improved2 else '今回の条件ではなし。'),64,200,1152,75,27,True)
    report.text(s,'③が①より低い最終MSE：'+('k='+', '.join(improved3) if improved3 else '今回の条件ではなし。'),64,300,1152,75,27,True)
    brighter=[str(k) for k in COUNTS if abs(data['pair_cross'][k]['result']['intensity_ratio']-1)<abs(data['legacy'][k]['result']['intensity_ratio']-1)]
    report.text(s,'③の平均強度比が①より1に近い：'+('k='+', '.join(brighter) if brighter else '今回の条件ではなし。'),64,390,1152,65,25,True)
    report.text(s,'項別補正は強度の不偏性を戻すが、通常MSEには分散へのペナルティが残る。',64,475,1152,65,24)
    report.text(s,'独立残差積は分散項を期待値で除く。一方、推定量・勾配のノイズが大きいと学習は不安定になり得る。',64,550,1152,70,24)
    report.text(s,'複数seedでの標準偏差は未評価。有限300波面の評価と、無限波面平均の理論目標は一致とは限らない。',64,640,1152,40,18)
    manifest=report.finish()
    manifest['output_title']='2026-11-24_実験'+number+'_'+{'legacy':'従来補正と通常MSE','pair_mse':'自己項干渉項補正とMSE','pair_cross':'項別補正と独立残差積'}[method]
    manifest['source_note']='同じ研究フォルダのconfig.json、seed42/k*/result.json、history.csv、保存配列、および親フォルダcomparison/final_metrics.csvに基づく。実験①の最適化は2026-11-17のasm_matched_tile_exposure_300_20261117保存結果を再利用。②のk=16も同値な①を再利用。資源プローブと②③の残りは今回の新規計算。検証は親フォルダtheory_validation.json、test_results.json、historical_replay_validation.json、variance_diagnostic.json。'
    (report.folder/'slide_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    shutil.copyfile(root/'comparison/final_metrics.csv',report.folder/'comparison_final_metrics.csv')
    return manifest


def main(root):
    data=load_results(root);make_figures(root,data)
    manifests=[build_deck(root,data,method) for method in METHODS]
    print([(m['kind'],len(m['slides'])) for m in manifests])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
