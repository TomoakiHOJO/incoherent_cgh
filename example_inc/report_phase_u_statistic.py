"""Slides from the completed U-statistic experiment; never reruns optimization."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.study_figures import Report,plt
from utils.study_figures import equation
from utils.study_io import load_curve
PREVIOUS = Path(__file__).resolve().parents[1] / 'outputs_inc/2026-11-24_incoherent_phase_intensity_loss_study'


def read(path):return json.loads(path.read_text())


def picture(slide,name,*,y=190,h=440):
    slide['images'].append(dict(file=name+'.png',x=64,y=y,w=1152,h=h))


def main(root):
    root=root.resolve()
    assert read(root/'status.json')['research_results_complete']
    metrics={q['condition']:q for q in read(root/'comparison_metrics.json')}
    diag=read(root/'gradient_variance.json')['conditions']
    assess=read(root/'budget_assessment.json')
    target=np.load(root/'target.npy')
    validation=[]
    for name in ('IV_A','IV_B'):
        q=read(root/name/'result.json');image=np.load(root/name/'intensity.npy')
        a=np.load(root/name/'amplitude.npy');p=np.load(root/name/'phase.npy')
        assert all(np.isfinite(x).all() and x.shape==(256,256) for x in (a,p,image))
        assert a.min()>=0 and a.max()<=4
        assert abs(float(((image-target)**2).mean())-q['eval_mse'])<1e-7
        assert abs(float(image.mean()/target.mean())-q['intensity_ratio'])<2e-6
        validation.append(dict(condition=name,saved_arrays_match_metrics=True))
    (root/'slide_data_validation.json').write_text(json.dumps(validation,indent=2))
    report=Report(root,'phase_loss_u_statistic')
    s=report.slide('U統計量による位相面間引きの学習',
        'k=4 / 16タイル、seed42。同じ伝播予算で、独立マスクと全残差ペアを利用する。')
    report.text(s,'30波面：MSE 0.01239 から 0.00860（③-A比30.6%低下）。',64,220,1152,85,30,True)
    report.text(s,'100波面：MSE 0.01002 から 0.00660（③-B比34.1%低下）。',64,350,1152,85,30,True)
    report.text(s,'固定ホログラムの分散診断でも、マスク独立化とU統計量の両方で勾配分散が低下。',64,490,1152,90,26)
    report.text(s,'新規長時間実験は④-A／④-Bのみ。①②③は保存済み結果を再利用。',64,625,1152,45,21)

    s=report.slide('光学系と共通条件','間引くのは位相ホログラム面のみ。振幅・位相の両パラメータを最適化する。')
    report.table(s,[['項目','条件'],
        ['ホログラム','N=256、T=64。振幅面は全16枚、位相面は4枚を選択。'],
        ['光学系','波長633 nm、ピッチ10 µm。Zh=30 mm、Z1=50 mm。'],
        ['伝播','通常ASM / 通常ASM。各軸padding=2、周波数マスクなし。'],
        ['初期値・制約','振幅1、random位相seed42。振幅を0〜4へ射影。'],
        ['最適化','fused Adam、学習率0.05、8,000更新をhorizonとするcosine。'],
        ['評価','全ホログラム・全面・共通の独立300波面（seed44）。強度補正なし。']],
        64,200,[250,902],58,21)
    report.text(s,'計算：Windows WSL2 Ubuntu、RTX 3070 Ti。光学位相float32、波面complex64。',64,630,1152,40,20)

    s=report.slide('4条件の比較と計算予算','各推定量のマスク・波面は独立。別のマスク間で選択タイルの重複を許す。')
    report.table(s,[['条件','合計波面','マスク数','1推定量の\n波面数','更新回数','損失'],
        ['③-A',30,2,15,'8,000','独立残差積'],['③-B',100,2,50,'2,400','独立残差積'],
        ['④-A',30,30,1,'8,000','U統計量'],['④-B',100,100,1,'2,400','U統計量']],
        64,210,[150,155,155,175,190,327],65,22)
    report.text(s,'自己項用のZ1伝播を含め、4条件とも学習の順伝播＋随伴は240万回。',64,565,1152,50,24,True)
    report.text(s,'100波面条件はcosine減衰の途中で打ち切る。終了時LR≈0.03970、30波面条件は0。',64,625,1152,45,20)

    s=report.slide('U統計量の損失と勾配','各波面に別のマスクを適用し、自己項・干渉項補正後の強度を1つの推定量とする。')
    equation(report,s,'u_loss',
        r'$\widehat I_i=4D_i+20C_i,\qquad r_i=\widehat I_i-I_{\rm target}$'+'\n'+
        r'$L_U=\frac{\left\|\sum_i r_i\right\|^2-\sum_i\|r_i\|^2}{B(B-1)P},\qquad P=N^2$',
        y=195,height=205,size=29)
    equation(report,s,'u_gradient',
        r'$\frac{\partial L_U}{\partial\widehat I_i}=\frac{2}{B(B-1)P}\left(\sum_j r_j-r_i\right)$',
        y=420,height=110,size=29)
    report.text(s,'全項を自動微分。負の補正強度・損失はそのまま保持。B=2は独立残差積と一致。',64,570,1152,55,23,True)
    report.text(s,'B²個の残差ペアや複素積は作らず、累積和と二乗和を利用する。',64,635,1152,40,21)

    s=report.slide('固定ホログラムでの勾配分散','30波面・16試行。前半15枚と後半15枚で独立残差積、同じ30推定量でU統計量を比較。')
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    names=['shared2_product','independent30_product','independent30_u']
    labels=['共通2マスク\n残差積','独立30マスク\n残差積','独立30マスク\nU統計量']
    for ax,field,ylabel in [(axs[0],'variance_trace','勾配分散の総和（trace）'),
                           (axs[1],'gradient_noise_l2','勾配ノイズ √ΣVar(g)')]:
        values=[diag[name][field] for name in names]
        bars=ax.bar(labels,values,color=['#28628A','#A56336','#8567A1'])
        ax.set_ylim(0,max(values)*1.2);ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.15)
        ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
        ax.bar_label(bars,labels=[f'{v:.3g}' for v in values],padding=4,color='black')
    fig.tight_layout();report.figure(s,'u_gradient_variance_linear',fig,y=190,h=360)
    report.text(s,'共通2マスクから独立30マスク：分散traceが43.4%低下。独立残差積からU：48.1%低下。',64,565,1152,60,23,True)
    report.text(s,'同じ固定ホログラムでの標本分散。学習全体や複数seedの分散を測ったものではない。',64,635,1152,40,20)

    s=report.slide('同じ伝播予算での最終結果','共通300波面・全ホログラム・通常ASMで評価。学習の論理伝播回数は各240万回。')
    table=[['条件','再生MSE','平均強度比','学習時間（秒）','終了時LR']]
    for key,label in [('III_A','③-A 30波面'),('III_B','③-B 100波面'),('IV_A','④-A U 30波面'),('IV_B','④-B U 100波面')]:
        q=metrics[key];table.append([label,f'{q["eval_mse"]:.6f}',f'{q["intensity_ratio"]:.4f}',f'{q["training_seconds"]:.1f}',f'{q["learning_rate"]:.5f}'])
    report.table(s,table,64,220,[260,230,230,230,202],65,23)
    report.text(s,'④-Aは同じ予算の③-BよりMSEが14.1%低い。最終学習時間は204.3秒と195.9秒。',64,590,1152,65,23,True)
    report.text(s,'波面数の違いにより減衰の進み具合が異なる。予算比較と完全収束後の比較を分ける。',64,650,1152,35,19)

    for title,name,subtitle,foot in [
        ('更新回数と再生MSE','updates_eval_mse','①②③は過去の保存結果。④-A／④-Bは今回の新規計算。','③-B・④-Bは2,400更新で打ち切った範囲を表示。'),
        ('累積伝播計算回数と再生MSE','cumulative_propagations_eval_mse','1波面・1区間の順伝播または随伴を1回として数える。評価・診断は含めない。','通常ASM1回はFFT2とIFFT2。①は自己項用のタイル別伝播がなく、1更新の回数が少ない。'),
        ('累積学習時間と再生MSE','training_seconds_eval_mse','評価・保存を除く学習実時間。①のみ保存済み短時間プローブからの推定（破線）。','①の条件別実時間は欠測。②③の実測は過去の保存値、④は今回の実測。'),
        ('平均再生強度比の推移','updates_intensity_ratio','縦軸1がターゲットと同じ平均強度。表示・評価のための再正規化は行わない。','U統計量の損失と、比較指標の通常MSEを区別する。')]:
        s=report.slide(title,subtitle);picture(s,name,y=180,h=450)
        report.text(s,foot,64,640,1152,40,19)

    first=assess['first_recorded_threshold_crossing'];ref=assess['reference']
    h=load_curve(root/'IV_A',8000,300)
    oldpath=Path(metrics['III_B']['source']);old=load_curve(oldpath,2400,1000)
    fig,axs=plt.subplots(1,2,figsize=(13,4.8))
    for ax,field,xlabel in [(axs[0],'cumulative_propagations','累積伝播回数（百万回）'),(axs[1],'training_seconds','累積学習時間（秒）')]:
        divisor=1e6 if field=='cumulative_propagations' else 1
        for values,label,color in [(old,'③-B 100波面','#A56336'),(h,'④-A U 30波面','#39846F')]:
            ax.plot([q[field]/divisor for q in values],[q['eval_mse'] for q in values],label=label,color=color)
        ax.axhline(ref['eval_mse'],color='black',ls='--',lw=1,label='③-B 2,400更新のMSE')
        ax.scatter(first[field]/divisor,first['eval_mse'],color='black',zorder=5)
        ax.set_xlabel(xlabel);ax.set_ylabel('全タイル再生MSE');ax.set_yscale('log');ax.grid(alpha=.15)
    axs[0].legend(fontsize=10);fig.tight_layout()
    s=report.slide('同じMSEへ到達するまでの計算量','③-Bの2,400更新時点MSE=0.010016を基準に、④-Aの保存評価点を調べる。')
    report.figure(s,'u_threshold_efficiency',fig,y=190,h=360)
    report.text(s,'④-Aは5,250更新で到達：157.5万回・134.7秒。③-Bの240万回・195.9秒より少ない。',64,565,1152,60,23,True)
    report.text(s,'以降の全保存点でも基準以下。ただし減衰率が異なり、収束や複数seedでの再現を保証しない。',64,635,1152,40,19)

    paths=[Path(metrics[k]['source']) for k in ('III_A','IV_A','IV_B')]
    labels=['③-A 30波面','④-A U 30波面','④-B U 100波面']
    s=report.slide('同じ予算で保存された再生像','上：再生強度0〜1、下：再生強度−ターゲット（±0.6）。共通300波面での評価。')
    for col,(label,path) in enumerate([('ターゲット',None),*zip(labels,paths)]):
        x=100+col*290;report.text(s,label,x,180,230,40,23,True,'center')
        image=target if path is None else np.load(path/'intensity.npy')
        report.image(s,image,'u_reconstruction_'+str(col),x,230,220)
        if path:
            mse=float(((image-target)**2).mean());report.text(s,f'MSE {mse:.5f}',x,450,220,32,18,False,'center')
            report.image(s,image-target,'u_difference_'+str(col),x+30,495,160,cmap='coolwarm',lo=-.6,hi=.6)
    report.text(s,'③-Bの2,400更新画像は未保存のため掲載しない。数値比較は保存履歴を使用。',64,675,1152,25,16)

    s=report.slide('最適化された振幅・位相ホログラム','振幅0（黒）〜4（白）。位相は2πで折り返して循環色で表示。')
    for col,(label,path) in enumerate(zip(labels,paths)):
        x=300+col*290;report.text(s,label,x,180,240,40,23,True,'center')
        report.image(s,path/'amplitude.npy','u_amplitude_'+str(col),x,230,210,hi=4)
        report.image(s,np.load(path/'phase.npy')%(2*np.pi),'u_phase_'+str(col),x,470,210,cmap='twilight',hi=2*np.pi)
    report.text(s,'振幅面',64,310,180,50,26,True);report.text(s,'位相面',64,545,180,50,26,True)

    s=report.slide('GPUメモリと実装上の条件','直接の自動微分。300評価波面をGPUへ保持した条件のPyTorchピーク値。')
    rows=[['条件','allocated（MiB）','reserved（MiB）']]
    for key,label in [('III_A','③-A 30波面'),('III_B','③-B 100波面（参考）'),('IV_A','④-A U 30波面'),('IV_B','④-B U 100波面')]:
        q=metrics[key];rows.append([label,f'{q["peak_allocated_mib"]:.1f}',f'{q["peak_reserved_mib"]:.1f}'])
    report.table(s,rows,64,220,[432,360,360],65,24)
    report.text(s,'③-Bのみ8,000更新全体の保存ピーク。2,400更新時点の厳密な比較値ではない。',64,580,1152,60,22,True)
    report.text(s,'Uは全波面を一括保持する実装。メモリ差は損失関数だけでなくバッチ構成の違いも含む。',64,645,1152,40,20)

    full=read(oldpath/'result.json')
    s=report.slide('参考：以前の100波面・8,000更新','このページの③-Bは予算外。伝播回数800万回で、主比較の240万回の3.33倍。')
    for col,(label,path) in enumerate([('ターゲット',None),('③-B 100波面・8,000更新',oldpath),('④-A 30波面・8,000更新',paths[1])]):
        x=125+col*390;report.text(s,label,x,200,300,55,22,True,'center')
        image=target if path is None else np.load(path/'intensity.npy')
        report.image(s,image,'u_reference_'+str(col),x,280,280)
    report.text(s,f'③-B保存最終MSE={full["eval_mse"]:.6f}。④-Aの0.008602は、この精度にはまだ届いていない。',64,610,1152,65,24,True)

    s=report.slide('結果の考察と限界','seed42のみ。固定ホログラムの分散診断と、最適化後の再生精度を分けて読む。')
    report.text(s,'独立マスク化とU統計量の両方で、診断した勾配分散が低下した。',64,200,1152,70,27,True)
    report.text(s,'同じ予算では、30波面Uが100波面の独立残差積より低いMSEになった。',64,300,1152,80,27,True)
    report.text(s,'ただし、以前の100波面・8,000更新の精度を、今回の予算で再現できたわけではない。',64,410,1152,90,25)
    report.text(s,'診断は16試行、最適化は単一seed。減衰進度も条件間で異なる。\n再生MSEの改善をU単独の効果とは断定しない。',64,535,1152,90,24)
    report.text(s,'理論的不偏性の対象は無限波面平均像。ここでの品質評価は共通300波面の有限標本。',64,640,1152,40,19)

    pre=read(root/'preflight.json')
    s=report.slide('Appendix：数値検証と結果の出典','最適化を再実行せず、完成済みの保存結果から集計した。')
    report.text(s,'関連26テスト合格：B=2の損失・勾配、全組合せと累積式、独立マスク一括処理と波面別処理を照合。',64,210,1152,105,25,True)
    report.text(s,'100波面GPU検証：Zhは順伝播／随伴各100回、Z1は各400回。有限な損失と両ホログラム勾配を確認。',64,355,1152,100,24)
    report.text(s,'損失の二次和は相殺誤差を抑えるためfloat64で累積。光学計算と最適化変数の精度は従来と共通。',64,490,1152,100,24)
    report.text(s,'出典：同じフォルダのconfig、comparison_metrics、gradient_variance、budget_assessment、IV_A／IV_Bの履歴と保存配列。',64,625,1152,55,18)
    manifest=report.finish()
    manifest['output_title']='2026-11-24_U統計量_位相面間引き_k4'
    manifest['source_note']='新規結果は同フォルダIV_A/IV_B、comparison_metrics.json/csv、gradient_variance.json、budget_assessment.json、preflight.json。①②③はconfig.jsonに記載した2026-11-24_incoherent_phase_intensity_loss_studyの過去保存結果。③-Bの2,400更新は履歴のみ、8,000更新画像は予算外と明示。全評価は通常ASM/ASM・全ホログラム・共通300波面、seed42のみ。'
    (root/'slide_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('slides',len(manifest['slides']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    main(parser.parse_args().root)
