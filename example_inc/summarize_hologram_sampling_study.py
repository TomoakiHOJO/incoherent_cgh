"""Prepare evidence images and slide manifests from completed sampling runs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

ROOT=Path(__file__).resolve().parents[1]
PREVIOUS=ROOT/'outputs_inc/asm_matched_tile_exposure_300_20261117'
COUNTS=[16,8,4,2,1]
COLORS={16:'#000000',8:'#267760',4:'#245B85',2:'#A4572F',1:'#8F4572'}
static_font=Path('/tmp/cgh_NotoSansJP_Regular.ttf')
windows_font=Path('/mnt/c/Windows/Fonts/NotoSansJP-VF.ttf')
if not static_font.exists() and windows_font.is_file():
    instantiateVariableFont(TTFont(str(windows_font)),{'wght':400},inplace=True).save(static_font)
if static_font.is_file():
    font_manager.fontManager.addfont(str(static_font))
# Mac/Linux development must not require the WSL Windows-font mount.
available_fonts={font.name for font in font_manager.fontManager.ttflist}
font_family=next((name for name in ('Noto Sans JP','Noto Sans CJK JP','Hiragino Sans',
                                  'Hiragino Kaku Gothic ProN','Yu Gothic','IPAexGothic')
                  if name in available_fonts),'DejaVu Sans')
plt.rcParams.update({'font.family':font_family,'text.color':'black','axes.labelcolor':'black',
                     'xtick.color':'black','ytick.color':'black','font.size':14,'axes.spines.top':False,
                     'axes.spines.right':False,'savefig.facecolor':'white'})


def read(path):return json.loads(path.read_text())
def histories(folder,name):
    path=folder/f'{name}_history.csv'
    with (path if path.exists() else folder/'history.csv').open() as f:
        rows=list(csv.DictReader(f))
    return [x for x in rows if x.get('condition',name)==name]


class Report:
    def __init__(self,folder,kind):
        folder=folder.resolve()
        self.folder,self.kind=folder,kind
        self.assets=folder/'figures';self.assets.mkdir(exist_ok=True)
        self.slides=[]
    def slide(self,title,subtitle='',notes=''):
        s=dict(title=title,text=[],images=[],tables=[],notes=notes)
        if subtitle:self.text(s,subtitle,64,114,1152,60,22)
        self.slides.append(s);return s
    def text(self,s,text,x,y,w,h,size=22,bold=False,align='left'):
        s['text'].append(dict(text=text,x=x,y=y,w=w,h=h,size=size,bold=bold,align=align))
    def table(self,s,rows,x,y,widths,height=48,size=21):
        s['tables'].append(dict(rows=rows,x=x,y=y,widths=widths,rowHeight=height,fontSize=size))
    def image(self,s,array,name,x,y,w=170,h=None,cmap='gray',lo=0,hi=1):
        if isinstance(array,Path):array=np.load(array)
        filename=name+'.png'
        value=plt.get_cmap(cmap)(np.clip((array-lo)/(hi-lo),0,1))
        Image.fromarray(np.uint8(value*255)).save(self.assets/filename)
        s['images'].append(dict(file=filename,x=x,y=y,w=w,h=h or w))
    def figure(self,s,name,fig,x=64,y=180,w=1152,h=440):
        fig.savefig(self.assets/(name+'.png'),dpi=160,bbox_inches='tight',pad_inches=.15)
        plt.close(fig)
        s['images'].append(dict(file=name+'.png',x=x,y=y,w=w,h=h))
    def finish(self):
        result=dict(kind=self.kind,folder=str(self.folder),assets=str(self.assets),slides=self.slides)
        (self.folder/'slide_manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        return result


def setup(report,joint=False,shifted=False):
    s=report.slide('両ホログラム面の間引き' if joint else '間引き学習における伝播法の比較',
                   'N = 256、T = 64、各面16タイル。学習30波面、再生は独立した共通300波面。')
    report.text(s,'振幅面から位相面：30 mm　　位相面からスクリーン：50 mm',64,184,1152,44,25,True)
    report.text(s,'波長633 nm、画素ピッチ10 µm、各軸2倍パディング、float32 / complex64',64,233,1152,40,22)
    rows=[['各面に残す枚数 k',*map(str,COUNTS)],
          ['更新回数',*[f'{2000*16//k:,}' for k in COUNTS]],
          ['学習強度の補正',*[f'{(16/k)**(2 if joint else 1):g}倍' for k in COUNTS]]]
    report.table(s,rows,64,296,[352,160,160,160,160,160],48,22)
    report.text(s,'Adam学習率は0.05から0へのコサイン減衰。初期振幅1、共通のランダム初期位相。',64,466,1152,40,22)
    report.text(s,'両面から独立にk枚を抽出。各面の1タイルの期待選択回数を2,000回に揃える。' if joint else
                '位相面または振幅面の片方を間引く。初期状態・波面・選択マスクは前回と共通。',64,518,1152,48,22)
    report.text(s,'学習は両区間とも通常ASM。再生は間引きを外し、補正なし・両区間とも通常ASM。' if joint else
                '学習は両区間をshifted ASMへ変更。再生は全条件で通常ASM / 通常ASM。',64,574,1152,48,22,True)
    report.text(s,'選択回数を揃えた固定予算での比較。収束を判定して停止した実験ではない。',64,644,1152,32,19)


def reconstruction(report,folder,keys,title,diff=False,second_folder=None):
    s=report.slide(title,'強度表示0〜1。差分は再生強度 − ターゲット、共通表示範囲−0.6〜+0.6。MSEは表示前の値。')
    report.image(s,PREVIOUS/'target.npy','target',70,207,164)
    report.text(s,'ターゲット',64,165,180,32,22,True,align='center')
    if second_folder is None:
        for col,(name,label) in enumerate(keys):
            source=PREVIOUS if name=='full' else folder
            x=262+col*192
            report.text(s,label,x-8,166,180,30,21,True,align='center')
            report.image(s,source/f'{name}_intensity.npy',f'{name}_intensity',x,207,164)
            report.image(s,source/f'{name}_difference.npy',f'{name}_difference',x,437,164,cmap='coolwarm',lo=-.6,hi=.6)
        report.text(s,'通常ASMによる再生',64,395,180,31,19,True)
        report.text(s,'符号付き差分',64,475,180,40,21,True)
        report.text(s,'青：不足\n赤：過大',64,525,180,72,20)
    else:
        report.text(s,'通常ASMで学習',64,370,180,36,19,True)
        report.text(s,'shifted ASMで学習',64,609,190,36,19,True)
        report.text(s,'青：不足\n赤：過大' if diff else '再生はどちらも\n通常ASM / 通常ASM',64,450,180,95,19)
        for col,(name,label) in enumerate(keys):
            x=262+col*192
            report.text(s,label,x-8,166,180,30,21,True,align='center')
            for row,source in enumerate((PREVIOUS,second_folder)):
                tag='difference' if diff else 'intensity'
                report.image(s,source/f'{name}_{tag}.npy',f'{source.name}_{name}_{tag}',x,207+239*row,164,
                             cmap='coolwarm' if diff else 'gray',lo=-.6 if diff else 0,hi=.6 if diff else 1)


def histogram_holograms(report,folder,keys,title,previous=False,plane_name=None):
    s=report.slide(title,'振幅は0（黒）〜4（白）。位相は0〜2πの循環カラーマップ。全条件で初期位相は共通。')
    report.text(s,'振幅面',64,241,150,42,23,True)
    report.text(s,'位相面',64,496,150,42,23,True)
    for col,(key,label) in enumerate(keys):
        source=PREVIOUS if key=='full' and previous else folder
        width=204 if len(keys)==4 else 178
        x=(225+col*245) if len(keys)==4 else (210+col*201)
        report.text(s,label,x-6,169,width+12,31,21,True,align='center')
        report.image(s,source/f'{key}_amplitude.npy',f'{source.name}_{key}_amp',x,217,width,hi=4)
        report.image(s,source/f'{key}_phase.npy',f'{source.name}_{key}_phase',x,455,width,cmap='twilight',hi=2*np.pi)


def history_figure(report,folder,keys,title,baseline=True):
    s=report.slide(title,'横軸は各タイルの期待選択回数。学習MSEと、全タイル・通常ASMによる再生MSEを分けて表示。')
    fig,axes=plt.subplots(1,2,figsize=(13,4.4))
    all_keys=([('full','16枚（全タイル）')] if baseline else [])+keys
    for name,label in all_keys:
        source=PREVIOUS if name=='full' and baseline else folder
        rows=histories(source,name)
        for ax,metric in zip(axes,('training_mse_window_mean','eval_mse')):
            selected=[r for r in rows if r.get(metric) not in ('',None) and float(r['expected_selections'])>0]
            x=[float(r['expected_selections']) for r in selected];y=[float(r[metric]) for r in selected]
            k=16 if name=='full' else int(name.split('_')[-1])
            ax.plot(x,y,label=label,color=COLORS[k],lw=1.8)
            ax.set(xlabel='1タイルあたりの期待選択回数',ylabel='MSE（対数軸）',xlim=(0,2000))
            ax.grid(alpha=.15)
    for ax in axes:ax.set_yscale('log')
    axes[0].set_title('学習MSE（強度補正あり）',color='black')
    axes[1].set_title('通常ASMでの再生MSE（独立300波面）',color='black')
    axes[1].legend(fontsize=11,frameon=False)
    fig.tight_layout();report.figure(s,title,fig,y=198,h=424)
    report.text(s,'学習は各更新30波面の平均強度に対するMSE。再生では間引き・強度補正を適用しない。',64,638,1152,37,20)


def joint(folder):
    report=Report(folder,'joint')
    current=read(folder/'summary.json')['conditions'];previous=read(PREVIOUS/'summary.json')['conditions']
    assert len(current)==4
    setup(report,joint=True)
    s=report.slide('両面間引きの強度補正と選択回数')
    report.text(s,'各面の選択率 p = k/16。学習時の平均強度に 1/p² = (16/k)² を掛ける。',64,149,1152,65,28,True)
    report.text(s,'振幅面と位相面のマスクは独立。全30波面に対して同じ2枚のマスクを使う。',64,239,1152,55,24)
    report.text(s,'補正は光量の減少を補うもの。位相タイル間の干渉項まで元に戻す補正ではない。',64,316,1152,65,24,True)
    report.table(s,[['各面に残す枚数',8,4,2,1],['各タイルの期待選択回数',2000,2000,2000,2000],
                    ['各タイル対の期待選択回数',1000,500,250,125]],64,421,[440,178,178,178,178],54,21)
    report.text(s,'各面の選択回数を揃えても、振幅・位相タイルの組合せが同時に選ばれる回数は減る。',64,619,1152,50,22)
    s=report.slide('通常ASMでの最終再生MSE','通常ASM / 通常ASM、両面全タイル、独立300波面で共通評価。')
    rows=[['残す枚数','更新回数','位相面のみ*','振幅面のみ*','両面（今回）']]
    for k in COUNTS:
        key='full' if k==16 else f'both_{k}'
        result=previous['full'] if k==16 else current[key]
        rows.append([str(k),f'{result["updates"]:,}',f'{previous["full" if k==16 else f"phase_{k}"]["eval_mse"]:.5f}',
                     f'{previous["full" if k==16 else f"amplitude_{k}"]["eval_mse"]:.5f}',f'{result["eval_mse"]:.5f}'])
    report.table(s,rows,64,213,[170,190,250,250,292],58,24)
    report.text(s,'* 片面のみの間引きと全タイル条件は2026-11-17の300波面版を参照。今回の新規測定と区別。',64,600,1152,66,20)
    keys=[('full','16枚（間引きなし）')]+[(f'both_{k}',f'各面{k}枚') for k in (8,4,2,1)]
    reconstruction(report,folder,keys,'両面間引きで学習したホログラムの再生')
    # Add measured MSE and update counts below the top row.
    s=report.slides[-1]
    for col,(key,label) in enumerate(keys):
        row=previous['full'] if key=='full' else current[key]
        report.text(s,f'MSE {row["eval_mse"]:.5f}\n{row["updates"]:,}更新',254+col*192,373,180,57,17,align='center')
    histogram_holograms(report,folder,keys,'両面間引きで最適化された振幅・位相',previous=True)
    history_figure(report,folder,[(f'both_{k}',f'各面{k}枚') for k in (8,4,2,1)],'両面間引きの学習・再生履歴')
    s=report.slide('両面間引きの結果と解釈')
    ratio=current['both_1']['eval_mse']/previous['full']['eval_mse']
    report.text(s,f'各面1枚の再生MSEは {current["both_1"]["eval_mse"]:.5f}。全タイル条件の約{ratio:.1f}倍。',64,161,1152,65,28,True)
    report.text(s,'各面の期待選択回数と学習率の進捗を揃えても、全タイル再生の精度は維持できなかった。',64,257,1152,70,25)
    report.text(s,'両面の間引きでは同時に使える経路とタイル対の選択回数が減る。光量補正だけでは\n位相タイル間の干渉や、全タイルを同時に使う目的関数と一致しない。',64,360,1152,102,25)
    report.text(s,'今回の範囲：1ターゲット・1初期シード。学習予算は固定であり、収束や統計的優位性の証明ではない。',64,533,1152,90,23)
    return report.finish()


def shifted(folder):
    report=Report(folder,'shifted')
    cur=read(folder/'summary.json')['conditions'];old=read(PREVIOUS/'summary.json')['conditions']
    assert len(cur)==9
    setup(report,shifted=True)
    s=report.slide('shifted ASMの学習条件と比較の範囲')
    report.text(s,'両区間とも全タイルshifted ASM。C方式の出力パッチサンプリングは使わない。',64,155,1152,72,27,True)
    report.text(s,'ソフトマスク幅16、Nyquist端点平均あり。入力タイルの複素寄与を足し合わせた後に強度を計算。',64,263,1152,78,25)
    report.text(s,'学習時のみ指定面のタイルを間引き、強度を16/k倍。全30波面の平均強度に対する\nMSEから、振幅・位相の勾配を積算して1回だけAdamを更新する。',64,372,1152,100,25)
    report.text(s,'比較する通常ASMの学習結果は2026-11-17の300波面版。今回のshifted ASMは\n同じ初期値、波面列、タイル抽出列、学習率、更新予算で新規実行。',64,520,1152,100,23)
    s=report.slide('全タイル通常ASM再生での精度比較','同じ学習条件でも、学習に用いる伝播モデルを変更すると最適化結果が変わる。')
    fig,axs=plt.subplots(1,2,figsize=(13,4.3))
    for ax,plane,label in zip(axs,('phase','amplitude'),('位相面を間引き','振幅面を間引き')):
        keys=['full']+[f'{plane}_{k}' for k in COUNTS[1:]]
        ax.plot(range(5),[old[k]['eval_mse'] for k in keys],'o-',label='通常ASMで学習',color='#245B85')
        ax.plot(range(5),[cur[k]['eval_mse'] for k in keys],'s-',label='shifted ASMで学習',color='#A4572F')
        ax.set(xticks=range(5),xticklabels=COUNTS,xlabel='残すタイル数',ylabel='通常ASM再生MSE',ylim=(0,None),title=label)
        ax.grid(alpha=.15);ax.legend(fontsize=11,frameon=False)
    fig.tight_layout();report.figure(s,'final_mse_comparison',fig,y=202,h=423)
    s=report.slide('最終MSEと更新回数','全条件で各タイルの期待選択回数は2,000回。評価は両面全タイル・通常ASM / 通常ASM。')
    rows=[['k','更新回数','位相／ASM*','位相／shifted','振幅／ASM*','振幅／shifted']]
    for k in COUNTS:
        pk='full' if k==16 else f'phase_{k}';ak='full' if k==16 else f'amplitude_{k}'
        rows.append([k,f'{cur[pk]["updates"]:,}',f'{old[pk]["eval_mse"]:.5f}',f'{cur[pk]["eval_mse"]:.5f}',
                     f'{old[ak]["eval_mse"]:.5f}',f'{cur[ak]["eval_mse"]:.5f}'])
    report.table(s,rows,64,221,[80,180,220,226,220,226],56,22)
    report.text(s,'* 2026-11-17実験（独立300波面版）の保存ホログラムとMSEを参照。',64,600,1152,48,21)
    for plane,label in [('phase','位相面'),('amplitude','振幅面')]:
        keys=[('full','16枚（全タイル）')]+[(f'{plane}_{k}',f'{k}枚') for k in (8,4,2,1)]
        reconstruction(report,folder,keys,f'{label}間引き：学習伝播法による再生像の違い',second_folder=folder)
        reconstruction(report,folder,keys,f'{label}間引き：ターゲットとの差分',diff=True,second_folder=folder)
        histogram_holograms(report,folder,keys,f'{label}間引き：shifted ASMで得たホログラム')
        s=report.slide(f'{label}間引き：学習法によるホログラムの変化',
                       '同じ初期状態から学習。上段：振幅（0〜4）、下段：位相（0〜2π）。')
        report.text(s,'振幅面',64,254,130,40,23,True)
        report.text(s,'位相面',64,495,130,40,23,True)
        for col,(k,method,source) in enumerate([(8,'通常ASM',PREVIOUS),(8,'shifted ASM',folder),
                                                (1,'通常ASM',PREVIOUS),(1,'shifted ASM',folder)]):
            x=225+col*245
            report.text(s,f'{k}枚・{method}',x-7,169,225,35,20,True,align='center')
            key=f'{plane}_{k}'
            report.image(s,source/f'{key}_amplitude.npy',f'paired_{source.name}_{key}_amp',x,220,204,hi=4)
            report.image(s,source/f'{key}_phase.npy',f'paired_{source.name}_{key}_phase',x,460,204,cmap='twilight',hi=2*np.pi)
        history_figure(report,folder,[('full','16枚（全て）')]+[(f'{plane}_{k}',f'{k}枚') for k in (8,4,2,1)],f'{label}間引き：shifted ASMの学習・再生履歴',baseline=False)
    s=report.slide('伝播モデルの差と最適化結果の差')
    comparisons=[]
    for plane,label in [('phase','位相面'),('amplitude','振幅面')]:
        better=sum(cur[f'{plane}_{k}']['eval_mse']<old[f'{plane}_{k}']['eval_mse'] for k in (8,4,2,1))
        comparisons.append(f'{label}の4条件中{better}条件で、shifted ASM学習後の通常ASM再生MSEが小さかった。')
    for index,text in enumerate(comparisons):report.text(s,text,64,164+index*90,1152,65,25,True)
    report.text(s,'再生MSEが小さいことは、伝播モデル自体が通常ASMに近いことの証明ではない。\nソフトマスクとタイル化によるモデル差が、学習結果に影響している。',64,379,1152,100,25)
    report.text(s,'1ターゲット・1シードの結果。今回は学習条件を合わせた比較であり、各方式の\n学習率・マスク・反復数の最良条件を探索した比較ではない。',64,535,1152,100,23)
    return report.finish()


def tile_length(folder):
    scaled=read(folder/'config.json').get('mask_policy')=='scaled_quarter'
    report=Report(folder,'tile_scaled' if scaled else 'tile_length')
    summary=read(folder/'summary.json');rows=summary['optimized'];assert len(rows)==8
    reference=summary['asm_target_mse']
    s=report.slide('タイル長ごとの最適化精度','N = 256、T = 1, 2, 4, 8, 16, 32, 64, 128。各条件を初期状態から別々に最適化。')
    for i,text in enumerate(['学習：両区間とも全タイルshifted ASM。2,000更新、毎更新30波面。',
                              '再生：両区間とも通常ASM、全画面、独立した共通300波面。',
                              '初期振幅1、ランダム初期位相（seed 42）。学習波面seed 43、評価seed 44。',
                              'Adam学習率0.05から0へのコサイン減衰。波長633 nm、画素ピッチ10 µm。',
                              'Zh = 30 mm、Z1 = 50 mm、各軸2倍パディング、float32 / complex64。']):
        report.text(s,text,64,200+i*76,1152,55,24,i<2)
    report.text(s,('マスク：T≥4はソフト半幅T/4、T=1・2はハード（端点重み0.5、Nyquist平均あり）。\n通常ASM基準は2026-11-17の全タイル2,000更新・300波面版。' if scaled else
                   '通常ASMの基準は2026-11-17の全タイル2,000更新・300波面版。'),64,601,1152,76,20)
    s=report.slide('タイル長と通常ASM再生MSE','学習モデル自身の再生MSEと、通常ASMで再生したMSEを区別する。')
    fig,ax=plt.subplots(figsize=(12,4.4))
    ax.plot(range(8),[r['eval_mse'] for r in rows],'o-',color='#245B85',label='通常ASM / 通常ASMで再生')
    ax.plot(range(8),[r['training_model_eval_mse'] for r in rows],'s-',color='#A4572F',label='学習に用いたshifted ASMで再生')
    ax.axhline(reference,color='black',ls='--',label='通常ASMで学習・再生（以前の基準）')
    ax.set(xticks=range(8),xticklabels=[r['t'] for r in rows],xlabel='タイル長 T (px)',ylabel='MSE（対数軸）')
    ax.set_yscale('log')
    ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=12)
    fig.tight_layout();report.figure(s,'optimized_mse_vs_t',fig,y=201,h=426)
    s=report.slide('最終再生MSEの数値','全Tで2,000更新。学習用のタイル間引きは行わない。')
    table=[['T','1面のタイル数','局所FFT辺長','通常ASM再生MSE','学習モデル再生MSE']]
    table.extend([[r['t'],f'{(256//r["t"])**2:,}',2*r['t'],f'{r["eval_mse"]:.6f}',f'{r["training_model_eval_mse"]:.6f}'] for r in rows])
    report.table(s,table,64,184,[120,250,230,276,276],49,22)
    report.text(s,f'以前の通常ASM学習・再生の基準 MSE = {reference:.6f}',64,642,1152,33,21,True)
    s=report.slide('タイル長ごとの振幅と再生強度のスケール',
                   f'ターゲットの平均強度は {np.load(PREVIOUS/"target.npy").mean():.3f}、最大強度は1。再生強度の再正規化は行わない。')
    powers=[['T','平均 a²','通常ASM平均I','通常ASM最大I','学習モデル平均I']]
    intensity_stats=[]
    for r in rows:
        t=r['t'];amp=np.load(folder/f'optimized_t{t}_amplitude.npy')
        intensity=np.load(folder/f'optimized_t{t}_intensity.npy')
        own=np.load(folder/f'optimized_t{t}_training_model_intensity.npy')
        powers.append([t,f'{np.mean(amp**2):.3f}',f'{intensity.mean():.3f}',f'{intensity.max():.3f}',f'{own.mean():.3f}'])
        intensity_stats.append(dict(t=t,mean_amplitude_squared=float(np.mean(amp**2)),asm_mean_intensity=float(intensity.mean()),
                                    asm_max_intensity=float(intensity.max()),training_model_mean_intensity=float(own.mean())))
    report.table(s,powers,64,186,[120,258,258,258,258],49,22)
    report.text(s,'画像表示は0〜1にクリップするが、MSE・平均値・最大値は元の強度から計算する。',64,645,1152,36,20)
    (folder/'intensity_statistics.json').write_text(json.dumps(intensity_stats,indent=2)+'\n')
    for group,caption in [([128,64,32,16],'T = 128, 64, 32, 16'),([8,4,2,1],'T = 8, 4, 2, 1')]:
        s=report.slide('通常ASMによる再生像：'+caption,'上段：再生強度（0〜1）。下段：再生強度 − ターゲット（−0.6〜+0.6）。')
        sources=[('ターゲット',PREVIOUS/'target.npy',None),('通常ASM基準',folder/'asm_intensity.npy',PREVIOUS/'full_difference.npy')]
        sources.extend([(f'T = {t}',folder/f'optimized_t{t}_intensity.npy',folder/f'optimized_t{t}_difference.npy') for t in group])
        for i,(label,ip,dp) in enumerate(sources):
            x=70+i*192
            report.text(s,label,x-6,164,180,35,21,True,align='center')
            report.image(s,ip,label+'_intensity',x,216,164)
            if dp:report.image(s,dp,label+'_difference',x,448,164,cmap='coolwarm',lo=-.6,hi=.6)
            if i>=2:
                r=next(r for r in rows if r['t']==group[i-2])
                report.text(s,f'MSE {r["eval_mse"]:.5f}',x-6,386,180,33,18,align='center')
        report.text(s,'青：不足\n赤：過大',64,480,180,70,20)
    s=report.slide('小さいT：学習モデルと通常ASMでの再生の違い',
                   '同じ最適化済みホログラム・同じ独立300波面。どちらも強度表示0〜1。')
    report.image(s,PREVIOUS/'target.npy','model_gap_target',70,213,164)
    report.text(s,'ターゲット',64,166,180,33,21,True,align='center')
    report.text(s,'学習モデルで再生',64,392,190,38,20,True)
    report.text(s,'通常ASMで再生',64,621,190,38,20,True)
    for i,t in enumerate([1,2,4,8]):
        x=285+i*232
        report.text(s,f'T = {t}',x-6,166,190,35,22,True,align='center')
        report.image(s,folder/f'optimized_t{t}_training_model_intensity.npy',f'model_gap_t{t}_own',x,213,178)
        report.image(s,folder/f'optimized_t{t}_intensity.npy',f'model_gap_t{t}_asm',x,453,178)
        r=next(r for r in rows if r['t']==t)
        report.text(s,f'MSE {r["training_model_eval_mse"]:.5f}',x-6,395,190,33,18,align='center')
        report.text(s,f'MSE {r["eval_mse"]:.5f}',x-6,635,190,33,18,align='center')
    for group in ([1,2,4,8],[16,32,64,128]):
        keys=[(f'optimized_t{t}',f'T = {t}') for t in group]
        histogram_holograms(report,folder,keys,'タイル長ごとに得られた振幅・位相')
    s=report.slide('各Tにおける学習・通常ASM再生の履歴','横軸はAdam更新回数。全条件で同じ2,000更新・同じ学習率の進捗。')
    fig,axs=plt.subplots(1,2,figsize=(13,4.5))
    colors=plt.get_cmap('tab10')
    for i,row in enumerate(rows):
        with (folder/f't{row["t"]}_history.csv').open() as f:history=list(csv.DictReader(f))
        for ax,metric in zip(axs,('training_mse_window_mean','eval_mse')):
            selected=[h for h in history if h[metric] and int(h['updates'])>0]
            ax.plot([int(h['updates']) for h in selected],[float(h[metric]) for h in selected],label=f'T={row["t"]}',color=colors(i),lw=1.5)
            ax.set(xlabel='Adam更新回数',ylabel='MSE（対数軸）',xlim=(0,2000));ax.grid(alpha=.15)
    for ax in axs:ax.set_yscale('log')
    axs[0].set_title('学習MSE');axs[1].set_title('通常ASM再生MSE（300波面）');axs[1].legend(ncol=2,fontsize=10,frameon=False)
    fig.tight_layout();report.figure(s,'history_vs_t',fig,y=204,h=423)
    s=report.slide('小さいタイルの結果を解釈するときの注意')
    report.text(s,('T≥4はソフトマスク半幅T/4、T=1・2はハードマスクに変更した。' if scaled else
                   '全条件で、従来と同じソフトマスク半幅16を使用した。Tだけを変えた比較。'),64,162,1152,75,26,True)
    report.text(s,('ソフト幅が局所FFT半周期Tを超える問題を取り除いた。ゼロシフトDCの重みは1。\nただし、小さいFFTの周波数分解能や、タイル伝播そのもののモデル差は残る。' if scaled else
                   '局所FFTの半周期はT。T < 16ではソフトマスクの半幅がこの半周期を超え、\nゼロシフトのDC成分も減衰する。これはFFTの丸め誤差とは異なるモデル差。'),64,283,1152,105,25)
    best=min(rows,key=lambda r:r['eval_mse'])
    report.text(s,f'今回の通常ASM再生MSEが最小だったのは T = {best["t"]}（MSE {best["eval_mse"]:.6f}）。',64,432,1152,70,26,True)
    report.text(s,'学習モデル上で像が合っても、通常ASM再生にそのまま一致するとは限らない。\n1ターゲット・1初期シード・2,000更新での結果であり、各Tの最良到達精度とは限らない。',64,544,1152,105,23)
    if scaled:
        original=read(folder.parent/'summary.json')['optimized'];old={r['t']:r for r in original}
        s=report.slide('前回の固定半幅16との比較','前回の結果は参照値。今回も初期状態・学習波面・更新数・学習率を揃えて新規実行。')
        fig,ax=plt.subplots(figsize=(12,4.3))
        ax.plot(range(8),[old[r['t']]['eval_mse'] for r in rows],'o-',label='以前：ソフト半幅16固定',color='#A4572F')
        ax.plot(range(8),[r['eval_mse'] for r in rows],'s-',label='今回：半幅T/4、T=1・2はハード',color='#245B85')
        ax.axhline(reference,color='black',ls='--',label='通常ASMで学習・再生（以前の基準）')
        ax.set(xticks=range(8),xticklabels=[r['t'] for r in rows],xlabel='T (px)',ylabel='通常ASM再生MSE（対数軸）')
        ax.set_yscale('log');ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=12)
        fig.tight_layout();report.figure(s,'old_new_mask_comparison',fig,y=195,h=432)
        s=report.slide('固定半幅16から変更したときの数値','いずれも通常ASM / 通常ASM・独立300波面で再生。小さい値ほどターゲットに近い。')
        table=[['T','今回のマスク','前回MSE','今回MSE','今回 / 前回']]
        for r in rows:
            t=r['t'];table.append([t,'hard' if t<=2 else f'soft 半幅{t/4:g}',f'{old[t]["eval_mse"]:.6f}',
                                  f'{r["eval_mse"]:.6f}',f'{r["eval_mse"]/old[t]["eval_mse"]:.3f}'])
        report.table(s,table,64,185,[100,280,260,260,252],49,21)
        count=sum(r['eval_mse']<old[r['t']]['eval_mse'] for r in rows)
        report.text(s,f'今回のMSEが小さくなったのは8条件中{count}条件。幅の変更だけで全Tが同じ精度になる保証はない。',64,642,1152,38,20)
    return report.finish()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('kind',choices=('joint','shifted','tile_length'));p.add_argument('folder',type=Path)
    args=p.parse_args();result=globals()[args.kind](args.folder)
    print(json.dumps({'slides':len(result['slides']),'manifest':str(args.folder/'slide_manifest.json')}))
