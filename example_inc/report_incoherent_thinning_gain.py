"""Evidence-based slides for hologram thinning power/intensity correction."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from example_inc.summarize_hologram_sampling_study import Report,read

MIT='https://ocw.mit.edu/courses/2-71-optics-spring-2009/bebe78c6a2ae2603a0d1a3ea85e0b4ca_MIT2_71S09_lec22.pdf'
IPW='https://www150.statcan.gc.ca/n1/pub/12-001-x/2022001/article/00009/01-eng.htm'
LABELS={'inverse_p':'16/k倍','plane_power':'選択面の実光量を補正','screen_mean_oracle':'平均スクリーン光量合わせ*',
        'pair_corrected':'自己項・干渉項を別々に補正','mse_scalar_oracle':'マスク平均MSE最小倍率*'}
COLORS={'inverse_p':'#245B85','plane_power':'#A4572F','screen_mean_oracle':'#8F4572',
        'pair_corrected':'#267760','mse_scalar_oracle':'#505050'}


def formula(r,s,name,latex,y,height=82):
    fig=plt.figure(figsize=(12,1.1));fig.text(.5,.5,'$'+latex+'$',ha='center',va='center',fontsize=29,color='black')
    r.figure(s,name,fig,x=64,y=y,w=1152,h=height)


def run(folder):
    data=read(folder/'summary.json');r=Report(folder,'power_correction')
    stats=data['statistics'];conv=data['convergence']
    def row(plane,k,method,case='optimized_full'):
        return next(x for x in stats if x['case']==case and x['plane']==plane and x['k']==k and x['method']==method)
    s=r.slide('ホログラム面の間引きと光量補正','全ホログラム再生を目的に、振幅面・位相面を間引いたときの補正を分けて考える。')
    for i,text in enumerate(['光量を揃えることと、全タイル時の再生画像を推定することは、保証する内容が違う。',
                             '理論：各タイルの自己項と、異なるタイル間の干渉項を分けて期待値を計算。',
                             '検証：同じホログラムを固定し、通常ASM / 通常ASMで伝播。',
                             '16タイルからk枚を残す全組合せを列挙。最適化条件の違いを混ぜずに補正だけを調べる。']):
        r.text(s,text,64,205+i*96,1152,70,25,i==0)
    r.text(s,'この資料は補正の理論と固定ホログラムでの検証。新たな最適化品質の比較ではない。',64,633,1152,42,20)
    s=r.slide('どこで、何を一定にするか')
    r.table(s,[['目的','強度の倍率','保証する範囲'],
               ['一定の入射照度で実際に遮光','1','光量の減少をそのまま含む'],
               ['選択面を通る期待光量を揃える','16/k','マスク平均で同じ面の光量が一致'],
               ['各マスクで選択面の光量を揃える','P全体 / P選択','そのマスクでの面上の光量が一致'],
               ['全タイルの再生画像を推定','一般に単一倍率では不足','画素ごとの自己項・干渉項が対象']],64,185,[420,280,452],79,22)
    r.text(s,'Pは、その面での波面平均の光量。強度をg倍すると、選択した波面は√g倍になる。',64,606,1152,48,22)
    s=r.slide('タイル別の寄与と干渉項',notes='光学的な相関と強度加算の背景：'+MIT+'。以下のタイル抽出に関する式は、この実装の線形性から独自に導出。')
    r.text(s,'bℓ,m：着目面のタイルℓからスクリーンへ到達する複素波面。先に波面を足してから強度を計算。',64,135,1152,60,23)
    formula(r,s,'full_intensity',r'I=\left\langle\left|\sum_{\ell=1}^{Q}b_{\ell,m}\right|^2\right\rangle_m=D+C',218)
    formula(r,s,'self_cross',r'D=\sum_\ell\langle|b_{\ell,m}|^2\rangle_m,\quad C=\sum_{\ell\ne r}\langle b_{\ell,m}b_{r,m}^{*}\rangle_m',338)
    r.text(s,'Dはタイル別の強度の和。Cはタイル間の干渉による寄与で、画素ごとに正負を取り得る。',64,470,1152,67,25)
    r.text(s,'mでの平均は、有限の同じ波面集合でも定義できる。無限波面の期待値とは区別する。',64,586,1152,68,23)
    s=r.slide('1タイルと2タイルでは選択確率が違う')
    r.text(s,'Q枚からk枚を一様・非復元抽出する。pは1枚の選択確率、qは異なる2枚の同時選択確率。',64,137,1152,70,23)
    formula(r,s,'probabilities',r'p=\frac{k}{Q},\qquad q=\frac{k(k-1)}{Q(Q-1)}',225)
    formula(r,s,'expected_intensity',r'\mathbb{E}_{S}[I_S]=pD+qC',351)
    formula(r,s,'inverse_p_expectation',r'\mathbb{E}_{S}\!\left[\frac{I_S}{p}\right]=D+\frac{k-1}{Q-1}C',471)
    r.text(s,'16/k倍で自己項Dは戻るが、干渉項Cの係数は1に戻らない。波面を固定しても成り立つ式。',64,603,1152,64,24,True)
    s=r.slide('振幅面：16/k倍が成立する条件')
    r.text(s,'光源の画素位相が独立・一様で、異なる入力タイルが統計的に独立なら、',64,159,1152,66,26)
    formula(r,s,'amplitude_incoherent',r'\mathbb{E}_{w}[b_i b_j^{*}]=0\ (i\ne j),\qquad C_{\infty}=0',259)
    formula(r,s,'amplitude_unbiased',r'\mathbb{E}_{S,w}\!\left[\frac{Q}{k}I_S\right]=I_{\mathrm{full},\infty}',391)
    r.text(s,'振幅面の16/k倍は、無限波面の平均強度に対して理論上不偏。',64,516,1152,63,27,True)
    r.text(s,'同じ有限30波面に対して厳密に同じ像になるという意味ではない。\nまた、強度の不偏性だけでは、間引き学習のMSEや勾配の目的まで一致しない。',64,595,1152,86,22)
    s=r.slide('位相面：伝播後の相関が残る')
    formula(r,s,'phase_covariance',r'\Gamma_{\phi}=P_h\,\mathrm{diag}(a^2)\,P_h^{\dagger}',163)
    r.text(s,'入力面で無相関でも、伝播後の位相面は一般に無相関とは限らない。\n非一様な振幅や有限開口・切り出しがあると、異なる位相タイル間に相関が残り得る。',64,277,1152,92,25)
    r.table(s,[['残すk',8,4,2,1],['16/k補正後のCの係数','7/15','3/15','1/15','0']],64,421,[440,178,178,178,178],61,24)
    r.text(s,'1枚ではタイル間の干渉情報が観測されない。一般の全タイル像を単一の明るさ倍率で戻せない。',64,587,1152,78,25,True)
    s=r.slide('検証条件と全組合せの数','固定した2種類のホログラムで、補正と伝播の関係だけを調べる。')
    r.text(s,'N=256、T=64。Zh=30 mm、Z1=50 mm、633 nm、画素ピッチ10 µm。\n通常ASM / 通常ASM、各軸2倍パディング、float32 / complex64。',64,196,1152,90,24)
    r.text(s,'初期状態：振幅1・ランダム位相seed42。最適化済み：11/17の通常ASM・全タイル条件。\n共通seed44の波面列を30・300・3,000波面で評価。マスクは各波面集合内で共通。',64,315,1152,95,23)
    r.table(s,[['残すk',16,8,4,2,1],['全マスク数',1,12870,1820,120,16]],64,459,[352,160,160,160,160,160],54,23)
    r.text(s,'各タイルの波面を通常ASMで計算し、相関行列から全マスクの強度を厳密に合成する。\nマスク抽出のモンテカルロ誤差はない。波面数3,000は有限であり、光源平均の誤差は残る。',64,594,1152,81,21)
    s=r.slide('有限波面数とタイル間の干渉項','縦軸は ||C|| / ||I全体||。振幅面の干渉項は光源平均で消えるが、有限波面では残る。')
    fig,axs=plt.subplots(1,2,figsize=(13,4.3))
    for ax,case,label in zip(axs,['uniform','optimized_full'],['振幅1・初期ランダム位相','以前の全タイル最適化ホログラム']):
        for plane,color,name in [('amplitude','#245B85','振幅面'),('phase','#A4572F','位相面')]:
            selected=[v for v in conv if v['case']==case and v['plane']==plane and v['k']==1]
            ax.plot(range(3),[v['cross_relative_l2'] for v in selected],'o-',label=name,color=color)
        ax.set(xticks=range(3),xticklabels=[30,300,3000],xlabel='波面数 M',ylabel='相対的な干渉項の大きさ',title=label)
        ax.set_yscale('log');ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=12)
    fig.tight_layout();r.figure(s,'coherence_vs_wavefronts',fig,y=206,h=419)
    r.text(s,'3,000波面の値は無限波面の値そのものではない。理論と有限標本での検証を区別する。',64,645,1152,34,20)
    s=r.slide('補正した平均像は、全タイル像に戻るか','最適化済みホログラム、3,000波面。縦軸は「全マスクで平均した補正像」の全タイル像に対するNMSE。')
    fig,axs=plt.subplots(1,2,figsize=(13,4.4))
    for ax,plane,label in zip(axs,['amplitude','phase'],['振幅面を間引く','位相面を間引く']):
        for method in ['inverse_p','plane_power','screen_mean_oracle','pair_corrected']:
            ks=[8,4,2] if method=='pair_corrected' else [8,4,2,1]
            vals=[row(plane,k,method)['mean_image_nmse_vs_full'] for k in ks]
            ax.plot(range(len(ks)),vals,'o-',label=LABELS[method],color=COLORS[method])
        ax.set(xticks=range(4),xticklabels=[8,4,2,1],xlabel='残すタイル数 k',ylabel='平均像のNMSE',title=label)
        ax.set_yscale('log');ax.grid(alpha=.15)
    axs[0].legend(fontsize=9,frameon=False);fig.tight_layout();r.figure(s,'gain_bias_comparison',fig,y=210,h=419)
    r.text(s,'* 全タイル参照像を使う診断用の倍率。自己項・干渉項の別補正は、k=1では定義できない。',64,646,1152,35,19)
    full=np.load(folder/'optimized_full_amplitude_m3000_full.npy')
    for plane,label in [('amplitude','振幅面'),('phase','位相面')]:
        s=r.slide(label+'：16/k倍した平均再生像','全組合せの平均像。差分は平均補正像 − 同じホログラムの全タイル像（±0.15）。')
        r.image(s,full,'full_reference_'+plane,70,213,164);r.text(s,'全タイル参照',64,166,180,33,21,True,align='center')
        r.text(s,'青：不足\n赤：過大',64,488,180,70,20)
        for i,k in enumerate([8,4,2,1]):
            x=285+i*232;image=np.load(folder/f'optimized_full_{plane}_k{k}_inverse_p_mean.npy')
            r.text(s,f'{k}枚・{16/k:g}倍',x-7,166,190,35,22,True,align='center')
            r.image(s,image,f'{plane}_{k}_mean',x,213,178)
            r.text(s,f'NMSE {row(plane,k,"inverse_p")["mean_image_nmse_vs_full"]:.6f}',x-7,395,190,35,17,align='center')
            r.image(s,image-full,f'{plane}_{k}_diff',x,453,178,cmap='coolwarm',lo=-.15,hi=.15)
    s=r.slide('平均光量を合わせても、画像のずれは残る','位相面1枚、最適化済みホログラム。いずれも全16マスクで平均した像。')
    r.table(s,[['補正','面上の光量比','スクリーン平均比','平均像のNMSE'],
               *[[LABELS[m],f'{row("phase",1,m)["plane_power_ratio"]:.4f}',
                  f'{row("phase",1,m)["mean_intensity_ratio"]:.4f}',
                  f'{row("phase",1,m)["mean_image_nmse_vs_full"]:.6f}']
                 for m in ['inverse_p','plane_power','screen_mean_oracle']]],64,209,[480,210,230,232],76,21)
    r.text(s,'選択面の光量を各回で厳密に揃える方法も、画像平均の不偏性は保証しない。',64,555,1152,62,25,True)
    r.text(s,'参照像を使ってスクリーンの平均光量比を1にしても、画素ごとの干渉項の差は残る。',64,631,1152,49,21)
    s=r.slide('干渉項も補正する不偏推定',notes='逆確率重み付けの背景：'+IPW+'。二次形式の各対への適用は本資料で導出。')
    formula(r,s,'ht_intensity',r'\widehat I=\frac{D_S}{p}+\frac{I_S-D_S}{q},\qquad k\geq2',170)
    r.text(s,'選択された各タイルの強度和D_Sを別に計算し、自己項と干渉項に異なる重みを使う。',64,293,1152,68,25)
    r.text(s,'全マスクの平均は、同じ有限波面集合の全タイル像に一致する。\nただし、推定像は負になる場合があり、分散も大きくなり得る。物理的な強度倍率とは異なる。',64,394,1152,100,24)
    r.text(s,'k=1ではq=0。単一の1枚マスクから干渉項は推定できない。\n独立な2つのマスク波面の相互積など、別の情報を取得する方法が必要。',64,548,1152,100,24,True)
    s=r.slide('強度が不偏でも、学習するMSEは同じとは限らない')
    formula(r,s,'bias_variance_loss',r'\mathbb{E}\!\left[\|\widehat I-T\|^2\right]=\|\mathbb{E}[\widehat I]-T\|^2+\mathbb{E}\!\left[\|\widehat I-\mathbb{E}\widehat I\|^2\right]',166,110)
    r.text(s,'右の第2項は、マスクの違いによる画像のばらつき。\n間引いた像ごとにMSEを計算すると、このばらつきも小さくするように学習される。',64,322,1152,100,26)
    r.text(s,'「それぞれの1枚だけでもターゲット像を作る」方向に圧力がかかる理由になる。\n更新回数を増やしても、全タイル像のMSEと異なる目的関数であることは変わらない。',64,466,1152,105,25,True)
    r.text(s,'波面数30による強度変動はさらに加わる。1つのマスクを全波面で共有すると、マスク変動は波面平均だけでは消えない。',64,622,1152,61,20)
    s=r.slide('実測したマスク変動のペナルティ','最適化済みホログラム、3,000波面、16/k倍。全組合せにおけるターゲットMSEの分解。')
    fig,axs=plt.subplots(1,2,figsize=(13,4.3))
    for ax,plane,label in zip(axs,['amplitude','phase'],['振幅面','位相面']):
        v=[row(plane,k,'inverse_p') for k in [8,4,2,1]]
        mean_error=[max(0,x['expected_sample_mse_vs_target']-x['mask_variance_mean']) for x in v]
        variance=[x['mask_variance_mean'] for x in v]
        ax.bar(range(4),mean_error,label='平均像のターゲットMSE',color='#245B85')
        ax.bar(range(4),variance,bottom=mean_error,label='マスクによる画像変動',color='#A4572F')
        ax.set(xticks=range(4),xticklabels=[8,4,2,1],xlabel='残すタイル数 k',ylabel='期待MSE',title=label)
    axs[0].legend(fontsize=10,frameon=False);fig.tight_layout();r.figure(s,'loss_penalty',fig,y=209,h=424)
    r.text(s,'これはマスクのばらつきの検証。30波面での実際の学習損失の全変動を測ったものではない。',64,646,1152,35,20)
    s=r.slide('MSEだけで倍率を選ぶと、暗くする方が有利な場合がある','位相面1枚、同じ固定ホログラムでの診断。全タイル像に対するマスク平均MSEを最小化した倍率と比較。')
    r.table(s,[['倍率の選び方','強度倍率','平均光量比','マスク平均MSE'],
               *[[LABELS[m],f'{row("phase",1,m)["intensity_gain_mean"]:.3f}',
                  f'{row("phase",1,m)["mean_intensity_ratio"]:.3f}',
                  f'{row("phase",1,m)["expected_sample_mse_vs_full"]:.5f}'] for m in ['inverse_p','mse_scalar_oracle']]],64,239,[520,180,210,242],86,23)
    r.text(s,'暗くすると画像変動も小さくなるため、MSEは下がっても、平均光量と平均像は基準から離れ得る。',64,548,1152,82,25,True)
    r.text(s,'* 全タイル参照像を使う診断用の係数。実用の補正係数として採用する提案ではない。',64,640,1152,38,20)
    s=r.slide('今回の研究での扱い方')
    for i,text in enumerate(['光量の条件は先に固定する。選択面の期待光量を揃える基準には16/k倍が妥当。',
                             '振幅面：独立な入射画素位相の仮定では、16/k倍が平均強度に対して不偏になる。',
                             '位相面：16/k倍を全タイル像の不偏近似とは呼ばない。干渉項の欠落を別に扱う。',
                             '各マスクの実光量で割る方法は別の条件。学習に使う場合は、倍率の振幅依存も勾配に含める。']):
        r.text(s,text,64,174+i*108,1152,85,25,i in (0,2))
    s=r.slide('全ホログラムで像を作る目的を保つ選択肢')
    r.text(s,'選択肢1：順伝播では全ホログラムを使い、勾配を計算・更新するタイルを選ぶ。',64,165,1152,86,27,True)
    r.text(s,'光量や干渉を変えずに、全光学系の損失を使える。\n順伝播の計算削減は限られるが、光量補正の問題を導入せずに更新対象を間引ける。',64,282,1152,98,25)
    r.text(s,'選択肢2：波面の伝播自体を間引くなら、干渉項と推定量の分散まで設計する。',64,433,1152,80,26,True)
    r.text(s,'不偏な強度推定量に通常のMSEを掛けるだけでは、全像MSEの不偏勾配にはならない。\n独立な推定を使う損失や、マスクを独立に分ける方法は、次の設計・検証事項になる。',64,550,1152,103,23)
    s=r.slide('結論と検証の範囲')
    r.text(s,'「光量を揃える係数」と「全タイル像を推定する係数」を区別する。',64,160,1152,75,29,True)
    r.text(s,'期待光量の基準は16/k倍。位相面では、光量だけ揃えても干渉項の重みが変わる。\n振幅面でも、マスクごとのMSEには画像変動を抑える項が加わる。',64,289,1152,104,26)
    r.text(s,'検証：2種類の固定ホログラム・通常ASM・1波面シード・最大3,000波面。\n各kの全マスクを列挙し、選択平均の理論式と数値の一致を確認した。',64,443,1152,95,24)
    r.text(s,'これは補正を変えて再最適化した比較ではない。\n新しい補正法で再構成精度が向上するかは、別途確認が必要。',64,594,1152,80,22)
    manifest=r.finish();manifest['output_title']='2026-11-24_インコヒーレント光_ホログラム間引きの光量補正'
    (folder/'slide_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps(dict(slides=len(r.slides),manifest=str(folder/'slide_manifest.json'))))


if __name__=='__main__':run(Path(sys.argv[1]))
