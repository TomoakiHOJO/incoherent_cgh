"""Evidence report for the stripe mechanism probes, no production mutations."""
from pathlib import Path
import csv
import hashlib
import json
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/stripe_mechanism_20261029'
PARENT=ROOT/'outputs/spectral_regularization_inverse_20261029'
font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc');font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':11,'axes.unicode_minus':False})
probe=json.loads((OUT/'probes.json').read_text());grad=json.loads((OUT/'gradient_probe.json').read_text())
dc=json.loads((OUT/'initialization_spectra.json').read_text())
cases=[('zero',42),('zero',43),('random',42)];records=[]
fig,axes=plt.subplots(2,3,figsize=(13.5,8.8),layout='constrained')
for col,(init,seed) in enumerate(cases):
    old=PARENT/f'{init}_seed{seed}_lambda0';new=OUT/f'train_endpoint_average_{init}_seed{seed}'
    b=json.loads((old/'evaluation.json').read_text());r=json.loads((new/'evaluation.json').read_text())
    with (old/'patch_history.csv').open() as f:origins1=[(v['patch_top'],v['patch_left']) for v in csv.DictReader(f)]
    with (new/'patch_history.csv').open() as f:origins2=[(v['patch_top'],v['patch_left']) for v in csv.DictReader(f)]
    assert origins1==origins2 and len(origins1)==2000
    conf=json.loads((new/'run_config.json').read_text())
    conf['experimental_nyquist_endpoint_average']=True;conf['no_regularization']=True
    (new/'run_config.json').write_text(json.dumps(conf,indent=2))
    for row,(p,label,m) in enumerate(((old,'従来の端点処理',b['primary_full']),(new,'正負の端点を平均',r['primary_full']))):
        im=axes[row,col].imshow(np.load(p/'full_asm_intensity.npy'),cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        axes[row,col].axis('off');axes[row,col].set_title(f"{init}・seed{seed}：{label}\nFull ASM MSE={m['mse']:.6f}・横縞={100*m['horizontal_nyquist_mse']/b['primary_full']['horizontal_nyquist_mse']:.1f}%")
    records.append(dict(initial_phase=init,seed=seed,original=b,nyquist_average=r,
        mse_ratio=r['primary_full']['mse']/b['primary_full']['mse'],horizontal_ratio=r['primary_full']['horizontal_nyquist_mse']/b['primary_full']['horizontal_nyquist_mse']))
fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.4,fraction=.03,label='共通強度スケール0〜1：ゲイン調整なし')
fig.suptitle('原因確認の介入：罰則なし・対称soft δ8・同じ2000パッチ\n変更は局所FFTのナイキスト行・列の端点重みのみ',fontsize=15)
for ext in ('png','pdf'):fig.savefig(OUT/f'unpenalized_endpoint_test.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)

fig,axes=plt.subplots(2,3,figsize=(13.5,8.4),layout='constrained')
full=np.load(OUT/'full_interference_whole.npy');tiled=np.load(OUT/'tiled_interference_whole.npy');cross=np.load(OUT/'full_interference_cross.npy')
for col,(image,title) in enumerate(((full,'同じSLM：Full ASMの強度'),(tiled,'同じSLM：従来tiledの強度'),(cross,'Full ASMの干渉項\n2 Re(E残り E高周波*)'))):
    for row,shown in enumerate((image,image[64:160,64:160])):
        if col<2:im=axes[row,col].imshow(shown,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        else:imc=axes[row,col].imshow(shown,cmap='RdBu_r',vmin=-.2,vmax=.2,interpolation='nearest')
        axes[row,col].axis('off');axes[row,col].set_title(title if row==0 else '同一箇所を拡大')
fig.colorbar(im,ax=axes[:,:2],orientation='horizontal',shrink=.4,fraction=.03,label='強度0〜1')
fig.colorbar(imc,ax=axes[:,2],orientation='horizontal',shrink=.8,fraction=.03,label='干渉による強度の増減')
fig.suptitle('元のλ=0 SLMを分解：問題帯域と残りの電場を別々に伝播し、干渉項を抽出',fontsize=14)
for ext in ('png','pdf'):fig.savefig(OUT/f'interference_mechanism.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)

# A field alternating by rows: no training, no target, no regularization.
fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout='constrained')
fields={k:np.load(OUT/f'alternating_rows_{k}_field.npy') for k in ('full','original','averaged')}
for ax,k,label in zip(axes,('full','original','averaged'),('Full ASM','従来のtiled','端点を平均したtiled')):
    i=abs(fields[k])**2;im=ax.imshow(i,cmap='gray',vmin=0,vmax=1.8,interpolation='nearest');ax.axis('off');ax.set_title(label)
fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.4,fraction=.04,label='共通強度スケール')
fig.suptitle('学習なしの確認：入力 E[r,c] = (−1)^r\nFull ASMでは上下対称、従来tiledでは上下非対称',fontsize=14)
for ext in ('png','pdf'):fig.savefig(OUT/f'nyquist_plane_wave.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)

# Exact spectral product pairs behind the selected intensity Fourier peak.
pair_records={}
for name in ('baseline_full_field','baseline_tiled_field'):
    e=np.load(OUT/f'{name}.npy').astype(np.complex128);f=np.fft.fft2(e)/e.size;q=(128,14)
    terms=np.roll(f,(-q[0],-q[1]),(0,1))*f.conj();coefficient=np.fft.fft2(abs(e)**2)[q]/e.size
    np.testing.assert_allclose(terms.sum(),coefficient,rtol=1e-10)
    pairs=[]
    for y,x in [(0,0),(128,242)]:
        v=terms[y,x];pairs.append(dict(first_bin=[y,x],second_bin=[(y+128)%256,(x+14)%256],
            real=float(v.real),imag=float(v.imag),projection_fraction=float((v*coefficient.conjugate()).real/abs(coefficient)**2)))
    pair_records[name]=dict(coefficient_magnitude=float(abs(coefficient)),dc_pair_terms=pairs,
        dc_pair_projection_fraction=sum(x['projection_fraction'] for x in pairs))
(OUT/'dc_interference_pairs.json').write_text(json.dumps(pair_records,indent=2))
hashes=json.loads((OUT/'provenance.json').read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
summary=dict(probes=probe,gradient_probe=grad,dc_and_initialization=dc,unpenalized_training=records,
    paired_patch_origins_identical=True,production_sources_unchanged=True)
(OUT/'results.json').write_text(json.dumps(summary,indent=2))
lines=['# 横縞の発生機構：罰則を用いない原因調査','',
    '## 結論','',
    '今回の強い横縞は、問題帯域の電場と大きなDC電場との干渉で生まれている。その干渉をtiledモデルとFull ASMが異なる振幅・位相で計算する。差の具体的要因の一つとして、局所FFTのナイキスト端点を負周波数だけで評価することで生じる方向非対称性を確認した。端点処理だけを対称にして罰則なしで再学習すると、Full ASMの横縞とMSEが改善した。ただし残りのモデル差まで解決したとは主張しない。','',
    '## 1. 強度の横縞を作る成分を分解','',
    '元のλ=0 SLMを、入力スペクトルの |行bin|≥126, |列bin|≤24 の部分 U高周波 と、その補集合 U残り に分解。それぞれを同じ線形伝播へ通す。I = |E残り|² + |E高周波|² + 2Re(E残り E高周波*) は浮動小数点誤差内で元の画像を再構成する。U残りには帯域外の高周波も含むため、すべてを低周波と呼ぶことはしない。','',
    '強度FFTの(-128,14)では、Full ASMの全係数の絶対値は0.01757268、干渉項は0.01809950、|E高周波|²単独は約0.00000104。高周波の光自体の強度ではなく、他成分との干渉が支配的。同じ位置のtiledの全係数絶対値は0.00107079。','',
    'さらに出力電場のFFTを使い、強度FFTが Σ F[p+q]conj(F[p]) になる恒等式を検証。(-128,14)を作る寄与では、DCとNyquist付近の電場を組み合わせた2項が、全係数方向への射影で約102.36%を占め、残りが少し打ち消す。これは符号付き・複素係数の寄与であり、エネルギー割合ではない。','',
    '![干渉項](interference_mechanism.png)','',
    '## 2. コード内の具体的な差','',
    'shifted_asm_frequency_gridは128点FFTの周波数に -64/(128 pitch) を含め、同じ離散波形を表す +64/(128 pitch) は含めない。torch.fft.fftfreqの標準規約であり、関数自体の不具合ではない。偶数点Nyquistでは exp(+iπr)=exp(-iπr)=(-1)^r。','',
    '一方、shifted_asm_bandlimit_maskの g行 = shift行 − z f行/fz は、シフトが0でない場合に正負Nyquistで異なる。pitch10 µm、z3 cm、λ633 nm、64画素シフト・列周波数0では、マスクは負Nyquistで0、正Nyquistで1だった。この二つの離散波形が同じなのに、移動方向を区別するマスクは一方しか採用しない。','',
    '検証用処理ではナイキスト行のみ正負端点の平均、列も同様、交点は4通りの平均とする。その他のFFT点はビット単位で変更しない。整数画素のshiftなので端点での伝達位相exp(i2πshift f)は正負で同じであり、maskの平均として実装できる。元のsoftの形、δ、伝達位相、入力タイル、加算処理は維持する。','',
    '## 3. 学習を使わない検査','',
    '反転共変性を検査：P(flip(U)) と flip(P(U)) の複素電場相対誤差を比較。入力が行方向の交互符号 (-1)^r の場合、Full ASMは1.41e-7、従来tiledは0.9935、端点平均tiledは1.56e-7。列方向の交互符号でも同様。単純な位相SLM入力で生じ、目標画像・パッチ抽選・学習を必要としない。','',
    'ただし交互符号入力に対するFull ASMとの電場相対誤差は、従来0.6276から端点平均0.3820までの改善であり、反転対称性を回復してもFull ASMへ完全一致はしない。元の学習SLMでも0.1123から0.08395へ改善。残余の有限FFT・bandlimit近似は残る。','',
    '![単純入力](nyquist_plane_wave.png)','',
    '## 4. 罰則なしの再学習','',
    'N256、tile64、局所FFT128、Full FFT512、対称softδ8、2000反復、固定LR0.02。全比較で同じパッチ列、初期位相、共通振幅の学習方式、元のlossを使用。評価時のゲイン調整なし。変更は局所FFTナイキスト行・列の端点の扱いだけ。','',
    '|初期位相・seed|元のFull ASM MSE|端点平均でのMSE|横縞帯域の減少|','|---|---:|---:|---:|']
for r in records:
    lines.append(f"|{r['initial_phase']}・{r['seed']}|{r['original']['primary_full']['mse']:.8f}|{r['nyquist_average']['primary_full']['mse']:.8f}|{100*(1-r['horizontal_ratio']):.2f}%|")
lines+=['','![罰則なしの介入](unpenalized_endpoint_test.png)','',
    '## 5. zero / randomと横縞 / 縦縞の違い','',
    '元のzero seed42のFull ASM出力電場は、平均電場のパワー |mean(E)|² / mean(|E|²) が75.816%。randomは0.0009949%。ここでいうDCは複素電場のDCで、どちらの強度画像にもある平均明るさとは別の量。zeroでは強いコヒーレントな背景電場が、少量の高周波電場との干渉を強く見せる。','',
    '入力SLMの問題帯域のパワー割合はzeroで行側1.137%、列側0.1751%（約6.49倍）。randomでは行側0.3007%、列側0.3715%。ナイキスト処理の問題自体は両軸にあり、横方向だけのバグではない。今回のSLMに行方向の高周波が多くなったことが、横縞の優勢に対応する。なぜこの目標・初期値・パッチ列でその方向を選んだかまでは未同定。','',
    'softδは |g|=64pitch 付近を滑らかにするが、今回問題にした ±Nyquist の同一性と端点評価は別の境界。実測した0/1の端点はsoft遷移から離れている。このためsoftのδや外側の裾だけを変更しても、この非対称性は解消しない。','',
    '## 6. 断定しない点・前回の仮説の扱い','',
    '最終SLMで、対象帯域パワーを増やす方向の勾配を比較した。Full損失の方向微分は+0.0001751、512パッチを確率補正して平均したものは+0.0002064±0.0000610（標準誤差）。この一点では両者とも対象帯域を減らす方向で、逆方向の勾配は確認しなかった。従って「最終段階でpatch lossがこの帯域を増やす方向に引っ張っている」とは言えない。最適化経路全体での帯域成長と、局所勾配の符号は区別する。','',
    '再学習による改善と学習に依存しない反転不一致から、ナイキスト処理は今回の横縞を強める要因の一つと判断する。しかし+13/+14という具体的な列位置、全残余誤差、別画像や距離における一般性まで説明したわけではない。端点平均は対称性を回復する実験上の候補であり、既存論文がこの処理を指示していると主張しない。','',
    '元のoptics/examplesとSLMのSHA256不変。既存コードは変更せず、診断プロセス内で関数を差し替えて別フォルダへ保存した。','',
    '参照： [PyTorch fftfreqのNyquist規約](https://docs.pytorch.org/docs/2.14/generated/torch.fft.fftfreq.html)、[SciPy resampleの偶数点端点の注意](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample.html)。後者は別の処理であり、本ASM修正の正当性を直接示す文献ではない。']
(OUT/'考察と検証.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(dict(production_sources_unchanged=True,unpenalized_training=records),indent=2))
