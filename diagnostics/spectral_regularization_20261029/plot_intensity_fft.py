"""FFT of raw Full ASM intensity images, not SLM fields or rendered PNGs."""
from pathlib import Path
import json
import hashlib
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from examples.investigate_random_patch2_stripes import target

PARENT=ROOT/'outputs/spectral_regularization_inverse_20261029'
OUT=PARENT/'intensity_fft_lambda0'
OUT.mkdir(parents=True,exist_ok=True)
font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                     'font.size':11,'axes.unicode_minus':False})

cfg=json.loads((PARENT/'zero_seed42_lambda0/run_config.json').read_text())
paths={name:PARENT/f'zero_seed42_lambda{weight}/full_asm_intensity.npy' for name,weight in [('lambda0','0'),('lambda0.1','0.1')]}
images={name:np.load(path).astype(np.float64) for name,path in paths.items()}
images['target']=target(cfg).astype(np.float64)
n=256;bins=np.arange(-128,128)
row,col=np.meshgrid(bins,bins,indexing='ij')
fourier={name:np.fft.fftshift(np.fft.fft2(v))/n**2 for name,v in images.items()}
power={name:abs(f)**2 for name,f in fourier.items()}
ref=power['lambda0'][128,128]
db={name:10*np.log10(np.maximum(p/ref,1e-30)) for name,p in power.items()}
band=(abs(row)>=112)&(abs(col)<=32)
for name in images:
    np.testing.assert_allclose(power[name].sum(),np.mean(images[name]**2),rtol=1e-12)
    np.testing.assert_allclose(fourier[name][128,128],images[name].mean(),rtol=1e-12)
    np.save(OUT/f'{name}_intensity_fft_normalized.npy',fourier[name])
    np.save(OUT/f'{name}_intensity_fft_power.npy',power[name])

fig=plt.figure(figsize=(15.5,5.5),layout='constrained')
gs=fig.add_gridspec(2,3,width_ratios=(1,1.15,1.1))
ax0=fig.add_subplot(gs[:,0]);ax1=fig.add_subplot(gs[:,1])
ax2=fig.add_subplot(gs[0,2]);ax3=fig.add_subplot(gs[1,2])
ax0.imshow(images['lambda0'],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
ax0.set_title('λ=0のFull ASM再生強度 I\nzero初期化・seed42・2000反復');ax0.set_axis_off()
im1=ax1.imshow(db['lambda0'],origin='lower',extent=(-128.5,127.5,-128.5,127.5),
    cmap='magma',vmin=-80,vmax=0,interpolation='nearest')
ax1.set(title='強度画像 I のFFT：全体',xlabel='列方向の周波数番号 k列',ylabel='行方向の周波数番号 k行',
        xticks=(-128,-64,0,64,127),yticks=(-128,-64,0,64,127))
for y0 in (-128.5,111.5):
    ax1.add_patch(Rectangle((-32.5,y0),65,17 if y0<0 else 16,fill=False,edgecolor='cyan',lw=1))
fig.colorbar(im1,ax=ax1,shrink=.75,label='パワー [dB]：λ=0のDCを0 dB')
for ax,ys,extent,title in ((ax2,slice(0,17),(-32.5,32.5,-128.5,-111.5),'下端側の拡大：k行 = −128〜−112'),
                           (ax3,slice(240,256),(-32.5,32.5,111.5,127.5),'上端側の拡大：k行 = 112〜127')):
    im=ax.imshow(db['lambda0'][ys,96:161],origin='lower',extent=extent,aspect='auto',cmap='magma',
                 vmin=-75,vmax=-25,interpolation='nearest')
    ax.set(title=title,xlabel='列方向の周波数番号 k列',ylabel='k行',xticks=(-32,-16,0,16,32))
fig.colorbar(im,ax=[ax2,ax3],shrink=.75,label='拡大部のパワー [dB]：同じDC基準')
fig.suptitle('表示PNGではなく、生の256×256再生強度をFFT（追加padding・窓関数なし）',fontsize=14)
for ext in ('png','pdf'):fig.savefig(OUT/f'lambda0_intensity_fft.{ext}',dpi=200,bbox_inches='tight')
plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(13.5,4.8),layout='constrained')
for ax,name,title in zip(axes,('target','lambda0','lambda0.1'),('Target','罰則なし λ=0','罰則あり λ=0.1')):
    im=ax.imshow(db[name][:17,96:161],origin='lower',extent=(-32.5,32.5,-128.5,-111.5),aspect='auto',
                 cmap='magma',vmin=-75,vmax=-25,interpolation='nearest')
    ax.set(title=title,xlabel='列方向の周波数番号 k列',ylabel='行方向の周波数番号 k行',
           xticks=(-32,-16,0,16,32),yticks=(-128,-124,-120,-116,-112))
fig.colorbar(im,ax=axes,shrink=.8,label='パワー [dB]：全図共通、λ=0のDCを0 dB')
fig.suptitle('強度画像のFFT：横縞に対応するナイキスト付近を同じ尺度で比較',fontsize=14)
for ext in ('png','pdf'):fig.savefig(OUT/f'near_nyquist_comparison.{ext}',dpi=200,bbox_inches='tight')
plt.close(fig)

# Fixed row-bin cross-section: lambda0 has its strongest stripe peaks on this row.
fig,ax=plt.subplots(figsize=(9,4.8),layout='constrained')
for name,label in (('target','Target'),('lambda0','罰則なし λ=0'),('lambda0.1','罰則あり λ=0.1')):
    ax.plot(bins[96:161],db[name][0,96:161],label=label,lw=1.8,marker='.',ms=3)
ax.set(xlabel='列方向の周波数番号 k列',ylabel='パワー [dB]：λ=0のDCを0 dB',
    title='k行 = −128 の断面：k列 = ±13〜14に強いピーク',ylim=(-95,-25),xticks=(-32,-24,-16,-14,-13,0,13,14,16,24,32))
ax.tick_params(axis='x',labelsize=9);ax.legend();ax.grid(alpha=.2)
for ext in ('png','pdf'):fig.savefig(OUT/f'nyquist_row_profile.{ext}',dpi=200,bbox_inches='tight')
plt.close(fig)

idx=np.flatnonzero(band);ordered=idx[np.argsort(power['lambda0'].ravel()[idx])[-12:][::-1]]
peaks=[]
for q in ordered:
    y,x=np.unravel_index(q,(n,n))
    peaks.append(dict(row_bin=int(row[y,x]),column_bin=int(col[y,x]),
        power=float(power['lambda0'][y,x]),db_vs_baseline_dc=float(db['lambda0'][y,x]),
        target_db_same_bin=float(db['target'][y,x]),regularized_db_same_bin=float(db['lambda0.1'][y,x])))
remaining_index=np.argmax(np.where(band,power['lambda0.1'],-1))
ry,rx=np.unravel_index(remaining_index,(n,n))
remaining=dict(row_bin=int(row[ry,rx]),column_bin=int(col[ry,rx]),db_vs_baseline_dc=float(db['lambda0.1'][ry,rx]))
summary=dict(input_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()},
    source='raw Full ASM output intensity I=|U|^2, NOT SLM or output complex field, NOT residual or saved PNG',
    fft='fftshift(fft2(I))/256^2, no additional padding or apodization',
    power='abs(FFT)^2; its sum is mean(I^2), not optical energy',
    display='10 log10(power / baseline_DC_power), same reference for every comparison',
    zero_mean_note='subtracting the image mean changes only the DC bin; other displayed bins unchanged',
    band='abs(row bin)>=112 and abs(column bin)<=32, intensity FFT rather than SLM penalty band',
    dc_power=float(ref),peaks=peaks,regularized_strongest_remaining_in_band=remaining,
    band_power={name:float(p[band].sum()) for name,p in power.items()})
(OUT/'fft_analysis.json').write_text(json.dumps(summary,indent=2))
lines=['# λ=0のFull ASM再生強度をFFT','',
    '対象はzero初期化・seed42・対称soft δ8・2000反復・罰則なしで最適化したSLMをFull ASMで再生した、256×256の生の強度配列。PNGの表示画像をFFTせず、1を超えた強度も切り捨てていない。','',
    'F = fftshift(FFT2(I))/256²、P=|F|²。画像の平均を引かず、追加のゼロパディングや窓関数も使用しない。表示は10log10(P/P_DC,λ0)。比較図もすべてλ0のDCを同じ基準として使用する。ΣPはmean(I²)に等しく、光の総エネルギーΣIとは異なる。','',
    '横軸は列方向、縦軸は行方向の周波数番号。±128付近はナイキスト周波数。上下方向にほぼ2画素ごとに変化する横縞は、中心ではなく上下端付近へ現れる。','',
    '主要ピークは (k行,k列)=(-128,±14),(-128,±13) とその近傍。±14の点はλ0のDCに対して約−30.34 dB。行方向の周期は2画素、列方向の周期は約18.3画素（14）または19.7画素（13）。列方向にも変化があるため、横方向に強弱が変わる細かな縞となる。','',
    '実数画像のFFTには共役対称性があり、DFTの周波数軸も端で周期的につながる。上下端付近に見える成分を独立した二つの原因と解釈しない。偶数点FFTでは+128点と−128点は同じ点で、表示では−128側に置かれる。','',
    '|ピーク(k行,k列)|罰則なし [dB]|Targetの同位置 [dB]|罰則ありの同位置 [dB]|','|---|---:|---:|---:|']
for q in peaks[:4]:lines.append(f"|({q['row_bin']},{q['column_bin']})|{q['db_vs_baseline_dc']:.2f}|{q['target_db_same_bin']:.2f}|{q['regularized_db_same_bin']:.2f}|")
lines+=['','![全体と拡大](lambda0_intensity_fft.png)','','![同じ尺度で比較](near_nyquist_comparison.png)','','![断面](nyquist_row_profile.png)','',
    f"罰則ありでは元の±13〜14のピークが大きく低下する一方、この表示範囲内では(k行,k列)=({remaining['row_bin']},{remaining['column_bin']})の近傍に最大の残存ピークがある（λ0のDC基準で{remaining['db_vs_baseline_dc']:.2f} dB）。元のピークが減ったことと、高周波ノイズ全体が消失したことは異なる。",'',
    '今回表示しているのは強度画像IのFFTで、前回のSLM複素振幅exp(iφ)のFFT、および強度誤差I−TargetのFFTとは別物。周波数番号が近くても両者は同じスペクトルではない。このピークだけからエイリアシングの発生箇所までは特定できない。']
(OUT/'説明.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(summary,indent=2))
