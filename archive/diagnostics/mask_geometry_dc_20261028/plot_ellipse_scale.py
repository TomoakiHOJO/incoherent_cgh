"""Continuous zero-shift ellipses versus the actual 128-point FFT mask."""
from pathlib import Path
import sys
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from optics.shifted_asm import shifted_asm_frequency_grid,shifted_asm_bandlimit_mask
OUT = ROOT / 'diagnostics' / Path(__file__).parent.name
font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':12,'axes.unicode_minus':False})
lam=633e-9;z=.03;p=1e-5;M=128;S=M*p/2;df=1/(M*p)
a=S/(lam*np.sqrt(z*z+S*S));b=1/lam
corner=a/np.sqrt(1+(a/b)**2)
fx,fy=shifted_asm_frequency_grid(M,p)
mask=shifted_asm_bandlimit_mask(fx,fy,wavelength=lam,z=z,pitch=p,shift_x=0,shift_y=0)
square=((fx.abs()<=43*df)&(fy.abs()<=43*df)).float()
different=int(torch.count_nonzero(mask-square))
assert different==0
fig,axes=plt.subplots(1,3,figsize=(14,4.9),layout='constrained')
theta=np.linspace(0,2*np.pi,3000)
ax=axes[0]
ax.plot(a/b*np.cos(theta),np.sin(theta),color='#145DA0',label='x方向の条件')
ax.plot(np.cos(theta),a/b*np.sin(theta),color='#D68132',label='y方向の条件')
limit=lam/(2*p)
ax.plot([-limit,limit,limit,-limit,-limit],[-limit,-limit,limit,limit,-limit],color='#B33D33',lw=1.5,label='FFTで使う範囲')
ax.set(xlim=(-1.05,1.05),ylim=(-1.05,1.05),xlabel='λ fx',ylabel='λ fy',title='連続的な2つの楕円\n長軸／短軸 ≈ 46.9')
ax.set_aspect('equal');ax.legend(fontsize=9,loc='upper right');ax.grid(alpha=.15)

ax=axes[1]
ax.imshow(torch.fft.fftshift(mask).numpy().T,origin='lower',extent=(-64.5,63.5,-64.5,63.5),cmap='Blues',vmin=0,vmax=1,interpolation='nearest')
q=np.linspace(-64,64,2000);edge=a/df*np.sqrt(1-(q*df/b)**2)
for sign in (-1,1):
    ax.plot(sign*edge,q,color='#B33D33',lw=.9)
    ax.plot(q,sign*edge,color='#B33D33',lw=.9)
ax.set(xlim=(-64,64),ylim=(-64,64),xlabel='fx / Δf',ylabel='fy / Δf',title='実際のFFT範囲を拡大\n青：離散マスク　赤：連続境界')

ax=axes[2]
q=np.linspace(0,44,1200);edge=a/df*np.sqrt(1-(q*df/b)**2)
ax.plot(edge,q,color='#145DA0',lw=2)
x=np.linspace(43.10,43.14,1200);yb=a/df*np.sqrt(1-(x*df/b)**2)
ax.plot(x,yb,color='#D68132',lw=2)
ax.scatter([corner/df],[corner/df],color='#B33D33',s=30)
ax.set(xlim=(43.10,43.14),ylim=(0,44),xlabel='fx / Δf（横軸だけ大幅に拡大）',ylabel='fy / Δf',title='境界のわずかな曲がり\n縦横の縮尺は異なる')
ax.grid(alpha=.25)
fig.suptitle('矩形近似をせずに、離散マスクが正方形になる理由（shift = 0、z = 3 cm）',fontsize=15)
fig.savefig(OUT/'ellipse_scale_explanation.png',dpi=180,bbox_inches='tight',pad_inches=.15);plt.close(fig)
record=dict(short_semiaxis_cycles_per_m=float(a),long_semiaxis_cycles_per_m=float(b),semiaxis_ratio=float(b/a),
            fft_frequency_spacing_cycles_per_m=df,corner_inward_shift_cycles_per_m=float(a-corner),
            corner_inward_shift_fft_bins=float((a-corner)/df),center_boundary_fft_bins=float(a/df),
            corner_fft_bins=float(corner/df),different_samples_from_87_square=different)
(OUT/'ellipse_scale_numbers.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps(record))
