"""Inspect the current production frequency mask and its exact DC endpoints."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from optics.shifted_asm import shifted_asm_frequency_grid, shifted_asm_bandlimit_mask

OUT = ROOT / 'diagnostics' / Path(__file__).parent.name
font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':12,'axes.unicode_minus':False})
pitch=10e-6;fx,fy=shifted_asm_frequency_grid(128,pitch)
examples=[((0,0),'同じ位置'),((-64,0),'軸方向に1タイル'),((-64,-64),'斜めに1タイル')]
fig,axes=plt.subplots(1,3,figsize=(12,4.4),layout='constrained')
records=[]
for ax,((sx,sy),name) in zip(axes,examples):
    mask=shifted_asm_bandlimit_mask(fx,fy,wavelength=633e-9,z=.03,pitch=pitch,shift_x=sx*pitch,shift_y=sy*pitch)
    values=torch.fft.fftshift(mask).numpy().T
    im=ax.imshow(values,origin='lower',extent=(-64.5,63.5,-64.5,63.5),vmin=0,vmax=1,cmap='Blues',interpolation='nearest')
    ax.axhline(0,color='#D35E28',ls=':',lw=.8);ax.axvline(0,color='#D35E28',ls=':',lw=.8)
    ax.scatter([0],[0],s=140,facecolors='none',edgecolors='#D33A2C',linewidths=1.7)
    ax.set(title=f'{name}：shift({sx},{sy})画素\nDCの振幅重み = {float(mask[0,0]):g}',xlabel='fx のFFT周波数番号',ylabel='fy のFFT周波数番号')
    records.append(dict(shift_pixels=[sx,sy],dc_weight=float(mask[0,0]),dc_neighborhood=torch.fft.fftshift(mask)[63:66,63:66].tolist()))
fig.colorbar(im,ax=axes,shrink=.8,label='伝達関数に掛ける振幅重み',ticks=[0,.25,.5,1])
fig.suptitle('現在のopticsの周波数マスク（FFT128、tile64、z = 3 cm）\n赤丸がfx = fy = 0。表示はFFTでサンプリングする周波数範囲内',fontsize=14)
fig.savefig(OUT/'production_masks_dc.png',dpi=180,bbox_inches='tight',pad_inches=.15)
plt.close(fig)
for sx,sy in [(-64,64),(64,64),(128,0),(128,128)]:
    w=shifted_asm_bandlimit_mask(fx,fy,wavelength=633e-9,z=.03,pitch=pitch,shift_x=sx*pitch,shift_y=sy*pitch)
    records.append(dict(shift_pixels=[sx,sy],dc_weight=float(w[0,0])))
(OUT/'dc_weights.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
print(json.dumps(records))
