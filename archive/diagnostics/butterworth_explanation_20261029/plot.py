"""Butterworth explanation only; no production propagation or masks are edited."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from optics.shifted_asm import shifted_asm_bandlimit_mask, shifted_asm_frequency_grid

OUT = ROOT / 'diagnostics' / Path(__file__).parent.name


def butter_weight(radius,order):
    # The usual analog prototype has |H|=1/sqrt(1+r**(2n)).
    # Here |H|**2 is explicitly used as a REAL AMPLITUDE weight, as a
    # zero-phase illustration. This is not the optical output intensity.
    return 1/(1+radius**(2*order))


def save(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=180,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)


def main():
    font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size':12,'axes.unicode_minus':False})
    radius=np.linspace(0,2,2001)
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    for n in (1,2,4,8):axes[0].plot(radius,butter_weight(radius,n),lw=2,label=f'次数 n={n}')
    axes[0].set_title('次数が大きいほど、内側は平坦・境界の変化は急')
    centered=.5*(1-np.sin(np.pi*np.clip((radius-1)/.25,-1,1)/2))
    axes[1].plot(radius,centered,lw=2.5,label='現行cosの形（δ=16、S/pitch=64）')
    for n in (4,8):axes[1].plot(radius,butter_weight(radius,n),lw=2,label=f'Butterworth型 n={n}')
    axes[1].plot(radius,np.where(radius<1,1,np.where(radius==1,.5,0)),
                 color='gray',ls='--',lw=1.3,label='Hard境界1/2')
    axes[1].set_title('cosとの比較：Butterworth型には外側の裾が残る')
    for ax in axes:
        ax.set(xlim=(0,2),ylim=(-.03,1.03),xlabel='規格化した帯域座標 r（境界が1）',ylabel='振幅マスクの重み')
        ax.axvline(1,color='#aaaaaa',lw=.8,ls=':');ax.axhline(.5,color='#aaaaaa',lw=.8,ls=':')
        ax.legend(fontsize=10)
    fig.suptitle('実数マスクとしての説明図：w(r)=1 / (1+r²ⁿ)\n通常のButterworth振幅応答の二乗を、位相を変えない振幅重みとして表示',fontsize=14)
    save(fig,'butterworth_profiles')
    # Adapt the prototype shape to the existing phase-gradient coordinate.
    # These are illustrative masks, NOT a reproduction of the paper's
    # digital Butterworth passband/stopband design, nor an installed mode.
    pitch=1e-5; wavelength=633e-9;z=.03
    fx,fy=shifted_asm_frequency_grid(128,pitch)
    rad=wavelength**-2-fx.square()-fy.square();valid=rad>0
    fz=torch.where(valid,rad.clamp_min(0).sqrt(),torch.ones_like(rad))
    gx=-z*fx/fz;gy=-z*fy/fz;S=128*pitch/2
    masks={'cos_delta16':shifted_asm_bandlimit_mask(fx,fy,wavelength=wavelength,z=z,pitch=pitch,
             shift_x=0,shift_y=0,mask_type='soft',mask_delta_pixels=16)}
    for n in (2,4,8):masks[f'butterworth_n{n}']=valid*butter_weight(abs(gx)/S,n)*butter_weight(abs(gy)/S,n)
    fig,axes=plt.subplots(2,2,figsize=(9.5,9),layout='constrained')
    for ax,(name,mask),title in zip(axes.flat,masks.items(),
            ('現行cos δ=16','Butterworth型 n=2','Butterworth型 n=4','Butterworth型 n=8')):
        values=torch.fft.fftshift(mask).numpy()
        assert values.shape==(128,128) and np.isfinite(values).all()
        assert values.min()>=0 and values.max()<=1 and values[64,64]==1
        np.save(OUT/f'{name}_zero_shift.npy',values)
        im=ax.imshow(values,origin='lower',extent=(-64.5,63.5,-64.5,63.5),vmin=0,vmax=1,
                     cmap='viridis',interpolation='nearest')
        ax.set_title(title);ax.set_xlabel('列方向のFFT周波数番号');ax.set_ylabel('行方向のFFT周波数番号')
        ax.set_xticks([-64,-32,0,32,63]);ax.set_yticks([-64,-32,0,32,63])
    fig.colorbar(im,ax=axes,orientation='horizontal',shrink=.65,fraction=.035,label='振幅重み（全画像共通）')
    fig.suptitle('128×128・シフト0：各軸の重みを掛けた2次元マスク\nButterworth型は現行の勾配座標に当てた説明例。論文の再現・本体への実装ではない。',fontsize=12)
    save(fig,'butterworth_2d_masks')
    dc={}
    for n in (2,4,8):
        # On a 4x4 input grid, output (1,1), pad_factor=2:
        # shifts in each axis are +1,0,-1,-2 tile widths.
        axis=sum(butter_weight(abs(j),n) for j in (1,0,-1,-2))
        dc[str(n)]=axis**2
    report=dict(formula='real amplitude mask w(r)=1/(1+r**(2*n)); squared magnitude of analog prototype',
        usual_butterworth_amplitude_at_r1=1/np.sqrt(2),shown_amplitude_mask_at_r1=.5,
        two_dimensional_extension='w(abs(gx)/S)*w(abs(gy)/S)',dc_sum_on_4x4_output_1_1=dc,
        fft_size=128,pitch=pitch,wavelength=wavelength,z=z,shift=[0,0],
        explanation_only=True,production_implementation_changed=False,
        source='https://www.mathworks.com/help/signal/ref/buttap.html')
    (OUT/'parameters.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
