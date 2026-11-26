"""Plot FFTs of the currently saved random/fixed patch input SLM fields.

Run: MPLCONFIGDIR=/private/tmp/codex-mpl-cache .venv/bin/python archive/examples/plot_saved_patch_slm_spectra.py

The complex input is reconstructed as a*exp(1j*phase), not the FFT of the
phase values themselves. Whole-SLM FFTs are unpadded and use norm='ortho'.
Both panels share one power reference and one dB scale.
"""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/plot_saved_patch_slm_spectra'
SOURCES=(('random_patch','inverseAwithtile_random_patch'),('fixed_patch','inverseAwithtile_fixed_patch'))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':12,'axes.unicode_minus':False})
    records=[];powers=[];source_hashes={}
    for label,folder in SOURCES:
        directory=ROOT/'outputs'/folder
        for name in ('phase_hologram.npy','optimized_amplitude.npy','run_config.json'):
            path=directory/name;source_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        phase=np.load(directory/'phase_hologram.npy').astype(np.float64)
        amplitude=float(np.load(directory/'optimized_amplitude.npy'))
        cfg=json.loads((directory/'run_config.json').read_text())
        assert phase.ndim==2 and phase.shape[0]==phase.shape[1] and phase.shape[0]==cfg['n']
        assert np.isfinite(phase).all() and np.isfinite(amplitude) and amplitude>0
        field=amplitude*np.exp(1j*phase)
        spectrum=np.fft.fftshift(np.fft.fft2(field,norm='ortho'))
        power=np.abs(spectrum)**2;n=phase.shape[0];center=n//2
        np.testing.assert_allclose(power.sum(),np.abs(field).sum()**2/(n*n),rtol=1e-12)
        np.testing.assert_allclose(power.sum(),np.sum(np.abs(field)**2),rtol=1e-12)
        np.testing.assert_allclose(spectrum[center,center],field.sum()/n,rtol=1e-12,atol=1e-12)
        record=dict(label=label,source_directory=str(directory),shape=list(phase.shape),amplitude=amplitude,
            initial_phase=cfg.get('initial_phase'),run_config=cfg,
            input_energy=float(np.sum(np.abs(field)**2)),spectral_power=float(power.sum()),
            dc_power=float(power[center,center]),dc_power_fraction=float(power[center,center]/power.sum()),
            non_dc_power_fraction=float(1-power[center,center]/power.sum()),
            frequency_axes_non_dc_power_fraction=float((power[center,:].sum()+power[:,center].sum()-2*power[center,center])/power.sum()),
            fft_shape=list(spectrum.shape),zero_padding=False,fft_normalization='ortho')
        records.append(record);powers.append(power)
        np.save(OUT/f'{label}_input_field.npy',field)
        np.save(OUT/f'{label}_fft_shifted.npy',spectrum)
        np.save(OUT/f'{label}_spectral_power.npy',power)
    reference=max(float(power.max()) for power in powers)
    images=[10*np.log10(np.maximum(power/reference,1e-12)) for power in powers]
    fig,axes=plt.subplots(2,2,figsize=(10,9),layout='constrained')
    for col,(record,values) in enumerate(zip(records,images)):
        n=values.shape[0];c=n//2
        for row in range(2):
            ax=axes[row,col]
            if row==0:shown=values;extent=(-c-.5,n-c-.5,-c-.5,n-c-.5)
            else:shown=values[c-16:c+17,c-16:c+17];extent=(-16.5,16.5,-16.5,16.5)
            im=ax.imshow(shown,origin='lower',extent=extent,cmap='magma',vmin=-60,vmax=0,interpolation='nearest')
            ax.scatter([0],[0],s=80,facecolors='none',edgecolors='#00BFFF',linewidths=1)
            ax.set_xlabel('列方向のFFT周波数番号（中心が0）')
            ax.set_ylabel('行方向のFFT周波数番号（中心が0）')
            if row==0:
                ax.set_title(f"{record['label']}（初期位相 {record['initial_phase']}）\na = {record['amplitude']:.6f}、DCパワー {record['dc_power_fraction']*100:.4f}%")
            else:ax.set_title('DC近傍の拡大（±16点）')
    fig.colorbar(im,ax=axes,shrink=.8,label='スペクトルパワー [dB]（2画像の共通最大値が0 dB）')
    fig.suptitle('保存済み入力SLMのFFT（256×256、ゼロパディングなし）\n入力は保存振幅 × exp(i × 保存位相)、青丸がDC',fontsize=14)
    fig.savefig(OUT/'saved_slm_fft_comparison.png',dpi=180,bbox_inches='tight',pad_inches=.15)
    plt.close(fig)
    for path,digest in source_hashes.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,'Source changed while plotting: '+path
    report=dict(created_at_utc=datetime.now(timezone.utc).isoformat(),sources=records,source_sha256=source_hashes,
        display=dict(quantity='power |fft2(a*exp(i*phi), norm=ortho)|^2',reference_power_for_0dB=reference,
                     minimum_dB=-60,maximum_dB=0,individual_image_max_normalization=False,frequency_centering='fftshift'))
    (OUT/'spectrum_metrics.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps([dict(label=r['label'],initial_phase=r['initial_phase'],amplitude=r['amplitude'],dc_power_percent=100*r['dc_power_fraction']) for r in records],ensure_ascii=False))
    print(OUT/'saved_slm_fft_comparison.png')


if __name__=='__main__':main()
