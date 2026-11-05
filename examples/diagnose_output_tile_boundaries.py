"""Frozen-SLM diagnostics for output-window-dependent shifted-BLASM seams.

Uses optics propagation without editing it. Overlap and center-crop variants
are diagnostic assemblies of unchanged 64x64 shifted-ASM patch estimates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch as temporary_patch

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics.image_utils import load_target_intensity
from optics.propagation import AngularSpectrum
from optics.shifted_asm import shifted_asm_bandlimit_mask, shifted_asm_frequency_grid
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
import optics.shifted_asm as shifted_asm

OUT = ROOT / "outputs/tile_boundary_diagnosis_20261030"
N, T, PITCH, WAVELENGTH, Z = 256, 64, 1e-5, 633e-9, .03
KW = dict(field_size=N, tile_size=T, patch_size=T, wavelength=WAVELENGTH,
          z=Z, pitch=PITCH, pad_factor=2, bandlimit=True, mask_type="soft",
          boundary_weight=.5, mask_delta_pixels=16, nyquist_average=True,
          allow_partial=True)


def place(output, patch, r, c, weight=None, denominator=None, trim=0):
    r0, c0 = max(r + trim, 0), max(c + trim, 0)
    r1, c1 = min(r + T - trim, N), min(c + T - trim, N)
    sr, sc = slice(r0-r, r1-r), slice(c0-c, c1-c)
    if weight is None:
        output[r0:r1, c0:c1] = patch[sr, sc]
    else:
        w = weight[sr, sc]
        output[r0:r1, c0:c1] += patch[sr, sc] * w
        denominator[r0:r1, c0:c1] += w


def jump_rms(error, cuts):
    jumps = [error[x, :] - error[x-1, :] for x in cuts]
    jumps += [error[:, x] - error[:, x-1] for x in cuts]
    return float(np.sqrt(np.mean(np.square(np.stack(jumps)))))


def metrics(field, full, target):
    intensity, reference = np.abs(field)**2, np.abs(full)**2
    error = intensity.astype(np.float64) - reference
    near = np.zeros((N, N), dtype=bool)
    for x in range(T, N, T):
        near[x-4:x+4, :] = True
        near[:, x-4:x+4] = True
    return dict(mse_vs_full=float(np.mean(error**2)),
                mse_vs_target=float(np.mean((intensity.astype(np.float64)-target)**2)),
                mean_intensity=float(intensity.mean()),
                total_intensity_ratio_to_full=float(intensity.sum()/reference.sum()),
                residual_jump_rms_at_original_64_grid=jump_rms(error, [64,128,192]),
                residual_jump_rms_at_shifted_grid=jump_rms(error, [32,96,160,224]),
                residual_mse_boundary_band_4px=float(np.mean(error[near]**2)),
                residual_mse_elsewhere=float(np.mean(error[~near]**2)),
                intensity_bias_per_tile=[[float(error[r:r+T,c:c+T].mean())
                    for c in range(0,N,T)] for r in range(0,N,T)])


def frozen_mask_overlap_check(field, model=None, original_patch=None):
    """Causal probe only: retain A's pair masks while moving B's output window.

    Transfer phases still use B's true coordinates. This is not proposed as
    a replacement propagator: its sole purpose is isolating mask dependence.
    """
    model = model or ShiftedASMPatchPropagator(**KW)
    a = model(field,64,64) if original_patch is None else torch.from_numpy(original_patch)
    actual_b = model(field,96,64)
    original_mask = shifted_asm.shifted_asm_bandlimit_mask
    def frozen_mask(fx,fy,**kwargs):
        kwargs['shift_x'] -= 32*PITCH
        return original_mask(fx,fy,**kwargs)
    with temporary_patch.object(shifted_asm,'shifted_asm_bandlimit_mask',frozen_mask):
        frozen_b = model(field,96,64)
    a=a[32:,:]
    norm=torch.linalg.vector_norm(a)
    normal_error=float(torch.linalg.vector_norm(a-actual_b[:32,:])/norm)
    frozen_error=float(torch.linalg.vector_norm(a-frozen_b[:32,:])/norm)
    assert frozen_error < 2e-6
    return dict(normal_masks_relative_complex_difference=normal_error,
                same_pair_masks_relative_complex_difference=frozen_error,
                true_shift_phase_preserved=True,
                interpretation='Freezing only the mask removes overlapping-window inconsistency; not an accuracy guarantee or a proposed global frozen-mask method')


def evaluate(name, field, target):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    model = ShiftedASMPatchPropagator(**KW)
    cache = {}

    def patch(r, c):
        key = (r, c)
        if key not in cache:
            cache[key] = model(field, r, c).numpy()
        return cache[key]

    cfg = SimpleNamespace(nx=N, ny=N, lambdas=WAVELENGTH)
    full = AngularSpectrum(cfg, Z, PITCH, PITCH)(field).numpy()
    methods = {}
    baseline = np.zeros((N,N), dtype=np.complex64)
    for r in range(0,N,T):
        for c in range(0,N,T):
            place(baseline, patch(r,c), r,c)
    methods['original_grid'] = baseline
    shifted = np.zeros_like(baseline)
    for r in range(-32,N,T):
        for c in range(-32,N,T):
            place(shifted, patch(r,c), r,c)
    methods['output_grid_shift32'] = shifted

    w = np.sin(np.pi*(np.arange(T)+.5)/T)**2
    weight = w[:,None]*w[None,:]
    blended, denominator = np.zeros_like(baseline), np.zeros((N,N))
    for r in range(-32,N,32):
        for c in range(-32,N,32):
            place(blended, patch(r,c), r,c,weight,denominator)
    np.testing.assert_allclose(denominator, 1, atol=2e-15, rtol=0)
    methods['overlap32_complex_cosine'] = (blended/denominator).astype(np.complex64)

    cropped = np.zeros_like(baseline)
    for r in range(-16,N-16,32):
        for c in range(-16,N-16,32):
            place(cropped, patch(r,c), r,c,trim=16)
    methods['keep_center32'] = cropped

    a,b = patch(64,64)[32:,:],patch(96,64)[:32,:]
    consistency = dict(
        same_global_pixels_relative_complex_difference=float(np.linalg.norm(a-b)/np.linalg.norm(a)),
        same_global_pixels_intensity_mse=float(np.mean((np.abs(a)**2-np.abs(b)**2)**2)),
        global_overlap=[96,128,64,128], patch_origins=[[64,64],[96,64]],
        full_asm_crop_consistency_error=0.0)
    records = {method:metrics(value,full,target) for method,value in methods.items()}
    np.save(folder/'full_asm_field.npy',full)
    for method,value in methods.items(): np.save(folder/f'{method}_field.npy',value)
    report=dict(name=name,metrics=records,patch_consistency=consistency,
                frozen_mask_overlap_probe=frozen_mask_overlap_check(field,model,patch(64,64)),
                unique_output_windows_evaluated=len(cache),
                overlap_assembly='normalized raised-cosine weighted complex fields, not intensity averaging',
                no_slm_reoptimization=True, no_gain_fitting=True)
    (folder/'results.json').write_text(json.dumps(report,indent=2))
    print(name,json.dumps(report),flush=True)
    render(folder, full, methods)
    return report


def render(folder, full, methods):
    names=['original_grid','overlap32_complex_cosine','keep_center32']
    fig,axes=plt.subplots(1,4,figsize=(15,4.2),layout='constrained')
    for ax,v,label in zip(axes,[full]+[methods[n] for n in names],
                         ['Full ASM','通常のタイル接続','32画素重ねて複素振幅を接続','中央32画素だけを使用']):
        ax.imshow(np.abs(v)**2,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        ax.set_title(label,fontsize=11);ax.axis('off')
    title={'reproduced_zero_diagnostic':'B改良・zero初期化（添付実験を再現）',
           'saved_random_diagnostic':'B改良・random初期化',
           'uniform_plane':'一様な位相0の入力',
           'random_plane':'一様乱数の位相入力'}.get(folder.name,folder.name)
    fig.suptitle(f'{title}：SLM固定／soft δ=16／Nyquist平均ON',fontsize=13)
    fig.savefig(folder/'frozen_slm_comparison.png',dpi=170,bbox_inches='tight');plt.close(fig)

    fig,axes=plt.subplots(1,3,figsize=(12,4.3),layout='constrained')
    residuals=[np.abs(methods[n])**2-np.abs(full)**2 for n in names]
    vmax=max(.02,float(np.quantile(np.abs(residuals[0]),.99)))
    for ax,e,label in zip(axes,residuals,['通常のタイル接続','重なり接続','中央のみ使用']):
        im=ax.imshow(e,cmap='RdBu_r',vmin=-vmax,vmax=vmax,interpolation='nearest')
        ax.set_title(label);ax.set_xticks([0,64,128,192,255]);ax.set_yticks([0,64,128,192,255])
    fig.colorbar(im,ax=axes,shrink=.8,label='強度差：tiled − Full ASM')
    fig.savefig(folder/'residuals_vs_full.png',dpi=170,bbox_inches='tight');plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,3.7),layout='constrained')
    for axis,ax in enumerate(axes):
        for key,color,label in [('original_grid','#B13F37','通常'),('output_grid_shift32','#1D72AA','区切りを32画素移動'),('overlap32_complex_cosine','#148576','重なり接続')]:
            error=np.abs(methods[key])**2-np.abs(full)**2
            ax.plot(error.mean(axis=1-axis),color=color,label=label,lw=1.6)
        for cut in (64,128,192):ax.axvline(cut,color='.7',ls=':',lw=.8)
        ax.set(xlim=(0,255),xlabel='行番号' if axis==0 else '列番号',ylabel='平均強度差：tiled − Full ASM')
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=9)
    fig.savefig(folder/'boundary_profiles.png',dpi=170,bbox_inches='tight');plt.close(fig)


def mask_sums():
    fx,fy=shifted_asm_frequency_grid(128,PITCH)
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    report={}
    for ax,(r,c),label in zip(axes,[(1,1),(1,0),(0,0)],['中央 (1,1)','辺 (1,0)','角 (0,0)']):
        total=torch.zeros_like(fx,dtype=torch.float32)
        for ir in range(4):
            for ic in range(4):
                total+=shifted_asm_bandlimit_mask(fx,fy,wavelength=WAVELENGTH,z=Z,pitch=PITCH,
                    shift_x=(r-ir)*T*PITCH,shift_y=(c-ic)*T*PITCH,mask_type='soft',
                    mask_delta_pixels=16,nyquist_average=True)
        values=torch.fft.fftshift(total).numpy()
        im=ax.imshow(values,origin='lower',extent=(-64.5,63.5,-64.5,63.5),vmin=0,vmax=4,cmap='viridis')
        ax.set(title=label,xlabel='列方向FFT周波数番号',ylabel='行方向FFT周波数番号')
        ax.set_xticks([-64,0,63]);ax.set_yticks([-64,0,63])
        report[str((r,c))]=dict(dc=float(total[0,0]),minimum=float(total.min()),maximum=float(total.max()),mean=float(total.mean()))
        np.save(OUT/f'mask_sum_{r}_{c}.npy',values)
    fig.colorbar(im,ax=axes,shrink=.8,label='マスク振幅重みの合計（光エネルギーではない）')
    fig.savefig(OUT/'mask_sums_by_output_position.png',dpi=170,bbox_inches='tight');plt.close(fig)
    (OUT/'mask_sum_metrics.json').write_text(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--case',choices=['controls','reproduced_zero','saved_zero_two_plane','saved_random'],required=True)
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_grad_enabled(False)
    OUT.mkdir(exist_ok=True)
    font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':10,'axes.unicode_minus':False})
    target=load_target_intensity(ROOT/'data/targets/pepper.tiff',N,'cpu',channel='red',normalization=None).numpy()
    if args.case=='controls':
        mask_sums()
        evaluate('uniform_plane',torch.ones((N,N),dtype=torch.complex64),target)
        generator=torch.Generator().manual_seed(42)
        evaluate('random_plane',torch.exp(2j*torch.pi*torch.rand((N,N),generator=generator)),target)
        return
    folders={
        'reproduced_zero':OUT/'reproduced_zero',
        'saved_zero_two_plane':OUT/'source_snapshot/outputs/inverseAandBwithtile_random_patch2',
        'saved_random':OUT/'source_snapshot/outputs/inverseAwithtile_random_patch2',
    }
    folder=folders[args.case]
    phase=torch.from_numpy(np.load(folder/'phase_hologram.npy'))
    amplitude=float(np.load(folder/'optimized_amplitude.npy').reshape(-1)[0])
    field=(amplitude*torch.exp(1j*phase)).to(torch.complex64)
    evaluate(args.case+'_diagnostic',field,target)


if __name__=='__main__':main()
