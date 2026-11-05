"""Causal ablations for direct-patch versus grid-crop disagreement.

The input, propagation phase, FFT size, padding and crop are held fixed.
Only the frequency mask's dependence on the output-window origin is changed.
No production code or saved experiment result is modified.
"""
from pathlib import Path
from unittest.mock import patch
import json
import math
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import optics.shifted_asm as asm
from optics.shifted_asm_patch import propagate_to_patch
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum

N,T,M,PITCH,WL,Z=256,64,128,1e-5,633e-9,.03
KW=dict(wavelength=WL,z=Z,pitch=PITCH)
ORIGINAL_MASK=asm.shifted_asm_bandlimit_mask
FX,FY=asm.shifted_asm_frequency_grid(M,PITCH)
FZ=(WL**-2-FX**2-FY**2).sqrt()
COORDS=[(r*T,c*T) for r in range(4) for c in range(4)]
AXES=(FX==0)|(FY==0)


def relative(a,b):
    return float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b))


def mask_mode(mode):
    if mode=="original":return ORIGINAL_MASK
    def mask(fx,fy,**kw):
        if mode=="none":return torch.ones_like(fx,dtype=torch.bool)
        if mode=="shift_independent":
            kw={**kw,"shift_x":0.,"shift_y":0.}
            return ORIGINAL_MASK(fx,fy,**kw)
        result=ORIGINAL_MASK(fx,fy,**kw).double()
        fz=(kw['wavelength']**-2-fx**2-fy**2).sqrt()
        for freq,s in [(fx,kw['shift_x']),(fy,kw['shift_y'])]:
            edge=torch.isclose((s-kw['z']*freq/fz).abs(),torch.tensor(M*PITCH/2,dtype=torch.float64),rtol=0,atol=1e-14)
            result*=torch.where(edge,.5,1.)
        return result
    return mask


def input_spectra(u):
    return [(origin,torch.fft.fft2(torch.nn.functional.pad(u[top:top+T,left:left+T],(32,32,32,32))))
            for origin in COORDS for top,left in [origin]]


def anchored_mask_patch(spectra,top,left,*,subtract_direct=False,frequency_part=None):
    """Keep patch phase/crop, but use each fixed-grid tile's mask per piece."""
    result=torch.zeros((T,T),dtype=torch.complex128)
    pieces=[]
    for at in range((top//T)*T,top+T,T):
        for al in range((left//T)*T,left+T,T):
            spectrum=torch.zeros((M,M),dtype=torch.complex128)
            for (it,il),f in spectra:
                phase=2*math.pi*(Z*FZ+(top-it)*PITCH*FX+(left-il)*PITCH*FY)
                anchored=ORIGINAL_MASK(FX,FY,shift_x=(at-it)*PITCH,shift_y=(al-il)*PITCH,**KW)
                if subtract_direct:
                    direct=ORIGINAL_MASK(FX,FY,shift_x=(top-it)*PITCH,shift_y=(left-il)*PITCH,**KW)
                    selected=direct.double()-anchored.double()
                else:selected=anchored
                if frequency_part=="axes":selected=selected*AXES
                if frequency_part=="non_axes":selected=selected*(~AXES)
                spectrum+=f*torch.exp(1j*phase)*selected
            local=torch.fft.ifft2(spectrum)[32:96,32:96]
            r0,r1=max(top,at)-top,min(top+T,at+T)-top
            c0,c1=max(left,al)-left,min(left+T,al+T)-left
            result[r0:r1,c0:c1]=local[r0:r1,c0:c1]
            pieces.append(dict(anchor=[at,al],patch_rows=[r0,r1],patch_columns=[c0,c1]))
    return result,pieces


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    folder=ROOT/"outputs/inverseAwithtile_random_patch"
    amplitude=float(np.load(folder/"optimized_amplitude.npy").item())
    saved=amplitude*torch.exp(1j*torch.tensor(np.load(folder/"phase_hologram.npy"),dtype=torch.float64))
    cases={"flat":torch.ones((N,N),dtype=torch.complex128),"saved_random_patch":saved}
    propagation=SequentialTiledShiftedAngularSpectrum(N,T,**KW)
    result={"parameters":dict(n=N,tile=T,fft_size=M,pad_factor=2,**KW),"ablations":[],"mask_anchor_replacement":[],"origin_sweep":[],"dc_mask_changes":[]}
    originals={}
    for name,u in cases.items():
        for mode in ["original","half_boundary","shift_independent","none"]:
            with patch.object(asm,"shifted_asm_bandlimit_mask",mask_mode(mode)):
                full=propagation(u)
                if mode=="original":originals[name]=full
                for top,left in [(64,64),(65,65),(96,96),(64,65)]:
                    direct=propagate_to_patch(u,top,left,tile_size=T,patch_size=T,**KW)
                    crop=full[top:top+T,left:left+T]
                    row=dict(case=name,mode=mode,origin=[top,left],relative_field_error=relative(direct,crop),
                             direct_mean_intensity=direct.abs().square().mean().item(),crop_mean_intensity=crop.abs().square().mean().item())
                    result["ablations"].append(row)
            print(name,mode,"finished",flush=True)

        spectra=input_spectra(u)
        for top,left in [(65,65),(96,96),(64,65)]:
            direct=propagate_to_patch(u,top,left,tile_size=T,patch_size=T,**KW)
            crop=originals[name][top:top+T,left:left+T]
            corrected,pieces=anchored_mask_patch(spectra,top,left)
            error=direct-crop
            axis_error,_=anchored_mask_patch(spectra,top,left,subtract_direct=True,frequency_part="axes")
            remaining_error,_=anchored_mask_patch(spectra,top,left,subtract_direct=True,frequency_part="non_axes")
            row=dict(case=name,origin=[top,left],pieces=pieces,
                     corrected_vs_grid_crop_relative_error=relative(corrected,crop),
                     corrected_mean_intensity=corrected.abs().square().mean().item(),
                     full_error_explained_by_mask_difference_relative_residual=float(torch.linalg.vector_norm(error-axis_error-remaining_error)/torch.linalg.vector_norm(error)),
                     non_axis_error_norm_over_total_error_norm=float(torch.linalg.vector_norm(remaining_error)/torch.linalg.vector_norm(error)),
                     axis_error_norm_over_total_error_norm=float(torch.linalg.vector_norm(axis_error)/torch.linalg.vector_norm(error)))
            result["mask_anchor_replacement"].append(row)
            print(row,flush=True)

        for delta in range(9):
            top=left=64+delta
            direct=propagate_to_patch(u,top,left,tile_size=T,patch_size=T,**KW)
            crop=originals[name][top:top+T,left:left+T]
            result["origin_sweep"].append(dict(case=name,diagonal_displacement_pixels=delta,
                direct_mean_intensity=direct.abs().square().mean().item(),grid_crop_mean_intensity=crop.abs().square().mean().item()))

    for it,il in COORDS:
        aligned=ORIGINAL_MASK(FX,FY,shift_x=(64-it)*PITCH,shift_y=(64-il)*PITCH,**KW)
        direct=ORIGINAL_MASK(FX,FY,shift_x=(65-it)*PITCH,shift_y=(65-il)*PITCH,**KW)
        result["dc_mask_changes"].append(dict(input_origin=[it,il],grid_anchor_64_dc_pass=bool(aligned[0,0]),
            patch_origin_65_dc_pass=bool(direct[0,0]),mask_changed_bins=int((aligned!=direct).sum()),
            changed_axis_bins=int(((aligned!=direct)&AXES).sum())))

    (OUT/"patch_origin_cause_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,name in zip(axes,cases):
        rows=[r for r in result["origin_sweep"] if r['case']==name]
        x=[r['diagonal_displacement_pixels'] for r in rows]
        ax.plot(x,[r['direct_mean_intensity'] for r in rows],'o-',label='Direct patch propagation')
        ax.plot(x,[r['grid_crop_mean_intensity'] for r in rows],'s-',label='Crop of grid-assembled output')
        ax.set(xlabel='Shift of patch origin from (64,64), pixels in each axis',ylabel='Mean intensity',title=name)
        ax.legend(fontsize=8);ax.grid(alpha=.25)
    fig.savefig(OUT/"patch_origin_discontinuity.png",dpi=160)
    plt.close(fig)
    print("Saved patch_origin_cause_results.json",flush=True)


if __name__=="__main__":main()
