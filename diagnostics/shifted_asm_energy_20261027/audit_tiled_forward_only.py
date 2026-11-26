"""Audit examples/tiled_shifted_asm.py, with no patch computation or training.

Uses the exact script's assemble_shifted and AngularSpectrum first, then
decomposes the tiled result into its 16 source-tile contributions. Existing
experiment outputs and production sources are never overwritten.
"""
from pathlib import Path
from types import SimpleNamespace
import contextlib
import io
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
from optics.shifted_asm import assemble_shifted_sequential
from optics.propagation import AngularSpectrum
from optics.shifted_asm import shifted_asm_frequency_grid,shifted_asm_bandlimit_mask

N, T, PITCH, WL = 256, 64, 10e-6, 633e-9
PAD_FACTOR = 2
BANDLIMIT = True
DATA_DIR = ROOT / "outputs/inverseAandBwithtile_random_patch2"
DISTANCES = {"pepper": 0.03, "mandrill": 0.05}
M = T * PAD_FACTOR
OFFSET=(M-T)//2
COORDS=[(r,c) for r in range(N//T) for c in range(N//T)]


def energy(x):return x.abs().square().sum().double().item()


def slices(r,c):return slice(r*T,(r+1)*T),slice(c*T,(c+1)*T)


def phase_and_amplitude(folder):
    phase=torch.as_tensor(np.load(folder/"phase_hologram.npy"),dtype=torch.float32)
    amplitude=float(np.load(folder/"optimized_amplitude.npy").item())
    return (amplitude*torch.exp(1j*phase)).to(torch.complex64),amplitude


def input_spectrum(u):
    axes_energy=dc_energy=total=0.
    for ir,ic in COORDS:
        f=torch.fft.fft2(torch.nn.functional.pad(u[slices(ir,ic)].to(torch.complex128),(OFFSET,OFFSET,OFFSET,OFFSET)))
        dc=f[0,0].abs().square()
        axes_energy+=float(f[0,:].abs().square().sum()+f[:,0].abs().square().sum()-dc)
        dc_energy+=float(dc);total+=float(f.abs().square().sum())
    return dict(tile_fft_axis_energy_fraction=axes_energy/total,tile_fft_dc_energy_fraction=dc_energy/total,
                full_input_global_dc_fraction=float(u.to(torch.complex128).sum().abs().square()/(u.numel()*u.to(torch.complex128).abs().square().sum())))


def reference_with_workgrid(u,z):
    cfg=SimpleNamespace(nx=N,ny=N,lambdas=WL)
    propagation=AngularSpectrum(cfg,z,PITCH,PITCH)
    offset=N//2
    padded=torch.nn.functional.pad(u,(offset,offset,offset,offset))
    work=torch.fft.ifft2(torch.fft.fft2(padded)*propagation.otf)
    return propagation,work,work[offset:offset+N,offset:offset+N]


def contributions(u,z):
    """Same kernels as the script; retain contributions before source sum."""
    fx,fy=shifted_asm_frequency_grid(M,PITCH)
    fz=(WL**-2-fx.square()-fy.square()).sqrt()
    arrays={mode:torch.zeros((16,N,N),dtype=u.dtype) for mode in ['original','boundary_half','dc_zero','axes_only','off_axes']}
    cache={}
    for ir,ic in COORDS:
        i=ir*4+ic
        source=u[slices(ir,ic)]
        spectrum=torch.fft.fft2(torch.nn.functional.pad(source,(OFFSET,OFFSET,OFFSET,OFFSET)))
        for rr,rc in COORDS:
            d=(rr-ir,rc-ic)
            if d not in cache:
                sx,sy=d[0]*T*PITCH,d[1]*T*PITCH
                base=torch.exp(2j*math.pi*(z*fz+sx*fx+sy*fy)).to(u.dtype)
                mask=shifted_asm_bandlimit_mask(fx,fy,wavelength=WL,z=z,pitch=PITCH,shift_x=sx,shift_y=sy)
                original=base*mask
                half=mask.double()
                for freq,shift in [(fx,sx),(fy,sy)]:
                    edge=torch.isclose((shift-z*freq/fz).abs(),torch.tensor(M*PITCH/2,dtype=torch.float64),rtol=0,atol=1e-14)
                    half=half*torch.where(edge,.5,1.)
                dc_zero=original.clone();dc_zero[0,0]=0
                axes=(fx==0)|(fy==0)
                cache[d]={'original':original,'boundary_half':base*half.to(base.dtype),
                          'dc_zero':dc_zero,'axes_only':original*axes,'off_axes':original*(~axes)}
            for mode,h in cache[d].items():
                v=torch.fft.ifft2(spectrum*h)[OFFSET:OFFSET+T,OFFSET:OFFSET+T]
                arrays[mode][i][slices(rr,rc)]=v
    return arrays


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    current,amplitude=phase_and_amplitude(DATA_DIR)
    cases={'current_script_slm':(current,amplitude,str(DATA_DIR)),
           'flat_unit_amplitude':(torch.ones_like(current),1.,'synthetic')}
    older=ROOT/'data/propagation_slm'
    old,old_amplitude=phase_and_amplitude(older)
    cases['older_full_asm_slm']=(old,old_amplitude,str(older))
    result={'script':str(ROOT / "examples/tiled_shifted_asm.py"),
            'settings':dict(n=N,tile=T,wavelength=WL,pitch=PITCH,pad_factor=PAD_FACTOR,
                            bandlimit=BANDLIMIT,distances=DISTANCES),
            'cases':[]}
    plots=[]
    for name,(u,a,source) in cases.items():
        z=.03
        ref_prop,work,reference=reference_with_workgrid(u,z)
        actual = assemble_shifted_sequential(
            u, tile_size=T, wavelength=WL, z=z, pitch=PITCH, pad_factor=PAD_FACTOR,
            bandlimit=BANDLIMIT, mask_type="soft", mask_delta_pixels=16, nyquist_average=True,
        )
        parts=contributions(u,z)
        tiled=parts['original'].sum(0)
        ref_parts=[]
        for ir,ic in COORDS:
            single=torch.zeros_like(u);single[slices(ir,ic)]=u[slices(ir,ic)]
            ref_parts.append(ref_prop(single))
        ref_parts=torch.stack(ref_parts)
        pin=energy(u);pref=energy(reference);ptiled=energy(actual)
        diagonal_tiled=energy(parts['original']);diagonal_ref=energy(ref_parts)
        row={'case':name,'input_source':source,'amplitude':a,'distance':z,
             'input_spectrum':input_spectrum(u),
             'input_energy':pin,'full_asm_cropped_energy':pref,'tiled_energy':ptiled,
             'full_asm_workgrid_energy':energy(work),'full_asm_outside_crop_energy':energy(work)-pref,
             'full_to_input':pref/pin,'tiled_to_input':ptiled/pin,'tiled_to_full':ptiled/pref,
             'collected_parts_vs_actual_relative_error':float(torch.linalg.vector_norm(tiled-actual)/torch.linalg.vector_norm(actual)),
             'sum_full_parts_vs_full_relative_error':float(torch.linalg.vector_norm(ref_parts.sum(0)-reference)/torch.linalg.vector_norm(reference)),
             'full_diagonal_over_input':diagonal_ref/pin,'full_cross_over_input':(pref-diagonal_ref)/pin,
             'tiled_diagonal_over_input':diagonal_tiled/pin,'tiled_cross_over_input':(ptiled-diagonal_tiled)/pin,
             'mask_controls':{mode:{'energy_over_input':energy(ps.sum(0))/pin,'energy_over_full':energy(ps.sum(0))/pref}
                              for mode,ps in parts.items()},
             'single_input_tiles':[]}
        for idx,(ir,ic) in enumerate(COORDS):
            es=energy(u[slices(ir,ic)])
            matrix_original=[];matrix_ref=[]
            for rr in range(4):
                matrix_original.append([energy(parts['original'][idx][slices(rr,rc)])/es for rc in range(4)])
                matrix_ref.append([energy(ref_parts[idx][slices(rr,rc)])/es for rc in range(4)])
            row['single_input_tiles'].append(dict(input_tile=[ir,ic],input_energy=es,
                full_to_input=energy(ref_parts[idx])/es,tiled_to_input=energy(parts['original'][idx])/es,
                full_output_tile_energy_fractions=matrix_ref,tiled_output_tile_energy_fractions=matrix_original))
        if name in ['current_script_slm','flat_unit_amplitude']:
            idx=5
            plots.append((name,np.asarray(row['single_input_tiles'][idx]['full_output_tile_energy_fractions']),
                          np.asarray(row['single_input_tiles'][idx]['tiled_output_tile_energy_fractions'])))
        result['cases'].append(row)
        print({k:v for k,v in row.items() if k not in ['single_input_tiles']},flush=True)

    # Precision control: same complex64 input values, now evaluated in double.
    u=current.to(torch.complex128)
    fx,fy=shifted_asm_frequency_grid(2*N,PITCH)
    h=torch.exp(2j*math.pi*.03*(WL**-2-fx.square()-fy.square()).sqrt())
    p=torch.nn.functional.pad(u,(N//2,N//2,N//2,N//2))
    ref64=torch.fft.ifft2(torch.fft.fft2(p)*h)[N//2:N//2+N,N//2:N//2+N]
    with contextlib.redirect_stdout(io.StringIO()):tile64=script.assemble_shifted(u,.03)
    result['double_precision_control']={'full_to_input':energy(ref64)/energy(u),'tiled_to_input':energy(tile64)/energy(u)}

    # The limit z -> 0 must approach identity on the original observation area.
    uniform=torch.ones_like(current)
    result['near_zero_distance']=[]
    for z in [.000001,.00001,.0001,.001]:
        _,_,ref=reference_with_workgrid(uniform,z)
        with contextlib.redirect_stdout(io.StringIO()):tile=script.assemble_shifted(uniform,z)
        result['near_zero_distance'].append(dict(z=z,full_to_input=energy(ref)/energy(uniform),tiled_to_input=energy(tile)/energy(uniform)))

    (OUT/'tiled_forward_only_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    for axes_row,(name,ref,tiled) in zip(axes,plots):
        vmax=max(ref.max(),tiled.max())
        for ax,data,title in zip(axes_row,[ref,tiled,tiled-ref],['Full ASM','Tiled shifted ASM','Difference']):
            limit=vmax if title!='Difference' else max(abs(data.min()),abs(data.max()))
            im=ax.imshow(data,vmin=0 if title!='Difference' else -limit,vmax=limit,cmap='magma' if title!='Difference' else 'coolwarm')
            for (r,c),value in np.ndenumerate(data):
                color=('black' if value>.55*limit else 'white') if title!='Difference' else ('white' if abs(value)>.65*limit else 'black')
                ax.text(c,r,f'{value:.3f}',ha='center',va='center',color=color,fontsize=9)
            ax.set(title=f'{name}\n{title}',xlabel='Output tile column',ylabel='Output tile row',xticks=range(4),yticks=range(4))
            ax.title.set_fontsize(11)
            fig.colorbar(im,ax=ax,shrink=.7)
    fig.suptitle('Only input tile (1,1) active: output energy / input-tile energy')
    fig.savefig(OUT/'single_input_tile_energy.png',dpi=160)
    plt.close(fig)
    print('Saved tiled_forward_only_results.json',flush=True)


if __name__=='__main__':main()
