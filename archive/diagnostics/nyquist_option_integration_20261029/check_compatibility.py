"""Capture real pre-edit results, then require bitwise opt-out compatibility."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from optics.shifted_asm import (shifted_asm_frequency_grid,shifted_asm_bandlimit_mask,
    shifted_asm_tile,tiled_shifted_asm,TiledShiftedAngularSpectrum)
from optics.shifted_asm_adjoint import shifted_asm_tile_adjoint
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_manual import backward_patch,patch_loss_and_output_gradient
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum
from optics.tiled_inverse_ram import TiledInverseRamConfig,forward_pass

HERE=Path(__file__).parent
REPORT_DIR = ROOT / 'diagnostics' / Path(__file__).parent.name
MODES=[dict(mask_type='hard',boundary_weight=b) for b in (0,.5,1)]+[
    dict(mask_type='soft',mask_delta_pixels=1),dict(mask_type='inward',mask_delta_pixels=1)]


def capture(extra):
    torch.set_num_threads(1);g=torch.Generator().manual_seed(29)
    u=torch.complex(torch.randn(8,8,generator=g),torch.randn(8,8,generator=g))
    v=torch.complex(torch.randn(4,4,generator=g),torch.randn(4,4,generator=g))
    phase=torch.randn(8,8,generator=g);amp=torch.tensor(.8)
    target=torch.rand(8,8,generator=g);out={}
    def save(name,value):out[name]=value.detach().cpu().numpy().copy()
    for index,mode in enumerate(MODES):
        prefix=f'mode{index}_';opt=dict(**mode,**extra)
        kw=dict(wavelength=633e-9,z=.0003,pitch=1e-5,**opt)
        fx,fy=shifted_asm_frequency_grid(8,1e-5)
        save(prefix+'mask',shifted_asm_bandlimit_mask(fx,fy,shift_x=4e-5,shift_y=-4e-5,**kw))
        save(prefix+'tile',shifted_asm_tile(u[:4,:4],shift_x=4e-5,shift_y=-4e-5,**kw))
        save(prefix+'adjoint',shifted_asm_tile_adjoint(v,shift_x=4e-5,shift_y=-4e-5,**kw))
        save(prefix+'functional',tiled_shifted_asm(u,tile_size=4,**kw))
        batch=TiledShiftedAngularSpectrum(field_size=8,tile_size=4,**kw)
        seq=SequentialTiledShiftedAngularSpectrum(field_size=8,tile_size=4,**kw)
        save(prefix+'batch',batch(u));save(prefix+'sequential',seq(u))
        pp=ShiftedASMPatchPropagator(field_size=8,tile_size=4,patch_size=4,allow_partial=True,**kw)
        save(prefix+'patch',pp(u,1,2));save(prefix+'partial_patch',pp(u,-2,3))
        pp_strict=ShiftedASMPatchPropagator(field_size=8,tile_size=4,patch_size=4,**kw)
        prediction=pp_strict(amp*torch.exp(1j*phase),1,2)
        _,output_grad=patch_loss_and_output_gradient(prediction,target[1:5,2:6])
        gp,ga=backward_patch(phase,amp,output_grad,1,2,pp_strict)
        save(prefix+'manual_phase_gradient',gp);save(prefix+'manual_amplitude_gradient',ga)
        config=TiledInverseRamConfig(n=8,tile_size=4,pitch=1e-5,wavelength=633e-9,z=.0003,**opt)
        save(prefix+'ram_forward',forward_pass(phase,amp,config))
        p=phase.clone().requires_grad_();a=torch.tensor(0.,requires_grad=True)
        optimizer=torch.optim.Adam([p,a],lr=.02);history=[]
        for _ in range(32):
            optimizer.zero_grad(set_to_none=True)
            loss=(batch(a.exp()*torch.exp(1j*p)).abs().square()-target).square().mean()
            loss.backward();history.append([loss.item(),a.item()]);optimizer.step()
        save(prefix+'trained_phase',p);save(prefix+'trained_log_amplitude',a)
        out[prefix+'training_history']=np.array(history)
    # Actual N256, tile64, soft8 saved research field and non-grid/partial patches.
    source=ROOT/'outputs/spectral_regularization_inverse_20261029/zero_seed42_lambda0'
    p=torch.from_numpy(np.load(source/'phase_hologram.npy'));a=float(np.load(source/'optimized_amplitude.npy'))
    field=a*torch.exp(1j*p)
    kw=dict(wavelength=633e-9,z=.03,pitch=1e-5,mask_type='soft',mask_delta_pixels=8,**extra)
    pp=ShiftedASMPatchPropagator(256,64,64,allow_partial=True,**kw)
    for top,left in ((64,64),(19,97),(-23,229)):
        save(f'actual_patch_{top}_{left}',pp(field,top,left))
    save('actual_tiled',SequentialTiledShiftedAngularSpectrum(256,64,**kw)(field))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--before',action='store_true');a=parser.parse_args()
    if a.before:
        values=capture({});np.savez(REPORT_DIR/'baseline_before_edit.npz',**values)
        print('Captured pre-edit arrays:',len(values))
    else:
        baseline=np.load(HERE/'baseline_before_edit.npz');summary={}
        for label,extra in [('omitted',{}),('explicit_false',{'nyquist_average':False})]:
            actual=capture(extra)
            assert set(actual)==set(baseline.files)
            for key,value in actual.items():np.testing.assert_array_equal(value,baseline[key],err_msg=label+': '+key)
            summary[label]=dict(arrays=len(actual),all_bitwise_identical=True,max_absolute_difference=0)
        (REPORT_DIR/'compatibility_results.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
