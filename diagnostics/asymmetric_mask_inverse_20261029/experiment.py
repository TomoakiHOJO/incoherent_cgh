"""Read-only production-code experiment: train with asymmetric half-boundary masks.

Primary endpoint: target MSE and stripe-band power after unmodified Full ASM.
Fixed-input forward agreement is recorded separately, never used for selection.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import optics.shifted_asm as shifted
from optics.image_utils import load_target_intensity
from optics.propagation import AngularSpectrum
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum
from examples import inverseAwithtile_random_patch2 as optimizer_example
from examples.investigate_random_patch2_stripes import metrics
from types import SimpleNamespace

OUT=ROOT/'outputs/asymmetric_mask_inverse_20261029'
HISTORICAL=ROOT/'outputs/investigate_random_patch2_stripes_20261028/source_snapshot'
ORIGINAL_MASK=shifted.shifted_asm_bandlimit_mask
CASES={'centered16':(16.,16.),'centered8':(8.,8.),
       'in2_out8':(2.,8.),'in4_out8':(4.,8.),
       'in4_out16':(4.,16.),'in8_out16':(8.,16.),
       'in2_out8_fixed':(2.,8.),'in4_out8_fixed':(4.,8.),'in4_out16_fixed':(4.,16.)}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def config():return json.loads((OUT/'source_snapshot/run_config.json').read_text())
def load_field(folder):
    return float(np.load(folder/'optimized_amplitude.npy'))*torch.exp(
        1j*torch.from_numpy(np.load(folder/'phase_hologram.npy')).float())
def target(cfg):return load_target_intensity(cfg['target_image_path'],cfg['n'],'cpu').numpy()
def full_model(cfg):
    return AngularSpectrum(SimpleNamespace(nx=cfg['n'],ny=cfg['n'],lambdas=cfg['wavelength_metres']),
        cfg['distance_metres'],cfg['pitch_metres'],cfg['pitch_metres'],pad_factor=cfg['pad_factor'])
def tile_model(cfg):
    return SequentialTiledShiftedAngularSpectrum(field_size=cfg['n'],tile_size=cfg['tile_size'],
        wavelength=cfg['wavelength_metres'],z=cfg['distance_metres'],pitch=cfg['pitch_metres'],
        pad_factor=cfg['pad_factor'],bandlimit=True,mask_type='soft',mask_delta_pixels=16)


def weight(offset_pixels,inner,outer,*,fixed_outer=False):
    """C1 coordinate warp of the existing centered cosine.

    t_left = a*x^2 + b*x, x=clip(offset/inner,-1,0),
    t_right= a*y^2 + c*y, y=clip(offset/outer,0,1),
    a=(inner-outer)/(inner+outer), b=2inner/(inner+outer), c=2outer/(inner+outer).
    Both dt/doffset=2/(inner+outer) at 0. For inner=outer this is the old cosine.
    """
    x=(offset_pixels/inner).clamp(-1,0)
    y=(offset_pixels/outer).clamp(0,1)
    if fixed_outer:
        # Preserve the existing outer cosine exactly. Only warp the inner
        # coordinate; derivative=1/outer on both sides of the boundary.
        b=inner/outer
        left=(b-1)*x.square()+b*x
        right=y
    else:
        a=(inner-outer)/(inner+outer)
        left=a*x.square()+2*inner/(inner+outer)*x
        right=a*y.square()+2*outer/(inner+outer)*y
    t=torch.where(offset_pixels<=0,left,right).clamp(-1,1)
    return (.5*(1-torch.sin(torch.pi*t/2))).float()


def mask_factory(name):
    inner,outer=CASES[name]
    def mask(fx,fy,**kw):
        if name.startswith('centered'):
            return ORIGINAL_MASK(fx,fy,**{**kw,'mask_type':'soft','mask_delta_pixels':inner})
        rad=kw['wavelength']**-2-fx.square()-fy.square()
        propagating=rad>0
        fz=torch.where(propagating,rad.clamp_min(0).sqrt(),torch.ones_like(rad))
        gx=kw['shift_x']-kw['z']*fx/fz
        gy=kw['shift_y']-kw['z']*fy/fz
        half=fx.shape[0]*kw['pitch']/2
        return propagating*weight((gx.abs()-half)/kw['pitch'],inner,outer,fixed_outer=name.endswith('_fixed'))*weight(
            (gy.abs()-half)/kw['pitch'],inner,outer,fixed_outer=name.endswith('_fixed'))
    return mask


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():return
    shutil.copytree(HISTORICAL,OUT/'source_snapshot')
    code=[*sorted((ROOT/'optics').glob('*.py')),*sorted((ROOT/'examples').glob('*.py'))]
    c=config();code.append(Path(c['target_image_path']))
    (OUT/'provenance.json').write_text(json.dumps(dict(
        existing_code_and_target_sha256={str(p):sha(p) for p in code},
        historical_input_sha256={str(p):sha(p) for p in HISTORICAL.iterdir() if p.is_file()},
        current_example_settings_preserved='random initialization and 10000 iterations are not edited'),indent=2))
    (OUT/'plan.json').write_text(json.dumps(dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
        primary_question='Does training with asymmetric soft masks improve SLM performance under unmodified Full ASM?',
        primary_endpoints=['Full ASM intensity MSE versus target','horizontal stripe-band power',
                           'vertical stripe-band power (guard against merely rotating stripes)'],
        auxiliary_question='Fixed-SLM forward agreement: recorded separately; not a selection criterion.',
        stripe_band='abs(row bin)>=112 and abs(column bin)<=32, and its transpose, on 256 FFT',
        cases=CASES,training_config=c,iterations=2000,initial_phase='zero',seed=42,
        fixed_patch_origins=True,amplitude_initial_value=1,amplitude_optimized=True,
        mask_profile='C1 warped cosine, boundary=.5, inside mostly1, finite outside tail; same weights on both axes',
        inner_outer_units='phase-gradient distance divided by pitch, not FFT bin count',
        no_production_code_edits=True,selection='Full ASM target MSE with stripe/brightness checks; never tiled target loss alone'),indent=2))


def validate():
    cfg=config();fx,fy=shifted.shifted_asm_frequency_grid(128,cfg['pitch_metres'])
    kwargs=dict(wavelength=cfg['wavelength_metres'],z=cfg['distance_metres'],pitch=cfg['pitch_metres'])
    checks={}
    for name,(inner,outer) in CASES.items():
        x=torch.linspace(-64,64,65537,dtype=torch.float64)
        w=weight(x,inner,outer,fixed_outer=name.endswith('_fixed'))
        assert float(w.min())>=0 and float(w.max())<=1
        assert bool(torch.all(w[1:]<=w[:-1]+1e-7))
        assert float(weight(torch.tensor(0.),inner,outer))==.5
        assert float(weight(torch.tensor(-inner),inner,outer))==1
        assert float(weight(torch.tensor(outer),inner,outer))==0
        m=mask_factory(name);total=torch.zeros_like(fx,dtype=torch.float32)
        for row in range(4):
            for col in range(4):
                total+=m(fx,fy,shift_x=(1-row)*64*cfg['pitch_metres'],
                         shift_y=(1-col)*64*cfg['pitch_metres'],**kwargs)
        assert total[0,0]==4
        mask=m(fx,fy,shift_x=.00064,shift_y=-.00128,**kwargs)
        transpose=m(fx,fy,shift_x=-.00128,shift_y=.00064,**kwargs).T
        torch.testing.assert_close(mask,transpose,rtol=0,atol=0)
        checks[name]=dict(dc_sum=float(total[0,0]),max_mask_sum=float(total.max()),
                          mask_range=[float(mask.min()),float(mask.max())],transpose_max_error=0)
        if name.endswith('_fixed'):
            positive=x[x>=0]
            np.testing.assert_array_equal(weight(positive,inner,outer,fixed_outer=True).numpy(),
                                          weight(positive,outer,outer).numpy())
            checks[name]['outer_curve_exactly_matches_centered_control']=True
        np.save(OUT/f'{name}_mask_sum.npy',torch.fft.fftshift(total).numpy())
    for delta in (8,16):
        g=torch.linspace(-80,80,65537,dtype=torch.float64)
        expected=(.5*(1-torch.sin(torch.pi*(g/delta).clamp(-1,1)/2))).float()
        np.testing.assert_allclose(weight(g,delta,delta).numpy(),expected.numpy(),rtol=0,atol=1e-7)
    # Differentiable input gradients with one non-interior patch.
    from optics.shifted_asm_patch import ShiftedASMPatchPropagator
    for name in CASES:
        phase=torch.zeros((16,16),requires_grad=True)
        with patch.object(shifted,'shifted_asm_bandlimit_mask',mask_factory(name)):
            m=ShiftedASMPatchPropagator(16,4,4,633e-9,.0003,1e-5,mask_type='soft',allow_partial=True)
            loss=m(torch.exp(1j*phase),-3,15).abs().square().sum();loss.backward()
        assert torch.isfinite(loss) and bool(torch.isfinite(phase.grad).all())
    (OUT/'mask_validation.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))


@torch.no_grad()
def auxiliary_forward():
    cfg=config();u=load_field(OUT/'source_snapshot');ref=full_model(cfg)(u)
    report={}
    for name in CASES:
        with patch.object(shifted,'shifted_asm_bandlimit_mask',mask_factory(name)):
            tiled=tile_model(cfg)(u)
        report[name]=dict(field_relative_error=float(torch.linalg.vector_norm(tiled-ref)/torch.linalg.vector_norm(ref)),
            intensity_mse_vs_full=float((tiled.abs().square()-ref.abs().square()).square().mean()))
    (OUT/'auxiliary_fixed_slm_forward.json').write_text(json.dumps(report,indent=2))


def run_case(name):
    cfg=config();dest=OUT/name
    mapping=dict(n='N',tile_size='TILE_SIZE',patch_size='PATCH_SIZE',pitch_metres='PITCH',
        wavelength_metres='WAVELENGTH',distance_metres='Z',pad_factor='PAD_FACTOR',bandlimit='BANDLIMIT',
        learning_rate='LR',use_learning_rate_schedule='USE_LEARNING_RATE_SCHEDULE',seed='SEED',
        full_evaluation_interval='FULL_EVAL_INTERVAL')
    for k,v in mapping.items():setattr(optimizer_example,v,cfg[k])
    optimizer_example.DEVICE='cpu';optimizer_example.NUM_ITERS=2000;optimizer_example.INITIAL_PHASE='zero'
    optimizer_example.MASK_TYPE='soft';optimizer_example.BOUNDARY_WEIGHT=.5
    optimizer_example.MASK_DELTA_PIXELS=CASES[name][0] if name.startswith('centered') else 16
    optimizer_example.TARGET_IMAGE_PATH=Path(cfg['target_image_path']);optimizer_example.OUTPUT_DIR=dest
    if not (dest/'run_config.json').exists():
        with patch.object(shifted,'shifted_asm_bandlimit_mask',mask_factory(name)):
            optimizer_example.main()
    experiment_profile=dict(name=name,actual_mask_type='centered_cos' if name.startswith('centered')
        else 'experimental_C1_warped_asymmetric_cos',inner_width_pixels=CASES[name][0],
        outer_width_pixels=CASES[name][1],boundary=.5,
        outer_curve_fixed_to_centered_control=name.endswith('_fixed'),
        reproduction='Use this experiment.py; no custom mask has been added to production optics.')
    (dest/'experiment_profile.json').write_text(json.dumps(experiment_profile,indent=2))
    u=load_field(dest);t=target(cfg)
    with torch.no_grad():
        full=full_model(cfg)(u)
        with patch.object(shifted,'shifted_asm_bandlimit_mask',mask_factory(name)):
            tiled=tile_model(cfg)(u)
    fi=full.abs().square().numpy();ti=tiled.abs().square().numpy()
    np.testing.assert_allclose(ti,np.load(dest/'reconstructed_A.npy'),rtol=2e-5,atol=3e-6)
    np.save(dest/'full_asm_intensity.npy',fi)
    edge=np.ones_like(fi,dtype=bool);edge[32:-32,32:-32]=False
    record=dict(profile=experiment_profile,primary_full_asm=metrics(fi,t),training_model_tiled=metrics(ti,t),
        secondary_field_error_on_own_slm=float(torch.linalg.vector_norm(tiled-full)/torch.linalg.vector_norm(full)),
        full_edge_mse=float(np.mean((fi[edge]-t[edge])**2)),full_edge_mean=float(fi[edge].mean()),
        target_edge_mean=float(t[edge].mean()),amplitude=float(np.load(dest/'optimized_amplitude.npy')))
    (dest/'evaluation.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true');parser.add_argument('--validate',action='store_true')
    parser.add_argument('--aux-forward',action='store_true');parser.add_argument('--case',choices=CASES)
    args=parser.parse_args();torch.set_num_threads(1)
    if args.prepare:prepare()
    if args.validate:validate()
    if args.aux_forward:auxiliary_forward()
    if args.case:run_case(args.case)
