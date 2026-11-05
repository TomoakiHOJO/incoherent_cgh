"""Mechanism probes: interference, reflection, and Nyquist endpoint ambiguity.

No production edits. Endpoint averaging is an experimental hypothesis only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import optics.shifted_asm as shifted
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum
from examples.investigate_random_patch2_stripes import full_model,load_input,target,metrics
from optics.image_utils import overlapping_patch_mse

OUT=ROOT/'outputs/stripe_mechanism_20261029'
BASE=ROOT/'outputs/spectral_regularization_inverse_20261029/zero_seed42_lambda0'
ORIGINAL=shifted.shifted_asm_bandlimit_mask
C=json.loads((BASE/'run_config.json').read_text())


def average_nyquist(fx,fy,**kw):
    """Average equivalent +/- Nyquist endpoint limits, separately by axis.

    For integer shifts the phase at +/-Nyquist is identical. Only mask weights
    differ. Interior FFT samples are unchanged. This is NOT a global taper.
    """
    m=fx.shape[0];idx=m//2
    a=ORIGINAL(fx,fy,**kw)
    if m%2:return a
    fxp=fx.clone();fxp[idx,:]*=-1
    fyp=fy.clone();fyp[:,idx]*=-1
    ar=ORIGINAL(fxp,fy,**kw);ac=ORIGINAL(fx,fyp,**kw);arc=ORIGINAL(fxp,fyp,**kw)
    b=a.clone();b[idx,:]=(a[idx,:]+ar[idx,:])/2
    b[:,idx]=(a[:,idx]+ac[:,idx])/2
    b[idx,idx]=(a[idx,idx]+ar[idx,idx]+ac[idx,idx]+arc[idx,idx])/4
    return b


def tile_model():
    return SequentialTiledShiftedAngularSpectrum(field_size=256,tile_size=64,
        wavelength=C['wavelength_metres'],z=C['distance_metres'],pitch=C['pitch_metres'],pad_factor=2,
        bandlimit=True,mask_type='soft',boundary_weight=.5,mask_delta_pixels=8)


def patch_model():
    return ShiftedASMPatchPropagator(field_size=256,tile_size=64,patch_size=64,
        wavelength=C['wavelength_metres'],z=C['distance_metres'],pitch=C['pitch_metres'],pad_factor=2,
        bandlimit=True,mask_type='soft',boundary_weight=.5,mask_delta_pixels=8,allow_partial=True)


def cfft(x):return np.fft.fftshift(np.fft.fft2(x))/x.size
def relative(a,b):return float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(b))


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():return
    paths=[*sorted((ROOT/'optics').glob('*.py')),*sorted((ROOT/'examples').glob('*.py')),BASE/'phase_hologram.npy']
    (OUT/'provenance.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2))
    (OUT/'plan.json').write_text(json.dumps(dict(
        hypotheses=['Nyquist row has a one-sided directional-mask ambiguity despite soft band edges',
            'Original mask can break row/column reflection covariance',
            'averaging equivalent +/- Nyquist endpoint masks can restore covariance',
            'If mechanism is relevant, unpenalized retraining with only this endpoint change reduces Full ASM stripes'],
        original_config=C,production_code_unchanged=True,
        caution='This is a quadrature/discrete symmetry diagnostic, not claimed as a literature-prescribed universal fix.'),indent=2))


@torch.no_grad()
def probes():
    full=full_model(C);tiled=tile_model();u=load_input(BASE);target_i=target(C)
    f=full(u);b=tiled(u)
    with patch.object(shifted,'shifted_asm_bandlimit_mask',average_nyquist):a=tiled(u)
    np.save(OUT/'baseline_full_field.npy',f.numpy());np.save(OUT/'baseline_tiled_field.npy',b.numpy())
    np.save(OUT/'baseline_endpoint_averaged_field.npy',a.numpy())
    report=dict(fixed_slm=dict(original_rel_error=relative(b,f),endpoint_averaged_rel_error=relative(a,f),
        full=metrics(f.abs().square().numpy(),target_i),original_tiled=metrics(b.abs().square().numpy(),target_i),
        endpoint_averaged_tiled=metrics(a.abs().square().numpy(),target_i)))
    # Directly check even-grid endpoint values for a one-tile row shift.
    grid=torch.tensor([[-.5/C['pitch_metres'],.5/C['pitch_metres']]],dtype=torch.float64)
    # mask API expects a square array, hence a 2x2 grid with same fy=0.
    fx=grid.repeat(2,1);fy=torch.zeros_like(fx)
    # Original half-period depends on work-grid size: use actual128 grids below.
    fx,fy=shifted.shifted_asm_frequency_grid(128,C['pitch_metres'])
    kw=dict(wavelength=C['wavelength_metres'],z=C['distance_metres'],pitch=C['pitch_metres'],
        shift_x=64*C['pitch_metres'],shift_y=0,mask_type='soft',mask_delta_pixels=8)
    mask=ORIGINAL(fx,fy,**kw);fxplus=fx.clone();fxplus[64,:]*=-1
    plus=ORIGINAL(fxplus,fy,**kw);avg=average_nyquist(fx,fy,**kw)
    report['one_tile_row_shift_nyquist_fy0']=dict(negative_limit=float(mask[64,0]),positive_limit=float(plus[64,0]),
        experimentally_averaged=float(avg[64,0]))
    interior=torch.ones_like(mask,dtype=torch.bool);interior[64,:]=False;interior[:,64]=False
    assert torch.equal(mask[interior],avg[interior])
    report['averaging_changes_only_nyquist_row_and_column']=True
    # Mirror symmetry on identical input fields, no target or training involved.
    rr=torch.arange(256)[:,None];cc=torch.arange(256)[None,:]
    generator=torch.Generator().manual_seed(42)
    inputs=dict(uniform=torch.ones((256,256),dtype=torch.complex64),
        alternating_rows=((-1.)**rr).expand(256,256).to(torch.complex64),
        alternating_columns=((-1.)**cc).expand(256,256).to(torch.complex64),
        random_phase=torch.exp(2j*torch.pi*torch.rand((256,256),generator=generator)),saved_slm=u)
    report['reflection']={}
    for name,v in inputs.items():
        normal=dict(full=full(v),original=tiled(v))
        with patch.object(shifted,'shifted_asm_bandlimit_mask',average_nyquist):normal['averaged']=tiled(v)
        np.save(OUT/f'{name}_original_field.npy',normal['original'].numpy())
        np.save(OUT/f'{name}_averaged_field.npy',normal['averaged'].numpy())
        np.save(OUT/f'{name}_full_field.npy',normal['full'].numpy())
        values={}
        for axis in (0,1):
            flipped=v.flip((axis,));ff=full(flipped);bb=tiled(flipped)
            with patch.object(shifted,'shifted_asm_bandlimit_mask',average_nyquist):aa=tiled(flipped)
            values[f'axis{axis}']=dict(full=relative(ff,normal['full'].flip((axis,))),
                original=relative(bb,normal['original'].flip((axis,))),averaged=relative(aa,normal['averaged'].flip((axis,))))
        values['forward_rel_errors']=dict(original=relative(normal['original'],normal['full']),averaged=relative(normal['averaged'],normal['full']))
        report['reflection'][name]=values
    # Exact coherent decomposition: chosen input band and its complement.
    k=torch.fft.fftfreq(256)*256;ky,kx=torch.meshgrid(k,k,indexing='ij')
    band=(ky.abs()>=126)&(kx.abs()<=24)
    uh=torch.fft.ifft2(torch.fft.fft2(u)*band);ul=u-uh
    report['interference']={}
    for name,model in [('full',full),('tiled',tiled)]:
        lo=model(ul);hi=model(uh);whole=model(u)
        il=lo.abs().square();ih=hi.abs().square();cross=2*(lo*hi.conj()).real
        torch.testing.assert_close(il+ih+cross,whole.abs().square(),atol=2e-6,rtol=2e-5)
        components=dict(low_only=il.numpy(),high_only=ih.numpy(),cross=cross.numpy(),whole=whole.abs().square().numpy())
        for key,value in components.items():np.save(OUT/f'{name}_interference_{key}.npy',value)
        coefficients={key:cfft(value)[0,142] for key,value in components.items()}
        cross_vs_whole={key:dict(real=float(value.real),imag=float(value.imag),magnitude=float(abs(value)),
            projection_fraction=float(np.real(value*np.conj(coefficients['whole']))/abs(coefficients['whole'])**2)) for key,value in coefficients.items()}
        report['interference'][name]=dict(at_output_intensity_bin_minus128_plus14=cross_vs_whole,
            image_metrics=metrics(components['whole'],target_i))
    (OUT/'probes.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


def gradients(samples):
    phi=torch.from_numpy(np.load(BASE/'phase_hologram.npy')).requires_grad_()
    amp=float(np.load(BASE/'optimized_amplitude.npy'));target_t=torch.from_numpy(target(C))
    k=torch.fft.fftfreq(256)*256;ky,kx=torch.meshgrid(k,k,indexing='ij');band=(ky.abs()>=126)&(kx.abs()<=24)
    unit=torch.exp(1j*phi);r=torch.fft.fft2(unit).abs().square()[band].sum()/256**4
    gr=torch.autograd.grad(r,phi)[0];direction=gr/gr.norm()
    pred=full_model(C)(amp*torch.exp(1j*phi)).abs().square();loss=(pred-target_t).square().mean()
    gf=torch.autograd.grad(loss,phi)[0]
    q=(64/319)**2;pm=patch_model();gen=random.Random(42)
    values=[];gmean=torch.zeros_like(phi)
    for index in range(samples):
        top,left=gen.randint(-63,255),gen.randint(-63,255)
        pred=pm(amp*torch.exp(1j*phi),top,left).abs().square()
        loss=overlapping_patch_mse(pred,target_t,top,left)
        gp=torch.autograd.grad(loss,phi)[0]/q
        values.append(float((gp*direction).sum()));gmean+=gp/samples
    vals=np.array(values)
    report=dict(samples=samples,normalization='patch loss gradient divided by exact uniform inclusion probability (64/319)^2',
        direction='unit gradient of input-band power R; positive directional derivative means reducing R decreases loss',
        full_loss_directional_derivative=float((gf*direction).sum()),
        mean_patch_loss_directional_derivative=float(vals.mean()),standard_error=float(vals.std(ddof=1)/np.sqrt(samples)),
        mean_patch_full_gradient_cosine=float((gf*gmean).sum()/(gf.norm()*gmean.norm())),
        full_gradient_norm=float(gf.norm()),mean_patch_gradient_norm=float(gmean.norm()))
    np.save(OUT/'patch_directional_derivatives.npy',vals)
    (OUT/'gradient_probe.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


def train(initialization='zero',seed=42):
    from examples import inverseAwithtile_random_patch2 as e
    dest=OUT/f'train_endpoint_average_{initialization}_seed{seed}'
    fields=dict(n='N',tile_size='TILE_SIZE',patch_size='PATCH_SIZE',pitch_metres='PITCH',wavelength_metres='WAVELENGTH',
        distance_metres='Z',pad_factor='PAD_FACTOR',bandlimit='BANDLIMIT',learning_rate='LR',use_learning_rate_schedule='USE_LEARNING_RATE_SCHEDULE',full_evaluation_interval='FULL_EVAL_INTERVAL')
    for key,attr in fields.items():setattr(e,attr,C[key])
    e.DEVICE='cpu';e.NUM_ITERS=2000;e.INITIAL_PHASE=initialization;e.SEED=seed;e.MASK_TYPE='soft';e.MASK_DELTA_PIXELS=8;e.BOUNDARY_WEIGHT=.5
    e.TARGET_IMAGE_PATH=Path(C['target_image_path']);e.OUTPUT_DIR=dest
    if not (dest/'run_config.json').exists():
        with patch.object(shifted,'shifted_asm_bandlimit_mask',average_nyquist):e.main()
    u=load_input(dest)
    with torch.no_grad():
        full=full_model(C)(u).abs().square().numpy()
        with patch.object(shifted,'shifted_asm_bandlimit_mask',average_nyquist):tiled=tile_model()(u).abs().square().numpy()
    np.testing.assert_allclose(tiled,np.load(dest/'reconstructed_A.npy'),atol=3e-6,rtol=2e-5)
    np.save(dest/'full_asm_intensity.npy',full)
    report=dict(initial_phase=initialization,seed=seed,penalty=0,mask_change='Only Nyquist row/column endpoint average, interior bit-identical',
        primary_full=metrics(full,target(C)),secondary_tiled=metrics(tiled,target(C)),amplitude=float(np.load(dest/'optimized_amplitude.npy')))
    (dest/'evaluation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--probes',action='store_true');parser.add_argument('--gradients',type=int)
    parser.add_argument('--train',action='store_true');parser.add_argument('--initial-phase',default='zero',choices=['zero','random'])
    parser.add_argument('--seed',type=int,default=42);a=parser.parse_args();torch.set_num_threads(1)
    if a.prepare:prepare()
    if a.probes:probes()
    if a.gradients:gradients(a.gradients)
    if a.train:train(a.initial_phase,a.seed)
