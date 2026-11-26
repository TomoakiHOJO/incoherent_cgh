"""Separate propagation-mask and optimization effects on saved patch2 stripes."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics.image_utils import load_target_intensity
from optics.image_utils import overlapping_patch_mse
from optics.propagation import AngularSpectrum
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum

OUT = ROOT/"outputs/investigate_random_patch2_stripes_20261028"
SOURCE = ROOT/"outputs/inverseAwithtile_random_patch2"
WIDTHS = (1., 2., 4., 8., 12., 16., 24., 32., 48.)


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    snapshot = OUT/"source_snapshot"
    if snapshot.exists(): return
    hashes = {str(p): sha(p) for p in SOURCE.iterdir() if p.is_file()}
    shutil.copytree(SOURCE, snapshot)
    original_image = ROOT/"outputs/tiled_shifted_asm/version_1/comparison_pepper.png"
    shutil.copy2(original_image, OUT/"original_comparison_pepper.png")
    cfg = json.loads((snapshot/"run_config.json").read_text())
    sources = [*sorted((ROOT/"optics").glob("*.py")),
               ROOT/"examples/inverseAwithtile_random_patch.py",
               ROOT/"examples/inverseAwithtile_random_patch2.py", Path(cfg["target_image_path"])]
    (OUT/"provenance.json").write_text(json.dumps(dict(
        original_output_sha256=hashes, code_and_target_sha256={str(p): sha(p) for p in sources}), indent=2))
    (OUT/"plan.json").write_text(json.dumps(dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(), source_config=cfg,
        fixed_slm_soft_widths=WIDTHS, training_widths=(8, 16, 24, 32),
        random_initialization_control_width=16,
        training="same original physical settings, seed, 2000 steps, fixed learning rate; CPU threads=1",
        primary_metrics=["raw intensity MSE vs target", "horizontal near-Nyquist residual MSE"],
        horizontal_near_nyquist_band="abs(row FFT bin)>=112 and abs(column FFT bin)<=32 on 256 grid",
        warning="This band is an image-space residual diagnostic, not the BL-ASM mask boundary.",
        hypotheses=["propagation mask directly creates stripes", "optimizer learns mask-model mismatch",
                    "Full ASM float32 transfer phase", "initial phase zero versus random"]), indent=2))


def load_config(): return json.loads((OUT/"source_snapshot/run_config.json").read_text())


def load_input(folder):
    phase = torch.from_numpy(np.load(folder/"phase_hologram.npy")).float()
    amplitude = float(np.load(folder/"optimized_amplitude.npy"))
    return amplitude*torch.exp(1j*phase)


def target(cfg):
    return load_target_intensity(cfg["target_image_path"], cfg["n"], "cpu", channel="red", normalization=None).numpy()


def metrics(intensity, target_i):
    error = intensity.astype(np.float64)-target_i.astype(np.float64)
    n = error.shape[0]
    spectrum = np.fft.fftshift(np.fft.fft2(error))
    power = abs(spectrum)**2/n**4
    ky, kx = np.meshgrid(np.arange(-n//2, n//2), np.arange(-n//2, n//2), indexing="ij")
    horizontal = (abs(ky)>=112)&(abs(kx)<=32)
    vertical = (abs(kx)>=112)&(abs(ky)<=32)
    total = float(np.mean(error**2))
    np.testing.assert_allclose(power.sum(), total, rtol=1e-12)
    return dict(mse=total, horizontal_nyquist_mse=float(power[horizontal].sum()),
                vertical_nyquist_mse=float(power[vertical].sum()),
                horizontal_band_fraction=float(power[horizontal].sum()/total),
                mean=float(intensity.mean()), maximum=float(intensity.max()))


def full_model(cfg):
    return AngularSpectrum(SimpleNamespace(nx=cfg["n"], ny=cfg["n"], lambdas=cfg["wavelength_metres"]),
                           cfg["distance_metres"], cfg["pitch_metres"], cfg["pitch_metres"],
                           pad_factor=cfg["pad_factor"])


def tile_model(cfg, width=None, mask_type="soft"):
    return SequentialTiledShiftedAngularSpectrum(
        field_size=cfg["n"], tile_size=cfg["tile_size"], wavelength=cfg["wavelength_metres"],
        z=cfg["distance_metres"], pitch=cfg["pitch_metres"], pad_factor=cfg["pad_factor"],
        bandlimit=cfg["bandlimit"], mask_type=mask_type, boundary_weight=.5,
        mask_delta_pixels=16 if width is None else width)


@torch.no_grad()
def fixed_sweep():
    cfg=load_config(); u=load_input(OUT/"source_snapshot"); t=target(cfg)
    dest=OUT/"fixed_slm"; dest.mkdir(exist_ok=True)
    reference=full_model(cfg)(u); full=reference.abs().square().numpy()
    np.save(dest/"target.npy", t); np.save(dest/"full_intensity.npy", full)
    np.save(dest/"input_field.npy", u.numpy())
    # Existing full ASM numerical control: same padding/crop, double precision H phase.
    m=cfg["n"]*cfg["pad_factor"]; offset=(m-cfg["n"])//2
    f=torch.fft.fftfreq(m, d=cfg["pitch_metres"], dtype=torch.float64)
    fx,fy=torch.meshgrid(f,f,indexing="ij")
    fz=(cfg["wavelength_metres"]**-2-fx.square()-fy.square()).clamp_min(0).sqrt()
    h=torch.exp(2j*torch.pi*cfg["distance_metres"]*fz).to(torch.complex64)
    padded=torch.zeros((m,m),dtype=u.dtype); padded[offset:offset+cfg['n'],offset:offset+cfg['n']]=u
    precise=torch.fft.ifft2(torch.fft.fft2(padded)*h)[offset:offset+cfg['n'],offset:offset+cfg['n']]
    precise_i=precise.abs().square().numpy();np.save(dest/"full_float64_phase_intensity.npy",precise_i)
    report=dict(full=metrics(full,t), full_float64_phase=metrics(precise_i,t), widths={})
    for width in WIDTHS:
        i=tile_model(cfg,width)(u).abs().square().numpy()
        np.save(dest/f"soft_{width:g}_intensity.npy", i)
        report["widths"][str(width)]=metrics(i,t)
    hard=tile_model(cfg,mask_type="hard")(u).abs().square().numpy()
    np.save(dest/"hard_half_intensity.npy",hard); report['hard_half']=metrics(hard,t)
    saved=np.load(OUT/"source_snapshot/reconstructed_A.npy")
    np.testing.assert_allclose(np.load(dest/"soft_16_intensity.npy"),saved,rtol=2e-5,atol=3e-6)
    (dest/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


def train(width, initialization):
    from examples import inverseAwithtile_random_patch2 as experiment
    cfg=load_config()
    names=dict(n="N",tile_size="TILE_SIZE",patch_size="PATCH_SIZE",pitch_metres="PITCH",
               wavelength_metres="WAVELENGTH",distance_metres="Z",pad_factor="PAD_FACTOR",
               bandlimit="BANDLIMIT",boundary_weight="BOUNDARY_WEIGHT",num_iters="NUM_ITERS",
               learning_rate="LR",use_learning_rate_schedule="USE_LEARNING_RATE_SCHEDULE",seed="SEED",
               full_evaluation_interval="FULL_EVAL_INTERVAL")
    for k,v in names.items():setattr(experiment,v,cfg[k])
    experiment.DEVICE="cpu";experiment.INITIAL_PHASE=initialization
    experiment.MASK_TYPE="soft";experiment.MASK_DELTA_PIXELS=width
    experiment.TARGET_IMAGE_PATH=Path(cfg['target_image_path'])
    dest=OUT/f"train_{initialization}_delta_{width:g}"
    experiment.OUTPUT_DIR=dest
    if not (dest/"run_config.json").exists():experiment.main()
    u=load_input(dest);t=target(cfg)
    with torch.no_grad():
        full=full_model(cfg)(u).abs().square().numpy()
        tiled=tile_model(cfg,width)(u).abs().square().numpy()
    saved=np.load(dest/"reconstructed_A.npy")
    np.testing.assert_allclose(tiled,saved,rtol=2e-5,atol=3e-6)
    np.save(dest/"full_intensity.npy",full)
    result=dict(width=width,initialization=initialization,full=metrics(full,t),tiled=metrics(tiled,t))
    (dest/"analysis_metrics.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


@torch.no_grad()
def ablation_controls():
    """Diagnostic input notch; not a phase-only correction to the hologram."""
    cfg=load_config();u=load_input(OUT/'source_snapshot');t=target(cfg)
    ky,kx=np.meshgrid(np.arange(-128,128),np.arange(-128,128),indexing='ij')
    spectrum=np.fft.fftshift(np.fft.fft2(u.numpy()))
    report={};narrow_input=None
    for name,band in [('row_nyquist_narrow',(abs(ky)>=126)&(abs(kx)<=24)),
                      ('row_nyquist_broad',(abs(ky)>=112)&(abs(kx)<=32))]:
        cut=spectrum.copy();cut[band]=0
        value=torch.from_numpy(np.fft.ifft2(np.fft.ifftshift(cut)).astype(np.complex64))
        if name=='row_nyquist_narrow':narrow_input=value
        intensity=full_model(cfg)(value).abs().square().numpy()
        report[name]=metrics(intensity,t)
        report[name]['removed_input_spectral_power_fraction']=float(
            (abs(spectrum[band])**2).sum()/(abs(spectrum)**2).sum())
        np.save(OUT/'fixed_slm'/f'ablation_{name}_intensity.npy',intensity)
    (OUT/'fixed_slm/input_notch_ablation_metrics.json').write_text(json.dumps(report,indent=2))
    p=cfg['patch_size'];g=random.Random(4242)
    positions=[(g.randint(1-p,cfg['n']-1),g.randint(1-p,cfg['n']-1)) for _ in range(512)]
    model=ShiftedASMPatchPropagator(cfg['n'],cfg['tile_size'],p,cfg['wavelength_metres'],
        cfg['distance_metres'],cfg['pitch_metres'],pad_factor=cfg['pad_factor'],
        mask_type='soft',mask_delta_pixels=16,allow_partial=True)
    target_tensor=torch.from_numpy(t)
    losses=np.array([[float(overlapping_patch_mse(model(w,r,c).abs().square(),target_tensor,r,c))
                      for w in (u,narrow_input)] for r,c in positions])
    difference=losses[:,1]-losses[:,0]
    patch_report=dict(samples=512,sampling_seed=4242,
        original_mean_patch_loss=float(losses[:,0].mean()),notched_mean_patch_loss=float(losses[:,1].mean()),
        paired_mean_change=float(difference.mean()),
        paired_mean_change_standard_error=float(difference.std(ddof=1)/np.sqrt(len(difference))),
        notched_input_is_phase_only=False)
    (OUT/'fixed_slm/patch_objective_notch_control.json').write_text(json.dumps(patch_report,indent=2))
    np.save(OUT/'fixed_slm/notch_control_sample_origins.npy',np.array(positions))
    print(json.dumps(dict(input_ablation=report,patch_objective=patch_report),indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--fixed-sweep',action='store_true')
    parser.add_argument('--ablation',action='store_true')
    parser.add_argument('--train-delta',type=float)
    parser.add_argument('--initialization',choices=['zero','random'],default='zero')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.prepare:prepare()
    if args.fixed_sweep:fixed_sweep()
    if args.ablation:ablation_controls()
    if args.train_delta is not None:train(args.train_delta,args.initialization)
