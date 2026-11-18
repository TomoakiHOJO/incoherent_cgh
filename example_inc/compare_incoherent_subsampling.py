"""Compare full and half-tile incoherent CGH training with all-tile evaluation."""
import argparse
import csv
import hashlib
import json
import math
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from examples.inverseAwithtile_random_patch2 import select_random_patch
from optics.image_utils import load_target_intensity
from optics.incoherent import projected_step, screen_mse_terms
from optics.incoherent_subsampled import SubsampledIncoherentPropagation
from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.phase_utils import make_initial_phase

N,T=256,64
MODES=("full","phase_half","amplitude_half")
M_TRAIN=30
M_EVAL=120
INTERVAL=100
MIN_STEPS=1200
SEED=42
SCALE=((N+T-1)/N)**2


def cuda_sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def waves(count, n, generator, device):
    return torch.exp(2j*torch.pi*torch.rand((count,n,n),generator=generator,device=device))


def check_optical_match(device):
    n,t=16,8
    generator=torch.Generator(device=device).manual_seed(93)
    illumination=waves(3,n,generator,device)
    fast=SubsampledIncoherentPropagation(n,t,633e-9,1e-5,.03,.05).to(device)
    options=dict(field_size=n,tile_size=t,wavelength=633e-9,pitch=1e-5,pad_factor=2,
        bandlimit=True, mask_type="soft",mask_delta_pixels=16,nyquist_average=True,
        transfer_phase_dtype=torch.float32,execution_mode="memory")
    zh=IncoherentTilePropagation(z=.03,**options).to(device)
    screen=IncoherentTilePropagation(z=.05,**options).to(device)
    phase=make_initial_phase(n,device,"random",seed=23)
    initial_amp=torch.rand((n,n),device=device,generator=generator)+.5
    result={}
    for which in MODES:
        active=torch.tensor([0,2],device=device)
        for origin in (None,(-2,5)):
            def params():
                return initial_amp.clone().requires_grad_(), phase.clone().requires_grad_()
            amp,phi=params()
            a,p=params()
            mask=torch.zeros_like(a)
            for i in (0,2):
                mask[zh.windows[i]]=1.
            u=zh(a*illumination*(mask if which=="amplitude_half" else 1.))
            u=u*torch.exp(1j*p)*(mask if which=="phase_half" else 1.)
            expected=(screen(u) if origin is None else screen(u,*origin)).abs().square().mean(0)
            actual=fast(amp,phi,illumination,origin=origin,
                        amplitude_tiles=active if which=="amplitude_half" else None,
                        phase_tiles=active if which=="phase_half" else None)
            ag=torch.autograd.grad(actual.square().mean(),(amp,phi))
            eg=torch.autograd.grad(expected.square().mean(),(a,p))
            for x,y in zip((actual,*ag),(expected,*eg)):
                torch.testing.assert_close(x,y,atol=1e-7,rtol=8e-5)
            result[f"{which}:{origin}"]=[float((x-y).abs().max().detach())
                                         for x,y in zip((actual,*ag),(expected,*eg))]
    return result


@torch.no_grad()
def evaluate(model, params, reference_waves, target):
    prediction=target.new_zeros(target.shape)
    for batch in reference_waves.split(M_TRAIN):
        prediction.add_(model(*params, batch),alpha=len(batch)/len(reference_waves))
    mse=(prediction-target).square().mean()
    if not torch.isfinite(mse):
        raise RuntimeError("Evaluation MSE is nonfinite")
    return prediction,mse.item()


def plateau(values):
    # Compare adjacent 300-update windows on a fixed held-out full-screen set.
    if len(values)<7:
        return False
    previous=np.mean(values[-6:-3])
    recent=np.mean(values[-3:])
    return bool(abs(recent-previous)/max(previous,1e-12)<.01
                and np.ptp(values[-3:])/max(recent,1e-12)<.02)


def write_rows(path, rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main(out,max_steps,device,compensate,learning_rate=.05,refine_from=None):
    modes=MODES[1:] if compensate and refine_from is None else MODES
    restart_seed_offset=1000 if refine_from is not None else 0
    out.mkdir(parents=True,exist_ok=False)
    validation=check_optical_match(device)
    print("optical validation",validation,flush=True)
    model=SubsampledIncoherentPropagation(N,T,633e-9,1e-5,.03,.05).to(device)
    target=load_target_intensity(ROOT/"data/targets/pepper.tiff",N,device,channel="red",normalization="max")
    initial=make_initial_phase(N,device,"random",seed=SEED)
    params={key:(torch.ones_like(initial).requires_grad_(),initial.clone().requires_grad_()) for key in modes}
    if refine_from is not None:
        raw_path,compensated_path=refine_from
        with torch.no_grad():
            for key, tensors in params.items():
                result_path=raw_path if key=="full" else compensated_path
                for name,tensor in zip(("amplitude","phase"),tensors):
                    saved=np.load(result_path/f"{key}_final_{name}.npy")
                    tensor.copy_(torch.as_tensor(saved,device=device))
    opts={key:torch.optim.Adam(params[key],lr=learning_rate,fused=True if device=="cuda" else None) for key in modes}
    wave_rng=torch.Generator(device=device).manual_seed(SEED+1+restart_seed_offset)
    eval_rng=torch.Generator(device=device).manual_seed(SEED+2)
    patch_rng=random.Random(SEED+3+restart_seed_offset)
    sample_rng=random.Random(SEED+4+restart_seed_offset)
    reference=waves(M_EVAL,N,eval_rng,device)
    best={key:math.inf for key in modes}
    rows=[]
    train_rows=[]
    stop="max_steps"
    cuda_sync(device)
    started=time.perf_counter()
    def checkpoint(step):
        for key in modes:
            prediction,mse=evaluate(model,params[key],reference,target)
            row=dict(step=step,mode=key,full_mse=mse,psnr_db=-10*math.log10(mse),
                     mean_intensity=prediction.mean().item(),amplitude_mean=params[key][0].mean().item(),
                     amplitude_at_max_fraction=params[key][0].eq(4.).float().mean().item())
            rows.append(row)
            image=prediction.detach().cpu().numpy()
            np.save(out/f"{key}_final_intensity.npy",image)
            if mse<best[key]:
                best[key]=mse
                np.save(out/f"{key}_best_intensity.npy",image)
                for name,tensor in zip(("amplitude","phase"),params[key]):
                    np.save(out/f"{key}_best_{name}.npy",tensor.detach().cpu().numpy())
        write_rows(out/"evaluation.csv",rows)
        write_rows(out/"training_intervals.csv",train_rows) if train_rows else None
        all_plateau={k:plateau([r["full_mse"] for r in rows if r["mode"]==k]) for k in modes}
        print("checkpoint",step,[(r["mode"],round(r["full_mse"],6)) for r in rows[-len(modes):]],
              all_plateau, round(time.perf_counter()-started,2),flush=True)
        return all_plateau
    np.save(out/"target.npy",target.detach().cpu().numpy())
    config=dict(n=N,t=T,total_tiles=(N//T)**2,kept_half=(N//T)**2//2,
        modes=modes,seed=SEED,train_seed=SEED+1+restart_seed_offset,eval_seed=SEED+2,
        patch_seed=SEED+3+restart_seed_offset,subset_seed=SEED+4+restart_seed_offset,
        device=device, platform=platform.platform(), python=platform.python_version(),
        torch=torch.__version__,cuda=torch.version.cuda,
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
            "optics/incoherent_subsampled.py","optics/incoherent_tile_propagation.py","optics/shifted_asm.py","example_inc/compare_incoherent_subsampling.py")},
        gpu=torch.cuda.get_device_name() if device=="cuda" else None,driver=subprocess.check_output(
            ["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip() if device=="cuda" else None,
        zh_m=.03,z1_m=.05,wavelength_nm=633,pitch_um=10,padding=2,transfer_phase_dtype="float32",
        field_dtype="complex64",mask="soft 16 pixels, Nyquist endpoint averaging",
        optimizer=f"Adam lr={learning_rate}; projection A in [0,4], phase mod 2pi; dense moments can move inactive tiles",
        refine_from=[{
            "source_folder": p.name,
            "steps": json.loads((p/"summary.json").read_text())["steps"],
            "adam_state": "new",
        } for p in refine_from] if refine_from is not None else None,
        train_wavefronts=M_TRAIN,eval_wavefronts=M_EVAL,eval_interval=INTERVAL,
        max_steps=max_steps,minimum_before_stop=MIN_STEPS,target="pepper red max-normalized",
        sampling="C random partial output, same position for all modes; same subset across all waves within one update",
        compensation=("half-tile training intensity multiplied by one over retained fraction; no gain applied at evaluation"
                      if compensate else "none for sampling input planes; standard C loss coverage correction only"),
        stopping="each mode: change below 1% between means of prior 3 and latest 3 full MSE checkpoints and range of latest 3 below 2%; eligible after minimum",
        evaluation="all amplitude and phase tiles, full screen, same 120 held-out wavefronts")
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n")
    state=checkpoint(0)
    accum={key:0. for key in modes}
    for step in range(1,max_steps+1):
        illumination=waves(M_TRAIN,N,wave_rng,device)
        origin=select_random_patch(N,T,patch_rng)
        indices=torch.tensor(sorted(sample_rng.sample(range(model.count),model.count//2)),device=device)
        for key in modes:
            opt=opts[key]
            opt.zero_grad(set_to_none=True)
            prediction=model(*params[key],illumination,origin=origin,
                amplitude_tiles=indices if key=="amplitude_half" else None,
                phase_tiles=indices if key=="phase_half" else None)
            if compensate and key!="full":
                prediction=prediction*2
            loss=screen_mse_terms(prediction,target,origin,scale=SCALE)[0]
            loss.backward()
            projected_step(opt,*params[key])
            accum[key]=accum[key]+loss.detach()
            del loss,prediction
        if step%INTERVAL==0:
            for key in modes:
                train_rows.append(dict(step=step,mode=key,mean_training_patch_mse=(accum[key]/INTERVAL).item()))
                accum[key]=0.
            state=checkpoint(step)
            if step>=MIN_STEPS and all(state.values()):
                stop="plateau"
                break
    for key in modes:
        for name,tensor in zip(("amplitude","phase"),params[key]):
            np.save(out/f"{key}_final_{name}.npy",tensor.detach().cpu().numpy())
    summary=dict(steps=step,stop=stop,plateau=state,validation=validation,
                 seconds=time.perf_counter()-started,modes={key:{
                     "best":min((r for r in rows if r["mode"]==key),key=lambda r:r["full_mse"]),
                     "final":next(r for r in rows[-len(modes):] if r["mode"]==key),
                     "last_six_mse":[r["full_mse"] for r in rows if r["mode"]==key][-6:]
                 } for key in modes})
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("complete",json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--compensate-intensity",action="store_true",
                        help="Run the two half-tile conditions with training intensity multiplied by two")
    parser.add_argument("--max-steps",type=int,default=4000)
    parser.add_argument("--learning-rate",type=float,default=.05)
    parser.add_argument("--refine-from",type=Path,nargs=2,metavar=("FULL_RUN","COMPENSATED_RUN"),
                        help="Resume holograms with fresh Adam state and new training samples")
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=parser.parse_args()
    if args.max_steps<INTERVAL or args.max_steps%INTERVAL:
        parser.error("max steps must be a positive multiple of the evaluation interval")
    if args.refine_from is not None and not args.compensate_intensity:
        parser.error("--refine-from requires --compensate-intensity")
    if not math.isfinite(args.learning_rate) or args.learning_rate<=0:
        parser.error("learning rate must be positive and finite")
    main(args.output,args.max_steps,args.device,args.compensate_intensity,args.learning_rate,args.refine_from)
