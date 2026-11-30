"""Compare holograms at a fixed expected number of selections per tile."""
import argparse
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics.experiment_utils import scheduled_learning_rate
from optics.incoherent_sampling import masked_asm_step, tile_selection_mask
from optics.incoherent import (
    evaluate_reference_waves as evaluate, make_asm_incoherent_model, random_wavefronts_on_device as waves,
)
from utils.incoherent_checks import check_asm_masking
from utils.study_io import write_csv as write_rows
from optics.image_utils import load_target_intensity
from optics.phase_utils import make_initial_phase

N, T = 256, 64
SEED = 42
M_TRAIN = 30
WAVELENGTH = 633e-9
PITCH = 10e-6
ZH, Z1 = .03, .05

TILES = (N//T)**2
COUNTS = (8, 4, 2, 1)
CONDITIONS = {"full": (None, TILES)}
CONDITIONS.update({f"{plane}_{k}": (plane, k) for k in COUNTS for plane in ("phase", "amplitude")})
LR_START = .05
DEFAULT_EVAL_WAVEFRONTS = 300


def make_model(size, device):
    return make_asm_incoherent_model(
        size, device, wavelength=WAVELENGTH, pitch=PITCH, zh=ZH, z1=Z1,
    )


def run(out, device, expected_selections, eval_every, seed, eval_wavefronts=DEFAULT_EVAL_WAVEFRONTS):
    validation = check_asm_masking(device, make_model, waves)
    out.mkdir(parents=True, exist_ok=False)
    budgets = {name: expected_selections*TILES//count for name, (_, count) in CONDITIONS.items()}
    source_paths = (
        "example_inc/compare_asm_matched_tile_exposure.py",
        "example_inc/compare_asm_plane_subsampling.py",
        "example_inc/compare_incoherent_subsampling.py",
        "optics/propagation.py", "optics/incoherent.py",
        "optics/phase_utils.py", "optics/image_utils.py",
    )
    config = dict(
        n=N, t=T, total_tiles=TILES, expected_selections=expected_selections,
        conditions={name: {"plane": plane, "retained_tiles": count, "updates": budgets[name],
                           "training_intensity_gain": TILES/count}
                    for name, (plane, count) in CONDITIONS.items()},
        evaluation_interval_in_selections=eval_every,
        learning_rate={"name": "cosine", "start": LR_START, "end": 0,
                       "formula": "0.025 * (1+cos(pi*(update-1)/(budget-1)))"},
        optimizer="Adam, fused on CUDA, amplitude clamp [0,4], phase wrapped after updates",
        training="Both intervals conventional full ASM, omitted tile fields set to zero, "
                 "full-screen MSE after 16/k training intensity correction",
        evaluation="Full ASM at both intervals, full holograms, no gain, common held-out wavefronts",
        tile_sampling="Uniform, without replacement, first k of one sampled set of eight at each "
                      "global update shared by all paired conditions and training wavefronts",
        seeds={"phase":seed,"train_wavefronts":seed+1,"eval_wavefronts":seed+2,"tile":seed+4},
        wavefronts={"training_per_update":M_TRAIN,"evaluation":eval_wavefronts},
        optics={"wavelength_nm":WAVELENGTH*1e9,"pitch_um":PITCH*1e6,"z_h_mm":ZH*1e3,"z1_mm":Z1*1e3,
                "pad":2,"transfer_phase_dtype":"float32","field_dtype":"complex64","frequency_mask":"none"},
        target="Pepper red channel, maximum normalized to 1",
        validation=validation, python=platform.python_version(), torch=str(torch.__version__),
        cuda=torch.version.cuda, platform=platform.platform(),
        device=torch.cuda.get_device_name() if device=="cuda" else "CPU",
        driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],
                                       text=True).strip() if device=="cuda" else None,
        commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        source_sha256={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in source_paths},
    )
    (out/"config.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf-8")
    target = load_target_intensity(ROOT/"data/targets/pepper.tiff", N, device,
                                   channel="red", normalization="max")
    np.save(out/"target.npy",target.cpu().numpy())
    model = make_model(N,device)
    initial_phase = make_initial_phase(N,device,"random",seed=seed)
    params = {name:(torch.ones_like(initial_phase).requires_grad_(),initial_phase.clone().requires_grad_())
              for name in CONDITIONS}
    optimizers = {name:torch.optim.Adam(tensors,lr=LR_START,fused=True if device=="cuda" else None)
                  for name,tensors in params.items()}
    illum_rng = torch.Generator(device=device).manual_seed(seed+1)
    evaluation = waves(eval_wavefronts,N,torch.Generator(device=device).manual_seed(seed+2),device)
    sampling = random.Random(seed+4)
    accumulation = {name:target.new_zeros(()) for name in CONDITIONS}
    actual_counts = {k:[0]*TILES for k in (TILES,*COUNTS)}
    interval = {name:eval_every*TILES//count for name, (_,count) in CONDITIONS.items()}
    rows = []
    endpoints = {}
    started = time.perf_counter()

    def checkpoint(name, step, training_mean, rate):
        plane, k = CONDITIONS[name]
        result, mse = evaluate(model,params[name],evaluation,target)
        row = dict(condition=name,plane=plane or "full",retained_tiles=k,updates=step,
                   expected_selections=step*k//TILES,
                   training_mse_window_mean=training_mean,eval_mse=mse,learning_rate=rate,
                   mean_intensity=result.mean().item())
        rows.append(row)
        if step==budgets[name]:
            ordered = actual_counts[k]
            assert sum(ordered)==expected_selections*TILES
            endpoints[name] = {**row,"actual_tile_selections":ordered.copy()}
            images = {"intensity":result,"amplitude":params[name][0],"phase":params[name][1],
                      "difference":result-target}
            for label, image in images.items():
                if not torch.isfinite(image).all():
                    raise RuntimeError(f"Nonfinite final array for {name} {label}")
                np.save(out/f"{name}_{label}.npy",image.detach().cpu().numpy())
            print("finished",name,step,"MSE",mse,"elapsed",round(time.perf_counter()-started,1),
                  flush=True)

    for name in CONDITIONS:
        checkpoint(name,0,None,LR_START)
    write_rows(out/"history.csv",rows)

    for step in range(1,max(budgets.values())+1):
        incident = waves(M_TRAIN,N,illum_rng,device)
        drawn = sampling.sample(range(TILES),max(COUNTS))
        masks = {}
        axis = N//T
        for k in COUNTS:
            if step>expected_selections*TILES//k:
                continue
            ids = drawn[:k]
            for tile in ids:
                actual_counts[k][tile] += 1
            masks[k] = tile_selection_mask(ids, axis, T, device)
            if step==1:
                assert torch.count_nonzero(masks[k]).item()==k*T*T
        if step<=budgets["full"]:
            for tile in range(TILES):
                actual_counts[TILES][tile] += 1
        log = False
        for name,(plane,k) in CONDITIONS.items():
            budget = budgets[name]
            if step>budget:
                continue
            rate = scheduled_learning_rate(step - 1, LR_START, budget, use_schedule=True)
            amplitude, phase = params[name]
            opt = optimizers[name]
            opt.param_groups[0]["lr"] = rate
            loss, intensity = masked_asm_step(
                model, opt, amplitude, phase, incident, target,
                plane=plane, mask=masks.get(k), gain=TILES / k,
            )
            accumulation[name].add_(loss.detach())
            del loss,intensity
            if step%interval[name]==0:
                mean_training = (accumulation[name]/interval[name]).item()
                if not math.isfinite(mean_training):
                    raise RuntimeError(f"Nonfinite training MSE for {name} at {step}")
                checkpoint(name,step,mean_training,rate)
                accumulation[name].zero_()
                log = True
        if log:
            write_rows(out/"history.csv",rows)
        if step%1000==0:
            print("global update",step,"elapsed",round(time.perf_counter()-started,1),flush=True)

    if endpoints.keys()!=CONDITIONS.keys():
        raise RuntimeError("A condition failed to reach its expected selection budget")
    result = {"expected_selections":expected_selections,"seconds":time.perf_counter()-started,
              "conditions":endpoints}
    (out/"summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--expected-selections",type=int,default=2000)
    parser.add_argument("--eval-every",type=int,default=50,help="Evaluation interval in expected tile selections")
    parser.add_argument("--eval-wavefronts",type=int,default=DEFAULT_EVAL_WAVEFRONTS,
                        help="Number of held-out wavefronts shared by all evaluations")
    parser.add_argument("--seed",type=int,default=SEED)
    args = parser.parse_args()
    if args.eval_every<1 or args.expected_selections<1 or args.expected_selections%args.eval_every:
        parser.error("The selection budget must be positive and divisible by the evaluation interval")
    if args.eval_wavefronts<1:
        parser.error("The number of evaluation wavefronts must be positive")
    run(args.output,args.device,args.expected_selections,args.eval_every,args.seed,args.eval_wavefronts)
