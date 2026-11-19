"""GPU update time and memory for five optical models with tilewise Adam."""
import csv
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.inverseAwithtile_random_patch2 import select_random_patch
from optics.image_utils import load_target_intensity, overlapping_patch_mse
from optics.incoherent import RandomTiledWavefrontReplay, projected_step, screen_mse_terms
from optics.phase_utils import make_initial_phase
from optics.tilewise_cgh import CoherentTilewiseUpdate, IncoherentTilewiseUpdate

MODES = {"coh_asm": ("asm",), "coh_c": ("c",),
         "inc_asm_asm": ("asm","asm"), "inc_asm_c": ("asm","c"), "inc_tiled_c": ("tiled","c")}
CASES = ((512,128),(512,256),(512,512),(1024,256),(1024,512),(2048,512))
UPDATES = 5
WARMUP = 2
M = 4


def make(n,t,mode,device):
    phase = make_initial_phase(n,device,"random",seed=42)
    target = load_target_intensity(ROOT/"data/targets/pepper.tiff",n,device,channel="red",normalization="max")
    if len(MODES[mode]) == 1:
        alpha = torch.zeros((),dtype=torch.float32,device=device)
        return CoherentTilewiseUpdate(phase,alpha,target,t,*MODES[mode])
    return IncoherentTilewiseUpdate(
        torch.ones_like(phase),phase,target,t,*MODES[mode],
        gradient_storage="device" if mode == "inc_asm_asm" else "host",
    )


def run(n,t,mode):
    model=make(n,t,mode,"cuda")
    coherent=len(MODES[mode])==1
    patch=MODES[mode][-1]=="c"
    generator = torch.Generator().manual_seed(43)
    patch_rng = random.Random(45)
    rows=[]
    torch.cuda.synchronize()
    for step in range(WARMUP+UPDATES):
        stage_ms=[]
        stage_peak=[]
        origin=select_random_patch(n,t,patch_rng) if patch else None
        def measure(fn,*args):
            torch.cuda.reset_peak_memory_stats()
            now=time.perf_counter()
            result=fn(*args)
            torch.cuda.synchronize()
            stage_ms.append((time.perf_counter()-now)*1000)
            stage_peak.append(torch.cuda.max_memory_allocated())
            return result
        if coherent:
            loss,residual=measure(model.forward,origin)
            measure(model.backward,origin,residual)
            del residual
            measure(model.adam.apply)
        else:
            source=RandomTiledWavefrontReplay(M,n,generator,tile_size=t,generate_on_device=True)
            loss,residual=measure(model.forward,origin,source)
            gradients=measure(model.backward,origin,source,residual)
            del residual
            measure(model.update,gradients)
            del gradients
        if step>=WARMUP:
            rows.append(dict(n=n,t=t,method=mode,step=step+1,loss=loss.item(),
                forward_ms=stage_ms[0],backward_ms=stage_ms[1],adam_ms=stage_ms[2],
                total_ms=sum(stage_ms),forward_peak_bytes=stage_peak[0],
                backward_peak_bytes=stage_peak[1],adam_peak_bytes=stage_peak[2],
                peak_bytes=max(stage_peak)))
        del loss
    assert all(parameter.grad is None for parameter in model.adam.parameters)
    return dict(n=n,t=t,mode=mode,rows=rows,time_ms={k:statistics.fmean(r[k+"_ms"] for r in rows)
        for k in ("forward","backward","adam","total")},peak_mib=max(r["peak_bytes"] for r in rows)/2**20)


def validate(device):
    result={}
    for mode in MODES:
        n,t=16,8
        obj=make(n,t,mode,device)
        params=[x.clone().requires_grad_() for x in obj.adam.parameters]
        opt=torch.optim.Adam(params,lr=obj.adam.rate,fused=device=="cuda")
        origin=(2,-1) if MODES[mode][-1]=="c" else None
        scale=((n+t-1)/n)**2 if origin is not None else 1.
        rng=torch.Generator().manual_seed(43)
        max_loss=max_param=max_m=max_v=0.
        coherent=len(MODES[mode])==1
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            if coherent:
                phase,alpha=params
                field=alpha.exp()*torch.exp(1j*phase)
                if origin is None:
                    expected=(obj.asm(field).abs().square()-obj.target).square().mean()
                else:
                    p=obj.patch.propagation
                    # Recompute path uses the same fp32 H construction.
                    expected=overlapping_patch_mse(p(field,*origin,base_transfer=obj.patch.base_transfer).abs().square(),obj.target,*origin)
                loss,g=obj.forward(origin)
                obj.backward(origin,g)
                obj.adam.apply()
                expected.backward()
                opt.step()
            else:
                amplitude,phase=params
                source=RandomTiledWavefrontReplay(M,n,rng,tile_size=t,generate_on_device=True)
                waves=[]
                for (wave,) in source.batches(1,device):
                    materialized=torch.empty((n,n),dtype=torch.complex64,device=device)
                    for window in obj.windows:
                        materialized[window].copy_(wave[window])
                    waves.append(materialized)
                intensities=[]
                for wave in waves:
                    V=obj.zh(amplitude*wave)
                    field=torch.exp(1j*phase)*V
                    output=obj.screen(field) if origin is None else obj.screen(field,*origin)
                    intensities.append(output.abs().square())
                expected=screen_mse_terms(torch.stack(intensities).mean(0),obj.target,origin,scale=scale)[0]
                expected.backward()
                projected_step(opt,*params)
                loss,r=obj.forward(origin,source)
                obj.update(obj.backward(origin,source,r))
            torch.testing.assert_close(loss,expected,rtol=2e-5,atol=3e-7)
            max_loss=max(max_loss,(loss-expected).abs().item())
            for i,(actual,ref) in enumerate(zip(obj.adam.parameters,params)):
                torch.testing.assert_close(actual,ref,rtol=2e-5,atol=2e-5)
                torch.testing.assert_close(obj.adam.m[i],opt.state[ref]["exp_avg"],rtol=4e-5,atol=3e-8)
                torch.testing.assert_close(obj.adam.v[i],opt.state[ref]["exp_avg_sq"],rtol=8e-5,atol=3e-9)
                max_param=max(max_param,(actual-ref).abs().max().item())
                max_m=max(max_m,(obj.adam.m[i]-opt.state[ref]["exp_avg"]).abs().max().item())
                max_v=max(max_v,(obj.adam.v[i]-opt.state[ref]["exp_avg_sq"]).abs().max().item())
        result[mode]=dict(loss=max_loss,parameter=max_param,first_moment=max_m,second_moment=max_v)
    return result


def main(output):
    output.mkdir(parents=True,exist_ok=True)
    validation={d:validate(d) for d in ("cpu","cuda")}
    print("validated",validation,flush=True)
    cases=[]
    for n,t in CASES:
        for mode in MODES:
            cmd=[sys.executable,__file__,"worker",str(n),str(t),mode]
            case=json.loads(subprocess.check_output(cmd,text=True))
            cases.append(case)
            print(n,t,mode,round(case["peak_mib"],3),round(case["time_ms"]["total"],2),flush=True)
            (output/"partial.json").write_text(json.dumps(cases))
    meta=dict(gpu=torch.cuda.get_device_name(),pytorch=torch.__version__,cuda=torch.version.cuda,
         platform=platform.platform(),python=platform.python_version(),
         git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (
            "optics/tilewise_cgh.py","optics/incoherent_tilewise_adam.py","optics/incoherent.py",
            "optics/incoherent_streamed.py","optics/shifted_asm_patch_recompute.py","optics/shifted_asm.py")},
         wavelength_nm=633,pixel_pitch_um=10,zh_mm=30,z1_coherent_mm=30,z1_incoherent_mm=50,
         pad_factor=2,mask="soft, delta=16, Nyquist averaging",amp=1,
         transfer_phase_dtype="float32",field_dtype="complex64",
         driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
         phase_seed=42,wavefront_seed=43,patch_seed=45,wavefront_count=M,
         wavefront_mode="same per-tile seed scheme on the execution device; assembled for full Zh",
         target="pepper.tiff, red, max normalized",seed_repetitions=1,updates=UPDATES,warmups=WARMUP,
         optimizer="same Adam coefficients; coherent lr=.02, incoherent lr=.05; deferred final parameter sweep",
         optimizer_storage="coherent updates moments as each tile gradient completes; incoherent ASM/ASM accumulates real gradients on device; mixed/tiled modes retain host accumulation",
         peak="torch CUDA allocated stats; all device gradient arrays included; host arrays for mixed/tiled modes excluded; full ASM field buffers retained",
         timing="synchronized wall time per stage; coherent backward includes moment writes; incoherent ASM/ASM has no host gradient transfers; mixed/tiled modes include host transfers")
    (output/"tilewise_adam_comparison.json").write_text(json.dumps(dict(config=meta,validation=validation,cases=cases),indent=2)+"\n")
    rows=[r for case in cases for r in case["rows"]]
    with (output/"tilewise_adam_updates.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    if sys.argv[1]=="worker":
        n,t,mode=sys.argv[2:]
        print(json.dumps(run(int(n),int(t),mode)))
    else:
        main(Path(sys.argv[1]))
