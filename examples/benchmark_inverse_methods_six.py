"""Benchmark eight CGH optimization approaches (one worker process per trial).

Measured loop excludes any full-field quality evaluation and image saving.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Defaults for VS Code Code Runner
DEVICE = "cpu"
N = 2048
TILE_SIZE = 512
NUM_ITERS = 3
NUM_RUNS = 3
PAD_FACTOR = 2
BANDLIMIT = True
PITCH = 10e-6
WAVELENGTH = 633e-9
Z = 0.03
LR = 0.05
SEED = 42
CPU_THREADS = 1
WARMUP = 1
SAMPLE_INTERVAL = 0.001
METHODS = (
    "full",
    "patch_fixed",
    "patch_fixed_manual",
)
METHOD_LABELS = {
    "full": "Full ASM + Autograd",
    "tiled_autograd": "Tiled batched + Autograd",
    "tiled_sequential": "Full-output tiled sequential + Autograd",
    "tiled_manual": "Tiled sequential + Manual adjoint",
    "patch_fixed": "Fixed tile sampling + Autograd",
    "patch_random": "Arbitrary patch sampling + Autograd",
    "patch_fixed_manual": "Fixed tile sampling + Manual adjoint",
    "patch_random_manual": "Arbitrary patch sampling + Manual adjoint",
}


@dataclass
class Config:
    method: str
    n: int
    tile_size: int
    pad_factor: int
    bandlimit: bool
    num_iters: int
    seed: int
    device: str
    cpu_threads: int
    warmup: int
    sample_interval: float
    run: int
    target_image: str


def _sync(device: str) -> None:
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def _make_full_asm(n: int, pad_factor: int, wavelength: float, pitch: float, z: float, device: str):
    """Create centered zero-padded plain ASM, with cached H; no band-limit."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    class CenterPaddedASM(nn.Module):
        def __init__(self):
            super().__init__()
            m = n * pad_factor
            fx = torch.fft.fftfreq(m, d=pitch, dtype=torch.float64)
            FX, FY = torch.meshgrid(fx, fx, indexing="ij")
            radicand = wavelength**(-2) - FX.square() - FY.square()
            fz = torch.sqrt(torch.clamp(radicand, min=0))
            h = torch.exp(1j * 2 * torch.pi * z * fz)
            self.register_buffer("h", h.to(torch.complex64))
            self.m = m

        def forward(self, u):
            a = (self.m - n) // 2
            b = self.m - n - a
            padded = F.pad(u, (a, b, a, b))
            v = torch.fft.ifft2(torch.fft.fft2(padded) * self.h)
            return v[a:a+n, a:a+n]

    return CenterPaddedASM().to(device)


def _trial(config: Config) -> dict:
    import psutil
    import torch
    from utils.memory_monitor import RssSampler
    from utils.benchmark_utils import process_peak_rss_bytes
    from optics.image_utils import load_target_intensity
    from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum
    from optics.shifted_asm import TiledShiftedAngularSpectrum
    from optics.tiled_inverse_ram import TiledInverseRamConfig, forward_pass, backward_pass
    from optics.shifted_asm_patch import ShiftedASMPatchPropagator
    from optics.shifted_asm_patch_manual import (
        backward_patch as backward_patch_manual,
        forward_patch as forward_patch_manual,
    )

    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if config.n % config.tile_size:
        raise ValueError("N must be divisible by tile_size")
    if config.num_iters < 1 or config.warmup < 0:
        raise ValueError("num_iters must be positive and warmup nonnegative")
    torch.set_num_threads(config.cpu_threads)
    proc = psutil.Process(os.getpid())
    initial_rss = proc.memory_info().rss
    overall_sampler = RssSampler(config.sample_interval)
    overall_sampler.start()
    start = time.perf_counter()
    try:
        target = load_target_intensity(
            config.target_image, config.n, config.device,
            channel="red", normalization=None,
        )
        if config.method == "full":
            operator = _make_full_asm(config.n, config.pad_factor, WAVELENGTH, PITCH, Z, config.device)
        elif config.method == "tiled_autograd":
            operator = TiledShiftedAngularSpectrum(
                field_size=config.n, tile_size=config.tile_size,
                wavelength=WAVELENGTH, z=Z, pitch=PITCH,
                pad_factor=config.pad_factor, bandlimit=config.bandlimit,
            ).to(config.device)
        elif config.method == "tiled_manual":
            operator = TiledInverseRamConfig(
                n=config.n, tile_size=config.tile_size,
                pitch=PITCH, wavelength=WAVELENGTH, z=Z,
                pad_factor=config.pad_factor, bandlimit=config.bandlimit,
            )
        elif config.method == "tiled_sequential":
            operator = SequentialTiledShiftedAngularSpectrum(
                field_size=config.n, tile_size=config.tile_size,
                wavelength=WAVELENGTH, z=Z, pitch=PITCH,
                pad_factor=config.pad_factor, bandlimit=config.bandlimit,
            ).to(config.device)
        else:
            operator = ShiftedASMPatchPropagator(
                field_size=config.n, tile_size=config.tile_size,
                patch_size=config.tile_size, wavelength=WAVELENGTH,
                z=Z, pitch=PITCH, pad_factor=config.pad_factor,
                bandlimit=config.bandlimit,
            ).to(config.device)
        g = torch.Generator(device="cpu")
        g.manual_seed(config.seed)
        initial_phase = (2 * torch.pi * torch.rand(config.n, config.n, generator=g)).to(config.device)
        phi = torch.nn.Parameter(initial_phase)
        log_amplitude = torch.nn.Parameter(torch.tensor(0., device=config.device))
        optim = torch.optim.Adam([phi, log_amplitude], lr=LR)
        import random
        patch_rng = random.Random(config.seed)
        fixed_rng = random.Random(config.seed)
        grid_count = config.n // config.tile_size

        def one_step(step: int):
            optim.zero_grad(set_to_none=True)
            _sync(config.device)
            t0 = time.perf_counter()
            origin = None
            if config.method == "tiled_manual":
                with torch.no_grad():
                    amplitude = torch.exp(log_amplitude)
                    output = forward_pass(phi, amplitude, operator)
                    residual = output.abs().square() - target
                    loss = residual.square().mean()
                _sync(config.device)
                t1 = time.perf_counter()
                with torch.no_grad():
                    output_grad = ((4.0 / config.n**2) * residual * output).to(torch.complex64)
                    phi_grad, log_amp_grad = backward_pass(phi, amplitude, output_grad, operator)
                    phi.grad = phi_grad
                    log_amplitude.grad = log_amp_grad
                _sync(config.device)
                t2 = time.perf_counter()
            elif config.method in ("patch_fixed_manual", "patch_random_manual"):
                if config.method == "patch_random_manual":
                    top = patch_rng.randint(0, config.n - config.tile_size)
                    left = patch_rng.randint(0, config.n - config.tile_size)
                else:
                    index = fixed_rng.randrange(grid_count * grid_count)
                    top = (index // grid_count) * config.tile_size
                    left = (index % grid_count) * config.tile_size
                origin = [top, left]
                with torch.no_grad():
                    amplitude = torch.exp(log_amplitude)
                    output = forward_patch_manual(
                        phi, amplitude, top, left, operator
                    )
                    truth = target[
                        top:top+config.tile_size,
                        left:left+config.tile_size,
                    ]
                    residual = output.abs().square() - truth
                    loss = residual.square().mean()
                _sync(config.device)
                t1 = time.perf_counter()
                with torch.no_grad():
                    output_grad = (
                        (4.0 / config.tile_size**2) * residual * output
                    ).to(torch.complex64)
                    phi_grad, log_amp_grad = backward_patch_manual(
                        phi, amplitude, output_grad, top, left, operator
                    )
                    phi.grad = phi_grad
                    log_amplitude.grad = log_amp_grad
                _sync(config.device)
                t2 = time.perf_counter()
            else:
                amplitude = torch.exp(log_amplitude)
                u = amplitude * torch.exp(1j * phi)
                if config.method in ("full", "tiled_autograd", "tiled_sequential"):
                    output = operator(u)
                    truth = target
                else:
                    if config.method == "patch_random":
                        top = patch_rng.randint(0, config.n - config.tile_size)
                        left = patch_rng.randint(0, config.n - config.tile_size)
                    else:
                        index = fixed_rng.randrange(grid_count * grid_count)
                        top = (index // grid_count) * config.tile_size
                        left = (index % grid_count) * config.tile_size
                    output = operator(u, top, left)
                    truth = target[top:top+config.tile_size, left:left+config.tile_size]
                    origin = [top, left]
                loss = (output.abs().square() - truth).square().mean()
                _sync(config.device)
                t1 = time.perf_counter()
                loss.backward()
                _sync(config.device)
                t2 = time.perf_counter()
            optim.step()
            _sync(config.device)
            t3 = time.perf_counter()
            return {
                "iteration": step, "loss": float(loss.detach()),
                "amplitude": float(log_amplitude.detach().exp()),
                "forward_seconds": t1-t0,
                "backward_seconds": t2-t1,
                "adam_seconds": t3-t2,
                "iteration_total_seconds": t3-t0,
                "patch_origin": origin,
            }

        init_time = time.perf_counter()-start
        post_init_rss = proc.memory_info().rss
        # Warmup changes parameters and Adam moments: restore them by recreating state.
        if config.warmup:
            saved_phase = phi.detach().clone()
            saved_log_amp = log_amplitude.detach().clone()
            for s in range(config.warmup):
                one_step(-s-1)
            with torch.no_grad():
                phi.copy_(saved_phase)
                log_amplitude.copy_(saved_log_amp)
            optim = torch.optim.Adam([phi, log_amplitude], lr=LR)
            patch_rng = random.Random(config.seed)
            fixed_rng = random.Random(config.seed)
        _sync(config.device)
        post_warmup_rss = proc.memory_info().rss
        rows = []
        optimization_start = time.perf_counter()
        for step in range(config.num_iters):
            sampler = RssSampler(config.sample_interval)
            sampler.start()
            if config.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            row = one_step(step)
            sampler.stop()
            row.update({
                "method": config.method, "n": config.n, "tile_size": config.tile_size,
                "run": config.run,
                "iteration_baseline_rss_bytes": sampler.baseline_rss_bytes,
                "iteration_peak_rss_bytes": sampler.peak_rss_bytes,
                "iteration_peak_additional_rss_bytes": max(0, sampler.peak_rss_bytes - sampler.baseline_rss_bytes),
                "rss_sample_count": sampler.sample_count,
            })
            if config.device == "cuda":
                row["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                row["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
            rows.append(row)
        optimize_time = time.perf_counter() - optimization_start
        overall_sampler.stop()
        rss_peak = max(overall_sampler.peak_rss_bytes, process_peak_rss_bytes())
        return {
            "status":"success", "config":asdict(config),
            "initial_rss_bytes":initial_rss,
            "post_initialization_rss_bytes":post_init_rss,
            "post_warmup_rss_bytes":post_warmup_rss,
            "sampled_process_peak_rss_bytes":overall_sampler.peak_rss_bytes,
            "process_peak_rss_bytes":rss_peak,
            "initialization_seconds":init_time,
            "optimization_total_seconds":optimize_time,
            "initialization_plus_optimization_seconds":init_time+optimize_time,
            "run_total_seconds":time.perf_counter()-start,
            "initial_loss": rows[0]["loss"],
            "final_loss": rows[-1]["loss"],
            "final_amplitude":rows[-1]["amplitude"],
            "iterations":rows,
            "note":"No full-field evaluation during benchmark; patch losses are not directly comparable to full-field losses.",
        }
    finally:
        if overall_sampler.thread is not None:
            overall_sampler.stop()


def _csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with open(path,"w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def _plots(summary, out):
    import numpy as np
    import matplotlib.pyplot as plt
    good=[x for x in summary if x["status"]=="success"]
    if not good:return
    labels=[METHOD_LABELS[x["method"]] for x in good]
    positions=np.arange(len(good))
    fwd=np.array([x["mean_forward_seconds"] for x in good]);bwd=np.array([x["mean_backward_seconds"] for x in good]);adam=np.array([x["mean_adam_seconds"] for x in good])
    fig,ax=plt.subplots(figsize=(max(9,len(good)*2.2),5)); ax.bar(positions,fwd,label="Forward");ax.bar(positions,bwd,bottom=fwd,label="Backward");ax.bar(positions,adam,bottom=fwd+bwd,label="Adam")
    ax.errorbar(positions,fwd+bwd+adam,yerr=[x["std_iteration_total_seconds"] for x in good],fmt="none",color="black",capsize=3)
    ax.set_xticks(positions,[f"{s}\nN={x['n']}" for s,x in zip(labels,good)],rotation=16,ha="right")
    ax.set_ylabel("Seconds per iteration");ax.set_title("Per-iteration time breakdown");ax.legend();fig.tight_layout();fig.savefig(out/"time_breakdown.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(max(9,len(good)*2.2),5));ax.bar(positions,[x["mean_process_peak_rss_bytes"]/1048576 for x in good]);ax.errorbar(positions,[x["mean_process_peak_rss_bytes"]/1048576 for x in good],yerr=[x["std_process_peak_rss_bytes"]/1048576 for x in good],fmt="none",color="black",capsize=3)
    ax.set_xticks(positions,[f"{s}\nN={x['n']}" for s,x in zip(labels,good)],rotation=16,ha="right");ax.set_ylabel("Process peak RSS [MiB]");ax.set_title("CGH optimization peak memory");fig.tight_layout();fig.savefig(out/"memory_comparison.png",dpi=170);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));
    for method in METHODS:
        rows=sorted([x for x in good if x["method"]==method],key=lambda x:x["n"])
        if rows:ax.errorbar([r["n"] for r in rows],[r["mean_iteration_total_seconds"] for r in rows],yerr=[r["std_iteration_total_seconds"] for r in rows],label=METHOD_LABELS[method],marker="o",capsize=3)
    ax.set_xlabel("N");ax.set_ylabel("Seconds per iteration");ax.set_title("CGH optimization time");ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(out/"time_comparison.png",dpi=170);plt.close(fig)


def _worker(c, output):
    from utils.benchmark_utils import is_memory_error, process_peak_rss_bytes
    try:
        result=_trial(c);status=0
    except BaseException as err:
        result={"status":"OOM" if is_memory_error(err) else "failed","config":asdict(c),"error_message":str(err),"traceback":traceback.format_exc(),"process_peak_rss_bytes":process_peak_rss_bytes(),"iterations":[]};status=1
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
    return status


def main():
    parser=argparse.ArgumentParser(description="Eight-method inverse CGH benchmark: Full ASM, tiled batched/sequential/manual, fixed/random patch with Autograd/manual adjoints")
    parser.add_argument("--methods",default=",".join(METHODS));parser.add_argument("--n",type=int,default=N);parser.add_argument("--n-values",default=None)
    parser.add_argument("--tile-size",type=int,default=TILE_SIZE);parser.add_argument("--pad-factor",type=int,default=PAD_FACTOR)
    parser.add_argument("--bandlimit",action=argparse.BooleanOptionalAction,default=BANDLIMIT)
    parser.add_argument("--num-iters",type=int,default=NUM_ITERS);parser.add_argument("--num-runs",type=int,default=NUM_RUNS)
    parser.add_argument("--device",default=DEVICE,choices=("cpu","cuda"));parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--warmup",type=int,default=WARMUP);parser.add_argument("--cpu-threads",type=int,default=CPU_THREADS)
    parser.add_argument("--rss-sample-interval",type=float,default=SAMPLE_INTERVAL);parser.add_argument("--target-image",default=str(PROJECT_ROOT/"data/targets/pepper.tiff"))
    parser.add_argument("--output-dir",default=str(PROJECT_ROOT/"outputs/benchmark_inverse_methods"))
    parser.add_argument("--_worker-config",default=None,help=argparse.SUPPRESS);parser.add_argument("--_worker-output",default=None,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args._worker_config:
        return _worker(Config(**json.loads(args._worker_config)),args._worker_output)
    methods=[v.strip() for v in args.methods.split(",") if v.strip()]
    unknown=set(methods)-set(METHODS)
    if unknown:raise ValueError(f"Unknown methods: {sorted(unknown)}")
    ns=[int(x) for x in args.n_values.split(",")] if args.n_values else [args.n]
    if args.num_iters<1 or args.num_runs<1:raise ValueError("iterations and runs must be positive")
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True);runs=[];summary=[]
    for n in ns:
        for method in methods:
            group=[]
            for r in range(1,args.num_runs+1):
                c=Config(method,n,args.tile_size,args.pad_factor,args.bandlimit,args.num_iters,args.seed,args.device,args.cpu_threads,args.warmup,args.rss_sample_interval,r,args.target_image)
                path=out/"run_results"/f"{method}_n{n}_run{r}.json"
                env=os.environ.copy();env.update({"OMP_NUM_THREADS":str(args.cpu_threads),"MKL_NUM_THREADS":str(args.cpu_threads),"OPENBLAS_NUM_THREADS":str(args.cpu_threads),"PYTHONDONTWRITEBYTECODE":"1"})
                cmd=[sys.executable,str(Path(__file__).resolve()),"--_worker-config",json.dumps(asdict(c)),"--_worker-output",str(path)]
                print(f"Running {method}, N={n}, trial={r}/{args.num_runs}",flush=True)
                child=subprocess.run(cmd,env=env,cwd=PROJECT_ROOT,text=True,capture_output=True)
                result=json.loads(path.read_text()) if path.exists() else {"status":"failed","error_message":child.stderr,"iterations":[]}
                runs.append(result);group.append(result)
                print(f"  {result['status']}",result.get("error_message",""),flush=True)
                if result["status"]=="OOM":break
            good=[g for g in group if g["status"]=="success"]
            row={"method":method,"n":n,"tile_size":None if method=="full" else args.tile_size,"num_iters":args.num_iters,"num_runs":args.num_runs,"successful_runs":len(good),"status":"success" if len(good)==args.num_runs else "failed","error_message":"; ".join(g.get("error_message","") for g in group if g["status"]!="success")}
            if good:
                mean=lambda values:statistics.fmean(values)
                for key in ("forward_seconds","backward_seconds","adam_seconds","iteration_total_seconds"):
                    values=[mean([it[key] for it in g["iterations"]]) for g in good]
                    row["mean_"+key]=mean(values)
                    if key=="iteration_total_seconds":row["std_iteration_total_seconds"]=statistics.pstdev(values) if len(values)>1 else 0.0
                for key in ("initialization_seconds","optimization_total_seconds","initialization_plus_optimization_seconds","process_peak_rss_bytes","sampled_process_peak_rss_bytes","initial_rss_bytes","post_initialization_rss_bytes"):
                    row["mean_"+key]=mean([g[key] for g in good])
                rss_values=[g["process_peak_rss_bytes"] for g in good]
                row["std_process_peak_rss_bytes"]=statistics.pstdev(rss_values) if len(rss_values)>1 else 0.0
            summary.append(row)
    _csv(out/"benchmark_summary.csv",summary)
    _csv(out/"iteration_metrics.csv",[it for g in runs if g.get("status")=="success" for it in g["iterations"]])
    (out/"benchmark_summary.json").write_text(json.dumps({"summary":summary,"runs":runs},indent=2,ensure_ascii=False),encoding="utf8")
    (out/"run_config.json").write_text(json.dumps({k:v for k,v in vars(args).items() if not k.startswith("_worker")},indent=2,ensure_ascii=False),encoding="utf8")
    _plots(summary,out)
    print(f"Saved results to {out}")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
