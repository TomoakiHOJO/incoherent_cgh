"""Verify the resident memory of tilewise incoherent Adam, or run full updates."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from optics.incoherent import RandomTiledWavefrontReplay, make_incoherent_model
from archive.optics.incoherent_tilewise_adam import TilewiseIncoherentAdam


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--tile-size", type=int, required=True)
    parser.add_argument("--wavefronts", type=int, default=1)
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--mode", choices=("capacity", "full"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "capacity" and args.device != "cuda":
        parser.error("Capacity mode measures CUDA allocator usage")
    case = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as file:
        json.dump(case, file, indent=2)
        file.write("\n")
    for key in ("status", "stages", "complete_updates", "oom_stage"):
        if key in case:
            print(key, case[key], flush=True)


def run(args):
    n, t, device = args.size, args.tile_size, args.device
    cuda = device == "cuda"
    result = dict(status="completed", stages={}, complete_updates=0,
                  config={**vars(args), "output": str(args.output), "screens":1,
                          "target":"synthetic constant 0.25, float32",
                          "phase_seed":42, "training_seed":43, "patch_seed":"N/A",
                          "mask":"soft, delta 16, Nyquist endpoint averaging",
                          "zh_m":.03,"z1_m":.05,"pitch_m":1e-5,"wavelength_m":633e-9,
                          "pad_factor":2,"pytorch":torch.__version__,
                          "platform":platform.platform(), "python":platform.python_version(),
                          "commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                          "code_sha256":{name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                            for name in ("archive/optics/incoherent_tilewise_adam.py","optics/incoherent_tilewise_adam.py","optics/incoherent_streamed.py",
                                         "optics/incoherent_tile_propagation.py","optics/incoherent.py",
                                         "optics/_tile_adjoint_fft.py")}})
    def start():
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

    def record(label):
        if cuda:
            torch.cuda.synchronize()
            free,total=torch.cuda.mem_get_info()
            result["stages"][label]=dict(allocated_bytes=torch.cuda.memory_allocated(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(), device_free_bytes=free,device_total_bytes=total)
            print(label, result["stages"][label], flush=True)

    def start_update():
        start()
        return time.perf_counter()

    stage="resident_arrays"
    started=time.perf_counter()
    try:
        if cuda:
            result["config"].update(gpu=torch.cuda.get_device_name(),cuda_version=torch.version.cuda,
                driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip())
            record("before_allocations")
        start()
        model=make_incoherent_model(n,633e-9,1e-5,.03,.05,method_zh="shifted",method_z1="shifted",
                                    tile_size=t,execution_mode="memory").to(device)
        amplitude=torch.ones((n,n),device=device,dtype=torch.float32)
        phase=torch.empty_like(amplitude)
        phase.uniform_(0,2*torch.pi,generator=torch.Generator(device=device).manual_seed(42))
        target=torch.full_like(amplitude,.25)
        optimizer=TilewiseIncoherentAdam(model,amplitude,phase,{"Z1":target})
        generator=torch.Generator().manual_seed(43)
        result["resident_arrays"]=[{"name":name,"shape":list(array.shape),"dtype":str(array.dtype),
                                      "bytes":array.numel()*array.element_size()}
                for name,array in zip(("amplitude","phase","target","m_amplitude","m_phase","v_amplitude","v_phase"),
                           (amplitude,phase,target,*optimizer.m,*optimizer.v))]
        record(stage)
        if args.mode == "full":
            result["losses"],result["times_seconds"]=[],[]
            for _ in range(args.updates):
                stage="full_update"
                tick=start_update()
                loss=optimizer.step(RandomTiledWavefrontReplay(args.wavefronts,n,generator,tile_size=t))
                record(stage+"_"+str(optimizer.step_count))
                result["complete_updates"]+=1
                result["losses"].append(loss.item())
                result["times_seconds"].append(time.perf_counter()-tick)
        else:
            # Representative live set. Compute a real Zh output tile from
            # every amplitude tile; use a bounded Zh/Z1 adjoint and Adam probe.
            # Never count this as a whole-screen optimizer iteration.
            src=RandomTiledWavefrontReplay(1,n,generator,tile_size=t)
            wave=next(optimizer._wavefronts(src))
            origin=optimizer.origins[0]
            window=optimizer.windows[0]
            screen=optimizer.screens["Z1"]
            stage="forward_tile_from_all_input_tiles"
            start()
            with torch.no_grad():
                field=optimizer.optics._phase_input(amplitude,wave,origin)
                field.mul_(torch.exp(1j*phase[window]))
                output=screen.tile_pair(field,origin,origin)
                del field
            record(stage)
            stage="phase_adjoint_tile"
            start()
            with torch.no_grad():
                residual=output.abs().square_().sub_(target[window]).mul_(2 / n**2)
                output.mul_(residual).mul_(2)
                grad=torch.zeros_like(residual)
                optimizer._phase_contribution(grad,wave,screen,origin,origin,window,output)
                optimizer._update_moments(optimizer.m[1][window],optimizer.v[1][window],grad)
            record(stage)
            stage="amplitude_adjoint_tile"
            start()
            with torch.no_grad():
                grad.zero_()
                optimizer._amplitude_contribution(grad,wave,screen,origin,origin,window,output)
                optimizer._update_moments(optimizer.m[0][window],optimizer.v[0][window],grad)
                del grad, output, residual
            record(stage)
            stage="deferred_adam_parameter_sweep"
            start()
            with torch.no_grad():
                optimizer._apply_parameters(1)
            record(stage)
            result["complete_updates"]=0
            result["checked_finite"]=bool(torch.isfinite(amplitude[window]).all() and torch.isfinite(phase[window]).all())
            result["sample_amplitude_delta"]=(amplitude[window]-1).abs().max().item()
            result["probe_note"]="One output tile of Zh uses every amplitude input tile. The screen patch and its gradients are a bounded probe, not a complete full-screen loss or update."
        assert amplitude.grad is None and phase.grad is None
        result["no_full_gradient_tensors"]=True
    except torch.OutOfMemoryError as error:
        result.update(status="cuda_oom",oom_stage=stage,error=str(error))
        if cuda:
            record("oom_snapshot")
    result["wall_seconds"]=time.perf_counter()-started
    return result


if __name__ == "__main__":
    main()
