"""Check gradient, sampling-weight and shared-module setting hypotheses."""
from pathlib import Path
import json
import sys
import math
import random
from unittest.mock import patch
import torch
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_manual import forward_patch,patch_loss_and_output_gradient,backward_patch
from optics.image_utils import load_target_intensity
from examples import inverseAwithtile_random_patch as shared
from examples import inverseAwithtile_fixed_patch as fixed

torch.set_num_threads(1)
folder=ROOT/"outputs/inverseAwithtile_random_patch"
phi=torch.tensor(np.load(folder/"phase_hologram.npy"),dtype=torch.float64,requires_grad=True)
amplitude=float(np.load(folder/"optimized_amplitude.npy").item())
logamp=torch.tensor(math.log(amplitude),dtype=torch.float64,requires_grad=True)
target=load_target_intensity(ROOT/"data/targets/pepper.tiff",256,"cpu",channel="red",normalization=None).double()[65:129,65:129]
prop=ShiftedASMPatchPropagator(256,64,64,633e-9,.03,1e-5)
def loss(ph,la):
    v=prop(torch.exp(la)*torch.exp(1j*ph),65,65)
    return (v.abs().square()-target).square().mean()
l=loss(phi,logamp)
gphi,ga=torch.autograd.grad(l,[phi,logamp])
result={"finite_differences":[]}
with torch.no_grad():
    for x,y in [(12,25),(100,80),(210,200)]:
        step=torch.zeros_like(phi);step[x,y]=1e-4
        fd=float((loss(phi+step,logamp)-loss(phi-step,logamp))/(2e-4))
        auto=gphi[x,y].item()
        result["finite_differences"].append(dict(parameter=[x,y],autograd=auto,finite_difference=fd,relative_error=abs(auto-fd)/max(abs(auto),1e-15)))
    fd=float((loss(phi,logamp+1e-5)-loss(phi,logamp-1e-5))/(2e-5))
    result["finite_differences"].append(dict(parameter="log_amplitude",autograd=ga.item(),finite_difference=fd,relative_error=abs(ga.item()-fd)/abs(ga.item())))

p32=phi.detach().float().requires_grad_()
a32=torch.tensor(math.log(amplitude),dtype=torch.float32,requires_grad=True)
auto_p,auto_a=torch.autograd.grad(loss(p32,a32),[p32,a32])
manual_out=forward_patch(p32.detach(),a32.detach().exp(),65,65,prop)
manual_loss,gy=patch_loss_and_output_gradient(manual_out,target.float())
manual_p,manual_a=backward_patch(p32.detach(),a32.detach().exp(),gy,65,65,prop)
result["manual_vs_autograd"]={"phase_relative_error":float(torch.linalg.vector_norm(manual_p-auto_p)/torch.linalg.vector_norm(auto_p)),
                               "log_amplitude_relative_error":float((manual_a-auto_a).abs()/auto_a.abs())}

# Compute the expected patch loss if patch output WERE an exact crop of the
# saved full field. This separates sampling bias from propagation inconsistency.
target_full=load_target_intensity(ROOT/"data/targets/pepper.tiff",256,"cpu",channel="red",normalization=None).double()
counts=torch.tensor([min(x,192)-max(0,x-63)+1 for x in range(256)],dtype=torch.float64)
weights=counts[:,None]*counts[None,:]/(193**2*64**2)
for name in ["fixed","random"]:
    recon=torch.tensor(np.load(ROOT/"outputs"/f"inverseAwithtile_{name}_patch"/"reconstructed_A.npy"),dtype=torch.float64)
    err=(recon-target_full).square()
    result.setdefault("sampling_weights",[]).append(dict(case=name,full_mse=err.mean().item(),
        expected_random_patch_mse_if_crop_consistent=(weights*err).sum().item(),
        weight_sum=weights.sum().item(),interior_to_corner_weight_ratio=float(weights.max()/weights.min())))

# Do not call the real optimization or write results. Restore all shared state.
snap=shared.__dict__.copy()
has_initial=hasattr(fixed,"INITIAL_PHASE")
old_initial=getattr(fixed,"INITIAL_PHASE",None)
captured={}
try:
    shared.INITIAL_PHASE="zero"
    fixed.INITIAL_PHASE="random"
    def capture():
        captured["actual_initial_phase"]=shared.INITIAL_PHASE
        captured["sampler_replaced"]=shared.select_random_patch is fixed.select_fixed_tile_patch
    with patch.object(shared,"main",capture):
        fixed.main()
    captured["fixed_requested_initial_phase"]="random"
    captured["sampler_still_replaced_after_fixed_main"]=shared.select_random_patch is fixed.select_fixed_tile_patch
finally:
    shared.__dict__.update(snap)
    if has_initial:fixed.INITIAL_PHASE=old_initial
    else:del fixed.INITIAL_PHASE
result["shared_module_configuration"]=captured

# Compare final-field patch losses on exactly the same sampled origins.
generator=random.Random(20261027)
actual_losses=[];crop_losses=[]
field=amplitude*torch.exp(1j*phi.detach())
recon=torch.tensor(np.load(folder/"reconstructed_A.npy"),dtype=torch.float64)
with torch.no_grad():
    for _ in range(64):
        top,left=generator.randint(0,192),generator.randint(0,192)
        target_patch=target_full[top:top+64,left:left+64]
        actual=prop(field,top,left).abs().square()
        actual_losses.append((actual-target_patch).square().mean().item())
        crop_losses.append((recon[top:top+64,left:left+64]-target_patch).square().mean().item())
result["same_origins_final_field_patch_losses"]={"samples":64,"seed":20261027,
    "actual_patch_mse_mean":float(np.mean(actual_losses)),
    "actual_patch_mse_standard_error":float(np.std(actual_losses,ddof=1)/8),
    "full_crop_mse_mean":float(np.mean(crop_losses)),
    "full_crop_mse_standard_error":float(np.std(crop_losses,ddof=1)/8)}
(OUT/"gradient_settings_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
