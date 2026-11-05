"""Check subset propagation and gradients against unmodified optics."""
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from examples.compare_sampled_input_tiles import SampledInputPropagation,sample_sequences
from optics.shifted_asm_patch import ShiftedASMPatchPropagator

torch.set_num_threads(1)
torch.manual_seed(9)
results={}
model=SampledInputPropagation(8,4,z=.0003,mask_delta=1)
patch_model=ShiftedASMPatchPropagator(8,4,4,633e-9,.0003,1e-5,
    mask_type='soft',mask_delta_pixels=1,nyquist_average=True,allow_partial=True)
for selected_list in ([0,2],[0,1,3],[0,1,2,3]):
    selected=torch.tensor(selected_list)
    phase=torch.randn(8,8,requires_grad=True);log_amp=torch.tensor(-.1,requires_grad=True)
    field=log_amp.exp()*torch.exp(1j*phase)
    mask=torch.zeros(8,8)
    for i in selected_list: mask[(i//2)*4:(i//2+1)*4,(i%2)*4:(i%2+1)*4]=1
    target=torch.rand(8,8)
    actual=model.full(field,selected);expected=model.reference(field*mask)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=3e-6)
    actual_g=torch.autograd.grad((actual.abs().square()-target).square().mean(),(phase,log_amp),retain_graph=True)
    expected_g=torch.autograd.grad((expected.abs().square()-target).square().mean(),(phase,log_amp),retain_graph=True)
    for a,b in zip(actual_g,expected_g):torch.testing.assert_close(a,b,atol=2e-6,rtol=3e-5)
    assert torch.all(actual_g[0][mask==0]==0)
    for top,left in [(0,0),(1,2),(-2,5),(7,-3)]:
        actual=model.patch(field,selected,top,left);expected=patch_model(field*mask,top,left)
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=5e-6)
        actual_g=torch.autograd.grad(actual.abs().square().mean(),(phase,log_amp),retain_graph=True)
        expected_g=torch.autograd.grad(expected.abs().square().mean(),(phase,log_amp),retain_graph=True)
        for a,b in zip(actual_g,expected_g):torch.testing.assert_close(a,b,atol=2e-6,rtol=3e-5)
    results[str(selected_list)]='full/patch fields and phase/amplitude gradients agree; omitted gradients zero'
a,p,orders=sample_sequences(2000,16,12,256,64,42)
b,pb,ob=sample_sequences(2000,16,8,256,64,42)
np.testing.assert_array_equal(p,pb);np.testing.assert_array_equal(orders,ob)
assert all(set(x).issubset(y) for x,y in zip(b,a))
assert all(len(set(x))==12 for x in a) and all(len(set(x))==8 for x in b)
assert a.shape==(2000,12) and b.shape==(2000,8)
assert p.min()>=-63 and p.max()<=255
results['sampling']='deterministic, no duplicates, nested 8/12 subsets, independent identical patch origins'

model=SampledInputPropagation()
phase=torch.rand(256,256,requires_grad=True)
field=torch.exp(1j*phase);indices=torch.arange(12)
mask=torch.ones(256,256);mask[192:,:]=0
expected=model.reference(field*mask);actual=model.full(field,indices)
torch.testing.assert_close(actual,expected,atol=3e-6,rtol=2e-5)
results['n256_max_full_error']=float((actual-expected).abs().max())
timings={}
for method in ('all','b'):
    start=time.perf_counter()
    for j in range(5):
        phase.grad=None;field=torch.exp(1j*phase)
        v=model.full(field,indices) if method=='all' else model.patch(field,indices,-23,114)
        v.abs().square().mean().backward()
    timings[method]=(time.perf_counter()-start)/5
results['seconds_per_training_step_12inputs']=timings
out=ROOT/'diagnostics/input_tile_sampling_20261102/validation.json'
out.write_text(json.dumps(results,indent=2))
print(json.dumps(results,indent=2))
