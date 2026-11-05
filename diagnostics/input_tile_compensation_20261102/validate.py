"""Validate field scaling, coherent estimator expectation, and adjoint gradients."""
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from examples.compare_sampled_input_tiles import compensate_complex_field,SampledInputPropagation
from optics.shifted_asm_patch import ShiftedASMPatchPropagator

torch.set_num_threads(1)
report={}
field=torch.tensor([1+2j,3-1j],dtype=torch.complex64)
assert compensate_complex_field(field,16,12,'none') is field
torch.testing.assert_close(compensate_complex_field(field,16,16,'field'),field,atol=0,rtol=0)
for keep in (12,8):
    gain=16/keep
    scaled=compensate_complex_field(field,16,keep,'field')
    torch.testing.assert_close(scaled,field*gain,atol=0,rtol=0)
    torch.testing.assert_close(scaled.abs().square(),field.abs().square()*gain**2)
report['gain_checks']='none is identity; all16 gain=1; 12/8 complex fields scaled by 4/3 and 2, intensities by 16/9 and 4'

rng=np.random.default_rng(22)
components=rng.normal(size=16)+1j*rng.normal(size=16)
total=components.sum()
for keep in (12,8):
    subsets=np.array(list(combinations(range(16),keep)))
    estimates=(16/keep)*components[subsets].sum(axis=1)
    np.testing.assert_allclose(estimates.mean(),total,atol=1e-13,rtol=0)
    expected_bias=(16-keep)/(keep*15)*(16*np.sum(np.abs(components)**2)-abs(total)**2)
    measured_bias=np.mean(np.abs(estimates)**2)-abs(total)**2
    np.testing.assert_allclose(measured_bias,expected_bias,atol=1e-12,rtol=0)
    assert measured_bias>0
    report[f'keep_{keep}_enumeration']=dict(subsets=len(subsets),complex_mean_error=float(abs(estimates.mean()-total)),
                                          intensity_bias_measured=float(measured_bias),intensity_bias_theory=float(expected_bias))

model=SampledInputPropagation(8,4,z=.0003,mask_delta=1)
ref_patch=ShiftedASMPatchPropagator(8,4,4,633e-9,.0003,1e-5,
    mask_type='soft',mask_delta_pixels=1,nyquist_average=True,allow_partial=True)
torch.manual_seed(21)
phase=torch.randn(8,8,requires_grad=True);amp=torch.tensor(-.2,requires_grad=True)
u=amp.exp()*torch.exp(1j*phase);selected=torch.tensor([0,2]);mask=torch.zeros(8,8);mask[:,:4]=1
for kind,origin in [('full',None),('patch',(1,2)),('patch',(-2,5))]:
    if kind=='full':
        actual=compensate_complex_field(model.full(u,selected),4,2,'field')
        expected=model.reference(u*mask)*2
    else:
        actual=compensate_complex_field(model.patch(u,selected,*origin),4,2,'field')
        expected=ref_patch(u*mask,*origin)*2
    torch.testing.assert_close(actual,expected,atol=3e-6,rtol=1e-5)
    ga=torch.autograd.grad(actual.abs().square().square().mean(),(phase,amp),retain_graph=True)
    ge=torch.autograd.grad(expected.abs().square().square().mean(),(phase,amp),retain_graph=True)
    for a,b in zip(ga,ge):torch.testing.assert_close(a,b,atol=2e-5,rtol=5e-5)
report['production_checks']='scaled full, interior patch and partial patch fields and phase/amplitude gradients agree with masked production optics'
(Path(__file__).parent/'validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
