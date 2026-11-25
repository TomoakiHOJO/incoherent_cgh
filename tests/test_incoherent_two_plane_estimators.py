import itertools

import pytest
import torch

from optics.incoherent_two_plane_estimators import TwoPlaneTileIntensityEstimator
from optics.incoherent_sampling_moments import unbiased_two_plane_intensity
from optics.incoherent_phase_estimators import residual_u_statistic


@pytest.mark.parametrize('ka,kp',[(2,2),(2,3),(3,2)])
def test_two_plane_inclusion_weights_match_all_masks_and_gradients(ka,kp):
    g=torch.Generator().manual_seed(411)
    fields=torch.randn(3,3,2,2,generator=g,dtype=torch.complex128,requires_grad=True)
    estimates=[]
    for a in itertools.combinations(range(3),ka):
        for p in itertools.combinations(range(3),kp):
            estimates.append(unbiased_two_plane_intensity(fields[list(a)][:,list(p)],3,3))
    average=torch.stack(estimates).mean(0);full=fields.sum((0,1)).abs().square()
    torch.testing.assert_close(average,full,atol=2e-13,rtol=2e-12)
    ga,=torch.autograd.grad(average.square().mean(),fields,retain_graph=True)
    gf,=torch.autograd.grad(full.square().mean(),fields)
    torch.testing.assert_close(ga,gf,atol=2e-12,rtol=2e-11)


def test_two_plane_weights_equal_explicit_gram_terms():
    torch.manual_seed(917)
    b=torch.randn(2,2,3,2,2,dtype=torch.complex128,requires_grad=True)
    result=unbiased_two_plane_intensity(b,4,4)
    direct=torch.zeros_like(result)
    for i,j,l,h in itertools.product(range(2),repeat=4):
        probability_a=.5 if i==l else 1/6
        probability_p=.5 if j==h else 1/6
        direct=direct+(b[i,j]*b[l,h].conj()).real/(probability_a*probability_p)
    torch.testing.assert_close(result,direct,atol=2e-13,rtol=2e-12)


@pytest.mark.parametrize('plane',['amplitude','phase','both'])
def test_optical_estimator_all_masks_average_to_full_asm_and_gradients(plane):
    torch.manual_seed(883)
    model=TwoPlaneTileIntensityEstimator(2,1,633e-9,1e-5,.03,.05)
    a=torch.rand(2,2,dtype=torch.float64,requires_grad=True)
    p=torch.rand(2,2,dtype=torch.float64,requires_grad=True)
    w=torch.exp(2j*torch.pi*torch.rand(1,2,2,dtype=torch.float64))
    subsets=list(itertools.combinations(range(4),2))
    amp=subsets if plane in ('amplitude','both') else [None]
    phase=subsets if plane in ('phase','both') else [None]
    images=[]
    for ai,pi in itertools.product(amp,phase):
        images.append(model.estimates(a,p,w,amplitude_ids=[ai] if ai else None,phase_ids=[pi] if pi else None)[0])
    mean=torch.stack(images).mean(0);full=model.full_intensity(a,p,w)
    torch.testing.assert_close(mean,full,atol=1e-13,rtol=2e-11)
    gm=torch.autograd.grad(mean.square().mean(),(a,p),retain_graph=True)
    gf=torch.autograd.grad(full.square().mean(),(a,p))
    for x,y in zip(gm,gf):torch.testing.assert_close(x,y,atol=1e-13,rtol=2e-10)


def test_amplitude_batch_splits_preserve_u_loss_and_both_gradients():
    torch.manual_seed(911)
    model=TwoPlaneTileIntensityEstimator(4,2,633e-9,1e-5,.03,.05)
    a=torch.rand(4,4,dtype=torch.float64,requires_grad=True)
    p=torch.rand(4,4,dtype=torch.float64,requires_grad=True)
    w=torch.exp(2j*torch.pi*torch.rand(3,4,4,dtype=torch.float64))
    ai=[[0,2],[1,2],[0,3]];pi=[[1,3],[0,1],[1,2]];target=torch.rand(4,4,dtype=torch.float64)
    values=[]
    for size in (1,2,4):
        y=model.estimates(a,p,w,amplitude_ids=ai,phase_ids=pi,amplitude_batch=size)
        loss=residual_u_statistic(y,target);grads=torch.autograd.grad(loss,(a,p))
        values.append((y.detach(),loss.detach(),grads))
    for value in values[1:]:
        torch.testing.assert_close(value[0],values[0][0],atol=1e-13,rtol=2e-11)
        for x,y in zip(value[2],values[0][2]):torch.testing.assert_close(x,y,atol=1e-12,rtol=2e-10)


def test_phase_only_reuses_existing_estimator_exactly():
    torch.manual_seed(171)
    model=TwoPlaneTileIntensityEstimator(4,2,633e-9,1e-5,.03,.05)
    a=torch.rand(4,4,requires_grad=True);p=torch.rand(4,4,requires_grad=True)
    w=torch.exp(2j*torch.pi*torch.rand(3,4,4));ids=[[0,2],[1,2],[2,3]]
    actual=model.estimates(a,p,w,phase_ids=ids)
    expected=model.estimates_independent_masks(a,p,w,ids)
    assert torch.equal(actual,expected)


@pytest.mark.parametrize('wave_batch',[1,2])
@pytest.mark.parametrize('amplitude_batch',[1,2,8])
def test_k8_checkpoint_preserves_estimates_global_u_gradients_and_counts(wave_batch,amplitude_batch):
    torch.manual_seed(827)
    model=TwoPlaneTileIntensityEstimator(4,1,633e-9,1e-5,.03,.05)
    a=torch.rand(4,4,dtype=torch.float64,requires_grad=True)
    p=torch.rand(4,4,dtype=torch.float64,requires_grad=True)
    w=torch.exp(2j*torch.pi*torch.rand(3,4,4,dtype=torch.float64))
    ai=[torch.randperm(16)[:8].tolist() for _ in range(3)]
    pi=[torch.randperm(16)[:8].tolist() for _ in range(3)]
    target=torch.rand(4,4,dtype=torch.float64)
    y=model.estimates(a,p,w,amplitude_ids=ai,phase_ids=pi)
    loss=residual_u_statistic(y,target)
    grads=torch.autograd.grad(loss,(a,p))
    model.reset_counts()
    z=model.estimates_checkpointed(a,p,w,amplitude_ids=ai,phase_ids=pi,wave_batch=wave_batch,amplitude_batch=amplitude_batch)
    alternative=residual_u_statistic(z,target)
    check=torch.autograd.grad(alternative,(a,p))
    torch.testing.assert_close(z,y,atol=2e-13,rtol=2e-11)
    torch.testing.assert_close(alternative,loss,atol=2e-13,rtol=2e-11)
    for actual,expected in zip(check,grads):
        torch.testing.assert_close(actual,expected,atol=2e-12,rtol=2e-10)
    counts=model.counts['training']
    assert counts['zh_forward']==counts['zh_adjoint']==3*8
    assert counts['z1_forward']==counts['z1_adjoint']==3*8*8
    assert model.counts['recompute']['zh_forward']==3*8
    assert model.counts['recompute']['z1_forward']==3*8*8
