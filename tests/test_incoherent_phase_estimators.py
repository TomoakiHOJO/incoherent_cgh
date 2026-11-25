import itertools

import pytest
import torch

from optics.incoherent_phase_estimators import PhaseTileIntensityEstimator, independent_residual_product
from optics.incoherent_sampling_moments import unbiased_subset_intensity


def setup(n=4, t=2):
    generator = torch.Generator().manual_seed(371)
    model = PhaseTileIntensityEstimator(n,t,633e-9,1e-5,.03,.05)
    a = (.5 + torch.rand(n,n,generator=generator,dtype=torch.float64)).requires_grad_()
    p = torch.rand(n,n,generator=generator,dtype=torch.float64).requires_grad_()
    w = torch.exp(2j*torch.pi*torch.rand(5,n,n,generator=generator,dtype=torch.float64))
    target = torch.rand(n,n,generator=generator,dtype=torch.float64)
    return model,a,p,w,target


def test_sum_of_tile_fields_and_self_cross_match_masked_asm():
    model,a,p,w,_=setup()
    selected=[0,2]
    b=model.tile_fields(a,p,w,selected)
    direct=model._propagate('z1',model.phase_input(a,p,w)*model.tile_masks[selected].any(0))
    torch.testing.assert_close(b.sum(0),direct,atol=1e-14,rtol=1e-12)
    intensity,diagonal,cross=model.moments_per_wave(a,p,w,selected)
    torch.testing.assert_close(diagonal+cross,direct.abs().square(),atol=1e-14,rtol=1e-12)
    torch.testing.assert_close(intensity,b.sum(0).abs().square())


@pytest.mark.parametrize('k',[2,3,4])
def test_all_masks_give_unbiased_fixed_finite_wavefront_intensity_and_gradient(k):
    model,a,p,w,_=setup()
    images=[model.estimate(a,p,w,list(ids),full_fastpath=False)
            for ids in itertools.combinations(range(4),k)]
    average=torch.stack(images).mean(0)
    full=model.full_intensity(a,p,w)
    torch.testing.assert_close(average,full,atol=1e-14,rtol=2e-12)
    g1=torch.autograd.grad(average.square().mean(),(a,p),retain_graph=True)
    g2=torch.autograd.grad(full.square().mean(),(a,p))
    for x,y in zip(g1,g2):torch.testing.assert_close(x,y,atol=1e-14,rtol=2e-11)


@pytest.mark.parametrize('method',['pair_mse','pair_cross'])
def test_autograd_matches_finite_differences(method):
    model,a,p,w,target=setup()
    def loss(amp,phase):
        return model.objective(amp,phase,w[:2],target,[0,2],method=method,
                               second_waves=w[2:],second_ids=[1,2])[0]
    assert torch.autograd.gradcheck(loss,(a,p),eps=1e-6,atol=2e-7,rtol=2e-4)


def test_synthetic_field_gradient_self_and_cross_both_differentiate():
    torch.manual_seed(91)
    b=torch.randn(2,3,2,2,dtype=torch.complex128,requires_grad=True)
    c=torch.randn(2,4,2,2,dtype=torch.complex128,requires_grad=True)
    target=torch.rand(2,2,dtype=torch.float64)
    def estimate(x):
        return unbiased_subset_intensity(x.sum(0).abs().square(),x.abs().square().sum(0),4,2).mean(0)
    first,second=estimate(b),estimate(c)
    loss=independent_residual_product(first,second,target)
    gb,gc=torch.autograd.grad(loss,(b,c))
    alpha,beta=2.,6.
    expected_b=2/(3*4)*(second-target)*(beta*b.sum(0)+(alpha-beta)*b)
    expected_c=2/(4*4)*(first-target)*(beta*c.sum(0)+(alpha-beta)*c)
    torch.testing.assert_close(gb,expected_b)
    torch.testing.assert_close(gc,expected_c)


def test_negative_estimate_and_negative_loss_are_not_clamped():
    b=torch.tensor([1.,-1.],dtype=torch.complex128).reshape(2,1,1,1).requires_grad_()
    estimate=unbiased_subset_intensity(b.sum(0).abs().square(),b.abs().square().sum(0),4,2)
    assert estimate.item()==-8
    loss=independent_residual_product(estimate,torch.ones_like(estimate),torch.zeros_like(estimate))
    assert loss.item()==-8
    assert torch.autograd.grad(loss,b)[0].abs().sum()>0


def test_full_fastpath_matches_decomposed_estimator_gradients_and_counts():
    model,a,p,w,target=setup()
    model.reset_counts()
    fast=model.estimate(a,p,w,list(range(4)))
    loss=(fast-target).square().mean()
    gf=torch.autograd.grad(loss,(a,p))
    counts=model.counts['training'].copy()
    assert counts['zh_forward']==counts['zh_adjoint']==5
    assert counts['z1_forward']==counts['z1_adjoint']==5
    explicit=model.estimate(a,p,w,list(range(4)),full_fastpath=False)
    ge=torch.autograd.grad((explicit-target).square().mean(),(a,p))
    torch.testing.assert_close(fast,explicit,atol=1e-14,rtol=2e-12)
    for x,y in zip(gf,ge):torch.testing.assert_close(x,y,atol=1e-14,rtol=2e-11)


def test_masks_can_overlap_between_groups_but_not_within_one_mask():
    model,a,p,w,target=setup()
    model.objective(a,p,w[:2],target,[0,1],method='pair_cross',second_waves=w[2:],second_ids=[0,1])[0].backward()
    with pytest.raises(ValueError):model.estimate(a,p,w,[0,0])
    with pytest.raises(ValueError):model.estimate(a,p,w,[0])


def test_independent_product_exact_expectation_matches_infinite_wavefront_mse_gradient():
    model,a,p,_,target=setup(n=2,t=1)
    q=4
    indices=torch.arange(q,dtype=torch.float64)
    # Unit-amplitude DFT wavefronts have identity ensemble covariance.
    w=torch.exp(2j*torch.pi*indices[:,None]*indices[None,:]/q).reshape(q,2,2)
    values=torch.stack([model.estimate(a,p,w[m:m+1],list(ids))
                       for ids in itertools.combinations(range(q),2) for m in range(q)])
    residual=values-target
    exact_product=(residual[:,None]*residual[None,:]).mean()
    full_infinite=model.full_intensity(a,p,w)
    reference=(full_infinite-target).square().mean()
    torch.testing.assert_close(exact_product,reference,atol=1e-13,rtol=2e-12)
    gp=torch.autograd.grad(exact_product,(a,p),retain_graph=True)
    gr=torch.autograd.grad(reference,(a,p))
    for x,y in zip(gp,gr):torch.testing.assert_close(x,y,atol=1e-13,rtol=2e-11)


def test_legacy_mode_matches_historical_masked_asm_autograd():
    from example_inc.compare_asm_plane_subsampling import make_model
    torch.manual_seed(681)
    model=PhaseTileIntensityEstimator(8,4,633e-9,1e-5,.03,.05)
    historical=make_model(8,'cpu')
    a=(torch.rand(8,8)+.5).requires_grad_();p=torch.rand(8,8,requires_grad=True)
    w=torch.exp(2j*torch.pi*torch.rand(3,8,8));target=torch.rand(8,8)
    actual=model.estimate(a,p,w,[0,2],correction='legacy')
    mask=model.tile_masks[[0,2]].any(0)
    expected=historical(a,p,w,phase_mask=mask)*2
    torch.testing.assert_close(actual,expected,atol=1e-7,rtol=2e-4)
    ga=torch.autograd.grad((actual-target).square().mean(),(a,p),retain_graph=True)
    ge=torch.autograd.grad((expected-target).square().mean(),(a,p))
    for x,y in zip(ga,ge):torch.testing.assert_close(x,y,atol=1e-7,rtol=2e-4)


def test_cross_loss_and_gradients_normalize_fifty_wavefronts_per_branch():
    model,a,p,w,target=setup()
    second=w.roll(1,0).conj()
    small=model.objective(a,p,w,target,[0,2],method='pair_cross',
                          second_waves=second,second_ids=[1,2])[0]
    gs=torch.autograd.grad(small,(a,p))
    # Repeating a fixed ensemble must not change its average or either branch's gradient.
    fifty=model.objective(a,p,w.repeat(10,1,1),target,[0,2],method='pair_cross',
                          second_waves=second.repeat(10,1,1),second_ids=[1,2])[0]
    gf=torch.autograd.grad(fifty,(a,p))
    torch.testing.assert_close(fifty,small,atol=1e-13,rtol=2e-12)
    for x,y in zip(gs,gf):torch.testing.assert_close(x,y,atol=1e-13,rtol=2e-11)
