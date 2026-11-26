import torch
import pytest
from optics.incoherent import make_incoherent_model, screen_mse_terms
from archive.mtg4.batched_patch import BatchedLegacyIncoherentPatch


@pytest.mark.parametrize('origin', [(0,0),(4,4),(1,3),(-2,6),(7,-3)])
@pytest.mark.parametrize('zero_phase', [False,True])
def test_batched_legacy_fields_intensity_loss_and_both_gradients(origin, zero_phase):
    torch.manual_seed(73)
    reference=make_incoherent_model(8,633e-9,1e-5,.0001,.0002,
        method_zh='shifted',method_z1='sampled_shifted',tile_size=4,
        mask_type='soft',mask_delta_pixels=1,nyquist_average=True)
    fast=BatchedLegacyIncoherentPatch(reference, zh=.0001)
    a=(torch.rand(8,8)+.5).requires_grad_()
    p=(torch.zeros(8,8) if zero_phase else torch.rand(8,8)*6).requires_grad_()
    w=torch.exp(1j*torch.rand(3,8,8)*6)
    target=torch.rand(8,8)
    expected_fields=reference.screens['Z1'].patch(
        reference.ph(a*w)*torch.exp(1j*p),*origin)
    actual_fields=fast.complex_fields(a,p,w,origin)
    torch.testing.assert_close(actual_fields,expected_fields,rtol=5e-6,atol=2e-6)
    expected=expected_fields.abs().square().mean(0)
    actual=fast(a,p,w,origin)
    torch.testing.assert_close(actual,expected,rtol=5e-6,atol=2e-6)
    scale=(11/8)**2
    le=screen_mse_terms(expected,target,origin,scale=scale)[0]
    la=screen_mse_terms(actual,target,origin,scale=scale)[0]
    torch.testing.assert_close(la,le,rtol=5e-6,atol=2e-6)
    ge=torch.autograd.grad(le,(a,p));ga=torch.autograd.grad(la,(a,p))
    for x,y in zip(ga,ge):torch.testing.assert_close(x,y,rtol=3e-5,atol=2e-6)
