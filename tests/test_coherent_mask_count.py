import itertools

import pytest
import torch

from optics.coherent_sampling import CoherentTileMaskEstimator
from optics.incoherent_phase_estimators import residual_u_statistic


def fixture():
    torch.manual_seed(285)
    model = CoherentTileMaskEstimator(4, 2)
    p = torch.rand(4, 4, dtype=torch.float64, requires_grad=True)
    a = torch.tensor(.12, dtype=torch.float64, requires_grad=True)
    target = torch.rand(4, 4, dtype=torch.float64)
    subsets = list(itertools.combinations(range(4), 2))
    return model, p, a, target, subsets


def test_corrected_intensity_all_masks_and_u2_gradients_are_unbiased():
    model, p, a, target, subsets = fixture()
    estimates = model.corrected_intensity_estimates(p, subsets, a)
    full = model.reference(model.field(p, a)).abs().square()
    torch.testing.assert_close(estimates.mean(0), full, atol=2e-13, rtol=2e-11)
    assignments = torch.tensor(list(itertools.product(range(len(subsets)), repeat=2)))
    fields = estimates[assignments].transpose(0, 1)
    loss = residual_u_statistic(fields, target.expand(len(assignments), -1, -1))
    reference = (full-target).square().mean()
    torch.testing.assert_close(loss, reference, atol=2e-12, rtol=2e-11)
    gradient = torch.autograd.grad(loss, (p, a), retain_graph=True)
    expected = torch.autograd.grad(reference, (p, a))
    for x,y in zip(gradient, expected):torch.testing.assert_close(x,y,atol=2e-11,rtol=2e-10)


def test_b2_is_residual_product_and_shared_vs_unshared_optics_match():
    model,p,a,target,subsets = fixture()
    masks = [subsets[i] for i in [0,2,3,0,2,1,4,5]]
    shared = model.corrected_intensity_estimates(p,masks,a,share_tile_fields=True)
    unshared = model.corrected_intensity_estimates(p,masks,a,share_tile_fields=False)
    torch.testing.assert_close(shared,unshared,atol=2e-13,rtol=2e-11)
    product = ((unshared[0]-target)*(unshared[1]-target)).mean()
    loss = residual_u_statistic(unshared[:2],target)
    torch.testing.assert_close(loss,product,atol=2e-13,rtol=2e-11)
    for value in [shared,unshared]:
        gradients = torch.autograd.grad(residual_u_statistic(value,target),(p,a),retain_graph=True)
        if value is shared:reference = gradients
        else:
            for x,y in zip(gradients,reference):torch.testing.assert_close(x,y,atol=2e-12,rtol=2e-10)


@pytest.mark.parametrize('b',[2,4,8,16,32])
def test_unshared_field_counts_are_exact(b):
    model,p,a,target,subsets = fixture()
    masks = [subsets[i%len(subsets)] for i in range(b)]
    estimates = model.corrected_intensity_estimates(p,masks,a)
    residual_u_statistic(estimates,target).backward()
    assert model.counts['training_forward'] == b*2
    assert model.counts['training_adjoint'] == b*2


def test_vector_gradient_hoeffding_variance_formula_by_exact_enumeration():
    model,p,a,target,subsets = fixture()
    images = model.corrected_intensity_estimates(p,subsets,a)
    full = model.reference(model.field(p,a)).abs().square()
    def gradient(loss):
        return torch.cat([v.flatten() for v in torch.autograd.grad(loss,(p,a),retain_graph=True)])
    truth = gradient((full-target).square().mean())
    kernel = torch.stack([gradient(((x-target)*(y-target)).mean()) for x in images for y in images])
    q = len(subsets);kernel = kernel.reshape(q,q,-1)
    h1 = kernel.mean(1)-truth
    h2 = kernel-truth-h1[:,None]-h1[None,:]
    v1 = h1.square().sum(-1).mean()
    v2 = h2.square().sum(-1).mean()
    for b in [2,3,4]:
        assignments = torch.tensor(list(itertools.product(range(q),repeat=b)))
        estimates = sum(kernel[assignments[:,i],assignments[:,j]]
                        for i,j in itertools.combinations(range(b),2))/(b*(b-1)/2)
        actual = (estimates-truth).square().sum(-1).mean()
        expected = 4*v1/b+2*v2/(b*(b-1))
        torch.testing.assert_close(actual,expected,atol=2e-11,rtol=2e-10)


def test_single_mask_mse_includes_parameter_dependent_variance_penalty():
    model,p,a,target,subsets = fixture()
    images = model.corrected_intensity_estimates(p,subsets,a)
    full = model.reference(model.field(p,a)).abs().square()
    ordinary_mse = (images-target).square().mean()
    reference_mse = (full-target).square().mean()
    variance_penalty = (images-images.mean(0)).square().mean()
    torch.testing.assert_close(ordinary_mse,reference_mse+variance_penalty,atol=2e-12,rtol=2e-11)
    ordinary_grad = torch.autograd.grad(ordinary_mse,(p,a),retain_graph=True)
    full_grad = torch.autograd.grad(reference_mse,(p,a),retain_graph=True)
    penalty_grad = torch.autograd.grad(variance_penalty,(p,a))
    for x,y,z in zip(ordinary_grad,full_grad,penalty_grad):
        torch.testing.assert_close(x-y,z,atol=2e-11,rtol=2e-10)
    assert penalty_grad[1].abs()>1e-6
