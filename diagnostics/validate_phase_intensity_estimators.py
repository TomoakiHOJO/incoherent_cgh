"""Exact tiny-ensemble and Monte Carlo checks, separate from CGH training."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from optics.incoherent_phase_estimators import PhaseTileIntensityEstimator


def validate(output):
    torch.set_num_threads(4)
    generator=torch.Generator().manual_seed(20261124)
    n,q=2,4
    model=PhaseTileIntensityEstimator(n,1,633e-9,1e-5,.03,.05)
    amplitude=(.5+torch.rand(n,n,generator=generator,dtype=torch.float64)).requires_grad_()
    phase=torch.rand(n,n,generator=generator,dtype=torch.float64).requires_grad_()
    target=torch.rand(n,n,generator=generator,dtype=torch.float64)
    r=torch.arange(q,dtype=torch.float64)
    ensemble=torch.exp(2j*torch.pi*r[:,None]*r[None,:]/q).reshape(q,n,n)
    candidates=torch.stack([model.estimate(amplitude,phase,ensemble[m:m+1],list(mask))
        for mask in itertools.combinations(range(q),2) for m in range(q)])
    full=model.full_intensity(amplitude,phase,ensemble)
    reference=(full-target).square().mean()
    refgrad=torch.cat([x.flatten() for x in torch.autograd.grad(reference,(amplitude,phase),retain_graph=True)])
    residual=candidates-target
    pair_losses=(residual[:,None]*residual[None,:]).mean((-2,-1))
    exact=pair_losses.mean()
    exact_grad=torch.cat([x.flatten() for x in torch.autograd.grad(exact,(amplitude,phase),retain_graph=True)])
    torch.testing.assert_close(exact,reference,atol=1e-13,rtol=1e-11)
    torch.testing.assert_close(exact_grad,refgrad,atol=1e-13,rtol=1e-10)
    # Per-candidate Jacobians allow standard errors of the stochastic gradient
    # to be measured without retaining one graph per Monte Carlo draw.
    jac=[]
    for value in candidates.flatten():
        jac.append(torch.cat([x.flatten() for x in torch.autograd.grad(value,(amplitude,phase),retain_graph=True)]))
    jac=torch.stack(jac).reshape(len(candidates),n*n,-1)
    rr=residual.flatten(1)
    pair_grads=(rr[None,:,:,None]*jac[:,None]+rr[:,None,:,None]*jac[None,:]).mean(2)
    losses=pair_losses.detach().flatten();gradients=pair_grads.detach().reshape(-1,len(refgrad))
    torch.testing.assert_close(gradients.mean(0),refgrad,atol=1e-13,rtol=1e-10)
    draws=torch.randint(len(losses),(262144,),generator=generator)
    rows=[]
    for count in (128,2048,32768,262144):
        sample=draws[:count];lm=losses[sample].mean();gm=gradients[sample].mean(0)
        lse=losses[sample].std()/count**.5;gse=gradients[sample].std(0)/count**.5
        # Independently run autograd through exactly the sampled residual
        # product as a check on the gradient moment calculation.
        ia=sample//len(candidates);ib=sample%len(candidates)
        mc=(residual[ia]*residual[ib]).mean()
        mg=torch.cat([x.flatten() for x in torch.autograd.grad(mc,(amplitude,phase),retain_graph=True)])
        torch.testing.assert_close(mg,gm,atol=1e-13,rtol=1e-10)
        rows.append(dict(trials=count,loss=float(lm),loss_absolute_error=float((lm-reference).abs()),
            loss_standard_error=float(lse),gradient_relative_l2=float((gm-refgrad).norm()/refgrad.norm()),
            gradient_max_standardized_error=float(((gm-refgrad).abs()/gse.clamp_min(1e-30)).max())))
    result=dict(n=n,tile_size=1,total_tiles=q,retained=2,source_ensemble_size=q,
        mask_count=6,candidate_count=len(candidates),independent_pair_count=len(losses),
        seed=20261124,device='CPU',dtype='float64 / complex128 arithmetic; fixed float32-generated transfer',
        reference_loss=float(reference),exact_pair_loss=float(exact),
        exact_loss_absolute_error=float((exact-reference).abs()),
        exact_gradient_max_abs=float((exact_grad-refgrad).abs().max()),
        mask_mean_max_abs=float((candidates.mean(0)-full).abs().max()),
        reference_scope='DFT ensemble covariance is identity, hence its mean intensity equals the infinite independent pixel-phase mean. Its higher moments need not match continuous random phases. Exact independent-pair averaging removes dependence on those higher moments.',
        finite_wavefront_scope='Separate tests enumerate all masks for an unchanged finite wavefront set. That equality is not the same as taking an infinite-wavefront limit.',
        monte_carlo=rows)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path)
    validate(parser.parse_args().output)
