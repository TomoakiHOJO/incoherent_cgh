"""Coherent mask-count diagnostics and optical model construction."""

import numpy as np
import torch

from optics.coherent_sampling import CoherentTileMaskEstimator
from optics.incoherent_phase_estimators import residual_u_statistic
from optics.sampling_statistics import Moments


def make_mask_count_model(args, device):
    return CoherentTileMaskEstimator(args.n,args.tile,z=args.z1,device=device,
        wavelength=args.wavelength,pitch=args.pitch,propagation='asm',field_batch=args.field_batch)


def mask_gradient_statistics(optics, phase, scale, target, masks, mask_counts, *, progress=None):
    """Estimate gradient covariance and the U2 Hoeffding projections."""
    trials = len(masks)
    full=optics._propagate(optics.field(phase,scale))
    mean_intensity=full.abs().square().to(torch.float64)
    residual=mean_intensity-target
    def gradient(loss, retain=False):
        return torch.cat([g.flatten() for g in torch.autograd.grad(loss,(phase,scale),retain_graph=retain)])
    truth=gradient(residual.square().mean(),True).detach()
    v1_samples,v2_samples=Moments(),Moments()
    rows=[];vectors={'true_gradient':truth.cpu().numpy()}
    for b in mask_counts:
        moments=Moments();raw=[];errors=[];cosines=[]
        for trial in range(trials):
            estimates=optics.corrected_intensity_estimates(phase,masks[trial,:b],scale,share_tile_fields=False)
            loss=residual_u_statistic(estimates,target)
            g=gradient(loss,retain=b==2).detach()
            if not bool(torch.isfinite(g).all()):raise RuntimeError('Nonfinite diagnostic gradient')
            moments.add(g);raw.append(g.cpu().numpy())
            errors.append(float((g-truth).double().square().sum()))
            cosines.append(float(torch.dot(g,truth)/(g.norm()*truth.norm()).clamp_min(1e-30)))
            if b==2:
                # Conditional Hoeffding projections of the *gradient kernel*.
                # Both corrected and full intensity branches differentiate.
                first=gradient(((estimates[0]-target)*residual).mean(),True).detach()
                second=gradient(((estimates[1]-target)*residual).mean(),True).detach()
                v1_samples.add(first-truth);v1_samples.add(second-truth)
                v2_samples.add(g-first-second+truth)
            del estimates,loss,g
        variance=moments.variance()
        row=dict(independent_masks=b,trials=trials,gradient_covariance_trace=float(variance.sum()),
            phase_covariance_trace=float(variance[:-1].sum()),log_amplitude_variance=float(variance[-1]),
            mean_squared_gradient_error=float(np.mean(errors)),mean_gradient_error_l2=float((moments.mean-truth).norm()),
            relative_mean_gradient_error=float((moments.mean-truth).norm()/truth.norm()),
            mean_cosine_similarity=float(np.mean(cosines)),std_cosine_similarity=float(np.std(cosines,ddof=1)),
            per_trial_squared_error=errors,per_trial_cosine_similarity=cosines)
        rows.append(row);vectors[f'B{b}']=np.asarray(raw)
        if progress is not None:
            progress(b, row['gradient_covariance_trace'])
    v1=float(v1_samples.variance().sum());v2=float(v2_samples.variance().sum())
    for row in rows:
        b=row['independent_masks'];row['theory_variance']=4*v1/b+2*v2/(b*(b-1))
        row['measured_over_theory']=row['gradient_covariance_trace']/row['theory_variance']
    return truth, v1, v2, rows, vectors
