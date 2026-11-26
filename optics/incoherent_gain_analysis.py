"""Exhaustive mask moments and power-correction diagnostics."""

import itertools

import torch

from optics.incoherent_sampling_moments import (
    expected_subset_intensity, inclusion_probabilities, intensity_from_real_gram, unbiased_subset_intensity,
)


def error_metrics(image,reference):
    residual=image-reference
    return dict(mse=residual.square().mean().item(),
                nmse=(residual.square().sum()/reference.square().sum()).item(),
                mean_ratio=(image.mean()/reference.mean()).item())


@torch.no_grad()
def enumerate_masks(case, plane, gram, powers, target, *, retained_counts, save_mean=None):
    q=gram.shape[0]
    full=gram.sum((0,1));diagonal=gram.diagonal(dim1=0,dim2=1).movedim(-1,0)
    diag=diagonal.sum(0);fullpower=powers.sum()
    rows=[]
    for k in retained_counts:
        ids=list(itertools.combinations(range(q),k));count=len(ids)
        masks=torch.zeros(count,q,device=gram.device)
        for start in range(0,count,256):
            batch=torch.tensor(ids[start:start+256],device=gram.device)
            masks[torch.arange(start,start+len(batch),device=gram.device)[:,None],batch]=1
        p,pair=inclusion_probabilities(q,k)
        methods=['none','inverse_p','plane_power']+(['pair_corrected'] if k>1 else [])
        accum={m:dict(image=torch.zeros_like(full,dtype=torch.float64),squared_error=full.new_zeros((),dtype=torch.float64),
                      target_error=full.new_zeros((),dtype=torch.float64),negative=full.new_zeros((),dtype=torch.float64),
                      gain=full.new_zeros((),dtype=torch.float64),power_ratio=full.new_zeros((),dtype=torch.float64)) for m in methods}
        raw_inner=full.new_zeros((),dtype=torch.float64);raw_norm=raw_inner.clone()
        for mask in masks.split(64):
            intensity=intensity_from_real_gram(gram,mask)
            ds=(mask@diagonal.flatten(1)).reshape_as(intensity)
            selectedpower=mask@powers
            if torch.any(selectedpower<=0):raise RuntimeError('Zero selected power requires an explicit physical policy')
            gains=dict(none=torch.ones_like(selectedpower),inverse_p=torch.ones_like(selectedpower)/p,
                       plane_power=fullpower/selectedpower)
            raw_inner.add_((intensity*full).mean((-2,-1)).sum(dtype=torch.float64))
            raw_norm.add_(intensity.square().mean((-2,-1)).sum(dtype=torch.float64))
            for method in methods:
                image=(unbiased_subset_intensity(intensity,ds,q,k) if method=='pair_corrected' else
                       intensity*gains[method][:,None,None])
                item=accum[method]
                item['image'].add_(image.sum(0,dtype=torch.float64))
                item['squared_error'].add_((image-full).square().mean((-2,-1)).sum(dtype=torch.float64))
                item['target_error'].add_((image-target).square().mean((-2,-1)).sum(dtype=torch.float64))
                item['negative'].add_((image<0).sum(dtype=torch.float64))
                if method!='pair_corrected':
                    item['gain'].add_(gains[method].sum(dtype=torch.float64))
                    item['power_ratio'].add_((gains[method]*selectedpower/fullpower).sum(dtype=torch.float64))
        rawmean=accum['none']['image']/count
        expected=expected_subset_intensity(full,diag,q,k)
        torch.testing.assert_close(rawmean.float(),expected,atol=4e-6,rtol=3e-5)
        for method,item in accum.items():
            mean=(item['image']/count).float()
            m=error_metrics(mean,full)
            e_mse=(item['squared_error']/count).item()
            variance=e_mse-m['mse']
            assert variance>=-1e-5,(case,plane,k,method,variance)
            row=dict(case=case,plane=plane,k=k,method=method,all_masks=count,
                     intensity_gain_mean=None if method=='pair_corrected' else (item['gain']/count).item(),
                     plane_power_ratio=None if method=='pair_corrected' else (item['power_ratio']/count).item(),
                     mean_image_mse_vs_full=m['mse'],mean_image_nmse_vs_full=m['nmse'],mean_intensity_ratio=m['mean_ratio'],
                     expected_sample_mse_vs_full=e_mse,mask_variance_mean=variance,
                     expected_sample_mse_vs_target=(item['target_error']/count).item(),
                     negative_pixel_fraction=(item['negative']/(count*full.numel())).item())
            rows.append(row)
            if save_mean is not None:
                save_mean(k, method, mean)
            if method=='pair_corrected':
                torch.testing.assert_close(mean,full,rtol=3e-5,atol=5e-6)
        # Diagnostic scalar estimates use the full reference and are not practical defaults.
        for method,gain in [('screen_mean_oracle',(full.mean()/rawmean.mean()).item()),
                            ('mse_scalar_oracle',(raw_inner/raw_norm).item())]:
            mean=(rawmean*gain).float();m=error_metrics(mean,full)
            e_mse=(gain*gain*raw_norm/count-2*gain*raw_inner/count+full.square().mean()).item()
            rows.append(dict(case=case,plane=plane,k=k,method=method,all_masks=count,
                             intensity_gain_mean=gain,plane_power_ratio=gain*p,
                             mean_image_mse_vs_full=m['mse'],mean_image_nmse_vs_full=m['nmse'],mean_intensity_ratio=m['mean_ratio'],
                             expected_sample_mse_vs_full=e_mse,mask_variance_mean=e_mse-m['mse'],
                             expected_sample_mse_vs_target=None,negative_pixel_fraction=0.))
            if save_mean is not None:
                save_mean(k, method, mean)

    return rows
