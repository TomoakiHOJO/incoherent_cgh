import itertools
import pytest
import torch
from optics.incoherent_sampling_moments import (
    inclusion_probabilities,expected_subset_intensity,unbiased_subset_intensity,
    intensity_from_real_gram,real_wavefront_gram,tile_screen_contributions,
)
from optics.tile_grid_propagation import CachedFullASM


@pytest.mark.parametrize('k',[1,2,3,4])
def test_exact_enumeration_moments(k):
    torch.manual_seed(918)
    fields=torch.randn(4,7,3,3,dtype=torch.complex64)
    gram=real_wavefront_gram(fields)/7
    diagonal=gram.diagonal(dim1=0,dim2=1).sum(-1)
    full=fields.sum(0).abs().square().mean(0)
    masks=torch.zeros(len(list(itertools.combinations(range(4),k))),4)
    for row,ids in zip(masks,itertools.combinations(range(4),k)):row[list(ids)]=1
    actual=intensity_from_real_gram(gram,masks)
    explicit=torch.stack([fields[row.bool()].sum(0).abs().square().mean(0) for row in masks])
    torch.testing.assert_close(actual,explicit,rtol=2e-6,atol=2e-6)
    torch.testing.assert_close(actual.mean(0),expected_subset_intensity(full,diagonal,4,k))
    if k>1:
        ds=masks@gram.diagonal(dim1=0,dim2=1).movedim(-1,0).flatten(1)
        corrected=unbiased_subset_intensity(actual,ds.reshape_as(actual),4,k)
        torch.testing.assert_close(corrected.mean(0),full,rtol=2e-6,atol=2e-6)
    else:
        with pytest.raises(ValueError):unbiased_subset_intensity(actual,actual,4,k)


@pytest.mark.parametrize('plane',['amplitude','phase'])
def test_optical_contributions_match_masked_asm(plane):
    torch.manual_seed(919)
    n,t=8,4
    a=torch.rand(n,n)+.5;p=torch.rand(n,n)
    waves=torch.exp(2j*torch.pi*torch.rand(3,n,n))
    zh=CachedFullASM(n,633e-9,1e-5,.03,'cpu');z1=CachedFullASM(n,633e-9,1e-5,.05,'cpu')
    fields,powers=tile_screen_contributions(a,p,waves,zh,z1,t,plane)
    q=torch.exp(1j*p)
    torch.testing.assert_close(fields.sum(0),z1(zh(a*waves)*q),atol=2e-6,rtol=2e-5)
    mask=torch.zeros(n,n);mask[:4,:4]=1;mask[4:,4:]=1
    expected=z1(zh(a*mask*waves)*q) if plane=='amplitude' else z1(zh(a*waves)*q*mask)
    torch.testing.assert_close(fields[[0,3]].sum(0),expected,atol=2e-6,rtol=2e-5)
    incoming=a*waves if plane=='amplitude' else zh(a*waves)*q
    torch.testing.assert_close(powers.sum(),incoming.abs().square().sum((-2,-1)).mean())
