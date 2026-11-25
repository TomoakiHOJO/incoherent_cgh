"""Tile-mask intensity moments for incoherent two-hologram propagation.

The optical fields use the existing linear propagators. Selection expectations
are exact for a fixed finite set of wavefronts; ensemble-incoherent limits are
separate from these mask expectations.
"""
import torch


def inclusion_probabilities(total, retained):
    if not isinstance(total,int) or total<2 or not isinstance(retained,int) or not 1<=retained<=total:
        raise ValueError('Need total >= 2 and 1 <= retained <= total')
    return retained/total,retained*(retained-1)/(total*(total-1))


def expected_subset_intensity(full,diagonal,total,retained):
    p,q=inclusion_probabilities(total,retained)
    return p*diagonal+q*(full-diagonal)


def unbiased_subset_intensity(intensity,selected_diagonal,total,retained):
    p,q=inclusion_probabilities(total,retained)
    if q==0:
        raise ValueError('One selected tile contains no inter-tile interference information')
    return selected_diagonal/p+(intensity-selected_diagonal)/q


def unbiased_two_plane_intensity(fields,total_amplitude,total_phase):
    """Finite-wave unbiased intensity for independent subsets at two planes.

    fields[a,p,...] is the complex screen contribution of one selected
    amplitude/phase tile pair. No tile-pair Gram matrix is formed. Double
    accumulation limits cancellation between the four moment categories;
    propagation precision is unchanged and every term remains differentiable.
    """
    if fields.ndim < 3 or not fields.is_complex():
        raise ValueError('Expected complex fields [k_amplitude,k_phase,...]')
    ka,kp=fields.shape[:2]
    pa,qa=inclusion_probabilities(total_amplitude,ka)
    pp,qp=inclusion_probabilities(total_phase,kp)
    if qa==0 or qp==0:raise ValueError('Need at least two selected tiles per plane')
    aa,ba,ap,bp=1/pa,1/qa,1/pp,1/qp
    def power(value):return value.abs().to(torch.float64).square()
    all_pairs=power(fields.sum((0,1)))
    same_amplitude=power(fields.sum(1)).sum(0)
    same_phase=power(fields.sum(0)).sum(0)
    same_both=power(fields).sum((0,1))
    return (ba*bp*all_pairs+(aa-ba)*bp*same_amplitude+
            ba*(ap-bp)*same_phase+(aa-ba)*(ap-bp)*same_both)


def intensity_from_real_gram(gram,masks):
    if gram.ndim<3 or gram.shape[0]!=gram.shape[1] or masks.ndim!=2 or masks.shape[1]!=gram.shape[0]:
        raise ValueError('Expected Gram (Q,Q,...) and masks (B,Q)')
    weights=(masks[:,:,None]*masks[:,None,:]).flatten(1)
    result=weights@gram.flatten(2).flatten(0,1)
    return result.reshape(len(masks),*gram.shape[2:])


def real_wavefront_gram(contributions):
    """Sum (not average) Re(b_i conj(b_j)) over wavefronts."""
    if contributions.ndim!=4 or not contributions.is_complex():
        raise ValueError('Expected complex contributions (Q,M,N,N)')
    q,m,h,w=contributions.shape
    values=contributions.reshape(q,m,h*w)
    return torch.einsum('imx,jmx->ijx',values.real,values.real).add_(
           torch.einsum('imx,jmx->ijx',values.imag,values.imag)).reshape(q,q,h,w)


@torch.no_grad()
def tile_screen_contributions(amplitude,phase,waves,zh,z1,tile_size,plane):
    """Screen fields from one masked plane's disjoint tiles, before intensity."""
    n=amplitude.shape[0]
    if amplitude.shape!=(n,n) or phase.shape!=(n,n) or n%tile_size or plane not in ('amplitude','phase'):
        raise ValueError('Invalid hologram shapes, tile size or plane')
    factor=torch.exp(1j*phase)
    full_input=amplitude*waves
    stage_input=full_input if plane=='amplitude' else zh(full_input)*factor
    powers=[];outputs=[]
    for top in range(0,n,tile_size):
        for left in range(0,n,tile_size):
            window=(slice(top,top+tile_size),slice(left,left+tile_size))
            masked=torch.zeros_like(stage_input)
            masked[...,*window]=stage_input[...,*window]
            powers.append(masked.abs().square().sum((-2,-1)).mean())
            output=z1(zh(masked)*factor) if plane=='amplitude' else z1(masked)
            outputs.append(output)
    return torch.stack(outputs),torch.stack(powers)
