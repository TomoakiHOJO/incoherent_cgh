import pytest
import torch

from optics.tile_grid_propagation import CachedFullASM, CachedLatticeShiftedASM, ManualTwoPlane, SelectedManualShifted
from optics.incoherent_tile_propagation import IncoherentTilePropagation
from optics.shifted_asm import shifted_asm_frequency_grid, shifted_asm_bandlimit_mask


@pytest.mark.parametrize('t',[1,2,4,8,16,32,64,128])
def test_scaled_mask_keeps_zero_shift_dc(t):
    fx,fy=shifted_asm_frequency_grid(2*t,1e-5,dtype=torch.float32)
    mask=shifted_asm_bandlimit_mask(fx,fy,wavelength=633e-9,z=.03,pitch=1e-5,
                                  shift_x=0.,shift_y=0.,mask_type='hard' if t<=2 else 'soft',
                                  mask_delta_pixels=t/4,nyquist_average=True)
    assert mask[0,0].item()==1.


@pytest.mark.parametrize("t,mask_type,delta", [(1,'soft',16.),(2,'soft',16.),(4,'soft',16.),(8,'soft',16.),
                                              (1,'hard',.25),(2,'hard',.5),(4,'soft',1.),(8,'soft',2.)])
def test_lattice_matches_pairwise(t,mask_type,delta):
    n = 8
    torch.manual_seed(17)
    x = torch.randn((2,n,n), dtype=torch.complex64, requires_grad=True)
    options = dict(field_size=n,tile_size=t,wavelength=633e-9,pitch=1e-5,z=.03,
                   pad_factor=2,bandlimit=True,mask_type=mask_type,mask_delta_pixels=delta,
                   nyquist_average=True,transfer_phase_dtype=torch.float32,execution_mode="speed")
    reference = IncoherentTilePropagation(**options)
    fast = CachedLatticeShiftedASM(n,t,633e-9,1e-5,.03,"cpu",chunk=32,
                                   mask_type=mask_type,mask_delta_pixels=delta)
    expected = reference(x)
    actual = fast(x)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-4)
    g = torch.randn_like(actual)
    expected_grad, = torch.autograd.grad(expected,x,g)
    torch.testing.assert_close(fast(g,adjoint=True),expected_grad,atol=2e-6,rtol=2e-4)


@pytest.mark.parametrize("method", ["asm", "shifted"])
@pytest.mark.parametrize("masks", [(False,False),(True,False),(False,True),(True,True)])
def test_manual_two_plane(method,masks):
    n,t = 8,4
    torch.manual_seed(27)
    def stage(z):
        return (CachedFullASM(n,633e-9,1e-5,z,"cpu") if method=="asm" else
                CachedLatticeShiftedASM(n,t,633e-9,1e-5,z,"cpu"))
    model = ManualTwoPlane(stage(.03),stage(.05))
    a = (torch.rand(n,n)+.5).requires_grad_()
    p = torch.rand(n,n,requires_grad=True)
    w = torch.exp(2j*torch.pi*torch.rand(3,n,n))
    target = torch.rand(n,n)
    am = torch.ones(n,n); am[:4,:4] = 0
    pm = torch.ones(n,n); pm[4:,:4] = 0
    am,pm = (am if masks[0] else 1.),(pm if masks[1] else 1.)
    gain = 2.7
    loss = (gain*model.intensity(a,p,w,am,pm)-target).square().mean()
    ag,pg = torch.autograd.grad(loss,(a,p))
    lm,amg,pmg = model.loss_gradients(a,p,w,target,amplitude_mask=am,phase_mask=pm,gain=gain)
    torch.testing.assert_close(lm,loss)
    torch.testing.assert_close(amg,ag,atol=1e-7,rtol=2e-4)
    torch.testing.assert_close(pmg,pg,atol=1e-7,rtol=2e-4)


@pytest.mark.parametrize("subset", ["amplitude","phase","both","full"])
def test_selected_manual_matches_existing_autograd(subset):
    torch.manual_seed(92)
    model = SelectedManualShifted(16,8,633e-9,1e-5,.03,.05,"cpu")
    a = torch.rand(16,16,requires_grad=True)
    p = torch.rand(16,16,requires_grad=True)
    w = torch.exp(2j*torch.pi*torch.rand(3,16,16))
    target = torch.rand(16,16)
    ii = torch.tensor([0,2]) if subset in ("amplitude","both") else None
    jj = torch.tensor([1,3]) if subset in ("phase","both") else None
    actual = model.model(a,p,w,amplitude_tiles=ii,phase_tiles=jj)
    loss = (actual*4-target).square().mean()
    grads = torch.autograd.grad(loss,(a,p))
    lm,*manual = model.loss_gradients(a,p,w,target,amplitude_ids=ii,phase_ids=jj,gain=4.)
    torch.testing.assert_close(lm,loss)
    for x,y in zip(manual,grads):
        torch.testing.assert_close(x,y,atol=2e-7,rtol=2e-4)


@pytest.mark.parametrize('method', ['asm', 'shifted'])
@pytest.mark.parametrize('batch_size', [1, 2, 5])
def test_batched_wavefront_gradients_keep_global_mean_loss(method, batch_size):
    torch.manual_seed(719)
    n, t = 8, 4
    def stage(z):
        return (CachedFullASM(n, 633e-9, 1e-5, z, 'cpu') if method == 'asm' else
                CachedLatticeShiftedASM(n, t, 633e-9, 1e-5, z, 'cpu', mask_delta_pixels=t/4))
    model = ManualTwoPlane(stage(.03), stage(.05))
    a = (torch.rand(n,n) + .5).requires_grad_()
    p = torch.rand(n,n, requires_grad=True)
    w = torch.exp(2j * torch.pi * torch.rand(5,n,n))
    target = torch.rand(n,n)
    loss = (model.intensity(a,p,w) - target).square().mean()
    ag, pg = torch.autograd.grad(loss, (a,p))
    lm, am, pm = model.loss_gradients_batched(a,p,w,target,batch_size=batch_size)
    for actual, expected in zip((lm,am,pm),(loss,ag,pg)):
        torch.testing.assert_close(actual,expected,atol=1e-7,rtol=2e-4)
