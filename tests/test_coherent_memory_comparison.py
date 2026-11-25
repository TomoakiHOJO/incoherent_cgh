"""Coherent retained-gradient comparison against independent FFT autograd."""
import numpy as np
import pytest
import torch

from optics.asm_memory_comparison import ComparisonConfig
from optics.coherent_memory_comparison import MatchedCoherentComparison
from optics.tilewise_cgh import window_at
from test_asm_memory_comparison import DEVICES, standard_linear, standard_shifted


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ("asm_gpu", "shifted_gpu", "shifted_ssd"))
@pytest.mark.parametrize("full", (False, True))
def test_coherent_manual_matches_autograd_and_defers_all_updates(tmp_path, monkeypatch, device, method, full):
    c = ComparisonConfig(16, 8, 4, wavefronts=1, z1=.005, rate=.02, mask_delta_pixels=1)
    model = MatchedCoherentComparison(c, method, device,
                    directory=tmp_path if method == "shifted_ssd" else None)
    target = torch.rand(16, 16, generator=torch.Generator().manual_seed(11)).numpy()
    state = model.state
    state.initialize(target)
    entire = (slice(None), slice(None))
    params = [state.read("phase", entire).clone().requires_grad_(),
              state.read("log_amplitude", ()).clone().requires_grad_()]
    adam = torch.optim.Adam(params, lr=.02)
    assert state.logical_bytes == 5*16*16*4+16
    pointer = id(state.arrays["grad_theta"])

    def forbidden(*args, **kwargs):
        raise AssertionError("Production coherent computation must be entirely manual")

    for origin in (None, None) if full else ((8, 0), (0, 8)):
        field = torch.exp(1j*params[0])*params[1].exp()
        if method == "asm_gpu":
            output = standard_linear(field, model.stage.otf)
            if origin is not None:
                output = output[window_at(origin, 8)]
        elif origin is not None:
            output = standard_shifted(field, model.stage, origin)
        else:
            output = torch.cat([torch.cat([standard_shifted(field, model.stage, (x,y))
                                for y in range(0,16,8)],dim=1) for x in range(0,16,8)],dim=0)
        wanted = torch.as_tensor(target,device=device)
        if origin is not None:
            wanted = wanted[window_at(origin, 8)]
        expected = (output.abs().square()-wanted).square().mean()
        adam.zero_grad(set_to_none=True)
        expected.backward()
        before = {name:state.read(name, () if name in state.scalar_names else entire).clone()
                  for name in ("phase","log_amplitude","m_theta","m_alpha","v_theta","v_alpha")}
        with monkeypatch.context() as ctx:
            ctx.setattr(torch.autograd.Function,"apply",classmethod(forbidden))
            ctx.setattr(torch.autograd,"grad",forbidden)
            ctx.setattr(torch.autograd,"backward",forbidden)
            ctx.setattr(torch.Tensor,"backward",forbidden)
            model.prepare()
            loss,residual=model.forward(None,origin)
            model.backward(None,origin,residual)
            for name,value in before.items():
                torch.testing.assert_close(state.read(name,() if name in state.scalar_names else entire),value,rtol=0,atol=0)
            torch.testing.assert_close(state.read("grad_theta",entire),params[0].grad,atol=3e-7,rtol=3e-5)
            torch.testing.assert_close(state.read("grad_alpha",()),params[1].grad,atol=3e-6,rtol=3e-5)
            state.update_moments()
            torch.testing.assert_close(state.read("phase",entire),params[0],atol=3e-6,rtol=3e-5)
            state.update_parameters()
        adam.step()
        torch.testing.assert_close(loss,expected,atol=3e-6,rtol=3e-5)
        for parameter,gradient,moment,variance in state.parameter_specs:
            index=0 if parameter=="phase" else 1
            window=entire if index==0 else ()
            torch.testing.assert_close(state.read(parameter,window),params[index],atol=3e-6,rtol=3e-5)
            torch.testing.assert_close(state.read(moment,window),adam.state[params[index]]["exp_avg"],atol=3e-7,rtol=3e-5)
            torch.testing.assert_close(state.read(variance,window),adam.state[params[index]]["exp_avg_sq"],atol=3e-7,rtol=3e-5)
        assert id(state.arrays["grad_theta"])==pointer
    if method=="shifted_ssd":
        assert all(isinstance(array,np.memmap) for array in state.arrays.values())


@pytest.mark.parametrize("device", DEVICES)
def test_coherent_storage_and_zero_skip_match_three_updates(tmp_path,device):
    c=ComparisonConfig(32,8,4,wavefronts=1,z1=.00002,rate=.02,mask_delta_pixels=1)
    models=[MatchedCoherentComparison(c,method,device,directory=tmp_path if method=="shifted_ssd" else None)
            for method in ("shifted_gpu","shifted_ssd")]
    for model in models:
        model.state.initialize(np.full((32,32),.5,dtype=np.float32))
        for name in ("m_theta","v_theta"):
            for window in model.windows:
                model.state.write(name,window,torch.full((8,8),.001,device=device))
    for origin in ((0,0),(24,24),(8,16)):
        expected=None
        for model in models:
            loss,residual=model.forward(None,origin)
            model.backward(None,origin,residual)
            model.state.update_moments();model.state.update_parameters()
            actual=[loss,residual,*[model.state.read(name,() if name in model.state.scalar_names else
                    (slice(None),slice(None))).clone() for name in model.state.names]]
            if expected is None: expected=actual
            else:
                for a,b in zip(actual,expected): torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5)
        assert models[0].skip_statistics(origin)["skipped"]>0
