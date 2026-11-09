import math
import unittest

import torch

from optics.bandlimited_asm import BandLimitedAngularSpectrum
from optics.shifted_asm import shifted_asm_tile


class BandLimitedAsmTest(unittest.TestCase):
    def test_zero_shift_matches_existing_field_and_gradient(self):
        g = torch.Generator().manual_seed(271)
        for mask in ('hard', 'soft', 'inward'):
            for pad in (2, 4):
                with self.subTest(mask=mask, pad=pad):
                    opts = dict(wavelength=633e-9, z=.003, pitch=1e-5,
                                pad_factor=pad, mask_type=mask,
                                mask_delta_pixels=1, nyquist_average=True)
                    u = torch.randn(8, 8, dtype=torch.complex64,
                                    generator=g, requires_grad=True)
                    weights = torch.rand(8, 8, generator=g)
                    actual = BandLimitedAngularSpectrum(8, **opts)(u)
                    expected = shifted_asm_tile(u, shift_x=0, shift_y=0, **opts)
                    torch.testing.assert_close(actual, expected)
                    ga = torch.autograd.grad((weights*actual.abs().square()).sum(), u)[0]
                    ge = torch.autograd.grad((weights*expected.abs().square()).sum(), u)[0]
                    torch.testing.assert_close(ga, ge)

    def test_batched_field_and_gradient(self):
        model = BandLimitedAngularSpectrum(8, 633e-9, .003, 1e-5,
                                          mask_delta_pixels=1)
        u = torch.randn(3, 8, 8, dtype=torch.complex64, requires_grad=True)
        a = model(u)
        b = torch.stack([model(x) for x in u])
        torch.testing.assert_close(a, b)
        ga = torch.autograd.grad(a.abs().square().sum(), u)[0]
        gb = torch.autograd.grad(b.abs().square().sum(), u)[0]
        torch.testing.assert_close(ga, gb)

    def test_short_distance_mask_is_unity(self):
        a = BandLimitedAngularSpectrum(16, 633e-9, .0001, 1e-5,
                                      mask_delta_pixels=1)
        b = BandLimitedAngularSpectrum(16, 633e-9, .0001, 1e-5,
                                      bandlimit=False)
        torch.testing.assert_close(a.otf, b.otf, rtol=0, atol=0)

    def test_soft_transition_begins_at_predicted_distance(self):
        n=16; pitch=1e-5; wl=633e-9; delta=1
        f=1/(2*pitch); fz=math.sqrt(wl**-2-2*f*f)
        onset=(n*pitch-delta*pitch)*fz/f
        a=BandLimitedAngularSpectrum(n,wl,onset*.99,pitch,mask_delta_pixels=delta)
        b=BandLimitedAngularSpectrum(n,wl,onset*1.01,pitch,mask_delta_pixels=delta)
        torch.testing.assert_close(a.otf.abs(),torch.ones_like(a.otf.real),rtol=1e-6,atol=1e-7)
        self.assertLess(float(b.otf.abs().min()),.9999)

    def test_complex128_and_invalid_parameters(self):
        model=BandLimitedAngularSpectrum(4,633e-9,.001,1e-5,dtype=torch.complex128)
        self.assertEqual(model(torch.ones(4,4,dtype=torch.complex128)).dtype,torch.complex128)
        for kwargs in ({'field_size':True},{'pad_factor':0},{'z':float('nan')},
                       {'pitch':-1},{'dtype':torch.float32}):
            opts=dict(field_size=4,wavelength=633e-9,z=.001,pitch=1e-5)
            opts.update(kwargs)
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                BandLimitedAngularSpectrum(**opts)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_matches_cpu(self):
        cpu=BandLimitedAngularSpectrum(32,633e-9,.01,1e-5,mask_delta_pixels=2)
        gpu=BandLimitedAngularSpectrum(32,633e-9,.01,1e-5,mask_delta_pixels=2,device='cuda')
        torch.manual_seed(127)
        u=torch.randn(2,32,32,dtype=torch.complex64,requires_grad=True)
        v=u.detach().cuda().requires_grad_()
        a,b=cpu(u),gpu(v)
        torch.testing.assert_close(a,b.cpu(),rtol=1e-4,atol=3e-6)
        ga=torch.autograd.grad(a.abs().square().sum(),u)[0]
        gb=torch.autograd.grad(b.abs().square().sum(),v)[0]
        torch.testing.assert_close(ga,gb.cpu(),rtol=1e-4,atol=3e-6)


if __name__=='__main__':
    unittest.main()
