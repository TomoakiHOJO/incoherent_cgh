import unittest

import torch

from optics.compact_shifted_asm import CompactTiledShiftedAngularSpectrum
from optics.shifted_asm import tiled_shifted_asm, shifted_asm_tile
from optics.shifted_asm import shifted_asm_transfer_function
from optics.propagation import AngularSpectrum
from types import SimpleNamespace


class CompactShiftedAsmTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(347)

    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_full_field_and_input_gradient_match_large_fft(self):
        g = torch.Generator().manual_seed(753)
        for pad in (2, 4, 8, 16):
            for mask in ("hard", "soft", "inward"):
                with self.subTest(pad=pad, mask=mask):
                    opts = dict(tile_size=4, wavelength=633e-9, z=.0004,
                                pitch=1e-5, pad_factor=pad, mask_type=mask,
                                mask_delta_pixels=1, nyquist_average=True)
                    model = CompactTiledShiftedAngularSpectrum(field_size=8, **opts)
                    u = torch.randn((8, 8), dtype=torch.complex64, generator=g,
                                    requires_grad=True)
                    weights = torch.rand((8, 8), generator=g)
                    actual = model(u)
                    expected = tiled_shifted_asm(u, **opts)
                    torch.testing.assert_close(actual, expected, rtol=3e-5, atol=2e-6)
                    ga = torch.autograd.grad((weights*actual.abs().square()).sum(), u)[0]
                    ge = torch.autograd.grad((weights*expected.abs().square()).sum(), u)[0]
                    torch.testing.assert_close(ga, ge, rtol=5e-5, atol=3e-6)

    def test_unmasked_operator_is_preserved(self):
        opts = dict(tile_size=4, wavelength=633e-9, z=.0004, pitch=1e-5,
                    pad_factor=8, bandlimit=False)
        u = torch.randn((8, 8), dtype=torch.complex64)
        model = CompactTiledShiftedAngularSpectrum(field_size=8, **opts)
        torch.testing.assert_close(model(u), tiled_shifted_asm(u, **opts),
                                   rtol=3e-5, atol=3e-6)

    def test_one_full_field_block_matches_precise_normal_asm_and_gradient(self):
        n=8;wl=633e-9;pitch=1e-5;z=.0004
        compact=CompactTiledShiftedAngularSpectrum(n,n,wl,z,pitch,8,bandlimit=False)
        native=AngularSpectrum(SimpleNamespace(nx=n,ny=n,lambdas=wl),z,pitch,pitch,8)
        native.otf=shifted_asm_transfer_function(n*8,wavelength=wl,z=z,pitch=pitch,
                    shift_x=0,shift_y=0,dtype=torch.complex64,bandlimit=False)
        u=torch.randn((n,n),dtype=torch.complex64,requires_grad=True)
        weights=torch.rand((n,n));a,b=compact(u),native(u)
        torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
        ga=torch.autograd.grad((weights*a.abs().square()).sum(),u)[0]
        gb=torch.autograd.grad((weights*b.abs().square()).sum(),u)[0]
        torch.testing.assert_close(ga,gb,rtol=3e-5,atol=3e-6)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_experiment_sized_tile_pair_on_cuda(self):
        for z in (.05, .20):
            for pad in (4, 8, 16):
                with self.subTest(z=z, pad=pad):
                    opts = dict(tile_size=64, wavelength=633e-9, z=z,
                                pitch=1e-5, pad_factor=pad, mask_type="soft",
                                mask_delta_pixels=16, nyquist_average=True)
                    model = CompactTiledShiftedAngularSpectrum(field_size=128,
                                                              device="cuda", **opts)
                    u = torch.zeros((128, 128), device="cuda", dtype=torch.complex64)
                    u[:64, :64] = torch.randn((64, 64), device="cuda", dtype=torch.complex64)
                    u.requires_grad_()
                    actual = model(u)[64:, :64]
                    tile_options = {k: v for k, v in opts.items() if k != "tile_size"}
                    expected = shifted_asm_tile(u[:64, :64], shift_x=64e-5,
                                                shift_y=0, **tile_options)
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=2e-6)
                    weights = torch.rand_like(actual.real)
                    ga = torch.autograd.grad((weights*actual.abs().square()).sum(), u)[0][:64, :64]
                    ge = torch.autograd.grad((weights*expected.abs().square()).sum(), u)[0][:64, :64]
                    torch.testing.assert_close(ga, ge, rtol=2e-4, atol=3e-6)


if __name__ == "__main__":
    unittest.main()
