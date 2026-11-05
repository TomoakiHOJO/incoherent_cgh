"""Opt-in endpoint symmetry, backward compatibility, and adjoint correctness."""
import unittest

import torch

from optics.shifted_asm import (
    shifted_asm_bandlimit_mask, shifted_asm_frequency_grid, shifted_asm_tile,
    tiled_shifted_asm, TiledShiftedAngularSpectrum,
)
from optics.shifted_asm_adjoint import shifted_asm_tile_adjoint
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.shifted_asm_patch_manual import backward_patch, patch_loss_and_output_gradient
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum
from optics.tiled_inverse_ram import TiledInverseRamConfig, forward_pass, backward_pass


MODES = (
    dict(mask_type='hard', boundary_weight=0),
    dict(mask_type='hard', boundary_weight=.5),
    dict(mask_type='hard', boundary_weight=1),
    dict(mask_type='soft', mask_delta_pixels=8),
    dict(mask_type='inward', mask_delta_pixels=8),
)


def research_reference(fx, fy, **kwargs):
    """Original four-full-grid research evaluation, independent of optimized path."""
    m=fx.shape[0]; i=m//2
    original=shifted_asm_bandlimit_mask(fx,fy,**kwargs)
    if m%2:return original
    plus_x=fx.clone();plus_x[i,:]*=-1
    plus_y=fy.clone();plus_y[:,i]*=-1
    row=shifted_asm_bandlimit_mask(plus_x,fy,**kwargs)
    col=shifted_asm_bandlimit_mask(fx,plus_y,**kwargs)
    both=shifted_asm_bandlimit_mask(plus_x,plus_y,**kwargs)
    result=original.clone()
    result[i,:]=(original[i,:]+row[i,:])/2
    result[:,i]=(original[:,i]+col[:,i])/2
    result[i,i]=(original[i,i]+row[i,i]+col[i,i]+both[i,i])/4
    return result


class NyquistAverageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads=torch.get_num_threads();torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_same_research_mask_for_all_49_shifts_and_mask_types(self):
        fx,fy=shifted_asm_frequency_grid(128,1e-5)
        interior=torch.ones_like(fx,dtype=torch.bool);interior[64,:]=False;interior[:,64]=False
        for mode in MODES:
            for x in range(-3,4):
                for y in range(-3,4):
                    with self.subTest(mode=mode,x=x,y=y):
                        kw=dict(wavelength=633e-9,z=.03,pitch=1e-5,shift_x=x*64e-5,shift_y=y*64e-5,**mode)
                        old=shifted_asm_bandlimit_mask(fx,fy,**kw)
                        default_false=shifted_asm_bandlimit_mask(fx,fy,**kw,nyquist_average=False)
                        actual=shifted_asm_bandlimit_mask(fx,fy,**kw,nyquist_average=True)
                        torch.testing.assert_close(old,default_false,rtol=0,atol=0)
                        torch.testing.assert_close(actual,research_reference(fx,fy,**kw),rtol=0,atol=0)
                        torch.testing.assert_close(actual[interior],old[interior],rtol=0,atol=0)
                        self.assertEqual(float(actual[0,0]),float(old[0,0]))

    def test_known_half_edges_and_quarter_corner(self):
        fx,fy=shifted_asm_frequency_grid(128,1e-5)
        for mode in (dict(mask_type='hard',boundary_weight=.5),dict(mask_type='soft',mask_delta_pixels=8)):
            for shift in (64e-5,-64e-5):
                kw=dict(wavelength=633e-9,z=.03,pitch=1e-5,shift_x=shift,shift_y=shift,**mode)
                new=shifted_asm_bandlimit_mask(fx,fy,**kw,nyquist_average=True)
                self.assertEqual(float(new[64,64]),.25)
                sign=32 if shift>0 else 96
                self.assertEqual(float(new[64,sign]),.5)
                self.assertEqual(float(new[sign,64]),.5)
                self.assertEqual(float(new[0,64]),.25)
                self.assertEqual(float(new[64,0]),.25)

    def test_odd_fft_grid_is_unchanged(self):
        fx,fy=shifted_asm_frequency_grid(15,1e-5)
        kw=dict(wavelength=633e-9,z=.03,pitch=1e-5,shift_x=6.5e-5,shift_y=0,mask_type='soft')
        torch.testing.assert_close(shifted_asm_bandlimit_mask(fx,fy,**kw),
            shifted_asm_bandlimit_mask(fx,fy,**kw,nyquist_average=True),atol=0,rtol=0)

    def test_disabled_bandlimit_ignores_endpoint_option(self):
        u=torch.ones((4,4),dtype=torch.complex64)
        kw=dict(wavelength=633e-9,z=.0003,pitch=1e-5,shift_x=.5e-5,shift_y=0,bandlimit=False)
        torch.testing.assert_close(shifted_asm_tile(u,**kw),shifted_asm_tile(u,**kw,nyquist_average=True),atol=0,rtol=0)

    def test_enabled_even_grid_rejects_fractional_pixel_shifts(self):
        u=torch.ones((4,4),dtype=torch.complex64)
        kw=dict(wavelength=633e-9,z=.0003,pitch=1e-5,shift_x=.5e-5,shift_y=0)
        shifted_asm_tile(u,**kw)  # existing opt-out behavior remains supported
        with self.assertRaisesRegex(ValueError,'integer-pixel'):
            shifted_asm_tile(u,**kw,nyquist_average=True)
        with self.assertRaisesRegex(ValueError,'integer-pixel'):
            shifted_asm_tile_adjoint(u,**kw,nyquist_average=True)

    def test_evanescent_samples_and_option_validation(self):
        fx,fy=shifted_asm_frequency_grid(8,1e-8)
        kw=dict(wavelength=633e-9,z=.0003,pitch=1e-8,shift_x=4e-8,shift_y=0)
        m=shifted_asm_bandlimit_mask(fx,fy,**kw,nyquist_average=True)
        evanescent=fx.square()+fy.square()>=(633e-9)**-2
        self.assertTrue(torch.isfinite(m).all());self.assertTrue((m[evanescent]==0).all())
        self.assertEqual(m.dtype,torch.float32)
        for value in ('false',1,None):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'bool'):
                shifted_asm_bandlimit_mask(fx,fy,**kw,nyquist_average=value)

    def test_all_forward_paths_and_manual_gradients(self):
        g=torch.Generator().manual_seed(21)
        p=torch.randn(8,8,generator=g).requires_grad_();s=torch.tensor(-.2,requires_grad=True)
        target=torch.rand(8,8,generator=g)
        for mode in MODES:
            with self.subTest(mode=mode):
                kw=dict(tile_size=4,wavelength=633e-9,z=.0003,pitch=1e-5,nyquist_average=True,**mode)
                u=s.exp()*torch.exp(1j*p)
                batch=TiledShiftedAngularSpectrum(field_size=8,**kw)(u)
                seq=SequentialTiledShiftedAngularSpectrum(field_size=8,**kw)(u)
                torch.testing.assert_close(batch,seq,rtol=3e-6,atol=2e-6)
                torch.testing.assert_close(tiled_shifted_asm(u,**kw),seq,rtol=3e-6,atol=2e-6)
                pp=ShiftedASMPatchPropagator(field_size=8,patch_size=4,**kw)
                pred=pp(u,1,2);loss=(pred.abs().square()-target[1:5,2:6]).square().mean()
                gp,gs=torch.autograd.grad(loss,(p,s))
                _,go=patch_loss_and_output_gradient(pred,target[1:5,2:6])
                manual_p,manual_s=backward_patch(p,s.exp(),go,1,2,pp)
                torch.testing.assert_close(manual_p,gp,rtol=3e-5,atol=2e-6)
                torch.testing.assert_close(manual_s,gs,rtol=3e-5,atol=2e-6)
                config=TiledInverseRamConfig(n=8,**kw)
                ram=forward_pass(p,s.exp(),config)
                torch.testing.assert_close(ram,seq,rtol=3e-6,atol=2e-6)
                # Recreate autograd graph after the patch gradient evaluation.
                u=s.exp()*torch.exp(1j*p);image=SequentialTiledShiftedAngularSpectrum(field_size=8,**kw)(u)
                full_loss=(image.abs().square()-target).square().mean()
                gp,gs=torch.autograd.grad(full_loss,(p,s))
                go=4/image.numel()*(image.abs().square()-target)*image
                rp,rs=backward_pass(p,s.exp(),go,config)
                torch.testing.assert_close(rp,gp,rtol=3e-5,atol=2e-6)
                torch.testing.assert_close(rs,gs,rtol=3e-5,atol=2e-6)

    def test_enabled_partial_patch_gradient(self):
        g=torch.Generator().manual_seed(5)
        p=torch.randn(8,8,generator=g).requires_grad_()
        pp=ShiftedASMPatchPropagator(8,4,4,633e-9,.0003,1e-5,
            mask_type='soft',mask_delta_pixels=1,nyquist_average=True,allow_partial=True)
        pred=pp(torch.exp(1j*p),-2,3);grad=torch.autograd.grad(pred.abs().square().mean(),p)[0]
        self.assertTrue(torch.isfinite(grad).all());self.assertGreater(float(grad.norm()),0)

    def test_complex_tile_adjoint_identity(self):
        g=torch.Generator().manual_seed(6)
        u=torch.complex(torch.randn(4,4,generator=g,dtype=torch.float64),torch.randn(4,4,generator=g,dtype=torch.float64))
        v=u.roll(1,0).conj()
        for mode in MODES:
            kw=dict(wavelength=633e-9,z=.0003,pitch=1e-5,shift_x=4e-5,shift_y=-4e-5,nyquist_average=True,**mode)
            left=torch.vdot(shifted_asm_tile(u,**kw).flatten(),v.flatten())
            right=torch.vdot(u.flatten(),shifted_asm_tile_adjoint(v,**kw).flatten())
            torch.testing.assert_close(left,right,rtol=1e-12,atol=1e-12)

    def test_reflection_symmetry_is_restored(self):
        g=torch.Generator().manual_seed(7)
        u=torch.exp(2j*torch.pi*torch.rand(8,8,generator=g))
        kw=dict(field_size=8,tile_size=4,wavelength=633e-9,z=.0003,pitch=1e-5,mask_type='soft',mask_delta_pixels=1)
        old=SequentialTiledShiftedAngularSpectrum(**kw)
        new=SequentialTiledShiftedAngularSpectrum(**kw,nyquist_average=True)
        for axis in (0,1):
            expected=new(u).flip((axis,));actual=new(u.flip((axis,)))
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
            relative=torch.linalg.vector_norm(old(u.flip((axis,)))-old(u).flip((axis,)))/torch.linalg.vector_norm(old(u))
            self.assertGreater(float(relative),.01)


if __name__=='__main__':unittest.main()
