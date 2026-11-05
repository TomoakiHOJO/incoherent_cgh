"""Zh/Z1/Z2、区間混在、2面の共有勾配、出力パッチの検証。"""
import contextlib
import csv
import io
import itertools
import json
import tempfile
import unittest
from pathlib import Path
import matplotlib
import numpy as np
import torch
matplotlib.use('Agg')
from example_inc import inverse_sampled_shifted_asm as inverse
from example_inc import tiled_shifted_asm as forward
from optics.incoherent import make_incoherent_model,random_wavefronts,incoherent_mse_backward,screen_mse_terms
from optics.incoherent_experiment import normalize_run_config
from optics.image_utils import overlapping_patch_mse
from optics.propagation import AngularSpectrum
from types import SimpleNamespace


class IncoherentGeometryTest(unittest.TestCase):
    def test_every_stage_method_combination_preserves_autograd(self):
        gen=torch.Generator().manual_seed(31)
        waves=random_wavefronts(2,4,gen,'cpu')
        choices=('asm','shifted','sampled_shifted')
        for mh,m1,m2 in itertools.product(('asm','shifted'),choices,choices):
            with self.subTest(Zh=mh,Z1=m1,Z2=m2):
                model=make_incoherent_model(4,633e-9,10e-6,0.0001,0.0002,0.0003,
                    method_zh=mh,method_z1=m1,method_z2=m2,tile_size=2,mask_delta_pixels=0.5)
                a=torch.ones(4,4,requires_grad=True)
                phase=torch.rand(4,4,generator=gen,requires_grad=True)
                patches={label:(0,0) for label,method in (('Z1',m1),('Z2',m2)) if method=='sampled_shifted'}
                result=model(a,phase,waves,patches=patches)
                self.assertEqual(result['Z1'].shape,(2,2) if m1=='sampled_shifted' else (4,4))
                self.assertEqual(result['Z2'].shape,(2,2) if m2=='sampled_shifted' else (4,4))
                sum(value.square().mean() for value in result.values()).backward()
                self.assertTrue(torch.isfinite(a.grad).all())
                self.assertTrue(torch.isfinite(phase.grad).all())

    def test_screens_branch_from_common_phase_plane_and_combined_gradient(self):
        gen=torch.Generator().manual_seed(8)
        a=(0.5+torch.rand(8,8,generator=gen,dtype=torch.float64)).requires_grad_()
        theta=torch.rand(8,8,generator=gen,dtype=torch.float64).requires_grad_()
        waves=random_wavefronts(3,8,gen,'cpu').to(torch.complex128)
        model=make_incoherent_model(8,633e-9,10e-6,0.0001,0.0002,0.0004,tile_size=4)
        calls=[]
        handle=model.ph.register_forward_hook(lambda *args:calls.append(1))
        actual=model(a,theta,waves)
        handle.remove()
        self.assertEqual(len(calls),1)
        cfg=SimpleNamespace(nx=8,ny=8,lambdas=633e-9)
        at_phase=torch.exp(1j*theta)*AngularSpectrum(cfg,0.0001,10e-6,10e-6)(a*waves)
        for label,distance in (('Z1',0.0002),('Z2',0.0004)):
            expected=AngularSpectrum(cfg,distance,10e-6,10e-6)(at_phase).abs().square().mean(0)
            torch.testing.assert_close(actual[label],expected)
        targets={label:torch.rand(8,8,generator=gen,dtype=torch.float64) for label in actual}
        loss=sum((actual[label]-targets[label]).square().mean() for label in actual)
        expected_grad=torch.autograd.grad(loss,(a,theta))
        actual_loss,_=incoherent_mse_backward(model,a,theta,targets,waves,batch_size=2)
        torch.testing.assert_close(actual_loss,loss,rtol=1e-12,atol=1e-12)
        for grad,expected in zip((a.grad,theta.grad),expected_grad):
            torch.testing.assert_close(grad,expected,rtol=1e-10,atol=1e-12)

    def test_mixed_full_and_sampled_screens_match_direct_patch_autograd(self):
        gen=torch.Generator().manual_seed(21)
        model=make_incoherent_model(8,633e-9,10e-6,0.0001,0.0002,0.0003,
            method_zh='shifted',method_z1='sampled_shifted',method_z2='asm',tile_size=4,mask_delta_pixels=1)
        a=(0.5+torch.rand(8,8,generator=gen)).requires_grad_()
        theta=torch.rand(8,8,generator=gen).requires_grad_()
        waves=random_wavefronts(3,8,gen,'cpu')
        targets={label:torch.rand(8,8,generator=gen) for label in ('Z1','Z2')}
        for origin in ((0,4),(-2,5)):
            patches={'Z1':origin}
            predicted=model(a,theta,waves,patches=patches)
            expected_loss=overlapping_patch_mse(predicted['Z1'],targets['Z1'],*origin)+(predicted['Z2']-targets['Z2']).square().mean()
            expected_grad=torch.autograd.grad(expected_loss,(a,theta))
            a.grad=theta.grad=None
            loss,_=incoherent_mse_backward(model,a,theta,targets,waves,2,patches=patches)
            torch.testing.assert_close(loss,expected_loss,rtol=1e-5,atol=1e-7)
            for grad,expected in zip((a.grad,theta.grad),expected_grad):
                torch.testing.assert_close(grad,expected,rtol=2e-4,atol=2e-7)
            if origin==(0,4):
                full=model(a,theta,waves)['Z1']
                torch.testing.assert_close(predicted['Z1'],full[:4,4:],rtol=2e-5,atol=1e-6)

    def test_partial_patch_loss_has_uniform_pixel_weights(self):
        n,p=4,2
        difference=torch.arange(n*n,dtype=torch.float64).reshape(n,n)/10
        target=torch.zeros_like(difference)
        losses=[]
        for top in range(1-p,n):
            for left in range(1-p,n):
                pred=torch.full((p,p),100.0,dtype=torch.float64)
                for row in range(p):
                    for col in range(p):
                        if 0<=top+row<n and 0<=left+col<n:
                            pred[row,col]=difference[top+row,left+col]
                loss,derivative=screen_mse_terms(pred,target,(top,left),scale=((n+p-1)/n)**2)
                losses.append(loss)
                for row in range(p):
                    for col in range(p):
                        if not (0<=top+row<n and 0<=left+col<n):
                            self.assertEqual(derivative[row,col].item(),0)
        torch.testing.assert_close(torch.stack(losses).mean(),difference.square().mean(),rtol=1e-12,atol=1e-12)

    def test_legacy_geometry_is_explicit_and_idempotent(self):
        # 旧ファイルだけの読み替え。現在のZ2は必ずスクリーン2を指す。
        converted=normalize_run_config({'z1':0.03,'z2':0.05,'steps':1000})
        self.assertEqual((converted['Zh'],converted['Z1'],converted['Z2']),(0.03,0.05,None))
        self.assertNotIn('z1',converted)
        self.assertEqual(normalize_run_config(converted),converted)
        two=normalize_run_config({'geometry_schema':2,'Zh':0.03,'Z1':0.05,'Z2':0.07})
        self.assertEqual(two['Z2'],0.07)

    def test_two_screen_sampled_inverse_saves_and_replays_mixed_methods(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            output=root/'inverse'
            target2=Path(__file__).resolve().parents[1]/'data/targets/mandrill.tiff'
            args=inverse.parse_args(['--size','16','--tile-size','8','--zh','0.0001','--z1','0.0002','--z2','0.0004',
                '--target2',str(target2),'--method-zh','asm','--method-z1','sampled_shifted','--method-z2','shifted',
                '--patch-sampling','grid','--steps','2','--train-wavefronts','3','--eval-wavefronts','3',
                '--train-batch-size','2','--eval-batch-size','2','--mask-delta-pixels','1','--full-eval-interval','1',
                '--reference-pad-factor','3','--output-dir',str(output)])
            with contextlib.redirect_stdout(io.StringIO()):
                quality=inverse.run(args)
            self.assertEqual(set(quality['screens']),{'Z1','Z2'})
            config=json.loads((output/'run_config.json').read_text())
            self.assertEqual(config['methods'],{'Zh':'asm','Z1':'sampled_shifted','Z2':'shifted'})
            self.assertEqual((config['Zh'],config['Z1'],config['Z2']),(0.0001,0.0002,0.0004))
            self.assertNotIn('z1',config)
            with (output/'loss_history.csv').open() as file:
                rows=list(csv.DictReader(file))
            self.assertEqual(len(rows),2)
            self.assertIn('patch_top_Z1',rows[0])
            self.assertNotIn('patch_top_Z2',rows[0])
            self.assertEqual(len((output/'evaluation_history.csv').read_text().splitlines()),4)
            replay=root/'replay'
            args=forward.parse_args(['--data-dir',str(output),'--tile-size','8','--mask-delta-pixels','1',
                                    '--zh','0.0001','--z1','0.0002',
                                    '--method-zh','asm','--method-z1','shifted','--method-z2','shifted',
                                    '--batch-size','2','--output-dir',str(replay)])
            with contextlib.redirect_stdout(io.StringIO()):
                forward.run(args)
            for label in ('Z1','Z2'):
                np.testing.assert_array_equal(np.load(output/f'reconstructed_{label}.npy'),np.load(replay/f'selected_intensity_{label}.npy'))
                np.testing.assert_array_equal(np.load(output/f'full_asm_reconstructed_{label}.npy'),np.load(replay/f'full_asm_intensity_{label}.npy'))
            a=np.load(output/'amplitude_hologram.npy')
            self.assertTrue(np.all((a>=0)&(a<=4)))


if __name__=='__main__':
    unittest.main()
