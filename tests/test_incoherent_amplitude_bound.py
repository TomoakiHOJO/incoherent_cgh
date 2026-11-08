import contextlib
import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from example_inc import inverse_sampled_shifted_asm as inverse
from example_inc import tiled_shifted_asm as forward
from optics.incoherent import projected_step, load_holograms
from optics.incoherent_experiment import inverse_run_config


class IncoherentAmplitudeBoundTest(unittest.TestCase):
    def test_eight_bound_keeps_values_above_four_and_can_leave_bound(self):
        a=torch.nn.Parameter(torch.tensor([[-.1,3.9,5.,7.9]]))
        p=torch.nn.Parameter(torch.zeros_like(a))
        optimizer=torch.optim.SGD([a,p],lr=1)
        a.grad=torch.tensor([[1.,-1.,0.,-1.]]);p.grad=torch.zeros_like(p)
        projected_step(optimizer,a,p,amplitude_max=8)
        torch.testing.assert_close(a,torch.tensor([[0.,4.9,5.,8.]]))
        a.grad=torch.tensor([[0.,0.,0.,.5]])
        projected_step(optimizer,a,p,amplitude_max=8)
        self.assertEqual(float(a.detach()[0,3]),7.5)

    def test_invalid_bound_does_not_update_parameters(self):
        a=torch.nn.Parameter(torch.ones(1));p=torch.nn.Parameter(torch.zeros(1))
        optimizer=torch.optim.SGD([a,p],lr=1);a.grad=torch.ones_like(a);p.grad=torch.ones_like(p)
        for bound in (0,-1,float('nan'),float('inf'),True):
            with self.subTest(bound=bound),self.assertRaises(ValueError):
                projected_step(optimizer,a,p,amplitude_max=bound)
            self.assertEqual(float(a.detach()),1.)

    def test_loader_requires_explicit_larger_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);np.save(root/'a.npy',np.full((2,2),6.,dtype=np.float32));np.save(root/'p.npy',np.zeros((2,2),dtype=np.float32))
            with self.assertRaises(ValueError):load_holograms(root/'a.npy',root/'p.npy')
            a,_=load_holograms(root/'a.npy',root/'p.npy',amplitude_max=8)
            self.assertTrue(torch.all(a==6))

    def test_cli_default_validation_and_saved_bounds(self):
        self.assertEqual(inverse.parse_args([]).amplitude_max,4.)
        args=inverse.parse_args(['--amplitude-max','8','--initial-amplitude','6','--device','cpu'])
        self.assertEqual(inverse_run_config(args,Path('/tmp/test'))['amplitude_bounds'],[0,8.])
        for argv in (['--amplitude-max','0'],['--amplitude-max','nan'],['--amplitude-max','4','--initial-amplitude','6']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):inverse.parse_args(argv)

    def test_forward_replay_inherits_saved_bound(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'input';source.mkdir()
            np.save(source/'amplitude_hologram.npy',np.full((16,16),6.,dtype=np.float32))
            np.save(source/'phase_hologram.npy',np.zeros((16,16),dtype=np.float32))
            np.save(source/'target_Z1.npy',np.ones((16,16),dtype=np.float32))
            (source/'run_config.json').write_text(json.dumps(dict(geometry_schema=2,Zh=.0001,Z1=.0002,Z2=None,amplitude_bounds=[0,8],eval_wavefronts=2,eval_seed=44,pad_factor=2)))
            args=forward.parse_args(['--data-dir',str(source),'--output-dir',str(root/'replay'),'--device','cpu','--method-z1','asm','--zh','.0001','--z1','.0002'])
            with contextlib.redirect_stdout(io.StringIO()):forward.run(args)
            config=json.loads((root/'replay/run_config.json').read_text())
            self.assertEqual(config['amplitude_max'],8)
            self.assertTrue(np.isfinite(np.load(root/'replay/full_asm_intensity.npy')).all())


if __name__=='__main__':unittest.main()
