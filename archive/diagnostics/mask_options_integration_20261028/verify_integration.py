"""Check legacy numerical equivalence and out-of-core mask selection."""
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'examples'))
import optics.shifted_asm as shifted

HERE=Path(__file__).resolve().parent


def load_before(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    before=load_before('mask_before',HERE/'before/optics/shifted_asm.py')
    old_experiment=load_before('soft_before',HERE/'before/examples/assess_soft_shifted_asm.py')
    fx,fy=shifted.shifted_asm_frequency_grid(128,10e-6)
    comparisons=0
    for z in (.03,.05):
        for shift in ((0,0),(64,0),(64,-64),(128,64)):
            kw=dict(wavelength=633e-9,z=z,pitch=10e-6,shift_x=shift[0]*10e-6,shift_y=shift[1]*10e-6)
            torch.testing.assert_close(shifted.shifted_asm_bandlimit_mask(fx,fy,**kw),before.shifted_asm_bandlimit_mask(fx,fy,**kw),rtol=0,atol=0)
            comparisons+=1
            for width in (.25,.5,1,2,4,8,16,32):
                for kind,mode in (('centered','soft'),('inward','inward')):
                    expected=old_experiment.soft_mask(width,kind)(fx,fy,**kw)
                    actual=shifted.shifted_asm_bandlimit_mask(fx,fy,**kw,mask_type=mode,mask_delta_pixels=width)
                    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                    comparisons+=1
    saved=ROOT/'outputs/assess_soft_shifted_asm'
    config=saved/'results.json'
    fields={'uniform':torch.ones(256,256,dtype=torch.complex64),
            'random_existing':torch.exp(1j*torch.from_numpy(np.load(ROOT/'data/random_phase/random_phase_256.npy'))),
            'single_tile':torch.zeros(256,256,dtype=torch.complex64)}
    fields['single_tile'][64:128,64:128]=1
    directory=ROOT/'diagnostics/zero_patch_display_20261027/optimization'
    fields['optimized_B_zero']=float(np.load(directory/'optimized_amplitude.npy'))*torch.exp(1j*torch.from_numpy(np.load(directory/'phase_hologram.npy')))
    regression=[]
    for z in (.03,.05):
        for mode,width,method in (('hard',16,'hard'),('soft',16,'centered_16'),('inward',2,'inward_2')):
            model=shifted.TiledShiftedAngularSpectrum(256,64,633e-9,z,10e-6,
                mask_type=mode,mask_delta_pixels=width)
            for name,field in fields.items():
                expected=torch.from_numpy(np.load(saved/f'z_{z:g}'/name/f'{method}_field.npy'))
                actual=model(field)
                torch.testing.assert_close(actual,expected,rtol=2e-6,atol=1e-6)
                regression.append(dict(z=z,input=name,mask_type=mode,delta=width,max_error=float((actual-expected).abs().max())))
    smoke=(ROOT / 'diagnostics' / Path(__file__).parent.name)/'cli_smoke';smoke.mkdir(exist_ok=True)
    phase=smoke/'phase.npy';amplitude=smoke/'amplitude.npy'
    np.save(phase,np.random.Generator(np.random.PCG64(7)).uniform(0,2*np.pi,(8,8)).astype(np.float32))
    np.save(amplitude,np.array(1,dtype=np.float32))
    cli=[]
    for mode,boundary in (('hard',0),('hard',.5),('hard',1),('soft',.5),('inward',.5)):
        dest=smoke/f'{mode}_{boundary:g}'
        command=[sys.executable,str(ROOT/'archive/examples/tiled_shifted_asm_out_of_core.py'),
            '--n','8','--tile','4','--phase',str(phase),'--amplitude',str(amplitude),
            '--output-dir',str(dest),'--mask-type',mode,'--boundary-weight',str(boundary),
            '--mask-delta-pixels','1','--distance','check=0.0003','--device','cpu','--warmup','1','--verify-small']
        completed=subprocess.run(command,cwd=ROOT,text=True,capture_output=True)
        if completed.returncode:raise AssertionError(completed.stdout+'\n'+completed.stderr)
        summary=json.loads((dest/'run_summary.json').read_text())
        assert all(item['status']=='success' for item in summary['results'])
        assert summary['config']['mask_type']==mode
        assert summary['config']['boundary_weight']==boundary
        verification=summary['verifications'][0]
        assert verification['relative_l2_error']<2e-5
        cli.append(dict(mask_type=mode,boundary_weight=boundary,verification=verification))
    report=dict(exact_mask_comparisons=comparisons,saved_field_regressions=regression,cli_smoke=cli,
                max_saved_field_error=max(r['max_error'] for r in regression))
    ((ROOT / 'diagnostics' / Path(__file__).parent.name)/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(dict(exact_mask_comparisons=comparisons,saved_field_regressions=len(regression),max_saved_field_error=report['max_saved_field_error'],cli_smoke=len(cli))))


if __name__=='__main__':main()
