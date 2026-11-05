"""Forward-only near-zero-distance check for a single active source tile."""
from pathlib import Path
from unittest.mock import patch
import json
import math
import sys
import torch

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import optics.shifted_asm as asm

torch.set_num_threads(1)
z,wl,p=1e-8,633e-9,1e-5
source=torch.ones((64,64),dtype=torch.complex128)
field=torch.zeros((256,256),dtype=torch.complex128)
field[64:128,64:128]=source
full=asm.shifted_asm_tile(field,wavelength=wl,z=z,pitch=p,shift_x=0.,shift_y=0.,pad_factor=2,bandlimit=False)
reference=full[64:128,128:192]
original=asm.shifted_asm_bandlimit_mask

def half_mask(fx,fy,**kw):
    mask=original(fx,fy,**kw).double()
    fz=(wl**-2-fx.square()-fy.square()).sqrt()
    for f,s in [(fx,kw['shift_x']),(fy,kw['shift_y'])]:
        edge=torch.isclose((s-z*f/fz).abs(),torch.tensor(128*p/2,dtype=torch.float64),rtol=0,atol=1e-14)
        mask*=torch.where(edge,.5,1.)
    return mask

result=dict(z=z,source_tile=[1,1],destination_tile=[1,2],
            full_neighbor_energy_over_source=float(reference.abs().square().sum()/source.abs().square().sum()),modes={})
for name,mask in [('original',original),('boundary_half',half_mask)]:
    with patch.object(asm,'shifted_asm_bandlimit_mask',mask):
        v=asm.shifted_asm_tile(source,wavelength=wl,z=z,pitch=p,shift_x=0.,shift_y=64*p)
    demod=v*torch.exp(torch.tensor(-2j*math.pi*z/wl,dtype=torch.complex128))
    result['modes'][name]=dict(neighbor_energy_over_source=float(v.abs().square().sum()/source.abs().square().sum()),
        real_mean_after_common_phase_removed=demod.real.mean().item(),real_min=demod.real.min().item(),
        real_max=demod.real.max().item(),imaginary_rms=demod.imag.square().mean().sqrt().item())
(OUT/'zero_distance_neighbor_results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
