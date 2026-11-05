"""Verify a fixed-amplitude counterexample with the production function.

The supplied diagnostic input is a 1-cycle-per-tile carrier in each axis,
multiplied by one unit phasor per tile. Tile row/column sums vanish, so the
frequency axes responsible for the previous boundary example have no power.
"""
from pathlib import Path
import json
import sys
from unittest.mock import patch
import torch
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import optics.shifted_asm as asm

torch.set_num_threads(1)
u=torch.tensor(np.load(OUT/"phase_only_boundary_free_k1_l1.npy"))
kwargs=dict(tile_size=64,wavelength=633e-9,z=.03,pitch=1e-5,pad_factor=2)
original=asm.shifted_asm_bandlimit_mask

def half_mask(fx,fy,**kw):
    mask=original(fx,fy,**kw).double()
    fz=(kw['wavelength']**-2-fx**2-fy**2).sqrt()
    for freq,shift in [(fx,kw['shift_x']),(fy,kw['shift_y'])]:
        edge=torch.isclose((shift-kw['z']*freq/fz).abs(),torch.tensor(fx.shape[0]*kw['pitch']/2,dtype=torch.float64),rtol=0,atol=1e-14)
        mask*=torch.where(edge,.5,1.)
    return mask

with torch.no_grad():
    v=asm.tiled_shifted_asm(u,**kwargs)
    with patch.object(asm,'shifted_asm_bandlimit_mask',half_mask):
        half=asm.tiled_shifted_asm(u,**kwargs)
    ref=asm.shifted_asm_tile(u,wavelength=633e-9,z=.03,pitch=1e-5,shift_x=0.,shift_y=0.,pad_factor=4,bandlimit=False)
    result=dict(input_amplitude_min=u.abs().min().item(),input_amplitude_max=u.abs().max().item(),
                original_energy_ratio=float(v.abs().square().sum()/u.abs().square().sum()),
                half_boundary_energy_ratio=float(half.abs().square().sum()/u.abs().square().sum()),
                original_vs_half_relative_field_difference=float(torch.linalg.vector_norm(v-half)/torch.linalg.vector_norm(v)),
                full_asm_1024_energy_ratio=float(ref.abs().square().sum()/u.abs().square().sum()))
(OUT/'phase_only_production_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
