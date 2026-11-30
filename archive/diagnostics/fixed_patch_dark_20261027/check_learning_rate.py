"""Isolated fixed-patch stability experiment; does not edit production settings."""
from pathlib import Path
import argparse
import json
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from optics.experiment_utils import scheduled_learning_rate
from optics.phase_utils import make_initial_phase
from optics.patch_sampling import sample_grid_patch as select_fixed_tile_patch
from optics.image_utils import load_target_intensity
import optics.shifted_asm as asm
from optics.shifted_asm_patch import ShiftedASMPatchPropagator


def inclusive_mask(fx, fy, **kw):
    rad = kw['wavelength']**-2 - fx.square() - fy.square()
    propagating = rad > 0
    fz = torch.where(propagating, rad.clamp(min=0).sqrt(), torch.ones_like(rad))
    s = fx.shape[0] * kw['pitch'] / 2
    return propagating & ((kw['shift_x'] - kw['z'] * fx / fz).abs() <= s) & ((kw['shift_y'] - kw['z'] * fy / fz).abs() <= s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['half', 'inclusive'], default='half')
    parser.add_argument('--lr-scale', type=float, default=1.)
    parser.add_argument('--steps', type=int, default=2000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = ROOT / 'diagnostics' / Path(__file__).parent.name / f'{args.mode}_cosine_lr{args.lr_scale:g}_{args.steps}'
    output.mkdir(exist_ok=True)
    target = load_target_intensity(ROOT/'data/targets/pepper.tiff', 256, 'cpu', channel='red', normalization=None)
    prop = ShiftedASMPatchPropagator(256, 64, 64, 633e-9, .03, 1e-5)
    phi = torch.nn.Parameter(make_initial_phase(256, 'cpu', 'random'))
    log_a = torch.nn.Parameter(torch.tensor(0.))
    initial_lr = 0.05 * args.lr_scale
    optimizer = torch.optim.Adam([phi, log_a], lr=initial_lr)
    generator = random.Random(42)
    original = asm.shifted_asm_bandlimit_mask
    if args.mode == 'inclusive':
        asm.shifted_asm_bandlimit_mask = inclusive_mask
    history = []
    evaluations = []
    started = time.time()
    try:
        for step in range(args.steps):
            rate = scheduled_learning_rate(step, initial_lr, args.steps, use_schedule=True)
            for group in optimizer.param_groups:
                group['lr'] = rate
            top, left = select_fixed_tile_patch(256, 64, generator)
            optimizer.zero_grad(set_to_none=True)
            v = prop(log_a.exp() * torch.exp(1j * phi), top, left)
            t = target[top:top+64, left:left+64]
            loss = (v.abs().square() - t).square().mean()
            loss.backward()
            optimizer.step()
            history.append(dict(step=step, origin=[top,left], loss=float(loss.detach()), amplitude=float(log_a.exp().detach())))
            if (step+1) % 100 == 0 or step == args.steps-1:
                with torch.no_grad():
                    u = log_a.exp() * torch.exp(1j*phi)
                    full = asm.tiled_shifted_asm(u, tile_size=64, wavelength=633e-9, z=.03, pitch=1e-5)
                    intensity = full.abs().square()
                    row = dict(step=step, mse=float((intensity-target).square().mean()), mean_intensity=float(intensity.mean()), max_intensity=float(intensity.max()), amplitude=float(log_a.exp()), energy_ratio=float(intensity.sum()/u.abs().square().sum()))
                    evaluations.append(row)
                    print(args.mode, args.lr_scale, row, flush=True)
        np.save(output/'phase_hologram.npy', phi.detach().numpy())
        np.save(output/'optimized_amplitude.npy', log_a.exp().detach().numpy())
        np.save(output/'reconstructed_A.npy', intensity.numpy())
        result = dict(mode=args.mode, lr_scale=args.lr_scale, steps=args.steps, seed=42, initial_phase='random', elapsed_seconds=time.time()-started, history=history, evaluations=evaluations)
        (output/'result.json').write_text(json.dumps(result, indent=2))
    finally:
        asm.shifted_asm_bandlimit_mask = original


if __name__ == '__main__':
    main()
