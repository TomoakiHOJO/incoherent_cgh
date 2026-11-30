"""Run shared coherent mask studies with checkpoint and result handling."""

import random
import time

import numpy as np
import torch

from optics.experiment_utils import scheduled_learning_rate
from optics.coherent_sampling import CoherentTileMaskEstimator, mask_estimation_loss, sample_coherent_masks
from utils.study_io import read, save, stamp, status, sync, write_csv


def run_case(args, root, cfg, device, k, *, loss_method='field_u4'):
    if loss_method not in ('field_u4', 'corrected_u2', 'corrected_mse'):
        raise ValueError('Unknown coherent loss method')
    corrected = loss_method in ('corrected_u2', 'corrected_mse')
    if loss_method == 'corrected_mse' and args.mask_samples != 1:
        raise ValueError('The corrected-MSE reference uses exactly one mask')
    folder = root/f'k{k}'
    folder.mkdir(exist_ok=True)
    if (folder/'result.json').exists():
        if read(folder/'result.json')['status'] != 'complete':raise RuntimeError('Invalid existing result')
        return
    steps = cfg['settings']['updates_by_k'][str(k)]
    status(root, 'optimization', retained_tiles=k, updates=steps)
    model = CoherentTileMaskEstimator(args.n, args.tile, z=args.z1,
        wavelength=args.wavelength, pitch=args.pitch, propagation=args.propagation,
        mask_halfwidth=args.mask_halfwidth, field_batch=args.field_batch, device=device)
    phase = torch.tensor(np.load(root/'initial_phase.npy'), device=device, requires_grad=True)
    log_amplitude = torch.tensor(0., device=device, requires_grad=not args.fixed_amplitude)
    parameters = [phase] if args.fixed_amplitude else [phase, log_amplitude]
    optimizer = torch.optim.Adam(parameters, lr=args.lr, fused=device.type == 'cuda')
    target = torch.tensor(np.load(root/'target.npy'), device=device)
    rng = random.Random(args.seed+10000)
    rows, seconds, start = [], 0., 0
    selections = np.zeros(16, dtype=np.int64)
    peak = reserved = 0.
    cps = root/'_checkpoints';cps.mkdir(exist_ok=True)
    checkpoint = cps/f'k{k}.pt'
    if checkpoint.exists():
        d = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert d['steps'] == steps and d['k'] == k
        assert d.get('loss_method', 'field_u4') == loss_method
        with torch.no_grad():phase.copy_(d['phase']);log_amplitude.copy_(d['log_amplitude'])
        optimizer.load_state_dict(d['optimizer']);rng.setstate(d['rng'])
        rows, seconds, start = d['rows'], d['seconds'], d['step']
        selections = d['selections'];model.counts = d['counts']
        peak, reserved = d['peak'], d['reserved']
    running = torch.zeros(2, device=device)
    window = 0

    @torch.no_grad()
    def record(step):
        image = model.reference_intensity(phase, log_amplitude)
        mse = float((image-target).square().mean())
        counts = model.counts
        summary = (running/max(window, 1)).detach().cpu().tolist()
        row = dict(updates=step, eval_mse=mse, mean_intensity=float(image.mean()),
            intensity_ratio=float(image.mean()/target.mean()), amplitude=float(log_amplitude.exp()),
            training_seconds=seconds, learning_rate=optimizer.param_groups[0]['lr'],
            training_unbiased_loss=summary[0] if window else None,
            negative_loss_fraction=summary[1] if window else None,
            cumulative_propagations=counts['training_forward']+counts['training_adjoint'],
            mask_selections=int(selections.sum()), expected_selections_per_tile=step*args.mask_samples*k/16,
            peak_allocated_mib=peak if device.type == 'cuda' else None,
            peak_reserved_mib=reserved if device.type == 'cuda' else None)
        if corrected:
            row.update(independent_masks=args.mask_samples, cumulative_masks=step*args.mask_samples,
                       cumulative_forward=counts['training_forward'],
                       cumulative_adjoint=counts['training_adjoint'])
        if loss_method == 'corrected_mse':
            row.update(training_loss=summary[0] if window else None, training_unbiased_loss=None,
                       loss_method=loss_method, gradient_unbiased=False)
        rows.append(row);write_csv(folder/'history.csv', rows);save(folder/'progress.json', row)
        if step == steps:
            assert selections.sum() == step*args.mask_samples*k
            for name, value in dict(phase=phase, intensity=image, difference=image-target,
                                    input_amplitude=torch.ones_like(phase)*log_amplitude.exp()).items():
                np.save(folder/(name+'.npy'), value.detach().cpu().numpy())
            save(folder/'result.json', dict(row, status='complete', retained_tiles=k,
                independent_masks=args.mask_samples, training_propagation=args.propagation,
                loss_method=loss_method,
                phase_tile_mask_counts=selections.tolist(), counts=counts, completed_utc=stamp()))
        if device.type == 'cuda':torch.cuda.reset_peak_memory_stats(device)

    if not start:record(0)
    if device.type == 'cuda':torch.cuda.reset_peak_memory_stats(device)
    sync(device);block = time.perf_counter()
    for step in range(start+1, steps+1):
        masks = sample_coherent_masks(rng, args.mask_samples, k, tile_count=16)
        selections += np.bincount(np.asarray(masks).ravel(), minlength=16)
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]['lr'] = scheduled_learning_rate(step - 1, args.lr, steps, use_schedule=True)
        loss, images = mask_estimation_loss(model, phase, target, masks, log_amplitude, loss_method)
        loss.backward()
        if corrected:del images
        if not bool(torch.isfinite(loss) & torch.isfinite(phase.grad).all() &
                    (torch.isfinite(log_amplitude.grad) if log_amplitude.requires_grad else True)):
            raise RuntimeError(f'Nonfinite loss/gradient at k{k}, update{step}; no result fabricated')
        running[0] += loss.detach().float();running[1] += (loss.detach()<0).float();window += 1
        optimizer.step()
        if step%args.eval_every == 0 or step == steps:
            sync(device);seconds += time.perf_counter()-block
            if device.type == 'cuda':
                peak = max(peak, torch.cuda.max_memory_allocated(device)/2**20)
                reserved = max(reserved, torch.cuda.max_memory_reserved(device)/2**20)
            record(step);running.zero_();window = 0
            if step%args.checkpoint_every == 0 or step == steps:
                temp = checkpoint.with_suffix('.tmp')
                torch.save(dict(k=k, steps=steps, step=step, phase=phase.detach().cpu(),
                    loss_method=loss_method,
                    log_amplitude=log_amplitude.detach().cpu(), optimizer=optimizer.state_dict(), rng=rng.getstate(),
                    rows=rows, seconds=seconds, selections=selections, counts=model.counts, peak=peak, reserved=reserved), temp)
                temp.replace(checkpoint)
            print(f'k={k} {step}/{steps} full-ASM MSE={rows[-1]["eval_mse"]:.7f} '
                  f'amplitude={rows[-1]["amplitude"]:.4f} training={seconds:.1f}s', flush=True)
            sync(device);block = time.perf_counter()
