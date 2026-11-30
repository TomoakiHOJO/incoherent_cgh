"""Checkpointed phase-mask U-statistic experiment runner."""

import gc
import random
import time

import numpy as np
import torch

from optics.experiment_utils import scheduled_learning_rate
from optics.incoherent import projected_step, random_wavefronts_on_device as waves
from optics.incoherent_sampling import draw_mask, evaluate_estimator as evaluate, phase_u_backward
from optics.phase_utils import make_initial_phase
from utils.study_io import read, save, stamp, status, write_csv


COSINE_HORIZON = 8000


def train_phase_u_statistic(root, name, setting, *, make_model, replay_reference=None):
    dest = root/name; dest.mkdir(exist_ok=True)
    if (dest/'result.json').exists():return
    status(root, 'optimization', condition=name, updates=setting['updates'])
    model = make_model(); target = torch.tensor(np.load(root/'target.npy'), device='cuda')
    evaluation = waves(300, 256, torch.Generator(device='cuda').manual_seed(44), 'cuda')
    a = torch.ones_like(target).requires_grad_()
    p = make_initial_phase(256, 'cuda', 'random', seed=42).requires_grad_()
    opt = torch.optim.Adam([a, p], lr=.05, fused=True)
    g = torch.Generator(device='cuda').manual_seed(43); rng = random.Random(46)
    rows = []; start = 0; seconds = 0.; peak = reserved = eval_peak = 0.
    selections = np.zeros(16, dtype=np.int64); model.reset_counts()
    cpdir = root/'_checkpoints'; cpdir.mkdir(exist_ok=True); cp = cpdir/(name+'.pt')
    if cp.exists():
        saved = torch.load(cp, map_location='cpu', weights_only=False)
        assert saved['setting'] == setting and saved['cosine_horizon'] == COSINE_HORIZON
        with torch.no_grad():a.copy_(saved['a']); p.copy_(saved['p'])
        opt.load_state_dict(saved['optimizer']); g.set_state(saved['g']); rng.setstate(saved['rng'])
        start=saved['step']; rows=saved['rows']; seconds=saved['seconds']; selections=saved['selections']
        model.counts=saved['counts']; peak=saved['peak']; reserved=saved['reserved']; eval_peak=saved['eval_peak']
    running = torch.zeros(3, device='cuda'); window = 0
    reference = read(replay_reference/'result.json') if replay_reference is not None else None

    def record(step):
        nonlocal eval_peak
        torch.cuda.reset_peak_memory_stats(); image, mse = evaluate(model, a, p, evaluation, target)
        eval_peak = max(eval_peak, torch.cuda.max_memory_allocated()/2**20)
        summary = (running/max(window,1)).detach().cpu().tolist()
        count = model.counts.get('training', {})
        row = dict(updates=step, eval_mse=mse, mean_intensity=float(image.mean()),
            intensity_ratio=float(image.mean()/target.mean()), training_seconds=seconds,
            learning_rate=opt.param_groups[0]['lr'], training_loss_window=summary[0] if window else None,
            gradient_norm_window=summary[1] if window else None,
            negative_loss_fraction=summary[2] if window else None,
            cumulative_propagations=sum(count.get(key,0) for key in ('zh_forward','z1_forward','zh_adjoint','z1_adjoint')),
            peak_allocated_mib=peak, peak_reserved_mib=reserved)
        rows.append(row); write_csv(dest/'history.csv', rows)
        save(dest/'progress.json', row)
        if reference is not None and step == reference['updates']:
            errors = {}
            for label,tensor in dict(amplitude=a,phase=p,intensity=image).items():
                original = np.load(replay_reference/(label+'.npy'))
                errors[label] = float(np.max(np.abs(tensor.detach().cpu().numpy()-original)))
            errors['eval_mse'] = abs(mse-reference['eval_mse'])
            valid = errors['amplitude']<1e-5 and errors['phase']<1e-5 and errors['intensity']<2e-6 and errors['eval_mse']<1e-7
            save(root/'replay_validation.json',dict(step=step,reference=str(replay_reference),
                max_absolute_errors=errors,passed=valid))
            if not valid:raise RuntimeError('Checkpoint replay did not reproduce saved2400-update result')
        if step == setting['updates']:
            expected = step*setting['wavefronts']
            assert count['zh_forward'] == count['zh_adjoint'] == expected
            assert count['z1_forward'] == count['z1_adjoint'] == expected*4
            assert selections.sum() == expected*4
            for label, tensor in dict(amplitude=a, phase=p, intensity=image, difference=image-target).items():
                np.save(dest/(label+'.npy'), tensor.detach().cpu().numpy())
            save(dest/'result.json', dict(row, status='complete', condition=name, **setting,
                seed=42, cosine_horizon=COSINE_HORIZON, counts=model.counts, mask_appearances=selections.tolist(),
                wavefront_tile_uses=selections.tolist(), mean_wavefront_tile_uses=float(selections.mean()),
                peak_evaluation_allocated_mib=eval_peak, completed_utc=stamp()))
        torch.cuda.reset_peak_memory_stats()
    if start == 0:record(0)
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); block = time.perf_counter()
    for step in range(start+1, setting['updates']+1):
        b = setting['wavefronts']; ids = [draw_mask(rng, 4) for _ in range(b)]
        selections += np.bincount(np.asarray(ids).ravel(), minlength=16)
        w = waves(b, 256, g, 'cuda'); opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = scheduled_learning_rate(step - 1, 0.05, COSINE_HORIZON, use_schedule=True)
        loss, estimates = phase_u_backward(model, a, p, w, ids, target)
        if not bool(torch.isfinite(loss)&torch.isfinite(a.grad).all()&torch.isfinite(p.grad).all()):
            raise RuntimeError(f'Nonfinite loss/gradient in {name} at{step}')
        running[0] += loss.detach().float()
        running[1] += (a.grad.square().sum()+p.grad.square().sum()).sqrt()
        running[2] += (loss.detach()<0).float(); window += 1
        projected_step(opt, a, p)
        if step % 50 == 0:
            torch.cuda.synchronize(); seconds += time.perf_counter()-block
            peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
            reserved=max(reserved,torch.cuda.max_memory_reserved()/2**20)
            record(step); running.zero_(); window=0
            if step % 250 == 0 or step == setting['updates']:
                temp=cp.with_suffix('.tmp')
                torch.save(dict(setting=setting,cosine_horizon=COSINE_HORIZON,step=step,a=a.detach().cpu(),p=p.detach().cpu(),
                    optimizer=opt.state_dict(),g=g.get_state(),rng=rng.getstate(),rows=rows,seconds=seconds,
                    selections=selections,counts=model.counts,peak=peak,reserved=reserved,eval_peak=eval_peak),temp)
                temp.replace(cp)
            print(name,step,'/',setting['updates'],'MSE',rows[-1]['eval_mse'],flush=True)
            torch.cuda.synchronize(); block=time.perf_counter()
    del model, a, p, opt, evaluation, target, estimates, loss, w
    gc.collect(); torch.cuda.empty_cache()
