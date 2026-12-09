"""Zh/Z1/Z2の設定、1/2スクリーン逆問題、共通保存処理。"""
import argparse
import csv
import json
import math
from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from optics.patch_sampling import sample_screen_patches
from optics.experiment_utils import get_output_directory, scheduled_learning_rate
from optics.image_metrics import compute_image_metrics, compute_intensity_statistics, json_safe_number
from optics.image_utils import load_target_intensity
from optics.incoherent import (
    RandomTiledWavefrontReplay, RandomWavefrontReplay, evaluate, incoherent_mse_backward, make_incoherent_model,
    projected_step, random_wavefronts, screen_mse_terms,
)
from optics.phase_utils import make_initial_phase, plot_phase, save_phase_hologram
from optics.shifted_asm import validate_shifted_asm_mask_options


def normalize_run_config(config):
    """旧1面設定(old z1=Zh, old z2=Z1)を明示的に新表記へ変換する。"""
    result = dict(config)
    if 'Zh' in config or config.get('geometry_schema') == 2:
        zh, z1, z2 = config.get('Zh', config.get('zh')), config.get('Z1', config.get('z1')), config.get('Z2', config.get('z2'))
    else:
        zh, z1, z2 = config.get('z1', 0.03), config.get('z2', 0.05), None
    for name in ('zh', 'z1', 'z2'):
        result.pop(name, None)
    result.update(geometry_schema=2, Zh=zh, Z1=z1, Z2=z2)
    return result


def add_inverse_arguments(parser, project_root):
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--wavelength', type=float, default=633e-9)
    parser.add_argument('--pitch', type=float, default=10e-6)
    parser.add_argument('--zh', '--Zh', dest='zh', type=float, default=0.03, help='振幅面→位相面 [m]')
    parser.add_argument('--z1', '--Z1', dest='z1', type=float, default=0.05, help='位相面→スクリーン1 [m]')
    parser.add_argument('--z2', '--Z2', dest='z2', type=float, default=None, help='位相面→スクリーン2 [m]、未指定なら1面')
    parser.add_argument('--method-zh', choices=('asm','shifted'), default='asm')
    for label in ('z1','z2'):
        parser.add_argument(f'--method-{label}', choices=('asm','shifted','sampled_shifted'), default='asm')
    parser.add_argument('--target', '--target1', dest='target', type=Path, default=project_root/'data/targets/pepper.tiff')
    parser.add_argument('--target2', type=Path, default=None)
    parser.add_argument('--channel', choices=('red','grayscale'), default='red')
    parser.add_argument('--pad-factor', type=int, default=2)
    parser.add_argument('--reference-pad-factor', type=int, default=2)
    parser.add_argument('--tile-size', type=int, default=64)
    parser.add_argument('--bandlimit', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--mask-type', choices=('hard','soft','inward'), default='soft')
    parser.add_argument('--boundary-weight', type=float, default=0.5)
    parser.add_argument('--mask-delta-pixels', type=float, default=16.0)
    parser.add_argument('--nyquist-average', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--train-wavefronts', type=int, default=30)
    parser.add_argument('--eval-wavefronts', type=int, default=300)
    parser.add_argument('--train-batch-size', type=int, default=1)
    parser.add_argument('--eval-batch-size', type=int, default=10)
    parser.add_argument('--gradient-mode', choices=('direct','recompute','memory','speed'), default='direct')
    parser.add_argument('--skip-zero', action=argparse.BooleanOptionalAction, default=False,
                        help='In speed/memory mode, skip shifted tile pairs with provably zero transfer')
    parser.add_argument('--wavefront-generation', choices=('auto', 'full', 'tile', 'tile-cuda'), default='auto',
                        help='auto uses CPU-generated tiles with memory + shifted Zh + sampled screens; '
                             'tile-cuda generates those tiles on CUDA')
    parser.add_argument('--full-eval-interval', type=int, default=0)
    parser.add_argument('--measure-training', action='store_true',
                        help='Measure learning updates and evaluate both intervals with full ASM')
    parser.add_argument('--target-mse', type=float, default=None,
                        help='Stop at the first measured evaluation at or below this total MSE')
    parser.add_argument('--max-training-seconds', type=float, default=None,
                        help='Cumulative learning budget, checked after every complete update')
    parser.add_argument('--patch-sampling', choices=('random_partial','grid'), default='random_partial')
    parser.add_argument('--shared-patch-origin', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--lr-amplitude', type=float, default=0.05,
                        help='Initial Adam learning rate for amplitude (default: 0.05)')
    parser.add_argument('--lr-phase', type=float, default=0.05,
                        help='Initial Adam learning rate for phase (default: 0.05)')
    parser.add_argument('--lr-schedule', choices=('fixed', 'cosine'), default='fixed',
                        help='Fixed rates (default) or cosine decay to zero on the last update')
    parser.add_argument('--amplitude-max', type=float, default=4.0,
                        help='Numerical amplitude upper bound (default: 4)')
    parser.add_argument('--initial-amplitude', type=float, default=1.0)
    parser.add_argument('--initial-phase', choices=('random','zero'), default='random')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--log-every', type=int, default=50)
    parser.add_argument('--show', action='store_true')


def validate_inverse_arguments(parser, args):
    if args.size < 11:
        parser.error('--size must be at least 11 (SSIM)')
    for name in ('pad_factor','reference_pad_factor','steps','train_wavefronts','eval_wavefronts','train_batch_size','eval_batch_size','log_every','tile_size'):
        if getattr(args,name) < 1:
            parser.error(f'{name} must be positive')
    for name in ('zh','z1','wavelength','pitch','lr_amplitude','lr_phase','amplitude_max'):
        if not math.isfinite(getattr(args,name)) or getattr(args,name) <= 0:
            parser.error(f'{name} must be positive and finite')
    if args.z2 is not None and (not math.isfinite(args.z2) or args.z2 <= 0):
        parser.error('Z2 must be positive and finite')
    if args.target2 is not None and args.z2 is None:
        parser.error('--target2 requires --z2')
    if args.full_eval_interval < 0:
        parser.error('--full-eval-interval must be nonnegative')
    for name in ('target_mse', 'max_training_seconds'):
        value = getattr(args, name, None)
        if value is not None:
            if not getattr(args, 'measure_training', False):
                parser.error(f'{name} requires --measure-training')
            if not math.isfinite(value) or value <= 0:
                parser.error(f'{name} must be positive and finite')
    if getattr(args, 'measure_training', False) and args.full_eval_interval == 0:
        parser.error('--measure-training requires a positive --full-eval-interval')
    if not 0 < args.initial_amplitude <= args.amplitude_max:
        parser.error('--initial-amplitude must be positive and <= --amplitude-max')
    if getattr(args, 'skip_zero', False) and args.gradient_mode not in ('memory', 'speed'):
        parser.error('--skip-zero requires --gradient-mode memory or speed')
    methods=[args.method_zh,args.method_z1]+([args.method_z2] if args.z2 is not None else [])
    if any(method != 'asm' for method in methods):
        if args.size % args.tile_size:
            parser.error('--tile-size must divide --size')
        if args.bandlimit:
            try:
                validate_shifted_asm_mask_options(args.mask_type,args.boundary_weight,args.mask_delta_pixels,nyquist_average=args.nyquist_average)
            except ValueError as error:
                parser.error(str(error))


def model_from_args(args, *, reference=False):
    mode = getattr(args, 'gradient_mode', 'direct')
    execution_mode = mode if not reference and mode in ('memory', 'speed') else 'legacy'
    return make_incoherent_model(args.size,args.wavelength,args.pitch,args.zh,args.z1,args.z2,
        method_zh='asm' if reference else args.method_zh,
        method_z1='asm' if reference else args.method_z1,
        method_z2='asm' if reference else args.method_z2,
        tile_size=args.tile_size,pad_factor=args.reference_pad_factor if reference else args.pad_factor,
        bandlimit=args.bandlimit,mask_type=args.mask_type,boundary_weight=args.boundary_weight,
        mask_delta_pixels=args.mask_delta_pixels,nyquist_average=args.nyquist_average,
        execution_mode=execution_mode, skip_zero=not reference and getattr(args, 'skip_zero', False)).to(args.device)




def inverse_run_config(args, output):
    config={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    config.setdefault('lr_schedule', 'fixed')
    for key in ('zh','z1','z2'):
        config.pop(key)
    config.update(geometry_schema=2,Zh=args.zh,Z1=args.z1,Z2=args.z2,
        methods={'Zh':args.method_zh,'Z1':args.method_z1,'Z2':args.method_z2 if args.z2 is not None else None},
        output_dir=str(output),target=str(args.target.resolve()),
        target2=str(args.target2.resolve()) if args.target2 else None,
        model='Ps(exp(i*theta) * Ph(a*w_m)); s = Z1[,Z2]',
        amplitude_shape=[args.size,args.size],amplitude_bounds=[0,args.amplitude_max],
        train_seed=args.seed+1,eval_seed=args.seed+2,patch_seed=args.seed+3,
        train_wavefronts_resampled_each_step=True,gradient_method=args.gradient_mode,
        target_normalization='max',reconstruction_normalization=None,
        wavefront_distribution='unit amplitude, iid uniform phase [0,2*pi)',
        optimizer_updates_per_iteration=1,loss='sum of screen mean-intensity MSEs')
    config['propagator']=('optics.propagation.MemoryEfficientAngularSpectrum' if args.gradient_mode == 'memory' else 'optics.propagation.AngularSpectrum') if args.method_zh==args.method_z1=='asm' and (args.z2 is None or args.method_z2=='asm') else 'per-stage selection; see methods'
    return config


def _write_csv(path, rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8') as file:
            writer=csv.DictWriter(file,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save_inverse_results(output,args,target,initial,reconstructed,amplitude,phase,history,elapsed,*,full_asm=None):
    def planes(value):
        return value if isinstance(value,dict) else {'Z1':value}
    targets,initials,recons=planes(target),planes(initial),planes(reconstructed)
    np.save(output/'amplitude_hologram.npy',amplitude.detach().cpu().numpy())
    phase_np=save_phase_hologram(phase,output/'phase_hologram.npy',output/'phase_hologram_preview.png')
    quality={'elapsed_seconds':elapsed,'screens':{}}
    fig,axes=plt.subplots(len(targets),4,figsize=(16,4*len(targets)),squeeze=False)
    for row,(label,tensor) in enumerate(targets.items()):
        target_np=tensor.detach().cpu().numpy()
        recon_np=recons[label].detach().cpu().numpy()
        initial_np=initials[label].detach().cpu().numpy()
        for prefix,array in (('target',target_np),('reconstructed',recon_np),('initial_reconstructed',initial_np)):
            np.save(output/f'{prefix}_{label}.npy',array)
        if label=='Z1':
            np.save(output/'target_intensity.npy',target_np)
            np.save(output/'reconstructed.npy',recon_np)
            np.save(output/'initial_reconstructed.npy',initial_np)
        result={'initial_evaluation_mse':float(np.mean((initial_np.astype(float)-target_np)**2)),
                'final_evaluation':{key:json_safe_number(value) for key,value in compute_image_metrics(target_np,recon_np).items()},
                'target_statistics':compute_intensity_statistics(target_np),
                'reconstructed_statistics':compute_intensity_statistics(recon_np)}
        if full_asm is not None:
            array=planes(full_asm)[label].detach().cpu().numpy()
            np.save(output/f'full_asm_reconstructed_{label}.npy',array)
            if label=='Z1':
                np.save(output/'full_asm_reconstructed.npy',array)
            result['full_asm_evaluation']={'metrics_vs_target':{key:json_safe_number(value) for key,value in compute_image_metrics(target_np,array).items()},'intensity_statistics':compute_intensity_statistics(array)}
        quality['screens'][label]=result
        for column,array,title,vmax in ((0,target_np,f'{label} target',1),(1,recon_np,f'{label} reconstruction',1),(2,amplitude.detach().cpu().numpy(),f'Amplitude [0,{args.amplitude_max:g}]',args.amplitude_max)):
            artist=axes[row,column].imshow(array,cmap='gray',vmin=0,vmax=vmax)
            axes[row,column].set_title(title)
            fig.colorbar(artist,ax=axes[row,column],shrink=0.82)
        plot_phase(axes[row,3],phase_np,title='Shared phase [rad]')
    for axis in axes.flat:
        axis.axis('off')
    fig.tight_layout()
    fig.savefig(output/'inverse_result.png',dpi=150)
    quality.update(quality['screens']['Z1'])  # 1面用の従来キーもZ1の別名として保持
    quality['total_final_evaluation_mse']=sum(result['final_evaluation']['mse'] for result in quality['screens'].values())
    quality['amplitude_statistics']=compute_intensity_statistics(amplitude)
    (output/'quality_metrics.json').write_text(json.dumps(quality,indent=2,allow_nan=False))
    _write_csv(output/'loss_history.csv',history)
    fig_loss,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].plot([row['step'] for row in history],[row['train_mse'] for row in history])
    axes[0].set(xlabel='Iteration (before update)',ylabel='Training objective',yscale='log')
    for key in ('amplitude_min','amplitude_mean','amplitude_max'):
        axes[1].plot([row['step'] for row in history],[row[key] for row in history],label=key)
    axes[1].set_ylim(-0.1,args.amplitude_max+0.1)
    axes[1].legend()
    fig_loss.tight_layout()
    fig_loss.savefig(output/'optimization_history.png',dpi=150)
    if args.show:
        plt.show()
    plt.close(fig)
    plt.close(fig_loss)
    return quality


class _TrainingMeasurement:
    def __init__(self, args):
        self.cuda = torch.device(args.device) if args.device == 'cuda' else None
        self.seconds = 0.0
        self.peak = 0 if self.cuda is not None else None
        self.target_mse = args.target_mse
        self.budget = args.max_training_seconds

    def synchronize(self):
        if self.cuda is not None:
            torch.cuda.synchronize(self.cuda)

    def start_interval(self):
        self.synchronize()
        if self.cuda is not None:
            torch.cuda.reset_peak_memory_stats(self.cuda)
        return time.perf_counter()

    def finish_interval(self, start):
        self.synchronize()
        self.seconds += time.perf_counter() - start
        if self.cuda is not None:
            self.peak = max(self.peak, torch.cuda.max_memory_allocated(self.cuda))

    @property
    def budget_exhausted(self):
        return self.budget is not None and self.seconds >= self.budget

    def reached(self, mse):
        in_budget = self.budget is None or self.seconds <= self.budget
        return self.target_mse is not None and in_budget and mse <= self.target_mse


def run_inverse(args,project_root,script_file):
    if args.z2 is not None and args.target2 is None:
        args.target2=Path(project_root)/'data/targets/mandrill.tiff'
    targets={'Z1':load_target_intensity(args.target,args.size,args.device,channel=args.channel,normalization='max')}
    if args.z2 is not None:
        targets['Z2']=load_target_intensity(args.target2,args.size,args.device,channel=args.channel,normalization='max')
    model=model_from_args(args)
    amplitude=nn.Parameter(torch.full((args.size,args.size),args.initial_amplitude,device=args.device))
    phase=nn.Parameter(make_initial_phase(args.size,args.device,args.initial_phase,seed=args.seed))
    measurement = _TrainingMeasurement(args) if getattr(args, 'measure_training', False) else None
    memory_mode = args.gradient_mode == 'memory'
    adam_fused = args.gradient_mode in ('memory', 'speed') and args.device == 'cuda'
    optimizer=torch.optim.Adam([{'params':[amplitude],'lr':args.lr_amplitude},
                                {'params':[phase],'lr':args.lr_phase}], fused=adam_fused or None)
    initial_rates = (args.lr_amplitude, args.lr_phase)
    train_batch_size = 1 if memory_mode else args.train_batch_size
    eval_batch_size = 1 if memory_mode and measurement is None else args.eval_batch_size
    generator=torch.Generator().manual_seed(args.seed+1)
    patch_generator=torch.Generator().manual_seed(args.seed+3)
    sampled=[label for label in targets if getattr(args,'method_'+label.lower())=='sampled_shifted']
    stream_phase_tiles = memory_mode and args.method_zh == 'shifted' and len(sampled) == len(targets)
    generation = getattr(args, 'wavefront_generation', 'auto')
    if generation in ('tile', 'tile-cuda') and not stream_phase_tiles:
        raise ValueError('Tile wavefront generation requires memory mode, shifted Zh and sampled screens')
    generate_tiles = stream_phase_tiles and generation != 'full'
    generate_tiles_on_cuda = generation == 'tile-cuda'
    if generate_tiles_on_cuda and args.device != 'cuda':
        raise ValueError('--wavefront-generation tile-cuda requires --device cuda')
    scales={label:((args.size+args.tile_size-1)/args.size)**2 if args.patch_sampling=='random_partial' else 1.0 for label in sampled}
    output=get_output_directory(project_root,script_file,output_root='outputs_inc') if args.output_dir is None else args.output_dir.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    config=inverse_run_config(args,output)
    use_lr_schedule = config['lr_schedule'] == 'cosine'
    config['patch_loss_scales']=scales
    config['adam_fused']=adam_fused
    config['training_wavefront_policy'] = (
        'replay_per_tile_seeds' if generate_tiles else
        'replay_one_at_a_time' if memory_mode else 'retain_training_batch'
    )
    config['training_wavefront_generation_device'] = 'cuda' if generate_tiles_on_cuda else 'cpu'
    config['effective_train_batch_size']=(train_batch_size if args.gradient_mode in ('memory', 'recompute')
                                          else args.train_wavefronts)
    config['effective_eval_batch_size']=eval_batch_size
    config['stream_phase_tiles'] = stream_phase_tiles
    if measurement is not None:
        config.update(evaluation_propagation='ordinary ASM in both intervals',
                      evaluation_normalization=None,
                      training_memory_metric='max CUDA allocated bytes over measured learning intervals',
                      training_measurement_scope='wavefronts, forward, backward and Adam; gradient validation excluded')
    (output/'run_config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False,allow_nan=False))
    print(f'Zh={args.zh:g} m ({args.method_zh}), Z1={args.z1:g} m ({args.method_z1}), Z2={args.z2} ({args.method_z2 if args.z2 is not None else "disabled"})',flush=True)
    start=time.perf_counter()
    evaluation_history = []
    evaluation_log_seconds = 0.0

    def measure_evaluation(step):
        nonlocal evaluation_log_seconds
        start_eval = time.perf_counter()
        reference = model_from_args(args, reference=True)
        images = {label: image.cpu() for label, image in
                  evaluate(reference, amplitude, phase, args.eval_wavefronts, eval_batch_size, args.seed+2).items()}
        del reference
        metrics = {label: compute_image_metrics(targets[label], image) for label, image in images.items()}
        measurement.synchronize()
        mse = sum(values['mse'] for values in metrics.values())
        row = dict(
            step=step, cumulative_training_seconds=measurement.seconds,
            training_peak_allocated_bytes=measurement.peak,
            training_peak_allocated_mib=None if measurement.peak is None else measurement.peak / 2**20,
            evaluation_seconds=time.perf_counter()-start_eval,
            total_mse=mse, reached_target=measurement.reached(mse),
        )
        for label, values in metrics.items():
            row.update({f'mse_{label}': values['mse'], f'ssim_{label}': values['ssim']})
        evaluation_history.append(row)
        log_start = time.perf_counter()
        _write_csv(output/'evaluation_history.csv', evaluation_history)
        evaluation_log_seconds += time.perf_counter() - log_start
        print(f"Evaluation after {step} updates: ASM MSE={mse:.7g}, "
              f"learning={measurement.seconds:.3f} s, "
              f"peak allocated={measurement.peak} bytes", flush=True)
        return images

    initial = (measure_evaluation(0) if measurement is not None else
               evaluate(model,amplitude,phase,args.eval_wavefronts,eval_batch_size,args.seed+2))
    if measurement is None:
        print('Initial evaluation MSE:',{label:float((value-targets[label]).square().mean()) for label,value in initial.items()},flush=True)
    def record_evaluation(step,images):
        evaluation_history.append({'step':step,**{f'mse_{label}':float((value-targets[label]).square().mean()) for label,value in images.items()}})
    if measurement is None:
        record_evaluation(0,initial)
    reconstructed = initial
    history=[]
    for step in range(args.steps):
        if measurement is not None:
            if evaluation_history[-1]['reached_target']:
                break
            interval_start = measurement.start_interval()
        optimizer.zero_grad(set_to_none=True)
        if generate_tiles:
            waves = RandomTiledWavefrontReplay(
                args.train_wavefronts, args.size, generator, tile_size=args.tile_size,
                generate_on_device=generate_tiles_on_cuda,
            )
        elif memory_mode:
            waves = RandomWavefrontReplay(args.train_wavefronts, args.size, generator)
        else:
            waves = random_wavefronts(args.train_wavefronts, args.size, generator, args.device)
        patches=sample_screen_patches(args,sampled,patch_generator)
        if args.gradient_mode in ('recompute', 'memory'):
            loss,predicted=incoherent_mse_backward(model,amplitude,phase,targets,waves,train_batch_size,patches=patches,loss_scales=scales)
        else:
            predicted=model(amplitude,phase,waves,patches=patches)
            loss=sum(screen_mse_terms(value,targets[label],patches.get(label),scale=scales.get(label,1.0))[0] for label,value in predicted.items())
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
        if measurement is not None:
            measurement.finish_interval(interval_start)
        if not all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in (amplitude,phase)):
            raise RuntimeError('Missing or non-finite gradient')
        if measurement is not None:
            interval_start = measurement.start_interval()
        for group, initial_lr in zip(optimizer.param_groups, initial_rates):
            group['lr'] = scheduled_learning_rate(step, initial_lr, args.steps, use_schedule=use_lr_schedule)
        projected_step(optimizer,amplitude,phase,amplitude_max=args.amplitude_max)
        if measurement is not None:
            measurement.finish_interval(interval_start)
        row={'step':step,'train_mse':loss.item(),'amplitude_min':amplitude.detach().min().item(),'amplitude_mean':amplitude.detach().mean().item(),'amplitude_max':amplitude.detach().max().item()}
        for label,value in predicted.items():
            row[f'train_objective_{label}']=screen_mse_terms(value.detach(),targets[label],patches.get(label),scale=scales.get(label,1.0))[0].item()
        for label in sampled:
            row[f'patch_top_{label}'],row[f'patch_left_{label}']=patches[label]
        if measurement is not None:
            for label in targets:
                top, left = patches.get(label, (0, 0))
                width = args.tile_size if label in patches else args.size
                rows = min(args.size, top+width) - max(0, top)
                cols = min(args.size, left+width) - max(0, left)
                row[f'observed_pixels_{label}'] = rows * cols
            del loss, predicted, waves, value
        history.append(row)
        if step%args.log_every==0 or step==args.steps-1:
            print(f"step={step}, objective={row['train_mse']:.8f}, patches={patches}",flush=True)
        updates = step + 1
        if measurement is not None:
            if updates % args.full_eval_interval == 0 or updates == args.steps or measurement.budget_exhausted:
                reconstructed = measure_evaluation(updates)
                if evaluation_history[-1]['reached_target'] or measurement.budget_exhausted:
                    break
        elif args.full_eval_interval and updates % args.full_eval_interval == 0 and updates < args.steps:
            images=evaluate(model,amplitude,phase,args.eval_wavefronts,eval_batch_size,args.seed+2)
            record_evaluation(updates,images)
    full_asm=None
    if measurement is None:
        reconstructed=evaluate(model,amplitude,phase,args.eval_wavefronts,eval_batch_size,args.seed+2)
        record_evaluation(args.steps,reconstructed)
        if any(method!='asm' for method in (args.method_zh,args.method_z1,*([args.method_z2] if args.z2 is not None else []))):
            full_asm=evaluate(model_from_args(args,reference=True),amplitude,phase,args.eval_wavefronts,eval_batch_size,args.seed+2)
    if args.device=='cuda':
        torch.cuda.synchronize()
    save_start = time.perf_counter()
    quality=save_inverse_results(output,args,targets,initial,reconstructed,amplitude,phase,history,save_start-start,full_asm=full_asm)
    _write_csv(output/'evaluation_history.csv',evaluation_history)
    if measurement is not None:
        final = evaluation_history[-1]
        quality['training_measurement'] = dict(
            **final, target_mse=measurement.target_mse, budget_seconds=measurement.budget,
            stop_reason=('target' if final['reached_target'] else
                         'budget' if measurement.budget_exhausted else 'updates'),
            total_evaluation_seconds=sum(row['evaluation_seconds'] for row in evaluation_history),
            result_save_seconds=evaluation_log_seconds+time.perf_counter()-save_start,
            mean_observed_pixels={
                label: float(np.mean([row[f'observed_pixels_{label}'] for row in history]))
                if history else None for label in targets
            },
        )
        (output/'quality_metrics.json').write_text(json.dumps(quality,indent=2,allow_nan=False))
    print('Final evaluation MSE:',{label:result['final_evaluation']['mse'] for label,result in quality['screens'].items()},flush=True)
    print(f'Saved: {output}',flush=True)
    return quality
