"""Random input-tile subsampling with full-output and improved-B optimization.

Examples (from the project root):
  .venv/bin/python examples/compare_sampled_input_tiles.py --method all --n-drop 4
  .venv/bin/python examples/compare_sampled_input_tiles.py --method b --n-drop 8

Each iteration samples without replacement. Optional --input-compensation field
multiplies the coherently summed complex field by 16/(16-n) before intensity.
The default none preserves the original uncorrected experiment.
Final images use all input tiles and the original nonoverlapping output grid.
Only experiment files are written; production optics is not modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.inverseAwithtile_random_patch2 import select_random_patch
from optics.image_utils import load_target_intensity, overlapping_patch_mse
from optics.phase_utils import make_initial_phase, save_phase_hologram
from optics.propagation import AngularSpectrum
from optics.shifted_asm import (
    TiledShiftedAngularSpectrum, shifted_asm_bandlimit_mask,
    shifted_asm_frequency_grid,
)

OUT = ROOT / "outputs/input_tile_sampling_20261102"


def compensate_complex_field(field, total_inputs, selected_inputs, mode):
    """Unbiased complex-field estimator; intensity/loss need not be unbiased."""
    if not 1 <= selected_inputs <= total_inputs:
        raise ValueError("selected_inputs must be in [1,total_inputs]")
    if mode == 'none':
        return field
    if mode != 'field':
        raise ValueError("mode must be none or field")
    return field * (total_inputs / selected_inputs)


def sample_sequences(steps, tile_count, keep, field_size, tile_size, seed):
    """Independent RNGs; n=8 selections are nested in n=4 selections."""
    if not 1 <= keep <= tile_count:
        raise ValueError("keep must be in [1,tile_count]")
    rng = random.Random(seed + 10000)
    permutations = np.array([rng.sample(range(tile_count), tile_count)
                             for _ in range(steps)], dtype=np.int64)
    selected = np.sort(permutations[:, :keep], axis=1)
    patch_rng = random.Random(seed)
    patches = np.array([select_random_patch(field_size, tile_size, patch_rng)
                        for _ in range(steps)], dtype=np.int64)
    return selected, patches, permutations


class SampledInputPropagation(nn.Module):
    """Subset the existing transfer functions; sum spectra before the IFFT.

    IFFT linearity gives the same coherent sum as pair-by-pair propagation.
    Only the selected input tile spectra and transfer products are evaluated.
    This cached implementation is for the present N=256 experiment, not a
    claim of out-of-core memory scaling.
    """
    def __init__(self, n=256, tile=64, *, wavelength=633e-9, z=.03,
                 pitch=1e-5, mask_delta=16):
        super().__init__()
        self.n,self.tile,self.count = n,tile,(n//tile)**2
        self.wavelength,self.z,self.pitch = wavelength,z,pitch
        self.mask_delta = mask_delta
        self.fft_size,self.offset = 2*tile,tile//2
        self.reference = TiledShiftedAngularSpectrum(
            field_size=n,tile_size=tile,wavelength=wavelength,z=z,pitch=pitch,
            pad_factor=2,bandlimit=True,mask_type='soft',boundary_weight=.5,
            mask_delta_pixels=mask_delta,nyquist_average=True)
        fx,fy = shifted_asm_frequency_grid(self.fft_size,pitch)
        self.register_buffer('fx',fx)
        self.register_buffer('fy',fy)
        self.register_buffer('fz',torch.sqrt(wavelength**-2-fx**2-fy**2))
        self.register_buffer('origins',torch.tensor(
            [(r*tile,c*tile) for r in range(n//tile) for c in range(n//tile)],
            dtype=torch.int64))

    def spectra(self,field,selected):
        k = self.n//self.tile
        tiles = field.reshape(k,self.tile,k,self.tile).permute(0,2,1,3).reshape(
            self.count,self.tile,self.tile).index_select(0,selected)
        after = self.fft_size-self.tile-self.offset
        return torch.fft.fft2(F.pad(tiles,(self.offset,after,self.offset,after)))

    def full(self,field,selected):
        spectra = self.spectra(field,selected)
        transfers = self.reference.transfer_functions.index_select(1,selected)
        output = torch.fft.ifft2((spectra.unsqueeze(0)*transfers).sum(dim=1))
        output = output[:,self.offset:self.offset+self.tile,self.offset:self.offset+self.tile]
        k=self.n//self.tile
        return output.reshape(k,k,self.tile,self.tile).permute(0,2,1,3).reshape(self.n,self.n)

    def patch(self,field,selected,top,left):
        spectra = self.spectra(field,selected)
        origins = self.origins.index_select(0,selected)
        sx = (top-origins[:,0]).to(torch.float64)*self.pitch
        sy = (left-origins[:,1]).to(torch.float64)*self.pitch
        phase = 2*math.pi*(self.z*self.fz.unsqueeze(0)+
                          sx[:,None,None]*self.fx+sy[:,None,None]*self.fy)
        h = torch.exp(1j*phase).to(field.dtype)
        masks = torch.stack([shifted_asm_bandlimit_mask(
            self.fx,self.fy,wavelength=self.wavelength,z=self.z,pitch=self.pitch,
            shift_x=float(x),shift_y=float(y),mask_type='soft',
            mask_delta_pixels=self.mask_delta,nyquist_average=True)
            for x,y in zip(sx,sy)])
        output = torch.fft.ifft2((spectra*h*masks).sum(dim=0))
        return output[self.offset:self.offset+self.tile,self.offset:self.offset+self.tile]


def configure_font():
    font=Path('/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),
                         'font.size':11,'axes.unicode_minus':False})


@torch.no_grad()
def evaluate(phi,log_amplitude,model,target,full_asm,all_inputs):
    field=log_amplitude.exp()*torch.exp(1j*phi)
    tiled=model.full(field,all_inputs)
    full=full_asm(field)
    return tiled,full,dict(tiled_target_mse=float((tiled.abs().square()-target).square().mean()),
                          full_asm_target_mse=float((full.abs().square()-target).square().mean()),
                          tiled_full_intensity_mse=float((tiled.abs().square()-full.abs().square()).square().mean()),
                          amplitude=float(log_amplitude.exp()))


def run(args):
    torch.set_num_threads(1)
    compensation=getattr(args,'input_compensation','none')
    output_root=OUT if compensation=='none' else OUT.with_name(OUT.name+'_field_compensated')
    folder=output_root/f'{args.method}_n{args.n_drop}'
    folder.mkdir(parents=True,exist_ok=True)
    configure_font()
    n,tile=256,64
    keep=16-args.n_drop
    selected,patches,permutations=sample_sequences(args.steps,16,keep,n,tile,args.seed)
    np.save(folder/'selected_input_tiles.npy',selected)
    np.save(folder/'input_permutations.npy',permutations)
    np.save(folder/'patch_origins.npy',patches)
    source_names=['optics/shifted_asm.py','optics/shifted_asm_patch.py',
                  'optics/propagation.py','optics/phase_utils.py','optics/image_utils.py',
                  'examples/inverseAwithtile_random_patch2.py']
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_names}
    config=dict(method=args.method,n_drop=args.n_drop,input_tiles_kept=keep,
        input_sampling='uniform without replacement, reselected every iteration, shared by all output positions',
        tile_index_order='row-major 0..15',input_seed=args.seed+10000,
        input_amplitude_compensation=compensation=='field',input_compensation=compensation,
        training_complex_field_gain=16/keep if compensation=='field' else 1,
        compensation_stage='coherent output field before abs-square; never multiply target or loss',
        inference_all16_gain=1,last_subset_gain=16/keep if compensation=='field' else 1,
        inference_input_tiles='all 16',
        n=n,tile_size=tile,fft_size=128,pitch_metres=1e-5,wavelength_metres=633e-9,
        distance_metres=.03,pad_factor=2,mask_type='soft',mask_delta_pixels=16,
        nyquist_average=True,initial_phase=args.initial_phase,seed=args.seed,
        num_iters=args.steps,learning_rate=.02,evaluation_interval=100,
        output_assembly='original nonoverlapping 64-pixel grid',
        output_training='all 16 output tiles per iteration' if args.method=='all' else 'improved B: uniform integer patch origin [-63,255]^2; overlap loss /4096',
        source_sha256=hashes,model_implementation='same per-pair optics transfer functions, coherent spectral sum before IFFT')
    (folder/'run_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
    model=SampledInputPropagation()
    target=load_target_intensity(ROOT/'data/targets/pepper.tiff',n,'cpu',channel='red',normalization=None)
    full_asm=AngularSpectrum(SimpleNamespace(nx=n,ny=n,lambdas=633e-9),.03,1e-5,1e-5)
    phi=nn.Parameter(make_initial_phase(n,'cpu',args.initial_phase,seed=args.seed))
    log_amplitude=nn.Parameter(torch.tensor(0.0))
    optimizer=torch.optim.Adam([phi,log_amplitude],lr=.02)
    all_inputs=torch.arange(16)
    histories=[];evaluations=[]
    _,_,initial=evaluate(phi,log_amplitude,model,target,full_asm,all_inputs)
    evaluations.append(dict(iteration=-1,**initial))
    start=time.perf_counter()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        indices=torch.from_numpy(selected[step])
        field=log_amplitude.exp()*torch.exp(1j*phi)
        if args.method=='all':
            predicted=model.full(field,indices)
            predicted=compensate_complex_field(predicted,16,keep,compensation)
            loss=(predicted.abs().square()-target).square().mean()
        else:
            top,left=map(int,patches[step])
            predicted=model.patch(field,indices,top,left)
            predicted=compensate_complex_field(predicted,16,keep,compensation)
            loss=overlapping_patch_mse(predicted.abs().square(),target,top,left)
        loss.backward();optimizer.step()
        histories.append(dict(iteration=step,loss=float(loss.detach()),amplitude=float(log_amplitude.detach().exp())))
        if (step+1)%100==0 or step==args.steps-1:
            tiled,full,record=evaluate(phi,log_amplitude,model,target,full_asm,all_inputs)
            evaluations.append(dict(iteration=step,**record))
            print(json.dumps(dict(step=step,train_loss=histories[-1]['loss'],elapsed_seconds=time.perf_counter()-start,**record)),flush=True)
            (folder/'progress.json').write_text(json.dumps(dict(iteration=step,**record)))
    elapsed=time.perf_counter()-start
    tiled,full,record=evaluate(phi,log_amplitude,model,target,full_asm,all_inputs)
    with torch.no_grad():
        final_field=log_amplitude.exp()*torch.exp(1j*phi)
        subset_raw=model.full(final_field,torch.from_numpy(selected[-1]))
        subset_tiled=compensate_complex_field(subset_raw,16,keep,compensation)
        # Check production optics on the final SLM, independently of the fast sum.
        production=model.reference(final_field)
        torch.testing.assert_close(tiled,production,rtol=2e-5,atol=3e-6)
    save_phase_hologram(phi,folder/'phase_hologram.npy',folder/'phase_hologram_preview.png')
    np.save(folder/'phase_unwrapped.npy',phi.detach().numpy())
    np.save(folder/'optimized_amplitude.npy',log_amplitude.detach().exp().numpy())
    np.save(folder/'target_intensity.npy',target.numpy())
    np.save(folder/'tiled_field_all16.npy',tiled.numpy())
    np.save(folder/'full_asm_field_all16.npy',full.numpy())
    np.save(folder/'tiled_field_last_subset.npy',subset_tiled.numpy())
    np.save(folder/'tiled_field_last_subset_raw.npy',subset_raw.numpy())
    np.save(folder/'reconstructed_A.npy',tiled.abs().square().numpy())
    for name,rows in [('training_history',histories),('full_evaluation_history',evaluations)]:
        with (folder/f'{name}.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for name,digest in hashes.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    metrics=dict(**record,elapsed_seconds=elapsed,
                 last_subset_tiled_target_mse=float((subset_tiled.abs().square()-target).square().mean()),
                 last_subset_raw_target_mse=float((subset_raw.abs().square()-target).square().mean()),
                 input_tile_selection_counts=np.bincount(selected.ravel(),minlength=16).tolist(),
                 production_forward_max_abs_error=float((tiled-production).abs().max()),
                 existing_optics_unchanged=True)
    (folder/'metrics.json').write_text(json.dumps(metrics,indent=2))
    fig,axes=plt.subplots(1,4,figsize=(14,4),layout='constrained')
    for ax,img,title in zip(axes,[target.numpy(),full.abs().square().numpy(),tiled.abs().square().numpy(),subset_tiled.abs().square().numpy()],
                          ['Target',f'Full ASM・全16入力\nMSE {record["full_asm_target_mse"]:.5f}',f'Tiled・全16入力\nMSE {record["tiled_target_mse"]:.5f}',f'Tiled・最後の{keep}入力\nMSE {metrics["last_subset_tiled_target_mse"]:.5f}']):
        ax.imshow(img,cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.set_title(title,fontsize=11);ax.axis('off')
    correction_label=f'複素振幅に16/{keep}補正' if compensation=='field' else '補正なし'
    fig.suptitle(f'{"① 出力全タイル" if args.method=="all" else "② 改良B"}／n={args.n_drop}（毎反復{keep}/16入力）／{args.initial_phase}初期化／{correction_label}',fontsize=12)
    fig.savefig(folder/'comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)
    print('COMPLETED',folder,json.dumps(metrics),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=['all','b'],required=True)
    parser.add_argument('--n-drop',type=int,choices=[0,4,8],required=True)
    parser.add_argument('--steps',type=int,default=2000)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--initial-phase',choices=['zero','random'],default='random')
    parser.add_argument('--input-compensation',choices=['none','field'],default='none')
    run(parser.parse_args())
