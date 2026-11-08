"""保存ホログラムの再生比較。Zhは通常ASM、Z1/Z2の伝播方法を選ぶ。"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
PROJECT_ROOT=Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0,str(PROJECT_ROOT))
from optics.experiment_utils import get_output_directory
from optics.incoherent_experiment import normalize_run_config
from optics.incoherent import make_incoherent_model,load_holograms,evaluate
from optics.image_utils import load_target_intensity
from optics.image_metrics import compute_image_metrics,compute_intensity_statistics,json_safe_number
from optics.shifted_asm import validate_shifted_asm_mask_options

DATA_DIR=PROJECT_ROOT/'outputs_inc/inverse_asm'
AMPLITUDE_FILENAME='amplitude_hologram.npy'
PHASE_FILENAME='phase_hologram.npy'
# Noneなら保存された目標画像を使う。別の比較画像を選ぶ場合はPathを指定。
TARGET_IMAGE_PATH_Z1=None
TARGET_IMAGE_PATH_Z2=None
Zh=0.03  # 振幅面→位相面。Noneなら保存条件を使用
Z1=0.05  # 位相面→スクリーン1
Z2=None  # 位相面→スクリーン2。保存条件にもなければ無効
METHOD_ZH='asm'  # この比較ではZhを通常ASMに固定
METHOD_Z1='shifted'
METHOD_Z2='shifted'
TILE=64
PAD_FACTOR=2
BANDLIMIT=True
MASK_TYPE='soft'
BOUNDARY_WEIGHT=0.5
MASK_DELTA_PIXELS=16.0
NYQUIST_AVERAGE=True
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
PITCH=None
WAVELENGTH=None
NUM_WAVEFRONTS=None
SEED=None
BATCH_SIZE=1
DIFFERENCE_VMAX=1.0


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=DATA_DIR)
    for name in ('amplitude-path','phase-path','source-config','output-dir'):
        p.add_argument('--'+name,type=Path,default=None)
    p.add_argument('--target','--target1',dest='target',type=Path,default=TARGET_IMAGE_PATH_Z1)
    p.add_argument('--target2',type=Path,default=TARGET_IMAGE_PATH_Z2)
    p.add_argument('--channel',choices=('red','grayscale'),default=None)
    for name,default in (('zh',Zh),('z1',Z1),('z2',Z2),('pitch',PITCH),('wavelength',WAVELENGTH)):
        p.add_argument('--'+name,type=float,default=default)
    for name,default in (('zh',METHOD_ZH),('z1',METHOD_Z1),('z2',METHOD_Z2)):
        p.add_argument('--method-'+name,choices=('asm',) if name=='zh' else ('asm','shifted'),default=default)
    p.add_argument('--single-screen',action='store_true')
    p.add_argument('--tile-size',type=int,default=TILE)
    p.add_argument('--pad-factor',type=int,default=PAD_FACTOR)
    p.add_argument('--reference-pad-factor',type=int,default=None)
    p.add_argument('--bandlimit',action=argparse.BooleanOptionalAction,default=BANDLIMIT)
    p.add_argument('--mask-type',choices=('hard','soft','inward'),default=MASK_TYPE)
    p.add_argument('--boundary-weight',type=float,default=BOUNDARY_WEIGHT)
    p.add_argument('--mask-delta-pixels',type=float,default=MASK_DELTA_PIXELS)
    p.add_argument('--nyquist-average',action=argparse.BooleanOptionalAction,default=NYQUIST_AVERAGE)
    p.add_argument('--wavefronts',type=int,default=NUM_WAVEFRONTS)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--batch-size',type=int,default=BATCH_SIZE)
    p.add_argument('--device',choices=('cpu','cuda'),default=DEVICE)
    p.add_argument('--amplitude-max',type=float,default=None,
                   help='Amplitude upper bound; defaults to the saved optimization bound')
    p.add_argument('--difference-vmax',type=float,default=DIFFERENCE_VMAX,
                   help='Symmetric +/- color limit for signed Target - Full ASM intensity')
    p.add_argument('--show',action='store_true')
    return p.parse_args(argv)


def load_settings(args):
    args.data_dir=args.data_dir.expanduser().resolve()
    config_path=(args.source_config or args.data_dir/'run_config.json').expanduser().resolve()
    source=normalize_run_config(json.loads(config_path.read_text()) if config_path.is_file() else {})
    if args.source_config is not None and not config_path.is_file():
        raise FileNotFoundError(config_path)
    defaults={'zh':source['Zh'],'z1':source['Z1'],'z2':source['Z2'],
              'wavelength':source.get('wavelength',633e-9),'pitch':source.get('pitch',10e-6),
              'wavefronts':source.get('eval_wavefronts',300),'seed':source.get('eval_seed',44),
              'reference_pad_factor':source.get('reference_pad_factor',source.get('pad_factor',2)),
              'channel':source.get('channel','red'),
              'amplitude_max':source.get('amplitude_max',source.get('amplitude_bounds',[0,4])[-1])}
    for name,default in defaults.items():
        if getattr(args,name) is None:
            setattr(args,name,default)
    if args.single_screen:
        args.z2=None
    if args.target2 is not None and args.z2 is None:
        raise ValueError('target2 requires Z2')
    for name in ('zh','z1','wavelength','pitch','difference_vmax','amplitude_max'):
        if not math.isfinite(getattr(args,name)) or getattr(args,name)<=0:
            raise ValueError(f'{name} must be positive and finite')
    if args.z2 is not None and (not math.isfinite(args.z2) or args.z2<=0):
        raise ValueError('Z2 must be positive and finite')
    for name in ('tile_size','pad_factor','reference_pad_factor','wavefronts','batch_size'):
        if not isinstance(getattr(args,name),int) or getattr(args,name)<1:
            raise ValueError(f'{name} must be a positive integer')
    if args.bandlimit:
        validate_shifted_asm_mask_options(args.mask_type,args.boundary_weight,args.mask_delta_pixels,nyquist_average=args.nyquist_average)
    return source,config_path if config_path.is_file() else None


def load_targets(args,source,size):
    targets,paths={},{}
    for label,explicit,key,fallback in (('Z1',args.target,'target','pepper.tiff'),('Z2',args.target2,'target2','mandrill.tiff')):
        if label=='Z2' and args.z2 is None:
            continue
        if explicit is not None:
            path=explicit.expanduser().resolve()
        elif (args.data_dir/f'target_{label}.npy').is_file():
            path=args.data_dir/f'target_{label}.npy'
        elif label=='Z1' and (args.data_dir/'target_intensity.npy').is_file():
            path=args.data_dir/'target_intensity.npy'
        else:
            path=Path(source.get(key) or PROJECT_ROOT/'data/targets'/fallback).expanduser().resolve()
        if path.suffix.lower()=='.npy':
            array=np.load(path,allow_pickle=False)
            if array.shape!=(size,size) or np.iscomplexobj(array) or not np.isfinite(array).all() or np.any(array<0):
                raise ValueError(f'Invalid target array for {label}')
            tensor=torch.tensor(array,dtype=torch.float32,device=args.device)
            if not torch.isfinite(tensor).all():
                raise ValueError('Target cannot be represented as finite float32')
        else:
            tensor=load_target_intensity(path,size,args.device,channel=args.channel,normalization='max')
        targets[label],paths[label]=tensor,path
    return targets,paths


def save_comparison(output,args,targets,references,selected):
    figure,axes=plt.subplots(len(targets),4,figsize=(17,4*len(targets)),squeeze=False)
    method_names={'asm':'Full ASM','shifted':'Tiled shifted ASM'}
    for row,label in enumerate(targets):
        method_name=method_names[getattr(args,'method_'+label.lower())]
        arrays={'target':targets[label].cpu().numpy(),'full_asm_intensity':references[label].cpu().numpy(),'selected_intensity':selected[label].cpu().numpy()}
        arrays['intensity_difference']=np.abs(arrays['selected_intensity']-arrays['full_asm_intensity'])
        arrays['target_minus_full_asm']=arrays['target']-arrays['full_asm_intensity']
        for prefix,array in arrays.items():
            np.save(output/f'{prefix}_{label}.npy',array)
        if label=='Z1':
            for prefix,alias in (('target','target_intensity'),('full_asm_intensity','full_asm_intensity'),('selected_intensity','shifted_intensity'),('intensity_difference','intensity_difference'),('target_minus_full_asm','target_minus_full_asm')):
                np.save(output/f'{alias}.npy',arrays[prefix])
        for column,(prefix,title) in enumerate((('target','Target'),('full_asm_intensity','Full ASM'),('selected_intensity',method_name),('target_minus_full_asm','Difference: Target - Full ASM'))):
            artist=axes[row,column].imshow(arrays[prefix],cmap='RdBu_r' if column==3 else 'gray',vmin=-args.difference_vmax if column==3 else 0,vmax=args.difference_vmax if column==3 else 1)
            axes[row,column].set_title(f'{label}: {title}')
            axes[row,column].axis('off')
            figure.colorbar(artist,ax=axes[row,column],shrink=0.8)
    geometry=f'Zh={args.zh:g} m (Full ASM), Z1={args.z1:g} m ({method_names[args.method_z1]})'
    geometry+=f', Z2={args.z2:g} m ({method_names[args.method_z2]})' if args.z2 is not None else ', Z2 disabled'
    figure.suptitle(f'{geometry}; M={args.wavefronts}')
    figure.tight_layout()
    figure.savefig(output/'comparison.png',dpi=150)
    if args.show:
        plt.show()
    plt.close(figure)


@torch.no_grad()
def run(args):
    source,source_path=load_settings(args)
    amplitude_path=(args.amplitude_path or args.data_dir/AMPLITUDE_FILENAME).expanduser().resolve()
    phase_path=(args.phase_path or args.data_dir/PHASE_FILENAME).expanduser().resolve()
    amplitude,phase=load_holograms(amplitude_path,phase_path,args.device,
                                  amplitude_max=args.amplitude_max)
    size=len(amplitude)
    active=[args.method_zh,args.method_z1]+([args.method_z2] if args.z2 is not None else [])
    if size<11 or (any(method=='shifted' for method in active) and size%args.tile_size):
        raise ValueError('N must be >=11 and divisible by tile_size for shifted ASM')
    targets,paths=load_targets(args,source,size)
    output=get_output_directory(PROJECT_ROOT,__file__,output_root='outputs_inc')/args.data_dir.name if args.output_dir is None else args.output_dir.expanduser().resolve()
    if output.resolve() in {args.data_dir,amplitude_path.parent,phase_path.parent}:
        raise ValueError('Output must differ from source hologram directory')
    output.mkdir(parents=True,exist_ok=True)
    config={key:str(value) if isinstance(value,Path) else value for key,value in vars(args).items()}
    for name in ('zh','z1','z2'):
        config.pop(name)
    config.update(geometry_schema=2,Zh=args.zh,Z1=args.z1,Z2=args.z2,size=size,
                  methods={'Zh':args.method_zh,'Z1':args.method_z1,'Z2':args.method_z2 if args.z2 is not None else None},
                  amplitude_path=str(amplitude_path),phase_path=str(phase_path),output_dir=str(output),
                  source_config=str(source_path) if source_path else None,holograms_optimized=False,
                  difference_display='Target - Full ASM intensity (signed, symmetric color scale)',
                  source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (amplitude_path,phase_path,*paths.values())})
    (output/'run_config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False,allow_nan=False))
    options=dict(size=size,wavelength=args.wavelength,pitch=args.pitch,zh=args.zh,z1=args.z1,z2=args.z2)
    models={'full_asm':make_incoherent_model(**options,pad_factor=args.reference_pad_factor),
            'selected':make_incoherent_model(**options,method_zh=args.method_zh,method_z1=args.method_z1,method_z2=args.method_z2,
                tile_size=args.tile_size,pad_factor=args.pad_factor,bandlimit=args.bandlimit,mask_type=args.mask_type,
                boundary_weight=args.boundary_weight,mask_delta_pixels=args.mask_delta_pixels,nyquist_average=args.nyquist_average)}
    results,timings={},{}
    for name,model in models.items():
        print(f'Evaluating {name}: Zh={args.zh}, Z1={args.z1}, Z2={args.z2}',flush=True)
        if args.device=='cuda':
            torch.cuda.synchronize()
        start=time.perf_counter()
        results[name]=evaluate(model.to(args.device),amplitude,phase,args.wavefronts,args.batch_size,args.seed)
        if args.device=='cuda':
            torch.cuda.synchronize()
        timings[name]=time.perf_counter()-start
    quality={'screens':{},'elapsed_seconds':timings,'wavefronts':args.wavefronts,'seed':args.seed}
    input_power=amplitude.square().sum().item()
    quality['input_power']=input_power
    for label,target in targets.items():
        item={}
        for name in results:
            intensity=results[name][label]
            item[name]={'metrics_vs_target':{key:json_safe_number(value) for key,value in compute_image_metrics(target,intensity).items()},'intensity_statistics':compute_intensity_statistics(intensity),'sensor_power':intensity.sum().item(),'sensor_to_input_power_ratio':intensity.sum().item()/input_power if input_power else None}
        diff=(results['selected'][label]-results['full_asm'][label]).double()
        norm=torch.linalg.vector_norm(results['full_asm'][label].double()).item()
        item['selected_vs_full_asm']={'mse':diff.square().mean().item(),'relative_intensity_error':torch.linalg.vector_norm(diff).item()/norm if norm else None}
        quality['screens'][label]=item
    quality.update(full_asm=quality['screens']['Z1']['full_asm'],shifted=quality['screens']['Z1']['selected'],shifted_vs_full_asm=quality['screens']['Z1']['selected_vs_full_asm'])
    (output/'quality_metrics.json').write_text(json.dumps(quality,indent=2,allow_nan=False))
    save_comparison(output,args,targets,results['full_asm'],results['selected'])
    print(f'Saved: {output}',flush=True)
    return quality


def main(argv=None):
    return run(parse_args(argv))


if __name__=='__main__':
    main()
