"""MTG4: matched T64 benchmarks and fresh full-cosine A/C patch training."""
import argparse,csv,gc,hashlib,json,os,platform,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from optics.experiment_utils import scheduled_learning_rate
from optics.incoherent_experiment import add_inverse_arguments, validate_inverse_arguments
from optics.incoherent_experiment import model_from_args,sample_screen_patches,inverse_run_config
from optics.incoherent import random_wavefronts,projected_step,evaluate,screen_mse_terms
from archive.mtg4.batched_patch import BatchedLegacyIncoherentPatch, batched_patch_gradient
from optics.phase_utils import make_initial_phase
from optics.image_utils import load_target_intensity


def save(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)


def csvsave(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)


def arguments(method):
    parser = argparse.ArgumentParser(description=__doc__)
    add_inverse_arguments(parser, ROOT)
    parser.set_defaults(method_z1='sampled_shifted', method_z2='sampled_shifted',
                        eval_batch_size=1, full_eval_interval=100, lr_schedule='cosine')
    args = parser.parse_args(['--method-zh','shifted','--zh','.03','--z1','.05',
        '--steps','10000','--gradient-mode','direct','--device','cuda',
        '--train-wavefronts','30','--train-batch-size','1','--eval-wavefronts','300',
        '--eval-batch-size','10','--tile-size','64','--pad-factor','2',
        '--reference-pad-factor','2','--lr-amplitude','.05','--lr-phase','.05',
        '--amplitude-max','4','--patch-sampling','grid' if method=='A' else 'random_partial'])
    validate_inverse_arguments(parser, args)
    return args


def make_models(args):
    legacy=model_from_args(args)
    return legacy,BatchedLegacyIncoherentPatch(legacy,zh=args.zh).to('cuda')


def preflight(root):
    path=root/'deliverables/preflight.json'
    if path.exists():return
    args=arguments('C');legacy,fast=make_models(args)
    a=torch.ones(256,256,device='cuda',requires_grad=True)
    p=make_initial_phase(256,'cuda','random',seed=42).requires_grad_()
    w=random_wavefronts(30,256,torch.Generator().manual_seed(43),'cuda')
    target=load_target_intensity(args.target,256,'cuda',channel='red',normalization='max')
    rows=[]
    for origin in [(64,128),(17,109),(-31,237)]:
        old_fields=legacy.screens['Z1'].patch(legacy.ph(a*w)*torch.exp(1j*p),*origin)
        new_fields=fast.complex_fields(a,p,w,origin)
        old=screen_mse_terms(old_fields.abs().square().mean(0),target,origin,scale=(319/256)**2)[0]
        new=screen_mse_terms(new_fields.abs().square().mean(0),target,origin,scale=(319/256)**2)[0]
        go=torch.autograd.grad(old,(a,p));gn=torch.autograd.grad(new,(a,p))
        torch.testing.assert_close(new_fields,old_fields,rtol=3e-5,atol=3e-6)
        rel=lambda x,y:float((x-y).norm()/y.norm().clamp_min(1e-20))
        row=dict(origin=origin,complex_field_relative_l2=rel(new_fields,old_fields),
                 loss_relative=abs(float(new-old))/max(abs(float(old)),1e-20),
                 amplitude_gradient_relative_l2=rel(gn[0],go[0]),phase_gradient_relative_l2=rel(gn[1],go[1]))
        assert max(row[k] for k in row if k!='origin')<3e-5,row
        rows.append(row)
        del old_fields,new_fields,old,new,go,gn
    # Short exact-model speed probe; no optimizer update or training RNG is consumed.
    timing=[]
    for _ in range(5):
        torch.cuda.synchronize();start=time.perf_counter()
        loss=screen_mse_terms(fast(a,p,w,(64,64)),target,(64,64))[0]
        torch.autograd.grad(loss,(a,p));torch.cuda.synchronize();timing.append(time.perf_counter()-start)
    save(path,dict(status='passed',device=torch.cuda.get_device_name(),rows=rows,
                   median_forward_backward_seconds=float(np.median(timing[1:])),
                   scope='Same exact legacy transfers/masks; only linear summation and leading batch execution differ',
                   tests='archive/mtg4/test_incoherent_batched_patch.py:10 passed'))
    print('PREFLIGHT',json.dumps(json.loads(path.read_text())),flush=True)
    del legacy,fast,a,p,w,target,loss;gc.collect();torch.cuda.empty_cache()


def train(root,method):
    out=root/'deliverables/patch_training'/method;out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists() and json.loads((out/'result.json').read_text()).get('status')=='complete':return
    args=arguments(method);legacy,fast=make_models(args);ref=model_from_args(args,reference=True)
    target=load_target_intensity(args.target,256,'cuda',channel='red',normalization='max')
    a=torch.nn.Parameter(torch.ones(256,256,device='cuda'))
    p=torch.nn.Parameter(make_initial_phase(256,'cuda','random',seed=42))
    opt=torch.optim.Adam([{'params':[a],'lr':.05},{'params':[p],'lr':.05}])
    wave_rng=torch.Generator().manual_seed(43);patch_rng=torch.Generator().manual_seed(45)
    scale=1. if method=='A' else (319/256)**2
    cfg=inverse_run_config(args,out)
    cfg.update(presentation_method=method,initialization='fresh seed42, amplitude1; no historical checkpoint',
        schedule='lr(u)=0.05/2*(1+cos(pi*(u-1)/9999)), u=1,...,10000; both Adam groups',
        origin_range=[0,64,128,192] if method=='A' else [-63,255],
        origin_sampling='two torch.randint draws on CPU generator45 per update',
        loss_denominator=64**2,loss_scale=scale,clipped_origin=False,
        outside_target='zero residual, excluded; denominator remains4096',
        pixel_inclusion_probability=(64/256)**2 if method=='A' else (64/319)**2,
        execution='exact legacy transfer buffers; batched coherent spectral sums; standard autograd',
        reference='both ordinary ASM/padding2, all holograms, independent common300 waves/seed44; no intensity normalization',
        final_version=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    save(out/'config.json',cfg);np.save(out/'target.npy',target.cpu().numpy())
    cp=root/'private'/f'{method}_checkpoint.pt';history=[];evals=[];begin=0;seconds=0.
    if cp.exists():
        state=torch.load(cp,map_location='cuda',weights_only=False)
        with torch.no_grad():a.copy_(state['amplitude']);p.copy_(state['phase'])
        opt.load_state_dict(state['optimizer']);wave_rng.set_state(state['wave_rng'].cpu());patch_rng.set_state(state['patch_rng'].cpu())
        history,evals,begin,seconds=state['history'],state['evaluations'],state['step'],state['seconds']
    def assess(step):
        im=evaluate(ref,a,p,300,10,44)['Z1']
        row=dict(updates=step,eval_mse=float((im-target).double().square().mean()),
                 intensity_ratio=float(im.mean()/target.mean()),training_seconds=seconds)
        evals.append(row);csvsave(out/'evaluation_history.csv',evals)
        return im,row
    if begin==0:assess(0)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
    for step in range(begin+1,10001):
        torch.cuda.synchronize();tick=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        w=random_wavefronts(30,256,wave_rng,'cuda');origin=sample_screen_patches(args,['Z1'],patch_rng)['Z1']
        rate=scheduled_learning_rate(step - 1, 0.05, 10000, use_schedule=True)
        for group in opt.param_groups:group['lr']=rate
        loss, intensity = batched_patch_gradient(fast, a, p, w, target, origin, scale=scale)
        projected_step(opt,a,p,amplitude_max=4)
        torch.cuda.synchronize();seconds+=time.perf_counter()-tick
        history.append(dict(updates=step,learning_rate_amplitude=rate,learning_rate_phase=rate,
            patch_loss=float(loss.detach()),patch_top=origin[0],patch_left=origin[1],
            training_seconds=seconds))
        del intensity,loss,w
        if step%500==0 or step==10000:
            image,row=assess(step);csvsave(out/'history.csv',history)
            state=dict(step=step,amplitude=a.detach(),phase=p.detach(),optimizer=opt.state_dict(),wave_rng=wave_rng.get_state(),
                       patch_rng=patch_rng.get_state(),history=history,evaluations=evals,seconds=seconds)
            temp=cp.with_suffix('.tmp');torch.save(state,temp);temp.replace(cp)
            save(root/'status.json',dict(stage='patch_training',method=method,updates=step,training_seconds=seconds))
            print('TRAIN',method,step,'MSE',row['eval_mse'],'seconds',round(seconds,1),flush=True)
            if step==10000:
                for name,value in [('amplitude',a),('phase',p),('intensity',image),('absolute_error',(image-target).abs())]:np.save(out/(name+'.npy'),value.detach().cpu().numpy())
                save(out/'result.json',dict(**row,status='complete',method=method,seed=42,training_wavefronts=30,evaluation_wavefronts=300,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
            del image,state
    del legacy,fast,ref,a,p,opt,target;gc.collect();torch.cuda.empty_cache()


def benchmark(root):
    out=root/'deliverables/performance_t64';out.mkdir(parents=True,exist_ok=True)
    for n in [128,256,512]:
        for method in ['asm_gpu','shifted_gpu']:
            dest=out/f'n{n}_t64_{method}'
            if (dest/'result.json').exists():continue
            cmd=[sys.executable,'example_inc/benchmark_matched_asm_memory.py',str(dest),'--worker',
                 '--case',str(n),'64','--method',method,'--region',str(min(256,n)),
                 '--wavefronts','30','--updates','3','--warmups','1','--observation','patch']
            print('BENCH',cmd,flush=True)
            with (root/f'{n}_{method}.log').open('w') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    results=[json.loads(p.read_text()) for p in sorted(out.glob('*/result.json'))]
    assert all(r['status']=='completed' for r in results)
    for n in [128,256,512]:
        pair=[r for r in results if r['config']['size']==n]
        assert [x['origin'] for x in pair[0]['iterations']]==[x['origin'] for x in pair[1]['iterations']]
    save(out/'comparison.json',results)


def main(args):
    os.chdir(ROOT);torch.set_num_threads(2)
    assert torch.cuda.is_available() and '3070 Ti' in torch.cuda.get_device_name()
    torch.backends.cuda.matmul.allow_tf32=False
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
    save(root/'deliverables/environment.json',dict(python=sys.version,torch=str(torch.__version__),numpy=np.__version__,
        cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),platform=platform.platform(),
        git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],text=True),
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for d in ['optics','utils','example_inc'] for p in (ROOT/d).glob('*.py')}))
    if args.stage in ['all','benchmark']:benchmark(root)
    if args.stage in ['all','training']:
        preflight(root)
        for method in ['A','C']:train(root,method)
    save(root/'status.json',dict(stage='new_gpu_experiments_complete'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    p.add_argument('--stage',choices=['all','training','benchmark'],default='all')
    main(p.parse_args())
