"""Final MTG4 figures and full-FFT mask audit; never runs optimization."""
import argparse,csv,hashlib,json,re,shutil,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.study_figures import plt
from optics.shifted_asm import shifted_asm_frequency_grid,shifted_asm_bandlimit_mask
from optics.tile_support import support_radius

SITE='https://shifted-asm-mask-explorer-1119.reedylatte32.chatgpt.site/'
LINKS=dict(research_note='https://docs.google.com/document/d/132bKlEZ4NDQp3y6OUVSls82ZHnFdzRUGVGHb6dOa2Ck/edit',
    historical_patch='https://drive.google.com/drive/folders/1BHtEzp17BjgXL4k_hDmq3A8ZZhgvKNf-',
    performance_t512='https://drive.google.com/drive/folders/1qM2AFgTRZU8l0HAb4D_AnPGr8H4fbaH8',
    performance_slide6='https://docs.google.com/presentation/d/1xTKovZfzJx46GxTq0UgbBicpGL8kNz-rnR0Zusdjq4g/edit',
    zero_skip='https://drive.google.com/drive/folders/1jWAVEWYyybBHF9p3So7HC3aimDMonBVp',mask_site=SITE)


def read(p):return json.loads(p.read_text())
def save(p,obj):p.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def csvsave(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def figure(fig,path):
    for text in fig.findobj(plt.matplotlib.text.Text):text.set_color('#000000')
    for ext in ['png','svg','pdf']:fig.savefig(path.with_suffix('.'+ext),dpi=200,facecolor='white')
    plt.close(fig)


def black_text_crop(image,rect):
    box=tuple(round(v) for v in (rect['x'],rect['y'],rect['x']+rect['width'],rect['y']+rect['height']))
    arr=np.array(image.crop(box).convert('RGB'))
    if rect.get('id')=='detail-canvas':arr=arr[:-9]
    # Only neutral gray lettering/axis strokes change; mask colors are retained.
    neutral=arr.max(-1).astype(int)-arr.min(-1).astype(int)<9
    arr[neutral & (arr.mean(-1)<220)]=0
    return arr


def masks(dest):
    folder=dest/'masks';rows=[];summaries=[]
    for n,t in [(512,64),(4096,512)]:
        for z in [3,5]:
            key=f'site_N{n}_T{t}_z{z}'
            stage='Zh' if z==3 else 'Z1'
            planes='振幅面→位相面' if z==3 else '位相面→再生面'
            captures=read(folder/(key+'_geometry.json'));tiles={}
            for capture in captures[:2]:
                geo=capture['geometry'];image=Image.open(folder/(key+'_'+capture['kind']+'.jpg'))
                edge=geo['gridRect']['x'];right=min(image.width,edge+geo['gridRect']['width'])
                for r in geo['canvases']:
                    if r['id'] or r['x']<edge-.1 or r['x']+r['width']>right+.1:continue
                    ids=tuple(map(int,re.search(r'入力タイル\((\d+),(\d+)\)',r['label']).groups()))
                    tiles[ids]=black_text_crop(image,r)
            assert len(tiles)==64,(key,len(tiles))
            settings={v['id']:v for v in captures[0]['geometry']['controls']}
            assert settings['n']['value']==str(n) and settings['tile']['value']==str(t)
            assert settings['z']['value']==str(z) and settings['mask']['value']=='soft' and settings['delta']['value']=='16'
            assert settings['nyquist']['checked']
            m=2*t;fx,fy=shifted_asm_frequency_grid(m,1e-5,dtype=torch.float32)
            prop=SimpleNamespace(pitch=1e-5,wavelength=633e-9,z=z/100,fft_size=m,
                                 mask_delta_pixels=16.,mask_type='soft',bandlimit=True)
            radius=support_radius(prop);zero=0;certified=0
            for r in range(8):
                for c in range(8):
                    mask=shifted_asm_bandlimit_mask(fx,fy,wavelength=633e-9,z=z/100,pitch=1e-5,
                        shift_x=(3-r)*t*1e-5,shift_y=(3-c)*t*1e-5,mask_type='soft',
                        mask_delta_pixels=16,boundary_weight=.5,nyquist_average=True)
                    nz=int(torch.count_nonzero(mask));iszero=nz==0
                    bound_zero=abs(3-r)*t>radius or abs(3-c)*t>radius
                    assert not bound_zero or iszero
                    zero+=iszero;certified+=bound_zero
                    rows.append(dict(n=n,t=t,z_cm=z,input_row=r,input_col=c,output_row=3,output_col=3,
                        output_top=3*t,output_left=3*t,fft_side=m,fft_points=m*m,
                        nonzero_bins=nz,all_zero=iszero,guaranteed_skip_bound=bound_zero,
                        maximum_weight=float(mask.max()),dtype='float32'))
                    if (r,c) in [(3,2),(7,7)]:np.save(folder/f'full_grid_N{n}_T{t}_z{z}_input{r}_{c}.npy',mask.numpy())
                    del mask
            summary=dict(n=n,t=t,z_cm=z,stage=stage,planes=planes,output_tile=[3,3],output_top_left=[3*t,3*t],
                output_center=[3.5*t,3.5*t],nonzero_tiles=64-zero,all_zero_tiles=zero,
                certified_by_bound=certified,support_radius_pixels=radius,fft_grid=[m,m],
                count_rule='every FFT bin exactly equal0, no tolerance; CPU float32 production mask; no counting from browser samples',
                site=SITE,display_rule='site FFT-grid display samples at most128 per axis; detail at most256; counts use full grid')
            summaries.append(summary)
            fig,axs=plt.subplots(8,8,figsize=(12,13))
            for (r,c),im in tiles.items():
                axs[r,c].imshow(im);axs[r,c].axis('off');axs[r,c].set_title(f'入力 ({r},{c})',fontsize=9,pad=2)
                if (r,c)==(3,3):
                    for spine in axs[r,c].spines.values():spine.set_visible(True);spine.set_color('black')
            fig.suptitle(f'実マスク一覧：N={n:,}、T={t}、{stage}={z} cm',fontsize=18,y=.98)
            fig.text(.5,.943,f'出力タイル (3,3)：左上 ({3*t:,},{3*t:,}) px、中心 ({3.5*t:,.0f},{3.5*t:,.0f}) px',ha='center',fontsize=12)
            fig.text(.5,.916,planes+'：波長633 nm・ピッチ10 µm・padding2・soft半幅16ピッチ単位・Nyquist端点平均あり',ha='center',fontsize=11)
            cax=fig.add_axes([.34,.08,.32,.012])
            plt.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0,1),cmap='viridis'),cax=cax,orientation='horizontal',ticks=[0,.5,1],label='振幅重み（紫0：通さない、黄1：通す）')
            fig.text(.5,.017,f'全FFT格子で検証：非0 {64-zero}/64枚、全0 {zero}/64枚。サイトの実描画を配置し直した図。',ha='center',fontsize=10)
            fig.subplots_adjust(left=.025,right=.975,bottom=.14,top=.89,hspace=.3,wspace=.12)
            figure(fig,folder/f'masks_N{n}_T{t}_z{z}_all_inputs')
            fig,axs=plt.subplots(1,2,figsize=(11,6.2))
            for ax,kind,label in zip(axs,['detail','right'],['非0：入力 (3,2)','全0：入力 (7,7)']):
                capture=next(v for v in captures if v['kind']==kind)
                rect=next(v for v in capture['geometry']['canvases'] if v['id']=='detail-canvas')
                image=Image.open(folder/(key+'_'+kind+'.jpg'))
                ax.imshow(black_text_crop(image,rect));ax.axis('off');ax.set_title(label,fontsize=15)
            fig.suptitle(f'実マスク拡大：N={n:,}、T={t}、{stage}={z} cm、出力 (3,3)',fontsize=17)
            fig.text(.5,.04,'縦：行方向、横：列方向のFFT周波数番号。色は振幅重み0〜1（前図と共通）。',ha='center',fontsize=11)
            fig.subplots_adjust(left=.025,right=.975,bottom=.12,top=.85,wspace=.08)
            figure(fig,folder/f'masks_N{n}_T{t}_z{z}_details')
            print('MASK',summary,flush=True)
    csvsave(folder/'all_fft_grid_mask_counts.csv',rows);save(folder/'full_grid_validation.json',summaries)


def performance_rows(results,source):
    rows=[];stages=[]
    for result in results:
        if result['method'] not in ['asm_gpu','shifted_gpu']:continue
        cfg=result['config'];n,t=cfg['size'],cfg['tile']
        assert cfg['wavefronts']==30 and cfg['zh']==.03 and cfg['z1']==.05
        assert cfg['skip_zero'] and cfg['nyquist_average'] and cfg['mask_delta_pixels']==16
        assert result['common_gpu_logical_bytes']==9*n*n*4
        iters=result['iterations'];assert len(iters)==3
        assert all(all(x%t==0 for x in it['origin']) for it in iters)
        chosen=sorted(iters,key=lambda r:r['total_ms'])[1];ss=chosen['stages']
        peak=max(it['peak_allocated_bytes'] for it in iters)
        reserved=max(it['peak_reserved_bytes'] for it in iters)
        row=dict(source=source,n=n,t=t,method=result['method'],presentation='通常ASM / 通常ASM' if result['method']=='asm_gpu' else '全面タイル / A方式',
            forward_s=ss['forward']['wall_ms']/1000,backward_s=ss['recompute_backward']['wall_ms']/1000,
            adam_s=(ss['moments']['wall_ms']+ss['parameters']['wall_ms'])/1000,
            total_s=chosen['total_ms']/1000,min_s=min(r['total_ms'] for r in iters)/1000,max_s=max(r['total_ms'] for r in iters)/1000,
            representative_iteration=chosen['iteration'],origin=str(chosen['origin']),common_mib=9*n*n*4/2**20,
            other_mib=(peak-9*n*n*4)/2**20,peak_mib=peak/2**20,reserved_mib=reserved/2**20,
            random_region=result.get('execution_layout',{}).get('random_generation_region',cfg.get('region')),
            measured_updates=3,warmup_updates=1,fft_workspace_bytes=str(result['fft_workspace_bytes']))
        assert abs(row['total_s']-sum(row[k] for k in ['forward_s','backward_s','adam_s']))<1e-8
        rows.append(row)
        for it in iters:
            for stage,values in it['stages'].items():stages.append(dict(source=source,n=n,t=t,method=result['method'],iteration=it['iteration'],origin=str(it['origin']),stage=stage,**{k:v for k,v in values.items() if k!='cpu'}))
    return sorted(rows,key=lambda r:(r['n'],r['method'])),stages


def performance_figure(dest,rows,t,source_label,*,language='ja',gpu='RTX 3070 Ti'):
    english=language=='en'
    if language not in ('ja','en'):raise ValueError('Use ja or en')
    fig,(ax,mem)=plt.subplots(1,2,figsize=(14,6.4))
    colors=['#286E95','#55A79A','#D4A15F'];indices=np.arange(3)*2.4
    stage_labels=['Forward','Recompute / backward','Adam'] if english else ['順伝播','再計算・逆伝播','Adam']
    common_label='Common state (9 arrays)' if english else '共通9枚'
    other_label='Other allocations' if english else 'その他'
    for j,method in enumerate(['asm_gpu','shifted_gpu']):
        values=sorted([r for r in rows if r['method']==method],key=lambda r:r['n']);assert len(values)==3
        xs=indices+(j-.5)*.78;bottom=np.zeros(3)
        for field,color,label in zip(['forward_s','backward_s','adam_s'],colors,stage_labels):
            heights=np.array([r[field] for r in values]);ax.bar(xs,heights,.64,bottom=bottom,color=color,edgecolor='black',lw=.3,label=label if j==0 else None);bottom+=heights
        ax.errorbar(xs,bottom,yerr=np.array([[r['total_s']-r['min_s'] for r in values],[r['max_s']-r['total_s'] for r in values]]),fmt='none',ecolor='black',capsize=3,lw=1)
        for x,r in zip(xs,values):ax.annotate(f"{r['total_s']:#.3g}".rstrip('.'),(x,r['max_s']),xytext=(0,5),textcoords='offset points',ha='center',fontsize=11)
        common=np.array([r['common_mib'] for r in values]);other=np.array([r['other_mib'] for r in values])
        mem.bar(xs,common,.64,color='#CC4C4C',edgecolor='black',lw=.3,label=common_label if j==0 else None)
        mem.bar(xs,other,.64,bottom=common,color='#4D9970',edgecolor='black',lw=.3,label=other_label if j==0 else None)
        for x,r in zip(xs,values):mem.annotate(f"{r['peak_mib']:,.2f}".rstrip('0').rstrip('.'),(x,r['peak_mib']),xytext=(0,5),textcoords='offset points',ha='center',fontsize=11)
    for axis in [ax,mem]:
        axis.set_xticks(indices,[f"N={n:,}" for n in sorted(set(r['n'] for r in rows))]);axis.set_ylim(bottom=0);axis.margins(y=.18)
        axis.yaxis.grid(color='#dddddd',lw=.6);axis.set_axisbelow(True)
        axis.legend(loc='upper left',frameon=False,fontsize=11)
        for x in indices:
            axis.text(x-.39,-.075,'ASM',transform=axis.get_xaxis_transform(),ha='center',fontsize=10)
            axis.text(x+.39,-.075,'Shifted / A' if english else 'Shifted/A',transform=axis.get_xaxis_transform(),ha='center',fontsize=10)
        axis.tick_params(axis='x',pad=31)
    ax.set_title('Time per update' if english else '1更新あたりの計算時間');ax.set_ylabel('Time (s)' if english else '時間（秒）')
    mem.set_title('Peak GPU memory' if english else 'ピークGPUメモリ');mem.set_ylabel('Memory (MiB)' if english else 'メモリ（MiB）')
    fig.suptitle(f'Incoherent illumination | GPU-resident | T = {t}' if english else f'インコヒーレント光・GPU保持：T={t}固定',fontsize=19,y=.98)
    subtitle = (f'30 wavefronts/update | Zh = 3 cm | Z1 = 5 cm | {gpu} | Same aligned output patch for both methods'
                if english else f'30波面／更新、Zh=3 cm、Z1=5 cm、{gpu}。通常ASMも同じ格子整列パッチで損失を計算。')
    fig.text(.5,.91,subtitle,ha='center',fontsize=11)
    fig.text(.5,.055,'Time: median-total update; error bars: min-max of 3 updates. Memory: maximum allocated over 3 updates.' if english else '時間：総時間が中央値の実更新を積み上げ、誤差線は3更新の最小〜最大。メモリ：3更新中の最大allocated。',ha='center',fontsize=10)
    fig.text(.5,.02,source_label+('  Common state: 9 N² float32 arrays; 1 MiB = 2^20 bytes.' if english else '　共通状態=N² float32×9、1 MiB=2^20 bytes。'),ha='center',fontsize=10)
    fig.subplots_adjust(left=.075,right=.98,top=.82,bottom=.23,wspace=.23)
    if english:
        import re
        assert not any(re.search(r'[\u3040-\u30ff\u3400-\u9fff]',x.get_text()) for x in fig.findobj(plt.matplotlib.text.Text))
    figure(fig,dest/f"performance_T{t}_time_memory{'_en' if english else ''}")


def performance_only(run_dir):
    results = [case for case in read(run_dir/'comparison.json')
               if case['method'] in ('asm_gpu', 'shifted_gpu')]
    if any(case.get('status') != 'completed' for case in results):
        raise ValueError('Performance plots require completed GPU measurements')
    sizes = {case['config']['size'] for case in results}
    tiles = {case['config']['tile'] for case in results}
    pairs = {(case['config']['size'], case['method']) for case in results}
    if len(sizes) != 3 or len(tiles) != 1 or len(results) != 6 or len(pairs) != 6:
        raise ValueError('Use one T and three N values, each with both GPU methods')
    t = tiles.pop()
    if any(case['metadata']['warmups'] != 1 or any(row['origin'] is None for row in case['iterations'])
           for case in results):
        raise ValueError('Use one warmup and aligned patch observations')
    gpus = {case['metadata']['gpu'] for case in results}
    if len(gpus) != 1:
        raise ValueError('Use one GPU model for all measurements')
    for n in sizes:
        origins = [[row['origin'] for row in case['iterations']]
                   for case in results if case['config']['size'] == n]
        if origins[0] != origins[1]:
            raise ValueError(f'GPU methods must use the same patch sequence for N={n}')
    rows, stages = performance_rows(results, run_dir.name)
    if all(row['random_region'] == (row['n'] if row['method'] == 'asm_gpu' else t) for row in rows):
        label = '学習波面の生成単位：通常ASMはN×N、shifted ASMはT×T。'
    else:
        label = '学習波面の生成単位は集計CSVに記録。'
    output = run_dir/'performance_figures'
    output.mkdir()
    performance_figure(output, rows, t, label, gpu=gpus.pop())
    csvsave(output/'performance_summary.csv', rows)
    csvsave(output/'performance_stages.csv', stages)
    print(f'Saved performance figures: {output}')


def reports(dest):
    figures=dest/'figures';figures.mkdir(exist_ok=True)
    new=read(dest/'performance_t64/comparison.json')
    old=read(dest/'sources/performance_t512/results.json')['incoherent']
    newrows,ns=performance_rows(new,'新規：2026-11-25');oldrows,os=performance_rows(old,'既存：2026-11-19')
    for rows,t,label in [(newrows,64,'新規計測：2026-11-25。N=128のみ乱数生成領域R=128、他はR=256。'),(oldrows,512,'既存結果の再作図：2026-11-19。乱数生成領域R=256。')]:
        performance_figure(figures,rows,t,label)
    csvsave(dest/'performance_summary.csv',newrows+oldrows);csvsave(dest/'performance_stages.csv',ns+os)
    # Old zero-skip experiment only: no new ON/OFF measurement.
    with (dest/'sources/zero_skip/summary.csv').open() as f:skip=next(r for r in csv.DictReader(f) if r['storage']=='shifted_gpu')
    assert float(skip['largest_state_error'])==0 and skip['loss_on']==skip['loss_off']
    fig,axs=plt.subplots(1,2,figsize=(11.5,5.9))
    for ax,vals,title,ylabel in [(axs[0],[float(skip['skip_off_s']),float(skip['skip_on_s'])],'1更新の計算時間','時間（秒）'),
                                 (axs[1],[int(skip['skip_off_pair_calls']),int(skip['skip_on_pair_calls'])],'伝播・随伴の呼び出し回数','呼び出し回数')]:
        bars=ax.bar([0,1],vals,color=['#D4A15F','#4D9970'],width=.55)
        ax.set_xticks([0,1],['省略なし','全0を省略']);ax.set_title(title);ax.set_ylabel(ylabel);ax.set_ylim(0,max(vals)*1.2)
        ax.bar_label(bars,labels=[f'{v:,.3f}' if ylabel.startswith('時間') else f'{int(v):,}' for v in vals],padding=5,color='black',fontsize=12)
        ax.yaxis.grid(color='#dddddd',lw=.6);ax.set_axisbelow(True)
    fig.suptitle(f"全0伝達関数の省略：時間 {float(skip['speedup']):.1f}倍の高速化（既存結果）",fontsize=17)
    fig.text(.5,.90,'N=4096、T=512、30波面、Zh=3 cm、Z1=5 cm、GPU保持、手動微分。',ha='center',fontsize=11)
    fig.text(.5,.08,'2026-11-20の単発測定：最適化ウォームアップ0、H0・FFT計画は準備済み。統計的な誤差線なし。',ha='center',fontsize=10)
    fig.text(.5,.035,'同じパッチ・波面・初期状態：損失が完全一致、更新後の共通9配列も最大絶対差0。',ha='center',fontsize=11)
    fig.subplots_adjust(left=.09,right=.98,bottom=.2,top=.8,wspace=.3)
    figure(fig,figures/'zero_skip_effect_existing_GPU');csvsave(dest/'zero_skip_gpu_summary.csv',[skip])
    # Fresh final patch reconstructions and learned holograms.
    runs={m:read(dest/f'patch_training/{m}/result.json') for m in ['A','C']}
    target=np.load(dest/'patch_training/A/target.npy')
    arrays={m:{k:np.load(dest/f'patch_training/{m}/{k}.npy') for k in ['intensity','amplitude','phase','absolute_error']} for m in runs}
    for m,q in arrays.items():
        assert runs[m]['updates']==10000 and np.isfinite(q['intensity']).all()
        np.testing.assert_allclose(q['absolute_error'],abs(q['intensity']-target),rtol=0,atol=1e-7)
        assert abs(float(np.mean((q['intensity'].astype(float)-target)**2))-runs[m]['eval_mse'])<1e-8
    fig,axs=plt.subplots(1,3,figsize=(12,4.8))
    for ax,label,image in zip(axs,['Target','A方式（格子整列）','C方式（画面外を含む任意位置）'],[target,arrays['A']['intensity'],arrays['C']['intensity']]):
        im=ax.imshow(image,cmap='gray',vmin=0,vmax=1);ax.set_title(label,fontsize=13);ax.axis('off')
    cax=fig.add_axes([.925,.19,.013,.60]);fig.colorbar(im,cax=cax,label='再生強度')
    fig.suptitle('通常ASMによる全面再生：学習率0.05→0のcosine減衰',fontsize=17,y=.98)
    fig.text(.5,.04,'N=256、T=64、各10,000更新。評価は両面全タイル・通常ASM/ASM・共通300波面seed44。再正規化なし。',ha='center',fontsize=10)
    fig.subplots_adjust(left=.025,right=.90,top=.83,bottom=.14,wspace=.08)
    figure(fig,figures/'patch_reconstruction_Target_A_C')
    fig,axs=plt.subplots(1,2,figsize=(9.5,4.9));vmax=float(max(q['absolute_error'].max() for q in arrays.values()))
    for ax,m in zip(axs,['A','C']):
        im=ax.imshow(arrays[m]['absolute_error'],cmap='magma',vmin=0,vmax=vmax);ax.set_title(f"{m}方式：MSE={runs[m]['eval_mse']:.6f}",fontsize=14);ax.axis('off')
    cax=fig.add_axes([.895,.19,.016,.58]);fig.colorbar(im,cax=cax,label='|再生強度−Target|')
    fig.suptitle('全面再生の絶対誤差（共通尺度）',fontsize=17)
    fig.text(.5,.035,'MSEは表示クリップ前の全面強度から計算。学習時のパッチ損失とは区別。',ha='center',fontsize=11)
    fig.subplots_adjust(left=.03,right=.855,top=.8,bottom=.14,wspace=.1)
    figure(fig,figures/'patch_absolute_errors_MSE')
    fig,axs=plt.subplots(2,2,figsize=(9,9.2))
    for col,m in enumerate(['A','C']):
        amp=axs[0,col].imshow(arrays[m]['amplitude'],cmap='gray',vmin=0,vmax=4)
        phase=axs[1,col].imshow(arrays[m]['phase']%(2*np.pi),cmap='twilight',vmin=0,vmax=2*np.pi)
        axs[0,col].set_title(f'{m}方式：振幅ホログラム');axs[1,col].set_title(f'{m}方式：位相ホログラム')
    for ax in axs.flat:ax.axis('off')
    ca=fig.add_axes([.91,.57,.015,.28]);fig.colorbar(amp,cax=ca,label='振幅（0黒〜4白）')
    cp=fig.add_axes([.91,.15,.015,.28]);bar=fig.colorbar(phase,cax=cp,label='位相（rad）');bar.set_ticks([0,np.pi,2*np.pi],labels=['0','π','2π'])
    fig.suptitle('最適化後の全面ホログラム',fontsize=19,y=.98)
    fig.text(.5,.035,'初期振幅1・random位相seed42、振幅0〜4、位相は既存の2π射影。各10,000更新。',ha='center',fontsize=10)
    fig.subplots_adjust(left=.04,right=.87,top=.91,bottom=.09,wspace=.10,hspace=.15)
    figure(fig,figures/'patch_optimized_holograms')
    csvsave(dest/'patch_final_metrics.csv',[runs[m] for m in ['A','C']])
    save(dest/'sources_and_conditions.json',dict(urls=LINKS,research_note_modified_utc='2026-11-24T11:06:08.018Z',
        meeting_date='2026-11-26',execution_date_jst='2026-11-25',new=['A/C fresh10000 full cosine','T64 performance','full FFT mask audit'],
        reused=['T512 incoherent GPU measurement2026-11-19','GPU zero-skip measurement2026-11-20'],
        names='Aligned grid is presentation A; random_partial is presentation C; historical internal names are not reused',
        mask_figures='site screenshots re-arranged, gray labels converted to black; mask colors unchanged; exact counts from separate full-grid CPU checks',
        no_slides_edited=True,scales=dict(reconstruction=[0,1],absolute_error=[0,vmax],amplitude=[0,4],phase=[0,2*np.pi]),
        performance_summary=newrows+oldrows,patch_metrics=runs,zero_skip_gpu=skip))
    print('REPORT_COMPLETE',json.dumps(runs),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--masks-only',action='store_true')
    mode.add_argument('--performance-only',action='store_true',
                      help='Render time/memory from comparison.json in the given run directory')
    args=p.parse_args()
    torch.set_num_threads(2);dest=args.output.resolve()/'deliverables'
    if args.performance_only:performance_only(args.output.resolve())
    elif args.masks_only:masks(dest)
    else:reports(dest)
