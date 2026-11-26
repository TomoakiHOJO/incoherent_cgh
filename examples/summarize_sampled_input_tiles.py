"""Assemble the four input-tile sampling experiments with common display limits."""
from __future__ import annotations

import csv
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.sampled_input_figures import configure_mac_sampling_font as configure_font

OUT = ROOT / "outputs/input_tile_sampling_20261102"
from optics.phase_utils import make_initial_phase


def grid(records,field_file,title,filename,metric_key):
    fig,axes=plt.subplots(2,2,figsize=(9,9),layout='constrained')
    for r,method in enumerate(('all','b')):
        for c,drop in enumerate((4,8)):
            folder=OUT/f'{method}_n{drop}'
            image=np.abs(np.load(folder/field_file))**2
            label='① 出力全16タイル' if method=='all' else '② 改良B'
            mse=records[(method,drop)][metric_key]
            im=axes[r,c].imshow(image,cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            axes[r,c].axis('off')
            axes[r,c].set_title(f'{label}／n={drop}（学習時{16-drop}/16入力）\nTarget MSE {mse:.5f}',fontsize=12)
    fig.suptitle(title+'\nrandom初期化・2000反復・soft δ=16・Nyquist平均ON',fontsize=14)
    fig.colorbar(im,ax=axes,shrink=.65,label='強度（4枚共通、表示範囲0〜1）')
    for suffix in ('png','pdf'):
        fig.savefig(OUT/f'{filename}.{suffix}',dpi=180,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)


def main(output_dir=OUT):
    global OUT
    OUT=Path(output_dir).resolve()
    configure_font()
    records={}
    corrections=[]
    for method in ('all','b'):
        for drop in (4,8):
            folder=OUT/f'{method}_n{drop}'
            records[(method,drop)]=json.loads((folder/'metrics.json').read_text())
            corrections.append(json.loads((folder/'run_config.json').read_text()).get('input_amplitude_compensation',False))
    assert len(set(corrections))==1
    corrected=corrections[0]
    correction_label='複素振幅に16/(16−n)補正（全16入力の再生時は倍率1）' if corrected else '振幅補正なし'
    for drop in (4,8):
        a,b=OUT/f'all_n{drop}',OUT/f'b_n{drop}'
        for filename in ('selected_input_tiles.npy','input_permutations.npy','patch_origins.npy'):
            np.testing.assert_array_equal(np.load(a/filename),np.load(b/filename))
    selections4=np.load(OUT/'all_n4/selected_input_tiles.npy')
    selections8=np.load(OUT/'all_n8/selected_input_tiles.npy')
    assert all(set(a).issubset(b) for a,b in zip(selections8,selections4))
    np.save(OUT/'common_initial_random_phase.npy',make_initial_phase(256,'cpu','random',seed=42).numpy())
    prefix='複素振幅の補正ありで学習 → ' if corrected else ''
    grid(records,'tiled_field_all16.npy',prefix+'Tiled shifted ASM：全16入力で再生（64画素ごとに接続）',
         'tiled_all16_comparison','tiled_target_mse')
    grid(records,'full_asm_field_all16.npy',prefix+'Full ASM：同じ学習済みSLMを全16入力で再生',
         'full_asm_all16_comparison','full_asm_target_mse')
    subset_title='参考：最後の12枚／8枚だけで再生し、複素振幅を16/12倍・16/8倍' if corrected else '参考：最後に選択した12枚／8枚だけで再生'
    grid(records,'tiled_field_last_subset.npy',subset_title,
         'tiled_last_subset_comparison','last_subset_tiled_target_mse')

    fig,axes=plt.subplots(2,4,figsize=(15,8),layout='constrained')
    for r,method in enumerate(('all','b')):
        for c,drop in enumerate((4,8)):
            folder=OUT/f'{method}_n{drop}';v=records[(method,drop)]
            for sub,filename,key,label in [(0,'full_asm_field_all16.npy','full_asm_target_mse','Full ASM'),
                                           (1,'tiled_field_all16.npy','tiled_target_mse','Tiled')]:
                ax=axes[r,2*c+sub];image=np.abs(np.load(folder/filename))**2
                ax.imshow(image,cmap='gray',vmin=0,vmax=1,interpolation='nearest');ax.axis('off')
                ax.set_title(f'{"①全出力" if method=="all" else "②改良B"} n={drop}／{label}\nMSE {v[key]:.5f}',fontsize=11)
    fig.suptitle('入力タイルを毎反復ランダム選択して最適化 → 全16入力で評価\nrandom初期化／2000反復／soft δ=16／Nyquist True\n'+correction_label,fontsize=13)
    fig.savefig(OUT/'full_and_tiled_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
    for (method,drop),metrics in records.items():
        with (OUT/f'{method}_n{drop}'/'full_evaluation_history.csv').open() as f:rows=list(csv.DictReader(f))
        for ax,key in zip(axes,('tiled_target_mse','full_asm_target_mse')):
            ax.plot([int(x['iteration']) for x in rows],[float(x[key]) for x in rows],
                    label=f'{"① 全出力" if method=="all" else "② 改良B"} n={drop}')
    for ax,title in zip(axes,('Tiled・全16入力 vs Target','Full ASM・全16入力 vs Target')):
        ax.set(title=title,xlabel='反復',ylabel='MSE');ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.savefig(OUT/'full_evaluation_histories.png',dpi=180,bbox_inches='tight');plt.close(fig)

    rows=[dict(method=method,n_drop=drop,input_kept=16-drop,**v) for (method,drop),v in records.items()]
    with (OUT/'comparison_metrics.csv').open('w') as f:
        keys=['method','n_drop','input_kept','tiled_target_mse','full_asm_target_mse',
              'tiled_full_intensity_mse','last_subset_tiled_target_mse','amplitude','elapsed_seconds']
        writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    (OUT/'summary.json').write_text(json.dumps(dict(cases=rows,
        validations=dict(shared_input_selection_sequences_between_methods=True,
                         shared_patch_sequences=True,n8_selections_subset_of_n4=True),
        display=dict(vmin=0,vmax=1,no_gain_fitting=True),
        inference='All 16 input tiles unless explicitly labeled last subset',
        amplitude_compensation=corrected,
        subset_image='field-rescaled to match training' if corrected else 'raw selected-input field'),ensure_ascii=False,indent=2))
    print((OUT/'comparison_metrics.csv').read_text())
    print(OUT/'tiled_all16_comparison.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,default=OUT)
    main(parser.parse_args().output_dir)
