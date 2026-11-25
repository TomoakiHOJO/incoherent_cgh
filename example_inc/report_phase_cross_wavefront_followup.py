"""Append the 50+50-wavefront comparison to the phase residual-product study."""
import argparse
import copy
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from example_inc.summarize_hologram_sampling_study import Report, plt
from example_inc.compare_two_plane_subsampling_study import save_json, write_csv


def read(path):
    return json.loads(path.read_text())


def load_case(path):
    result = read(path / 'result.json')
    with (path / 'history.csv').open() as f:
        history = list(csv.DictReader(f))
    return dict(path=path, result=result, history=history)


def validate(root, followup, cases):
    original = read(root / 'config.json')
    current = read(followup / 'config.json')
    for key in ('n', 't', 'seed', 'seeds', 'wavelength_nm', 'pitch_um', 'zh_mm',
                'z1_mm', 'pad_factor', 'transfer_phase_dtype', 'field_dtype',
                'frequency_mask', 'amplitude_bounds', 'optimizer', 'learning_rate',
                'evaluation_wavefronts', 'target_source_sha256'):
        assert original[key] == current[key], key
    assert current['cross_groups'] == [50, 50]
    assert current['training_wavefronts'] == 100
    target = np.load(root / 'target.npy')
    np.testing.assert_array_equal(target, np.load(followup / 'target.npy'))
    checks = []
    for k in (8, 4):
        q = cases[k]['new']['result']
        old = cases[k]['old']['result']
        assert q['status'] == 'complete' and q['updates'] == 32000 // k
        assert q['cross_groups'] == [50, 50]
        assert q['wavefronts_generated'] == q['updates'] * 100
        assert q['mask_appearances'] == old['mask_appearances']
        assert q['update_tile_appearances'] == old['update_tile_appearances']
        assert q['mask_overlap_total'] == old['mask_overlap_total']
        assert q['wavefront_tile_uses'] == [50 * v for v in q['mask_appearances']]
        counts = q['counts']['training']
        for stage in ('forward', 'adjoint'):
            assert counts['zh_' + stage] == q['updates'] * 100
            assert counts['z1_' + stage] == q['updates'] * 100 * k
        arrays = {name: np.load(cases[k]['new']['path'] / (name + '.npy'))
                  for name in ('amplitude', 'phase', 'intensity', 'difference')}
        assert all(v.shape == (256, 256) and np.isfinite(v).all() for v in arrays.values())
        assert arrays['amplitude'].min() >= 0 and arrays['amplitude'].max() <= 4
        np.testing.assert_allclose(arrays['difference'], arrays['intensity']-target, atol=1e-7)
        assert abs(float(np.mean((arrays['intensity']-target)**2))-q['eval_mse']) < 1e-7
        assert abs(float(arrays['intensity'].mean()/target.mean())-q['intensity_ratio']) < 2e-6
        assert len(cases[k]['new']['history']) == q['updates']//50 + 1
        checks.append(dict(k=k, updates=q['updates'], same_mask_stream=True,
                           wavefronts=q['wavefronts_generated'], training_counts=counts,
                           saved_arrays_and_reported_metrics_match=True))
    save_json(followup / 'validation.json', checks)


def main(root):
    followup = root / 'experiment3_pair_cross/wavefronts50_study'
    cases = {k: dict(
        legacy=load_case(root / f'experiment1_legacy/seed42/k{k}'),
        old=load_case(root / f'experiment3_pair_cross/seed42/k{k}'),
        new=load_case(followup / f'experiment3_pair_cross/seed42/k{k}')) for k in (8, 4)}
    validate(root, followup, cases)
    comparison = []
    for k in (8, 4):
        for label in ('legacy', 'old', 'new'):
            q = cases[k][label]['result']
            comparison.append(dict(k=k, condition=label, updates=q['updates'],
                waves_per_branch=50 if label == 'new' else 15 if label == 'old' else None,
                total_training_waves=100 if label == 'new' else 30,
                eval_mse=q['eval_mse'], intensity_ratio=q['intensity_ratio'],
                training_seconds=q.get('training_seconds'),
                peak_training_allocated_mib=q.get('peak_training_allocated_mib')))
    write_csv(followup / 'comparison.csv', comparison)
    save_json(followup / 'comparison.json', comparison)
    report = Report(followup, 'phase_loss_wave50')
    base = read(root / 'experiment3_pair_cross/slide_manifest.json')
    if len(base['slides']) != 20:
        # Allow rerendering this report without appending the supplement twice.
        base = read(followup / 'original_slide_manifest.json')
    else:
        save_json(followup / 'original_slide_manifest.json', base)
    for p in Path(base['assets']).glob('*.png'):
        shutil.copyfile(p, report.assets / p.name)

    s = report.slide('追加実験：各枝50波面での学習',
        '独立なI1・I2を各50波面で計算。合計30波面から100波面へ増やし、更新回数は固定。')
    rows = [['k', '指標', '③ 15+15波面', '③ 50+50波面', '変化']]
    for field, label in [('eval_mse', '再生MSE'), ('intensity_ratio', '平均強度比')]:
        for k in (8, 4):
            a = cases[k]['old']['result'][field]; b = cases[k]['new']['result'][field]
            rows.append([k, label, f'{a:.6f}', f'{b:.6f}',
                         f'{(b/a-1)*100:+.1f}%' if field == 'eval_mse' else f'{b-a:+.4f}'])
    report.table(s, rows, 64, 220, [90, 150, 304, 304, 304], 65, 24)
    report.text(s, 'k=8：4,000更新、k=4：8,000更新。seed42、同一マスク列、通常ASM / ASM、評価300波面。',
                64, 605, 1152, 60, 22)
    s = report.slide('波面数と再生MSE・平均強度の推移',
        '評価は全ホログラム・共通の独立300波面。③は50更新ごと。①は過去の保存記録点。')
    fig, axs = plt.subplots(2, 2, figsize=(13, 6.3))
    for col, k in enumerate((8, 4)):
        for key, label, color in [('legacy', '① 従来30波面', '#28628A'),
                                  ('old', '③ 15+15波面', '#A56336'),
                                  ('new', '③ 50+50波面', '#39846F')]:
            h = cases[k][key]['history']; x = [int(q['updates']) for q in h]
            for row, field in enumerate(('eval_mse', 'intensity_ratio')):
                axs[row, col].plot(x, [float(q[field]) for q in h], label=label, color=color)
        axs[0, col].set_title(f'k={k}'); axs[0, col].set_yscale('log')
        axs[1, col].axhline(1, color='black', ls='--', lw=.7)
        for row in (0, 1):
            axs[row, col].set_xlabel('Adam更新回数'); axs[row, col].grid(alpha=.15)
        axs[0, col].set_ylabel('全タイル通常ASM再生MSE')
        axs[1, col].set_ylabel('平均再生強度 / ターゲット平均強度')
    axs[0, 0].legend(fontsize=10); fig.tight_layout()
    report.figure(s, 'wave50_histories', fig, y=185, h=470)
    target = np.load(root / 'target.npy')
    order = [(8, 'old'), (8, 'new'), (4, 'old'), (4, 'new')]
    s = report.slide('波面数を変えた通常ASM再生像',
        'Mは各枝の波面数。上：再生強度0〜1、下：再生強度−ターゲット（±0.6）。')
    report.text(s, 'ターゲット', 90, 180, 180, 40, 24, True, 'center')
    report.image(s, target, 'wave50_target', 90, 235, 180)
    for col, (k, label) in enumerate(order, 1):
        x = 90 + col*232; m = 15 if label == 'old' else 50
        q = cases[k][label]; image = np.load(q['path']/'intensity.npy')
        report.text(s, f'k={k}, M={m}', x, 180, 180, 40, 24, True, 'center')
        report.image(s, image, f'wave50_image_{k}_{m}', x, 235, 180)
        report.text(s, f'MSE {q["result"]["eval_mse"]:.5f}', x, 418, 180, 35, 19, False, 'center')
        report.image(s, image-target, f'wave50_diff_{k}_{m}', x, 475, 180, cmap='coolwarm', lo=-.6, hi=.6)
    s = report.slide('波面数と最適化されたホログラム',
        '振幅0（黒）〜4（白）。位相は2πで折り返して表示。初期ホログラムとマスク列は共通。')
    for col, (k, label) in enumerate(order):
        x = 240 + col*240; m = 15 if label == 'old' else 50; q = cases[k][label]
        report.text(s, f'k={k}, M={m}', x, 180, 210, 40, 24, True, 'center')
        report.image(s, q['path']/'amplitude.npy', f'wave50_amp_{k}_{m}', x, 235, 200, hi=4)
        report.image(s, np.load(q['path']/'phase.npy')%(2*np.pi), f'wave50_phase_{k}_{m}',
                     x, 470, 200, cmap='twilight', hi=2*np.pi)
    report.text(s, '振幅面', 64, 305, 150, 50, 25, True)
    report.text(s, '位相面', 64, 540, 150, 50, 25, True)
    s = report.slide('50波面ずつに増やした効果',
        '同じ更新回数で比較。波面付きタイル利用回数は100/30倍。計算量を揃えた比較ではない。')
    for index, k in enumerate((8, 4)):
        a = cases[k]['old']['result']; b = cases[k]['new']['result']
        delta = (b['eval_mse']/a['eval_mse']-1)*100
        report.text(s, f'k={k}：MSE {a["eval_mse"]:.6f} から {b["eval_mse"]:.6f}（{delta:+.1f}%）。',
                    64, 200+index*95, 1152, 65, 27, True)
    seconds = '、'.join(f'k={k}：{cases[k]["old"]["result"]["training_seconds"]:.1f}→{cases[k]["new"]["result"]["training_seconds"]:.1f}秒'
                       for k in (8, 4))
    report.text(s, '学習実時間 '+seconds+'。評価・保存は除外。', 64, 390, 1152, 70, 23)
    report.text(s, '波面数の増加は、各マスクにおける波面平均のばらつきを減らす。',
                64, 475, 1152, 65, 24)
    report.text(s, 'マスクは依然として独立な2枚。波面を増やしても、タイル選択によるばらつきは残る。',
                64, 550, 1152, 70, 24)
    report.text(s, 'seed42のみ。最終300波面評価。最適化条件の異なる反復試行として読み、複数seedでの改善とは区別する。',
                64, 640, 1152, 40, 18)
    appendix = report.finish()
    appendix['source_note'] = '同じwavefronts50_study/config.json、comparison.csv、validation.json、experiment3_pair_cross/seed42/k*/の保存結果。比較の15+15波面と従来法は親研究フォルダの先行結果。乱数seedは同じだが、波面数が異なるため各更新の波面集合は一致しない。マスク列は一致を確認。'
    for slide in appendix['slides']:
        slide['notes'] = appendix['source_note']
    combined = copy.deepcopy(base)
    combined['assets'] = str(report.assets)
    combined['kind'] = 'phase_loss_pair_cross_wave50'
    combined['source_note'] = base['source_note'] + '\n21〜25ページは各枝50波面の追加実験。' + appendix['source_note']
    combined['slides'][19]['title'] = '合計30波面の結果と考察'
    combined['slides'].extend(appendix['slides'])
    save_json(followup/'appendix_manifest.json', appendix)
    save_json(followup/'updated_slide_manifest.json', combined)
    save_json(followup/'report_metadata.json', dict(
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        total_slides=len(combined['slides']), added_slides=len(appendix['slides']),
        comparison='same updates and masks, different total wavefront counts; no extra optimization seeds'))
    lines = ['# 実験③：各枝50波面の追加比較', '',
        'I1・I2を独立な50波面ずつ（合計100波面）から計算。比較元は15波面ずつ（合計30波面）。',
        'N=256、T=64、振幅面は全タイル、位相面はk=8・4。通常ASM/通常ASM、padding=2、633 nm、10 µm、Zh=30 mm、Z1=50 mm。',
        '初期振幅1・random位相seed42、振幅[0,4]、Adam学習率0.05から0のcosine。k=8は4,000更新、k=4は8,000更新。',
        '初期値・マスク列・更新回数・損失・強度補正・評価条件を維持。S1/S2は独立で重複可。両枝を微分してから1回だけ更新。',
        'マスクstream46/47は前回と厳密に一致。学習波面stream43/1043は同じseedだが、1更新で消費する枚数が異なるため各更新の波面集合は一致しない。',
        '評価は共通独立seed44の300波面、全16タイル・通常ASM/ASM。再生強度の再正規化・clampは行わない。', '',
        '|k|更新回数|MSE 15+15|MSE 50+50|MSE改善率|平均強度比 15+15|平均強度比 50+50|学習時間 秒 15+15 / 50+50|',
        '|---|---|---|---|---|---|---|---|']
    for k in (8, 4):
        a = cases[k]['old']['result']; b = cases[k]['new']['result']
        lines.append(f'|{k}|{b["updates"]}|{a["eval_mse"]:.8f}|{b["eval_mse"]:.8f}|{(1-b["eval_mse"]/a["eval_mse"])*100:.2f}%|'
                     f'{a["intensity_ratio"]:.6f}|{b["intensity_ratio"]:.6f}|{a["training_seconds"]:.2f} / {b["training_seconds"]:.2f}|')
    lines += ['', '同じ更新回数での比較であり、波面数・計算時間を揃えた比較ではない。マスク出現回数は1タイル平均4,000で共通、波面付きタイル利用は平均60,000から200,000へ増える。',
        '波面数増加は、固定したマスクにおける波面平均のばらつきを減らす。一方、各枝に1枚ずつのマスクを使う構成は変えないため、マスク選択に起因するばらつきは残る。今回のseed42だけで、複数seedでも同程度の改善が得られるとは断定しない。', '',
        'validation.json：前回と同じ条件・マスク列、波面付きタイル利用回数、論理伝播/随伴回数、全画面300波面指標と保存画像の整合を検証。test_results.json：関連19テスト合格。50波面への平均の正規化と両枝の勾配も検証。',
        '学習時間は評価・保存・短時間資源プローブを除いた実時間。資源プローブは3更新ウォームアップ後12更新。allocated/reservedを別記し、GPU全体の使用量と混同しない。',
        '実行環境はWindows WSL2 Ubuntu・RTX3070Ti。詳細なバージョン・seed・GitコミットID・未コミット状態・ソースハッシュはconfig.json。', '',
        '元スライドの1〜20ページは合計30波面の先行実験。21〜25ページに本比較を追加。再生像と差分は同じ表示範囲、振幅は0〜4、位相は2πで折り返して表示する。保存された位相パラメータ自体は変更しない。', '',
        '```sh',
        '.venv/bin/python example_inc/study_phase_intensity_losses.py outputs_inc/2026-11-24_incoherent_phase_intensity_loss_study/experiment3_pair_cross/wavefronts50_study --methods pair_cross --counts 8 4 --cross-group-wavefronts 50',
        '.venv/bin/python example_inc/report_phase_cross_wavefront_followup.py outputs_inc/2026-11-24_incoherent_phase_intensity_loss_study',
        '```']
    (followup/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(comparison, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
