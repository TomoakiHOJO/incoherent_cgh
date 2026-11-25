"""Compare four completed U50 thinning runs without rerunning optimization."""
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from matplotlib import ticker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from example_inc.summarize_hologram_sampling_study import plt

OLD = ROOT / 'outputs_inc/2026-11-24_u_statistic_50waves_plane_thinning'
NEW = ROOT / 'outputs_inc/2026-11-24_u_statistic_50waves_both_k8'
SPECS = [
    ('amplitude4', OLD, 'amplitude_only', 4, 16, 8000, '#245B85'),
    ('phase4', OLD, 'phase_only', 16, 4, 8000, '#C46A21'),
    ('both4', OLD, 'both_planes', 4, 4, 32000, '#267760'),
    ('both8', NEW, 'both_planes', 8, 8, 8000, '#914C92'),
]
CONDITIONS = 'N=256、T=64、学習50波面、seed42。評価：全タイル・通常ASM/ASM・共通300波面。'
NOTES = '両面4枚は32,000更新、他は8,000更新。学習率0.05→0のcosine減衰は各条件の最終更新まで。'
COMPUTE_NOTE = '両面8枚のみcheckpoint再計算あり。時間・伝播回数に含む。学習時間は評価・保存を除く。'
ARTIFACTS = []


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_runs(specs=None):
    target = np.load(NEW / 'target.npy')
    np.testing.assert_array_equal(target, np.load(OLD / 'target.npy'))
    shared = ('n', 't', 'training_wavefronts', 'seeds', 'optimizer', 'evaluation',
              'precision', 'optical_model', 'wavelength_nm', 'pitch_um', 'zh_mm',
              'z1_mm', 'initial_amplitude', 'amplitude_bounds', 'initial_phase')
    old_config, new_config = read(OLD / 'config.json'), read(NEW / 'config.json')
    for key in shared:
        assert old_config[key] == new_config[key], key
    runs = []
    for key, root, case, ka, kp, updates, color in SPECS if specs is None else specs:
        source = root / case
        result = read(source / 'result.json')
        assert result['status'] == 'complete' and result['updates'] == updates
        assert result['wavefronts'] == 50 and result['seed'] == 42
        with (source / 'history.csv').open() as f:
            history = [{k: float(v) for k, v in row.items() if v != ''}
                       for row in csv.DictReader(f)]
        steps = np.array([r['updates'] for r in history])
        assert steps[0] == 0 and steps[-1] == updates
        np.testing.assert_array_equal(steps, np.arange(0, updates + 1, 50))
        for name in ('training_seconds', 'cumulative_propagations'):
            assert np.all(np.diff([r[name] for r in history]) > 0), (key, name)
        for name in ('eval_mse', 'intensity_ratio', 'training_seconds', 'cumulative_propagations'):
            assert np.isclose(history[-1][name], result[name], rtol=1e-12), (key, name)
        image = np.load(source / 'intensity.npy')
        assert image.shape == target.shape and np.isfinite(image).all()
        assert abs(float(((image - target) ** 2).mean()) - result['eval_mse']) < 1e-7
        assert abs(float(image.mean() / target.mean()) - result['intensity_ratio']) < 2e-6
        counts = result['counts']
        actual = sum(v.get(name, 0) for scope, v in counts.items() if scope != 'evaluation'
                     for name in ('zh_forward', 'z1_forward', 'zh_adjoint', 'z1_adjoint'))
        assert actual == result['cumulative_propagations']
        label = f'振幅{ka}枚 / 位相{kp}枚（{updates:,}更新）'
        runs.append(dict(key=key, root=root, source=source, ka=ka, kp=kp,
                         label=label, color=color, result=result, history=history))
    return runs


def save_figure(fig, filename):
    for text in fig.findobj(plt.matplotlib.text.Text):
        text.set_color('#000000')
    fig.savefig(NEW / 'images' / filename, dpi=180, facecolor='white')
    plt.close(fig)
    ARTIFACTS.append(filename)


def curve(ax, runs, x, y):
    scales = {'updates': 1, 'training_seconds': 60, 'cumulative_propagations': 1e6}
    for run in runs:
        h = run['history']
        xs = np.array([q[x] for q in h]) / scales[x]
        ys = [q[y] for q in h]
        ax.plot(xs, ys, label=run['label'], color=run['color'], linewidth=1.8)
        ax.plot(xs[-1], ys[-1], 'o', color=run['color'], markersize=5)
    if y == 'eval_mse':
        ax.set_yscale('log')
        values = [q[y] for run in runs for q in run['history']]
        assert min(values) > 0
        ax.set_ylim(min(values) * .8, max(values) * 1.15)
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v:.3g}'))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    else:
        ax.axhline(1, color='black', linestyle='--', linewidth=1)
    ax.set_xlabel({'updates': '更新回数', 'training_seconds': '累積学習時間（分）',
                   'cumulative_propagations': '累積伝播回数（百万回、順伝播＋随伴＋再計算）'}[x])
    ax.set_ylabel('全タイル再生MSE（対数軸）' if y == 'eval_mse' else '平均再生強度 / ターゲット平均強度')
    ax.set_xlim(left=0)
    ax.grid(color='#D9D9D9', linewidth=.6, which='major')
    ax.set_axisbelow(True)


def legend_footer(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .105),
               ncol=2, fontsize=11, frameon=False)
    fig.text(.5, .06, NOTES, ha='center', fontsize=10)
    fig.text(.5, .025, COMPUTE_NOTE, ha='center', fontsize=10)


def main():
    dest = NEW / 'images'
    dest.mkdir(exist_ok=True)
    runs = load_runs()
    plots = [('updates', 'eval_mse', '更新回数と全タイル再生MSE', '08_four_conditions_mse_vs_updates.png'),
             ('training_seconds', 'eval_mse', '学習時間と全タイル再生MSE', '09_four_conditions_mse_vs_time.png'),
             ('cumulative_propagations', 'eval_mse', '伝播回数と全タイル再生MSE', '10_four_conditions_mse_vs_propagations.png'),
             ('updates', 'intensity_ratio', '更新回数と平均再生強度比', '11_four_conditions_mean_intensity_ratio.png')]
    for x, y, title, filename in plots:
        fig, ax = plt.subplots(figsize=(12, 7.4))
        curve(ax, runs, x, y)
        fig.suptitle('U統計量・4条件比較：' + title, fontsize=17, y=.975)
        fig.text(.5, .915, CONDITIONS, ha='center', fontsize=11)
        legend_footer(fig, ax)
        fig.subplots_adjust(left=.11, right=.97, top=.86, bottom=.29)
        save_figure(fig, filename)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, (x, y, title, _) in zip(axes.flat, plots):
        curve(ax, runs, x, y)
        ax.set_title(title, fontsize=15)
        ax.xaxis.label.set_size(11)
        ax.yaxis.label.set_size(11)
        ax.tick_params(labelsize=11)
    fig.suptitle('U統計量：振幅のみ4枚・位相のみ4枚・両面4枚・両面8枚', fontsize=19, y=.98)
    fig.text(.5, .94, CONDITIONS, ha='center', fontsize=12)
    legend_footer(fig, axes[0, 0])
    fig.subplots_adjust(left=.075, right=.98, top=.87, bottom=.24, wspace=.25, hspace=.38)
    save_figure(fig, '07_four_conditions_overview.png')
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    labels = [f'振幅{r["ka"]} / 位相{r["kp"]}\n{r["result"]["updates"]:,}更新' for r in runs]
    for ax, field, title in zip(axes, ('eval_mse', 'intensity_ratio'), ('最終MSE', '最終平均強度比')):
        values = [r['result'][field] for r in runs]
        bars = ax.bar(range(4), values, width=.6, color=[r['color'] for r in runs])
        ax.set_xticks(range(4), labels, fontsize=11)
        ax.bar_label(bars, labels=[f'{v:.6f}' for v in values], padding=5, fontsize=11, color='black')
        ax.set_ylim(0, max(values) * 1.18)
        ax.set_title(title)
        ax.set_ylabel('全タイル再生MSE' if field == 'eval_mse' else '再生 / ターゲット')
        if field == 'intensity_ratio':ax.axhline(1, color='black', ls='--', lw=1)
        ax.yaxis.grid(color='#D9D9D9', linewidth=.6)
        ax.set_axisbelow(True)
    fig.suptitle('U統計量・4条件の最終結果', fontsize=18, y=.98)
    fig.text(.5, .91, CONDITIONS, ha='center', fontsize=11)
    fig.text(.5, .09, NOTES, ha='center', fontsize=10)
    fig.text(.5, .045, '単一seed。更新回数・学習時間・各タイルの使用回数を揃えた比較ではない。', ha='center', fontsize=10)
    fig.subplots_adjust(left=.075, right=.98, top=.82, bottom=.24, wspace=.25)
    save_figure(fig, '12_four_conditions_final_metrics.png')
    summary = []
    histories = []
    sources = {}
    for run in runs:
        result = run['result']
        summary.append(dict(condition=run['key'], label=run['label'], retained_amplitude=run['ka'],
                            retained_phase=run['kp'], **{k: result[k] for k in
                            ('updates', 'wavefronts', 'eval_mse', 'intensity_ratio', 'training_seconds',
                             'cumulative_propagations')}, source=str(run['source'])))
        histories.extend(dict(condition=run['key'], label=run['label'], **q) for q in run['history'])
        for p in (run['source'] / 'result.json', run['source'] / 'history.csv', run['root'] / 'config.json',
                  run['root'] / 'target.npy', run['source'] / 'intensity.npy'):
            sources[str(p.relative_to(ROOT))] = sha(p)
    for filename, rows in [('four_conditions_summary.csv', summary), ('four_conditions_history.csv', histories)]:
        with (dest / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader();writer.writerows(rows)
        ARTIFACTS.append(filename)
    metadata = dict(generated_utc=datetime.now(timezone.utc).isoformat(), new_optimization=False,
                    environment='Windows WSL2 Ubuntu; CPU-only aggregation of existing RTX3070Ti experiments',
                    git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    seed=42, evaluation_seed=44, training_wavefronts=50, evaluation_wavefronts=300,
                    conditions=summary, source_sha256=sources, report_source_sha256=sha(Path(__file__)),
                    notes=[NOTES, COMPUTE_NOTE, '原データ・既存画像は変更しない。条件間で曲線を延長・補間しない。'])
    (dest / 'four_conditions_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    ARTIFACTS.append('four_conditions_metadata.json')
    text = ['U統計量・M=50の4条件比較（保存済み結果の集計。新たな最適化なし）', CONDITIONS, NOTES, COMPUTE_NOTE,
            '各面16タイル。片面のみの間引きでは、もう一方を全16枚使用する。両面の最適化変数は全条件で振幅・位相。',
            '学習も評価も両区間通常ASM。波長633nm、画素ピッチ10µm、Zh30mm/Z1 50mm、padding2、初期振幅1、位相random42、振幅制約0〜4。',
            '自己項・干渉項補正（両面は包含確率の積）と、波面ごとに独立なマスクを使用。全50標本から1つのU損失を作り、Adamは1更新につき1回。',
            '評価MSEは間引きなしの共通300波面・全スクリーン。学習時のU損失と区別する。強度の再正規化なし。',
            '07：4パネル一覧、08：更新回数-MSE、09：時間-MSE、10：実際の伝播回数-MSE、11：平均強度比、12：最終指標。',
            'MSE履歴は対数軸。全条件の保存済み50更新ごとの点を使用し、平滑化なし。各曲線はその実測終了点までのみ表示。',
            'k8のみ計算グラフのcheckpoint再計算あり。時間・伝播回数は純粋なマスク方式だけの速度比較ではなく、実行方法の差も含む。',
            '単一seedの比較。各条件は最終更新までのcosine減衰なので、同じ更新数での学習率が異なる場合がある。', '']
    text.extend(f'{r["label"]}: MSE={r["eval_mse"]:.8f}, 平均強度比={r["intensity_ratio"]:.6f}, 学習時間={r["training_seconds"] / 60:.2f}分' for r in summary)
    (dest / 'four_conditions_README.txt').write_text('\n'.join(text) + '\n')
    ARTIFACTS.append('four_conditions_README.txt')
    manifest = dict(files=[dict(path='images/' + name, bytes=(dest / name).stat().st_size,
                               sha256=sha(dest / name)) for name in ARTIFACTS])
    (NEW / 'four_conditions_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(images=str(dest), figures=6, conditions=summary), ensure_ascii=False))


if __name__ == '__main__':
    main()
