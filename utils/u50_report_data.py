"""Common input validation for the U50 result figures."""

import csv
import numpy as np

from utils.study_io import read


def u50_specs(old, new):
    return [
        ('amplitude4', old, 'amplitude_only', 4, 16, 8000, '#245B85'),
        ('phase4', old, 'phase_only', 16, 4, 8000, '#C46A21'),
        ('both4', old, 'both_planes', 4, 4, 32000, '#267760'),
        ('both8', new, 'both_planes', 8, 8, 8000, '#914C92'),
    ]


def load_u50_runs(old, new, specs):
    target = np.load(new / 'target.npy')
    np.testing.assert_array_equal(target, np.load(old / 'target.npy'))
    shared = ('n', 't', 'training_wavefronts', 'seeds', 'optimizer', 'evaluation',
              'precision', 'optical_model', 'wavelength_nm', 'pitch_um', 'zh_mm',
              'z1_mm', 'initial_amplitude', 'amplitude_bounds', 'initial_phase')
    old_config, new_config = read(old / 'config.json'), read(new / 'config.json')
    for key in shared:
        assert old_config[key] == new_config[key], key
    runs = []
    for key, root, case, ka, kp, updates, color in specs:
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
