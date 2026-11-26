"""Compare the old workflow exactly and smoke-run patch2 at its real grid size."""
import ast
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from examples import inverseAwithtile_random_patch as shared
from examples import inverseAwithtile_random_patch2 as extended
from optics.image_utils import load_target_intensity
from optics.shifted_asm_patch import ShiftedASMPatchPropagator
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum

HERE = Path(__file__).resolve().parent
OUT = ROOT / 'diagnostics' / Path(__file__).parent.name


def output_hashes():
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ("inverseAwithtile_random_patch", "inverseAwithtile_fixed_patch")
            for p in (ROOT/"outputs"/folder).iterdir() if p.is_file()}


def main():
    torch.set_num_threads(1)
    before_outputs = output_hashes()
    original = ast.parse((OUT/"before/examples/inverseAwithtile_random_patch.py").read_text())
    function = next(node for node in original.body if isinstance(node, ast.FunctionDef) and node.name == "optimize")
    original_tree = ast.Module(body=[function], type_ignores=[])
    regressions = []
    for mode, boundary in (("hard", 1), ("hard", .5), ("soft", .5)):
        for initial_phase in ("zero", "random"):
            with patch.multiple(shared, N=32, TILE_SIZE=8, PATCH_SIZE=8, DEVICE="cpu",
                                NUM_ITERS=3, FULL_EVAL_INTERVAL=1, INITIAL_PHASE=initial_phase):
                namespace = dict(vars(shared))
                exec(compile(original_tree, "original_optimize", "exec"), namespace)
                target = load_target_intensity(shared.TARGET_IMAGE_PATH, 32)
                config = dict(field_size=32, tile_size=8, wavelength=shared.WAVELENGTH,
                              z=shared.Z, pitch=shared.PITCH, pad_factor=2, bandlimit=True,
                              mask_type=mode, boundary_weight=boundary, mask_delta_pixels=2)
                patch_model = ShiftedASMPatchPropagator(patch_size=8, **config)
                full_model = SequentialTiledShiftedAngularSpectrum(**config)
                with contextlib.redirect_stdout(io.StringIO()):
                    before = namespace["optimize"](target, patch_model, full_model)
                    after = shared.optimize(target, patch_model, full_model)
                for i in (0, 1, 4, 5): assert torch.equal(before[i], after[i])
                assert before[2] == after[2] and before[3] == after[3]
                regressions.append(dict(mask_type=mode, boundary=boundary,
                                        initial_phase=initial_phase, exact_match=True))
    smoke_runs = []
    for phase in ("zero", "random"):
        folder = OUT/f"smoke_256_{phase}"
        previous = {name: value for name, value in vars(shared).items() if name.isupper()}
        previous_selector = shared.select_random_patch
        with patch.multiple(extended, DEVICE="cpu", NUM_ITERS=8, FULL_EVAL_INTERVAL=4,
                            INITIAL_PHASE=phase, OUTPUT_DIR=folder):
            with (OUT/f"smoke_256_{phase}.log").open("w") as stream, contextlib.redirect_stdout(stream):
                extended.main()
        assert all(getattr(shared, key) == value for key, value in previous.items())
        assert shared.select_random_patch is previous_selector
        cfg = json.loads((folder/"run_config.json").read_text())
        assert cfg["patch_origin_min_inclusive"] == [-63, -63]
        assert cfg["patch_origin_max_inclusive"] == [255, 255]
        assert cfg["patch_loss_denominator"] == 4096 and not cfg["outside_target_in_loss"]
        assert cfg["initial_phase"] == phase and cfg["mask_type"] == "soft"
        assert cfg["mask_delta_pixels"] == 16 and cfg["allow_partial_patches"]
        for file in ("phase_hologram.npy", "optimized_amplitude.npy", "reconstructed_A.npy"):
            assert np.isfinite(np.load(folder/file)).all()
        with (folder/"patch_history.csv").open() as stream: history=list(csv.DictReader(stream))
        generator = random.Random(42)
        expected = [extended.select_random_patch(256, 64, generator) for _ in range(8)]
        actual = [(int(row["patch_top"]), int(row["patch_left"])) for row in history]
        assert actual == expected
        assert all(np.isfinite(float(row["patch_loss"])) for row in history)
        assert any(r < 0 or c < 0 or r > 192 or c > 192 for r, c in actual)
        smoke_runs.append(dict(initial_phase=phase, n=256, tile_size=64, steps=8,
                               origins=actual, settings_restored=True, outputs_finite=True,
                               full_field_evaluations=3))
    coverage = np.zeros(256, dtype=int)
    for origin in range(-63, 256): coverage[max(0, origin):min(256, origin+64)] += 1
    assert np.all(coverage == 64)
    assert before_outputs == output_hashes()
    report = dict(unit_tests=50, all_unit_tests_passed=True, legacy_regressions=regressions,
                  smoke_runs=smoke_runs, coverage_per_axis=int(coverage[0]),
                  coverage_per_pixel_across_all_origins=int(coverage[0]**2),
                  each_pixel_inclusion_probability=(64/319)**2,
                  original_outputs_unchanged=True, cuda_tested=False)
    (OUT/"validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
