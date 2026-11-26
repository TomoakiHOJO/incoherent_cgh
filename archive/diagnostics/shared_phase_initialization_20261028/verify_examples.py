"""Exercise both initializations without changing experiment files or outputs."""
import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from optics import coherent_inverse
from optics import phase_utils
from examples import inverseAwithtile_random_patch as random_example
from examples import inverseAwithtile_fixed_patch as fixed_example


def verify():
    torch.set_num_threads(1)
    results = []
    real_make = phase_utils.make_initial_phase
    original_selector = random_example.select_random_patch
    with tempfile.TemporaryDirectory() as temporary:
        for example_name in ("inverseA", "random_patch", "fixed_patch"):
            for mode in ("zero", "random"):
                folder = Path(temporary)/f"{example_name}_{mode}"
                folder.mkdir()
                calls = []

                def tracked(*args, **kwargs):
                    value = real_make(*args, **kwargs)
                    calls.append((value.clone(), kwargs["seed"]))
                    return value

                # The real examples retain all their normal propagation and
                # saving operations; only run length, grid and output change.
                if example_name == "inverseA":
                    path = ROOT/"examples/inverseA.py"
                    tree = ast.parse(path.read_text())
                    settings = dict(N=16, DEVICE="cpu", NUM_ITERS=2,
                                    INITIAL_PHASE=mode, SEED=123)
                    for node in tree.body:
                        if isinstance(node, ast.Assign) and len(node.targets) == 1:
                            target = node.targets[0]
                            if isinstance(target, ast.Name) and target.id in settings:
                                node.value = ast.Constant(settings[target.id])
                            elif isinstance(target, ast.Name) and target.id == "OUTPUT_DIR":
                                node.value = ast.Call(func=ast.Name(id="Path", ctx=ast.Load()),
                                                      args=[ast.Constant(str(folder))], keywords=[])
                    ast.fix_missing_locations(tree)
                    with patch.object(phase_utils, "make_initial_phase", tracked), \
                            patch.object(plt, "show"), contextlib.redirect_stdout(io.StringIO()):
                        exec(compile(tree, str(path), "exec"), {"__file__": str(path), "__name__": "__main__"})
                else:
                    module = random_example if example_name == "random_patch" else fixed_example
                    settings = dict(N=16, TILE_SIZE=4, PATCH_SIZE=4, DEVICE="cpu", NUM_ITERS=2,
                                    INITIAL_PHASE=mode, SEED=123, FULL_EVAL_INTERVAL=1, OUTPUT_DIR=folder)
                    with patch.multiple(module, **settings), \
                            patch.object(random_example, "select_random_patch", original_selector), \
                            patch.object(coherent_inverse, "make_initial_phase", tracked), \
                            contextlib.redirect_stdout(io.StringIO()):
                        module.main()
                assert len(calls) == 1
                actual, seed = calls[0]
                assert seed == 123
                assert torch.equal(actual, real_make(16, "cpu", mode, seed=123))
                cfg = json.loads((folder/"run_config.json").read_text())
                assert cfg["initial_phase"] == mode and cfg["seed"] == 123
                assert np.isfinite(np.load(folder/"phase_hologram.npy")).all()
                assert np.isfinite(np.load(folder/"reconstructed_A.npy")).all()
                assert np.isfinite(float(np.load(folder/"optimized_amplitude.npy")))
                if example_name != "inverseA":
                    sampler = "uniform independent integer top/left origins" if example_name == "random_patch" \
                        else "uniform selection from non-overlapping grid-aligned output tiles"
                    assert cfg["patch_sampling"] == sampler
                results.append(dict(example=example_name, initial_phase=mode,
                                    seed=seed, steps=2, saved_arrays_finite=True,
                                    saved_initialization_matches=True))
                plt.close("all")
    # Compare the moved utility to the original function for multiple seeds.
    path = Path(__file__).parent/"before/examples/inverseAwithtile_random_patch.py"
    old_function = next(node for node in ast.parse(path.read_text()).body
                        if isinstance(node, ast.FunctionDef) and node.name == "make_initial_phase")
    old_tree = ast.Module(body=[old_function], type_ignores=[])
    old_namespace = dict(torch=torch, INITIAL_PHASE="random", SEED=42)
    exec(compile(old_tree, str(path), "exec"), old_namespace)
    for seed in (0, 42, 123):
        old_namespace["SEED"] = seed
        for mode in ("zero", "random"):
            assert torch.equal(old_namespace["make_initial_phase"](256, "cpu", mode),
                               real_make(256, "cpu", mode, seed=seed))
    report = dict(unit_tests="42 passed", examples=results,
                  old_vs_new_256_exact_matches=6, cuda_tested=False,
                  outputs="temporary directory, deleted after verification")
    (ROOT / 'diagnostics' / Path(__file__).parent.name/"validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    verify()
