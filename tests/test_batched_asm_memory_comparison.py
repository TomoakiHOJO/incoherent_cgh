"""Numerical parity and plotting tests for M-wavefront batched memory comparison."""
import json
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch

from example_inc.plot_batched_asm_memory import plot_run
from optics.asm_memory_comparison import ComparisonConfig, MatchedIncoherentComparison
from optics.batched_asm_memory_comparison import BatchedIncoherentComparison


class _SyntheticTarget:
    def __init__(self, size):
        grid = np.linspace(0.0, 1.0, size * size, dtype=np.float32).reshape(size, size)
        self.array = grid

    def __getitem__(self, window):
        return self.array[window]


class BatchedAsmMemoryComparisonTest(unittest.TestCase):
    def _run_two_updates(self, model_cls, method, observation):
        cfg = ComparisonConfig(
            size=16, tile=8, region=4, wavefronts=3,
            zh=0.003, z1=0.005, rate=0.05, mask_delta_pixels=1.0,
        )
        model = model_cls(cfg, method, "cpu")
        target = _SyntheticTarget(cfg.size)
        model.state.initialize(target, seed=cfg.phase_seed)
        model.prepare()
        rng = torch.Generator().manual_seed(cfg.noise_seed)
        patch_rng = random.Random(cfg.patch_seed)
        losses = []
        for _ in range(2):
            origin = None if observation == "full" else (
                patch_rng.randrange(cfg.size // cfg.tile) * cfg.tile,
                patch_rng.randrange(cfg.size // cfg.tile) * cfg.tile,
            )
            source = model.source(rng)
            loss, residual = model.forward(source, origin)
            losses.append(loss.item())
            model.backward(source, origin, residual)
            model.state.update_moments()
            model.state.update_parameters()
        return losses, {k: v.clone() for k, v in model.state.arrays.items()}

    def test_matches_one_wavefront_sequential_for_all_methods_and_observations(self):
        for method in ("asm_gpu", "shifted_gpu"):
            for observation in ("patch", "full"):
                with self.subTest(method=method, observation=observation):
                    ref_losses, ref_state = self._run_two_updates(
                        MatchedIncoherentComparison, method, observation,
                    )
                    bat_losses, bat_state = self._run_two_updates(
                        BatchedIncoherentComparison, method, observation,
                    )
                    np.testing.assert_allclose(bat_losses, ref_losses, rtol=1e-5, atol=1e-5)
                    for name in ref_state:
                        torch.testing.assert_close(
                            bat_state[name], ref_state[name], rtol=1e-4, atol=1e-4,
                        )

    def test_plot_handles_completed_and_oom_cases(self):
        def make_completed(n, method, total_ms, peak_mib):
            common = 9 * n * n * 4
            peak = int(peak_mib * 2**20)
            iters = []
            for k, scale in enumerate((0.98, 1.0, 1.03), start=1):
                t = total_ms * scale
                iters.append(dict(
                    iteration=k, origin=[0, 0], total_ms=t,
                    peak_allocated_bytes=peak, peak_reserved_bytes=peak + 2**20,
                    stages=dict(
                        forward=dict(wall_ms=t * 0.3, peak_allocated_bytes=peak, peak_reserved_bytes=peak),
                        recompute_backward=dict(wall_ms=t * 0.68, peak_allocated_bytes=peak, peak_reserved_bytes=peak),
                        moments=dict(wall_ms=t * 0.01, peak_allocated_bytes=common, peak_reserved_bytes=peak),
                        parameters=dict(wall_ms=t * 0.01, peak_allocated_bytes=common, peak_reserved_bytes=peak),
                    ),
                ))
            return dict(
                status="completed", method=method,
                config=dict(size=n, tile=512, wavefronts=30, zh=0.03, z1=0.05),
                metadata=dict(gpu="NVIDIA GeForce RTX 3070 Ti", warmups=1, updates=3, observation="patch"),
                execution_layout=dict(random_generation_region=n if method == "asm_gpu" else 512),
                common_gpu_logical_bytes=common,
                iterations=iters,
            )

        def make_oom(n, method):
            return dict(
                status="cuda_oom", method=method, error="CUDA out of memory",
                config=dict(size=n, tile=512, wavefronts=30, zh=0.03, z1=0.05),
                metadata=dict(gpu="NVIDIA GeForce RTX 3070 Ti", warmups=1, updates=3, observation="patch"),
            )

        comparison = [
            make_completed(1024, "asm_gpu", 120.0, 2200.0),
            make_completed(1024, "shifted_gpu", 600.0, 790.0),
            make_oom(2048, "asm_gpu"),
            make_completed(2048, "shifted_gpu", 1400.0, 900.0),
            make_oom(4096, "asm_gpu"),
            make_completed(4096, "shifted_gpu", 2600.0, 1330.0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            (run_dir / "comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
            for lang in ("ja", "en"):
                dest = plot_run(run_dir, language=lang)
                suffix = "_en" if lang == "en" else ""
                for ext in (".png", ".svg", ".pdf"):
                    self.assertTrue((dest / f"performance_T512_batched_M30_time_memory{suffix}{ext}").is_file())
            self.assertTrue((dest / "performance_summary.csv").is_file())
            self.assertTrue((dest / "performance_stages.csv").is_file())


if __name__ == "__main__":
    unittest.main()
