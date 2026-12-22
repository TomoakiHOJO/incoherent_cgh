"""Matched full-screen CUDA benchmark for Experiment 3 with M-batched (M, T, T) GPU propagation.

Uses the frozen 2026-11-30 matched-native-RNG transfer functions and wavefront
seeds, but propagates all M wavefronts in parallel as batched (M, T, T) tensors
using batched cuFFT (torch.fft.fft2/ifft2) and fuses forward/backward per
screen tile so U_m is never recomputed and no M×N×N tensor is ever allocated.
"""
import argparse
from dataclasses import asdict
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

import numpy as np
import torch

from benchmark_matched_asm_memory_20261130 import ENTRY, REFERENCE, REPO, verify_file

FROZEN = REFERENCE / "source"
MANIFEST = REFERENCE / "source_manifest.json"
sys.path.insert(0, str(FROZEN))

from optics.asm_memory_comparison import ComparisonConfig, MatchedIncoherentComparison
from optics._tile_adjoint_fft import TileAdjointFFT
from optics.image_utils import TargetRows
from optics.tile_support import window_at

MASK_SEED = 46
CONDITIONS = ("full_backward", "sampled_backward")


class BufferedMatchedBackwardSampling(MatchedIncoherentComparison):
    """Full-screen MSE with M-batched (M, T, T) parallel propagation and no U_m recomputation."""

    def __init__(self, config, device, keep_backward):
        super().__init__(config, "shifted_gpu", device)
        total = len(self.origins)
        if not isinstance(keep_backward, int) or isinstance(keep_backward, bool) or not 1 <= keep_backward <= total:
            raise ValueError(f"keep_backward must be an integer in [1, {total}]")
        self.keep_backward = keep_backward
        self.backward_gain = total / keep_backward
        self.reset_masks()

    def reset_masks(self):
        self.mask_rng = random.Random(MASK_SEED)

    def source(self, generator):
        source = super().source(generator)
        if self.keep_backward == len(self.origins):
            source.backward_phase_origins = self.origins
        else:
            # Match study_phase_tile_proposals.py: draw one k_p-of-K phase mask per update.
            source.backward_phase_origins = tuple(sorted(self.mask_rng.sample(self.origins, self.keep_backward)))
        return source

    @torch.no_grad()
    def prepare(self):
        """Warm up base transfer caches and batched (M, 2T, 2T) cuFFT plans."""
        super().prepare()
        side = 2 * self.config.tile
        work = torch.zeros((self.config.wavefronts, side, side), dtype=torch.complex64, device=self.device)
        torch.fft.fft2(work, out=work)
        torch.fft.ifft2(work, out=work)
        del work

    @staticmethod
    def _wave_tile(waves, window):
        return torch.stack([wave[window] for wave in waves], dim=0)

    @staticmethod
    def _batched_tile_pair(fields, stage, src_origin, dst_origin, *, adjoint=False):
        shift = (dst_origin[0] - src_origin[0], dst_origin[1] - src_origin[1])
        transfer = stage._transfer(shift, fields)
        work = fields.new_zeros((fields.shape[0], stage.fft_size, stage.fft_size))
        work[:, *stage.crop].copy_(fields)
        torch.fft.fft2(work, out=work)
        if adjoint:
            transfer.imag.neg_()
        work.mul_(transfer)
        del transfer
        torch.fft.ifft2(work, out=work)
        out = work[:, *stage.crop].clone()
        del work
        return out

    def _batched_phase_input(self, waves, phase_origin):
        t = self.config.tile
        zh = self.stages[0]
        field = torch.zeros((len(waves), t, t), dtype=torch.complex64, device=self.device)
        for input_origin, window in self.stream._inputs(zh, phase_origin):
            input_tile = self._wave_tile(waves, window)
            input_tile.mul_(self.state.amplitude[window])
            field.add_(self._batched_tile_pair(input_tile, zh, input_origin, phase_origin))
            del input_tile
        return field

    @torch.no_grad()
    def forward_and_backward(self, source, origin=None, *, timed=False):
        """Fuse per-screen-tile forward and backward with M-batched (M, T, T) tensors."""
        observations = self._observations(origin)
        self.state.begin_gradients()
        n, t = self.config.size, self.config.tile
        pixels = n * n if origin is None else t * t
        count = len(source)
        waves = [wave for (wave,) in source.batches(1, self.device)]
        selected = None if self.keep_backward == len(self.origins) else set(source.backward_phase_origins)
        screen = self.stages[1]
        zh = self.stages[0]
        scale = (2.0 / count) * self.backward_gain

        loss = torch.zeros((), device=self.device)
        outputs = torch.empty((count, t, t), dtype=torch.complex64, device=self.device)
        fwd_ms = bwd_ms = 0.0
        fwd_peak_alloc = fwd_peak_res = 0
        bwd_peak_alloc = bwd_peak_res = 0

        for position in observations:
            if timed:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
            outputs.zero_()
            for phase_origin, window in self.stream._inputs(screen, position):
                field = self._batched_phase_input(waves, phase_origin)
                field.mul_(torch.exp(1j * self.state.phase[window]))
                outputs.add_(self._batched_tile_pair(field, screen, phase_origin, position))
                del field
            mean = (outputs.real.square() + outputs.imag.square()).mean(dim=0)
            value, patch_residual = self._loss(mean, position, pixels)
            loss.add_(value)
            if timed:
                torch.cuda.synchronize()
                fwd_ms += (time.perf_counter() - t0) * 1e3
                fwd_peak_alloc = max(fwd_peak_alloc, torch.cuda.max_memory_allocated())
                fwd_peak_res = max(fwd_peak_res, torch.cuda.max_memory_reserved())
                torch.cuda.reset_peak_memory_stats()
                t1 = time.perf_counter()

            outputs.mul_(patch_residual).mul_(scale)
            del patch_residual
            for phase_origin, window in self.stream._inputs(screen, position):
                if selected is not None and phase_origin not in selected:
                    continue
                grad = self._batched_tile_pair(outputs, screen, phase_origin, position, adjoint=True)
                field = self._batched_phase_input(waves, phase_origin)
                modulation = torch.exp(1j * self.state.phase[window])
                field.mul_(modulation)
                field.imag.neg_()
                field.mul_(grad)
                self.state.add(1, window, field.imag.sum(dim=0))
                del field
                modulation.imag.neg_()
                grad.mul_(modulation)
                del modulation
                for input_origin, input_window in self.stream._inputs(zh, phase_origin):
                    contribution = self._batched_tile_pair(grad, zh, input_origin, phase_origin, adjoint=True)
                    contribution.imag.neg_()
                    contribution.mul_(self._wave_tile(waves, input_window))
                    self.state.add(0, input_window, contribution.real.sum(dim=0))
                    del contribution
                del grad
            if timed:
                torch.cuda.synchronize()
                bwd_ms += (time.perf_counter() - t1) * 1e3
                bwd_peak_alloc = max(bwd_peak_alloc, torch.cuda.max_memory_allocated())
                bwd_peak_res = max(bwd_peak_res, torch.cuda.max_memory_reserved())

        del outputs, waves
        self.state.finish_gradients()
        if not timed:
            return loss
        return (
            loss,
            dict(wall_ms=fwd_ms, peak_allocated_bytes=fwd_peak_alloc, peak_reserved_bytes=fwd_peak_res),
            dict(wall_ms=bwd_ms, peak_allocated_bytes=bwd_peak_alloc, peak_reserved_bytes=bwd_peak_res),
        )


def load_source(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def provenance():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for path, expected in manifest["sha256"].items():
        verify_file(FROZEN / path, expected)
    verify_file(REPO / manifest["target"], manifest["target_sha256"])
    paths = (Path(__file__), Path(__file__).with_name("benchmark_matched_asm_memory_20261130.py"))
    return dict(frozen_source=manifest, extension_sha256={
        str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})


def write_json(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def reference_metadata(args, reference, directory):
    manifest = reference["frozen_source"]
    root = Path(directory)
    for path in (*manifest["sha256"], manifest["target"]):
        staged = root / path
        staged.parent.mkdir(parents=True, exist_ok=True)
        original = REPO / path if path == manifest["target"] else FROZEN / path
        staged.symlink_to(original)
    frozen = load_source(root / ENTRY, "_matched_20261130")
    frozen.ROOT = root
    frozen.command = lambda *command: subprocess.check_output(command, cwd=REPO, text=True).strip()
    info = frozen.metadata(SimpleNamespace(warmups=args.warmups, updates=args.updates,
                                           coherent=False, observation="full", paired=False,
                                           no_skip=False, audit=False))
    info["checkout"] = {key: info.pop(key) for key in ("git", "branch", "git_status")}
    info["git"] = manifest["commit"]
    return info


def new_model(config, condition, device, backward_tiles):
    total_tiles = (config.size // config.tile) ** 2
    keep = total_tiles if condition == "full_backward" else backward_tiles
    return BufferedMatchedBackwardSampling(config, device, keep)


def run_condition(args, condition, reference, output):
    if not torch.cuda.is_available() or TileAdjointFFT.backend("cuda") != "cufft_in_place":
        raise RuntimeError("Use WSL2 CUDA and the frozen in-place cuFFT backend")
    torch.set_num_threads(2)
    config = ComparisonConfig(*args.case, wavefronts=args.wavefronts)
    total_tiles = (config.size // config.tile) ** 2
    keep_backward = total_tiles if condition == "full_backward" else args.backward_tiles
    with TemporaryDirectory(prefix="matched-backward-buffered-") as temporary:
        metadata = reference_metadata(args, reference, temporary)
    metadata["mask_seed"] = MASK_SEED if condition == "sampled_backward" else None
    metadata["stage_timing"] = "Synchronized wall time accumulated per screen tile across fused M-batched forward/backward."
    metadata["cuda_peak_scope"] = "PyTorch allocated/reserved after warmup; excludes CUDA context and driver allocations."
    torch.cuda.reset_peak_memory_stats()
    model = new_model(config, condition, "cuda", args.backward_tiles)
    target = TargetRows(REPO / reference["frozen_source"]["target"], config.size)
    model.state.initialize(target, seed=config.phase_seed)
    model.prepare()
    initialization_peak = torch.cuda.max_memory_allocated()

    def sequence():
        wave_rng = torch.Generator().manual_seed(config.noise_seed)
        while True:
            yield model.source(wave_rng)

    updates = sequence()
    for _ in range(args.warmups):
        source = next(updates)
        loss = model.forward_and_backward(source, None, timed=False)
        model.state.update_moments()
        model.state.update_parameters()
        del loss, source
    model.state.initialize(target, seed=config.phase_seed)
    model.reset_masks()
    del target
    gc.collect()
    torch.cuda.synchronize()
    updates = sequence()

    resident = [dict(name=name, shape=list(value.shape), dtype=str(value.dtype),
                     storage_bytes=value.untyped_storage().nbytes())
                for name, value in model.resident_tensors().items()]
    common = model.state.logical_bytes
    t, m = config.tile, config.wavefronts
    baseline = torch.cuda.memory_allocated()
    result = dict(
        condition=condition, method="shifted_gpu", config=asdict(config), metadata=metadata,
        total_tiles=total_tiles, forward_phase_tiles=total_tiles, backward_phase_tiles=keep_backward,
        backward_gain=total_tiles / keep_backward, loss="mean intensity MSE",
        execution_layout=dict(propagation="M-batched shifted tiles on both stages", random_generation_region=t,
                              observation="full screen", observation_side=config.size,
                              adam_side=t, precision="complex64 propagation, float32 mean MSE",
                              output_field_buffer=f"{m}x{t}x{t} complex64"),
        initialization_peak_bytes=initialization_peak, resident_arrays=resident,
        common_gpu_logical_bytes=common, baseline_allocated_bytes=baseline,
        baseline_reserved_bytes=torch.cuda.memory_reserved(),
        fft_work_arrays=dict(shape=[m, 2 * t, 2 * t], dtype="complex64", bytes_each=m * (2 * t) ** 2 * 8,
                             note="Batched across all M wavefronts per tile pair via PyTorch cuFFT"),
        fft_plans=[dict(stage=label, workspace_bytes=list(stage.fft.workspace_sizes),
                        workspace_dtype="uint8", workspace_shapes=[[n] for n in stage.fft.workspace_sizes])
                   for label, stage in zip(("Zh", "Z1"), model.stages)],
        objective_buffers=[
            dict(name="screen_tile_output_fields", shape=[m, t, t], dtype="complex64",
                 theoretical_bytes=m * t * t * 8,
                 note="Holds all M complex output fields for the current screen tile; eliminates U_m recomputation"),
            dict(name="mean_then_MSE_residual", shape=[t, t], dtype="float32", theoretical_bytes=t * t * 4),
        ],
        replay=(
            f"Full-screen MSE fused per screen tile with M-batched ({m}, {t}, {t}) complex64 GPU propagation "
            "(no U_m recomputation in backward, no M×N×N tensor); applies adjoints on "
            f"{keep_backward} of {total_tiles} phase tiles (scaled by {total_tiles / keep_backward:g})."
        ),
        buffer_accounting="Logical array capacities and cuFFT workspace; peaks are allocator measurements.",
        iterations=[],
    )
    for iteration in range(args.updates):
        stages = {}

        def measure(name, fn, *values):
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            answer = fn(*values)
            torch.cuda.synchronize()
            stages[name] = dict(wall_ms=(time.perf_counter() - started) * 1e3,
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                peak_reserved_bytes=torch.cuda.max_memory_reserved())
            return answer

        torch.cuda.synchronize()
        started = time.perf_counter()
        source = measure("sampling", next, updates)
        loss, fwd_stage, bwd_stage = model.forward_and_backward(source, None, timed=True)
        stages["forward"] = fwd_stage
        stages["recompute_backward"] = bwd_stage
        measure("moments", model.state.update_moments)
        measure("parameters", model.state.update_parameters)
        elapsed = (time.perf_counter() - started) * 1e3
        row = dict(iteration=iteration + 1, origin=None, loss=loss.item(), stages=stages,
                   wall_ms=elapsed, adam_ms=stages["moments"]["wall_ms"] + stages["parameters"]["wall_ms"],
                   peak_allocated_bytes=max(stage["peak_allocated_bytes"] for stage in stages.values()),
                   peak_reserved_bytes=max(stage["peak_reserved_bytes"] for stage in stages.values()),
                   full_grid_support=model.skip_statistics(None))
        result["iterations"].append(row)
        del source, loss
        print(condition, iteration + 1, "wall ms", round(elapsed, 1), flush=True)
    write_json(output, result)


def autograd_reference(model, waves, amplitude, phase, target_full, selected_origins=None):
    """Direct autograd check matching full-screen forward MSE and masked backward adjoints."""
    zh, z1 = model.stages
    n, t = model.config.size, model.config.tile
    p = (zh.fft_size - t) // 2
    crop = zh.crop

    def propagate_pair(field, stage, src_origin, dst_origin):
        h = stage._transfer((dst_origin[0] - src_origin[0], dst_origin[1] - src_origin[1]), field)
        padded = torch.nn.functional.pad(field, (p, p, p, p))
        return torch.fft.ifft2(torch.fft.fft2(padded) * h)[..., *crop]

    selected = set(model.origins) if selected_origins is None else set(selected_origins)
    gain = len(model.origins) / len(selected)

    loss = torch.zeros((), dtype=torch.float32, device=waves.device)
    for screen_origin in model.origins:
        outputs = []
        for wave in waves:
            out = torch.zeros((t, t), dtype=torch.complex64, device=waves.device)
            for p_origin, p_win in model.stream._inputs(z1, screen_origin):
                v = torch.zeros((t, t), dtype=torch.complex64, device=waves.device)
                for a_origin, a_win in model.stream._inputs(zh, p_origin):
                    v = v + propagate_pair(wave[a_win] * amplitude[a_win], zh, a_origin, p_origin)
                mod = v * torch.exp(1j * phase[p_win])
                if p_origin not in selected:
                    mod = mod.detach()
                else:
                    mod = mod.detach() + gain * (mod - mod.detach())
                out = out + propagate_pair(mod, z1, p_origin, screen_origin)
            outputs.append(out)
        mean = torch.stack([o.abs().square() for o in outputs]).mean(0)
        loss = loss + (mean - target_full[window_at(screen_origin, t)]).square().sum() / (n * n)
    grad_a, grad_p = torch.autograd.grad(loss, (amplitude, phase))
    return loss, grad_a, grad_p


def validate(device):
    torch.set_num_threads(2)
    if torch.device(device).type == "cuda" and TileAdjointFFT.backend(device) != "cufft_in_place":
        raise RuntimeError("CUDA validation requires the original in-place cuFFT backend")
    config = ComparisonConfig(64, 16, wavefronts=4, zh=.013, z1=.016, mask_delta_pixels=4.)
    rng = np.random.default_rng(20)
    target = rng.uniform(0., 1., (config.size, config.size)).astype(np.float32)
    for condition, keep in (("full_backward", 16), ("sampled_backward", 4)):
        model = new_model(config, condition, device, keep)
        model.state.initialize(target, seed=config.phase_seed)
        model.prepare()
        generator = torch.Generator().manual_seed(config.noise_seed)
        source = model.source(generator)
        waves = torch.stack([
            wave[(slice(0, config.size), slice(0, config.size))]
            for (wave,) in source.batches(1, device)
        ])
        a, p = (model.state.arrays[key].clone().requires_grad_() for key in ("amplitude", "phase"))
        target_full = model.state.arrays["target"]
        selected = source.backward_phase_origins
        loss_ref, grad_a, grad_p = autograd_reference(model, waves, a, p, target_full, selected)

        loss = model.forward_and_backward(source, None, timed=False)
        errors = {}
        for name, left, right in (
            ("loss", loss, loss_ref),
            ("amplitude_grad", model.state.arrays["grad_a"], grad_a),
            ("phase_grad", model.state.arrays["grad_theta"], grad_p),
        ):
            torch.testing.assert_close(left, right, atol=1e-5, rtol=2e-3)
            errors[name] = float((left - right).abs().max().detach())
        if condition == "sampled_backward":
            sel_set = set(selected)
            for p_origin in model.origins:
                if p_origin not in sel_set:
                    assert float(model.state.arrays["grad_theta"][window_at(p_origin, config.tile)].abs().max()) == 0.0
        model.state.update_moments()
        model.state.update_parameters()
        assert model.state.iteration == 1
        model.reset_masks()
        replay = model.source(torch.Generator().manual_seed(config.noise_seed))
        assert replay.backward_phase_origins == source.backward_phase_origins
        print(condition, "max |error|:", errors, flush=True)
    print("Validation passed for full_backward and sampled_backward (M-batched, full screen).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "validate"))
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="Validation device")
    parser.add_argument("--case", type=int, nargs=2, metavar=("N", "T"), default=[256, 64])
    parser.add_argument("--condition", choices=CONDITIONS, action="append")
    parser.add_argument("--backward-tiles", type=int, default=4,
                        help="Number of phase tiles used in sampled_backward (default: 4)")
    parser.add_argument("--wavefronts", type=int, default=40,
                        help="Wavefronts per update (default: 40, matching Experiment 3)")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    reference = provenance()
    if args.action == "validate":
        return validate(args.device)
    if args.output is None or args.case[0] % args.case[1] != 0 or args.case[1] < 1:
        parser.error("Specify an output directory and valid N, T with T dividing N")
    total_tiles = (args.case[0] // args.case[1]) ** 2
    if not 1 <= args.backward_tiles <= total_tiles:
        parser.error(f"--backward-tiles must be in [1, {total_tiles}]")
    if args.wavefronts < 1 or args.warmups < 0 or args.updates < 1:
        parser.error("Need positive wavefronts/updates and nonnegative warmups")

    args.output = args.output.resolve()
    if args.worker:
        return run_condition(args, args.condition[0], reference, args.output)

    import fcntl
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(reference, case=args.case, backward_tiles=args.backward_tiles,
                      wavefronts=args.wavefronts, warmups=args.warmups, updates=args.updates,
                      region=None, observation="full", buffered_output_fields=True,
                      batched_wavefronts=True)
        run_config = args.output / "config.json"
        if run_config.exists() and json.loads(run_config.read_text(encoding="utf-8")) != config:
            raise ValueError("Benchmark settings or source changed. Use a new output directory.")
        write_json(run_config, config)
        for condition in dict.fromkeys(args.condition or CONDITIONS):
            path = args.output / f"{condition}.json"
            if not path.exists():
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "run", str(path),
                                "--worker", "--condition", condition, "--case", *map(str, args.case),
                                "--backward-tiles", str(args.backward_tiles),
                                "--wavefronts", str(args.wavefronts), "--warmups", str(args.warmups),
                                "--updates", str(args.updates)], check=True, cwd=REPO)
            results = [json.loads(entry.read_text(encoding="utf-8")) for name in CONDITIONS
                       if (entry := args.output / f"{name}.json").is_file()]
            write_json(args.output / "comparison.json", results)


if __name__ == "__main__":
    main()
