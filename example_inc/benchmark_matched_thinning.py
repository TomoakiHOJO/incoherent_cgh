"""Matched 30-wavefront aligned-patch CUDA benchmark using the frozen 2026-11-30 source."""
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
from matched_thinning_adjoint import CONDITIONS, MASK_SEEDS, MatchedThinning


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
    paths = (Path(__file__), Path(__file__).with_name("matched_thinning_adjoint.py"),
             Path(__file__).with_name("benchmark_matched_asm_memory_20261130.py"))
    return dict(frozen_source=manifest, extension_sha256={
        str(path.relative_to(REPO)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})


def write_json(path, result):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def reference_metadata(args, reference, directory):
    manifest = reference["frozen_source"]
    # Let the original benchmark inspect its original inputs and policy files.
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
                                          coherent=False, observation="patch", paired=False,
                                          no_skip=False, audit=False))
    info["checkout"] = {key: info.pop(key) for key in ("git", "branch", "git_status")}
    info["git"] = manifest["commit"]
    return info


def new_model(config, condition, device):
    if condition == "full":
        return MatchedIncoherentComparison(config, "shifted_gpu", device)
    return MatchedThinning(config, device, condition)


def run_condition(args, condition, reference, output):
    if not torch.cuda.is_available() or TileAdjointFFT.backend("cuda") != "cufft_in_place":
        raise RuntimeError("Use WSL2 CUDA and the frozen in-place cuFFT backend")
    torch.set_num_threads(2)
    config = ComparisonConfig(*args.case, wavefronts=args.wavefronts)
    with TemporaryDirectory(prefix="matched-thinning-source-") as temporary:
        metadata = reference_metadata(args, reference, temporary)
    metadata["mask_seeds"] = list(MASK_SEEDS) if condition != "full" else None
    metadata["stage_timing"] = "Synchronized wall time. Overall wall time includes seed/mask and origin draws."
    metadata["cuda_peak_scope"] = "PyTorch allocated/reserved after warmup; excludes CUDA context and driver allocations."
    torch.cuda.reset_peak_memory_stats()
    model = new_model(config, condition, "cuda")
    target = TargetRows(REPO / reference["frozen_source"]["target"], config.size)
    model.state.initialize(target, seed=config.phase_seed)
    model.prepare()
    initialization_peak = torch.cuda.max_memory_allocated()

    def sequence():
        wave_rng = torch.Generator().manual_seed(config.noise_seed)
        patch_rng = random.Random(config.patch_seed)
        side = config.size // config.tile
        while True:
            yield model.source(wave_rng), (patch_rng.randrange(side)*config.tile,
                                           patch_rng.randrange(side)*config.tile)

    updates = sequence()
    for _ in range(args.warmups):
        source, origin = next(updates)
        loss, residual = model.forward(source, origin)
        model.backward(source, origin, residual)
        model.state.update_moments()
        model.state.update_parameters()
        del loss, residual, source
    model.state.initialize(target, seed=config.phase_seed)
    if isinstance(model, MatchedThinning):
        model.reset_masks()
    del target
    gc.collect()
    torch.cuda.synchronize()
    updates = sequence()

    resident = [dict(name=name, shape=list(value.shape), dtype=str(value.dtype),
                     storage_bytes=value.untyped_storage().nbytes())
                for name, value in model.resident_tensors().items()]
    common = model.state.logical_bytes
    t = config.tile
    baseline = torch.cuda.memory_allocated()
    result = dict(
        condition=condition, method="shifted_gpu", config=asdict(config), metadata=metadata,
        retained_tiles=list(CONDITIONS[condition]), loss="mean intensity MSE" if condition == "full" else "U",
        amplitude_correction=("ensemble inverse retention" if CONDITIONS[condition][0] < 16 else "none"),
        execution_layout=dict(propagation="shifted tiles on both stages", random_generation_region=t,
                              observation="grid-aligned patch", observation_side=t,
                              adam_side=t, correction_precision="float64 moments, complex64 propagation"),
        initialization_peak_bytes=initialization_peak, resident_arrays=resident,
        common_gpu_logical_bytes=common, baseline_allocated_bytes=baseline,
        baseline_reserved_bytes=torch.cuda.memory_reserved(),
        fft_work_arrays=dict(shape=[2*t, 2*t], dtype="complex64", bytes_each=(2*t)**2*8,
                             note="Transient per tile pair; transfer/convolution arrays are reused by the adjoint"),
        fft_plans=[dict(stage=label, workspace_bytes=list(stage.fft.workspace_sizes),
                        workspace_dtype="uint8", workspace_shapes=[[n] for n in stage.fft.workspace_sizes])
                   for label, stage in zip(("Zh", "Z1"), model.stages)],
        objective_buffers=(model.buffer_layout() if isinstance(model, MatchedThinning) else [
            dict(name="mean_then_MSE_residual", shape=[t, t], dtype="float32", theoretical_bytes=t*t*4)]),
        replay=(model.recomputation() if isinstance(model, MatchedThinning) else
                "Frozen mean-MSE path: replay the full incident wave by RNG tile; recompute streamed fields."),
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
            stages[name] = dict(wall_ms=(time.perf_counter()-started)*1e3,
                                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                peak_reserved_bytes=torch.cuda.max_memory_reserved())
            return answer

        torch.cuda.synchronize()
        started = time.perf_counter()
        source, origin = measure("sampling", next, updates)
        loss, residual = measure("forward", model.forward, source, origin)
        measure("recompute_backward", model.backward, source, origin, residual)
        del residual
        measure("moments", model.state.update_moments)
        measure("parameters", model.state.update_parameters)
        elapsed = (time.perf_counter()-started)*1e3
        row = dict(iteration=iteration+1, origin=list(origin), loss=loss.item(), stages=stages,
                   wall_ms=elapsed, adam_ms=stages["moments"]["wall_ms"]+stages["parameters"]["wall_ms"],
                   peak_allocated_bytes=max(stage["peak_allocated_bytes"] for stage in stages.values()),
                   peak_reserved_bytes=max(stage["peak_reserved_bytes"] for stage in stages.values()),
                   full_grid_support=model.skip_statistics(origin))
        result["iterations"].append(row)
        del source, loss
        print(condition, iteration+1, "wall ms", round(elapsed, 1), flush=True)
    write_json(output, result)


def batched_reference(model, waves, masks, amplitude, phase, origin):
    reference = load_source(REPO / "optics/incoherent_sampling_moments.py", "_thinning_moments")
    zh, z1 = model.stages
    crop = zh.crop
    t = model.config.tile
    p = (zh.fft_size - t) // 2
    index = {position: j for j, position in enumerate(model.origins)}

    def transfers(stage, inputs, outputs):
        return torch.stack([torch.stack([
            stage._transfer((last[0]-first[0], last[1]-first[1]), waves[0, :t, :t])
            for last in outputs]) for first in inputs])

    def transform(value, h):
        padded = torch.nn.functional.pad(value, (p, p, p, p))
        return torch.fft.ifft2(torch.fft.fft2(padded).unsqueeze(-3)*h)[..., *crop]

    h = transfers(zh, model.origins, model.origins)
    s = transfers(z1, model.origins, (origin,)).squeeze(1)
    fields = torch.stack([(waves*amplitude)[..., *window] for window in model.windows], dim=1)
    modulators = torch.stack([torch.exp(1j*phase[window]) for window in model.windows])
    all_ids = model.origins
    ai = torch.tensor([[index[position] for position in (all_ids if ai is None else ai)]
                       for ai, _ in masks], device=waves.device)
    pi = torch.tensor([[index[position] for position in (all_ids if pi is None else pi)]
                       for _, pi in masks], device=waves.device)
    batch = torch.arange(len(waves), device=waves.device)[:, None]
    middle = transform(fields[batch, ai], h[ai[:, :, None], pi[:, None, :]]) * modulators[pi][:, None]
    padded = torch.nn.functional.pad(middle, (p, p, p, p))
    pairs = torch.fft.ifft2(torch.fft.fft2(padded)*s[pi][:, None])[..., *crop]
    terms = pairs.sum(1).transpose(0, 1)
    total = terms.sum(0).abs().double().square()
    gain = len(all_ids) / ai.shape[1]
    if masks[0][1] is None:
        return gain * total
    return gain * reference.unbiased_subset_intensity(
        total, terms.abs().double().square().sum(0), len(all_ids), len(terms))


def validate(device):
    torch.set_num_threads(2)
    if torch.device(device).type == "cuda" and TileAdjointFFT.backend(device) != "cufft_in_place":
        raise RuntimeError("CUDA validation requires the original in-place cuFFT backend")
    config = ComparisonConfig(64, 16, wavefronts=4, zh=.013, z1=.016, mask_delta_pixels=4.)
    rng = np.random.default_rng(20)
    target = rng.uniform(0., 1., (config.size, config.size)).astype(np.float32)
    origin = (16, 16)
    win = window_at(origin, config.tile)
    for condition in ("phase_only", "amplitude_only", "both_planes"):
        model = new_model(config, condition, device)
        model.state.initialize(target, seed=config.phase_seed)
        model.prepare()
        generator = torch.Generator().manual_seed(config.noise_seed)
        source = model.source(generator)
        waves = torch.stack([
            wave[(slice(0, config.size), slice(0, config.size))]
            for (wave,) in source.batches(1, device)])
        a, p = (model.state.arrays[key].clone().requires_grad_() for key in ("amplitude", "phase"))
        expected = batched_reference(model, waves, source.masks, a, p, origin)
        target_patch = model.state.read("target", win)
        r = expected - target_patch
        loss_ref = torch.stack([(r[i]*r[j]).mean() for i in range(len(r))
                                for j in range(len(r)) if i != j]).mean()
        grad_a, grad_p = torch.autograd.grad(loss_ref, (a, p))
        with torch.no_grad():
            actual = torch.stack([model._wave_stats(wave, origin, mask, target_patch)[1] + target_patch
                                  for (wave,), mask in zip(source.batches(1, device), source.masks, strict=True)])
        loss, residual = model.forward(source, origin)
        model.backward(source, origin, residual)
        errors = {}
        for name, left, right in (
            ("intensity", actual, expected), ("loss", loss, loss_ref),
            ("amplitude_grad", model.state.arrays["grad_a"], grad_a),
            ("phase_grad", model.state.arrays["grad_theta"], grad_p),
        ):
            torch.testing.assert_close(left, right, atol=1e-5 if name == "intensity" else 1e-7, rtol=2e-3)
            errors[name] = float((left-right).abs().max().detach())
        model.state.update_moments()
        model.state.update_parameters()
        assert model.state.iteration == 1
        assert not torch.equal(model.state.arrays["amplitude"], a)
        assert not torch.equal(model.state.arrays["phase"], p)
        model.reset_masks()
        replay = model.source(torch.Generator().manual_seed(config.noise_seed))
        assert replay.masks == source.masks
        print(condition, "max |error|", errors, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "validate"))
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"), help="Validation device")
    parser.add_argument("--case", type=int, nargs=2, metavar=("N", "T"), default=[256, 64])
    parser.add_argument("--condition", choices=CONDITIONS, action="append")
    parser.add_argument("--wavefronts", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    reference = provenance()
    if args.action == "validate":
        return validate(args.device)
    if args.output is None or args.case[0] != 4 * args.case[1] or args.case[1] < 1:
        parser.error("Specify an output directory and a 4 x 4 tile grid")
    if args.wavefronts < 2 or args.warmups < 0 or args.updates < 1:
        parser.error("Need at least two waves, a nonnegative warmup count, and a positive update count")

    args.output = args.output.resolve()
    if args.worker:
        return run_condition(args, args.condition[0], reference, args.output)
    import fcntl
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = dict(reference, case=args.case, wavefronts=args.wavefronts,
                      warmups=args.warmups, updates=args.updates, region=None, observation="patch")
        run_config = args.output / "config.json"
        if run_config.exists() and json.loads(run_config.read_text(encoding="utf-8")) != config:
            raise ValueError("Benchmark settings or source changed. Use a new output directory.")
        write_json(run_config, config)
        for condition in dict.fromkeys(args.condition or CONDITIONS):
            path = args.output / f"{condition}.json"
            if not path.exists():
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "run", str(path),
                                "--worker", "--condition", condition, "--case", *map(str, args.case),
                                "--wavefronts", str(args.wavefronts), "--warmups", str(args.warmups),
                                "--updates", str(args.updates)], check=True, cwd=REPO)
            results = [json.loads(entry.read_text(encoding="utf-8")) for name in CONDITIONS
                       if (entry := args.output / f"{name}.json").is_file()]
            origins = [[row["origin"] for row in result["iterations"]] for result in results]
            if any(sequence != origins[0] for sequence in origins[1:]):
                raise RuntimeError("Measured patch sequences differ across conditions")
            write_json(args.output / "comparison.json", results)


if __name__ == "__main__":
    main()

