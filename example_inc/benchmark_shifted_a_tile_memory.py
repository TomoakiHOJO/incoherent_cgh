"""Measure GPU memory for the streamed Shifted ASM A-method tile-width sweep."""

import argparse
import csv
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from benchmark_matched_asm_memory_20261130 import ENTRY, REFERENCE, REPO, label_source, verify_file


SIZE = 256
TILES = (2, 4, 8, 16, 32, 64, 128)
STAGES = ("forward", "recompute_backward", "moments", "parameters")
MIB = 2**20


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def prepare_settings(output, config):
    settings = output / "config.json"
    if settings.exists():
        previous = read_json(settings)
        if previous == config:
            return
        # A launcher fix can be retried in place if the previous launch wrote
        # only its configuration. Measurements retain their original provenance.
        same_parameters = dict(previous, launcher_sha256=config["launcher_sha256"]) == config
        if not same_parameters or any(output.glob("t*.json")) or (output / "peak_memory.csv").exists():
            raise ValueError("Run settings or source changed. Choose another output directory")
    save_json(settings, config)


def select_probe_inputs(candidates, origin, limit):
    """Keep the zero-shift pair and sample the remaining supported shifts."""
    choices = list(candidates)
    if len(choices) <= limit:
        return choices
    center = next(pair for pair in choices if pair[0] == origin)
    remaining = [pair for pair in choices if pair[0] != origin]
    indices = [i * (len(remaining) - 1) // max(1, limit - 2) for i in range(limit - 1)]
    return sorted([center, *(remaining[i] for i in indices)], key=lambda pair: pair[0])


def configure_worker(bench, probe_inputs):
    original_config = bench.ComparisonConfig

    def scaled_config(size, tile, *args, **kwargs):
        return replace(original_config(size, tile, *args, **kwargs), mask_delta_pixels=tile / 4)

    bench.ComparisonConfig = scaled_config
    if probe_inputs is None:
        return
    from optics.tile_support import window_at

    original_model = bench.MatchedIncoherentComparison

    def model_with_probe(*args, **kwargs):
        model = original_model(*args, **kwargs)
        supported = model.stream._input_tiles

        def probe_tiles(stage, origin):
            if probe_inputs == 1:
                return [(origin, window_at(origin, stage.tile_size))]
            return select_probe_inputs(supported(stage, origin), origin, probe_inputs)

        def probe_statistics(origin):
            zh, screen = model.stages
            phase_inputs = probe_tiles(screen, origin)
            return dict(method="allocation probe", Z1=dict(used=len(phase_inputs)),
                        Zh=dict(used=sum(len(probe_tiles(zh, pos)) for pos, _ in phase_inputs)))

        model.stream._input_tiles = probe_tiles
        model.skip_statistics = probe_statistics
        return model

    bench.MatchedIncoherentComparison = model_with_probe


def run_worker(args, manifest):
    source = args.worker / ENTRY
    spec = importlib.util.spec_from_file_location("_frozen_shifted_a_benchmark", source)
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    bench.command = lambda *cmd: subprocess.check_output(cmd, cwd=REPO, text=True).strip()
    configure_worker(bench, args.probe_inputs)
    tile, = args.tiles
    data = bench.execute(argparse.Namespace(
        case=[(SIZE, tile)], method=["shifted_gpu"], observation="patch", region=None,
        wavefronts=args.wavefronts, warmups=args.warmups, updates=args.updates,
        coherent=False, paired=False, no_skip=False, audit=False, scratch_parent=args.worker,
    ))
    label_source(data, manifest["commit"])
    data["allocation_probe"] = dict(maximum_input_pairs_per_output=args.probe_inputs)
    save_json(args.output / f"t{tile}.json", data)
    peaks = {key: max(row[f"peak_{key}_bytes"] for row in data["iterations"]) / MIB
             for key in ("allocated", "reserved")}
    print(f"T={tile}: allocated {peaks['allocated']:.3f} MiB, reserved {peaks['reserved']:.3f} MiB",
          flush=True)


def write_summary(output, tiles):
    rows = []
    for tile in tiles:
        path = output / f"t{tile}.json"
        if not path.is_file():
            continue
        data = read_json(path)
        iterations = data["iterations"]
        allocated = max(row["peak_allocated_bytes"] for row in iterations)
        reserved = max(row["peak_reserved_bytes"] for row in iterations)
        common = data["common_gpu_logical_bytes"]
        probe = data["allocation_probe"]["maximum_input_pairs_per_output"]
        rows.append(dict(
            tile_px=tile, patch_px=tile, wavefronts=data["config"]["wavefronts"],
            measured_updates=len(iterations), probe_inputs_per_output=probe,
            measurement="allocation_probe" if probe is not None else "full_supported_pairs",
            common_state_mib=common / MIB, peak_allocated_mib=allocated / MIB,
            peak_reserved_mib=reserved / MIB, peak_above_common_mib=(allocated - common) / MIB,
            **{f"{stage}_allocated_mib": max(
                row["stages"][stage]["peak_allocated_bytes"] for row in iterations
            ) / MIB for stage in STAGES},
        ))
    if rows:
        temp = output / "peak_memory.tmp"
        with temp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(output / "peak_memory.csv")


def stage_reference(root, manifest):
    for relative, digest in manifest["sha256"].items():
        source = REFERENCE / "source" / relative
        verify_file(source, digest)
        dest = root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if relative == ENTRY.as_posix():
            # The frozen entry resolves __file__ to locate its target and policy.
            shutil.copyfile(source, dest)
        else:
            dest.symlink_to(source)
    target = REPO / manifest["target"]
    verify_file(target, manifest["target_sha256"])
    dest = root / manifest["target"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.symlink_to(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tiles", type=int, choices=TILES, nargs="+", default=list(TILES))
    parser.add_argument("--wavefronts", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--probe-inputs", type=int, metavar="K",
                        help="memory probe with up to K supported pairs per output tile at each stage")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.wavefronts < 1 or args.warmups < 0 or args.updates < 1:
        parser.error("Use positive wavefronts and updates, and a nonnegative warmup count")
    if args.probe_inputs is not None and args.probe_inputs < 1:
        parser.error("--probe-inputs must be positive")
    if len(set(args.tiles)) != len(args.tiles):
        parser.error("Tile widths must be unique")

    manifest = read_json(REFERENCE / "source_manifest.json")
    if args.worker is not None:
        return run_worker(args, manifest)

    import fcntl

    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    config = dict(size=SIZE, tiles=args.tiles, method="shifted_gpu", observation="patch",
                  wavefronts=args.wavefronts, warmups=args.warmups, updates=args.updates,
                  mask_halfwidth_pixels="T/4", probe_inputs=args.probe_inputs,
                  source=manifest, launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            prepare_settings(args.output, config)
        except ValueError as error:
            parser.error(str(error))

        with TemporaryDirectory(prefix="shifted-a-tile-memory-") as scratch:
            stage = Path(scratch)
            stage_reference(stage, manifest)
            for tile in args.tiles:
                if not (args.output / f"t{tile}.json").exists():
                    print(f"Measuring N={SIZE}, T={tile}", flush=True)
                    cmd = [sys.executable, "-u", str(Path(__file__).resolve()), str(args.output),
                           "--tiles", str(tile), "--worker", str(stage),
                           "--wavefronts", str(args.wavefronts), "--warmups", str(args.warmups),
                           "--updates", str(args.updates)]
                    if args.probe_inputs is not None:
                        cmd.extend(("--probe-inputs", str(args.probe_inputs)))
                    subprocess.run(cmd, cwd=REPO, check=True)
                write_summary(args.output, args.tiles)
    print(args.output / "peak_memory.csv")


if __name__ == "__main__":
    main()
