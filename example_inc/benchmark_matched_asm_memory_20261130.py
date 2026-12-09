"""Run the frozen 2026-11-30 matched ASM memory benchmark."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "archive" / "benchmarks" / "matched_native_rng_20261130"
ENTRY = Path("example_inc/benchmark_matched_asm_memory.py")


def verify_file(path, expected):
    if not path.is_file():
        raise SystemExit(f"Benchmark file is missing: {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Benchmark file differs from the 2026-11-30 reference: {path}")


def label_source(result, commit):
    metadata = result.get("metadata")
    if metadata is None:
        return
    metadata["checkout"] = {key: metadata.pop(key) for key in ("git", "branch", "git_status")}
    metadata["git"] = commit
    metadata["source"] = "frozen 2026-11-30 reference"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def record_provenance(output, manifest):
    comparison = output / "comparison.json"
    if comparison.is_file():
        results = json.loads(comparison.read_text(encoding="utf-8"))
        for result in results:
            method = result["method"]
            case = result.get("config", {})
            size, tile = (case["size"], case["tile"]) if case else result["case"]
            label_source(result, manifest["commit"])
            write_json(output / f"n{size}_t{tile}_{method}" / "result.json", result)
        write_json(comparison, results)
    else:
        result_file = output / "result.json"
        result = json.loads(result_file.read_text(encoding="utf-8"))
        label_source(result, manifest["commit"])
        write_json(result_file, result)
    write_json(output / "reference_source.json", manifest)


def main():
    args = sys.argv[1:]
    help_requested = not args or any(arg in ("-h", "--help") for arg in args)
    output = None
    if not help_requested:
        if args[0].startswith("-"):
            raise SystemExit("Specify the output directory before the benchmark options. See --help.")
        output = Path(args[0]).resolve()
        args[0] = str(output)

    manifest = json.loads((REFERENCE / "source_manifest.json").read_text(encoding="utf-8"))
    source_dir = REFERENCE / "source"
    for relative, digest in manifest["sha256"].items():
        verify_file(source_dir / relative, digest)
    target = REPO / manifest["target"]
    if output is not None:
        verify_file(target, manifest["target_sha256"])

    # The benchmark's original resource paths and Git metadata lookup expect a checkout.
    workspace = REPO / "outputs_inc"
    workspace.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=workspace, prefix=".matched-20261130-") as temporary:
        root = Path(temporary)
        for relative in manifest["sha256"]:
            staged = root / relative
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_dir / relative, staged)
        if output is not None:
            staged_target = root / manifest["target"]
            staged_target.parent.mkdir(parents=True)
            staged_target.symlink_to(target)
        command = [sys.executable, str(root / ENTRY), *(args or ["--help"])]
        result = subprocess.run(command, cwd=root)
        if result.returncode:
            raise SystemExit(result.returncode)
    if output is not None:
        record_provenance(output, manifest)


if __name__ == "__main__":
    main()
