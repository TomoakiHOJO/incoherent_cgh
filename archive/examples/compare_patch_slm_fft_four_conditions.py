"""Compare optimized SLM spectra for both patch samplers and initial phases.

Run with the project Python. No original experiment output is overwritten.
Default: snapshot compatible existing results, compute missing cases, plot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/patch_slm_fft_four_conditions_20261028"
CASES = ("random_zero", "random_random", "fixed_zero", "fixed_random")
SETTING_NAMES = {
    "device": "DEVICE", "n": "N", "tile_size": "TILE_SIZE",
    "patch_size": "PATCH_SIZE", "pitch_metres": "PITCH",
    "wavelength_metres": "WAVELENGTH", "distance_metres": "Z",
    "pad_factor": "PAD_FACTOR", "bandlimit": "BANDLIMIT",
    "mask_type": "MASK_TYPE", "boundary_weight": "BOUNDARY_WEIGHT",
    "mask_delta_pixels": "MASK_DELTA_PIXELS", "num_iters": "NUM_ITERS",
    "learning_rate": "LR", "use_learning_rate_schedule": "USE_LEARNING_RATE_SCHEDULE",
    "seed": "SEED", "full_evaluation_interval": "FULL_EVAL_INTERVAL",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    base_path = OUT / "base_config.json"
    if not base_path.exists():
        source = ROOT / "outputs/inverseAwithtile_random_patch/run_config.json"
        base_path.write_bytes(source.read_bytes())
        paths = sorted((ROOT / "optics").glob("*.py")) + [
            ROOT / "examples/inverseAwithtile_random_patch.py",
            ROOT / "examples/inverseAwithtile_fixed_patch.py",
        ]
        base = json.loads(base_path.read_text())
        paths.append(Path(base["target_image_path"]))
        (OUT / "code_and_target_sha256.json").write_text(json.dumps(
            {str(p): digest(p) for p in paths}, indent=2, ensure_ascii=False))
    base = json.loads(base_path.read_text())
    for sampler in ("random", "fixed"):
        source = ROOT / f"outputs/inverseAwithtile_{sampler}_patch"
        cfg = json.loads((source / "run_config.json").read_text())
        if any(cfg.get(k) != base.get(k) for k in SETTING_NAMES):
            continue
        if cfg.get("target_image_path") != base["target_image_path"]:
            continue
        case = f"{sampler}_{cfg.get('initial_phase')}"
        if case not in CASES or (OUT / case).exists():
            continue
        hashes = {str(p): digest(p) for p in source.iterdir() if p.is_file()}
        shutil.copytree(source, OUT / case)
        assert all(digest(Path(p)) == h for p, h in hashes.items())
        (OUT / case / "provenance.json").write_text(json.dumps({
            "kind": "snapshot_of_saved_optimization", "source": str(source),
            "source_sha256": hashes,
        }, indent=2, ensure_ascii=False))
        print(f"Snapshot: {case}", flush=True)


def run_case(case):
    import matplotlib
    matplotlib.use("Agg")
    import torch
    from types import SimpleNamespace
    from optics.patch_sampling import sample_inside_patch
    from utils.coherent_patch_runs import run_single_patch
    from optics.patch_sampling import sample_grid_patch as select_fixed_tile_patch

    if (OUT / case / "run_config.json").exists():
        print(f"Already complete: {case}", flush=True)
        return
    base = json.loads((OUT / "base_config.json").read_text())
    torch.set_num_threads(1)
    settings = SimpleNamespace(**{name: base[key] for key, name in SETTING_NAMES.items()})
    settings.NYQUIST_AVERAGE = False
    settings.TARGET_IMAGE_PATH = Path(base["target_image_path"])
    sampler, settings.INITIAL_PHASE = case.split("_")
    settings.OUTPUT_DIR = OUT / case
    if sampler == "fixed":
        patch_sampler = select_fixed_tile_patch
        settings.PATCH_SAMPLING_DESCRIPTION = "uniform selection from non-overlapping grid-aligned output tiles"
    else:
        patch_sampler = sample_inside_patch
        settings.PATCH_SAMPLING_DESCRIPTION = "uniform independent integer top/left origins"
    print(f"Running {case}: {base['num_iters']} iterations", flush=True)
    run_single_patch(settings, patch_sampler=patch_sampler)
    (OUT / case / "provenance.json").write_text(json.dumps({
        "kind": "new_optimization_using_existing_experiment_and_optics",
        "cpu_threads": 1,
    }, indent=2))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    import numpy as np

    font = Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "font.size": 12, "axes.unicode_minus": False})
    base = json.loads((OUT / "base_config.json").read_text())
    records, powers = [], []
    for case in CASES:
        directory = OUT / case
        cfg = json.loads((directory / "run_config.json").read_text())
        assert all(cfg[k] == base[k] for k in SETTING_NAMES)
        assert cfg["target_image_path"] == base["target_image_path"]
        assert cfg["initial_phase"] == case.split("_")[1]
        phase = np.load(directory / "phase_hologram.npy").astype(np.float64)
        amplitude = float(np.load(directory / "optimized_amplitude.npy"))
        assert phase.shape == (cfg["n"], cfg["n"]) and np.isfinite(phase).all()
        assert np.isfinite(amplitude) and amplitude > 0
        field = amplitude * np.exp(1j * phase)
        spectrum = np.fft.fftshift(np.fft.fft2(field, norm="ortho"))
        power = np.abs(spectrum)**2
        n = cfg["n"]; c = n // 2
        np.testing.assert_allclose(power.sum(), np.sum(np.abs(field)**2), rtol=1e-12)
        np.testing.assert_allclose(spectrum[c, c], field.sum()/n, rtol=1e-12, atol=1e-12)
        record = dict(case=case, initial_phase=cfg["initial_phase"], amplitude=amplitude,
                      dc_power_fraction=float(power[c, c]/power.sum()),
                      dc_power=float(power[c, c]), total_power=float(power.sum()),
                      run_config=cfg, source_directory=str(directory),
                      source_sha256={name: digest(directory/name) for name in
                                     ("phase_hologram.npy", "optimized_amplitude.npy", "run_config.json")})
        records.append(record); powers.append(power)
        np.save(directory / "fft_shifted.npy", spectrum)
        np.save(directory / "spectral_power.npy", power)
    reference = max(float(p.max()) for p in powers)
    images = [10*np.log10(np.maximum(p/reference, 1e-12)) for p in powers]
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), layout="constrained")
    for col, (record, values) in enumerate(zip(records, images)):
        c = values.shape[0]//2
        sampler, phase = record["case"].split("_")
        for row in range(2):
            ax = axes[row, col]
            shown = values if row == 0 else values[c-16:c+17, c-16:c+17]
            edge = c+.5 if row == 0 else 16.5
            extent = (-c-.5, c-.5, -c-.5, c-.5) if row == 0 else (-edge, edge, -edge, edge)
            im = ax.imshow(shown, origin="lower", extent=extent, cmap="magma",
                           vmin=-60, vmax=0, interpolation="nearest")
            ax.scatter([0], [0], s=85, facecolors="none", edgecolors="#00BFFF", linewidths=1)
            ax.set_xlabel("列方向のFFT周波数番号")
            if col == 0: ax.set_ylabel("行方向のFFT周波数番号")
            if row == 0:
                ax.set_title(f"{sampler} patch / 初期位相 {phase}\n"
                             f"a = {record['amplitude']:.6f}、DC = {record['dc_power_fraction']*100:.4f}%")
            else:
                ax.set_title("DC近傍の拡大（±16点）")
                ax.set_xticks([-16, -8, 0, 8, 16]); ax.set_yticks([-16, -8, 0, 8, 16])
    fig.colorbar(im, ax=axes, shrink=.8,
                 label="スペクトルパワー [dB]（4条件の共通最大値が0 dB）")
    fig.suptitle("最適化後の入力SLMのFFT：パッチ選択 × 初期位相の4条件\n"
                 "256×256・ゼロパディングなし・入力 a exp(iφ)・青丸はDC\n"
                 f"共通条件：{base['num_iters']}反復、seed={base['seed']}、"
                 f"mask={base['mask_type']}、境界重み={base['boundary_weight']}", fontsize=15)
    fig.savefig(OUT / "four_conditions_fft_and_dc_zoom.png", dpi=180, bbox_inches="tight", pad_inches=.15)
    fig.savefig(OUT / "four_conditions_fft_and_dc_zoom.pdf", bbox_inches="tight", pad_inches=.15)
    plt.close(fig)
    report = dict(cases=records, display=dict(quantity="|FFT(a exp(i phi))|^2", fft_norm="ortho",
                  zero_padding=False, reference_power_for_0dB=reference, minimum_dB=-60,
                  maximum_dB=0, individual_image_max_normalization=False, dc_zoom_bins=16))
    (OUT / "spectrum_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps([{k: r[k] for k in ("case", "amplitude", "dc_power_fraction")} for r in records], indent=2))
    print(OUT / "four_conditions_fft_and_dc_zoom.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot()
    elif args.prepare_only:
        prepare()
    elif args.case:
        run_case(args.case)
    else:
        prepare()
        for case in CASES: run_case(case)
        plot()
