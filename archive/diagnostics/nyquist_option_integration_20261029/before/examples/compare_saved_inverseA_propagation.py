"""Propagate the current saved inverseA hologram with four existing optics models.

Uses the saved phase, amplitude and run_config, without optimization or
brightness fitting. Target loading follows inverseA: red channel, no normalization.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics.image_utils import load_target_intensity
from optics.propagation import AngularSpectrum
from optics.tiled_shifted_asm_sequential import SequentialTiledShiftedAngularSpectrum

SOURCE = ROOT/"outputs/inverseA"
OUTPUT_ROOT = ROOT/"outputs/compare_saved_inverseA_propagation"
TILE_SIZE = 64
TILE_PAD_FACTOR = 2
MODES = (("full_asm", "Full ASM", None, None),
         ("tiled_hard_1", "Tiled shifted ASM\nHard：境界 1", "hard", 1.),
         ("tiled_hard_half", "Tiled shifted ASM\nHard：境界 1/2", "hard", .5),
         ("tiled_soft_centered_16", "Tiled shifted ASM\nSoft：centered、δ=16", "soft", .5))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw(target, intensities, metrics, config, amplitude, vmax, output, filename):
    fig, axes = plt.subplots(1, 5, figsize=(22, 5.3), layout="constrained")
    for ax, intensity, title in zip(axes, [target]+list(intensities.values()),
                                   ["Target"]+[f"{label}\nMSE = {metrics[name]['mse_vs_target']:.8g}"
                                                for name, label, _, _ in MODES]):
        im = ax.imshow(intensity, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=12)
        ax.set_axis_off()
    bar = fig.colorbar(im, ax=axes, orientation="horizontal", shrink=.45, aspect=55,
                       fraction=.055, pad=.045)
    bar.set_label(f"強度（共通表示範囲 0〜{vmax:.5g}、画像ごとの再正規化なし）")
    fig.suptitle(f"同じ保存SLMで伝播方式を比較：inverseA / 初期位相 {config['initial_phase']}\n"
                 f"z={config['distance_metres']*100:g} cm、N={config['n']}、"
                 f"a={amplitude:.6f} ｜ Full FFT={config['n']*config['pad_factor']}、"
                 f"tile={TILE_SIZE} / FFT={TILE_SIZE*TILE_PAD_FACTOR}\n"
                 "MSEは表示前の強度から計算", fontsize=14)
    for ext in ("png", "pdf"):
        fig.savefig(output/f"{filename}.{ext}", dpi=180, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    names = ("phase_hologram.npy", "optimized_amplitude.npy", "run_config.json",
             "reconstructed_A.npy", "quality_metrics.json")
    source_hashes = {name: sha(SOURCE/name) for name in names}
    config = json.loads((SOURCE/"run_config.json").read_text())
    n, pitch = config["n"], config["pitch_metres"]
    wavelength, z = config["wavelength_metres"], config["distance_metres"]
    assert n % TILE_SIZE == 0
    phase = np.load(SOURCE/"phase_hologram.npy")
    amplitude = float(np.load(SOURCE/"optimized_amplitude.npy"))
    assert phase.shape == (n, n) and np.isfinite(phase).all()
    assert np.isfinite(amplitude) and amplitude > 0
    key = hashlib.sha256("".join(source_hashes.values()).encode()).hexdigest()[:12]
    output = OUTPUT_ROOT/f"{config['initial_phase']}_{key}"
    snapshot = output/"source_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    for name in names: shutil.copy2(SOURCE/name, snapshot/name)
    target_path = Path(config["target_image_path"])
    optics_paths = ("optics/propagation.py", "optics/shifted_asm.py",
                    "optics/tiled_shifted_asm_sequential.py", "optics/image_utils.py")
    code_hashes = {name: sha(ROOT/name) for name in optics_paths}
    target_hash = sha(target_path)
    target = load_target_intensity(target_path, n, "cpu", channel="red", normalization=None)
    field = amplitude*torch.exp(1j*torch.from_numpy(phase).float())
    input_energy = float(field.abs().square().sum())
    intensities, metrics = {}, {}
    with torch.no_grad():
        for name, label, mask_type, boundary in MODES:
            if mask_type is None:
                model = AngularSpectrum(SimpleNamespace(nx=n, ny=n, lambdas=wavelength),
                                        z, pitch, pitch, pad_factor=config["pad_factor"])
            else:
                model = SequentialTiledShiftedAngularSpectrum(
                    field_size=n, tile_size=TILE_SIZE, wavelength=wavelength, z=z, pitch=pitch,
                    pad_factor=TILE_PAD_FACTOR, bandlimit=True, mask_type=mask_type,
                    boundary_weight=boundary, mask_delta_pixels=16.)
            propagated = model(field)
            intensity = propagated.abs().square().numpy()
            assert intensity.shape == (n, n) and np.isfinite(intensity).all()
            intensities[name] = intensity
            difference = intensity.astype(np.float64)-target.numpy().astype(np.float64)
            metrics[name] = dict(mse_vs_target=float(np.mean(difference**2)),
                mean_intensity=float(np.mean(intensity, dtype=np.float64)),
                max_intensity=float(intensity.max()), min_intensity=float(intensity.min()),
                output_input_energy_ratio=float(np.sum(intensity, dtype=np.float64)/input_energy),
                fraction_above_display_max_1=float(np.mean(intensity>1)),
                mask_type=mask_type, boundary_weight=boundary,
                mask_delta_pixels=16. if mask_type == "soft" else None)
            np.save(output/f"{name}_field.npy", propagated.numpy())
            np.save(output/f"{name}_intensity.npy", intensity)
            print(name, json.dumps(metrics[name]), flush=True)
    target_np = target.numpy()
    np.save(output/"target_intensity.npy", target_np)
    saved_full = np.load(SOURCE/"reconstructed_A.npy")
    saved_metrics = json.loads((SOURCE/"quality_metrics.json").read_text())
    saved_mse = saved_metrics["planes"]["A"]["metrics"]["mse"]
    np.testing.assert_allclose(intensities["full_asm"], saved_full, rtol=2e-5, atol=3e-6)
    assert abs(metrics["full_asm"]["mse_vs_target"]-saved_mse) < 1e-8
    font = Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "font.size": 12, "axes.unicode_minus": False})
    draw(target_np, intensities, metrics, config, amplitude, 1., output, "comparison_common_0_1")
    vmax = max(float(target_np.max()), *(float(v.max()) for v in intensities.values()))
    draw(target_np, intensities, metrics, config, amplitude, vmax, output, "comparison_common_full_range")
    for name, values in intensities.items():
        plt.imsave(output/f"{name}_display_0_1.png", values, cmap="gray", vmin=0, vmax=1)
    report = dict(created_at_utc=datetime.now(timezone.utc).isoformat(), source=str(SOURCE),
        source_config=config, source_sha256=source_hashes, code_sha256=code_hashes,
        target_sha256=target_hash, amplitude=amplitude, tile_size=TILE_SIZE,
        tile_pad_factor=TILE_PAD_FACTOR, target_channel="red", target_normalization=None,
        brightness_fitting=False, reoptimization=False, mse_on_unclipped_intensities=True,
        input_energy=input_energy, metrics=metrics,
        saved_full_reproduction_max_absolute_error=float(np.abs(saved_full-intensities["full_asm"]).max()),
        saved_full_mse=saved_mse)
    (output/"metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with (output/"metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["method", "mse_vs_target", "mean_intensity", "max_intensity"])
        writer.writeheader()
        for name, record in metrics.items():
            writer.writerow(dict(method=name, **{k:record[k] for k in writer.fieldnames[1:]}))
    readme = f'''# 保存済みinverseAホログラムの伝播比較

SLM: {SOURCE}
保存位相と保存振幅a={amplitude}をそのまま使用。再最適化・振幅フィッティングなし。
保存run_configの条件：N={n}、pitch={pitch} m、λ={wavelength} m、z={z} m、初期位相{config['initial_phase']}。
Full ASMはoptics.propagation.AngularSpectrum（FFT{n*config['pad_factor']}）。
Tiledはoptics.tiled_shifted_asm_sequential.SequentialTiledShiftedAngularSpectrum（tile64、FFT128、bandlimit=True）。
3マスクはhard境界1、hard境界1/2、soft(centered, mask_delta_pixels=16)。
ターゲットはinverseAと同じ画像の赤チャネル、正規化なし。

MSE=mean((再生強度−target強度)^2)。表示のクリッピング前の値で計算し、各画像を個別正規化しない。
comparison_common_0_1は全画像共通の表示範囲0〜1。1超は白く飽和する。
comparison_common_full_rangeは最大強度まで全画像共通の範囲で表示し、飽和を避けた補足図。
生の複素場・強度配列、metrics.json/CSV、および入力ファイルのスナップショットを保存。

Full ASM再計算は保存済み再生強度と照合済み（最大差{report['saved_full_reproduction_max_absolute_error']:.9g}）。
保存時MSEとの整合性、入力・標的・伝播コードのハッシュ不変を確認。

|方式|targetとのMSE|平均強度|最大強度|
|---|---:|---:|---:|
'''
    for name, label, _, _ in MODES:
        m=metrics[name]
        readme+=f"|{label.replace(chr(10), ' ')}|{m['mse_vs_target']:.10g}|{m['mean_intensity']:.8g}|{m['max_intensity']:.8g}|\n"
    (output/"README.md").write_text(readme)
    assert all(sha(SOURCE/name)==h and sha(snapshot/name)==h for name,h in source_hashes.items())
    assert all(sha(ROOT/name)==h for name,h in code_hashes.items())
    assert sha(target_path)==target_hash
    print(output, flush=True)


if __name__ == "__main__":
    main()
