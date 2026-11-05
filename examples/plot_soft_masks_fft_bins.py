"""Replot the historical soft-mask profiles on actual FFT-bin coordinates.

This only creates figures; it does not change propagation or training settings.
The ky=0 slice uses the original mask settings and Nyquist averaging disabled.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics.shifted_asm import shifted_asm_bandlimit_mask, shifted_asm_frequency_grid

OUT = ROOT / "outputs/assess_soft_shifted_asm/fft_bin_profiles"
M, TILE = 128, 64
PITCH, WAVELENGTH, Z = 1e-5, 633e-9, .03
MODES = (
    ("hard", "hard", 16, "Hard：境界だけ1/2", "#526170", "--"),
    ("soft_2", "soft", 2, "対称ソフト δ=2", "#145DA0", "-"),
    ("soft_8", "soft", 8, "対称ソフト δ=8", "#0F766E", "-"),
    ("soft_16", "soft", 16, "対称ソフト δ=16", "#7C3FA0", "-"),
    # The historical red curve drops from q=60 to q=64, hence inward delta=2.
    ("inward_2", "inward", 2, "内側だけの減衰（元図と同じ）", "#B33D33", "-"),
)


def continuous_profile(bins: np.ndarray, shift_pixels: int, mode: str, delta: float):
    """Evaluate the exact, nonparaxial ky=0 profile between the FFT samples."""
    fx = bins / (M * PITCH)
    fz = np.sqrt(WAVELENGTH ** -2 - fx ** 2)
    q = np.abs(shift_pixels - Z * fx / (fz * PITCH))
    if mode == "hard":
        return (q < M / 2).astype(float) + .5 * (q == M / 2)
    if mode == "soft":
        t = np.clip((q - M / 2) / delta, -1, 1)
        return .5 * (1 - np.sin(np.pi * t / 2))
    t = np.clip((q - (M / 2 - 2 * delta)) / (2 * delta), 0, 1)
    return .5 * (1 + np.cos(np.pi * t))


def boundary_bin(shift_pixels: int, sign: int):
    walkoff = (shift_pixels + sign * M / 2) * PITCH
    return M * PITCH * walkoff / (WAVELENGTH * np.sqrt(Z ** 2 + walkoff ** 2))


def draw(ax, bins, dense, profiles, shift_pixels, title, xlim):
    for name, mode, delta, label, color, style in MODES:
        ax.plot(dense, continuous_profile(dense, shift_pixels, mode, delta),
                color=color, ls=style, lw=2, label=label)
        ax.plot(bins, profiles[name], ls="none", marker=".", ms=3.6, color=color)
    ax.set(xlim=xlim, ylim=(-.04, 1.05), title=title,
           xlabel="FFT周波数番号 kx（ky=0 の断面）", ylabel="マスクの振幅重み")
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)


def save(fig, name):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=180, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "optics/shifted_asm.py"
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    torch.set_num_threads(1)
    font = Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "font.size": 11, "axes.unicode_minus": False})
    fx, fy = shifted_asm_frequency_grid(M, PITCH)
    bins = np.arange(-M // 2, M // 2)
    dense = np.linspace(-M / 2, M / 2 - 1, 16385)
    cases, arrays, errors = {}, {"fft_bins": bins}, {}
    for shift_pixels in (0, TILE):
        profiles = {}
        for name, mode, delta, *_ in MODES:
            mask = shifted_asm_bandlimit_mask(
                fx, fy, wavelength=WAVELENGTH, z=Z, pitch=PITCH,
                shift_x=shift_pixels * PITCH, shift_y=0,
                mask_type=mode, boundary_weight=.5, mask_delta_pixels=delta,
                nyquist_average=False,
            )
            actual = torch.fft.fftshift(mask[:, 0]).numpy()
            expected = continuous_profile(bins, shift_pixels, mode, delta)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=6e-8)
            profiles[name] = actual
            arrays[f"shift_{shift_pixels}_{name}"] = actual
            errors[f"shift_{shift_pixels}_{name}"] = float(np.max(np.abs(actual - expected)))
        cases[shift_pixels] = profiles

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), layout="constrained")
    for ax, shift, title in zip(axes, (0, TILE), (
        "シフトなし：同じ位置のタイルへ", "+1タイル：横に64画素ずれたタイルへ")):
        draw(ax, bins, dense, cases[shift], shift, title, (-64, 63))
        ax.set_xticks([-64, -48, -32, -16, 0, 16, 32, 48, 63])
    axes[0].legend(loc="center", fontsize=9)
    fig.suptitle("横軸をFFT周波数番号に換算（FFT 128点／距離3 cm／ky=0）", fontsize=14)
    fig.supxlabel("線：連続的なマスク形状　点：実際のFFTサンプル　｜　δは元図の設定を維持・Nyquist端点平均OFF", fontsize=10)
    save(fig, "mask_profiles_fft_bins")

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    draw(ax, bins, dense, cases[0], 0,
         "シフトなし：正の周波数側を拡大（境界はFFT番号 約43.1）", (28, 58))
    ax.set_xticks([28, 32, 36, 40, 44, 48, 52, 56])
    ax.legend(loc="upper right", fontsize=10)
    save(fig, "mask_profiles_fft_bins_zoom")

    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash
    np.savez(OUT / "mask_profiles_fft_bins.npz", **arrays)
    report = {
        "fft_size": M, "tile_size": TILE, "pitch_m": PITCH,
        "wavelength_m": WAVELENGTH, "z_m": Z, "fixed_ky_bin": 0,
        "nyquist_average": False,
        "original_mask_settings_unchanged": True,
        "optics_source_unchanged": True,
        "max_sample_errors_to_production_mask": errors,
        "continuous_hard_boundaries_fft_bins": {
            str(shift): [boundary_bin(shift, sign) for sign in (-1, 1)]
            for shift in (0, TILE)
        },
    }
    (OUT / "plot_parameters.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(OUT / "mask_profiles_fft_bins.png")


if __name__ == "__main__":
    main()
