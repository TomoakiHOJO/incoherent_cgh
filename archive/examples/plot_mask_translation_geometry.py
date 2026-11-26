"""Compare a rigid frequency-mask translation with exact shifted BLASM support.

Only diagnostic figures are produced. Boundary geometry is shown beyond the
actual FFT support to keep the geometry separate from Nyquist clipping.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/assess_soft_shifted_asm/mask_translation_geometry"
M, PITCH, WAVELENGTH, Z = 128, 1e-5, 633e-9, .03
S = M * PITCH / 2


def to_bins(dx, dy):
    denominator = WAVELENGTH * np.sqrt(Z * Z + dx * dx + dy * dy)
    return M * PITCH * dx / denominator, M * PITCH * dy / denominator


def boundary(shift):
    t = np.linspace(-S, S, 2001)
    dx = np.concatenate((shift + t, np.full_like(t, shift + S),
                         shift + t[::-1], np.full_like(t, shift - S)))
    dy = np.concatenate((np.full_like(t, -S), t, np.full_like(t, S), t[::-1]))
    kx, ky = to_bins(dx, dy)
    return np.append(kx, kx[0]), np.append(ky, ky[0])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / "optics/shifted_asm.py"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    font = Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "font.size": 11, "axes.unicode_minus": False})

    original = boundary(0)
    shifted = boundary(S)
    delta = float(to_bins(S, 0)[0])
    translated = (original[0] + delta, original[1])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    ax = axes[0]
    ax.fill(*original, color="#84909E", alpha=.12)
    ax.plot(*original, color="#84909E", ls="--", lw=1.5, label="シフトなし")
    ax.plot(*translated, color="#DB8131", lw=2.5, label="元マスクを +43.129 平行移動")
    ax.plot(*shifted, color="#1765A6", lw=1.6, label="64画素シフトの厳密マスク")
    ax.scatter([0], [0], s=16, color="#26313A", zorder=5)
    ax.set(xlim=(-55, 95), ylim=(-53, 53), title="全体では、ほぼ重なって見える",
           xlabel="FFT周波数番号 kx", ylabel="FFT周波数番号 ky")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right", fontsize=8.5)

    ax = axes[1]
    ky = np.linspace(-43.1, 43.1, 2001)
    # Invert the original x-side ellipse at fixed ky. Its rigid translation
    # is bowed, whereas the exact shifted boundary is kx=0 identically.
    physical_fy = ky / (M * PITCH)
    translated_left = delta - M * PITCH * S / np.sqrt(Z * Z + S * S) * np.sqrt(
        WAVELENGTH ** -2 - physical_fy ** 2)
    ax.plot(translated_left, ky, color="#DB8131", lw=2.5)
    ax.plot(np.zeros_like(ky), ky, color="#1765A6", lw=2)
    ax.scatter([0], [0], s=18, color="#26313A", zorder=5)
    ax.set(xlim=(-.001, .012), ylim=(-46, 46), title="左の境界を約1万倍拡大すると違う",
           xlabel="FFT周波数番号 kx（0付近を拡大）", ylabel="FFT周波数番号 ky")
    ax.set_xticks([0, .004, .008, .012])
    for ax in axes:
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("64画素の空間シフトは、周波数マスクの厳密な平行移動ではない", fontsize=14)
    fig.supxlabel("FFT 128点／pitch 10 µm／波長633 nm／距離3 cm　｜　マスクの形を示すためFFT範囲外も表示・端点平均OFF", fontsize=9)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"translation_vs_exact.{suffix}", dpi=180, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)

    # Confirm the nonlinear mapping maps the shifted rectangle to the exact
    # limits used by optics, without assuming a rectangular frequency mask.
    kx, ky = shifted
    fx, fy = kx / (M * PITCH), ky / (M * PITCH)
    fz = np.sqrt(WAVELENGTH ** -2 - fx * fx - fy * fy)
    distance_from_limits = np.minimum(np.abs(np.abs(S - Z * fx / fz) - S),
                                      np.abs(np.abs(Z * fy / fz) - S))
    assert float(distance_from_limits.max()) < 1e-17
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    report = dict(fft_size=M, pitch_m=PITCH, wavelength_m=WAVELENGTH, z_m=Z,
                  shift_pixels=64, rigid_translation_fft_bins=delta,
                  translated_left_at_ky_1=float(delta * (1 - np.sqrt(1 - (WAVELENGTH / (M * PITCH)) ** 2))),
                  exact_left_at_ky_1=0, maximum_boundary_residual_m=float(distance_from_limits.max()),
                  optics_source_unchanged=True)
    (OUT / "parameters.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
