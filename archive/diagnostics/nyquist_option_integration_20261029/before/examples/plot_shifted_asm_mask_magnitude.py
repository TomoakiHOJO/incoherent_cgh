"""Plot amplitude-mask sums and separate zero-shift masks on 128 FFT bins."""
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

OUT = ROOT / "outputs/shifted_asm_mask_multiplicity_20261028/soft_mask_comparison"
N, T, M = 256, 64, 128
PITCH, WAVELENGTH, Z = 1e-5, 633e-9, .03
OUTPUT_TILE = (1, 1)
DELTA = 16.0
MODES = (("hard_boundary_1", "hard", 1, "Hard：境界重み 1"),
         ("hard_boundary_half", "hard", .5, "Hard：境界重み 1/2"),
         ("soft_delta_16", "soft", .5, "Soft：δ = 16"))


def evaluate_masks():
    fx, fy = shifted_asm_frequency_grid(M, PITCH)
    result = {}
    for name, mode, boundary, _ in MODES:
        def mask(sx, sy):
            return torch.fft.fftshift(shifted_asm_bandlimit_mask(
                fx, fy, wavelength=WAVELENGTH, z=Z, pitch=PITCH,
                shift_x=sx, shift_y=sy, mask_type=mode,
                boundary_weight=boundary, mask_delta_pixels=DELTA)).numpy()
        tiles = np.stack([mask((OUTPUT_TILE[0]-r)*T*PITCH,
                               (OUTPUT_TILE[1]-c)*T*PITCH)
                          for r in range(N//T) for c in range(N//T)])
        result[name] = dict(masks=tiles, total=tiles.sum(0), zero_shift=mask(0, 0))
    return result


def figure(data, quantity, vmax, colorbar_label, filename, *, boundary_visible=False):
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), layout="constrained")
    for ax, (name, _, _, title) in zip(axes, MODES):
        im = ax.imshow(data[name][quantity], origin="lower", interpolation="nearest",
                       extent=(-64.5, 63.5, -64.5, 63.5), cmap="viridis", vmin=0, vmax=vmax)
        if boundary_visible and quantity == "zero_shift" and name == "hard_boundary_half":
            # A display-only stroke on the exact continuous mask boundary.
            # Invert q=z*f/(L*fz) without rectangular/paraxial approximation.
            t = np.linspace(-1, 1, 1025)
            length = M*PITCH/2
            df = 1/(M*PITCH)
            for side in (-1, 1):
                for swap in (False, True):
                    qx, qy = (t, np.full_like(t, side)) if swap else (np.full_like(t, side), t)
                    scale = (length/Z)/WAVELENGTH/np.sqrt(1+(length/Z)**2*(qx*qx+qy*qy))
                    fx, fy = scale*qx, scale*qy
                    fz = np.sqrt(WAVELENGTH**-2-fx*fx-fy*fy)
                    np.testing.assert_allclose(np.maximum(np.abs(Z*fx/fz), np.abs(Z*fy/fz)),
                                               length, atol=1e-15, rtol=0)
                    ax.plot(fy/df, fx/df, color=plt.get_cmap("viridis")(.5), lw=2,
                            solid_capstyle="butt")
        ax.set_title(title)
        ax.set_xlabel("列方向のFFT周波数番号")
        ax.set_ylabel("行方向のFFT周波数番号")
        ax.set_xticks([-64, -32, 0, 32, 63]); ax.set_yticks([-64, -32, 0, 32, 63])
    bar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=.065,
                       pad=.04, shrink=.72, aspect=45)
    bar.set_label(colorbar_label)
    if quantity == "total": bar.set_ticks([0, 1, 2, 3, 4, 6, 9])
    else: bar.set_ticks([0, .25, .5, .75, 1])
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT/f"{filename}.{ext}", dpi=200, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    source = ROOT/"optics/shifted_asm.py"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    font = Path("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=str(font)).get_name(),
                         "font.size": 12, "axes.unicode_minus": False})
    data = evaluate_masks()
    metrics = {}
    arrays = {}
    for name, _, _, _ in MODES:
        values = data[name]
        total, zero = values["total"], values["zero_shift"]
        assert total.shape == zero.shape == (128, 128)
        assert np.isfinite(total).all() and np.isfinite(zero).all()
        assert zero.min() >= 0 and zero.max() <= 1
        assert np.isclose(total[64, 64], 9 if name == "hard_boundary_1" else 4)
        assert zero[64, 64] == 1
        for quantity, value in values.items(): arrays[f"{name}_{quantity}"] = value
        metrics[name] = dict(sum_min=float(total.min()), sum_max=float(total.max()),
                             sum_dc=float(total[64, 64]), single_mask_dc=float(zero[64, 64]),
                             single_mask_min=float(zero.min()), single_mask_max=float(zero.max()))
    # Preserve the previously shown hard results exactly.
    old = np.load(OUT.parent/"mask_overlap_arrays.npz")
    np.testing.assert_array_equal(data["hard_boundary_1"]["total"], old["boundary_1_sum"])
    np.testing.assert_array_equal(data["hard_boundary_half"]["total"], old["boundary_half_sum"])
    np.testing.assert_array_equal(data["hard_boundary_1"]["zero_shift"],
                                  data["hard_boundary_half"]["zero_shift"])
    # Within this fully covered region, the centered soft ramps complement.
    center = data["soft_delta_16"]["total"][32:97, 32:97]
    np.testing.assert_allclose(center, 4, atol=1e-6, rtol=0)
    metrics["soft_delta_16"]["central_65x65_max_abs_deviation_from_4"] = float(np.abs(center-4).max())
    figure(data, "total", 9, "マスク振幅重みの合計（共通スケール）", "summed_mask_magnitude_128")
    figure(data, "zero_shift", 1, "単一マスクの振幅重み（共通スケール）", "zero_shift_mask_128")
    figure(data, "zero_shift", 1, "単一マスクの振幅重み（共通スケール）",
           "zero_shift_mask_128_boundary_visible", boundary_visible=True)
    np.savez(OUT/"mask_arrays.npz", **arrays)
    report = dict(n=N, tile_size=T, fft_size=M, output_tile=OUTPUT_TILE, pitch=PITCH,
                  wavelength=WAVELENGTH, z=Z, soft_delta_pixels=DELTA,
                  soft_delta_metres=DELTA*PITCH, source_sha256=source_hash,
                  quantity="amplitude weights M and sum_i M_ij; not power weights or intensity",
                  metrics=metrics)
    (OUT/"metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (OUT/"README.md").write_text('''# 周波数マスク振幅重みの大きさ

1. summed_mask_magnitude_128: 出力タイル(1,1)を固定し、16入力タイルのマスク振幅重みを足した Σ_i M_ij。hard境界1・hard境界1/2・soft δ=16を共通の連続カラースケール0〜9で比較。
2. zero_shift_mask_128: シフト量 (0,0) の単一マスク M_0。3方式を共通の連続カラースケール0〜1で比較。

全図はゼロパディング込み128×128 FFT格子の全領域。fftshift後、行列の周波数番号は−64〜63。補間・矢印・丸・図中注釈なし。軸とカラーバーを付与。

共通条件：N=256、tile=64、FFT128、z=3 cm、λ=633 nm、pitch=10 µm。
optics.shifted_asmの既存関数を直接使用し、伝播コードは変更していない。
softは境界中心1/2のraised-cosine遷移（既存のmask_type="soft"）。δ=mask_delta_pixels=16、物理幅δ=16 pitch=160 µmは位相勾配座標の半幅であり、FFTの16周波数点という意味ではない。

振幅重みMの合計を表示している。M²の和や再生強度ではない。
シフト0のhard境界1と1/2は、この条件のFFT格子点が境界に厳密一致しないため同一。
zero_shift_mask_128_boundary_visibleは中央図のみ、連続周波数上の正確な境界位置を重み1/2の緑色・線幅2 ptで表示用に強調した版。配列のマスク重みを変更したものではない。
softの合計は中央ではほぼ4。個々のマスクが滑らかでも、隣接マスクの遷移が相補的に加わるため、合計の中央領域は平坦になる。有限な入力面の端ではなだらかに減る。

検証：以前のhard合計と完全一致、ゼロシフトhard2方式が完全一致、soft中央65×65点は合計4との最大誤差1e-6以下、元のopticsソース不変を確認。
''', encoding="utf-8")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(OUT)


if __name__ == "__main__":
    main()
