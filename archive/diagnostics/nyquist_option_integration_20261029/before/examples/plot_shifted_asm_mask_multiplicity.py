"""Visualize the sum of input-to-output shifted BL-ASM amplitude masks.

The output tile is fixed at (1,1). Counts describe mask overlap, not a
universal multiplier on the global input FFT or the propagated intensity.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from optics.shifted_asm import shifted_asm_bandlimit_mask, shifted_asm_frequency_grid

OUT = ROOT / "outputs/shifted_asm_mask_multiplicity_20261028"
N, T, M = 256, 64, 128
PITCH, WAVELENGTH, Z = 1e-5, 633e-9, .03
OUTPUT_TILE = (1, 1)
COLORS = {1: "#e6edf4", 2: "#b6cee5", 3: "#9493bd", 4: "#4c96c5", 6: "#f2b04b", 9: "#d94a4a"}
LEVELS = [1, 2, 3, 4, 6, 9]
CMAP = ListedColormap([COLORS[k] for k in LEVELS])
NORM = BoundaryNorm([.5, 1.5, 2.5, 3.5, 5, 7.5, 10.5], len(LEVELS))


def actual_masks(weight):
    fx, fy = shifted_asm_frequency_grid(M, PITCH)
    masks = []
    for row in range(N//T):
        for col in range(N//T):
            mask = shifted_asm_bandlimit_mask(
                fx, fy, wavelength=WAVELENGTH, z=Z, pitch=PITCH,
                shift_x=(OUTPUT_TILE[0]-row)*T*PITCH,
                shift_y=(OUTPUT_TILE[1]-col)*T*PITCH,
                mask_type="hard", boundary_weight=weight)
            masks.append(torch.fft.fftshift(mask).numpy())
    return np.stack(masks)


def conceptual_map(weight):
    # Exact dyadic coordinates: no tolerance or artificially wide boundary.
    q = np.arange(-192, 65, dtype=float)/128
    total = np.zeros((len(q), len(q)))
    for row in range(N//T):
        for col in range(N//T):
            rx = np.abs((OUTPUT_TILE[0]-row)-q)
            ry = np.abs((OUTPUT_TILE[1]-col)-q)
            wx = (rx < 1).astype(float) + weight*(rx == 1)
            wy = (ry < 1).astype(float) + weight*(ry == 1)
            total += wx[:, None]*wy[None, :]
    return q, total


def image_counts(ax, values, extent):
    return ax.imshow(values, origin="lower", extent=extent, cmap=CMAP,
                     norm=NORM, interpolation="nearest", aspect="equal")


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT/f"{name}.{ext}", dpi=200, bbox_inches="tight", pad_inches=.18)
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
    old_masks = actual_masks(1)
    half_masks = actual_masks(.5)
    old, half = old_masks.sum(0), half_masks.sum(0)
    c = M//2
    assert old[c, c] == 9 and half[c, c] == 4
    # Every sampled frequency in this central region has complete coverage.
    # Only the axes contain exact boundaries on the current FFT grid here.
    zoom = np.s_[c-32:c+33, c-32:c+33]
    expected = np.full((65, 65), 4.)
    expected[32, :] = 6; expected[:, 32] = 6; expected[32, 32] = 9
    np.testing.assert_array_equal(old[zoom], expected)
    np.testing.assert_array_equal(half[zoom], np.full((65, 65), 4.))
    q, concept = conceptual_map(1)
    _, concept_half = conceptual_map(.5)
    assert set(np.unique(concept)) == {4, 6, 9}
    np.testing.assert_array_equal(concept_half, np.full_like(concept_half, 4))

    fig, axes = plt.subplots(1, 3, figsize=(17, 6.4), layout="constrained")
    image_counts(axes[0], concept, (-1.5-1/256, .5+1/256, -1.5-1/256, .5+1/256))
    axes[0].set_title("① 周波数を座標変換した重なり図\n境界重み1：内部4・辺6・交点9")
    axes[0].set_xlabel(r"$q_y=z f_y/(L f_z)$")
    axes[0].set_ylabel(r"$q_x=z f_x/(L f_z)$")
    axes[0].set_xticks([-1.5, -1, -.5, 0, .5]); axes[0].set_yticks([-1.5, -1, -.5, 0, .5])
    # Enlarge zero-width boundaries/points only as diagram annotations.
    for value in (-1, 0):
        axes[0].axhline(value, color=COLORS[6], lw=1.8)
        axes[0].axvline(value, color=COLORS[6], lw=1.8)
    axes[0].scatter([-1, 0, -1, 0], [-1, -1, 0, 0], s=70,
                     c=COLORS[9], edgecolors="white", linewidths=.5, zorder=4)
    for x, y, text, xytext in [(-.5, -.5, "内部：2 × 2 = 4", (-1.38, -.52)),
                                (0, -.5, "辺：3 × 2 = 6", (-.75, -.75)),
                                (0, 0, "交点・DC\n3 × 3 = 9", (-.7, .25))]:
        axes[0].annotate(text, xy=(x, y), xytext=xytext, fontsize=11,
                         ha="left", va="center", bbox=dict(fc="white", ec="none", alpha=.95, pad=3),
                         arrowprops=dict(arrowstyle="->", color="#243448", lw=1.3))
    axes[0].scatter([0], [0], facecolors="none", edgecolors="black", s=110, lw=1.2)
    for ax, values, title in [
            (axes[1], old[zoom], "② 実装のFFT格子で計算\n境界重み1：DCは9回"),
            (axes[2], half[zoom], "③ 同じFFT格子・境界重み1/2\n重みの合計は内部・辺・交点とも4")]:
        image_counts(ax, values, (-32.5, 32.5, -32.5, 32.5))
        ax.set_title(title)
        ax.set_xlabel("列方向のFFT周波数番号")
        ax.set_ylabel("行方向のFFT周波数番号")
        ax.set_xticks([-32, -16, 0, 16, 32]); ax.set_yticks([-32, -16, 0, 16, 32])
        ax.scatter([0], [0], s=110, facecolors="none", edgecolors="black", lw=1.2)
    axes[1].scatter([0], [0], s=70, c=COLORS[9], edgecolors="white", linewidths=.5, zorder=4)
    axes[1].annotate("9（DC）", xy=(0, 0), xytext=(7, 8), fontsize=12,
                     bbox=dict(fc="white", ec="none", alpha=.95, pad=3),
                     arrowprops=dict(arrowstyle="->", color="#243448", lw=1.2))
    for xy, val in [((-18, -18), "4"), ((0, -18), "6"), ((18, 0), "6")]:
        axes[1].text(*xy, val, ha="center", va="center", fontsize=13, weight="bold",
                     bbox=dict(fc="white", ec="none", alpha=.94, pad=2))
    axes[2].text(0, 0, "4", ha="center", va="center", fontsize=13, weight="bold",
                 bbox=dict(fc="white", ec="none", alpha=.94, pad=2))
    fig.legend(handles=[Patch(fc=COLORS[k], label=f"{k}回相当") for k in (4, 6, 9)],
               loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("出力タイル(1,1)へ向かう、16入力タイルの周波数マスクの重なり\n"
                 "色 = 各周波数でのマスク振幅重みの合計（強度倍率ではない）\n"
                 "N=256、タイル64、FFT128、z=3 cm、λ=633 nm、pitch=10 µm", fontsize=15)
    save(fig, "mask_overlap_4_6_9_explanation")

    # Full, finite field: show the reduced multiplicity near the aperture edge.
    df = 1/(M*PITCH)/1000  # cycles/mm
    extent = ((-c-.5)*df, (c-.5)*df, (-c-.5)*df, (c-.5)*df)
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), layout="constrained")
    for ax, values, title in zip(axes, (old, half), ("境界重み1（DC = 9）", "境界重み1/2（DC = 4）")):
        image_counts(ax, values, extent)
        ax.set_title(title); ax.set_xlabel(r"$f_y$ [cycles/mm]"); ax.set_ylabel(r"$f_x$ [cycles/mm]")
        ax.scatter([0], [0], s=65, c=COLORS[int(values[c, c])], edgecolors="black", lw=.8)
        bound = 32.5*df
        ax.add_patch(plt.Rectangle((-bound, -bound), 2*bound, 2*bound, fill=False,
                                   ls="--", lw=1, ec="black"))
    fig.legend(handles=[Patch(fc=COLORS[k], label=str(k)) for k in LEVELS],
               loc="outside lower center", ncol=6, title="マスク振幅重みの合計", frameon=False)
    fig.suptitle("実装の128×128 FFT格子全体：16入力タイル → 出力タイル(1,1)\n"
                 "破線内が説明図②③の範囲。外周は入力面が有限なため、重なり数が減る。", fontsize=14)
    save(fig, "actual_full_fft_mask_overlap")

    np.savez(OUT/"mask_overlap_arrays.npz", boundary_1_masks=old_masks,
             boundary_half_masks=half_masks, boundary_1_sum=old, boundary_half_sum=half,
             conceptual_q=q, conceptual_boundary_1=concept, conceptual_boundary_half=concept_half)
    def histogram(a):
        v, counts = np.unique(a, return_counts=True)
        return {str(float(x)): int(y) for x, y in zip(v, counts)}
    report = dict(n=N, tile_size=T, fft_size=M, pitch=PITCH, wavelength=WAVELENGTH, z=Z,
                  output_tile=OUTPUT_TILE, mask_type="hard", source_sha256=source_hash,
                  quantity="sum of per-input-tile amplitude masks; not intensity or global FFT gain",
                  local_fft_df_cycles_per_m=1/(M*PITCH),
                  dc_boundary_1=float(old[c, c]), dc_boundary_half=float(half[c, c]),
                  dc_per_input_tile_boundary_1=old_masks[:, c, c].reshape(4, 4).tolist(),
                  dc_per_input_tile_boundary_half=half_masks[:, c, c].reshape(4, 4).tolist(),
                  full_histogram_boundary_1=histogram(old), full_histogram_boundary_half=histogram(half),
                  zoom_histogram_boundary_1=histogram(old[zoom]),
                  zoom_histogram_boundary_half=histogram(half[zoom]))
    (OUT/"metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (OUT/"README.md").write_text('''# shifted BL-ASMの周波数マスクの重なり

出力タイルj=(1,1)を固定し、入力16タイルiの振幅マスクの和 C_j(f)=Σ_i M_ij(f) を可視化した。
実FFT格子のマスクは `optics.shifted_asm.shifted_asm_bandlimit_mask` を直接呼び出して取得した。伝播・学習コードは変更していない。

タイル長 L=64 pitch、FFT辺長128なので、各軸の条件は |s_x-z f_x/f_z|≤L、|s_y-z f_y/f_z|≤L。
q_x=z f_x/(L f_z)、q_y=z f_y/(L f_z) とおくと、幅2の区間が間隔1で重なる形になる。
これはマスク形状を矩形近似した処理ではなく、実装の条件を別座標で表したもの。

必要な入力タイルが揃う内側では、境界重み1のマスク重複数は、内部2×2=4、辺3×2=6、交点3×3=9。
境界重み1/2では、各軸の境界上の合計は1/2+1+1/2=2となり、どの場合も合計4。
2次元の角の個別マスク重みは1/4。

説明図①は連続周波数に対応するq座標を細かく評価。②③は実際の128FFT格子の中央65×65点。
境界線と交点は視認性のため線・点記号で強調している。図示の太さは境界の帯域幅を意味しない。
実FFT格子では、今回の中央範囲の境界一致点はf_x=0またはf_y=0上だけ。連続境界の交点すべてにFFT点が存在するわけではない。
全FFT図では、有限な4×4入力面の端により重複数が1,2,3などにも減る。このため全周波数で一律4になるとは言えない。

色は入力タイルごとのマスクの重み合計であり、全SLM FFTへの倍率でも出力強度倍率でもない。
各入力タイルの局所スペクトルやシフト位相が異なるため、一般にはマスク枚数だけから出力強度は決まらない。
同じDCを持つ一定位相タイルのDC寄与が揃って加算される条件では、重み合計9対4がDC振幅比9/4に対応する。

検証：中央65×65点について、境界1では内部4・軸6・DC9、境界1/2では全点4を配列で照合。
図①も4/6/9および境界1/2の全点4を照合。実装ソースのハッシュが計算前後で不変であることを確認。
''', encoding="utf-8")
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(OUT)


if __name__ == "__main__":
    main()
