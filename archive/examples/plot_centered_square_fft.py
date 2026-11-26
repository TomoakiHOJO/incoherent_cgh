"""Plot the FFT of a central 64x64 unit aperture in a 128x128 array."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

N = 128
WIDTH = 64
PITCH = 10e-6
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "outputs" / Path(__file__).stem


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    font_path = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
    font = FontProperties(fname=font_path)
    plt.rcParams.update({"font.family": font.get_name(), "font.size": 13,
                         "axes.unicode_minus": False})
    field = np.zeros((N, N), dtype=np.float64)
    start = (N-WIDTH)//2
    field[start:start+WIDTH, start:start+WIDTH] = 1
    spectrum = np.fft.fftshift(np.fft.fft2(field))
    amplitude = np.abs(spectrum)
    power = amplitude**2
    normalized = amplitude/amplitude.max()
    db = 20*np.log10(np.maximum(normalized, 1e-3))
    bins = np.arange(-N//2, N//2)
    center = N//2
    dc_fraction = power[center, center]/power.sum()
    assert np.isclose(amplitude[center, center], WIDTH**2)
    assert np.isclose(dc_fraction, .25)
    assert np.max(normalized[center, center+2::2]) < 1e-12
    np.testing.assert_allclose(power.sum(), N*N*(field**2).sum())

    fig, axes = plt.subplots(2, 2, figsize=(12, 9.1), layout="constrained")
    im = axes[0,0].imshow(field, cmap="gray", vmin=0, vmax=1, origin="upper")
    axes[0,0].set(title="入力：中央64×64が1、周囲が0", xlabel="列 [pixel]", ylabel="行 [pixel]")
    fig.colorbar(im, ax=axes[0,0], shrink=.85, label="複素振幅（実数）")

    extent = [-64.5, 63.5, 63.5, -64.5]
    im = axes[0,1].imshow(normalized, cmap="magma", vmin=0, vmax=1,
                          interpolation="nearest", extent=extent)
    axes[0,1].set(title="FFT振幅 |F| / 4096：線形表示", xlabel="周波数インデックス ky", ylabel="周波数インデックス kx")
    fig.colorbar(im, ax=axes[0,1], shrink=.85, label="振幅（DCで規格化）")

    im = axes[1,0].imshow(db, cmap="magma", vmin=-60, vmax=0,
                          interpolation="nearest", extent=extent)
    axes[1,0].set(title="同じFFT振幅：対数表示", xlabel="周波数インデックス ky", ylabel="周波数インデックス kx")
    fig.colorbar(im, ax=axes[1,0], shrink=.85, label="20 log10(|F| / 4096) [dB]")

    fine = np.linspace(-12, 12, 6001)
    denominator = WIDTH*np.sin(np.pi*fine/N)
    envelope = np.divide(np.sin(np.pi*fine*WIDTH/N), denominator,
                         out=np.ones_like(fine), where=np.abs(denominator)>1e-14)
    axes[1,1].plot(fine, np.abs(envelope), color="#9AA5B1", lw=1.2,
                   label="有限矩形の理論曲線")
    pick = np.abs(bins) <= 12
    axes[1,1].stem(bins[pick], normalized[center,pick], linefmt="#145DA0",
                   markerfmt="o", basefmt=" ", label="128点FFTのサンプル")
    axes[1,1].set(title="中心断面：kx = 0", xlabel="周波数インデックス ky",
                  ylabel="|F(0, ky)| / 4096", xlim=(-12.5,12.5), ylim=(-.035,1.08),
                  xticks=np.arange(-12,13,2))
    axes[1,1].grid(alpha=.22)
    axes[1,1].legend(loc="upper right", fontsize=10)
    fig.suptitle("128×128配列のFFT：sinc型の振幅スペクトル\nDC = 4096、DC 1点のパワーは全体の25%", fontsize=18)
    fig.savefig(OUTPUT_DIR/"centered_64_in_128_fft.png", dpi=180)
    plt.close(fig)

    np.save(OUTPUT_DIR/"input.npy", field)
    np.save(OUTPUT_DIR/"fft_shifted.npy", spectrum)
    np.save(OUTPUT_DIR/"amplitude_normalized.npy", normalized)
    report = dict(array_size=N, unit_square_width=WIDTH, nonzero_rows_and_columns=[start,start+WIDTH-1],
                  dc_amplitude=float(amplitude[center,center]), dc_spectral_power_fraction=float(dc_fraction),
                  frequency_step_cycles_per_metre=1/(N*PITCH),
                  normalized_center_section={str(k):float(normalized[center,center+k]) for k in range(0,9)},
                  amplitude_plot_normalization="divide by DC amplitude 4096",
                  logarithmic_display_floor_db=-60)
    (OUTPUT_DIR/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
    print(OUTPUT_DIR/"centered_64_in_128_fft.png")


if __name__ == "__main__":
    main()
