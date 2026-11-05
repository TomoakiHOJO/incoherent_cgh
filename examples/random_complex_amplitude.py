"""円形開口内の複素振幅がランダムな場合の伝搬例。"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.propagation import AngularSpectrum
from optics.experiment_utils import get_output_directory
from optics.image_utils import prepare_intensity_for_display
from optics.phase_utils import plot_phase, wrap_phase_tensor


# 1. 計算条件
N = 1024
PITCH = 10e-6
WAVELENGTH = 633e-9
APERTURE_RADIUS = 0.2e-3
PROPAGATION_DISTANCE = 0.10
PHASE_MAX = math.pi/1.1  # 位相のばらつきの最大値 [rad]
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)

cfg = SimpleNamespace(nx=N, ny=N, lambdas=WAVELENGTH)


# 2. 円形開口を作る
coordinate = (torch.arange(N) - N // 2) * PITCH
y, x = torch.meshgrid(coordinate, coordinate, indexing="ij")
aperture = x>=-10000


# 3. 円の内側にランダムな振幅と位相を与える
# 毎回同じ乱数が得られるように seed を固定する。
torch.manual_seed(0)

# 振幅を 0.7〜1.3 の範囲でばらつかせる。
random_amplitude = 0.7 + 0.6 * torch.rand(N, N)

# 位相を -PHASE_MAX〜PHASE_MAX [rad] の範囲でばらつかせる。
# PHASE_MAX = pi では位相がほぼ完全にランダムになる。
# pi / 4 などに小さくすると、一様な入力に近づく。
random_phase = wrap_phase_tensor(
    PHASE_MAX * (2.0 * torch.rand(N, N) - 1.0)
)

# 複素振幅 U = A exp(i phi)
# 開口の外側は aperture = 0 なので、複素振幅も 0 になる。
random_field = aperture * random_amplitude * torch.exp(1j * random_phase)

# 比較用：振幅 1、位相 0 の従来の入力。
uniform_field = aperture.to(torch.complex64)


# 4. 同じ伝搬器に2種類の入力を渡す
propagation = AngularSpectrum(
    cfg=cfg,
    z=PROPAGATION_DISTANCE,
    pitch_x=PITCH,
    pitch_y=PITCH,
)

uniform_output = propagation(uniform_field)
random_output = propagation(random_field)

# 光強度は複素振幅の絶対値の2乗。
uniform_intensity = torch.abs(uniform_output) ** 2
random_intensity = torch.abs(random_output) ** 2


# 5. 入力と伝搬後を簡単に表示する
coordinate_mm = coordinate.numpy() * 1e3
extent = [coordinate_mm[0], coordinate_mm[-1], coordinate_mm[0], coordinate_mm[-1]]

# 開口外の位相は意味を持たないので、表示時だけ NaN にする。
phase_for_display = torch.where(aperture, random_phase, torch.nan)

fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))

input_amplitude = prepare_intensity_for_display(
    torch.abs(random_field), mode="clip"
)
axes[0].imshow(input_amplitude, extent=extent, origin="lower", vmin=0, vmax=1)
axes[0].set_title("input amplitude")

plot_phase(
    axes[1],
    phase_for_display,
    title="input phase [rad]",
    extent=extent,
    origin="lower",
)

axes[2].imshow(
    prepare_intensity_for_display(uniform_intensity, mode="max"),
    extent=extent,
    origin="lower",
    cmap="inferno",
)
axes[2].set_title("uniform input: output")

axes[3].imshow(
    prepare_intensity_for_display(random_intensity, mode="max"),
    extent=extent,
    origin="lower",
    cmap="inferno",
)
axes[3].set_title("random input: output")

for ax in axes:
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylim(-0.8, 0.8)

fig.tight_layout()

output_path = OUTPUT_DIR / "random_complex_amplitude.png"
fig.savefig(output_path, dpi=150)
plt.show()
