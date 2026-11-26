"""円形開口を通った光を、角スペクトル法で伝搬させる例。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import torch

# examples フォルダから直接実行したときに、optics を読み込めるようにする。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.propagation import AngularSpectrum
from optics.experiment_utils import get_output_directory
from optics.image_utils import prepare_intensity_for_display


# -----------------------------------------------------------------------------
# 1. 計算条件を決める
# -----------------------------------------------------------------------------
N = 1024                  # x, y 方向の画素数
PITCH = 10e-6             # 1画素の大きさ [m]
WAVELENGTH = 633e-9       # 波長 [m]
APERTURE_RADIUS = 0.2e-3  # 円形開口の半径 [m]
DISTANCES = [0.0, 0.05, 0.10, 0.15]  # 観察する伝搬距離 [m]
OUTPUT_DIR = get_output_directory(PROJECT_ROOT, __file__)


# AngularSpectrum は cfg.nx, cfg.ny, cfg.lambdas を参照する。
# SimpleNamespace を使うと、必要な値だけを持つ簡単な cfg を作れる。
cfg = SimpleNamespace(nx=N, ny=N, lambdas=WAVELENGTH)


# -----------------------------------------------------------------------------
# 2. 入力光を作る
# -----------------------------------------------------------------------------
# 計算領域の中心が x = y = 0 になる座標を作る。
coordinate = (torch.arange(N) - N // 2) * PITCH
y, x = torch.meshgrid(coordinate, coordinate, indexing="ij")

# 円の内側を振幅 1、外側を振幅 0 とする。
# 光の電場は複素数で扱うため complex64 に変換する。
field_at_aperture = (
    x**2 + y**2 <= APERTURE_RADIUS**2
).to(torch.complex64)


# -----------------------------------------------------------------------------
# 3. 既存の AngularSpectrum を使って伝搬させる
# -----------------------------------------------------------------------------
intensities = []

for z in DISTANCES:
    if z == 0.0:
        # z = 0 は開口面そのもの。
        propagated_field = field_at_aperture
    else:
        # 伝搬距離 z に対応する伝搬器を作る。
        propagation = AngularSpectrum(
            cfg=cfg,
            z=z,
            pitch_x=PITCH,
            pitch_y=PITCH,
        )

        # nn.Module と同じように、入力電場を渡すだけで伝搬後の電場が得られる。
        propagated_field = propagation(field_at_aperture)

    # カメラで観測される強度は、複素振幅の絶対値の2乗。
    intensity = torch.abs(propagated_field) ** 2
    intensities.append(intensity)


# -----------------------------------------------------------------------------
# 4. 計算結果を簡単に確認する
# -----------------------------------------------------------------------------
coordinate_mm = coordinate.numpy() * 1e3
extent = [
    coordinate_mm[0],
    coordinate_mm[-1],
    coordinate_mm[0],
    coordinate_mm[-1],
]

fig, axes = plt.subplots(1, len(DISTANCES), figsize=(14, 3.5))

for ax, z, intensity in zip(axes, DISTANCES, intensities):
    # 距離ごとに最大値で1にして、模様を見やすくする。
    image = prepare_intensity_for_display(intensity, mode="max")
    ax.imshow(image, extent=extent, origin="lower", cmap="inferno")
    ax.set_title(f"z = {z:.2f} m")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_xlim(-0.8, 0.8)
    ax.set_ylim(-0.8, 0.8)

fig.tight_layout()

output_path = OUTPUT_DIR / "circular_aperture_propagation.png"
fig.savefig(output_path, dpi=150)
plt.show()
