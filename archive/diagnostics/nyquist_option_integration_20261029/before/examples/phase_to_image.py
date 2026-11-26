"""保存された位相ホログラムを読み込み、指定したzまで順伝搬させる。

実行例:
    python examples/phase_to_image.py \
        outputs/inverseAandB/phase_hologram.npy 0.10

引数を省略した場合:
    phase file = outputs/inverseAandB/phase_hologram.npy
    z          = 0.101 m
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from optics.propagation import AngularSpectrum
from optics.image_utils import prepare_intensity_for_display
from optics.phase_utils import wrap_phase


# inverseA.py / inverseAandB.py で使った値と揃える。
PITCH = 10e-6        # 1画素の大きさ [m]
WAVELENGTH = 633e-9  # 波長 [m]


# -----------------------------------------------------------------------------
# 1. 位相ファイルと伝搬距離 z を引数から受け取る
# -----------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="phase_hologram.npy を読み込んで順伝搬させる"
)
parser.add_argument(
    "phase_path",
    type=Path,
    nargs="?",
    default=PROJECT_ROOT / "outputs" / "inverseAandB" / "phase_hologram.npy",
    help="位相ホログラム .npy のパス",
)
parser.add_argument(
    "z",
    type=float,
    nargs="?",
    default=0.101,
    help="伝搬距離 [m]",
)
args = parser.parse_args()


# -----------------------------------------------------------------------------
# 2. .npy から位相 phi を読み込む
# -----------------------------------------------------------------------------
phase_np = wrap_phase(np.load(args.phase_path, allow_pickle=False))

if phase_np.ndim != 2:
    raise ValueError(f"位相は2次元である必要があります: shape={phase_np.shape}")

phase = torch.tensor(phase_np, dtype=torch.float32)
nx, ny = phase.shape

print(f"phase file: {args.phase_path}")
print(f"phase shape: {phase.shape}")
print(f"z: {args.z} m")


# -----------------------------------------------------------------------------
# 3. 位相 phi を複素振幅 exp(i phi) に変換する
# -----------------------------------------------------------------------------
# 位相型SLMなので、振幅は全画素で1とする。
field_at_slm = torch.exp(1j * phase)


# -----------------------------------------------------------------------------
# 4. 指定した z まで順伝搬させる
# -----------------------------------------------------------------------------
cfg = SimpleNamespace(nx=nx, ny=ny, lambdas=WAVELENGTH)

propagation = AngularSpectrum(
    cfg=cfg,
    z=args.z,
    pitch_x=PITCH,
    pitch_y=PITCH,
)

field_at_screen = propagation(field_at_slm)
intensity = torch.abs(field_at_screen) ** 2


# -----------------------------------------------------------------------------
# 5. 最大値で1に正規化して imshow する
# -----------------------------------------------------------------------------
intensity_for_display = prepare_intensity_for_display(intensity, mode="max")

plt.figure(figsize=(5, 5))
plt.imshow(
    intensity_for_display,
    cmap="Reds",
    vmin=0.0,
    vmax=1.0,
)
plt.title(f"Reconstructed intensity at z = {args.z:g} m")
plt.axis("off")
plt.tight_layout()
plt.show()
