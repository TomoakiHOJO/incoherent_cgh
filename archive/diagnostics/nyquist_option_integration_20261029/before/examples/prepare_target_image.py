import matplotlib.pyplot as plt
import sys
from pathlib import Path


# -----------------------------------------------------------------------------
# 1. パスの設定
# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_PATH = PROJECT_ROOT / "data" / "targets" / "target_A.png"

from optics.image_utils import (
    load_target_intensity,
    prepare_intensity_for_display,
)


# -----------------------------------------------------------------------------
# 2. 共通関数で画像を読み込む
# -----------------------------------------------------------------------------
N = 1024

target_intensity = load_target_intensity(
    IMAGE_PATH,
    size=N,
    channel="grayscale",
    normalization=None,
)

# -----------------------------------------------------------------------------
# 3. 確認
# -----------------------------------------------------------------------------
print("shape:", target_intensity.shape)
print("dtype:", target_intensity.dtype)
print("min:", target_intensity.min().item())
print("max:", target_intensity.max().item())


# -----------------------------------------------------------------------------
# 4. 表示
# -----------------------------------------------------------------------------
target_for_display = prepare_intensity_for_display(
    target_intensity,
    mode="max",
)

plt.imshow(target_for_display, cmap="gray", vmin=0, vmax=1)
plt.colorbar(label="Target intensity")
plt.title("Target intensity")
plt.xlabel("x pixel")
plt.ylabel("y pixel")

plt.show()
