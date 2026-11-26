"""目標画像の読み込みと誤差計算に使う共通関数。"""

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image


ImageChannel = Literal["red", "grayscale"]
Normalization = Literal["mean", "max"] | None
DisplayMode = Literal["max", "clip"]


def load_target_intensity(
    image_path: str | Path,
    size: int,
    device: str | torch.device = "cpu",
    *,
    channel: ImageChannel = "red",
    normalization: Normalization = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """画像を正方形の光強度 Tensor として読み込む。

    Args:
        image_path: 読み込む画像のパス。
        size: 出力画像の1辺の画素数。
        device: Tensor を置くデバイス。
        channel: ``"red"`` はRGBのR、``"grayscale"`` は輝度値を使う。
        normalization: ``"mean"``、``"max"``、または正規化しない ``None``。
        eps: 0 除算を防ぐ小さな値。

    Returns:
        shape ``(size, size)``、dtype ``torch.float32`` の強度Tensor。
    """
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")

    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"target image not found: {image_path}")

    if channel == "red":
        image = Image.open(image_path).convert("RGB")
        image = image.resize((size, size), Image.Resampling.LANCZOS)
        image_np = np.asarray(image, dtype=np.float32)[..., 0] / 255.0
    elif channel == "grayscale":
        image = Image.open(image_path).convert("L")
        image = image.resize((size, size), Image.Resampling.LANCZOS)
        image_np = np.asarray(image, dtype=np.float32) / 255.0
    else:
        raise ValueError(
            f"channel must be 'red' or 'grayscale', got {channel!r}"
        )

    intensity = torch.tensor(
        image_np,
        dtype=torch.float32,
        device=device,
    )

    if normalization == "mean":
        intensity = intensity / (intensity.mean() + eps)
    elif normalization == "max":
        intensity = intensity / (intensity.max() + eps)
    elif normalization is not None:
        raise ValueError(
            "normalization must be 'mean', 'max', or None, "
            f"got {normalization!r}"
        )

    return intensity


def mean_squared_error(
    target: torch.Tensor,
    reconstruction: torch.Tensor,
) -> torch.Tensor:
    """目標画像と再生画像の MSE を返す。

    PyTorchの演算だけで計算するため、最適化中に使っても
    ``loss.backward()`` の勾配は保持される。
    """
    if target.shape != reconstruction.shape:
        raise ValueError(
            "target and reconstruction must have the same shape, "
            f"got {tuple(target.shape)} and {tuple(reconstruction.shape)}"
        )

    difference = reconstruction - target
    return torch.mean(torch.abs(difference) ** 2)


def prepare_intensity_for_display(
    image: np.ndarray | torch.Tensor,
    mode: DisplayMode = "clip",
) -> np.ndarray:
    img = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)

    if mode == "max":
        img = img / (img.max() + 1e-8)
    elif mode == "clip":
        pass
    else:
        raise ValueError(f"Invalid mode: {mode}")

    return np.clip(img, 0, 1)
