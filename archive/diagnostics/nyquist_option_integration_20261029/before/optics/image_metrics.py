"""Image-quality metrics for target and reconstructed light intensities."""

import math

import numpy as np
import torch
from skimage.metrics import structural_similarity


def _as_float64_image(image, name):
    if isinstance(image, torch.Tensor):
        if torch.is_complex(image):
            raise ValueError(f"{name} must be a real-valued intensity image")
        array = image.detach().to(device="cpu", dtype=torch.float64).numpy()
    else:
        array = np.asarray(image)
        if np.iscomplexobj(array):
            raise ValueError(f"{name} must be a real-valued intensity image")
        array = np.asarray(array, dtype=np.float64)

    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D grayscale image, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or Inf")
    return array


def compute_image_metrics(target, reconstructed, data_range=1.0):
    """Compute MSE, PSNR, and mean local SSIM in float64 precision.

    The input intensity scale is preserved. No clipping or normalization is
    applied to either image.
    """
    target_array = _as_float64_image(target, "target")
    reconstructed_array = _as_float64_image(
        reconstructed, "reconstructed"
    )

    if target_array.shape != reconstructed_array.shape:
        raise ValueError(
            "target and reconstructed must have the same shape, "
            f"got {target_array.shape} and {reconstructed_array.shape}"
        )
    if target_array.shape[0] < 11 or target_array.shape[1] < 11:
        raise ValueError("each image dimension must be at least 11 pixels")
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be a positive finite number")

    difference = target_array - reconstructed_array
    mse = float(np.mean(np.square(difference), dtype=np.float64))
    psnr = (
        math.inf
        if mse == 0.0
        else float(10.0 * np.log10(float(data_range) ** 2 / mse))
    )
    ssim = float(
        structural_similarity(
            target_array,
            reconstructed_array,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
            win_size=11,
            data_range=float(data_range),
            channel_axis=None,
        )
    )

    return {"mse": mse, "psnr": psnr, "ssim": ssim}


def compute_intensity_statistics(image):
    """Return min, max, and mean without changing the intensity scale."""
    array = _as_float64_image(image, "image")
    return {
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean(dtype=np.float64)),
    }


def json_safe_number(value):
    """Convert a metric to a standards-compliant JSON scalar."""
    value = float(value)
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    if math.isnan(value):
        return "NaN"
    return value
