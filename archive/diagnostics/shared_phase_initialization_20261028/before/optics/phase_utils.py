"""phase-only ホログラムの折り返し、表示、保存に使う共通関数。"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch


PHASE_TICKS = [0.0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]
PHASE_TICK_LABELS = ["0", "π/2", "π", "3π/2", "2π"]


def wrap_phase(phase: np.ndarray | torch.Tensor) -> np.ndarray:
    """位相を NumPy 配列の ``[0, 2π)`` に折り返す。"""
    if isinstance(phase, torch.Tensor):
        phase_np = phase.detach().cpu().numpy()
    else:
        phase_np = np.asarray(phase)

    return np.mod(phase_np, 2 * np.pi)


def wrap_phase_tensor(phase: torch.Tensor) -> torch.Tensor:
    """Tensor の位相を勾配を保ったまま ``[0, 2π)`` に折り返す。"""
    return torch.remainder(phase, 2 * torch.pi)


def wrap_phase_in_place_(phase: torch.Tensor) -> torch.Tensor:
    """最適化対象の位相を ``[0, 2π)`` にその場で折り返す。"""
    with torch.no_grad():
        phase.remainder_(2 * torch.pi)
    return phase


def plot_phase(
    ax,
    phase: np.ndarray | torch.Tensor,
    *,
    title: str = "Phase [rad]",
    colorbar: bool = True,
    **imshow_kwargs,
):
    """位相を循環カラーマップと位相目盛で表示する。"""
    phase_wrapped = wrap_phase(phase)
    image = ax.imshow(
        phase_wrapped,
        cmap="twilight",
        vmin=0.0,
        vmax=2 * np.pi,
        **imshow_kwargs,
    )
    ax.set_title(title)

    if colorbar:
        phase_colorbar = ax.figure.colorbar(
            image,
            ax=ax,
            ticks=PHASE_TICKS,
            shrink=0.82,
        )
        phase_colorbar.ax.set_yticklabels(PHASE_TICK_LABELS)
        phase_colorbar.set_label("Phase [rad]")

    return image


def save_phase_hologram(
    phase: np.ndarray | torch.Tensor,
    npy_path: str | Path,
    preview_path: str | Path,
    *,
    title: str = "Phase hologram",
    dpi: int = 150,
) -> np.ndarray:
    """位相を ``[0, 2π)`` の .npy と循環色のプレビューで保存する。"""
    npy_path = Path(npy_path)
    preview_path = Path(preview_path)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    phase_wrapped = wrap_phase(phase)
    np.save(npy_path, phase_wrapped)

    figure, axis = plt.subplots(figsize=(6, 5))
    plot_phase(axis, phase_wrapped, title=title)
    axis.set_xlabel("x pixel")
    axis.set_ylabel("y pixel")
    figure.tight_layout()
    figure.savefig(preview_path, dpi=dpi)
    plt.close(figure)

    return phase_wrapped
