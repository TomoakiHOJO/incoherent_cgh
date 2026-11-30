"""実験スクリプトの共通設定と出力先。"""

from math import cos, pi
from pathlib import Path

import torch


def scheduled_learning_rate(
    iteration: int,
    initial_lr: float,
    decay_iterations: int,
    *,
    use_schedule: bool,
) -> float:
    """Return the rate before a zero-based optimizer update.

    Cosine decay reaches zero at index decay_iterations - 1 and stays there.
    A one-update schedule uses initial_lr for its only update.
    """
    if iteration < 0:
        raise ValueError("iteration must be nonnegative")
    if not use_schedule:
        return initial_lr
    if decay_iterations < 1:
        raise ValueError("decay_iterations must be positive")
    if iteration == 0:
        return initial_lr
    if iteration >= decay_iterations - 1:
        return 0.0
    return 0.5 * initial_lr * (1 + cos(pi * iteration / (decay_iterations - 1)))


def coherent_adam_uses_fused(gradient_mode: str, device: torch.device | str) -> bool:
    """Use fused Adam for the coherent memory-priority CUDA runs."""
    return gradient_mode == "memory" and torch.device(device).type == "cuda"


def get_output_directory(
    project_root: str | Path,
    script_file: str | Path,
    *,
    output_root: str | Path = "outputs",
) -> Path:
    """``<output_root>/<実行スクリプト名>/`` を作って返す。

    output_root は project_root からの相対パス、または絶対パス。
    既存実験は既定の outputs、インコヒーレント実験は outputs_inc を使う。
    """
    output_directory = (
        Path(project_root) / output_root / Path(script_file).stem
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    return output_directory
