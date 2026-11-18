"""実験スクリプトの共通設定と出力先。"""

from pathlib import Path

import torch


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
