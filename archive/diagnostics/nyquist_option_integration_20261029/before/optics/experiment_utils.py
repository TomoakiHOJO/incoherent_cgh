"""実験スクリプトの出力先を管理する共通関数。"""

from pathlib import Path


def get_output_directory(
    project_root: str | Path,
    script_file: str | Path,
) -> Path:
    """``outputs/<実行スクリプト名>/`` を作って返す。"""
    output_directory = (
        Path(project_root) / "outputs" / Path(script_file).stem
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    return output_directory
