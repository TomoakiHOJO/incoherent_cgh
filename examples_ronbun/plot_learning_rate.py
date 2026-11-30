from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "examples_ronbun"
    / "compare_learning_rate"
)

fig, ax = plt.subplots(figsize=(9, 6))

for folder in sorted(RESULT_DIR.iterdir()):

    csv_path = folder / "optimization_history.csv"

    if not csv_path.is_file():
        continue

    # CSVの読み込み
    history = np.genfromtxt(
        csv_path,
        delimiter=",",
        names=True,
    )

    steps = history["step"]
    loss = history["loss"]

    # 固定学習率は実線、cosine減衰は破線
    linestyle = (
        "--" if folder.name.startswith("cosine")
        else "-"
    )

    ax.plot(
        steps,
        loss,
        label=folder.name,
        linestyle=linestyle,
    )

ax.set_xlabel("Iteration")
ax.set_ylabel("MSE")
ax.set_yscale("log")
ax.set_title("Learning rate comparison")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

fig.savefig(
    RESULT_DIR / "learning_rate_comparison.png",
    dpi=300,
)

plt.show()