# CGH 実験の書き方とパラメータの変え方

既存の実験を試すときは、対応するコマンド引数か、スクリプト先頭の計算条件を変えます。自分で新しい比較を書くときは、実験条件だけを自分のファイルに置き、伝搬や最適化は `optics/` からインポートします。以下のコマンドはリポジトリ直下の WSL または macOS のシェルで実行します。

## コヒーレントの通常 ASM・全タイル・A・B・C

| 比較したい方式 | 起点にするファイル |
|---|---|
| 通常 ASM で全画面を学習 | [inverseA.py](../examples/inverseA.py) |
| 全タイル shifted ASM で全画面を学習 | [inverseAwithtile.py](../examples/inverseAwithtile.py) |
| A　固定格子から出力パッチを選ぶ | [inverseAwithtile_fixed_patch.py](../examples/inverseAwithtile_fixed_patch.py) |
| B　画面内に収まる出力パッチを選ぶ | [inverseAwithtile_random_patch.py](../examples/inverseAwithtile_random_patch.py) |
| C　画面端と重複する出力パッチも選ぶ | [inverseAwithtile_random_patch2.py](../examples/inverseAwithtile_random_patch2.py) |

たとえば C を試すなら `examples/inverseAwithtile_random_patch2.py` を同じフォルダの `my_coherent_c.py` にコピーし、上の方にある次の値を編集します。この例はサイズを落とした動作確認用です。

```python
DEVICE = "cpu"
N = 64
TILE_SIZE = 16
PATCH_SIZE = TILE_SIZE
MASK_DELTA_PIXELS = TILE_SIZE / 4
NUM_ITERS = 3
FULL_EVAL_INTERVAL = 1
SEED = 42
```

```bash
.venv/bin/python examples/my_coherent_c.py --gradient-mode direct
```

結果は既定で `outputs/my_coherent_c/` に入ります。同じコピーを別条件で使うときは、ファイル名か `OUTPUT_DIR` を変えて結果を分けます。C のスクリプトは `--gradient-mode` を受け付けます。サイズと距離はコピーの定数で変えます。

| 変えたいこと | 編集する値と意味 |
|---|---|
| 解像度・タイル長 | `N` は画面の一辺、`TILE_SIZE` は入力タイルの一辺です。パッチ実験では `N % TILE_SIZE == 0`、`PATCH_SIZE == TILE_SIZE` にします。 |
| 光学条件 | `Z` は伝搬距離、`PITCH` は画素ピッチ、`WAVELENGTH` は波長です。単位はメートルです。`0.03` は 30 mm、`10e-6` は 10 µm、`633e-9` は 633 nm です。 |
| マスク・FFT | `PAD_FACTOR`、`BANDLIMIT`、`MASK_TYPE`、`MASK_DELTA_PIXELS`、`NYQUIST_AVERAGE`。タイル長だけを比較する場合は、マスク半幅を固定するか `T / 4` のように連動させるかを条件として記録します。 |
| 学習と評価 | `NUM_ITERS`、`LR`、`INITIAL_PHASE`、`SEED`、`FULL_EVAL_INTERVAL`。A・B・C の既存コードでは `USE_LEARNING_RATE_SCHEDULE=False` で `LR` に固定し、`True` で `NUM_ITERS` 回目の更新時に0となるcosine減衰を使います。 |
| 目標画像 | `TARGET_IMAGE_PATH` を差し替えます。既存のコヒーレント例の目標強度は赤チャンネルを読み、平均・最大値の再正規化を行わない設定です。 |

A・B・C の精度を比較するときは、初期位相・目標・マスク・更新回数の設定を確認し、同じ全画面の評価器で MSE を測ります。全タイルの既存例に初期位相の設定を足す場合は、コピー側で [make_initial_phase](../optics/phase_utils.py) を使えます。C の学習損失は重複する画素の誤差和をパッチ全体の画素数で割るので、精度比較には全画面 MSE を使います。 [C の損失とパラメータ](../README.md#周囲にはみ出すランダムパッチ)

## 学習率の設定

[`examples/inverseA.py`](../examples/inverseA.py) を起点にする場合は、共通関数をインポートし、設定をファイル先頭に置きます。既存のAdam初期化では `lr=LR` を使い、ループの先頭で各パラメータグループにその反復の学習率を設定します。

```python
from optics.experiment_utils import scheduled_learning_rate

NUM_ITERS = 2000
LR = 0.05
USE_LEARNING_RATE_SCHEDULE = False

# 既存のAdam初期化とバッファ設定の後
for step in range(NUM_ITERS):
    rate = scheduled_learning_rate(
        step, LR, NUM_ITERS, use_schedule=USE_LEARNING_RATE_SCHEDULE,
    )
    for group in optimizer.param_groups:
        group["lr"] = rate
    loss = coherent_mse_step(
        optimizer, phi, log_amplitude, propagation, target_intensity, training_buffers,
        release_intermediates=gradient_mode == "memory", set_to_none=True,
    )
    # 既存の履歴記録
```

`True` なら反復0で `LR`、減衰期間の最後で0になります。1更新だけなら `LR` を使います。例えば8,000更新で0になる設定の途中を2,400更新で評価するときは、ループを2,400回とし、関数の第3引数には8,000を渡します。ログ上で更新回数を1始まりで数えるコードは、関数に `step - 1` を渡します。

旧段階減衰を有効にしていたパッチ実験を現在のコードで実行すると、`LR` からcosine減衰します。旧結果の厳密な再現には、その実験を実行した時点のコードと保存済み設定を使ってください。

## optics を呼び出して実験を一から書く

次を `examples/my_patch_experiment.py` に保存すると、小さい C 方式の学習を3回更新し、通常 ASM で全画面を評価できます。設定を先頭にまとめておくと、伝搬器の実装を編集せずに数値を変えられます。

```python
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from optics.coherent_inverse import optimize_single_patch
from optics.image_utils import load_target_intensity
from optics.patch_sampling import sample_grid_patch, sample_inside_patch, sample_overlapping_patch
from optics.propagation import AngularSpectrum
from optics.shifted_asm_patch import ShiftedASMPatchPropagator

N, T = 64, 16
Z, PITCH, WAVELENGTH = 0.03, 10e-6, 633e-9
SEED, STEPS, LR = 42, 3, 0.02
DEVICE = "cpu"
TARGET = Path("data/targets/pepper.tiff")
OUT = Path("outputs/my_patch_experiment")

settings = SimpleNamespace(
    N=N, PATCH_SIZE=T, DEVICE=DEVICE, INITIAL_PHASE="random", SEED=SEED,
    NUM_ITERS=STEPS, LR=LR, USE_LEARNING_RATE_SCHEDULE=False, FULL_EVAL_INTERVAL=1,
)
geometry = dict(field_size=N, tile_size=T, wavelength=WAVELENGTH, z=Z, pitch=PITCH,
                pad_factor=2, bandlimit=True, mask_type="soft",
                mask_delta_pixels=T / 4, nyquist_average=True)
METHOD, mode = "C", "direct"
samplers = {"A": sample_grid_patch, "B": sample_inside_patch, "C": sample_overlapping_patch}
allow_partial = METHOD == "C"

target = load_target_intensity(TARGET, N, DEVICE, channel="red", normalization=None)
patch = ShiftedASMPatchPropagator(patch_size=T, allow_partial=allow_partial, **geometry).to(DEVICE)
cfg = SimpleNamespace(nx=N, ny=N, lambdas=WAVELENGTH)
reference = AngularSpectrum(cfg, Z, PITCH, PITCH, pad_factor=2,
                            transfer_phase_dtype=torch.float32).to(DEVICE)

OUT.mkdir(parents=True, exist_ok=False)
phase, log_amplitude, patch_history, evaluation, image, mse = optimize_single_patch(
    settings, target, patch, reference,
    patch_sampler=samplers[METHOD], allow_partial=allow_partial, gradient_mode=mode,
)
np.save(OUT / "phase_unwrapped.npy", phase.detach().cpu().numpy())
np.save(OUT / "optimized_amplitude.npy", log_amplitude.detach().exp().cpu().numpy())
np.save(OUT / "reconstructed.npy", image.detach().cpu().numpy())
record = dict(settings=vars(settings), geometry=geometry, target=str(TARGET),
              method=METHOD, gradient_mode=mode, evaluation="full ASM, padding 2, float32 transfer phase",
              patch_history=patch_history, full_evaluation=evaluation, full_mse=mse.item())
(OUT / "run_config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
print(f"Full-screen ASM MSE = {mse.item():.6g}")
```

```bash
.venv/bin/python -m examples.my_patch_experiment
```

A・B の実験に切り替えるときは `METHOD` を `"A"` または `"B"` に変えます。原点を選ぶ関数と部分重複の設定も切り替わります。高速実装と省メモリ実装の照合には、帯域制限を有効にして `mode` を `"speed"` または `"memory"` に変えます。初期位相とパッチ列は同じ条件で再現できます。設定を変えるときは `OUT` に新しいフォルダを指定します。 [パッチの実装](../optics/coherent_inverse.py) · [原点の選び方](../optics/patch_sampling.py)

## 省メモリ・計算時間の計測で N と T を変える

現行の matched ベンチマークでは `--case N T` を繰り返すと複数条件を並べられます。コヒーレント比較は `--coherent` を付けて、CUDA と既存の in-place cuFFT バックエンドが使える環境で実行します。

```bash
.venv/bin/python example_inc/benchmark_matched_asm_memory.py \
  outputs/matched_coherent_t_comparison \
  --coherent --case 256 64 --case 256 32 --region 256 \
  --observation patch --warmups 1 --updates 3 \
  --method asm_gpu --method shifted_gpu --method shifted_ssd
```

- `--observation patch` は共通の格子整列パッチ、`--observation full` は全画面を損失に使います。C の部分重複を含む原点列を使う比較には、それに合わせた観測条件が必要です。
- `--region` はインコヒーレントの波面を再生成する領域の一辺です。`T` と `R` はどちらも `N` の約数にします。出力先には新しいフォルダを指定します。
- SSD の作業場所は `--scratch-parent` に既存のローカル WSL ディスク上のフォルダを指定できます。計測値は条件ごとの `result.json` と、全条件の `comparison.json` に入ります。
- CLI から切り替えられるのは `--help` に表示される項目です。このランナーのコヒーレントの距離と学習率は、`execute` 内で `ComparisonConfig` に渡す設定です。変更する場合はランナーのコピー側で設定します。

[matched 計測の実行ガイド](asm_memory_comparison_implementation.md) · [ランナーの設定](../example_inc/benchmark_matched_asm_memory.py)

## インコヒーレントの逆設計と間引き

通常の逆設計は、`example_inc/inverse_sampled_shifted_asm.py` から主要な条件を指定できます。次は CPU で小さく試す例です。

```bash
.venv/bin/python example_inc/inverse_sampled_shifted_asm.py \
  --device cpu --size 64 --tile-size 16 --steps 3 \
  --zh 0.03 --z1 0.05 --method-zh asm --method-z1 sampled_shifted \
  --train-wavefronts 2 --eval-wavefronts 3 \
  --train-batch-size 1 --eval-batch-size 1 \
  --patch-sampling random_partial --gradient-mode recompute \
  --target data/targets/pepper.tiff --output-dir outputs_inc/howto_patch_cpu
```

- `--zh` は振幅面から位相面、`--z1` は位相面からスクリーン1です。スクリーン2を追加する場合は `--z2` と `--target2`、必要に応じて `--method-z2` を指定します。
- 振幅と位相の学習率は `--lr-amplitude` と `--lr-phase` で指定します。既定は固定で各0.05です。`--lr-schedule cosine` を付けると、各初期値から `--steps` 回目の更新で0まで減衰します。1更新だけなら初期値を使います。
- 振幅上限は `--amplitude-max`、再現用の初期シードは `--seed` です。`--patch-sampling grid` で格子整列に変わります。
- 保存先には `run_config.json` と `loss_history.csv`、強度・ホログラムの `.npy`、`quality_metrics.json` が入ります。再構成の数値評価には保存した強度を使います。

第3章で**ホログラム面から残す入力タイルを変える**ときは、対応する研究用の入口を使います。

| 変えたいこと | 入り口と主な引数 |
|---|---|
| コヒーレントで残すタイル数 `k` | [study_coherent_phase_thinning.py](../examples/study_coherent_phase_thinning.py) の `--counts 8 4`。`--n` と `--tile` は `N = 4T` にします。 |
| コヒーレントで1更新あたりの独立マスク数 `B` | [study_coherent_mask_count.py](../examples/study_coherent_mask_count.py) の `--bs 2 4 8`、`--total-masks`。この比較は `B=2` を含めます。 |
| インコヒーレントで間引く面とタイル数 | [study_two_plane_u50.py](../example_inc/study_two_plane_u50.py) の `--cases phase_only amplitude_only both_planes`、`--k 4`、`--propagation asm` または `shifted`。このランナーは `N=256`、`T=64`、学習波面50枚の系列です。 |

これらの研究用 CLI は出力フォルダを最初の引数に取ります。ローカルだけで保存する場合は `--no-drive-copy` を付けます。引数の全一覧は、たとえば `.venv/bin/python example_inc/study_two_plane_u50.py --help` で確認できます。 [インコヒーレント実験の詳細](../example_inc/README.md)
