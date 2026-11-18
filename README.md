# incoherent_cgh

光の伝搬を PyTorch で計算するための小さなプロジェクトです。

インコヒーレント光の新しい実験は [`example_inc/`](example_inc/README.md) にまとめています。
①の通常ASMによる、画素ごとの振幅・位相ホログラムの同時最適化は
`python example_inc/inverse_asm.py` で実行できます。

インコヒーレント実験では **Zh=振幅面→位相面、Z1/Z2=位相面→スクリーン1/2** に統一しています。
各区間の通常ASM／shifted ASMを独立に選べます。出力パッチの確率的サンプリングは
`example_inc/inverse_sampled_shifted_asm.py` から実行できます。2面目は `--z2` で有効になります。

- `optics/propagation.py`: 角スペクトル法とフーリエ変換レンズ
- `optics/incoherent.py`: 通常ASM／タイルshifted ASMの2ホログラム順モデル、保存ホログラム読込、ランダム波面生成、制約付き更新、分割評価
- `example_inc/tiled_shifted_asm.py`: 保存済みの画素ごとの振幅・位相を使い、インコヒーレント光で通常ASMとタイルshifted ASMを比較
- `example_inc/inverse_shifted_asm.py`: 両区間をタイルshifted ASMで伝播し、画素ごとの振幅・位相を同時最適化
- `example_inc/inverse_sampled_shifted_asm.py`: スクリーンの出力パッチを確率的に選ぶ逆問題。Zh/Z1/Z2の方法を混在指定可能
- `optics/incoherent_experiment.py`: インコヒーレント逆問題の共通引数・条件検証・結果保存
- `optics/image_utils.py`: 目標強度画像の読み込み、MSE、表示用正規化
- `optics/phase_utils.py`: 初期位相の生成、位相の折り返し、循環色表示、保存
- `optics/experiment_utils.py`: コードごとの出力フォルダ作成
- `examples/forward_propagation.py`: 円形開口を通った光の自由空間伝搬例
- `examples/random_complex_amplitude.py`: 開口内の振幅と位相がばらつく場合の伝搬例
- `examples/phase_to_image.py`: 保存した位相ホログラムを任意の z まで順伝搬させる例
- `outputs/<コード名>/`: コードごとに分けた実行結果の保存先
- `outputs_inc/<コード名>/`: `example_inc/` のインコヒーレント光の実験結果

## 実行方法

```bash
python -m pip install -r requirements.txt
python examples/forward_propagation.py
python examples/random_complex_amplitude.py
python examples/phase_to_image.py outputs/inverseAandB/phase_hologram.npy 0.10
```

たとえば順伝搬の結果は
`outputs/forward_propagation/circular_aperture_propagation.png` に保存されます。
伝搬距離、開口半径、波長などは `examples/forward_propagation.py` の先頭にある
`DISTANCES`、`APERTURE_RADIUS`、`WAVELENGTH` を直接書き換えて変更できます。

通常ASMのコヒーレント最適化では、`examples/inverseA.py --gradient-mode memory` で
FFT・伝達関数との積・IFFTの作業バッファを再利用できます。固定の伝達関数を使う一階の随伴を計算し、
全画面のMSEでAdamを更新します。既定の `direct` は通常の自動微分を使います。
`run_config.json` にモードとFFTバックエンドを保存します。

## 目標画像と MSE の共通関数

```python
from optics.image_utils import load_target_intensity, mean_squared_error

target = load_target_intensity(
    "data/targets/target_A.png",
    size=256,
    device="cpu",
    channel="red",
    normalization="mean",
)

loss = mean_squared_error(target, reconstructed_intensity)
```

`normalization` は `"mean"`、`"max"`、`None` から選べます。
`mean_squared_error` は PyTorch の計算グラフを保つため、最適化用の loss にも使えます。

## 表示用の強度正規化

```python
from optics.image_utils import prepare_intensity_for_display

# 画像ごとに最大値が1になるよう正規化する。
image_for_display = prepare_intensity_for_display(image, mode="max")

# 正規化せず、0未満を0、1より大きい値を1にクリップする。
image_for_display = prepare_intensity_for_display(image, mode="clip")
```

この関数は表示専用です。最適化や MSE に使う元の強度は変更しません。

## 初期位相の生成

```python
from optics.phase_utils import make_initial_phase

INITIAL_PHASE = "random"  # "random" または "zero"
SEED = 42
phi = torch.nn.Parameter(
    make_initial_phase(N, DEVICE, INITIAL_PHASE, seed=SEED)
)
```

`"zero"` は全画素0、`"random"` は `[0, 2π)` の一様乱数です。
戻り値は `(N, N)` の `torch.float32` Tensorです。同じseedなら同じ位相が生成され、
グローバルな乱数状態は変えません。
`examples/inverseA.py`、`inverseAwithtile_random_patch.py`、`inverseAwithtile_fixed_patch.py`
は先頭の `INITIAL_PHASE` と `SEED` で選択できます。実行条件は `run_config.json` に保存します。

## 周囲にはみ出すランダムパッチ

`examples/inverseAwithtile_random_patch2.py` は、既存のrandom patchの最適化・
全体評価・保存処理を再利用し、画素ごとの選択確率を均一にする版です。

- 原点を各軸 `1-PATCH_SIZE` から `N-1` までの整数から一様に選択。
  N=256、パッチ64なら `-63`〜`255`（両端を含む）です。
- 選択した原点のまま64×64へshifted ASM伝播し、目標画像と重なる部分だけを評価。
- 損失は有効部分の二乗誤差和を**常に `PATCH_SIZE**2` で割る**方式です。
  目標画像外の画素は損失に含めません。
- `INITIAL_PHASE`、`SEED`、マスクなどはexample先頭で選択でき、
  保存先は `outputs/inverseAwithtile_random_patch2/` です。

各画素の包含確率は `(PATCH_SIZE / (N + PATCH_SIZE - 1))**2` で等しくなります。
固定分母のpatch lossと全体MSEは尺度が異なります。仮に同じ画素の予測がパッチ原点に
依存しなければ、期待patch lossは `N**2 / (N+PATCH_SIZE-1)**2` 倍の全体MSEです。
実際のshifted ASMではパッチ原点によって伝播結果が変わり得るため、両者の一致は保証しません。

パッチ伝播の `allow_partial=True` でこの原点範囲を許可します。
既定はFalseで、従来のrandom/fixed patchは画像内のパッチを使います。
損失関数は `optics.image_utils.overlapping_patch_mse` です。

## コヒーレント光のパッチ勾配を再計算する方法

`--gradient-mode recompute` を指定すると、出力パッチへの入力タイルの寄与を
計算グラフなしで合成し、その後に入力タイルごとの伝播を再計算して勾配を蓄積します。
各タイルの伝達関数は都度生成します。`--gradient-mode recompute-base-cache` を指定すると、
シフトなし・マスク適用前の伝播項 `H0` を1枚保持し、各タイルの線形位相とマスクを都度計算します。
このモードでは帯域制限を有効にしてください。

```bash
.venv/bin/python examples/inverseAwithtile_random_patch2.py --gradient-mode recompute-base-cache
.venv/bin/python examples/benchmark_patch_recompute_gpu.py --include-base-cache \
  --output outputs/patch-recompute-2048-t512 --size 2048 --tile-size 512 --updates 100
```

CUDAベンチマークは、固定格子から選ぶA方式と境界をまたぐC方式それぞれで、
通常の自動微分、全伝達関数を保持する再計算、キャッシュなしの再計算を同じ初期値・パッチ列で比較します。
`--include-base-cache` を付けると `H0` を1枚保持する再計算も比較します。
`--target` で入力画像を指定できます。各更新の計測値を `updates.csv` に、
順伝播・逆伝播・Adamの平均時間とPyTorchの最大割り当てGPUメモリを `gpu_summary.json` に記録します。

C方式で `--gradient-mode memory` と `--gradient-mode speed` を明示的に選べます。
どちらも通常ASMと伝播位相をfloat32に揃え、伝達関数と波面はcomplex64を使います。
パッチ用の帯域制限マスクもfloat32で計算します。
パッチのサンプリングと損失、1更新あたりの勾配の集計範囲、全画面評価の経路は共通です。

- `memory` は `H0` だけをキャッシュし、入力タイルごとに再伝播して随伴を計算します。
  タイル専用の伝達関数は逆伝播で上書きします。固定の伝達関数に対する1回の一階微分に対応します。
  CUDAではcuFFTが利用できる場合に入出力アドレスを共有します。CPUなどではPyTorchの `out=` に
  フォールバックし、FFT内部の一時割り当てはバックエンドに依存します。
- `speed` は選択パッチへの伝達関数を全入力タイル分保持し、直接自動微分します。

新しい2モードは帯域制限が有効なコヒーレント光のパッチ最適化用です。
`run_config.json` に選択モード、パッチのマスク精度、随伴FFTのバックエンドを保存します。

## コヒーレント光の全タイル省メモリ最適化

```bash
.venv/bin/python examples/inverseAwithtile_sequential.py --gradient-mode memory --seed 42
```

全出力タイルを1枚ずつ合成し、各タイルのMSEを全画面に占める画素割合で重み付けして
その場で逆伝播します。全タイルの勾配を積算してからAdamを1回更新します。
伝播にはC方式と同じインプレースFFTと基準伝達関数キャッシュを使います。
最終評価では出力強度をタイルごとに保存用の全画面に書き込みます。
既定の `direct` は全画面を組み立てる逐次伝播です。

## 2平面のパッチ最適化

次の3つは、対応する1平面版のパッチ選択・初期値・マスク設定を引き継いだ2平面版です。

- `examples/inverseAandBwithtile_random_patch.py`: 画像内の任意の整数座標から選択。
- `examples/inverseAandBwithtile_fixed_patch.py`: 重ならないタイル格子から選択。
- `examples/inverseAandBwithtile_random_patch2.py`: 画像外にはみ出すパッチも含めて選択。

A面は `Z_A=0.03` m の `pepper.tiff`、B面は `Z_B=0.05` m の `mandrill.tiff` です。
各ファイル先頭の `SHARED_PATCH_ORIGIN` で面間のパッチ位置を選べます。
`True`（既定）では各反復で同じパッチ原点を両面に使い、`False` では各面の原点を独立に選びます。
独立選択でも偶然同じ位置になる場合があります。乱数は `SEED` で再現できます。
どちらも `loss_A + loss_B` をAdamで最小化します。
位相と全画素共通の振幅は両面で共有し、目標強度の平均正規化は行いません。
random_patch2では各面とも画像と重なる部分だけを評価し、分母は常に `PATCH_SIZE**2` です。

```bash
python examples/inverseAandBwithtile_random_patch.py
python examples/inverseAandBwithtile_fixed_patch.py
python examples/inverseAandBwithtile_random_patch2.py
```

実験条件は各ファイル先頭で変更できます。3種類の初期値やマスク設定はそれぞれの
1平面版に対応しているため、手法間で比較するときは条件を揃えてください。
実行前・`FULL_EVAL_INTERVAL`反復ごと・最終更新後に両面を全体評価します。
保存先は `outputs/<コード名>/` で、共通の位相・振幅、`reconstructed_A.npy`、
`reconstructed_B.npy`、両面の比較画像、面別・合計の損失履歴、品質指標と実行条件を保存します。
合計損失は面別MSEの和で、2面の平均ではありません。
`run_config.json` に位置の共有設定、`patch_history.csv` に各面の原点
（`patch_top_A`、`patch_left_A`、`patch_top_B`、`patch_left_B`）を記録します。
従来の `patch_top`、`patch_left` 列はA面の原点として残しています。

## 位相の保存と表示

```python
from optics.phase_utils import plot_phase, save_phase_hologram

phase = save_phase_hologram(
    phase,
    "outputs/example/phase_hologram.npy",
    "outputs/example/phase_hologram_preview.png",
)

plot_phase(ax, phase, title="Phase hologram")
```

保存時には位相を `[0, 2π)` に折り返します。プレビューには0と2πが同じ色に
なる循環カラーマップ `twilight` と、ラジアン表記のカラーバーを使います。

共通関数のテストは次で実行できます。

```bash
python -m unittest discover -s tests
```

## Shifted ASMの周波数マスク

`optics/shifted_asm.py` の `shifted_asm_bandlimit_mask`、`shifted_asm_tile`、
`tiled_shifted_asm`、`TiledShiftedAngularSpectrum` は、次の引数を受け取ります。
逐次伝播・パッチ伝播・随伴・手動勾配にも同じ設定を渡せます。

| `mask_type` | 処理 | 使用する追加引数 |
|---|---|---|
| `"hard"`（既定） | 各軸の帯域内1、境界の値を選択、帯域外0 | `boundary_weight=0 / 0.5 / 1` |
| `"soft"` | 元の境界を中心に、1から0へ滑らかに遷移。境界は1/2 | `mask_delta_pixels` |
| `"inward"` | 元の帯域内だけで減衰し、元の境界から外側は0 | `mask_delta_pixels` |

`boundary_weight` は**各軸**の重みです。例えば `0.5` を選ぶと、片方の境界で1/2、
両方の境界で1/4になります。`0` は境界を除外する `<`、`1` は境界を含む `<=` に対応します。
引数を省略すると、これまでと同じ `mask_type="hard", boundary_weight=0.5` です。

```python
from optics.shifted_asm import TiledShiftedAngularSpectrum

propagation = TiledShiftedAngularSpectrum(
    field_size=256,
    tile_size=64,
    wavelength=633e-9,
    z=0.03,
    pitch=10e-6,
    pad_factor=2,
    bandlimit=True,
    mask_type="soft",
    mask_delta_pixels=16,
)
output_field = propagation(input_field)
```

マスクの座標は、従来どおり `g_x = shift_x - z*fx/fz` と `g_y = shift_y - z*fy/fz`。
各軸で重みを作って掛け合わせるため、矩形近似へ置き換える処理ではありません。
`mask_delta_pixels` の既定値は16で、FFTの周波数番号ではなく **位相勾配 / pitch の画素相当の半幅**です。
`delta = mask_delta_pixels * pitch`、元の境界を `S = fft_size * pitch / 2` とすると、
softは `S-delta`〜`S+delta`、inwardは `S-2*delta`〜`S` で遷移します。
どちらも実験コードと同じraised-cosine型です。幅は正の有限値を指定します。
幅が非常に大きい場合（softはdelta>S、inwardは2delta>S）は、減衰が中心まで達します。

softは元の境界の外側も弱く通します。inwardは元の境界に乗るDCも0にするため、
両者は明るさについて同じ処理ではありません。soft/inwardでは `boundary_weight` は使いません。
`bandlimit=False` の場合はマスク設定を使わず、従来どおり伝搬可能な成分だけを通します。
一括モデルの伝達関数は生成時に固定するので、設定を変更するときはモデルを生成し直してください。

`examples/inverseAwithtile_fixed_patch.py`、`inverseAwithtile_random_patch.py` と手動勾配版などは、
先頭の次の設定を変更して選択できます。パッチ学習と全体評価に同じ設定を渡し、
パッチ実験の `run_config.json` にも保存します。

```python
MASK_TYPE = "soft"          # "hard", "soft", "inward"
BOUNDARY_WEIGHT = 0.5        # hardの境界重み
MASK_DELTA_PIXELS = 16.0    # soft / inwardの遷移半幅
```

out-of-coreの順伝播・逆問題の実行コードでは、コマンドラインからも選べます。

```bash
python examples/tiled_shifted_asm_out_of_core.py --mask-type soft --mask-delta-pixels 16
python examples/tiled_shifted_asm_out_of_core.py --mask-type hard --boundary-weight 1
python examples/inverseAwithtile_out_of_core.py --mask-type inward --mask-delta-pixels 2
```
