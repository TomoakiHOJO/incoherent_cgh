# incoherent_cgh

光の伝搬と CGH の逆設計を PyTorch で計算する研究リポジトリです。

- **実験コードを自分で書く・パラメータを変える**ときは [CGH 実験の手引き](docs/experiment_coding_guide.md)。
- **実装を調べる・再利用する**ときは [optics の実装案内](optics/README.md)。
- **実験条件や実行コマンドを探す**ときは [実験の入口](PROJECT_MAP.md)。

インコヒーレント光の実験条件とコマンドは [インコヒーレント光の実験](#インコヒーレント光の実験) を参照してください。
①の通常ASMによる、画素ごとの振幅・位相ホログラムの同時最適化は
`python example_inc/inverse_asm.py` で実行できます。

インコヒーレント実験では **Zh=振幅面→位相面、Z1/Z2=位相面→スクリーン1/2** に統一しています。
各区間の通常ASM／shifted ASMを独立に選べます。出力パッチの確率的サンプリングは
`example_inc/inverse_sampled_shifted_asm.py` から実行できます。2面目は `--z2` で有効になります。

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

学習率は固定または初期値から0へのcosine減衰を選べます。通常ASMの実験に切り替えを追加する手順は [学習率の設定](docs/experiment_coding_guide.md#学習率の設定) を参照してください。

## 実験結果の管理

実験はローカルで実行し、完了するたびに [Google Drive の `experiments/`](https://drive.google.com/drive/folders/1JEm2ae3GysXPW_YVwdJ1AvNjhZq6Sv1I) に `YYYY-MM-DD_実験名` のフォルダを作り、確定した結果と実験条件をまとめて保存します。WSLからコピーする場合は、[実験結果の保存先](PROJECT_CONTEXT.md#environment-and-storage-locations) が実際にマウントされていることを確認します。

- **結果**：集計表、最終図・再構成画像、図の再作成や数値の確認に必要な評価履歴を保存します。
- **実験条件**：使用した設定ファイルと実行コマンドを保存します。シード、Gitコミット、実行環境・主要なライブラリのバージョンも記録し、未コミットの変更を使った場合は該当差分かソースのハッシュを添えます。
- **保存の確認**：アップロード後にDrive側でファイルを確認します。同じ実験の追加図は元の実験フォルダに、別条件での再実行は別フォルダに保存します。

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

旧 out-of-core の順伝播・逆問題は [archive](archive/README.md) にあります。再現時はコマンドラインからマスクを選べます。

```bash
python archive/examples/tiled_shifted_asm_out_of_core.py --mask-type soft --mask-delta-pixels 16
python archive/examples/tiled_shifted_asm_out_of_core.py --mask-type hard --boundary-weight 1
python archive/examples/inverseAwithtile_out_of_core.py --mask-type inward --mask-delta-pixels 2
```

## インコヒーレント光の実験

光学モデルや推定・評価の共通実装は [optics の実装案内](optics/README.md) から探せます。この文書は実験の設定と実行方法を案内します。

### 距離と光学系

| 表記 | 区間 | CLI | Python引数 |
|---|---|---|---|
| Zh | 振幅面→位相面 | `--zh` | `zh` |
| Z1 | 位相面→スクリーン1 | `--z1` | `z1` |
| Z2 | 位相面→スクリーン2 | `--z2` | `z2` |

両スクリーンは同じ位相面から分岐します。スクリーン2はスクリーン1を経由しません。
`Z2=None`（`--z2`未指定）なら1面です。既定値はZh=0.03 m、Z1=0.05 mです。
2面にする場合はZ2の距離を指定します。目標2の既定画像はmandrillです。

旧コードの `z1`（振幅面→位相面）は現在のZh、旧`z2`は現在のZ1に対応します。
同じ1面条件を指定する新しいCLIは `--zh 0.03 --z1 0.05` です。
新しい設定ファイルは `geometry_schema=2` と `Zh`、`Z1`、`Z2` を保存します。
旧設定ファイルを読み込む場合は、`normalize_run_config` がこの対応で変換します。

### 区間ごとの伝播方法

| 区間 | 選択肢 |
|---|---|
| `--method-zh` | `asm`、`shifted` |
| `--method-z1` | `asm`、`shifted`、`sampled_shifted`（逆問題のみ） |
| `--method-z2` | `asm`、`shifted`、`sampled_shifted`（逆問題のみ） |

`asm`は通常ASM、`shifted`は全入力タイル→全出力タイルのshifted ASMです。
`sampled_shifted`は、反復ごとに出力パッチを選び、そのパッチだけへ全入力タイルから伝播します。
Zhはどの場合も全位相面まで計算します。各区間の方法は独立に指定できます。

共有タイル設定は `--tile-size 64 --pad-factor 2 --mask-type soft --mask-delta-pixels 16`、
帯域制限あり・Nyquist端点平均ありです。`--no-bandlimit`、`--no-nyquist-average` で無効化できます。
Nはタイルサイズで割り切れる必要があります（全区間asmならこの制約はありません）。
通常ASMには周波数窓を掛けず、各辺2倍のゼロパディングと中央切り出しを行います。
Zh後の切り出しは、有限サイズの位相ホログラム開口に対応します。

### 逆問題の入口

ファイル名は既定条件の違いです。どの入口からも各区間の方法を変更できます。

スクリーンごとの目標画像は、各実行ファイル先頭の次の2行で選びます。

```python
TARGET_IMAGE_PATH_Z1 = PROJECT_ROOT / 'data' / 'targets' / 'pepper.tiff'
TARGET_IMAGE_PATH_Z2 = PROJECT_ROOT / 'data' / 'targets' / 'mandrill.tiff'
```

`TARGET_IMAGE_PATH_Z1` がスクリーン1、`TARGET_IMAGE_PATH_Z2` がスクリーン2の画像です。
画像2は `Z2` を設定した場合だけ使用します。実行時の `--target1` / `--target`、`--target2` は、
ファイル先頭の指定より優先します。

| ファイル | Zh | Z1 / 有効時のZ2 | 勾配計算 |
|---|---|---|---|
| `inverse_asm.py` | asm | asm | 全波面の自動微分 |
| `inverse_shifted_asm.py` | shifted | shifted | 波面を分割して再計算 |
| `inverse_sampled_shifted_asm.py` | asm | sampled_shifted | 波面を分割して再計算 |

```bash
# 1面: Zhは通常ASM、Z1は全タイルshifted ASM
.venv/bin/python example_inc/inverse_asm.py --zh 0.03 --z1 0.05 --method-zh asm --method-z1 shifted

# 2面: Zhは通常ASM、Z1はshifted、Z2は通常ASM
.venv/bin/python example_inc/inverse_shifted_asm.py --zh 0.03 --z1 0.05 --z2 0.07 --method-zh asm --method-z1 shifted --method-z2 asm --target2 data/targets/mandrill.tiff

# 2面: スクリーン1のみ出力パッチをサンプリング
.venv/bin/python example_inc/inverse_sampled_shifted_asm.py --zh 0.03 --z1 0.05 --z2 0.07 --method-z1 sampled_shifted --method-z2 asm
```

プロジェクト直下 `incoherent_cgh/` で実行します。
既定のN=256、波長633 nm、ピッチ10 µm、1000反復、Adam学習率は振幅・位相とも固定で0.05です。
`--lr-amplitude` と `--lr-phase` で個別に指定できます。
`--lr-schedule cosine` を付けると、それぞれの初期値から `--steps` 回目の更新で0まで減衰します。
1更新だけの場合は初期学習率を使います。設定は `run_config.json` に保存します。
画素ごとの振幅aを全画素1、位相θをランダムで初期化します。
aとθは全スクリーン・全波面で共有し、Adam更新後にaを既定で0〜4へクリップ、θを0〜2πへ折り返します。
振幅上限は `--amplitude-max` で変更できます（例: `--amplitude-max 8`）。
これは許容する数値的な光量・振幅範囲を変更する条件で、実デバイスの透過率上限を意味しません。
スクリーンごとの目標強度はそれぞれ最大値1にします。目標1は `--target` / `--target1`、目標2は `--target2` です。

各反復で学習用30波面を生成します。入射は振幅1・画素ごとに独立な一様ランダム位相です。
学習用生成器seed=43は全反復で連続使用します（基本seed=42の場合）。
1波面のタイル寄与は複素振幅で足してから強度化し、異なる波面の強度を平均します。
損失はスクリーンごとの「平均強度と目標のMSE」の和です。
再構成強度は正規化・クリップせず、表示だけ0〜1の共通スケールを使います。

`--gradient-mode direct` は全波面の計算グラフを保持します。
`--gradient-mode recompute` はまず勾配なしで平均強度を作り、同じ波面で再計算して勾配を蓄積します。
`--train-batch-size` はrecompute時に同時に微分する波面数（既定1）です。
2面の勾配を合計してからAdamを1回更新します。バッチごとのMSEやAdam更新には置き換えません。
`--gradient-mode memory` は省メモリ優先です。
同じ乱数列を再生して1波面ずつ処理し、タイル伝播とその随伴の中では1組の入出力タイルずつ
インプレースFFTを行います。タイルごとの伝達関数は使い切り、基準伝達関数を距離ごとに保持します。
ホログラム、勾配の積算先、Adam状態と処理中の入射乱数波面は全画面分を保持します。
通常ASMを指定した区間では全画面サイズのFFTを使います。
学習時に `Zh=shifted` で全スクリーンが `sampled_shifted` の場合は、
位相面の出力タイルを1枚ずつ合成し、そのタイルをスクリーンへの伝播と逆伝播につなぎます。
位相面の波面と複素勾配を全画面分保持せず、各タイルの勾配を振幅面・位相面に直接積算します。
スクリーンの複素パッチと位相面タイルは逆伝播中に再計算します。
この条件では既定の `--wavefront-generation auto` が、波面シードからタイルごとのシードを生成し、
必要な入射タイルだけをCPUで生成します。順伝播と逆伝播では同じタイル乱数を再現します。
CUDA上でタイルの位相を直接生成するには `--device cuda --wavefront-generation tile-cuda` を指定します。
CPUとCUDAでは同じseedでも位相の乱数系列が異なります。生成先は `run_config.json` に記録します。
従来の乱数列での再現は `--wavefront-generation full` で指定できます。
通常ASM・全画面スクリーンを含む学習設定と最終評価は、区間ごとの伝播を使います。
`--gradient-mode speed` は速度優先で、同じ伝達関数をキャッシュして、波面を一括で処理します。

`speed` と `memory` に `--skip-zero` を付けると、既存のソフトマスクの支持範囲から
伝達関数が全周波数で厳密にゼロと判定できるタイル対を省略します。
全面・任意位置パッチのどちらにも適用し、支持範囲を証明できない設定は全タイル対を計算します。
既定は無効で、明示的に無効化する場合は `--no-skip-zero` を指定します。
両モードの帯域制限は同じfloat32マスクを使います。
CUDAでは両モードでfused Adamを使い、選択したモードと実効バッチサイズは `run_config.json` に記録します。
既定の `direct` / `recompute` も選択できます。

評価は学習とは別のseed=44で300波面を使い、初期・最終・定期評価で同じ波面を再現します。
`--train-wavefronts`、`--eval-wavefronts`、`--eval-batch-size` で変更できます。
`--full-eval-interval` は更新何回ごとに全体評価するかを指定します（0で途中評価なし）。
サンプリング用入口では既定100回ごとです。評価は学習の乱数列を進めません。
`--measure-training` は、波面生成から逆伝播までと、Adam更新・パラメータの範囲制限を計測します。
各計測区間の時間を合計し、区間内のGPU `allocated` の最大値を記録します。
勾配の有限値検査、全面再生評価、指標計算、保存は計測区間の外で実行します。

#### 全画面MSEとタイル単位のAdam（旧ベンチマーク）

歴史的な設定です。実装と再現手順は [archive](archive/README.md) を参照。

`benchmark_tilewise_adam.py --mode full` は、画素ごとの振幅と位相について、
全スクリーンタイル・全乱数波面の寄与をパラメータタイル1枚ずつ積算します。
勾配が揃ったタイルからAdamの一次・二次モーメントを更新し、最後に全タイルの
振幅と位相を書き換えます。GPUに全画面の勾配を作りません。
出力パッチの再計算を繰り返すため、`full` は小規模での数値検証に使います。

`--mode capacity` は1スクリーンの全画面配列7枚を確保し、代表タイルの順伝播・随伴・
Adam書き込みを計測します。全画面の最適化更新回数としては数えません。

```bash
.venv/bin/python archive/example_inc/benchmark_tilewise_adam.py --mode capacity \
  --size 16384 --tile-size 1024 --output outputs_inc/tilewise_adam/n16384_t1024.json
```

#### GPU勾配の保持方法を含む方式比較（旧ベンチマーク）

共通9枚と観測領域をそろえたメモリ比較は、11月30日の実装を保存した
`benchmark_matched_asm_memory_20261130.py`を使います。
[実行方法・保持配列・更新順序](docs/asm_memory_comparison_implementation.md)を参照してください。
以下の従来ベンチマークとは条件を区別します。

```bash
.venv/bin/python archive/example_inc/benchmark_tilewise_cgh.py outputs_inc/tilewise_cgh_comparison
```

コヒーレントでは通常ASMとC方式、インコヒーレントでは (通常ASM, 通常ASM)、
(通常ASM, C方式)、(全タイル, C方式) を比較します。コヒーレントでは各タイルの
完成勾配をすぐにAdamのモーメントに反映します。
インコヒーレントの通常ASM／通常ASMでは振幅・位相の実数勾配を実行デバイス上に積算します。
全波面の寄与を積算してからAdamを1回更新します。GPUピークには勾配2枚を含みます。
混合・タイル経路の従来ベンチマークはCPU側の積算を維持します。
IncoherentTilewiseUpdateのgradient_storageでdeviceまたはhostを明示できます。
SSD版は別の実装で、勾配もSSDファイルに積算します。

#### パッチ伝播の伝達関数共有

`sampled_shifted` は、直近のパッチ位置に対する入力タイルごとの伝達関数を
波面間で共有します。同じ位置の再計算でも再利用し、位置・光学条件・マスク・
dtype・deviceが変わった場合に再生成します。キャッシュは各伝播器で1位置分に制限し、
`state_dict`には保存しません。必要なら `clear_cache()` で解放できます。

`ShiftedASMPatchPropagator` は `(N,N)` と `(...,N,N)` を受け取り、
先頭の波面次元をまとめてFFTします。入力タイル間は従来と同じ順序で複素振幅を加算します。
`direct` は全学習波面、`recompute` は `--train-batch-size` ごとにまとめて処理します。
既定のバッチサイズ・乱数列・平均強度MSE・1反復1回のAdam更新は変更していません。
バッチを大きくする場合はGPUメモリを確認してください。
CPUでも同じ実装を使います。CUDAが利用できない環境では既定でCPUを選び、
MacでCPU使用を明示する場合は `--device cpu` を指定します（MPSは使用しません）。
CPUとGPUの計算時間や浮動小数点の丸め誤差は同一とは限りません。


### 出力パッチの確率的サンプリング

`--patch-sampling random_partial`（既定）は従来のrandom_patch2方式です。
P=`tile-size`、N=`size` として原点を各軸 `1-P`〜`N-1` から一様に選びます。
パッチは画像外へはみ出せます。元の座標でshifted ASM伝播し、目標と重なる部分のみを損失へ含めます。
パッチ外を目標0として学習することはしません。

基本のパッチ損失の分母はP²です。通常の全面MSEと画素の平均重みを揃えるため、
random_partialではさらに `(N+P-1)^2/N^2` を掛けます。これは従来の補正なしパッチ損失との相違点です。
パッチ位置によって伝播の近似自体が変わるので、この補正だけで全面shifted ASMのMSEの不偏推定になるとは限りません。
`--patch-sampling grid` はN/P個ずつのタイル格子から一様に選び、補正係数は1です。

2面ともサンプリングする場合、既定では同じ原点を使います。
`--no-shared-patch-origin` でスクリーンごとに独立に選択できます。
パッチ原点の生成器は基本seed+3（既定45）で、照明波面の生成器と分離しています。
各反復内では全M波面と2回の伝播で同じパッチを使います。
非サンプリングのスクリーンは、同じ反復でも全面の損失を使います。
既定の評価はサンプリング設定のスクリーンも全面をタイル shifted ASM で再生します。

#### 共通の全面評価による到達時間とメモリの計測

C方式の逆設計は `--method-zh shifted --method-z1 sampled_shifted --patch-sampling random_partial`、
通常 ASM による逆設計は `--method-zh asm --method-z1 asm` で指定します。
計測には `--measure-training --full-eval-interval 15` のように、正の評価間隔を指定します。
初期状態と各評価点で両区間を通常 ASM に切り替え、独立した評価波面で全面再生します。
再生強度の正規化は行わず、`evaluation_history.csv` に MSE、SSIM、累積学習時間、
学習更新中に記録した CUDA allocated のピークを保存します。評価と保存は学習時間から除外します。
`loss_history.csv` の `observed_pixels_Z1` は更新ごとに実際に損失に使った画素数です。

`--target-mse` は到達判定のしきい値（2面の場合は画面別 MSE の和）です。
`--max-training-seconds` に達した更新で打ち切って評価します。
上限を超えた評価点は到達に数えません。`--steps` も更新数の上限として有効です。

### 保存と読み直し

保存先は `outputs_inc/<実行ファイル名>/`、比較実験は `--output-dir` で別の保存先を指定します。
`amplitude_hologram.npy` と `phase_hologram.npy` は共通のホログラムです。
各スクリーンについて `target_Z1.npy`、`reconstructed_Z1.npy`、`initial_reconstructed_Z1.npy`、
有効なら対応するZ2ファイルを保存します。
Z1の別名として従来の `target_intensity.npy`、`reconstructed.npy`、`initial_reconstructed.npy` も残します。

`quality_metrics.json` の `screens.Z1` / `screens.Z2` に面別の品質指標を保存します。
`total_final_evaluation_mse` は両面のMSEの和です。従来の直下キーはZ1の別名です。
通常ASMでの比較評価は全区間を通常ASMに替えたもので、最適化の損失には使いません。
`--reference-pad-factor`（既定2）がこの比較だけに適用されます。

`loss_history.csv` は更新前の目的関数と更新後の振幅統計、面別損失、サンプリング原点を記録します。
`train_mse` は合計目的関数の旧来の列名で、サンプリング時は補正後のパッチ損失です。
全面MSEは `evaluation_history.csv` を参照してください。
画像・損失グラフ・実行条件も保存します。

実験が完了するたびに、評価履歴・最終図・実行条件を Google Drive の実験フォルダにまとめます。保存先と確認手順は [実験結果の管理](#実験結果の管理) を参照してください。

### 保存ホログラムの順伝播比較

`tiled_shifted_asm.py` の先頭の `DATA_DIR` または `--data-dir` でホログラムを切り替えます。
このファイルにも `TARGET_IMAGE_PATH_Z1`、`TARGET_IMAGE_PATH_Z2` があり、
既定の `None` では保存された目標画像を使います。Pathを指定すると別の比較画像を選べます。
振幅・位相の個別ファイルは `--amplitude-path`、`--phase-path` で指定できます。
振幅は保存設定の `amplitude_max` / `amplitude_bounds`（設定がなければ既定0〜4）以内の(N,N)配列が必要で、再生時に値を変更しません。
再生時の許容上限も `--amplitude-max` で指定できます。初期振幅は学習の上限以下である必要があります。
Zh/Z1/Z2・波長・ピッチ・評価波面数・seedは保存条件から引き継ぎ、CLIで上書きできます。
`--single-screen` は保存条件が2面でもZ1だけを再生します。
この比較ではZhの伝播を通常ASMに固定します。

ゼロシフトの帯域制限を使うfull-window ASMは、共通クラス
`optics.bandlimited_asm.BandLimitedAngularSpectrum` で明示的に利用できます。
例: `BandLimitedAngularSpectrum(256, 633e-9, 0.20, 10e-6, pad_factor=2, device='cuda')`。
既定は既存shifted ASMのsoftマスク（遷移半幅16 pitch単位）を全体のFFT窓・shift=0で計算します。
`bandlimit=False` は同じfloat64伝達位相でのマスクなし対照です。
CPUでは `device='cpu'` を使えます。既存CLIの手法選択と通常ASMの既定動作は変更していません。
マスクはスペクトルを制限するため、大きなパディングとの一致を評価量ごとに確認してください。
Z1/Z2は既定でshiftedで、`--method-z1` / `--method-z2` でasm/shiftedを選びます。
比較図には各面で選んだ手法名（Full ASM / Tiled shifted ASM）を表示します。
サンプリングで最適化した面は、再評価ではshiftedを指定します。
タイルとマスク設定は最適化時の値に揃えてください。

```bash
.venv/bin/python example_inc/tiled_shifted_asm.py --data-dir outputs_inc/inverse_shifted_asm --method-zh asm --method-z1 shifted --method-z2 asm
```

同じ入射波面とホログラムを全区間通常ASMにも通し、面別に比較します。
保存先は `outputs_inc/tiled_shifted_asm/<読み込み元フォルダ名>/` です。
`selected_intensity_Z1.npy` / `Z2.npy` が選択した方法、`full_asm_intensity_Z1.npy` / `Z2.npy` が比較基準です。
Z1には従来の `shifted_intensity.npy` などの別名も残します（現在は選択した区間構成の結果です）。
比較図の `Difference` は、選択したタイル伝播法によらず常に
**Target − Full ASM再構成強度**（符号付き）を表示します。
赤は目標強度が大きい画素、青はFull ASM再構成強度が大きい画素です。
`--difference-vmax` は0を中心とした対称な色範囲（±値）を指定します。
表示する配列は `target_minus_full_asm_Z1.npy` / `Z2.npy` に保存し、
Z1には `target_minus_full_asm.npy` の別名も保存します。
従来の `intensity_difference*.npy` は選択法とFull ASMの絶対差を保持し、
`selected_vs_full_asm` の数値指標も引き続き伝播法同士の比較です。

元ファイルのパス・SHA-256、実行条件、品質指標、差分、比較図も保存します。

共通処理は `optics/incoherent.py` と `optics/incoherent_experiment.py` に置いています。
過去の実験は距離表記のみ移行し、元の設定は `run_config_legacy.json` に保存しています。
実装時の小規模確認結果 `outputs_inc/validation/inverse_asm_smoke/` は通常の実験結果と区別しています。


#### SSD退避付きの通常ASM（旧ベンチマーク）

`benchmark_ssd_asm.py` は、1スクリーンのインコヒーレント逆設計で
`(Zh, Z1) = (ASM, ASM)` のGPUピークを比較します。

```bash
.venv/bin/python archive/example_inc/benchmark_ssd_asm.py /tmp/ssd-asm-results
```

SSD版はホログラム、ターゲット、強度残差、複素波面、勾配、Adam状態を
ローカルのファイルに置きます。FFTとIFFTは2倍パディングした全画面をそれぞれ
1回の二次元cuFFTで変換します。伝達関数は乗算時に小さな帯ごとに生成します。
この実験のTは波面乱数・Adam用タイルとホスト転送の粒度です。伝播のFFTサイズは2Nです。
各更新で全波面分の勾配を積算してから、一度だけAdamを実行します。

`--case N T` で条件を追加指定し、`--wavefronts` で1更新あたりの波面数を
変更できます。既定は1波面・1更新です。`--ssd-only` でSSD版だけを測れます。
作業ファイルは既定でローカルの `/tmp` に置かれ、各条件の計測後に削除されます。
OSのページキャッシュを使います。各ステージの計測には、ステージ出力の
書き戻し・フラッシュを含めます。


`benchmark_ssd_cgh.py` はSSD版の4条件を同じ入力で比較します。コヒーレントは
通常ASMとC方式、インコヒーレントは通常ASM／通常ASMと全タイル／C方式です。

```bash
.venv/bin/python archive/example_inc/benchmark_ssd_cgh.py /tmp/ssd-cgh-results
```

C方式ではソフトマスクが全周波数で厳密に0となるタイル対だけを除外します。
全タイル／C方式の `Zh` は、選んだ出力パッチへ寄与する全入力タイルから
位相面の場を合成します。すでにAdam状態を持つタイルは、その更新での勾配が
0の場合もモーメントの減衰とパラメータ更新を行います。

`--case 32768 1024` で大規模条件を指定できます。全画面FFTの複素バッファ
1枚が物理VRAM以上の場合、通常ASMの条件は容量判定結果を出力し、C方式は
タイル単位の二次元FFTで1更新を試します。


`--method inc_tiled_c_paired` は、全タイル／C方式で、逆伝播中に振幅面と
位相面の1組に対する再伝播・随伴を続けて行います。入射乱数タイルとその組の
伝達関数を共有し、従来と同じ回数の二次元FFTを実行します。
ホログラム・勾配・Adam状態のSSD退避、出力パッチごとの損失、Adamの更新順序は共通です。
`--method inc_tiled_c --method inc_tiled_c_paired --repeats 3` で比較できます。


#### Absolute tile length versus image resolution (2026-11-24)

`compare_tile_length_resolution.py` repeats the T/4-mask accuracy study at a configurable N.
It trains a fresh full ASM/ASM baseline and a full shifted/shifted model at each T,
using manual gradients, 30 wavefronts per update, 2,000 cosine-decayed Adam updates,
and common independent 300-wavefront full-ASM reconstruction. Wavefront FFT chunking
retains cropped fields and preserves one loss of the global mean intensity.
It is an accuracy/speed path, not a minimum-memory benchmark.

```bash
.venv/bin/python example_inc/compare_tile_length_resolution.py \
  outputs_inc/2026-11-24_tile_length_absolute_vs_relative_N1024 \
  --n 1024 --tiles 64 32 16 --updates 2000 --batch 4 --eval-every 200
.venv/bin/python example_inc/report_tile_length_resolution.py \
  outputs_inc/2026-11-24_tile_length_absolute_vs_relative_N1024 --initial-diagnostics
```

The report distinguishes new N=1024 results from historical N=256 data.
Scalar brightness fits are diagnostics only and never affect training or primary MSE.
Changing N at fixed pixel pitch also changes the physical aperture; no universal
absolute T threshold should be inferred from only these two resolutions.


#### Phase-plane intensity correction and independent-product loss (2026-11-24)

`study_phase_intensity_losses.py` adds a separate ordinary-ASM/autograd accuracy
experiment. It preserves the historical 16/k MSE experiment and reuses its saved
seed42 results, with a CUDA replay check. The two new modes are `pair_mse` and
`pair_cross`, implemented in `optics/incoherent_phase_estimators.py`.
The latter uses independent mask streams and independent 15-wavefront streams,
shares both hologram parameters, and differentiates both residual branches.
Corrected estimates and losses are never clamped or replaced by absolute values.
At k=16 the pair estimator simplifies exactly to the conventional full-field path.

```bash
.venv/bin/python diagnostics/validate_phase_intensity_estimators.py /tmp/phase_intensity_validation.json
.venv/bin/python -m pytest tests/test_incoherent_phase_estimators.py tests/test_incoherent_sampling_moments.py -q
.venv/bin/python example_inc/study_phase_intensity_losses.py \
  outputs_inc/2026-11-24_incoherent_phase_intensity_loss_study \
  --prepare --methods pair_mse pair_cross
.venv/bin/python diagnostics/probe_phase_estimator_variance.py \
  outputs_inc/2026-11-24_incoherent_phase_intensity_loss_study/variance_diagnostic.json
.venv/bin/python example_inc/report_phase_intensity_losses.py \
  outputs_inc/2026-11-24_incoherent_phase_intensity_loss_study
```

The production study uses N=256,T=64,30 illumination wavefronts per update,
300 common evaluation wavefronts, and 32000/k updates for k=16,8,4,2.
The user chose seed42 only. Completed cases are reused on restart; local `_checkpoints/`
can resume an interrupted case and must not be copied to final Drive deliverables.
Historical condition-specific times are unavailable. A measured short-update
resource probe supplies an explicitly labelled time-axis proxy for those curves.
New runs save actual training time separately from evaluation/probe/serialization.
Mask appearances, per-update unions, and wavefront-weighted optical tile uses are
separate counters; all parameter planes still receive the global Adam update.
#### Residual-product wavefront-count follow-up

To compare 50 independent waves per branch with the original 15+15 study,
keep the optical model and update budgets unchanged and write to an independent
subdirectory of the original experiment. This command runs only k=8 and k=4:

```sh
.venv/bin/python example_inc/study_phase_intensity_losses.py \
  outputs_inc/2026-11-24_incoherent_phase_intensity_loss_study/experiment3_pair_cross/wavefronts50_study \
  --methods pair_cross --counts 8 4 --cross-group-wavefronts 50
.venv/bin/python example_inc/report_phase_cross_wavefront_followup.py \
  outputs_inc/2026-11-24_incoherent_phase_intensity_loss_study
```

The report validates unchanged mask sequences, full-screen 300-wavefront metrics,
100-wavefront propagation counts and stored arrays before preparing the added
comparison slides. The original 15+15 optimization results are preserved.

### U-statistic study: one-command background pipeline

Run `.venv/bin/python example_inc/study_phase_u_statistic.py outputs_inc/2026-11-24_u_statistic_phase_thinning`. Add `--preflight-only` for numerical tests and a 100-wavefront GPU forward/backward check only.

The pipeline uses k=4 and only two new long optimizations (30 waves/8000 updates; 100 waves/2400 updates). All masks are independent per wavefront. Both cases retain the historical 8000-update cosine horizon. It reuses saved I/II/III data, including the III_B metric at2400 updates, and explicitly labels the unavailable2400-update III_B hologram snapshot.

`status.json`, per-condition `progress.json` and `run.log` record progress. The same command resumes checkpoints; completed conditions and the 16-trial diagnostic are skipped. Final CSV, figures, holograms and a report are produced automatically. Only final files are copied through the active Windows G: mount. `drive_copy_status.json` distinguishes local SHA256 verification from cloud synchronization, which the background process cannot independently verify.

#### Extend the 100-wavefront U condition to 8000 updates

`.venv/bin/python example_inc/extend_phase_u_statistic.py outputs_inc/2026-11-24_u_statistic_phase_thinning` restores the2250-update checkpoint into a separate `extended_100_wavefronts_8000` subfolder, verifies replay against the saved2400-update holograms and image, and continues the same8000-update cosine schedule. The original2400-update budget result is preserved. Final figures compare with the saved100-wavefront residual-product run at8000 updates. The same command resumes interruptions; checkpoint and status files stay local.

#### M=50 U statistic: amplitude, phase and joint tile thinning

Run `.venv/bin/python example_inc/study_two_plane_u50.py outputs_inc/2026-11-24_u_statistic_50waves_plane_thinning`. `--profile-only` runs only the short equivalent-batch GPU speed/gradient check. The production run reuses saved profiles, resumes checkpoints, skips completed cases, generates final images/CSV and copies final outputs to Drive.

Only the amplitude plane or only the phase plane is reduced to4 of16 tiles for8000 updates; both are independently reduced to4 tiles for32000 updates. Each update has50 independent wave/mask samples and one U-loss/Adam update. LR starts at.05 and follows cosine decay over each case budget. The two-plane intensity correction is the tensor product of the single-plane inclusion probabilities; it uses all16 selected tile-pair contributions per wave. This is not the earlier scalar16x correction.

`speed_profile.json` records equivalent amplitude batch sizes and selects the fastest measured fit without changing any spatial FFT, optical model, wavefront count, or correction. Full-hologram evaluation uses300 fixed independent waves. Images are generated after all cases finish; `status.json`, case `progress.json` and `run.log` record automatic progress.

#### Both-plane U statistic, 8 retained tiles (2026-11-24)

```bash
.venv/bin/python -u example_inc/study_two_plane_u50.py outputs_inc/2026-11-24_u_statistic_50waves_both_k8 --k 8 --cases both_planes --updates 8000
```

Retains 8/16 tiles independently at each plane, separately for every incident
wave; uses the same 50-sample U loss and common 300-wave full-hologram ASM
assessment. Inclusion coefficients are alpha=2 and beta=30/7 at each plane.
For this condition, exact activation checkpointing with fixed masks/waves
avoids exceeding physical VRAM. A short profile chooses equivalent amplitude and incident-wave batch sizes
(5, 10 or 20 waves per recompute batch); all 50 estimates are combined before the U loss
and a single Adam update. Recompute forward operations are counted separately
and included in cumulative propagation counts and training time. Default k=4
experiments are unchanged. Resume with the same command; old output directories
cannot be reused for different k, case selection, or update budgets.

#### U50 thinning with shifted ASM training

The existing U50 runner now supports `--propagation shifted`; defaults retain
ordinary ASM. Both Zh and Z1 use the existing cached selected-tile shifted ASM
speed implementation. This reconstructs the full screen, not a C-method
output-patch sample. With N=256 and T=64, the default soft-mask half-width is
16=T/4 (boundary0.5, Nyquist averaging, tile padding2, transfer phase float32).
Selection masks and U-statistic corrections are unchanged. Assessment always
uses ordinary ASM/ASM, all learned hologram tiles, and the common300 held-out
wavefronts. Counts record full-field stage applications, not individual tile
FFTs; shifted and ordinary stage counts are not equal computational costs.

From the repository root, with the project virtual environment active:

```bash
python -u example_inc/study_two_plane_u50.py \
  outputs_inc/2026-11-24_u50_shifted_both_k8 \
  --propagation shifted --k 8 --cases both_planes --updates 8000 \
  --wave-batch 1 --amplitude-batch 8 --shifted-fft-batch 16
```

This uses50 independent mask/wave samples per update,8/16 retained tiles at each
plane,0.05-to-zero cosine Adam, and exactly one update after the global U loss.
Wave batching uses exact activation checkpointing, reusing fixed masks/waves;
it does not average per-batch losses. A startup warmup/timing profile records
actual speed and memory. The internal FFT batch option splits only leading
source tiles without changing the optical model. Omit fixed batch flags to profile
several equivalent shifted batch sizes automatically. For single-plane k4 runs,
use `--k 4 --cases amplitude_only phase_only --updates 8000` and a new output
folder (omit `--amplitude-batch 8`). Both-k4 reproduces the earlier32000-update
budget with `--k 4 --cases both_planes --updates 32000`.

Progress is written every50 updates (and the final update), checkpoints every250.
Run the identical command to resume the last checkpoint. Use a new output folder
when changing propagation, masks, or execution settings. Figures/raw results are
saved locally and then copied to the mounted Drive destination using the existing
mechanism; background copying alone does not verify cloud completion.
`--no-drive-copy` requests local-only output. `--profile-only` runs the short
startup timing without the main optimization.
