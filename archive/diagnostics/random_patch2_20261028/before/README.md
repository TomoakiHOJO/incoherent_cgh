# incoherent_cgh

光の伝搬を PyTorch で計算するための小さなプロジェクトです。

- `optics/propagation.py`: 角スペクトル法とフーリエ変換レンズ
- `optics/image_utils.py`: 目標強度画像の読み込み、MSE、表示用正規化
- `optics/phase_utils.py`: 初期位相の生成、位相の折り返し、循環色表示、保存
- `optics/experiment_utils.py`: コードごとの出力フォルダ作成
- `examples/forward_propagation.py`: 円形開口を通った光の自由空間伝搬例
- `examples/random_complex_amplitude.py`: 開口内の振幅と位相がばらつく場合の伝搬例
- `examples/phase_to_image.py`: 保存した位相ホログラムを任意の z まで順伝搬させる例
- `outputs/<コード名>/`: コードごとに分けた実行結果の保存先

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
