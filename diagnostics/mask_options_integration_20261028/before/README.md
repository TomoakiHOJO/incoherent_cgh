# incoherent_cgh

光の伝搬を PyTorch で計算するための小さなプロジェクトです。

- `optics/propagation.py`: 角スペクトル法とフーリエ変換レンズ
- `optics/image_utils.py`: 目標強度画像の読み込み、MSE、表示用正規化
- `optics/phase_utils.py`: 位相の折り返し、循環色表示、保存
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
