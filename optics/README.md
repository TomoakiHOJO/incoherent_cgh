# 光学実装の案内

伝搬、逆設計、サンプリング、推定、数値評価の実装を探すときは、ここから該当する `optics/` のソースを開きます。実験条件や実行コマンドを確認するときは [実験の入口](../PROJECT_MAP.md) を参照してください。

## コヒーレントの精度比較

| 用途 | 実装 |
|---|---|
| 通常 ASM | [propagation.py](propagation.py) の `AngularSpectrum` |
| 全タイル shifted ASM と周波数マスク | [shifted_asm.py](shifted_asm.py) の `TiledShiftedAngularSpectrum`、`shifted_asm_bandlimit_mask`、`ShiftedASMBaseTransfer` |
| 選択出力パッチへの shifted ASM | [shifted_asm_patch.py](shifted_asm_patch.py) の `ShiftedASMPatchPropagator` |
| A・B・C のパッチ原点 | [patch_sampling.py](patch_sampling.py)。A は `sample_grid_patch`、B は `sample_inside_patch`、C は `sample_overlapping_patch` |
| 単面・二面の逆設計と全画面評価 | [coherent_inverse.py](coherent_inverse.py) の `optimize_single_patch`、`optimize_two_plane_patches`、`evaluate_full_field` |

## 省メモリ・計算時間・伝搬条件の比較

| 用途 | 実装 |
|---|---|
| 逐次タイル、随伴、コヒーレント勾配の再計算 | [tiled_shifted_asm_sequential.py](tiled_shifted_asm_sequential.py)、[shifted_asm_adjoint.py](shifted_asm_adjoint.py)、[shifted_asm_patch_recompute.py](shifted_asm_patch_recompute.py) |
| 全画面 ASM の省メモリ経路と FFT バッファ | [propagation.py](propagation.py) の `MemoryEfficientAngularSpectrum`、[_tile_adjoint_fft.py](_tile_adjoint_fft.py) |
| matched メモリ比較の GPU／SSD 経路 | [coherent_memory_comparison.py](coherent_memory_comparison.py)、[asm_memory_comparison.py](asm_memory_comparison.py)、[cgh_comparison_state.py](cgh_comparison_state.py)。具体的な観測パッチと測定条件は [実行ガイド](../docs/asm_memory_comparison_implementation.md) |
| インコヒーレントのタイル伝搬と逐次的な勾配蓄積 | [incoherent_tile_propagation.py](incoherent_tile_propagation.py)、[incoherent_streamed.py](incoherent_streamed.py) |
| 波面の領域単位再生成、ゼロ寄与の除外、Adam 更新 | [region_wavefront_replay.py](region_wavefront_replay.py)、[tile_support.py](tile_support.py)、[incoherent_tilewise_adam.py](incoherent_tilewise_adam.py) |
| インコヒーレントの共通順モデル・逆設計 | [incoherent.py](incoherent.py) の `make_incoherent_model`、`incoherent_mse_backward`、`evaluate`。[incoherent_experiment.py](incoherent_experiment.py) に共通の引数と実行処理。C方式の `memory` では `--wavefront-generation tile-cuda` で学習波面のタイル位相をGPU生成できる。`--measure-training` で学習区間の時間・GPUメモリと通常 ASM 全面評価を記録。勾配の有限値検査は学習計測の区間外で実行する。`make_incoherent_model(..., skip_zero=True)` は speed/memory の shifted タイル対に[ソフトマスクの支持判定](tile_support.py)を適用 |
| タイル長・FFT サイズ・マスク条件の比較 | [tile_grid_propagation.py](tile_grid_propagation.py)、[propagation_metrics.py](propagation_metrics.py)、[spectral_diagnostics.py](spectral_diagnostics.py)、[bandlimited_asm.py](bandlimited_asm.py)、[compact_shifted_asm.py](compact_shifted_asm.py) |

## ホログラム面の間引き

| 用途 | 実装 |
|---|---|
| コヒーレントのマスク推定、2次・4次の損失、勾配分散 | [coherent_sampling.py](coherent_sampling.py)、[coherent_mask_study.py](coherent_mask_study.py) |
| インコヒーレントの強度補正、独立残差積、U 統計量 | [incoherent_phase_estimators.py](incoherent_phase_estimators.py)、[incoherent_sampling_moments.py](incoherent_sampling_moments.py)、[incoherent_sampling.py](incoherent_sampling.py) |
| 両面間引き、通常 ASM と shifted ASM の学習 | [incoherent_two_plane_estimators.py](incoherent_two_plane_estimators.py)、[incoherent_shifted_estimators.py](incoherent_shifted_estimators.py) |
| 追加対照の面パワー補正、選択入力タイルの複素場補償 | [incoherent_gain_analysis.py](incoherent_gain_analysis.py)、[sampled_shifted_asm.py](sampled_shifted_asm.py) |

目標強度と損失は [image_utils.py](image_utils.py)、評価指標は [image_metrics.py](image_metrics.py)、初期位相と位相の折り返しは [phase_utils.py](phase_utils.py) を参照してください。

固定学習率とcosine減衰は [experiment_utils.py](experiment_utils.py) の `scheduled_learning_rate` を使います。反復番号は0始まりで、減衰期間は実際の更新回数と独立に指定できます。

## 新しい実験を作るとき

まず用途が近い `optics/` の関数・クラスを確認し、光学条件、損失の正規化、乱数や更新順序が合う処理をインポートして使います。実験ごとの条件と入出力は `examples/` または `example_inc/`、汎用の保存・描画・計測は `utils/` に置きます。

今後も使いそうな新しい数値処理が必要なら、用途、既存実装を拡張できるか、必要な引数を整理して相談し、合意した構成を `optics/` に追加します。作業ルールは [AGENTS.md](../AGENTS.md#development-and-numerical-correctness) を参照してください。
