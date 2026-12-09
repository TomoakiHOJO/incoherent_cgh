# 退避したコード

| 手法 | 入口と実装 |
|---|---|
| 旧 SSD・tilewise CGH | [旧 SSD ASM](example_inc/benchmark_ssd_asm.py)、[旧 SSD CGH](example_inc/benchmark_ssd_cgh.py)、[旧 tilewise 比較](example_inc/benchmark_tilewise_cgh.py)、[旧 tilewise Adam](example_inc/benchmark_tilewise_adam.py) |
| 旧 out-of-core | [順伝搬](examples/tiled_shifted_asm_out_of_core.py)、[逆設計](examples/inverseAwithtile_out_of_core.py)、[小規模照合](examples/validate_inverseAwithtile_out_of_core.py) |
| MTG4 の資料作成 | [画像の準備](mtg4/prepare_mtg4_figures.py)、[図表](mtg4/report_mtg4_figures.py)、[専用のバッチ処理](mtg4/batched_patch.py) |
| コヒーレントの旧比較手法 | [global GS](examples/global_gs.py)、[sequential GS](examples/sequential_gs.py)、[逆伝搬・重ね合わせの実装](optics/coherent_initialization.py) |
| 代替伝搬と補足実験 | CP-R、FastPropagation、Fresnel、BEASM／NUFFT、およびマスク・縞の調査。コードは `archive/optics/`、`archive/examples/`、`archive/diagnostics/` に維持 |
| 11月30日のメモリ比較の基準 | [固定したベンチマークと依存ファイル](benchmarks/matched_native_rng_20261130/source_manifest.json)。[実行方法](../docs/asm_memory_comparison_implementation.md)から再計測できる |
| 過去のソース | `archive/diagnostics/` 内の `before/` と `withdrawn_common_kernel/`。保存時の内容を維持 |

再現するときはリポジトリ直下から旧 CLI の新しいパスを指定します。旧ベンチマークの設定は [インコヒーレント実験案内](../README.md#インコヒーレント光の実験) にあります。既存の研究データと実験結果は元の場所を参照します。旧 out-of-core と RSS 計測には `psutil` が必要です。

通常の `pytest` は `tests/` を使います。退避した小規模テストは明示的に指定できます。

```bash
.venv/bin/python -m pytest -q archive/tests archive/mtg4/test_incoherent_batched_patch.py
```

第2章の現行 SSD 条件は `shifted_ssd` です。GPU 常駐との比較は [現行メモリ比較の実行方法](../docs/asm_memory_comparison_implementation.md) を参照してください。
