# この変更は撤回済み

共通カーネルのタイル畳み込みは、タイル化したshifted BL-ASMを維持する研究仕様に合わないため、採用しない。

- `examples/tiled_shifted_asm.py` は `before/tiled_shifted_asm.py.txt` と同じ内容へ復元した。
- `optics/shifted_asm.py` は一度も変更していない。
- 共通カーネル方式の追加クラスとテストは、実行対象から外して `withdrawn_common_kernel/*.py.txt` に保存した。
- 比較数値・画像は別方式による参考結果であり、shifted BL-ASMの修正結果として扱わない。
- 今後の対象は、タイルFFT、shiftの位相項、shiftに応じたBL-ASMの帯域制限を維持した実装の検証と修正である。

先の「エネルギー増大が直った」という説明は研究対象の修正を示していなかった。元のshifted BL-ASMのエネルギー増大は、現時点で未解決である。
