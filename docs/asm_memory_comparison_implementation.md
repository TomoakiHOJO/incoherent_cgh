# 共通9枚をそろえたメモリ比較の実行方法

11月30日のメモリ比較は、当時のコードと依存ファイルを固定した版で再計測する。
[保存したソースの一覧](../archive/benchmarks/matched_native_rng_20261130/source_manifest.json)と
[当時の計測仕様](../archive/benchmarks/matched_native_rng_20261130/source/docs/asm_memory_comparison_policy.md)を参照する。
実行時はソースと既存の `data/targets/pepper.tiff` のSHA-256を確認し、使用したソースの情報を
`reference_source.json` に保存する。GitHubへの接続は不要。

## 実行

WSL2のプロジェクト直下から、プロジェクトのPythonを使う。N=256・T=64で
通常ASMとタイル方式を比較する場合は次のように実行する。既存の測定結果を残すため、新しい出力先を指定する。

```bash
.venv/bin/python example_inc/benchmark_matched_asm_memory_20261130.py \
  outputs_inc/matched_20261130_n256_t64 \
  --case 256 64 --method asm_gpu --method shifted_gpu --observation patch \
  --wavefronts 30 --warmups 1 --updates 3
```

各N/T/方式は独立した子プロセスで実行される。
GPUテストなど、別のGPU処理とは同時実行しない。
条件別JSONと全条件の`comparison.json`を保存する。
既定の3方式は`asm_gpu`、`shifted_gpu`、`shifted_ssd`。
`--method`で選べる。`--scratch-parent`はローカルWSLディスクの既存フォルダの絶対パスを指定する。
SSD作業ファイルは条件ごとの一時フォルダへ置き、測定後に削除する。

`--coherent`を付けると、コヒーレントの通常ASM/C方式とC方式のSSD保持を比較する。
共通状態は位相・ターゲット・位相勾配・Adam一次/二次状態の5枚と、
log振幅・その勾配・Adam一次/二次状態の4スカラー。振幅はexp(log振幅)、
伝播距離30 mm、学習率0.02で、位相の射影はしない。入射ランダム波面は使わない。
保存先の切替と全勾配→全モーメント→全パラメータの順序はインコヒーレントと同じ。
コヒーレントの共通5枚とインコヒーレントの共通9枚を混同しない。

既定はseed 45で選ぶ画面内の整列したT×Tパッチ。
各反復で位置を選び直すが、全方式で同じ位置列を使う。
損失はパッチ内MSE、正規化は1/T²。確率的選択の画素補正は掛けない。
`--observation full`では全画面MSE（1/N²）になる。この2条件の結果は混ぜない。
全画面shiftedでは出力タイルを順に処理し、逆伝播時に平均強度と残差も再生成する。

## 第4回MTGと同じ時間・メモリ図を作る

GPU保持の通常ASMとshifted ASMを計測し、各条件の時間とピークメモリを横並びにする。
`--region` は省略すると、今回の既定値（通常ASMはN×N、shifted ASMはT×T）で計測する。

```bash
RUN=outputs_inc/matched_native_rng_repeat

.venv/bin/python example_inc/benchmark_matched_asm_memory_20261130.py "$RUN/t64" \
  --case 128 64 --case 256 64 --case 512 64 \
  --method asm_gpu --method shifted_gpu --observation patch \
  --wavefronts 30 --warmups 1 --updates 3
.venv/bin/python archive/mtg4/report_mtg4_figures.py "$RUN/t64" --performance-only

.venv/bin/python example_inc/benchmark_matched_asm_memory_20261130.py "$RUN/t512" \
  --case 1024 512 --case 2048 512 --case 4096 512 \
  --method asm_gpu --method shifted_gpu --observation patch \
  --wavefronts 30 --warmups 1 --updates 3
.venv/bin/python archive/mtg4/report_mtg4_figures.py "$RUN/t512" --performance-only
```

各計測フォルダの `performance_figures/` にPNG・SVG・PDFと集計CSVが入る。時間は3更新の総時間の中央値に当たる実更新を内訳表示し、誤差線は最小〜最大。GPUメモリは3更新中の最大allocated。

SSDとの比較も含むT=512の独立4図が必要な場合は、3方式を `"$RUN/incoherent"` に計測し、`.venv/bin/python example_inc/plot_memory_time_comparisons.py "$RUN" --scope incoherent` で作図する。

## 共通の計算と保存先

- 光学条件: 波長633 nm、ピッチ10 µm、Zh=30 mm、Z1=50 mm、パディング各軸2倍。
- 実数float32、複素数complex64、伝達関数の位相計算float32。
- shiftedのみソフトマスク、半幅16 pitch単位、Nyquist端点平均あり。通常ASMは無マスク。
- 学習用波面は、通常ASMでN×Nを一括生成し、shifted ASMでタイルごとのseedからT×TをGPUで再生成する。基準seedは43。各方式内で順・逆伝播の波面を再現し、同じ条件のshifted GPU/SSD間でも波面を揃える。
- 旧計測条件の再現には `--region R` を指定する。実際の乱数生成単位は `result.json` の `execution_layout.random_generation_region` に記録する。
- 振幅初期値1、位相seed 42の一様乱数、Pepper赤チャネルの最大値正規化ターゲット。
- Adam: 学習率0.05、β=(0.9,0.999)、ε=1e-8。振幅[0,4]、位相[0,2π)へ射影。

`optics/cgh_comparison_state.py`が共通9枚の寿命と更新を管理する。
GPU版は9個の独立したN×Nテンソルを保持し、`.grad`を別に作らない。
SSD版は同じ9個のfloat32 memmapファイルを保持する。演算するタイルを読み出し、
勾配加算・モーメント・パラメータ更新をGPUで計算して書き戻す。
全画面GPUコピー、全画面CPU実数コピー、波面/中間複素場のSSD保存は作らない。
初期化時のCPUターゲット・乱数バッファは測定前に解放する。

反復開始時に両勾配を0にし、全波面・全観測領域の寄与を積算する。
その完了後、全タイルのモーメントを更新し、続いて全タイルのパラメータを更新する。
勾配0のタイルでもモーメントの減衰とパラメータ更新を行う。
SSD書き戻しは同期コピーで依存順序を守り、両勾配・全モーメント・両パラメータの
各完了時に該当ファイルをflushする。I/Oとflushを段階別時間に含める。
OSページキャッシュは使用し、CPUのRAM使用量がT²だけになるとは扱わない。

## キャッシュ・スキップ・再計算

両区間のH（通常ASM）/H0（shifted）とFFT計画を測定前に準備する。
H/H0は読み取り専用で保持し、shiftedのシフト/マスク込みHは1タイル対専用で生成する。
随伴でこの専用Hを上書きしてよいが、H0は変更しない。
FFTは共通の`TileAdjointFFT`を使う通常の2次元FFT。行列別FFTへの分解はしない。

`optics/tile_support.py`へ既存SSD版の支持範囲判定を移し、両保存先で共有した。
Nyquistとfloat32丸めを保守的に含む外側判定で、全周波数0の保証がある対だけを省略する。
保証できないマスク/条件は全対へ戻る。`--no-skip`で一致検証できる。
Zh/Z1の判定可能性、対象数、省略数を各反復に記録する。
Zhの候補数は、その観測パッチへ残った位相タイルに対する候補数である。

既定は既存`StreamedIncoherentPatches.accumulate`を使う。
`--paired`では再伝播と随伴を1組内で続けて実行するが、GPU/SSDの両方に同じ設定を適用する。
全M波面の計算グラフや中間場を保存しない。手動勾配は一次微分の専用経路であり、
学習対象のHや高階微分をサポートする一般autograd経路ではない。

通常ASMは`MemoryEfficientAngularSpectrum.propagate_manual`を順方向・随伴の
両方に使う。3構成の計算経路では`autograd.Function.apply`、
`torch.autograd.grad/backward`、`Tensor.backward`を呼ばない。
それらを禁止した状態で複数反復が完了する回帰テストをCPU/CUDAで実行する。
autogradはテストで独立した精度基準を作る用途に残す。

## メモリ指標と内訳

ウォームアップ後、9枚をその領域のまま初期状態へ戻す。
初期化時ピークと反復ピークは別に記録する。段階は順伝播・recompute/逆伝播・
モーメント更新・パラメータ更新。段階別ピークの最大を1反復の総ピークPとする。
異なる時刻の最大容量を足さない。

GPU常駐2方式はP、P−C9、補助のP−C7を記録する（C9=36N² bytes）。
SSD版はPそのものを報告し、C9を差し引かない。
H/H0と周波数ベクトルは方式固有領域として主指標に含める。
prepared時のBと保持配列のshape/dtype/共有storage、P−Bも保存する。
allocatedとreservedを分け、cuFFTの要求workspaceも区間ごとに記録する。
workspaceはTorch経由の確保なのでallocatedピークに含まれる。
CUDAコンテキストやライブラリの計画ハンドル等の全GPU使用量はこの値に含まれない。

`--audit`は診断用で、演算後の最大allocated付近に生存するstorageを弱参照で記録する。
viewを同じstorageとしてまとめ、形状・dtype・bytes・生成演算を保存する。
診断のオーバーヘッドがあるので速度の報告には通常の実行を使う。
allocator統計が主要指標で、追跡リストを理論的な最小必要量とは呼ばない。

主な一時領域と最終使用は以下のとおり。実測ピークでは同時に生存しているものだけを数える。

| 配列 | 通常ASM | shifted | 確保から最終使用まで |
|---|---|---|---|
| 平均強度→dL/dI | 全観測ではN²、パッチではT² float32 | T² float32 | 平均化から対象出力領域の全波面逆伝播まで |
| 入力a·w | N² complex64 | T² complex64 | Zh入力構築からZh伝播終了まで |
| 位相変調前の場 | N² complex64 | T² complex64 | 再伝播から位相勾配への最終寄与まで |
| 位相変調後の場 | N² complex64 | T² complex64 | exp(iθ)乗算からZ1伝播終了まで |
| 出力場→出力複素勾配 | N² complex64 | T² complex64 | Z1伝播からZ1随伴終了まで |
| 位相面随伴場 | N² complex64 | T² complex64 | Z1随伴から対応するZh随伴終了まで |
| 振幅面随伴場 | N² complex64 | T² complex64 | Zh随伴から振幅勾配積算まで |
| FFT主配列 | (2N)² complex64 | (2T)² complex64 | 1回のFFT→乗算→IFFTと切り出しコピーまで |
| シフト用H | — | (2T)² complex64 | マスク完成後から対象対の最終伝播/随伴まで |
| w / exp(iθ) / 実数勾配寄与 | 通常ASMはN、shifted ASMはT | shifted ASMはT | 乗算・積算後に解放 |

## 検証

```bash
.venv/bin/python -m pytest -q tests/test_asm_memory_comparison.py tests/test_coherent_memory_comparison.py
```

各方式の手動微分を、そのHと通常のPyTorch FFTから構成したautograd基準に比較する。
旧SSDの回帰テストと再現手順は [archive](../archive/README.md) を参照。
GPU/SSD shifted間は複数反復の勾配・全Adam状態・パラメータを比較する。
通常ASMとshiftedの完全一致は要求しない。
追加テストは方式ごとの波面生成単位、旧R指定での波面再生、ランダム/一様位相、パッチ/全観測、スキップ有無、
Nyquist境界、判定不可時のfallback、勾配領域再利用、更新の全体バリアを含む。


## 2026-11-26: 通常ASMをN×N単位で実行

通常ASMでは、Tは観測パッチを指定するためだけに使う。入力場構築、位相乗算、
位相・振幅勾配の計算・積算、Adamのモーメント更新・パラメータ更新・射影はN×N単位。
全勾配の完成→両パラメータの全モーメント更新→パラメータ更新という順序は維持する。
コヒーレント通常ASMの全体振幅勾配も、全面の寄与から1回で和を計算する。

この時点では、同じR領域seedで波面を生成し、通常ASMでは各R領域を
1回ずつ生成してN×Nへ組み立てる。a*wとして使用後に解放し、逆伝播では再生成する。
TがRより小さい場合の同じR領域の重複生成をなくす。shifted側の生成・省略・積算方式は維持。
2026-11-30以降の既定の生成単位は「共通の計算と保存先」を参照。

通常ASMのAdam分母や位相乗算の一時領域もN由来になるため、旧ピーク値の使い回しは不可。
result.jsonのexecution_layoutにelementwise_side、adam_side、random_generation_region、
observation_side、改訂識別子を記録する。既定のパッチ比較は両方式とも同じパッチ内MSEであり、
通常ASMの出力を全面伝播後に切り出す。全面観測は引き続き--observation fullで別条件とする。

元仕様書の「通常ASMもT単位でAdam・小領域勾配を処理する」という部分に対する、
ユーザー指示による実装方針の更新。旧実験の記録は変更しない。
