# Project map

Start at [optics/README.md](optics/README.md) for shared implementation. Use this map to look up a specific experiment, its entry point, and related tests. Paths are relative to the repository root.
Status here is a navigation classification, not a claim that unlisted code is unused.

## Task routes

| Task / classification | Entry point | Implementation and next reference |
|---|---|---|
| Matched memory/time comparison: 2026-11-30 baseline | [benchmark_matched_asm_memory_20261130.py](example_inc/benchmark_matched_asm_memory_20261130.py) | [Frozen source manifest](archive/benchmarks/matched_native_rng_20261130/source_manifest.json) and [execution instructions](docs/asm_memory_comparison_implementation.md) |
| Shifted ASM A-method tile-width memory sweep | [benchmark_shifted_a_tile_memory.py](example_inc/benchmark_shifted_a_tile_memory.py) | Frozen streamed benchmark at N=256 with T/4 soft mask half-width. Reports per-stage CUDA peaks for full supported pairs or an explicitly labelled allocation probe. |
| Render matched benchmark charts: reporting | [plot_memory_time_comparisons.py](example_inc/plot_memory_time_comparisons.py) | Read the chosen run's configuration and small metrics first |
| Coherent inverse design and patch sampling | [inverseAwithtile_random_patch.py](examples/inverseAwithtile_random_patch.py), [two-screen variant](examples/inverseAandBwithtile_random_patch.py) | [coherent_inverse.py](optics/coherent_inverse.py), [patch_sampling.py](optics/patch_sampling.py); retained controls and I/O in the [code reference](docs/code_reference.md#experiment-boundaries) |
| Selected input tiles, spectrum and boundary diagnostics | [compare_sampled_input_tiles.py](examples/compare_sampled_input_tiles.py), [analyze_shifted_asm_spectrum.py](examples/analyze_shifted_asm_spectrum.py) | [sampled_shifted_asm.py](optics/sampled_shifted_asm.py), [spectral_diagnostics.py](optics/spectral_diagnostics.py), [tile_boundary_diagnostics.py](optics/tile_boundary_diagnostics.py) |
| General incoherent inverse design: supported separate route | [inverse_asm.py](example_inc/inverse_asm.py), [inverse_shifted_asm.py](example_inc/inverse_shifted_asm.py), [inverse_sampled_shifted_asm.py](example_inc/inverse_sampled_shifted_asm.py) | [incoherent_experiment.py](optics/incoherent_experiment.py), [incoherent.py](optics/incoherent.py); use only the relevant section of [CLI catalog](README.md#インコヒーレント光の実験) |
| Incoherent self/interference correction and losses: accuracy study | [study_phase_intensity_losses.py](example_inc/study_phase_intensity_losses.py) | [PhaseTileIntensityEstimator](optics/incoherent_phase_estimators.py); [dated study notes](docs/research_history.md#phase-plane-intensityloss-study-2026-11-24) |
| Incoherent U-statistic and gradient-variance study | [study_phase_u_statistic.py](example_inc/study_phase_u_statistic.py), [extend_phase_u_statistic.py](example_inc/extend_phase_u_statistic.py) | `residual_u_statistic` in the estimator module; continuation rules in history |
| One/both hologram thinning, U50; ASM or shifted | [study_two_plane_u50.py](example_inc/study_two_plane_u50.py) | [TwoPlaneTileIntensityEstimator](optics/incoherent_two_plane_estimators.py), [shifted backend](optics/incoherent_shifted_estimators.py); this is not C output-patch learning |
| Full-screen shifted ASM thinning, independent residual product and U100 | [study_shifted_thinning.py](example_inc/study_shifted_thinning.py) | Uses inverse amplitude retention under independent random illumination and termwise phase correction. Checkpointed wave batches and full-ASM evaluation. Set the training wave count with `--train-wavefronts` and update count with `--steps`. Use `train-full` for the unthinned MSE baseline. |
| Phase-only 4/16 U-statistic wavefront sweep with cosine learning rate | [study_shifted_thinning.py](example_inc/study_shifted_thinning.py) | `train-wavefront-sweep <output>` pairs M = 15, 30, 50, 100 with 20,000, 15,000, 10,000, 8,000 updates. Each uses cosine decay from 0.05 to 0 and 300 full-screen ASM evaluation waves. `plot-wavefront-sweep <output>` regenerates the update–MSE figures and summary CSV from completed runs. |
| Phase-only 4/16 U-statistic learning-rate control | [study_shifted_thinning.py](example_inc/study_shifted_thinning.py) | `train-phase-lr-comparison <output>` defaults to M = 15. Add `--comparison-wavefronts 30 50 100` to use the historical budgets of 15,000, 10,000, and 8,000 updates in separate subdirectories. Trains fixed 0.025 and step decay (0.05, 0.02, 0.01 over the first quarter, second quarter, and final half). `report-phase-lr-comparison <output>` accepts the same option and plots the four schedules at each fixed M. |
| Balanced phase-tile pairs and sampled adjoint | [study_phase_tile_proposals.py](example_inc/study_phase_tile_proposals.py) | M = 40 and LR 0.05 (default fixed; pass `--lr-schedule cosine` to decay 0.05 to 0). Random and balanced phase masks share a two-group residual-product loss. Full and sampled phase-plane adjoints share a full-tile forward MSE. Select `--case random_pairs_u` or `--case balanced_pairs_u` for all 780 pairs. To compare weights with one shared 20-mask balanced set, use `--case balanced_shared_u780 --case balanced_shared_u` for 780 pairs counted once versus 800 terms with the 20 same-mask pairs counted twice. Repeat `--case` to select cases and use `--steps` for the per-case budget. |
| Random and balanced phase-tile masks with the all-pairs loss | [study_phase_tile_u_comparison.py](example_inc/study_phase_tile_u_comparison.py) | Fixed LR 0.05, phase-only 4/16, and 10,000 updates by default. Use `--train-wavefronts 40` or `80`, and `--sampling random` or `balanced` for a single method. The balanced method uses independently randomized groups of 20 masks and includes every wavefront pair in the loss. Logs are under `m40/` or `m80/` by sampling method. |
| All-tile Shifted ASM wavefront and learning-rate sweep | [study_shifted_thinning.py](example_inc/study_shifted_thinning.py) | `train-full-wavefront-sweep <output>` runs M = 15, 30, 50, 100 for 10,000, 7,500, 5,000, 4,000 updates with all 16 tiles at each hologram plane and MSE of the wavefront-averaged intensity. Each M uses fixed 0.05 and cosine decay from 0.05 to 0, evaluated on 300 common full-screen ASM waves. `report-full-wavefront-sweep <output>` regenerates the PDF slides and summary CSV. |
| Matched native RNG 30-wavefront thinning, A observation | [benchmark_matched_thinning.py](example_inc/benchmark_matched_thinning.py) | [Frozen source manifest](archive/benchmarks/matched_native_rng_20261130/source_manifest.json) and [manual adjoints](example_inc/matched_thinning_adjoint.py) with inverse amplitude retention and termwise phase correction. Use `validate` to compare with batched autograd and [report_matched_thinning_performance.py](example_inc/report_matched_thinning_performance.py) to plot completed measurements. |
| Coherent thinning: second/fourth field moments | [study_coherent_phase_thinning.py](examples/study_coherent_phase_thinning.py) | [coherent_sampling.py](optics/coherent_sampling.py); [derivation](docs/coherent_phase_thinning_unbiased.md) |
| Coherent independent-mask count: second-order residual U loss | [study_coherent_mask_count.py](examples/study_coherent_mask_count.py), [B1 reference extension](examples/extend_coherent_mask_count_b1.py) | Same optical primitives; distinct loss from previous row. [History](docs/research_history.md#coherent-independent-mask-count-study-2026-11-25) |
| Archived methods and slide preparation | [archive/README.md](archive/README.md) | Legacy SSD/out-of-core, GS, MTG4 and dated diagnostics |
| Tile size/resolution accuracy: study-specific route | [compare_shifted_tile_accuracy.py](example_inc/compare_shifted_tile_accuracy.py), [compare_tile_length_resolution.py](example_inc/compare_tile_length_resolution.py) | Read the selected script/configuration; historical masks/iteration settings are not universal defaults |
| Full-screen all-tile Shifted ASM tile-width sweep | [study_full_shifted_tile_sweep.py](example_inc/study_full_shifted_tile_sweep.py) | Trains with cached lattice FFT for both intervals and all widths. Use `--mask-type hard` for a hard-mask control. Evaluates both intervals with full-screen ordinary ASM and saves MSE, PSNR, mean intensity, and CUDA training peaks. |

## Directory classification

| Directory | How to use it |
|---|---|
| `optics/` | Shared optical models, gradients, estimators, and execution kernels. Start with the [implementation guide](optics/README.md) |
| `utils/` | Shared run orchestration, measurement, storage, figures, and independent control implementations |
| `examples/`, `example_inc/` | Experiment settings, calls to shared code, and experiment-specific storage and figures. Entry points are independently importable |
| `tests/` | Small correctness references; select by implementation family below |
| `diagnostics/` | Active validation, and saved records of dated investigations |
| `archive/` | Retired entry points, dedicated algorithms, MTG4 scripts, and historical source snapshots |
| `docs/` | Optional topic details and historical notes; not mandatory startup reading |
| `outputs/`, `outputs_inc/`, `data/` | Research data, not source navigation. Open only requested experiment files |

Unlisted scripts remain **unclassified**. Use filename/symbol searches within the relevant directory;
inspect callers before labeling a file historical, reusable, or obsolete.

## Verification routes

- Matched benchmark: [test_asm_memory_comparison.py](tests/test_asm_memory_comparison.py), [test_coherent_memory_comparison.py](tests/test_coherent_memory_comparison.py); read the implementation guide for the broader validation scope.
- General model, patch APIs, or CUDA kernel: find the named class/function in `tests/` before selecting tests; do not automatically run every GPU benchmark.
- Estimators: [test_incoherent_phase_estimators.py](tests/test_incoherent_phase_estimators.py), [test_incoherent_sampling_moments.py](tests/test_incoherent_sampling_moments.py), [test_incoherent_two_plane_estimators.py](tests/test_incoherent_two_plane_estimators.py), [test_incoherent_shifted_estimators.py](tests/test_incoherent_shifted_estimators.py).
- Coherent sampling: [test_coherent_sampling.py](tests/test_coherent_sampling.py).
- Module boundaries and relocated algorithms: [test_experiment_boundaries.py](tests/test_experiment_boundaries.py).

## Maintaining this map

Add or amend only the affected route when an entry point or its test relationship changes. Maintain the shared implementation index in [optics/README.md](optics/README.md).
Put detailed CLI examples in the existing topic guide, not here. Do not append run logs,
MSE tables, or new historical narratives to startup documents.
