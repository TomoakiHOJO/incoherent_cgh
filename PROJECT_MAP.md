# Project map

Start at [optics/README.md](optics/README.md) for shared implementation. Use this map to look up a specific experiment, its entry point, and related tests. Paths are relative to the repository root.
Status here is a navigation classification, not a claim that unlisted code is unused.

## Task routes

| Task / classification | Entry point | Implementation and next reference |
|---|---|---|
| Matched memory/time comparison: primary benchmark route | [benchmark_matched_asm_memory.py](example_inc/benchmark_matched_asm_memory.py) | [MatchedIncoherentComparison](optics/asm_memory_comparison.py), [MatchedCoherentComparison](optics/coherent_memory_comparison.py); [execution instructions](docs/asm_memory_comparison_implementation.md), policy only if needed |
| Render matched benchmark charts: reporting | [plot_memory_time_comparisons.py](example_inc/plot_memory_time_comparisons.py) | Read the chosen run's configuration and small metrics first |
| Coherent inverse design and patch sampling | [inverseAwithtile_random_patch.py](examples/inverseAwithtile_random_patch.py), [two-screen variant](examples/inverseAandBwithtile_random_patch.py) | [coherent_inverse.py](optics/coherent_inverse.py), [patch_sampling.py](optics/patch_sampling.py); retained controls and I/O in the [code reference](docs/code_reference.md#experiment-boundaries) |
| Selected input tiles, spectrum and boundary diagnostics | [compare_sampled_input_tiles.py](examples/compare_sampled_input_tiles.py), [analyze_shifted_asm_spectrum.py](examples/analyze_shifted_asm_spectrum.py) | [sampled_shifted_asm.py](optics/sampled_shifted_asm.py), [spectral_diagnostics.py](optics/spectral_diagnostics.py), [tile_boundary_diagnostics.py](optics/tile_boundary_diagnostics.py) |
| General incoherent inverse design: supported separate route | [inverse_asm.py](example_inc/inverse_asm.py), [inverse_shifted_asm.py](example_inc/inverse_shifted_asm.py), [inverse_sampled_shifted_asm.py](example_inc/inverse_sampled_shifted_asm.py) | [incoherent_experiment.py](optics/incoherent_experiment.py), [incoherent.py](optics/incoherent.py); use only the relevant section of [CLI catalog](example_inc/README.md) |
| Incoherent self/interference correction and losses: accuracy study | [study_phase_intensity_losses.py](example_inc/study_phase_intensity_losses.py) | [PhaseTileIntensityEstimator](optics/incoherent_phase_estimators.py); [dated study notes](docs/research_history.md#phase-plane-intensityloss-study-2026-11-24) |
| Incoherent U-statistic and gradient-variance study | [study_phase_u_statistic.py](example_inc/study_phase_u_statistic.py), [extend_phase_u_statistic.py](example_inc/extend_phase_u_statistic.py) | `residual_u_statistic` in the estimator module; continuation rules in history |
| One/both hologram thinning, U50; ASM or shifted | [study_two_plane_u50.py](example_inc/study_two_plane_u50.py) | [TwoPlaneTileIntensityEstimator](optics/incoherent_two_plane_estimators.py), [shifted backend](optics/incoherent_shifted_estimators.py); this is not C output-patch learning |
| Coherent thinning: second/fourth field moments | [study_coherent_phase_thinning.py](examples/study_coherent_phase_thinning.py) | [coherent_sampling.py](optics/coherent_sampling.py); [derivation](docs/coherent_phase_thinning_unbiased.md) |
| Coherent independent-mask count: second-order residual U loss | [study_coherent_mask_count.py](examples/study_coherent_mask_count.py), [B1 reference extension](examples/extend_coherent_mask_count_b1.py) | Same optical primitives; distinct loss from previous row. [History](docs/research_history.md#coherent-independent-mask-count-study-2026-11-25) |
| Archived methods and slide preparation | [archive/README.md](archive/README.md) | Legacy SSD/out-of-core, GS, MTG4 and dated diagnostics |
| Tile size/resolution accuracy: study-specific route | [compare_shifted_tile_accuracy.py](example_inc/compare_shifted_tile_accuracy.py), [compare_tile_length_resolution.py](example_inc/compare_tile_length_resolution.py) | Read the selected script/configuration; historical masks/iteration settings are not universal defaults |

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
