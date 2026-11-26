# Code reference: roles and execution families

Start at [optics/README.md](../optics/README.md) to locate the shared implementation. This page records details about execution families, independent controls, and archive routes.

## Current matched benchmark: authoritative documents

Use [execution and validation instructions](asm_memory_comparison_implementation.md)
first, and the [comparison policy](asm_memory_comparison_policy.md) only when its
requirements are relevant. In particular, the implementation guide's **2026-11-26**
section owns the dense-ASM revision previously added to PROJECT_CONTEXT.md:
whole-field execution versus observation-patch size, R-region replay, optimizer
scratch size, and `execution_layout` provenance. Use that layout for new
measurements and label earlier tiled-elementwise ASM results separately.
Autograd reference tests do not imply autograd is used by the manual production path.

## General inverse and historical execution notes

The following notes were retained from the pre-split context. "Current" in a
historical sentence refers to that execution family, not a global default.

## Implemented propagation and gradient methods

- Full ASM provides the conventional propagation reference.
- `BandLimitedAngularSpectrum` in `optics/bandlimited_asm.py` provides an explicit full-window ASM with the existing shifted-ASM mask at zero shift. It inherits full-ASM padding/cropping, supports leading wavefront dimensions, and builds transfer phase in float64. The mask uses the full padded window. Its unmasked option provides a matching precision control; existing ASM defaults and experiment method selection remain unchanged. Check padding convergence and complex-field error as well as mean intensity when choosing a mask.
- Tiled shifted ASM includes all input-to-output tile contributions. The current incoherent experiments use the version that caches transfer functions and processes tile pairs together.
- Sequential tiled shifted ASM processes tile pairs in turn. Under matching conditions it represents the same propagation model, up to numerical differences; use it as a candidate when comparing runtime and memory.
- Stochastic output-patch shifted ASM is implemented for inverse problems. Every selected output patch receives contributions from all input tiles; final evaluation reconstructs the full screen.
- The stochastic patch module shares field-independent transfer functions across wavefronts and recompute passes. It batches leading wavefront dimensions and retains only the latest patch cache per propagator, invalidating it when geometry, mask, dtype or device changes. The full-screen shifted propagator still loops over wavefronts; this patch change is not general multi-GPU or out-of-core execution.
- Propagation methods can be selected independently for Zh and each screen in inverse experiments. For reconstruction-image and quality comparisons between optimization methods, use conventional full-field ASM at Zh and on every active screen. Evaluate the full learned holograms on the full screen with common held-out wavefronts. Record the training propagators and any training-only tile mask or gain separately.
- For propagation-method validation, the saved-hologram forward comparison fixes Zh to full ASM and selects the screen propagation methods. Historical optimizations may have used shifted ASM at Zh; preserve and report their saved conditions.
- Direct differentiation retains the graph for all training wavefronts. Recompute first evaluates mean intensity without a graph, then uses the same wavefronts and patches to accumulate gradients in batches. It preserves the finite-wavefront objective and gradient up to numerical differences, trading extra forward computation for less activation memory.

Accumulate all wavefront and screen contributions before performing one Adam
update per iteration. Averaging separate batch MSEs or updating Adam per batch
would change the optimization procedure.

The general inverse-experiment paths and the dedicated memory benchmarks have
separate execution policies. Sequential execution alone does not guarantee
tile-sized training memory: direct autograd may retain intermediate data until
backward. `IncoherentTilewiseUpdate` uses manual propagation adjoints and now
accumulates real hologram gradients on the execution device by default;
`gradient_storage="host"` remains an explicit alternative. The original
`benchmark_tilewise_cgh.py` selects device accumulation for ASM/ASM and retains
host accumulation for its mixed/tiled comparisons; saved metadata records this.


## Older execution paths

See the [archive inventory](../archive/README.md) for the historical CLI paths.

Dedicated SSD-backed updates are implemented in `archive/optics/ssd_asm.py` and
`archive/optics/ssd_tilewise_cgh.py`, with entry points in
`archive/example_inc/benchmark_ssd_asm.py` and `archive/example_inc/benchmark_ssd_cgh.py`.
They use local file-backed arrays for holograms, targets, gradients, Adam states,
and full ASM intermediate fields. All wavefront contributions are accumulated
before one Adam update. Random wavefront tiles are regenerated on the execution
device from replayed seeds. Full ASM still uses ordinary whole-grid padded 2D
FFTs; no row/column FFT decomposition is used. Shifted ASM reuses the existing
in-place tile kernels and omits only tile pairs outside the conservative support
of the soft mask. The optional paired backward reuses each tile pair's transfer
and illumination for its recomputation and adjoint. These SSD implementations
are separate from the existing inverse-experiment memory/speed modes.

SSD benchmark timings include file transfers and stage-output flushes, with OS
page caching enabled. Their defaults are one wavefront, one update and no
warmup; use `--wavefronts 30` and `--repeats` on the four-method benchmark when
comparing the later 30-wavefront experiments. Report these settings separately
from warmup-based resident benchmarks and distinguish allocated, reserved, and
FFT workspace memory.

## Experiment boundaries

- Keep experimental geometry, budgets, seeds, output paths and report figures in
  the entry points. Call `optics/` for reusable propagation, optimization,
  sampling, and evaluation. Use `utils/` for checkpoints, experiment file formats,
  timing, CSV/JSON, and report styling.
- Coherent patch variants pass run settings and samplers to
  [coherent_patch_runs.py](../utils/coherent_patch_runs.py). The numerical updates
  are in [coherent_inverse.py](../optics/coherent_inverse.py). The three origin
  samplers use the historical Python RNG draw order. The incoherent screen
  sampler keeps its Torch generator and shared-origin policy.
- The U-statistic and coherent thinning extensions share file/checkpoint
  orchestration in `utils/` and numerical operations in `optics/`. The
  phase-U continuation's source-hash checks still cover its original estimator
  and propagation modules.
- The matched memory benchmark uses `optics.image_utils.TargetRows`, which
  converts only requested rows to float32. Both matched comparison models use
  the shared `optics.tile_support.window_at` and Adam update primitives. The
  archived out-of-core forward verifier still uses the sequential reference
  after measuring RSS.
- [optical_reference.py](../utils/optical_reference.py) and
  [incoherent_checks.py](../utils/incoherent_checks.py) contain independent
  expected-value calculations. Some dated diagnostics exercise the public
  experiment entry points end to end.
