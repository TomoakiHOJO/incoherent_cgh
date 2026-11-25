# Incoherent CGH Research - Project Context

## Research objective

Develop computational methods for large-scale computer-generated
holography (CGH), with a particular focus on incoherent illumination
and memory-efficient wave propagation.

Main research directions:
- Angular Spectrum Method (ASM)
- Shifted ASM and band-limited propagation
- Tiled wave propagation
- Memory-efficient forward and backward propagation
- Multi-plane CGH optimization
- Extension from coherent to incoherent CGH

## Research background

The project investigates how to reduce computational cost and
memory usage for large-scale CGH.

Conventional full-field ASM requires large FFT operations and
can consume substantial memory during gradient-based optimization.

Tiled propagation methods aim to reduce peak memory usage
by processing smaller spatial regions.

However, tiled propagation introduces challenges involving
sampling, bandwidth limitations, off-axis propagation,
numerical accuracy, and computational overhead.

## Existing implementation

Important directories:

- optics/: Reusable optical propagation functions and classes
- examples/: Coherent CGH experiments
- example_inc/: Incoherent CGH experiments
- tests/: Validation tests
- utils/: General utilities
- diagnostics/: Experimental diagnostics and investigations
- data/: Input images and research data
- outputs/: Coherent experiment results
- outputs_inc/: Incoherent experiment results

Before experimental or development work, inspect existing research code
and prioritize reuse of appropriate functions in optics/ and utils/.
Do not overwrite existing code or experiment results without authorization.
A request to modify specific code authorizes those edits; preserve unrelated code and user changes.

Detailed arguments, script usage, and output-file conventions belong in
[example_inc/README.md](example_inc/README.md). Keep this document focused on
research decisions, implemented methods, reference conditions, and open questions.

## Incoherent optical model and geometry

- Zh: amplitude hologram plane to phase hologram plane.
- Z1: phase hologram plane to screen 1.
- Z2: phase hologram plane to screen 2; both screens branch from the same phase plane, rather than propagating through screen 1.
- A disabled Z2 means a single-screen experiment. Two-screen optimization is implemented; the initial reference experiments used one screen.
- Earlier one-screen settings used z1 for the current Zh and z2 for the current Z1. The configuration loader converts this legacy notation; do not interpret an old z2 as a second screen without checking its schema.

Incident wavefronts have unit amplitude and independent, uniformly distributed
pixel phases in [0, 2*pi). Each wavefront propagates through a spatially varying
amplitude hologram, then a phase hologram, and finally to the screen(s).
Contributions from input tiles are summed as complex amplitudes before computing
intensity; intensities from independent incident wavefronts are then averaged.

The optimized variables are pixelwise amplitude a(x,y) and phase theta(x,y).
Both holograms are shared across all incident wavefronts and active screens.
Amplitude is not a single global scalar: after each optimizer update, values
below 0 are clipped to 0 and values above 4 are clipped to 4 by default.
Inverse experiments can set a different numerical upper bound with
`--amplitude-max`; the saved `amplitude_bounds` take precedence. This changes
the allowed input-power budget, not the physical transmittance of a device.

The objective is the sum, over active screens, of the MSE between mean
reconstructed intensity and target intensity. Each target is normalized to a
maximum of 1. Reconstructed intensity is neither renormalized nor clipped for
optimization or numerical evaluation; display limits are separate.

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

Dedicated SSD-backed updates are implemented in `optics/ssd_asm.py` and
`optics/ssd_tilewise_cgh.py`, with entry points in
`example_inc/benchmark_ssd_asm.py` and `example_inc/benchmark_ssd_cgh.py`.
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

### Matched comparison of GPU-resident ASM and shifted ASM memory

As of 2026-11-19, the active comparison direction does not use SSD offloading
for conventional ASM. Existing SSD implementations remain historical/separate
paths. The proposed reimplementation policy is recorded in
[docs/asm_memory_comparison_policy.md](docs/asm_memory_comparison_policy.md).
It keeps both methods' holograms, targets, Adam states, and gradient accumulators
on the GPU; matches transfer-cache lifetime and wavefront regeneration policy;
and reports total peak memory alongside the peak after subtracting explicitly
defined common arrays. The primary adjusted metric subtracts all nine common
float32 planes, including both full-screen gradient accumulators. Both gradients
must be complete before tilewise Adam moment updates; parameter updates follow
the moment sweep. Gradient arrays remain allocated for reuse across iterations.
Transfer caches remain part of method-specific memory.
The matched resident shifted-ASM comparison enables conservative zero-transfer
tile-pair skipping at both Zh and Z1, reusing the SSD path's support-bound logic
without SSD offloading. Only provably zero contributions may be omitted; forward,
recompute, and adjoint paths must agree, and zero-gradient Adam updates still run.
An additional SSD-offloaded configuration is implemented for shifted ASM only.
It stores all nine full-screen float32 arrays (amplitude, phase, target, both
gradients, and four Adam states) on local SSD and transfers only tiles to the
GPU. It matches the resident shifted-ASM optical, replay, pruning, and update
policies; gradients complete before the moment sweep and subsequent parameter
sweep. Transfer caches stay on the GPU. The SSD configuration reports its actual
GPU peak without subtracting the nine arrays that are already offloaded.
The policy now has a separate implementation in
`optics/asm_memory_comparison.py` with the entry point
`example_inc/benchmark_matched_asm_memory.py`. The existing inverse experiments
and historical SSD benchmarks keep their independent execution policies.
`optics/cgh_comparison_state.py` shares the nine-plane storage and global
Adam barriers across the three configurations. `optics/tile_support.py` shares
the conservative exact-zero support test with the historical SSD code.
Random generation region R is independent of propagation tile T through
`optics/region_wavefront_replay.py`. Patch and full-screen observation are
separate options; full-screen shifted backward regenerates tile residuals.
The matched production paths use manual propagation and derivatives throughout,
including `MemoryEfficientAngularSpectrum.propagate_manual` for full ASM;
they never enter `autograd.Function.apply`. Autograd remains an independent
test reference and is preserved in unrelated differentiable experiment APIs.
The same measurement entry point also supports `--coherent`: one 30 mm stage,
scalar exp(log-amplitude), and phase optimization with learning rate 0.02.
Its common retained state is five N² float32 planes plus four float32 scalars;
it reuses the storage and global Adam barriers of the incoherent implementation.
`example_inc/plot_memory_time_comparisons.py` produces eight standalone charts
from paired coherent/incoherent runs, with common GPU state red and remaining
GPU memory green. SSD-offloaded common state is not added to the GPU bars.
See [implementation and validation instructions](docs/asm_memory_comparison_implementation.md).
Measured results are stored separately with their source hashes and conditions;
this context does not turn historical benchmark values into policy-compliant
measurements.

## Current reference experiment conditions

These conditions describe the initial incoherent reference experiments, not
fixed requirements for future work. Each experiment's saved settings take
precedence over this table, script defaults, and recollections from discussion.

| Quantity | Reference condition |
|---|---|
| Wavelength | 633 nm, single wavelength |
| Pixel pitch / resolution | 10 um / 256 x 256 pixels |
| Geometry | Zh = 0.03 m, Z1 = 0.05 m, Z2 disabled |
| Screen 1 target | Pepper image, red channel, maximum normalized to 1 |
| Initial holograms | Amplitude 1 at every pixel; random phase |
| Optimization | Adam, 1,000 iterations, amplitude and phase learning rates both fixed at 0.05 |
| Training illumination | 30 newly sampled wavefronts per iteration |
| Evaluation illumination | 300 wavefronts, independent of training and reused for comparisons |
| Random seeds | Base/initial phase 42; training 43; evaluation 44; patch sampling 45 |
| Full ASM sampling | Zero-padding by 2 along each axis, followed by central cropping; no frequency window |
| Tiled shifted ASM sampling | 64 x 64 tiles; zero-padding by 2 along each axis; band limit with a soft mask, transition half-width 16 pitch units in phase-gradient coordinates (not FFT frequency bins), boundary weight 0.5 for hard masks, Nyquist endpoint averaging enabled |

The training generator continues from seed 43 across iterations; it is not
reseeded at every iteration. Evaluation resets its independent generator so
initial, final, and periodic evaluations use the same wavefronts without
advancing the training generator. Patch sampling uses a separate generator.

Earlier coherent patch experiments include a fixed learning rate of 0.02 and
some scheduled learning rates; do not apply the incoherent reference rate to
those results. Experimental records, rather than a common assumed rate, are
authoritative.

### Historical parameter examples

Examples of previously investigated conditions:

- Wavelength: 633 nm
- Pixel pitch: 10 um
- Resolution: N = 256, 512, 1024
- Tile size: 64
- Propagation distances: 0.10 m and 0.15 m
- Input amplitude: 1

These are examples, not mandatory defaults.

## Accuracy considerations and comparison policy

- Compare propagation methods using identical holograms and incident wavefronts, and use common display scales. Keep fixed-hologram propagation comparisons distinct from comparisons of separately optimized holograms.
- Similar mean screen intensities do not establish matching intermediate complex fields or coherence. Check the amplitude-to-phase propagation separately when its accuracy matters.
- Full ASM is a numerical reference, not an automatically exact physical solution. Sampling, padding, finite apertures, and cropping can affect results; central cropping after Zh represents the finite phase-hologram aperture.
- Tiled shifted ASM uses local FFTs and band limits. Agreement at one geometry does not guarantee accuracy for other distances, tile sizes, masks, or inputs. A lower target MSE alone does not prove a more accurate propagation model.
- Stochastic patches may extend outside the screen. Only target-overlapping pixels contribute to the loss; pixels outside the target are not trained toward zero. A correction equalizes mean pixel weighting, but does not by itself establish an unbiased estimate of full-screen shifted-ASM MSE because the propagation approximation can depend on patch position.
- Assess reconstruction quality, complex-field error where relevant, power, runtime, and measured peak memory separately. Use full-screen evaluation when reporting stochastic optimization results.

## Development environments

### Mac

Primary portable development machine for routine code development, lightweight
experiments, and research discussion.

Project location:
~/Documents/20264A/堀崎研/incoherent_cgh

### Windows

Home desktop used for large experiments and GPU computation. Experiments can
be requested remotely through Windows Codex from a smartphone.

Hardware:
- Intel Core i7-12700
- 16 GB DDR4 RAM
- NVIDIA GeForce RTX 3070 Ti (8 GB VRAM)

Software:
- Windows with WSL2 Ubuntu
- Python 3.12
- Git
- CUDA-capable NVIDIA driver
- PyTorch installed in project virtual environment

WSL2 local working directory:
/home/tomoaki/research/incoherent_cgh

Python interpreter (relative to the working directory):
.venv/bin/python

Run Windows computations locally inside WSL2, outside cloud-synced folders.
Do not compute directly on Google Drive.

GPU computation is available on Windows. Verify CUDA use and record the actual
device for each run; further parallelization and memory-efficiency improvements
remain research and implementation tasks, rather than prerequisites for GPU use.
Use CUDA when available and appropriate for the computation; retain practical CPU fallbacks and respect the 8 GB VRAM limit.

## Synchronization strategy

GitHub (private repository):
- Source code
- Tests
- Configuration files
- Documentation

Google Drive:
- Research slides
- Input data
- Figures
- Experimental results
- CSV and JSON outputs

Google Drive experiments destination on Windows WSL2:
/mnt/g/マイドライブ/堀崎研/incoherent_cgh/experiments/

After completing computation locally, save final figures, tables, and research materials to an experiment-specific folder:
- Create an independent folder containing the date and experiment name, for example YYYY-MM-DD_experiment-name.
- Save result images, CSV, JSON, and PowerPoint when needed.
- Include experiment conditions, random seeds (or mark them as not applicable), Git commit ID, and execution environment as described under Scientific reproducibility.
- Verify that Google Drive is mounted before saving. If it is not, stop saving and report it. Never create an ordinary local folder under /mnt/g as a substitute.
- Do not upload intermediate or temporary experiment files by default.
- Verify Google Drive synchronization completion after copying. If completion cannot be verified, report that limitation and do not claim cloud saving is complete.
- Do not overwrite existing experiment results without permission.

Do not commit large generated files or virtual environments to Git.

## Intended workflow

1. Receive research instructions from Mac or smartphone.
2. Develop or modify code using Codex.
3. Execute lightweight experiments on Mac and large/GPU experiments on Windows WSL2; identify the environment used for each run.
4. Use GPU acceleration where appropriate.
5. Validate results and generate figures.
6. Prepare presentation slides when requested.
7. Save final deliverables to the Google Drive experiment folder and verify synchronization completion.
8. Review results from Mac or smartphone.

## Research presentations

- Use Japanese for research presentation slides by default; use English only when explicitly requested.
- Use pure black (#000000) for all slide text, including titles, body text, table text, chart labels, axes, and legends.
- Make slides concise, readable, and centered on figures.
- Clearly distinguish Level 1 and Level 2; keep content at the same level conceptually parallel.
- Do not use Level 3 as a general rule.
- Clearly distinguish experimental conditions, results, and discussion.
- Label figures and comparisons, and prioritize scientific accuracy over visual decoration.
- Do not fill missing results with speculation or claim results that were not actually obtained.
- Clearly identify past experiment results and their source; never present them as new results.

## Scientific reproducibility

For each experiment, record:
- Git commit hash
- Experiment parameters
- Random seed, or an explicit indication that it is not applicable
- Software versions
- Computation environment
- Numerical results
- Output file locations

Never fabricate experimental results.

## Open research and implementation tasks

- Extend the reference experimental evaluation to two screens, building on the implemented shared-hologram, two-screen model.
- Evaluate full ASM at Zh with independently selected screen propagation methods, and investigate how intermediate complex-field errors affect final intensity.
- Measure runtime and peak memory for batched, sequential, and stochastic propagation under comparable conditions; do not infer memory savings solely from tile size or execution order.
- Improve GPU throughput through wavefront/FFT batching and suitable tile grouping, and investigate memory-efficient or out-of-core forward/backward execution.
- Consider multi-GPU wavefront or tile distribution as future work. Preserve the global mean-intensity objective and one optimizer update per iteration; multi-GPU execution is not part of the current incoherent implementation.
- If wavefront generation is distributed, design reproducible seeds using stable iteration/wavefront identifiers. Do not assume a changed RNG scheme or CPU/GPU backend reproduces the existing CPU stream exactly.
- Study convergence and accuracy as wavefront count, geometry, sampling, padding, tile size, and masks change, including stochastic output-patch sampling.

## Important notes

This document records project context and the default research workflow. Apply these rules in future sessions without requiring the user to repeat them.
It is not a substitute for reading the actual source code.

Read both AGENTS.md and PROJECT_CONTEXT.md at the start of every new Codex session. Update these documents as needed when research direction, methods, or environments change.


## Phase-plane intensity/loss study (2026-11-24)

A separate ordinary-ASM/ASM accuracy experiment compares historical inverse-p
intensity correction with self/cross inclusion-probability correction and an
independent residual-product loss. See `optics/incoherent_phase_estimators.py`
and `example_inc/study_phase_intensity_losses.py`.
It uses standard autograd for both self/cross terms and both product-loss branches,
while existing manual-gradient memory benchmarks retain their own execution policies.
For Q=16 and retained k>=2, alpha=16/k and beta=240/(k(k-1)). Pair-corrected
intensity is unbiased over masks for the same finite wavefront set. Ordinary
MSE still includes a variance penalty. Two independent 15-wavefront/mask groups
remove that penalty in expected residual-product loss relative to the infinite
wavefront mean, without guaranteeing improved finite-iteration optimization.
Negative corrected values/losses are retained. Final evaluation always uses the
full learned holograms with ordinary ASM/ASM and common independent 300 waves.
The current comparison uses seed42 only by user choice and retains k=16,8,4,2,
with 32000/k updates and a 0.05-to-zero cosine schedule. Historical results are
reused and labelled; their missing per-condition timings are not invented.

A follow-up keeps the same seed42 initialization, mask streams, update budgets,
and 300-wavefront evaluation, but uses 50 independent wavefronts in each of the
two residual-product branches (100 total) for k=8 and k=4. This changes optical
tile exposure and computation per update, not the number of Adam updates or masks.
The runner exposes `--cross-group-wavefronts` and `--counts`; nondefault branch
counts require an independent output directory and pair_cross-only execution.

The U-statistic follow-up uses independent phase masks per wavefront and averages
all off-diagonal residual products. `residual_u_statistic` and the batched mask
estimator reuse ordinary ASM; only loss reduction uses float64 for cancellation.
`example_inc/study_phase_u_statistic.py` performs preflight, a fixed16-trial
gradient diagnostic, IV_A30-wave/8000-update and IV_B100-wave/2400-update runs,
aggregation and final Drive copying without interactive monitoring. Both retain
the historical8000-update cosine horizon. Historical III_B is compared at its
stored2400-update metric; its final8000-update image is explicitly outside budget.

The subsequent100-wavefront U-statistic extension continues to8000 updates with
the same cosine horizon and restores the saved2250 checkpoint. Its replayed2400
parameters and reconstruction must match the original2400 endpoint before it
continues. The original equal-budget results remain unchanged; the extension is
stored under `extended_100_wavefronts_8000` with its own comparisons and metadata.

The M=50 two-plane U study (`example_inc/study_two_plane_u50.py`) retains4 of16
tiles in amplitude only or phase only for8000 updates, and in both independently
for32000 updates. Both holograms remain optimization variables. Two-plane
finite-wave intensity correction uses tensor-product inclusion weights over
amplitude/phase tile indices (400,-320,-320,256 for k=4 at both), not a global
16x gain. `optics/incoherent_two_plane_estimators.py` reuses full-window ASM and
direct autograd. Leading FFT batch splitting is selected by short GPU timing;
spatial grids, propagation precision and the loss stay unchanged. Final
evaluation remains full-hologram ASM/ASM with the common300 held-out waves.

A both-plane k=8 follow-up uses the same M=50/seed42 model for8000 updates,
with independent8-of16 masks at each plane for every wavefront and alpha=2,
beta=30/7 in each axis of the tensor-product correction. Exact activation
checkpointing splits only the incident-wave batch and reuses explicit masks
and waves in backward. All50 estimates still enter one global U-statistic loss
and one Adam update. This is a capacity/throughput choice, not a different
optical approximation. Extra recompute forward propagations are counted.

The U50 runner also exposes `--propagation shifted` for training both stages
with the existing cached selected-tile shifted ASM speed operator. Full-screen
sampling, independent masks, inclusion corrections and global U loss are shared
with the ordinary-ASM path; this is not C-method output-patch training.
`optics/incoherent_shifted_estimators.py` isolates the backend selection and
always evaluates full learned holograms using ordinary ASM/ASM. The N256/T64
runner records the default soft-mask half-width16=T/4, boundary0.5, Nyquist
averaging, fixed float32 transfer phase and tile padding2. Leading FFT and
checkpoint wave batches are explicit options and preserve the optical model.
It is an accuracy/speed implementation, not a tile-sized-memory benchmark.

## Coherent phase-hologram thinning (2026-11-25)

`examples/study_coherent_phase_thinning.py` optimizes one phase hologram and a
single global exp(log_amplitude) under fixed uniform coherent illumination.
The requested retained counts are16,8,4,2 (one tile omitted), with z1=5cm.
Defaults inherit N256/T64,633nm,10um,padding2 and a0.05-to-zero cosine schedule;
updates2000*16/k follow the earlier nominal tile-exposure convention. There are
no random incident wavefronts. Instead50 independent masks generate complex-field
Horvitz estimators. Distinct-mask second/fourth U moments yield an unbiased
full-hologram intensity-MSE and raw phase/log-amplitude gradients, conditional
on current parameters and the chosen training propagator. Adam updates and
finite-iteration accuracy are not asserted unbiased or improved.
Reusable algorithms are in `optics/coherent_sampling.py`; see
[derivation and execution](docs/coherent_phase_thinning_unbiased.md).
Shared input-tile fields avoid redundant propagation across deterministic
illumination samples. k is per mask, and the union across50 masks can contain
all16 tiles; this is not a speed claim. Training selects ordinary/shifted ASM;
held-out reconstruction always uses all tiles with ordinary ASM. Original
incoherent studies and memory benchmarks keep their own execution policies.

## Coherent independent-mask-count study (2026-11-25)

`examples/study_coherent_mask_count.py` is a separate comparison of B=2,4,8,16,32
with k=4, a shared16000-mask sequence, and8000,4000,2000,1000,500 Adam updates.
It uses the previous coherent N256/T64/z1=5cm/seed42/global-amplitude model with
ordinary ASM, lr0.05 cosine to each endpoint. This study uses alpha4/beta20
self/interference intensity correction followed by the existing SECOND-order
residual U loss. It never calls the fourth-order loss used by the earlier
coherent-mask study. Both methods retain their separate behavior.
`CoherentTileMaskEstimator.corrected_intensity_estimates` adds the shared optical
primitive. Across-mask tile-field sharing is explicitly disabled for this
comparison: every condition has64000 forward and64000 adjoint field propagations.
Evaluations/diagnostics are counted separately. A fixed-initial-hologram16-trial
vector-gradient diagnostic reports covariance trace, true-gradient error, cosine,
and phase/log-amplitude components. V1,V2 are independently sampled conditional
projections of the B2 gradient kernel, not fitted to the observed B curve.
A finite enumeration test verifies the Hoeffding variance relation.
The pipeline performs preflight, diagnostics, short timing, resumable training,
plots, budget validation, and final Drive copying without AI monitoring.
Compatible saved references are included only when model/target/initial state
can be verified; missing references are reported rather than rerun.

The coherent mask-count comparison now has an explicitly biased B1 reference,
added by `examples/extend_coherent_mask_count_b1.py` into the same study folder.
It retains k4, alpha4/beta20 corrected intensity, initial state, ordered mask
stream,16000 masks and64000 forward/64000 adjoint propagations. One corrected
intensity uses ordinary MSE per update, hence16000 updates with the same0.05
cosine endpoints. U2 is not defined atB1 and no unbiased-gradient claim is made.
The original B2–32 raw data and gradient diagnostic remain unchanged; the earlier
aggregate images/tables are archived under comparison_before_B1. Combined plots
mark B1 as a reference, and the U2 variance theory/best-condition conclusions
exclude B1. The new16-trial B1 diagnostic and source/provenance are saved separately.
