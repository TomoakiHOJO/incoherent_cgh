# Research history and experiment decisions

Optional reference for reproducing specific studies; do not read at every session.
Extracted from PROJECT_CONTEXT.md on 2026-11-26. These are dated records, not
instructions to rerun studies or evidence of current job completion. Saved run
configuration/results govern numerical claims. Code routes live in PROJECT_MAP.md.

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
[derivation and execution](coherent_phase_thinning_unbiased.md).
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

### Historical parameter examples

Examples of previously investigated conditions:

- Wavelength: 633 nm
- Pixel pitch: 10 um
- Resolution: N = 256, 512, 1024
- Tile size: 64
- Propagation distances: 0.10 m and 0.15 m
- Input amplitude: 1

These are examples, not mandatory defaults.
