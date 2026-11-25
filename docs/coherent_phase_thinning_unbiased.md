# Coherent phase-hologram thinning: unbiased intensity-MSE gradients

Entry point: `examples/study_coherent_phase_thinning.py`.
Reusable algorithm: `optics/coherent_sampling.py`.

The experiment optimizes a pixelwise phase and one global positive amplitude
`A = exp(log_amplitude)`. There is one phase hologram and a screen at z1=0.05 m.
Illumination is spatially uniform and coherent. No random incident wavefronts
or incoherent intensity averaging are introduced.

## Why an intensity gain alone is insufficient

Let `Q=16`, let `P` be the selected linear optical propagation, and let
`u = A exp(i phase)`. For independently sampled uniform k-subsets `S_r`, define

```
U = P(u)
z_r = (Q/k) P(mask(S_r) * u)
```

Each `z_r` is an unbiased **complex-field** estimator of `U`. Its squared
magnitude and its intensity-MSE are not generally unbiased. Coherent light
does not eliminate the randomness introduced by the tile masks.

## Loss used here

For B independent masks (default50), average ordered products with distinct
**sample indices**:

```
U2 = mean_{r != s} Re(z_r conj(z_s))
U4 = mean_{r,s,t,v all distinct} Re(z_r conj(z_s) z_t conj(z_v))
L_hat = mean_pixels(U4 - 2*target*U2 + target^2)
```

The selected tile sets may overlap between samples; forbidding overlap would
change their independence. Distinct sample indices do not require distinct
physical hologram tiles.

Independence gives `E[U2] = |U|^2` and `E[U4] = |U|^4`. Therefore

```
E[L_hat | current parameters] = mean_pixels((|U|^2 - target)^2).
```

The mask distribution is parameter-independent and has finite support, so
differentiating its finite expectation proves unbiased raw phase and
log-amplitude gradients. This statement is for the **training propagator**;
shifted-ASM training gradients need not equal ordinary-ASM gradients. It does
not imply unbiased Adam updates or improved finite-iteration reconstruction.

The general distinct-sample U-statistic framework is described by
[Hoeffding (1948)](https://doi.org/10.1214/aoms/1177730196). The complex fourth
moment formula here is obtained by direct expansion and verified by exhaustive
enumeration, rather than taken as an optical result from that paper.

## Efficient exact reduction

Define `S=sum(z)`, `S11=sum(|z|^2)`, `S20=sum(z^2)`,
`S21=sum(z |z|^2)`, `S22=sum(|z|^4)`. The fourth numerator is

```
|S|^4 - 2 Re(S20 conj(S)^2) - 4 S11 |S|^2
      + |S20|^2 + 2 S11^2 + 8 Re(S21 conj(S)) - 6 S22.
```

Divide by `B(B-1)(B-2)(B-3)`. The second numerator is `|S|^2-S11`, divided
by `B(B-1)`. This is O(B*pixels), not a fourfold loop over samples. All terms
differentiate, including both positive and negative terms. Negative estimates
and losses are not clamped. Statistical reductions use complex128/float64;
optical phase generation and propagation use float32/complex64.

Because illumination is fixed, each selected input tile's screen field can be
computed once and reused in all masks by linearity. Only the union of selected
tiles is propagated. k describes the number retained in **one mask**, not the
total number participating in an update. With50 masks, this union often contains
all16 tiles. Consequently this experiment tests the stochastic objective, not
a guaranteed speed improvement over one full ASM propagation. Actual optical
propagations and nominal mask selections are recorded separately.

For k=16, the mask is deterministic and one full-field exact MSE replaces the
otherwise repeated identical statistical samples.

## Defaults and commands

N256, T64, wavelength633nm, pitch10um, padding2, z1=5cm. The target is pepper's
red channel with maximum normalization. Common random initial phase uses CPU
seed42; independent mask permutations use seed10042. Initial global amplitude1.
Adam learning rate0.05 decays by cosine to zero at each condition's endpoint.

The requested conditions are k=16,8,4,2; k=1 is omitted. Defaults use
`updates=2000*16/k`, namely2000,4000,8000,16000. This equalizes expected nominal
mask selections per tile when B is constant, not runtime or actual FFT count.
`--updates` can instead fix the same update count for every selected condition.

```bash
.venv/bin/python -u examples/study_coherent_phase_thinning.py \
  outputs/2026-11-25_coherent_phase_thinning_unbiased \
  --counts 16 8 4 2 --z1 0.05 --propagation asm
```

`--propagation shifted` selects the existing full-screen tile propagator with
soft half-width T/4, boundary0.5 and Nyquist averaging. Assessment always uses
ordinary ASM with all16 tiles and fixed coherent incidence, without an intensity
gain. `--fixed-amplitude` optionally freezes the amplitude to1.

The initial settings and provenance are saved in `config.json`. k-specific
arrays/results/histories, comparison images, CSV/JSON and README are generated.
Evaluation occurs every50 updates; resumable checkpoints every250. An identical
command resumes a checkpoint; different settings require a different folder.
Completed cases are not optimized again. After computation the existing Drive
copy mechanism copies only final files and excludes checkpoints. Background
copying alone cannot certify cloud synchronization. `--no-drive-copy` keeps
results local. Computation always runs outside cloud-synced folders.

## Validation

`tests/test_coherent_sampling.py` compares moment formulas and gradients with
explicit distinct-index products, exhaustive mask expectations with full-field
loss/gradients, phase and scalar-amplitude gradients, finite differences,
shared-tile vs direct masked propagation, and interrupted/resumed Adam states.
CPU/GPU short runs exercise all four retained-tile counts. These checks are not
long-run convergence or accuracy results.
