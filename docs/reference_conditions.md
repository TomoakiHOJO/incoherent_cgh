# Reference conditions and comparison cautions

Optional: consult when choosing or interpreting experiment settings.
These are initial reference examples, not the latest requested experiment plan.
Current entry points are indexed in [PROJECT_MAP.md](../PROJECT_MAP.md).

## Initial incoherent reference conditions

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


## Accuracy considerations and comparison policy

- Compare propagation methods using identical holograms and incident wavefronts, and use common display scales. Keep fixed-hologram propagation comparisons distinct from comparisons of separately optimized holograms.
- Similar mean screen intensities do not establish matching intermediate complex fields or coherence. Check the amplitude-to-phase propagation separately when its accuracy matters.
- Full ASM is a numerical reference, not an automatically exact physical solution. Sampling, padding, finite apertures, and cropping can affect results; central cropping after Zh represents the finite phase-hologram aperture.
- Tiled shifted ASM uses local FFTs and band limits. Agreement at one geometry does not guarantee accuracy for other distances, tile sizes, masks, or inputs. A lower target MSE alone does not prove a more accurate propagation model.
- Stochastic patches may extend outside the screen. Only target-overlapping pixels contribute to the loss; pixels outside the target are not trained toward zero. A correction equalizes mean pixel weighting, but does not by itself establish an unbiased estimate of full-screen shifted-ASM MSE because the propagation approximation can depend on patch position.
- Assess reconstruction quality, complex-field error where relevant, power, runtime, and measured peak memory separately. Use full-screen evaluation when reporting stochastic optimization results.

## Legacy geometry names

Earlier one-screen settings used z1 for current Zh and z2 for current Z1.
The configuration loader converts that notation: an old z2 does not by itself
mean a second screen. Inspect the configuration schema before interpreting it.
