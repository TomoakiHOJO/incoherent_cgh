# Research context

Stable scientific assumptions and environment only. Working rules: [AGENTS.md](AGENTS.md).
For shared implementation, start at [optics/README.md](optics/README.md). For experiment settings and entry points, use [PROJECT_MAP.md](PROJECT_MAP.md).

## Objective and optical model

- Research: large-scale coherent/incoherent CGH using ASM, tiled shifted ASM, and stochastic sampling; assess reconstruction accuracy, runtime, and measured memory separately.
- Incoherent geometry: amplitude hologram -> Zh -> phase hologram -> Z1/Z2 -> screen(s). Z2 branches from the phase plane; it is not propagation through screen 1.
- The optimized amplitude is pixelwise, not a global scalar. Both holograms are shared across waves/screens. Coherent experiments may instead optimize phase plus a scalar amplitude; check the selected entry point.
- Independent incident fields have unit amplitude and uniformly distributed pixel phases. Sum tile contributions as complex fields before taking intensity; average intensities across incident waves.
- For the usual incoherent MSE objective, compare mean intensity with each target and sum screen losses. Complete all contributing gradients before one Adam update; averaging batch MSEs or updating per wave changes the objective. U-statistic studies have their own explicitly selected loss.
- Saved settings determine constraints and normalization. The usual amplitude projection is [0,4]; another bound changes the power budget. Do not normalize or clip reconstructed intensities before numerical evaluation unless explicitly part of the experiment.
- Reconstruction-quality comparisons use full learned holograms, conventional ASM on both stages, and common independent evaluation waves. Fixed-hologram propagation comparisons and separately optimized hologram comparisons answer different questions.
- Full ASM is a numerical reference, not an exact physical solution; sampling, padding, aperture/cropping, and band limits matter. Lower target MSE alone does not establish a more accurate propagation model.
- Execution families differ: manual-gradient memory comparisons, general autograd/recompute inverse experiments, and estimator studies are separate routes. Do not apply one family's settings to another.

## Environment and storage locations

| Item | Location / hardware |
|---|---|
| WSL2 local work | `/home/tomoaki/research/incoherent_cgh` |
| Project Python | `.venv/bin/python` from the project root |
| Windows hardware | RTX 3070 Ti, 8 GB VRAM; i7-12700; 16 GB system RAM |
| Mac work | `~/Documents/20264A/堀崎研/incoherent_cgh` |
| Local results | `outputs/` (coherent), `outputs_inc/` (incoherent); `diagnostics/` for investigations |
| Input data | `data/` |
| Final Drive experiments | `/mnt/g/マイドライブ/堀崎研/incoherent_cgh/experiments/` |

Runtime Python/PyTorch/CUDA versions must be measured per experiment, not assumed from old notes.
The Drive path is a destination, not evidence that it is mounted or synchronized.

## Optional references: select by task

- Execution families and comparison details: [code reference](docs/code_reference.md).
- Initial reference conditions and comparison cautions: [reference conditions](docs/reference_conditions.md). Saved settings/user instructions take precedence.
- Specific completed/follow-up studies: [research history](docs/research_history.md). This is optional historical context, not startup reading.
- Unfinished work across chats: [HANDOFF.md](HANDOFF.md), only when continuing that work.

## Research directions, not instructions to launch experiments

Investigate scale/accuracy trade-offs, two-screen evaluation, masks and tile sizes,
and measured throughput/memory. Multi-GPU and distributed RNG are future work;
changing RNG partition/backend does not automatically preserve the same fields.
