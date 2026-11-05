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

Before implementing new functionality, inspect existing code
and reuse appropriate functions in optics/ and utils/.

## Typical experimental parameters

Examples of previously investigated conditions:

- Wavelength: 633 nm
- Pixel pitch: 10 um
- Resolution: N = 256, 512, 1024
- Tile size: 64
- Propagation distances: 0.10 m and 0.15 m
- Input amplitude: 1

These are examples, not mandatory defaults.

## Development environments

### Mac

Primary portable development machine.

Project location:
~/Documents/20264A/堀崎研/incoherent_cgh

### Windows

Home desktop used for remote research and GPU computation.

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

Run computations locally inside WSL2, outside cloud-synced folders.
Do not compute directly on Google Drive.

GPU execution should be verified before relying on it.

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

Google Drive experiments destination:
/mnt/g/マイドライブ/堀崎研/incoherent_cgh/experiments/

After completing computation locally, copy only necessary deliverables:
- Create an independent folder containing the date and experiment name, for example YYYY-MM-DD_experiment-name.
- Save result images, CSV, JSON, and PowerPoint when needed.
- Include experiment conditions, random seeds (or mark them as not applicable), Git commit ID, and execution environment as described under Scientific reproducibility.
- Verify that Google Drive is mounted before saving. If it is not, stop saving and report it. Never create an ordinary local folder under /mnt/g as a substitute.
- If synchronization completion cannot be verified, report that limitation and do not claim cloud saving is complete.
- Do not overwrite existing experiment results without permission.

Do not commit large generated files or virtual environments to Git.

## Intended workflow

1. Receive research instructions from Mac or smartphone.
2. Develop or modify code using Codex.
3. Execute computational experiments on Windows WSL2.
4. Use GPU acceleration where appropriate.
5. Validate results and generate figures.
6. Prepare presentation slides when requested.
7. Save selected deliverables to Google Drive.
8. Review results from Mac or smartphone.

## Research presentations

- Use English for laboratory presentation slides unless otherwise specified.
- Clearly distinguish Level 1 and Level 2; keep content at the same level conceptually parallel.
- Do not use Level 3 as a general rule.
- Clearly distinguish experimental conditions, results, and discussion.
- Label figures and comparisons, and prioritize scientific accuracy over visual decoration.
- Do not fill missing results with speculation or claim results that were not actually obtained.

## Scientific reproducibility

For each important experiment, record:
- Git commit hash
- Experiment parameters
- Random seed, or an explicit indication that it is not applicable
- Software versions
- Computation environment
- Numerical results
- Output file locations

Never fabricate experimental results.

## Important notes

This document records project context and workflow.
It is not a substitute for reading the actual source code.

Read both AGENTS.md and PROJECT_CONTEXT.md at the start of every new Codex session. Update these documents as needed when research direction, methods, or environments change.
