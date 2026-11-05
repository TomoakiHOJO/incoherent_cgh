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

Planned project location:
~/research/incoherent_cgh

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

## Scientific reproducibility

For each important experiment, record:
- Git commit hash
- Experiment parameters
- Random seed, if relevant
- Software versions
- Computation environment
- Numerical results
- Output file locations

Never fabricate experimental results.

## Important notes

This document records project context and workflow.
It is not a substitute for reading the actual source code.

Update this document as research methods and environments evolve.
