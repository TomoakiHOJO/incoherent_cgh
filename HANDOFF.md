# Handoff — 2026-11-26

## Current task

Separate retired methods and slide-only work from the thesis code. Keep the
coherent ASM / all-tile shifted ASM / A–C comparison, the matched GPU and SSD
benchmark, hologram-plane thinning controls, and the additional propagation
and implementation comparisons.

## Repository state

- The [archive inventory](archive/README.md) gives the moved entry points,
  their tests, and the relationship to the live `shifted_ssd` condition.
- Start at the [optics guide](optics/README.md) for shared implementation.
  The [project map](PROJECT_MAP.md) covers live experiment entry points. The
  default test suite is `tests/`. Archived tests run by explicit path.
- Dated source snapshots are under the archive, and research data and results
  remain at their original paths. The [experiment writing guide](docs/experiment_coding_guide.md)
  has small runnable examples and parameter tables.
- The work was prepared on `implementation/matched-asm-memory-policy`.
  Recheck Git status and the configured remote before a new change.
