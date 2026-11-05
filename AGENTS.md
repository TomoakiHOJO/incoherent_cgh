# Instructions for Coding Agents

Read PROJECT_CONTEXT.md before making substantial changes.

## Development rules

1. Inspect the existing code before implementing new features.
2. Reuse functions and classes in optics/ and utils/ whenever possible.
3. Put reusable optical algorithms in optics/, not in experiment scripts.
4. Keep experiment scripts focused on configuration and execution.
5. Avoid modifying unrelated experiments.
6. Preserve numerical correctness and physical consistency.
7. Run appropriate tests after code changes.
8. Do not overwrite important experiment results without permission.
9. Do not commit large output files, caches, or virtual environments.
10. Record experiment parameters and relevant software versions.

## Numerical experiments

- Prefer reproducible experiments.
- Record random seeds where applicable.
- Check tensor shapes, dtypes, devices, and sampling parameters.
- Distinguish numerical approximation errors from physical effects.
- Report failures and limitations explicitly.
- Never invent missing experimental results.

## GPU computation

- Use CUDA when available and appropriate.
- Avoid unnecessary CPU/GPU data transfers.
- Monitor GPU memory for large experiments.
- Be mindful of the RTX 3070 Ti's 8 GB VRAM limit.
- Provide CPU fallbacks where practical.

## Results and presentations

When preparing research slides:
- Clearly distinguish Level 1 and Level 2 information.
- Keep items at the same level conceptually parallel.
- Avoid Level 3 unless necessary.
- Prioritize scientific accuracy over visual decoration.
- Label figures, experimental conditions, and comparisons.
- Do not claim results that were not measured.

## Git workflow

- Keep commits focused and descriptive.
- Do not commit secrets.
- Do not commit generated outputs unless explicitly requested.
- Prefer feature branches for substantial experimental changes.

## Data handling

- Source code is managed with GitHub.
- Research data and deliverables are managed with Google Drive.
- Keep local computation and temporary results outside cloud-synced folders.
- Do not assume Google Drive upload has succeeded without verification.
