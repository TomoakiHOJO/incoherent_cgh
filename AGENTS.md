# Instructions for Coding Agents

Read both AGENTS.md and PROJECT_CONTEXT.md at the start of every new Codex session and before making substantial changes.

## Development rules

1. Inspect the existing code before implementing new features.
2. Reuse functions and classes in optics/ and utils/ whenever possible.
3. Put reusable optical algorithms in optics/, not in experiment scripts.
4. Keep experiment scripts focused on configuration and execution.
5. Avoid modifying unrelated experiments.
6. Preserve numerical correctness and physical consistency.
7. Run appropriate tests after code changes.
8. Do not overwrite existing experiment results without permission.
9. Do not commit large output files, caches, or virtual environments.
10. Record experiment conditions, random seeds (or mark them as not applicable), Git commit ID, execution environment, and relevant software versions.

## Numerical experiments

- Prefer reproducible experiments.
- Record random seeds where applicable.
- Check tensor shapes, dtypes, devices, and sampling parameters.
- Distinguish numerical approximation errors from physical effects.
- Report failures and limitations explicitly.
- Never invent missing experimental results.

## Experiment execution

- Run computations locally inside WSL2 at /home/tomoaki/research/incoherent_cgh.
- Use the project Python interpreter: .venv/bin/python.
- GPU: NVIDIA GeForce RTX 3070 Ti (8 GB VRAM).
- Keep computation and temporary results outside cloud-synced folders; do not compute directly on Google Drive.

## GPU computation

- Use CUDA when available and appropriate.
- Avoid unnecessary CPU/GPU data transfers.
- Monitor GPU memory for large experiments.
- Be mindful of the RTX 3070 Ti's 8 GB VRAM limit.
- Provide CPU fallbacks where practical.

## Results and presentations

When preparing research slides:

- Use English for laboratory presentation slides unless otherwise specified.
- Clearly distinguish Level 1 and Level 2 information.
- Keep items at the same level conceptually parallel.
- Do not use Level 3 as a general rule.
- Prioritize scientific accuracy over visual decoration.
- Label figures, experimental conditions, and comparisons.
- Clearly distinguish experimental conditions, results, and discussion.
- Do not claim results that were not actually obtained or fill missing results with speculation.

## Git workflow

- Keep commits focused and descriptive.
- Do not commit secrets.
- Do not commit generated outputs unless explicitly requested.
- Prefer feature branches for substantial experimental changes.

## Data handling

- Source code is managed with GitHub.
- Research data and deliverables are managed with Google Drive.
- After local computation is complete, copy only necessary deliverables to the Google Drive experiments destination specified in PROJECT_CONTEXT.md.
- Create an independent folder for each experiment containing its date and experiment name (for example, YYYY-MM-DD_experiment-name).
- Save result images, CSV, JSON, and PowerPoint when needed, together with the experiment metadata required above.
- Verify that Google Drive is mounted before saving. If it is not, stop saving and report it; never create an ordinary local folder under /mnt/g as a substitute.
- Do not claim cloud saving is complete unless synchronization completion has been verified.

## Documentation maintenance

- Update AGENTS.md and PROJECT_CONTEXT.md as needed when research direction or the execution environment changes.
