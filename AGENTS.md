# Instructions for Coding Agents

Read both AGENTS.md and PROJECT_CONTEXT.md at the start of every new Codex session and before making substantial changes.

These are the default rules for research work in this repository; apply them without requiring the user to repeat them in each session.

## Development rules

1. Inspect the existing code before implementing new features.
2. Prioritize reuse of existing functions and classes in optics/ and utils/.
3. Put reusable optical algorithms in optics/, not in experiment scripts.
4. Keep experiment scripts focused on configuration and execution.
5. Avoid modifying unrelated experiments.
6. Preserve numerical correctness and physical consistency.
7. Run appropriate tests after code changes.
8. Do not overwrite existing code or experiment results without authorization. Treat a request to modify specific code as authorization for those edits; preserve unrelated code and user changes.
9. Do not commit large output files, caches, or virtual environments.
10. Record experiment conditions, random seeds (or mark them as not applicable), Git commit ID, execution environment, and relevant software versions.

## Numerical experiments

- Prefer reproducible experiments.
- Check tensor shapes, dtypes, devices, and sampling parameters.
- Distinguish numerical approximation errors from physical effects.
- Report failures and limitations explicitly.
- Never invent missing experimental results.
- Treat reference experiment conditions as examples, not fixed requirements; use each experiment's saved settings to interpret its results.

## Experiment execution

- Use Mac for routine development, lightweight experiments, and research discussion.
- Use Windows WSL2 for large experiments and GPU computation, working locally at /home/tomoaki/research/incoherent_cgh.
- State which environment actually performed the work; do not imply that work on Mac ran on Windows.
- Use the project Python interpreter: .venv/bin/python.
- GPU: NVIDIA GeForce RTX 3070 Ti (8 GB VRAM).
- Keep computation and temporary results outside cloud-synced folders; do not compute directly on Google Drive.

## GPU computation

- Use CUDA when available and appropriate.
- Avoid unnecessary CPU/GPU data transfers.
- Monitor GPU memory for large experiments.
- Be mindful of the RTX 3070 Ti's 8 GB VRAM limit.
- Provide CPU fallbacks where practical.
- GPU computation is available on Windows; distinguish that capability from future GPU parallelization and memory-efficiency improvements, and verify any claimed gains by measurement.

## Results and presentations

When preparing research slides:

- Use Japanese for research presentation slides by default; use English only when explicitly requested.
- Use pure black (#000000) for all slide text, including titles, body text, table text, chart labels, axes, and legends.
- Make slides concise, readable, and centered on figures.
- Clearly distinguish Level 1 and Level 2 information.
- Keep items at the same level conceptually parallel.
- Do not use Level 3 as a general rule.
- Prioritize scientific accuracy over visual decoration.
- Label figures, experimental conditions, and comparisons.
- Clearly distinguish experimental conditions, results, and discussion.
- Do not claim results that were not actually obtained or fill missing results with speculation.
- Clearly identify past experiment results and their source; never present them as new results.

## Git workflow

- At the start of work, run `git status` and fetch the configured remote to check for updates. Report pre-existing uncommitted changes and preserve unrelated work. If remote access fails, report it rather than treating cached tracking information as current.
- When the user says "GitHubに反映して", review the diff, run checks and tests appropriate to the changes, then commit and push the requested work. Editing code alone does not authorize an automatic push; push only when requested.
- When the user says "最新のコードを取得して", inspect uncommitted changes and differences from the remote, then run `git pull --ff-only` if it is safe. Do not discard or automatically stash unrelated changes to make a pull succeed.
- Before pushing, check for new remote commits again. If the remote has advanced, inspect the situation and integrate only when the change is clearly safe and within the requested scope.
- If there are conflicts, unexpected changes, or a need to rewrite history, stop the affected Git operation and report the situation before proceeding.
- Never run `git reset --hard` or force-push without explicit permission.
- Stage only reviewed files within the requested scope. Do not add untracked or ignored research data, experiment results, or generated artifacts without an explicit request to include them in Git.
- After synchronization, report the commit ID, branch, working-tree status, and whether local and remote branches are synchronized. If an operation is blocked by permissions or connectivity, report the failed operation and what remains incomplete.
- Keep commits focused and descriptive.
- Do not commit secrets.
- Prefer feature branches for substantial experimental changes.

## Data handling

- Source code is managed with GitHub.
- Research data and deliverables are managed with Google Drive.
- After local computation is complete, save final figures, tables, and research materials to an experiment-specific folder at the Google Drive experiments destination specified in PROJECT_CONTEXT.md.
- Create an independent folder for each experiment containing its date and experiment name (for example, YYYY-MM-DD_experiment-name).
- Save result images, CSV, JSON, and PowerPoint when needed, together with the experiment metadata required above.
- Verify that Google Drive is mounted before saving. If it is not, stop saving and report it; never create an ordinary local folder under /mnt/g as a substitute.
- Do not upload intermediate or temporary experiment files by default.
- Verify Google Drive synchronization completion after copying. If completion cannot be verified, report the limitation and do not claim cloud saving is complete.

## Documentation maintenance

- Update AGENTS.md and PROJECT_CONTEXT.md as needed when research direction or the execution environment changes.
