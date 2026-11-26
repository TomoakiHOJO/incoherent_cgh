# Instructions for Coding Agents

Apply these defaults unless the user's task specifies otherwise.

## Start and read only what the task needs

- At a new session, read this file and [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md).
- For a continuation, read [HANDOFF.md](HANDOFF.md). Use the [optics guide](optics/README.md) to locate the shared implementation.
- Read the relevant `optics/` source and tests. Use [PROJECT_MAP.md](PROJECT_MAP.md) when you need a particular experiment entry point, its settings, or its command. Read only the relevant route.
- Before substantial changes, check whether these two startup documents changed; reread changed sections. Do not repeatedly reread unchanged guidance in the same session.
- Search names first (`rg --files` or `git ls-files`), then symbols in named files, then bounded source sections. Expand scope when dependencies or evidence require it; documentation is a locator, not proof of implementation behavior.
- Exclude `.venv*`, caches, `data/`, `outputs/`, and `outputs_inc/` from general code searches. Do not recursively dump logs, checkpoints, arrays, or large JSON. For a requested past result, inspect its configuration and small summary first, then only the required metrics/artifacts.
- Do not investigate unrelated experiments. If a route is missing or uncertain, inspect the smallest plausible entry point and mark the uncertainty rather than declaring old code unused.

## Development and numerical correctness

- Start new experiments by looking for reusable propagation, optimization, sampling, and evaluation in `optics/`. Import the applicable functions and classes directly. Use `utils/` for generic I/O, plotting, and measurement. Keep experiment scripts focused on conditions, calls, and outputs.
- When a new numerical tool may be useful across experiments, discuss its intended uses, the existing code it can extend, and its interface with the user before adding it to `optics/`. Carry out any implementation already agreed with the user.
- Preserve numerical correctness and physical consistency. Check shapes, dtypes, devices, sampling, loss normalization, RNG replay, and gradient/update timing when relevant.
- Preserve unrelated code, experiments, results, and user changes. A request to modify named code authorizes those edits, not unrelated overwrites or deletions.
- Use reproducible conditions. Saved experiment settings govern historical results; reference examples are not universal defaults.
- Distinguish numerical approximations from physical effects. Report failures and limitations; never invent results or infer measured gains from implementation alone.
- Run checks proportional to the change: small CPU output/loss/gradient comparisons for optical changes; multistep state checks for optimizer changes; short CUDA checks for CUDA/FFT/memory changes. Use existing tests. Documentation-only changes need link/content checks, not GPU experiments.
- For long runs, prefer existing logging, checkpoints, resume, and evaluation facilities. Avoid repeated AI monitoring; do not add experiments beyond the agreed plan.

## Execution and records

- Machine locations, interpreter, hardware, and Drive destination are owned by PROJECT_CONTEXT.md. Use its project interpreter; compute locally outside cloud-synced folders.
- Use Mac for routine development/light work and Windows WSL2 for large/GPU runs. State the actual execution environment; verify CUDA use and respect available VRAM. Avoid unnecessary transfers; retain CPU fallbacks where practical.
- Record conditions, seeds (or not applicable), Git commit, relevant software versions, and execution environment. For dirty source, record source hashes or the relevant diff as well.
- Distinguish allocated, reserved, FFT workspace, and whole-device usage when reporting memory. Do not claim future GPU parallelization or efficiency as measured capability.

## Git and data protection

- At work start, run `git status` and fetch the configured remote. Report pre-existing changes; preserve them. If fetch fails, report it rather than treating cached tracking data as current.
- Pull only when requested and safely possible with `git pull --ff-only`; do not discard or automatically stash unrelated changes. Stop the affected Git operation on conflicts, unexpected changes, or a need to rewrite history.
- Commit/push only when requested. Review the diff, run appropriate checks, stage only reviewed in-scope files, and recheck the remote before pushing. Integrate remote advances only when clearly safe and in scope.
- Never `git reset --hard` or force-push without explicit permission. Do not commit secrets, large outputs, research data, caches, or virtual environments. Keep commits focused; prefer feature branches for substantial changes.
- After synchronization, report commit, branch, working-tree status, and synchronization state; report blocked operations and what remains incomplete.
- Source code belongs in GitHub; research data and deliverables belong in Google Drive. After local computation, copy final requested materials and metadata into a dated, experiment-specific folder at the documented destination.
- Verify the real Drive mount before copying; never create a substitute local `/mnt/g` folder. Do not upload intermediates by default. Verify synchronization, or explicitly report that it could not be verified.

## Figures and slides

- Japanese by default unless English is requested; all text must be pure black (#000000), including axes, labels, tables, and legends.
- Favor concise, readable figures and scientific accuracy. Distinguish conditions, results, and discussion; label comparisons and identify historical sources.
- Keep Level 1/2 information distinct and parallel within a level; generally avoid Level 3. Do not fill missing results with speculation.

## Maintain the navigation, not a growing diary

- Update the relevant `optics/README.md` entry when a shared API changes and the relevant `PROJECT_MAP.md` route when an experiment entry point changes. Update context only for changed research assumptions or environment. Update AGENTS only for changed working rules.
- Keep one owner for each fact: rules here, research assumptions/environment in PROJECT_CONTEXT, experiment routes in PROJECT_MAP, the shared implementation index in optics/README.md, and dated experiment decisions in history.
- HANDOFF is a replaceable continuation note: current objective, next action, blockers, and pointers to unfinished work. Do not append transcripts, logs, or copies of other guidance.
- Keep startup files short (guideline: AGENTS <=90 lines; PROJECT_CONTEXT <=70). Split new detail into a specifically linked section; do not make every reference mandatory. These size targets must not remove correctness or data-protection requirements.
