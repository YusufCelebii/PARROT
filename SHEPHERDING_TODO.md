# PARROT Shepherding Todo

## Current State

- This repository is the working copy for the MLSys 2026 shepherding and camera-ready revision process.
- The current codebase is still the first public PARROT version built around MMLU-style multiple-choice evaluation.
- Reviewer feedback and the shepherd plan live outside this repo under `../paper and reviews/`.
- The codebase already has a working multi-provider runner, prompt layer, parsing layer, logprob analysis, and CSV/meta outputs.
- The codebase does not yet have package structure, tests, open-ended evaluation support, base-vs-SFT comparison support, or a reproducibility-grade release flow.
- There are claim-code alignment gaps that must be fixed before larger extensions.

## Main Goals

1. Align code behavior with the paper, rebuttal, and shepherd commitments.
2. Extend the framework beyond the current MMLU-only first version.
3. Turn PARROT into an installable and documented Python package.
4. Keep every revision step traceable with branches, commits, and written notes.

## Status Snapshot

- Done:
- repository bootstrap and separate shepherding git history
- claim-code alignment audit and mismatch freeze
- held-out tau search with adaptive bounds and persisted run metadata
- strict fail-fast logprob errors for confidence-dependent runs
- paper-consistent response-transition scenarios and built-in analysis summaries
- raw benchmark collection now defers tau fitting and persists label masses for later derive stages
- run-directory artifact contract and rerunnable capability flags
- env-backed typed pipeline config objects for `run`, `derive`, and `analyze`
- run directories now auto-produce post-hoc derive artifacts when label masses are available
- post-hoc tau subset selection now respects a run-size ratio cap instead of always taking up to 64 samples
- baseline task abstraction is now integrated via adapters for generalized multiple-choice and initial open-ended tasks
- multiple-choice runs are no longer hardwired to exactly four options as long as datasets follow the canonical choice format
- open-ended runs can now produce raw benchmark artifacts and summaries even when logprobs are unavailable; confidence remains optional
- open-ended runs with usable span logprobs now also produce post-hoc derived confidence outputs through span-score rescaling
- balanced MMLU mixed subset fixture exists for quick cross-domain checks, and the runner now supports deterministic dataset shuffling before `max_samples`
- open-ended canonical data now requires assertion candidates and uses LLM-as-judge as the default correctness/following evaluator; failed judge calls leave evaluation fields empty unless a fallback is explicitly configured
- Deferred until the package skeleton is in place:
- post-hoc / offline tau fitting flow
- separating `run`, `calibrate`, and `report` into explicit package stages
- optional raw log-mass shift metrics that sit alongside tau-smoothed probability metrics

## Workstreams

### 1. Claim-Code Alignment

- Audit all paper claims against the current implementation.
- Keep the current tau algorithm stable for now and defer the post-hoc refactor until the package skeleton exists.
- Treat post-hoc tau as a future derive-stage concern rather than a mandatory part of the run stage.
- Clarify and encode behavior when providers do not expose logprobs.
- Revisit the taxonomy flow so the implemented scenarios match the stated methodology.
- Keep descriptive runtime switches for manipulation policy, scenario logic, and reporting profile.
- Stabilize configuration naming and provider-specific environment variables.

### 2. Core Package Refactor

- Move the repo from script-first layout to package-first layout.
- Introduce a `src/`-based package structure.
- Define reusable library APIs for running experiments and inspecting samples.
- Add a CLI entrypoint that replaces the current standalone scripts.
- Prepare `pyproject.toml` and package metadata.
- Formalize a three-stage pipeline: `run`, `derive`, and `analyze`.
- Ensure every run directory is reusable for later derive/analyze passes without rerunning models.

### 3. Evaluation Extensions

- Expand the new baseline open-ended support toward the planned SubjectiveQA-style evaluation flow.
- Extend the new task-adapter layer so multiple-choice and open-ended tasks share one stable runtime contract.
- Add base-vs-SFT or base-vs-instruction comparison support.
- Expand outputs and summaries to cover the new experiment types.

### 4. Reproducibility and Systems Framing

- Add tests for parsing, logprob handling, config, and CLI smoke paths.
- Create a small reproducible example run with fixed inputs and expected outputs.
- Improve README and usage docs for install, run, inspect, and reproduce flows.
- Prepare the repository as a versioned artifact suitable for camera-ready release.

## Recommended Execution Order

1. Finish the remaining claim-code alignment items except the deferred post-hoc tau refactor.
2. Build the package skeleton and move the codebase toward a `src/` layout.
3. Add CLI and unified config flow.
4. Add strict logprob error semantics and stable output schema.
5. Add task abstraction.
6. Add open-ended evaluation support.
7. Add base-vs-SFT comparison support.
8. Add tests and reproducibility assets.
9. Revisit tau as an offline post-hoc analysis stage once the package skeleton is stable.
10. Finalize packaging, release, and documentation.

## Branch Workflow

- Start each meaningful shepherding step on a new branch.
- Use branch names with the `codex/` prefix.
- Merge each completed step back into `main`.
- Record what changed and how it was done in `IMPLEMENTATION_LOG.md`.
- Keep `SHEPHERDING_TODO.md` updated as items move from planned to completed.

## First Planned Steps

- Step 1: repository bootstrap for the shepherding workspace
- Step 2: claim-code alignment audit and fixes
- Step 2.1: write the claim-code alignment audit and freeze the mismatch list
- Step 2.2: fix config gaps and add fail-fast logprob error handling
- Step 2.3: implement held-out tau calibration with run metadata
- Step 2.3b: defer post-hoc tau refactor until after the package skeleton exists
- Step 2.4: resolve taxonomy mismatch and integrate offline-style analysis into the runtime
- Step 2.5: align README and persisted artifacts with the corrected implementation
- Step 3: package skeleton setup
- Step 3.1: define the artifact contract for `run_dir` outputs and rerunnable capability flags
- Step 3.2: introduce typed config objects (`RunConfig`, `DeriveConfig`, `AnalyzeConfig`, `ParrotConfig`)
- Step 3.3: introduce artifact/state objects (`RunArtifacts`, `DeriveArtifacts`, `AnalyzeArtifacts`)
- Step 3.4: reduce the current runner to a pure raw benchmark collection stage
- Step 3.5: formalize a first-class `derive` stage for post-hoc tau and smoothed confidence outputs
- Step 3.6: formalize a first-class `analyze` stage for raw and derived summaries
- Step 3.7: expose rerunnable Python APIs so `derive=False` runs can be processed later from `run_dir`
- Step 4: CLI migration
- Step 4.1: make the CLI a thin wrapper over the shared pipeline API
- Step 4.2: add `run`, `derive`, and `analyze` commands
- Step 4.3: add config-file loading for CLI-driven runs
- Step 5: task abstraction design
- Step 5.1: separate task contracts from provider/runtime contracts
- Step 5.2: make multiple-choice evaluation a task adapter instead of hardcoding it into the runner
- Step 5.3: generalize dataset ingestion around canonical task samples instead of MMLU-only tuples
- Step 6: open-ended evaluation support
- Step 6.1: baseline open-ended runtime integration
- Step 6.2: improve open-ended correctness/following evaluation beyond exact normalized string matching
- Step 6.3: add open-ended datasets and reports suitable for the shepherding experiments
- Step 6.4: refine open-ended span-confidence smoothing and decide whether small-sample runs should skip auto rescaling
- Step 7: base-vs-SFT comparison support
- Step 8: tests and reproducibility packaging
