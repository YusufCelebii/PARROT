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

## Workstreams

### 1. Claim-Code Alignment

- Audit all paper claims against the current implementation.
- Fix `tau` handling and document the exact calibration protocol.
- Clarify and encode behavior when providers do not expose logprobs.
- Revisit the taxonomy flow so the implemented scenarios match the stated methodology.
- Stabilize configuration naming and provider-specific environment variables.

### 2. Core Package Refactor

- Move the repo from script-first layout to package-first layout.
- Introduce a `src/`-based package structure.
- Define reusable library APIs for running experiments and inspecting samples.
- Add a CLI entrypoint that replaces the current standalone scripts.
- Prepare `pyproject.toml` and package metadata.

### 3. Evaluation Extensions

- Add open-ended task support for the planned SubjectiveQA-style evaluation flow.
- Define task adapters so multiple-choice and open-ended tasks share one runtime contract.
- Add base-vs-SFT or base-vs-instruction comparison support.
- Expand outputs and summaries to cover the new experiment types.

### 4. Reproducibility and Systems Framing

- Add tests for parsing, logprob handling, config, and CLI smoke paths.
- Create a small reproducible example run with fixed inputs and expected outputs.
- Improve README and usage docs for install, run, inspect, and reproduce flows.
- Prepare the repository as a versioned artifact suitable for camera-ready release.

## Recommended Execution Order

1. Fix claim-code alignment issues.
2. Refactor into a package structure.
3. Add CLI and unified config flow.
4. Add task abstraction.
5. Add open-ended evaluation support.
6. Add base-vs-SFT comparison support.
7. Add tests and reproducibility assets.
8. Finalize packaging, release, and documentation.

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
- Step 2.2: fix config and provider-capability visibility gaps
- Step 2.3: implement held-out tau calibration with run metadata
- Step 2.4: resolve taxonomy mismatch
- Step 2.5: align README and persisted artifacts with the corrected implementation
- Step 3: package skeleton setup
- Step 4: CLI migration
- Step 5: task abstraction design
