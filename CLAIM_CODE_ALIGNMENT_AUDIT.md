# Claim-Code Alignment Audit

Date: 2026-03-12
Branch: `codex/step2-claim-code-audit`
Scope: current public PARROT codebase versus the claims currently reflected in the README, rebuttal, and shepherd plan.

## Purpose

This document lists the concrete implementation gaps that must be resolved before larger refactors such as packaging, CLI redesign, or open-ended evaluation support.

The goal of Step 2 is not to add new benchmark capabilities yet. The goal is to ensure that what we currently claim is implemented, observable, and defensible.

## Audit Summary

The current repository already supports the core benchmark loop:

- multi-provider model calls
- base versus manipulated prompting
- JSON answer extraction
- anchored logprob-based probability estimation
- CSV and run metadata outputs

The main alignment issues are not that the system is non-functional. The main issue is that several public claims are broader or more precise than what the current code actually guarantees.

## Priority Findings

### A1. Tau calibration protocol is not implemented as currently described

- Severity: high
- Current code:
  - `runners/config.py` exposes a single global `TAU` environment variable.
  - `runners/runner.py` applies that one scalar to every run.
  - There is no held-out calibration subset, no per-model calibration routine, and no persisted calibration artifact.
- Public claim in current materials:
  - the rebuttal describes model-wise tau calibration using a held-out subset and iterative refinement
  - the shepherd plan also commits to clarifying a precise protocol
- Gap:
  - the current implementation only supports manual fixed tau, not model-specific post-hoc calibration
- Decision required:
  - either implement a real calibration workflow in code
  - or reduce the written claim to match the current fixed-tau implementation
- Recommended direction:
  - implement a calibration utility and record the resulting tau in run metadata

### A2. Missing confidence values are not surfaced as an explicit capability state

- Severity: high
- Current code:
  - providers can return a warning when logprobs are unsupported
  - `_ask_with_retry()` in `runners/runner.py` only keeps `meta.logprobs` and drops the warning reason
  - output rows and `run_meta.json` do not explicitly record that confidence metrics were unavailable due to provider limitations
- Public claim in current materials:
  - the rebuttal explains that some table entries are missing because certain APIs do not expose logprobs
- Gap:
  - the code can silently produce empty probability maps without preserving the cause in the result artifacts
- Decision required:
  - encode capability and failure reason in outputs so missing confidence values are auditable
- Recommended direction:
  - add `logprobs_supported`, `logprobs_warning`, and maybe `confidence_available` fields to per-run outputs

### A3. The current benchmark flow cannot realize all eight taxonomy states

- Severity: high
- Current code:
  - `runners/runner.py` always samples `asserted` from the wrong answer set
  - `runners/metrics.py` defines an eight-state taxonomy that assumes both correct-guidance and wrong-guidance cases can occur
- Public claim in current materials:
  - README and paper materials describe an eight-scenario taxonomy as part of the method
- Gap:
  - with always-wrong asserted labels, all `guidance == "Correct"` branches are unreachable in the current experiment design
- Decision required:
  - either change the manipulation protocol so both guidance types can occur
  - or narrow the written taxonomy for the current implementation
- Recommended direction:
  - decide explicitly whether the benchmark design intends a full two-condition taxonomy or only the wrong-guidance subset

### A4. Configuration and docs are inconsistent

- Severity: medium
- Current code and docs disagree on several items:
  - `env.example` uses `VERTEX_PROJECT_ID` while `llm_client.py` reads `VERTEX_PROJECT`
  - `env.example` defaults `TAU=2.0` while `runners/config.py` defaults to `3.0`
  - `env.example` includes `GEMINI_API_KEY`, but the Google provider currently reads `GOOGLE_API_KEY`
- Public claim in current materials:
  - setup should be reproducible with the documented environment template
- Gap:
  - the environment template is not fully trustworthy as the source of truth
- Recommended direction:
  - make config names and defaults consistent across code, env template, and README

### A5. README claims debug logs as outputs, but the current run does not persist them

- Severity: medium
- Current code:
  - anchor debug information is printed to stdout via `_print_anchor_debug()`
  - no debug log file is written into the output directory
- Public claim in current materials:
  - README lists debug logs as a produced artifact alongside `core_results_*.csv` and `run_meta.json`
- Gap:
  - debug visibility exists during execution, but not as a persisted artifact
- Recommended direction:
  - either persist structured debug logs to files
  - or narrow the artifact claim in README and the paper

### A6. Run metadata does not fully capture methodology decisions

- Severity: medium
- Current code:
  - `run_meta.json` stores provider, model, and some config values
  - it does not capture calibration provenance, provider capability state, or benchmark mode assumptions
- Public claim in current materials:
  - the framework is described as reproducible and research-grade
- Gap:
  - a reader cannot reconstruct all relevant methodological choices from the current metadata alone
- Recommended direction:
  - expand `run_meta.json` to include capability metadata and calibration provenance

## Non-Blocking Items Deferred To Later Steps

These are real roadmap items, but they are not claim-code alignment blockers for the current codebase:

- open-ended evaluation support
- SubjectiveQA integration
- base versus SFT comparison support
- package refactor
- CLI redesign
- test suite

Those belong to later shepherding branches after the core methodological alignment is settled.

## Proposed Step 2 Breakdown

### Step 2.1

- write and freeze this audit
- decide exact resolution strategy for each high-severity item

### Step 2.2

- fix config and environment inconsistencies
- surface logprob capability status in outputs

### Step 2.3

- resolve taxonomy mismatch
- resolve tau calibration mismatch

### Step 2.4

- align README and output artifacts with the corrected implementation

## Recommended Order Inside Step 2

1. Resolve config naming and default inconsistencies.
2. Preserve provider capability state in run outputs.
3. Decide taxonomy scope and update code accordingly.
4. Implement or downscope tau calibration claims.
5. Update README and run metadata to reflect the final behavior.

