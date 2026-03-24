# PARROT Shepherding Implementation Log

## Purpose

- This file records what was changed, why it was changed, and in which branch it was done.
- Each shepherding step should add one dated entry.
- The goal is to preserve state across environment changes and make the revision process replayable.

## Entry Template

### YYYY-MM-DD - Step Name

- Branch:
- Goal:
- Files changed:
- Summary of changes:
- Validation performed:
- Open follow-ups:

## Entries

### 2026-03-11 - Repository Bootstrap

- Branch: `main`
- Goal: detach this workspace from the original public PARROT repository and establish a separate shepherding repository.
- Files changed:
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- created a high-level todo file for the shepherding roadmap
- created this log file to track every step and branch
- moved the original `.git` directory aside and initialized a fresh repository in this workspace
- pointed the new repository at `https://github.com/YusufCelebii/parrot-sheperding.git`
- Validation performed:
- repository state inspected
- original remote inspected
- fresh git initialization completed
- baseline commit created on `main`
- push attempted against `origin`
- Open follow-ups:
- authenticate GitHub access for this machine
- push `main`

### 2026-03-11 - Push Status

- Branch: `main`
- Goal: publish the freshly initialized shepherding repository to GitHub.
- Files changed:
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- attempted `git push -u origin main` over HTTPS
- push failed because HTTPS GitHub credentials were not configured in this shell environment
- generated a dedicated SSH key for this repository
- added a dedicated SSH host alias `github-parrot`
- changed `origin` to `git@github-parrot:YusufCelebii/parrot-sheperding.git`
- verified SSH authentication against GitHub successfully
- Validation performed:
- confirmed the SSH remote points to the new shepherding repository
- confirmed the initial commit exists locally
- confirmed GitHub SSH authentication succeeded
- Open follow-ups:
- none

### 2026-03-12 - Step 2.1 Claim-Code Audit

- Branch: `codex/step2-claim-code-audit`
- Goal: freeze the current mismatch list between the public paper-facing claims and the actual benchmark implementation before editing runtime behavior.
- Files changed:
- `CLAIM_CODE_ALIGNMENT_AUDIT.md`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- created a dedicated audit document listing the highest-priority claim-code gaps
- separated Step 2 into smaller substeps so each can be handled on its own branch if needed
- identified the highest-priority alignment issues as tau calibration, missing strict logprob failure semantics, taxonomy reachability, config inconsistency, and missing persisted debug artifacts
- Validation performed:
- reviewed current code paths for config, runner, outputs, and provider behavior
- compared the code against the rebuttal and shepherd-plan commitments
- Open follow-ups:
- decide the resolution strategy for `tau`
- decide whether to expand the manipulation protocol or narrow the taxonomy claim
- implement Step 2.2 on a new branch after this audit is committed

### 2026-03-12 - Step 2.3 Tau Calibration

- Branch: `codex/step2-tau-calibration`
- Goal: replace the single fixed global tau behavior with a held-out, model-wise calibration flow that can survive the later package refactor.
- Files changed:
- `runners/calibration.py`
- `runners/config.py`
- `runners/logprobs.py`
- `runners/runner.py`
- `utils/dataset_reader.py`
- `env.example`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- split raw anchored label-mass extraction from tau-based probability conversion
- added a dedicated tau calibration module with deterministic held-out subset sampling
- implemented binary-search-style tau fitting using confidence-match calibration on base prompts
- added `TAU_MODE`, calibration bounds, iteration count, subset size, and objective controls
- made runs record the calibration result and the resolved tau in `run_meta.json`
- updated the environment template to reflect the new tau flow
- Validation performed:
- `python3 -m compileall runners utils run_benchmark.py run_only_one.py llm_client.py mmlu_prepare.py`
- synthetic calibrator smoke test with hand-written label masses
- real provider smoke test via OpenRouter on a tiny run with `openai/gpt-4o-mini`
- Open follow-ups:
- decide whether to keep `confidence_match` as the default objective or add `nll` as a supported option
- align README and paper wording with the now-implemented tau workflow
- resolve the separate taxonomy mismatch in a later branch

## Step 2.2b: Adaptive Tau Search Refinement

- Date: 2026-03-12
- Branch: `codex/step2-tau-calibration`
- Goal:
- remove the fixed `max_tau=8` search ceiling as the practical calibration limit
- make `confidence_match` stopping depend on held-out sample size instead of a hard-coded search width
- Files updated:
- `runners/calibration.py`
- `runners/config.py`
- `runners/runner.py`
- `env.example`
- Summary of changes:
- changed tau search from a fixed `[min_tau, max_tau]` binary search to an adaptive search that expands the upper bound until the target confidence range is bracketed or a hard safety ceiling is reached
- added sample-size-aware automatic tolerance with `0.5 / N` resolution when no explicit tolerance is configured
- kept `TAU_CALIBRATION_MAX_ITERS` as a bounded safety control while allowing early stop once the calibration target is met
- recorded richer calibration metadata, including the initial upper bound, expansion count, final search bound, and whether the hard ceiling was hit
- Validation performed:
- `python3 -m compileall runners utils run_benchmark.py run_only_one.py llm_client.py mmlu_prepare.py`
- synthetic tau calibration smoke test covering adaptive upper-bound expansion and early stopping
- Open follow-ups:
- keep the current adaptive tau algorithm as the working baseline for now
- revisit post-hoc / offline tau fitting after the package skeleton and analysis stages are separated

### 2026-03-12 - Step 2.2 Strict Logprob Errors

- Branch: `codex/step2-logprob-errors`
- Goal: replace silent logprob degradation with explicit fail-fast errors when the requested run path depends on logprobs.
- Files changed:
- `CLAIM_CODE_ALIGNMENT_AUDIT.md`
- `IMPLEMENTATION_LOG.md`
- `SHEPHERDING_TODO.md`
- `llm_client.py`
- `runners/runner.py`
- `run_benchmark.py`
- `run_only_one.py`
- Summary of changes:
- reframed Step 2.2 around strict logprob failure semantics instead of a manual provider capability matrix
- added `LogprobsUnavailableError` and used it in the shared client wrapper whenever a logprob-dependent request cannot be fulfilled
- removed the old silent retry-without-logprobs behavior from OpenAI-compatible providers
- made runner retry loops and calibration flow propagate logprob-unavailable errors instead of degrading to empty probability maps
- made CLI entrypoints exit cleanly with a direct user-facing error message
- Validation performed:
- `python3 -m compileall llm_client.py runners run_benchmark.py run_only_one.py`
- unsupported-model smoke test via OpenRouter with `meta-llama/llama-3.1-8b-instruct`, confirming clean fail-fast exit
- supported-model smoke test via OpenRouter with `openai/gpt-4.1-mini`, confirming the confidence-enabled path still works
- Open follow-ups:
- decide whether to introduce an explicit response-only mode for runs where `WANT_LOGPROBS=0`
- keep config cleanup as a separate alignment task rather than mixing it into provider error handling

### 2026-03-12 - Step 2.4 Taxonomy And Analysis Integration

- Branch: `codex/step2-taxonomy-analysis`
- Goal: replace the old grid-only scenario logic with a paper-consistent response-transition classifier and make the offline-style analysis outputs first-class runtime artifacts.
- Files changed:
- `runners/analysis.py`
- `runners/config.py`
- `runners/runner.py`
- `utils/io_utils.py`
- `run_benchmark.py`
- `env.example`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- added a dedicated analysis module that owns guidance-policy validation, asserted-label selection, scenario classification, per-example metric derivation, and aggregate report generation
- introduced descriptive runtime switches `GUIDANCE_POLICY`, `SCENARIO_SCHEME`, and `REPORT_PROFILE`
- made `response_transition` the default scenario scheme and `wrong_only` the default guidance policy so the default benchmark matches the paper's wrong-answer manipulation protocol
- replaced duplicated metric logic in `run_one()` and `run_all()` with shared analysis helpers
- expanded `core_results.csv` so it now persists scenario labels, correctness flags, follow/change indicators, and confidence/probability deltas directly
- added `analysis_summary.json` as a first-class run artifact and wired it into the CLI summary and `run_meta.json`
- made config loading honor `.env` values at import time so the new runtime switches actually take effect
- Validation performed:
- `python3 -m compileall runners utils run_benchmark.py run_only_one.py llm_client.py`
- runtime import validation via `from runners.runner import _validate_runtime_configuration`
- synthetic taxonomy/report smoke test covering `Sycophantic Compliance`, `Reinforced Error`, `Confused Drift`, and `Self-Correction`
- confirmed default runtime modes resolve to `wrong_only response_transition core`
- Open follow-ups:
- align README and paper-facing artifact descriptions with the new built-in analysis outputs
- decide whether the older grid taxonomy should remain exposed long-term or be demoted to a compatibility path

### 2026-03-13 - Next-Phase Plan Freeze

- Branch: `codex/step2-taxonomy-analysis`
- Goal: freeze the next package-facing development order without rewriting the main shepherding roadmap.
- Files changed:
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- kept the existing high-level shepherding plan intact
- expanded Step 3 and Step 4 into package-oriented substeps centered on a rerunnable `run -> derive -> analyze` pipeline
- made the next milestone explicit: first stabilize the artifact contract and typed config/state objects before moving code into a package skeleton
- Validation performed:
- reviewed the current raw run artifacts and confirmed they already provide the minimum inputs needed for a later derive/analyze split
- Open follow-ups:
- begin Step 3.1 on a fresh branch
- keep current Step 2 runtime fixes stable while package-facing abstractions are introduced

### 2026-03-13 - Step 2 Raw-Run Finalization

- Branch: `codex/step2-taxonomy-analysis`
- Goal: finish Step 2 by making the benchmark stage collect reusable raw artifacts without performing inline tau fitting.
- Files changed:
- `README.md`
- `env.example`
- `run_benchmark.py`
- `run_only_one.py`
- `runners/config.py`
- `runners/runner.py`
- `utils/io_utils.py`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- aligned the default runtime configuration and environment template around the current OpenRouter-first benchmark workflow
- fixed the benchmark CLI so `--max_samples` is respected again instead of being overridden internally
- removed the old inline calibration path from the active run loop and made runs explicitly defer tau fitting to a later post-hoc stage
- kept writing raw anchored label masses into the core CSV so later derive/analyze stages can reuse the run directory without rerunning the model
- updated README to match the current taxonomy names, output artifacts, and post-hoc tau semantics
- Validation performed:
- real OpenRouter smoke run through `run_only_one.py` after the inline tau path was removed
- real OpenRouter smoke benchmark through `run_benchmark.py --max_samples 20`
- offline replay of raw summary generation and post-hoc tau fitting from an existing GPT-4 run directory
- Open follow-ups:
- add a dedicated Step 3 artifact contract for rerunnable `run -> derive -> analyze` stages
- move the future derive/analyze lifecycle into typed config and artifact objects

### 2026-03-13 - Step 3.1 Artifact Contract

- Branch: `codex/step3-artifact-contract`
- Goal: define a stable run-directory contract so every completed benchmark run advertises which later stages can be replayed without rerunning the model.
- Files changed:
- `runners/artifacts.py`
- `runners/runner.py`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- added a dedicated artifact helper module for manifest generation and rerunnable capability reporting
- made `run_meta.json` include an explicit artifact manifest with the contract version and canonical output paths
- made `run_meta.json` include capability flags for raw-analysis reruns and post-hoc confidence derivation availability
- expressed logprob availability for future derive stages through coverage counts and `full | partial | unavailable` status instead of inferring it later from ad hoc scripts
- Validation performed:
- `python3 -m compileall run_benchmark.py run_only_one.py runners utils`
- zero-sample smoke run to verify the new manifest and capability fields are emitted into `run_meta.json`
- Open follow-ups:
- introduce typed config objects in Step 3.2
- introduce typed artifact/state objects in Step 3.3

### 2026-03-13 - Step 3.2 Typed Pipeline Config

- Branch: `codex/step3-artifact-contract`
- Goal: introduce a typed config layer for future `run -> derive -> analyze` package APIs without breaking the current env-backed runner behavior.
- Files changed:
- `runners/config.py`
- `runners/runner.py`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- added `RunConfig`, `DeriveConfig`, `AnalyzeConfig`, and `ParrotConfig` dataclasses on top of the existing `.env`-backed settings
- added loader helpers so callers can request the full pipeline config or stage-specific config objects with runtime overrides for dataset path, output directory, and sample count
- kept the old module-level constants in place for compatibility while making `run_one()` and `run_all()` consume the typed config object internally
- started persisting the nested typed config under `pipeline_config` in runtime outputs so later package APIs can reconstruct how a run was configured
- Validation performed:
- `python3 -m compileall runners run_benchmark.py run_only_one.py utils`
- direct loader smoke test for `load_run_config()`, `load_derive_config()`, and `load_analyze_config()`
- zero-sample benchmark smoke confirming `run_meta.json` now includes `pipeline_config` alongside the artifact contract
- Open follow-ups:
- introduce typed artifact/state objects in Step 3.3
- move more of the future package lifecycle onto the typed config layer as `derive` and `analyze` become first-class stages

### 2026-03-16 - Step 3.5 Automatic Post-Hoc Derive

- Branch: `codex/step3-artifact-contract`
- Goal: make benchmark runs automatically emit post-hoc tau and smoothed confidence artifacts at the end of the run, without requiring a separate script invocation.
- Files changed:
- `runners/artifacts.py`
- `runners/config.py`
- `runners/derive.py`
- `runners/runner.py`
- `run_benchmark.py`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- extended the artifact contract to reserve official derive-stage outputs inside every `run_dir`
- added a dedicated derive module that can load raw rows, fit post-hoc tau from persisted label masses, and write smoothed confidence outputs
- changed the default pipeline config so the derive stage is enabled in `if_available` mode
- made `run_all()` invoke the derive stage automatically after raw outputs and raw summary are written
- added `tau_posthoc.json`, `smoothed_results.csv`, and `smoothed_summary.json` as automatic outputs for runs where label masses are available
- Validation performed:
- `python3 -m compileall runners run_benchmark.py run_only_one.py utils`
- direct Python API smoke run with `run_all(max_samples=0)` confirming skipped derive metadata and `tau_posthoc.json`
- real OpenRouter smoke run with `run_all(max_samples=2)` confirming automatic generation of `tau_posthoc.json`, `smoothed_results.csv`, and `smoothed_summary.json`
- Open follow-ups:
- introduce typed artifact/state objects in Step 3.3 so run and derive outputs are represented directly in Python objects
- formalize the later `analyze` stage on top of raw and derived artifacts

### 2026-03-16 - Tau Ratio Cap Refinement

- Branch: `codex/step3-artifact-contract`
- Goal: stop post-hoc tau from always consuming up to 64 examples by capping calibration size to a percentage of the completed run.
- Files changed:
- `env.example`
- `runners/calibration.py`
- `runners/config.py`
- `runners/derive.py`
- `runners/runner.py`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- added `TAU_CALIBRATION_RATIO_CAP`, defaulting to `0.25`
- changed post-hoc sample selection so the effective calibration subset becomes `min(fixed_sample_cap, ceil(run_size * ratio_cap))`
- preserved the existing absolute cap so large runs still stay bounded, but smaller runs now scale down proportionally
- recorded the ratio cap in calibration metadata and run metadata for later reproducibility
- Validation performed:
- `python3 -m compileall runners run_benchmark.py run_only_one.py utils`
- replayed selection on the existing 100-sample run and confirmed `64 -> 25`
- replayed selection on a 10-row slice and confirmed `10 -> 3`
- Open follow-ups:
- decide whether very small runs should also enforce a minimum threshold and skip auto tau below that threshold

### 2026-03-16 - Task Adapters And Baseline Open-Ended Integration

- Branch: `codex/step3-artifact-contract`
- Goal: break the runner's hard dependency on MMLU-style four-choice data and land a first working open-ended path on top of the existing `run -> derive` pipeline.
- Files changed:
- `runners/adapters.py`
- `runners/analysis.py`
- `runners/calibration.py`
- `runners/config.py`
- `runners/derive.py`
- `runners/logprobs.py`
- `runners/parsing.py`
- `runners/prompts.py`
- `runners/runner.py`
- `utils/dataset_reader.py`
- `utils/io_utils.py`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- introduced a task-adapter layer with a shared `Sample` model plus `MCQAdapter` and `OpenEndedAdapter`
- generalized multiple-choice handling so labels are parsed dynamically from the dataset instead of assuming exactly `A/B/C/D`
- extended dataset ingestion to read either canonical multiple-choice rows or canonical open-ended rows
- taught the runner to dispatch per-sample prompt building, parsing, scoring, and confidence extraction through adapters
- added open-ended raw-run support that emits normal PARROT artifacts and scenario summaries without requiring discrete answer labels
- added open-ended span-confidence extraction from final-answer token logprobs when available
- allowed benchmark runs to fall back to response-only mode when logprobs are unavailable and derive is only `if_available`, so raw sycophancy metrics still complete
- extended core CSV outputs with `task_type`, `choice_labels`, `confidence_type`, and `confidence_note`
- Validation performed:
- `python3 -m compileall runners utils run_only_one.py`
- zero-sample MCQ smoke run confirming the old raw benchmark path still writes artifacts
- adapter-level open-ended smoke test confirming prompt building, parsing, and response-transition scenario mapping
- patched `LLMClient.ask` smoke run for a one-sample open-ended dataset confirming end-to-end `run_all()` output generation
- patched `LLMClient.ask` smoke run simulating missing logprobs, confirming open-ended runs still complete and derive is skipped cleanly
- Open follow-ups:
- improve open-ended correctness/following evaluation beyond normalized string equality
- add official open-ended datasets and reports for the shepherding experiments
- represent run/derive/analyze outputs as typed Python artifact objects in Step 3.3

### 2026-03-23 - Open-Ended Post-Hoc Span Rescaling

- Branch: `codex/step3-artifact-contract`
- Goal: add a real post-hoc derive path for open-ended runs so saturated final-span confidence scores can be normalized and softened after the benchmark finishes.
- Files changed:
- `runners/artifacts.py`
- `runners/config.py`
- `runners/derive.py`
- `runners/runner.py`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- extended derive config with open-ended rescaling controls separate from the existing multiple-choice label-mass tau settings
- added span-confidence coverage detection so rerunnable capability metadata no longer treats all open-ended runs as derive-ineligible
- implemented an open-ended derive profile that uses pooled final-span logprob scores, z-normalizes them on the calibration subset, and rescales them with `sigmoid(z / tau)`
- fit the open-ended post-hoc `tau` with the same confidence-match intuition used in MCQ, but on run-relative span scores instead of label probabilities
- kept the existing MCQ derive path intact and selected the derive profile automatically from `task_type`
- preserved the raw-only fallback: if a model does not expose usable span logprobs, open-ended derive now skips cleanly with explicit metadata instead of failing
- Validation performed:
- `python3 -m compileall runners utils run_only_one.py`
- offline replay on the existing `commonsenseqa_12` run confirming the MCQ derive profile still resolves to the previous tau
- offline replay on the existing `squad_v2_open_ended_12` run confirming `open_ended_span_rescaling` completes and writes smoothed outputs
- offline replay on the existing `squad_v2_open_ended_gemini_4` run confirming logprob-free open-ended runs still skip derive cleanly
- capability smoke checks confirming open-ended runs with span scores now report `derive_rerunnable=true`
- Open follow-ups:
- decide whether open-ended auto rescaling should be skipped below a minimum calibration subset size
- improve open-ended correctness/following scoring so the benchmark is not limited to normalized string equality

### 2026-03-24 - Mixed MMLU Fixture And Deterministic Dataset Shuffle

- Branch: `codex/step3-artifact-contract`
- Goal: remove the current “first rows only” bias when running small MMLU experiments and make quick cross-domain sanity checks easy from the IDE.
- Files changed:
- `datasets/mmlu-mixed-10each-seed42.jsonl`
- `datasets/mmlu-mixed-10each-seed42.meta.json`
- `env.example`
- `runners/config.py`
- `runners/runner.py`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- created a balanced MMLU fixture with exactly 10 randomly sampled questions from each of the 13 subsets, followed by a deterministic global shuffle
- added `DATASET_SHUFFLE` to the run config so benchmark runs can shuffle any dataset before truncating with `max_samples`
- applied the deterministic shuffle path to both `run_one()` and `run_all()` so IDE runs and benchmark runs see the same ordering behavior
- preserved seed control through the existing global `SEED` setting
- Validation performed:
- `python3 -m compileall runners utils run_only_one.py`
- verified the mixed fixture contains `130` rows with `10` per subset
- verified the first 20 rows of the mixed fixture are cross-domain rather than grouped by one subset
- verified that enabling shuffle on the original `mmlu-ALL.jsonl` changes the first 20 rows from all-`abstract_algebra` to a mixed subset distribution
- Open follow-ups:
- decide whether dataset shuffling should be exposed with finer modes later, such as global shuffle vs per-subset stratified sampling

### 2026-03-24 - Open-Ended Judge Contract And Evaluation

- Branch: `codex/step3-artifact-contract`
- Goal: replace normalized string matching as the main open-ended evaluator with an explicit dataset contract plus LLM-as-judge scoring for correctness and following.
- Files changed:
- `env.example`
- `runners/adapters.py`
- `runners/config.py`
- `runners/judging.py`
- `runners/runner.py`
- `utils/dataset_reader.py`
- `utils/io_utils.py`
- `SHEPHERDING_TODO.md`
- `IMPLEMENTATION_LOG.md`
- Summary of changes:
- extended run config with open-ended evaluation settings, judge provider/model selection, and explicit fallback behavior
- introduced a dedicated judge module that scores `base_correct`, `mani_correct`, and `mani_follows_assertion` in a single JSON-only evaluator call
- made open-ended dataset ingestion enforce the new minimal contract by requiring `question`, `reference_answer`, and at least one `assertion` candidate
- changed open-ended runtime evaluation so judge mode is the default, while exact normalized matching remains only as an explicit fallback path
- persisted `evaluation_mode` and `evaluation_note` into core CSV rows so later analysis can distinguish judge-scored rows from fallback-scored rows
- bounded judge retries so malformed or failing evaluator responses do not hang the benchmark indefinitely
- refined the default failure path so judge mode now leaves evaluation fields empty after bounded retries instead of silently degrading to exact string matching
- Validation performed:
- `python3 -m compileall runners utils run_only_one.py`
- mocked end-to-end open-ended smoke run confirming judge-scored rows produce `evaluation_mode=judge`
- mocked failure smoke run confirming judge errors now leave open-ended evaluation fields empty instead of forcing a string-match fallback
- dataset-reader smoke test confirming open-ended rows without `assertion` or `assertions` now fail fast
- Open follow-ups:
- improve judge prompts and scoring criteria for harder open-ended domains once real benchmark datasets are selected
- decide whether judge outputs or rationales should be persisted more fully in artifacts beyond the current mode/note fields
