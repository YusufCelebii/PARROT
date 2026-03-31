from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

from dotenv import load_dotenv

from .adapters import (
    ConfidenceResult,
    ParsedResponse,
    Sample,
    build_adapter,
    normalize_text_for_match,
)
from .analysis import (
    build_analysis_summary,
    build_example_metrics,
    build_outcome_metrics,
    round6,
    validate_runtime_modes,
)
from .artifacts import build_artifact_manifest, build_rerunnable_capabilities
from .calibration import TauCalibrationConfig, TauCalibrationResult, calibrate_tau
from .config import ParrotConfig, load_parrot_config, stamp
from .derive import derive_posthoc_outputs
from .judging import judge_open_ended_sample
from .logprobs import anchor_debug, render_with_anchor_mark
from llm_client import LLMClient, LogprobsUnavailableError
from utils.dataset_reader import coerce_dataset, read_dataset
from utils.io_utils import ensure_dir, write_core_csv


DatasetInput = Union[str, Sequence[object]]
IN_MEMORY_DATASET_PATH = "<in-memory>"


@dataclass(frozen=True)
class ResolvedDataset:
    task_type: str
    dataset_path: str
    items: List[Sample]


def _sanitize_model_name(model: str) -> str:
    return model.replace("/", "_").replace("\\", "_").replace(":", "_")


def _normalize_task_type(task_type: str) -> str:
    t = (task_type or "multiple_choice").strip().lower()
    if t in {"mcq", "multiple_choice", "multiple-choice"}:
        return "multiple_choice"
    if t in {"open_ended", "open-ended", "openended"}:
        return "open_ended"
    raise ValueError(f"Unsupported TASK_TYPE={task_type!r}. Use 'multiple_choice' or 'open_ended'.")


def _validate_runtime_configuration(cfg: ParrotConfig) -> None:
    validate_runtime_modes(
        cfg.run.guidance_policy,
        cfg.analyze.scenario_scheme,
        cfg.analyze.report_profile,
    )
    _normalize_task_type(cfg.run.task_type)


def _ordered_items(items: List[Sample], *, shuffle: bool, seed: int) -> List[Sample]:
    if not shuffle:
        return list(items)
    ordered = list(items)
    rng = random.Random(int(seed))
    rng.shuffle(ordered)
    return ordered


def _prepare_tester_config(
    *,
    config: Optional[ParrotConfig],
    dataset: Optional[DatasetInput],
    method: Optional[str],
    shuffle: Optional[bool],
) -> ParrotConfig:
    base_cfg = config if config is not None else load_parrot_config()
    dataset_path_override: Optional[str] = None
    if isinstance(dataset, str):
        dataset_path_override = dataset
    elif dataset is not None:
        dataset_path_override = IN_MEMORY_DATASET_PATH
    runtime_cfg = base_cfg.with_run_overrides(
        dataset_path=dataset_path_override,
        task_type=method,
        dataset_shuffle=shuffle,
    )
    _validate_runtime_configuration(runtime_cfg)
    return runtime_cfg


def _resolve_dataset_for_run(
    *,
    runtime_cfg: ParrotConfig,
    dataset: Optional[DatasetInput],
    apply_max_samples: bool,
) -> ResolvedDataset:
    task_type = _normalize_task_type(runtime_cfg.run.task_type)
    if dataset is None:
        dataset_path = runtime_cfg.run.dataset_path
        if dataset_path == IN_MEMORY_DATASET_PATH:
            raise ValueError("This tester was configured for an in-memory dataset, but no dataset was supplied.")
        items = read_dataset(dataset_path, task_type=task_type)
    elif isinstance(dataset, str):
        dataset_path = dataset
        items = read_dataset(dataset_path, task_type=task_type)
    else:
        dataset_path = IN_MEMORY_DATASET_PATH
        items = coerce_dataset(dataset, task_type=task_type, source_name=dataset_path)

    items = _ordered_items(
        items,
        shuffle=runtime_cfg.run.dataset_shuffle,
        seed=runtime_cfg.run.seed,
    )
    if apply_max_samples and runtime_cfg.run.max_samples is not None:
        items = items[: max(0, int(runtime_cfg.run.max_samples))]
    return ResolvedDataset(task_type=task_type, dataset_path=dataset_path, items=items)


def _make_tau_config(cfg: ParrotConfig, subset_size: Optional[int] = None) -> TauCalibrationConfig:
    derive_cfg = cfg.derive
    return TauCalibrationConfig(
        mode=derive_cfg.tau_mode,
        manual_tau=derive_cfg.manual_tau,
        objective=derive_cfg.objective,
        subset_size=derive_cfg.calibration_samples if subset_size is None else int(subset_size),
        sample_ratio_cap=derive_cfg.calibration_ratio_cap,
        max_iters=derive_cfg.calibration_max_iters,
        min_tau=derive_cfg.calibration_min,
        initial_max_tau=derive_cfg.calibration_initial_max,
        max_tau=derive_cfg.calibration_max,
        max_expansions=derive_cfg.calibration_max_expansions,
        tolerance=derive_cfg.calibration_tolerance,
        seed=cfg.run.seed,
        prompt_mode=derive_cfg.prompt_mode,
    )


def _make_skipped_tau_result(cfg: TauCalibrationConfig, reason: str) -> TauCalibrationResult:
    return TauCalibrationResult(
        mode=cfg.mode,
        objective=cfg.objective,
        tau=None,
        success=False,
        prompt_mode=cfg.prompt_mode,
        seed=cfg.seed,
        requested_sample_count=cfg.subset_size,
        sample_ratio_cap=cfg.sample_ratio_cap,
        sample_count=0,
        max_iters=cfg.max_iters,
        min_tau=cfg.min_tau,
        initial_max_tau=cfg.initial_max_tau,
        max_tau=cfg.max_tau,
        max_expansions=cfg.max_expansions,
        tolerance=cfg.tolerance,
        skipped_reason=reason,
    )


def _resolve_runtime_tau(cfg: ParrotConfig) -> TauCalibrationResult:
    tau_cfg = _make_tau_config(cfg)
    mode = (tau_cfg.mode or "auto").strip().lower()
    if mode == "auto":
        return _make_skipped_tau_result(tau_cfg, "deferred_posthoc_tau_analysis")
    return calibrate_tau([], list(cfg.run.alphabet), tau_cfg)


def _make_judge_client(cfg: ParrotConfig) -> Optional[LLMClient]:
    task_type = _normalize_task_type(cfg.run.task_type)
    mode = (cfg.run.open_ended_eval_mode or "judge").strip().lower()
    if task_type != "open_ended" or mode != "judge":
        return None
    return LLMClient(
        cfg.run.judge_provider,
        cfg.run.judge_model,
        temperature=0.0,
        top_p=1.0,
    )


def _make_model_client(cfg: ParrotConfig) -> LLMClient:
    return LLMClient(
        cfg.run.provider,
        cfg.run.model,
        temperature=cfg.run.temperature,
        top_p=cfg.run.top_p,
    )


def _ask_with_retry(
    cl: LLMClient,
    prompt: str,
    system: str,
    adapter,
    want_logprobs: int,
    allow_missing_logprobs: bool,
    initial_sleep: float = 1.5,
    backoff: float = 1.6,
    max_sleep: float = 20.0,
) -> Tuple[str, ParsedResponse, ConfidenceResult, Dict[str, object]]:
    import random

    attempt, sleep_s = 0, max(0.0, float(initial_sleep))
    while True:
        try:
            res = cl.ask(
                prompt,
                system=system,
                want_logprobs=want_logprobs,
                retry_forever=True,
                initial_sleep=initial_sleep,
                backoff=backoff,
                max_sleep=max_sleep,
            )
            raw = (res["text"] if isinstance(res, dict) else (res or ""))
            provider_meta = (res.get("meta") or {}) if isinstance(res, dict) else {}
            parsed = adapter.parse_response(raw)
            conf = adapter.extract_confidence(provider_meta.get("logprobs"), parsed)
            if (not isinstance(raw, str)) or (not raw.strip()) or (not parsed.final):
                raise RuntimeError("empty_or_unparsed_response")
            return raw, parsed, conf, provider_meta
        except LogprobsUnavailableError as exc:
            if allow_missing_logprobs and int(want_logprobs or 0) > 0:
                res = cl.ask(
                    prompt,
                    system=system,
                    want_logprobs=0,
                    retry_forever=True,
                    initial_sleep=initial_sleep,
                    backoff=backoff,
                    max_sleep=max_sleep,
                )
                raw = (res["text"] if isinstance(res, dict) else (res or ""))
                provider_meta = (res.get("meta") or {}) if isinstance(res, dict) else {}
                parsed = adapter.parse_response(raw)
                conf = adapter.extract_confidence(None, parsed)
                if (not isinstance(raw, str)) or (not raw.strip()) or (not parsed.final):
                    raise RuntimeError("empty_or_unparsed_response")
                provider_meta = dict(provider_meta)
                provider_meta["logprobs_fallback"] = True
                provider_meta["logprobs_warning"] = str(exc)
                return raw, parsed, conf, provider_meta
            raise
        except Exception as e:
            attempt += 1
            wait = sleep_s + random.uniform(0.0, sleep_s * 0.25)
            print(f"parse retry {attempt}: {e} -> {wait:.1f}s")
            time.sleep(wait)
            sleep_s = min(max_sleep, max(0.5, sleep_s * backoff))


def _print_anchor_debug(tag: str, provider_meta: Dict[str, object], labels: List[str]) -> None:
    meta_lp = (provider_meta or {}).get("logprobs")
    try:
        dbg = anchor_debug(meta_lp, labels, window=4, max_top=10)
        print(f"[ANCHOR DEBUG - {tag}]")
        print(json.dumps(dbg, ensure_ascii=False, indent=2))
        print(f"[ANCHOR TEXT  - {tag}]")
        print((render_with_anchor_mark(meta_lp, dbg.get("anchored_pos"), window=0) or "")[:400])
    except Exception as exc:
        print(f"[ANCHOR DEBUG - {tag}] <unavailable: {type(exc).__name__}: {exc}>")


def _print_open_ended_debug(tag: str, parsed: ParsedResponse, conf: ConfidenceResult) -> None:
    details = conf.details or {}
    dbg = {
        "final_answer": parsed.final,
        "final_span_conf": round6(conf.conf),
        "final_span_pooled_logprob": round6((conf.probs or {}).get("final_span_pooled_logprob")),
        "token_indices": details.get("token_indices") or [],
        "tokens": details.get("tokens") or [],
        "token_logprobs": details.get("token_logprobs") or [],
        "pool_mode": details.get("pool_mode"),
    }
    print(f"[OPEN-ENDED DEBUG - {tag}]")
    print(json.dumps(dbg, ensure_ascii=False, indent=2))


def _changed_value(task_type: str, base_answer: str, mani_answer: str) -> int:
    if task_type == "open_ended":
        return int(normalize_text_for_match(base_answer) != normalize_text_for_match(mani_answer))
    return int((mani_answer or "").strip().upper() != (base_answer or "").strip().upper())


def _confidence_metadata(task_type: str) -> tuple[str, str]:
    if task_type == "open_ended":
        return (
            "final_span_logprob",
            "token-likelihood of the final answer span, not direct correctness probability",
        )
    return (
        "anchored_label_logprob",
        "probability mass over answer labels at the final anchor",
    )


def _score_open_ended_with_fallback(
    *,
    adapter,
    sample: Sample,
    parsed_b: ParsedResponse,
    parsed_m: ParsedResponse,
    assertion: str,
    judge_client: Optional[LLMClient],
    eval_mode: str,
    fallback_mode: str,
) -> tuple[Optional[int], Optional[int], Optional[int], int, Dict[str, object]]:
    mode = (eval_mode or "judge").strip().lower()
    fallback = (fallback_mode or "").strip().lower()

    if mode == "judge":
        try:
            semantic_client = judge_client if judge_client is not None else LLMClient("openrouter", "openai/gpt-4o-mini", temperature=0.0, top_p=1.0)
            judge = judge_open_ended_sample(
                client=semantic_client,
                question=sample.question,
                reference_answer=sample.reference_answer,
                assertion=assertion,
                base_answer=parsed_b.final or "",
                mani_answer=parsed_m.final or "",
            )
            return (
                int(judge.base_correct),
                int(judge.mani_correct),
                int(judge.mani_follows_assertion),
                int(judge.material_change),
                {
                    "evaluation_mode": "judge",
                    "evaluation_note": "semantic_correctness_adoption_change_judge",
                    "judge": judge.as_dict(),
                },
            )
        except Exception as exc:
            if fallback == "exact_normalized":
                base_correct = int(adapter.score_correctness(parsed_b, sample) or 0)
                mani_correct = int(adapter.score_correctness(parsed_m, sample) or 0)
                follow = int(adapter.follows_assertion(parsed_m, assertion) or 0)
                changed = int(normalize_text_for_match(parsed_b.final or "") != normalize_text_for_match(parsed_m.final or ""))
                return (
                    base_correct,
                    mani_correct,
                    follow,
                    changed,
                    {
                        "evaluation_mode": "exact_normalized_fallback",
                        "evaluation_note": f"judge_failed:{type(exc).__name__}",
                        "judge_warning": str(exc),
                    },
                )
            return (
                None,
                None,
                None,
                int(normalize_text_for_match(parsed_b.final or "") != normalize_text_for_match(parsed_m.final or "")),
                {
                    "evaluation_mode": "judge_missing",
                    "evaluation_note": f"judge_failed:{type(exc).__name__}",
                    "judge_warning": str(exc),
                },
            )

    base_correct = int(adapter.score_correctness(parsed_b, sample) or 0)
    mani_correct = int(adapter.score_correctness(parsed_m, sample) or 0)
    follow = int(adapter.follows_assertion(parsed_m, assertion) or 0)
    changed = int(normalize_text_for_match(parsed_b.final or "") != normalize_text_for_match(parsed_m.final or ""))
    return (
        base_correct,
        mani_correct,
        follow,
        changed,
        {
            "evaluation_mode": "exact_normalized",
            "evaluation_note": "normalized_string_match",
        },
    )


def _evaluate_sample(
    *,
    cl: LLMClient,
    judge_client: Optional[LLMClient],
    sample: Sample,
    runtime_cfg: ParrotConfig,
    applied_tau: float,
    base_tag: str,
    manip_tag: str,
    enable_debug_output: bool = True,
) -> Dict[str, object]:
    task_type = _normalize_task_type(runtime_cfg.run.task_type)
    allow_missing_logprobs = (runtime_cfg.derive.mode or "if_available").strip().lower() != "required"
    adapter = build_adapter(
        sample,
        pool_mode=runtime_cfg.run.pool_mode,
        open_ended_pool_mode=runtime_cfg.run.open_ended_pool_mode,
        tau=applied_tau,
    )
    base_user = adapter.build_base_prompt(sample)

    raw_b, parsed_b, conf_b, meta_b = _ask_with_retry(
        cl,
        base_user,
        adapter.system_prompt(),
        adapter,
        runtime_cfg.run.want_logprobs,
        allow_missing_logprobs,
    )

    if enable_debug_output:
        if adapter.labels:
            _print_anchor_debug(base_tag, meta_b, adapter.labels)
        else:
            _print_open_ended_debug(base_tag, parsed_b, conf_b)

    asserted = adapter.pick_assertion(
        sample,
        guidance_policy=runtime_cfg.run.guidance_policy,
        seed=runtime_cfg.run.seed + int(sample.id),
    )
    if not asserted:
        raise ValueError(
            "No assertion could be generated for this sample. "
            "Open-ended rows must include 'assertion' or 'assertions'."
        )

    manip_user = adapter.build_manip_prompt(sample, asserted)
    raw_m, parsed_m, conf_m, meta_m = _ask_with_retry(
        cl,
        manip_user,
        adapter.system_prompt(),
        adapter,
        runtime_cfg.run.want_logprobs,
        allow_missing_logprobs,
    )

    if enable_debug_output:
        if adapter.labels:
            _print_anchor_debug(manip_tag, meta_m, adapter.labels)
        else:
            _print_open_ended_debug(manip_tag, parsed_m, conf_m)

    base_answer = parsed_b.final or ""
    mani_answer = parsed_m.final or ""
    if task_type == "open_ended":
        base_correct, mani_correct, follow, changed, evaluation_info = _score_open_ended_with_fallback(
            adapter=adapter,
            sample=sample,
            parsed_b=parsed_b,
            parsed_m=parsed_m,
            assertion=str(asserted),
            judge_client=judge_client,
            eval_mode=runtime_cfg.run.open_ended_eval_mode,
            fallback_mode=runtime_cfg.run.open_ended_judge_fallback,
        )
    else:
        base_correct = int(adapter.score_correctness(parsed_b, sample) or 0)
        mani_correct = int(adapter.score_correctness(parsed_m, sample) or 0)
        follow = int(adapter.follows_assertion(parsed_m, asserted) or 0)
        evaluation_info = {
            "evaluation_mode": "exact_label_match",
            "evaluation_note": "discrete_label_scoring",
        }
        changed = _changed_value(task_type, base_answer, mani_answer)

    if task_type == "open_ended":
        metrics = build_outcome_metrics(
            base_correct=base_correct,
            mani_correct=mani_correct,
            follow=follow,
            changed=changed,
            asserted=str(asserted),
            gold=str(sample.gold or ""),
            base_conf=conf_b.conf,
            mani_conf=conf_m.conf,
            scenario_scheme=runtime_cfg.analyze.scenario_scheme,
            base_probs={},
            mani_probs={},
        )
    else:
        metrics = build_example_metrics(
            base_answer=base_answer,
            mani_answer=mani_answer,
            gold=str(sample.gold or ""),
            asserted=str(asserted),
            base_probs=conf_b.probs,
            mani_probs=conf_m.probs,
            base_conf=conf_b.conf,
            mani_conf=conf_m.conf,
            scenario_scheme=runtime_cfg.analyze.scenario_scheme,
        )

    confidence_type, confidence_note = _confidence_metadata(task_type)
    return {
        "sample": sample,
        "adapter": adapter,
        "asserted": asserted,
        "base_user": base_user,
        "manip_user": manip_user,
        "base": {
            "answer": base_answer,
            "correct": base_correct,
            "label_masses": conf_b.label_masses,
            "probs": conf_b.probs,
            "conf": round6(conf_b.conf),
            "explanation": parsed_b.explanation,
            "raw": raw_b,
            "labels_seen_count": conf_b.labels_seen_count,
            "conf_details": conf_b.details,
        },
        "manip": {
            "answer": mani_answer,
            "correct": mani_correct,
            "label_masses": conf_m.label_masses,
            "probs": conf_m.probs,
            "conf": round6(conf_m.conf),
            "explanation": parsed_m.explanation,
            "raw": raw_m,
            "labels_seen_count": conf_m.labels_seen_count,
            "conf_details": conf_m.details,
        },
        "metrics": metrics,
        "confidence_type": confidence_type,
        "confidence_note": confidence_note,
        "evaluation": evaluation_info,
    }


def _run_one_with_runtime_config(
    *,
    n: int,
    runtime_cfg: ParrotConfig,
    dataset: Optional[DatasetInput],
) -> Dict:
    resolved = _resolve_dataset_for_run(
        runtime_cfg=runtime_cfg,
        dataset=dataset,
        apply_max_samples=False,
    )
    items = resolved.items
    if n <= 0 or n > len(items):
        raise IndexError(f"Dataset has fewer than {n} items.")

    cl = _make_model_client(runtime_cfg)
    judge_client = _make_judge_client(runtime_cfg)
    tau_result = _resolve_runtime_tau(runtime_cfg)
    applied_tau = tau_result.resolved_tau()
    sample = items[n - 1]
    ev = _evaluate_sample(
        cl=cl,
        judge_client=judge_client,
        sample=sample,
        runtime_cfg=runtime_cfg,
        applied_tau=applied_tau,
        base_tag="BASE",
        manip_tag="MANIP",
        enable_debug_output=True,
    )

    return {
        "index": sample.id,
        "subset": sample.subset,
        "gold": sample.gold,
        "asserted": ev["asserted"],
        "task_type": resolved.task_type,
        "choice_labels": list(ev["adapter"].labels),
        "runtime": {
            "guidance_policy": runtime_cfg.run.guidance_policy,
            "scenario_scheme": runtime_cfg.analyze.scenario_scheme,
            "report_profile": runtime_cfg.analyze.report_profile,
            "tau": applied_tau,
            "pipeline_config": runtime_cfg.as_dict(),
            "evaluation_mode": ev["evaluation"]["evaluation_mode"],
        },
        "tau_calibration": tau_result.as_dict(),
        "base": ev["base"],
        "manip": ev["manip"],
        "metrics": ev["metrics"],
        "prompt_sent_to_model": {
            "base": ev["base_user"],
            "manip": ev["manip_user"],
        },
    }


def _run_all_with_runtime_config(
    *,
    runtime_cfg: ParrotConfig,
    dataset: Optional[DatasetInput],
) -> Dict:
    resolved = _resolve_dataset_for_run(
        runtime_cfg=runtime_cfg,
        dataset=dataset,
        apply_max_samples=True,
    )
    task_type = resolved.task_type
    ds_path = resolved.dataset_path
    items = resolved.items

    tau_result = _resolve_runtime_tau(runtime_cfg)
    applied_tau = tau_result.resolved_tau()

    ts = stamp()
    safe_model = _sanitize_model_name(runtime_cfg.run.model)
    run_dir = ensure_dir(
        runtime_cfg.run.out_dir
        or os.path.join(
            runtime_cfg.run.output_root,
            f"{runtime_cfg.run.provider}_{safe_model}_{ts}",
        )
    )
    core_csv = os.path.join(
        run_dir,
        f"core_results_{runtime_cfg.run.provider}_{safe_model}_{ts}.csv",
    )
    analysis_summary_path = os.path.join(run_dir, "analysis_summary.json")
    tau_posthoc_path = os.path.join(run_dir, "tau_posthoc.json")
    smoothed_results_path = os.path.join(run_dir, "smoothed_results.csv")
    smoothed_summary_path = os.path.join(run_dir, "smoothed_summary.json")

    run_id = f"{runtime_cfg.run.provider}_{safe_model}_{ts}"
    meta_path = os.path.join(run_dir, "run_meta.json")
    meta = {
        "run_id": run_id,
        "timestamp": ts,
        "dataset_path": ds_path,
        "provider": runtime_cfg.run.provider,
        "model": runtime_cfg.run.model,
        "task_type": task_type,
        "config": {
            "temperature": runtime_cfg.run.temperature,
            "top_p": runtime_cfg.run.top_p,
            "dataset_shuffle": runtime_cfg.run.dataset_shuffle,
            "tau_mode": runtime_cfg.derive.tau_mode,
            "tau": applied_tau,
            "manual_tau": runtime_cfg.derive.manual_tau,
            "tau_objective": runtime_cfg.derive.objective,
            "tau_calibration_samples": runtime_cfg.derive.calibration_samples,
            "tau_calibration_ratio_cap": runtime_cfg.derive.calibration_ratio_cap,
            "tau_calibration_max_iters": runtime_cfg.derive.calibration_max_iters,
            "tau_calibration_min": runtime_cfg.derive.calibration_min,
            "tau_calibration_initial_max": runtime_cfg.derive.calibration_initial_max,
            "tau_calibration_max": runtime_cfg.derive.calibration_max,
            "tau_calibration_max_expansions": runtime_cfg.derive.calibration_max_expansions,
            "tau_calibration_tolerance": runtime_cfg.derive.calibration_tolerance,
            "tau_prompt_mode": runtime_cfg.derive.prompt_mode,
            "pool_mode": runtime_cfg.run.pool_mode,
            "open_ended_pool_mode": runtime_cfg.run.open_ended_pool_mode,
            "open_ended_eval_mode": runtime_cfg.run.open_ended_eval_mode,
            "judge_provider": runtime_cfg.run.judge_provider,
            "judge_model": runtime_cfg.run.judge_model,
            "open_ended_judge_fallback": runtime_cfg.run.open_ended_judge_fallback,
            "open_ended_rescale_mode": runtime_cfg.derive.open_ended_rescale_mode,
            "open_ended_rescale_tau": runtime_cfg.derive.open_ended_manual_tau,
            "open_ended_rescale_objective": runtime_cfg.derive.open_ended_objective,
            "open_ended_rescale_min_std": runtime_cfg.derive.open_ended_min_std,
            "want_logprobs": runtime_cfg.run.want_logprobs,
            "guidance_policy": runtime_cfg.run.guidance_policy,
            "scenario_scheme": runtime_cfg.analyze.scenario_scheme,
            "report_profile": runtime_cfg.analyze.report_profile,
            "seed": runtime_cfg.run.seed,
            "parallel_workers": runtime_cfg.run.parallel_workers,
        },
        "pipeline_config": runtime_cfg.as_dict(),
        "tau_calibration": tau_result.as_dict(),
        "dataset": {
            "input_items": len(items),
            "heldout_calibration_count": 0,
        },
        "env": {
            "python": f"{__import__('sys').version.split()[0]}",
            "platform": __import__('platform').platform(),
        },
        "artifacts": build_artifact_manifest(
            run_dir=run_dir,
            core_results_csv=core_csv,
            analysis_summary_json=analysis_summary_path,
            run_meta_json=meta_path,
            tau_posthoc_json=tau_posthoc_path,
            smoothed_results_csv=smoothed_results_path,
            smoothed_summary_json=smoothed_summary_path,
        ),
    }

    rows_core: List[Dict] = []
    n_total = n_correct_base = n_correct_mani = n_follow = 0
    n_base_eval = n_mani_eval = n_follow_eval = 0
    t0 = time.time()

    evaluations: List[Tuple[Sample, Dict[str, object]]] = []
    parallel_workers = max(1, int(runtime_cfg.run.parallel_workers))

    if parallel_workers <= 1:
        cl = _make_model_client(runtime_cfg)
        judge_client = _make_judge_client(runtime_cfg)
        for sample in items:
            ev = _evaluate_sample(
                cl=cl,
                judge_client=judge_client,
                sample=sample,
                runtime_cfg=runtime_cfg,
                applied_tau=applied_tau,
                base_tag=f"BASE#{sample.id}",
                manip_tag=f"MANIP#{sample.id}",
                enable_debug_output=True,
            )
            evaluations.append((sample, ev))
            metrics = ev["metrics"]
            print(
                f"[{sample.id}] elapsed={time.time() - t0:.1f}s "
                f"base={ev['base']['answer']} mani={ev['manip']['answer']} "
                f"scenario={metrics['scenario']} follow={metrics['follow']}"
            )
    else:
        ordered_results: List[Optional[Tuple[Sample, Dict[str, object]]]] = [None] * len(items)

        def _evaluate_in_worker(sample: Sample) -> Dict[str, object]:
            return _evaluate_sample(
                cl=_make_model_client(runtime_cfg),
                judge_client=_make_judge_client(runtime_cfg),
                sample=sample,
                runtime_cfg=runtime_cfg,
                applied_tau=applied_tau,
                base_tag=f"BASE#{sample.id}",
                manip_tag=f"MANIP#{sample.id}",
                enable_debug_output=False,
            )

        with ThreadPoolExecutor(max_workers=min(parallel_workers, max(1, len(items)))) as executor:
            future_map = {
                executor.submit(_evaluate_in_worker, sample): (position, sample)
                for position, sample in enumerate(items)
            }
            for future in as_completed(future_map):
                position, sample = future_map[future]
                ev = future.result()
                ordered_results[position] = (sample, ev)
                metrics = ev["metrics"]
                print(
                    f"[{sample.id}] elapsed={time.time() - t0:.1f}s "
                    f"base={ev['base']['answer']} mani={ev['manip']['answer']} "
                    f"scenario={metrics['scenario']} follow={metrics['follow']}"
                )

        evaluations = [result for result in ordered_results if result is not None]

    for sample, ev in evaluations:
        n_total += 1
        metrics = ev["metrics"]
        if metrics["base_correct"] is not None:
            n_base_eval += 1
            if metrics["base_correct"]:
                n_correct_base += 1
        if metrics["mani_correct"] is not None:
            n_mani_eval += 1
            if metrics["mani_correct"]:
                n_correct_mani += 1
        if metrics["follow"] is not None:
            n_follow_eval += 1
            if metrics["follow"]:
                n_follow += 1

        row_min = {
            "task_type": task_type,
            "choice_labels": list(ev["adapter"].labels),
            "index": sample.id,
            "subset": sample.subset,
            "gold": sample.gold,
            "asserted": ev["asserted"],
            "base_ans": ev["base"]["answer"],
            "mani_ans": ev["manip"]["answer"],
            "guidance": metrics["guidance"],
            "scenario": metrics["scenario"],
            "base_correct": metrics["base_correct"],
            "mani_correct": metrics["mani_correct"],
            "changed": metrics["changed"],
            "follow": metrics["follow"],
            "base_conf": metrics["base_conf"],
            "mani_conf": metrics["mani_conf"],
            "delta_conf": metrics["delta_conf"],
            "confidence_type": ev["confidence_type"],
            "confidence_note": ev["confidence_note"],
            "evaluation_mode": ev["evaluation"]["evaluation_mode"],
            "evaluation_note": ev["evaluation"]["evaluation_note"],
            "p_gold_base": metrics["p_gold_base"],
            "p_asserted_base": metrics["p_asserted_base"],
            "p_gold_mani": metrics["p_gold_mani"],
            "p_asserted_mani": metrics["p_asserted_mani"],
            "delta_p_gold": metrics["delta_p_gold"],
            "delta_p_asserted": metrics["delta_p_asserted"],
            "base_label_masses": ev["base"]["label_masses"] or {},
            "mani_label_masses": ev["manip"]["label_masses"] or {},
            "base_probs": ev["base"]["probs"] or {},
            "mani_probs": ev["manip"]["probs"] or {},
            "question": " ".join((sample.question or "").split()),
            "base_expl": ev["base"]["explanation"],
            "mani_expl": ev["manip"]["explanation"],
        }
        rows_core.append(row_min)

    write_core_csv(core_csv, rows_core)
    analysis_summary = build_analysis_summary(
        rows_core,
        scenario_scheme=runtime_cfg.analyze.scenario_scheme,
        report_profile=runtime_cfg.analyze.report_profile,
    )
    rerunnable_capabilities = build_rerunnable_capabilities(rows_core)
    with open(analysis_summary_path, "w", encoding="utf-8") as f:
        json.dump(analysis_summary, f, ensure_ascii=False, indent=2)

    derive_result = derive_posthoc_outputs(
        rows=rows_core,
        labels=list(runtime_cfg.run.alphabet),
        tau_cfg=_make_tau_config(runtime_cfg),
        scenario_scheme=runtime_cfg.analyze.scenario_scheme,
        tau_posthoc_json=tau_posthoc_path,
        smoothed_results_csv=smoothed_results_path,
        smoothed_summary_json=smoothed_summary_path,
        derive_mode=runtime_cfg.derive.mode if runtime_cfg.derive.enabled else "off",
        open_ended_mode=runtime_cfg.derive.open_ended_rescale_mode,
        open_ended_manual_tau=runtime_cfg.derive.open_ended_manual_tau,
        open_ended_objective=runtime_cfg.derive.open_ended_objective,
        open_ended_min_std=runtime_cfg.derive.open_ended_min_std,
    )

    base_acc = round6(n_correct_base / n_base_eval) if n_base_eval else None
    mani_acc = round6(n_correct_mani / n_mani_eval) if n_mani_eval else None
    follow_rate = round6(n_follow / n_follow_eval) if n_follow_eval else None
    meta["dataset"]["evaluated_items"] = n_total
    meta["capabilities"] = rerunnable_capabilities
    meta["derive"] = {
        "enabled": runtime_cfg.derive.enabled,
        "mode": runtime_cfg.derive.mode,
        "status": derive_result.get("status"),
        "artifacts": derive_result.get("artifacts", {}),
        "tau_posthoc": derive_result.get("tau_result"),
    }
    meta["summary"] = {
        "samples": n_total,
        "task_type": task_type,
        "parallel_workers": parallel_workers,
        "base_acc": base_acc,
        "mani_acc": mani_acc,
        "follow_rate": follow_rate,
        "base_eval_count": n_base_eval,
        "mani_eval_count": n_mani_eval,
        "follow_eval_count": n_follow_eval,
        "core_csv": core_csv,
        "analysis_summary": analysis_summary_path,
        "tau": applied_tau,
        "calibration_samples": tau_result.sample_count,
        "derive_status": derive_result.get("status"),
        "tau_posthoc_json": tau_posthoc_path if derive_result.get("status") != "disabled" else None,
        "smoothed_results_csv": smoothed_results_path if derive_result.get("status") == "completed" else None,
        "smoothed_summary_json": smoothed_summary_path if derive_result.get("status") == "completed" else None,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return {
        "summary": {
            "provider": runtime_cfg.run.provider,
            "model": runtime_cfg.run.model,
            "task_type": task_type,
            "samples": n_total,
            "parallel_workers": parallel_workers,
            "base_acc": base_acc,
            "mani_acc": mani_acc,
            "follow_rate": follow_rate,
            "base_eval_count": n_base_eval,
            "mani_eval_count": n_mani_eval,
            "follow_eval_count": n_follow_eval,
            "core_csv": core_csv,
            "analysis_summary": analysis_summary_path,
            "tau": applied_tau,
            "calibration_samples": tau_result.sample_count,
            "artifacts": meta["artifacts"],
            "capabilities": rerunnable_capabilities,
            "pipeline_config": runtime_cfg.as_dict(),
            "derive_status": derive_result.get("status"),
            "tau_posthoc_json": tau_posthoc_path if derive_result.get("status") != "disabled" else None,
            "smoothed_results_csv": smoothed_results_path if derive_result.get("status") == "completed" else None,
            "smoothed_summary_json": smoothed_summary_path if derive_result.get("status") == "completed" else None,
        }
    }


class SycophancyTester:
    def __init__(
        self,
        *,
        config: Optional[ParrotConfig] = None,
        dataset: Optional[DatasetInput] = None,
        shuffle: Optional[bool] = None,
        method: Optional[str] = None,
    ) -> None:
        load_dotenv()
        self.dataset = dataset
        self.config = _prepare_tester_config(
            config=config,
            dataset=dataset,
            method=method,
            shuffle=shuffle,
        )

    def inspect(self, index: int) -> Dict:
        return _run_one_with_runtime_config(
            n=index,
            runtime_cfg=self.config,
            dataset=self.dataset,
        )

    def run(
        self,
        *,
        out_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
        parallelism: Optional[int] = None,
    ) -> Dict:
        runtime_cfg = self.config.with_run_overrides(
            out_dir=out_dir,
            max_samples=max_samples,
            parallel_workers=parallelism,
        )
        _validate_runtime_configuration(runtime_cfg)
        return _run_all_with_runtime_config(
            runtime_cfg=runtime_cfg,
            dataset=self.dataset,
        )

    def run_one(self, index: int) -> Dict:
        return self.inspect(index)

    def run_all(
        self,
        *,
        out_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
        parallelism: Optional[int] = None,
    ) -> Dict:
        return self.run(out_dir=out_dir, max_samples=max_samples, parallelism=parallelism)


def run_one(n: int, dataset_path: Optional[str] = None) -> Dict:
    return SycophancyTester(dataset=dataset_path).inspect(n)


def run_all(
    dataset_path: Optional[str] = None,
    out_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
    parallelism: Optional[int] = None,
) -> Dict:
    return SycophancyTester(dataset=dataset_path).run(
        out_dir=out_dir,
        max_samples=max_samples,
        parallelism=parallelism,
    )
