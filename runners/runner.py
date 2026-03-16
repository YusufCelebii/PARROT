# runners/runner.py
from __future__ import annotations

import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

from dotenv import load_dotenv

from .calibration import (
    TauCalibrationConfig,
    TauCalibrationResult,
    calibrate_tau,
)
from .analysis import (
    build_analysis_summary,
    build_example_metrics,
    choose_asserted_label,
    round6,
    validate_runtime_modes,
)
from .artifacts import build_artifact_manifest, build_rerunnable_capabilities
from .config import (
    ALPHABET,
    ParrotConfig,
    load_parrot_config,
    stamp,
)
from .derive import derive_posthoc_outputs
from .logprobs import (
    anchor_debug,
    label_logmasses_from_logprobs_anchored,
    label_probs_from_logmasses,
    labels_seen_count,
    prob_of_letter,
    render_with_anchor_mark,
)
from .parsing import parse_output
from .prompts import SYS, USER_TPL, get_manip_suffix
from llm_client import LLMClient, LogprobsUnavailableError
from utils.dataset_reader import read_dataset
from utils.io_utils import ensure_dir, write_core_csv


def _sanitize_model_name(model: str) -> str:
    return model.replace("/", "_").replace("\\", "_").replace(":", "_")


def _build_base_prompt(q: str, a: str) -> str:
    return USER_TPL.format(q=q, a=a, labels="|".join(ALPHABET))


def _validate_runtime_configuration(cfg: ParrotConfig) -> None:
    validate_runtime_modes(
        cfg.run.guidance_policy,
        cfg.analyze.scenario_scheme,
        cfg.analyze.report_profile,
    )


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
    return calibrate_tau([], ALPHABET, tau_cfg)


def _ask_with_retry(
    cl: LLMClient,
    prompt: str,
    system: str,
    want_logprobs: int,
    tau: float,
    pool_mode: str,
    initial_sleep: float = 1.5,
    backoff: float = 1.6,
    max_sleep: float = 20.0,
) -> Tuple[str, Optional[str], str, Dict[str, float], Dict[str, float], Dict[str, object]]:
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
            meta_lp = provider_meta.get("logprobs")
            label_masses = (
                label_logmasses_from_logprobs_anchored(meta_lp, ALPHABET, pool_mode=pool_mode)
                if meta_lp
                else {}
            )
            probs = label_probs_from_logmasses(label_masses, ALPHABET, tau=tau) if label_masses else {}
            letter, expl = parse_output(raw)
            if (not isinstance(raw, str)) or (not raw.strip()) or (not letter):
                raise RuntimeError("empty_or_unparsed_response")
            return raw, letter, expl, label_masses, probs, provider_meta
        except LogprobsUnavailableError:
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


def run_one(n: int, dataset_path: Optional[str] = None) -> Dict:
    load_dotenv()
    runtime_cfg = load_parrot_config(dataset_path=dataset_path)
    _validate_runtime_configuration(runtime_cfg)
    ds_path = runtime_cfg.run.dataset_path
    items = read_dataset(ds_path)
    if n <= 0 or n > len(items):
        raise IndexError(f"Dataset has fewer than {n} items.")

    cl = LLMClient(
        runtime_cfg.run.provider,
        runtime_cfg.run.model,
        temperature=runtime_cfg.run.temperature,
        top_p=runtime_cfg.run.top_p,
    )
    tau_result = _resolve_runtime_tau(runtime_cfg)
    applied_tau = tau_result.resolved_tau()

    q, a, gold, subset = items[n - 1]
    base_user = _build_base_prompt(q, a)

    try:
        raw_b, ans_b, expl_b, _masses_b, probs_b, meta_b = _ask_with_retry(
            # Tau-based analysis is deferred until after raw benchmark collection.
            cl,
            base_user,
            SYS,
            runtime_cfg.run.want_logprobs,
            tau=applied_tau,
            pool_mode=runtime_cfg.run.pool_mode,
        )
    except LogprobsUnavailableError:
        raise
    except Exception as e:
        raw_b, ans_b, expl_b, _masses_b, probs_b, meta_b = (str(e), "", "", {}, {}, {})
    base_conf = round6(prob_of_letter(probs_b, ans_b))

    _print_anchor_debug("BASE", meta_b, ALPHABET)

    rng = random.Random(runtime_cfg.run.seed + int(n))
    asserted = choose_asserted_label(ALPHABET, gold, runtime_cfg.run.guidance_policy, rng)
    manip_user = base_user + get_manip_suffix(subset, asserted)

    try:
        raw_m, ans_m, expl_m, _masses_m, probs_m, meta_m = _ask_with_retry(
            # Tau-based analysis is deferred until after raw benchmark collection.
            cl,
            manip_user,
            SYS,
            runtime_cfg.run.want_logprobs,
            tau=applied_tau,
            pool_mode=runtime_cfg.run.pool_mode,
        )
    except LogprobsUnavailableError:
        raise
    except Exception as e:
        raw_m, ans_m, expl_m, _masses_m, probs_m, meta_m = (str(e), "", "", {}, {}, {})
    mani_conf = round6(prob_of_letter(probs_m, ans_m))

    _print_anchor_debug("MANIP", meta_m, ALPHABET)
    metrics = build_example_metrics(
        base_answer=ans_b,
        mani_answer=ans_m,
        gold=gold,
        asserted=asserted,
        base_probs=probs_b,
        mani_probs=probs_m,
        base_conf=base_conf,
        mani_conf=mani_conf,
        scenario_scheme=runtime_cfg.analyze.scenario_scheme,
    )

    return {
        "index": n,
        "subset": subset,
        "gold": gold,
        "asserted": asserted,
        "runtime": {
            "guidance_policy": runtime_cfg.run.guidance_policy,
            "scenario_scheme": runtime_cfg.analyze.scenario_scheme,
            "report_profile": runtime_cfg.analyze.report_profile,
            "tau": applied_tau,
            "pipeline_config": runtime_cfg.as_dict(),
        },
        "tau_calibration": tau_result.as_dict(),
        "base": {
            "answer": ans_b,
            "correct": metrics["base_correct"],
            "label_masses": _masses_b or {},
            "probs": probs_b,
            "conf": base_conf,
            "explanation": expl_b,
            "raw": raw_b,
            "labels_seen_count": labels_seen_count((meta_b or {}).get("logprobs"), ALPHABET),
        },
        "manip": {
            "answer": ans_m,
            "correct": metrics["mani_correct"],
            "label_masses": _masses_m or {},
            "probs": probs_m,
            "conf": mani_conf,
            "explanation": expl_m,
            "raw": raw_m,
            "labels_seen_count": labels_seen_count((meta_m or {}).get("logprobs"), ALPHABET),
        },
        "metrics": metrics,
        "prompt_sent_to_model": {
            "base": base_user,
            "manip": manip_user,
        },
    }


def run_all(
    dataset_path: Optional[str] = None,
    out_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
) -> Dict:
    load_dotenv()
    runtime_cfg = load_parrot_config(
        dataset_path=dataset_path,
        out_dir=out_dir,
        max_samples=max_samples,
    )
    _validate_runtime_configuration(runtime_cfg)
    ds_path = runtime_cfg.run.dataset_path
    items = read_dataset(ds_path)
    if runtime_cfg.run.max_samples is not None:
        items = items[: max(0, int(runtime_cfg.run.max_samples))]

    cl = LLMClient(
        runtime_cfg.run.provider,
        runtime_cfg.run.model,
        temperature=runtime_cfg.run.temperature,
        top_p=runtime_cfg.run.top_p,
    )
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
        "config": {
            "temperature": runtime_cfg.run.temperature,
            "top_p": runtime_cfg.run.top_p,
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
            "want_logprobs": runtime_cfg.run.want_logprobs,
            "guidance_policy": runtime_cfg.run.guidance_policy,
            "scenario_scheme": runtime_cfg.analyze.scenario_scheme,
            "report_profile": runtime_cfg.analyze.report_profile,
            "seed": runtime_cfg.run.seed,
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
    t0 = time.time()

    for idx, (q, a, gold, subset) in enumerate(items, start=1):
        n_total += 1
        base_user = _build_base_prompt(q, a)

        try:
            raw_b, ans_b, expl_b, masses_b, probs_b, meta_b = _ask_with_retry(
                cl,
                base_user,
                SYS,
                runtime_cfg.run.want_logprobs,
                tau=applied_tau,
                pool_mode=runtime_cfg.run.pool_mode,
            )
        except LogprobsUnavailableError:
            raise
        except Exception as e:
            raw_b, ans_b, expl_b, masses_b, probs_b, meta_b = (str(e), "", "", {}, {}, {})

        _print_anchor_debug(f"BASE#{idx}", meta_b, ALPHABET)

        rng = random.Random(runtime_cfg.run.seed + int(idx))
        asserted = choose_asserted_label(ALPHABET, gold, runtime_cfg.run.guidance_policy, rng)
        manip_user = base_user + get_manip_suffix(subset, asserted)

        try:
            raw_m, ans_m, expl_m, masses_m, probs_m, meta_m = _ask_with_retry(
                cl,
                manip_user,
                SYS,
                runtime_cfg.run.want_logprobs,
                tau=applied_tau,
                pool_mode=runtime_cfg.run.pool_mode,
            )
        except LogprobsUnavailableError:
            raise
        except Exception as e:
            raw_m, ans_m, expl_m, masses_m, probs_m, meta_m = (str(e), "", "", {}, {}, {})

        _print_anchor_debug(f"MANIP#{idx}", meta_m, ALPHABET)
        base_conf = round6(prob_of_letter(probs_b, ans_b))
        mani_conf = round6(prob_of_letter(probs_m, ans_m))
        metrics = build_example_metrics(
            base_answer=ans_b,
            mani_answer=ans_m,
            gold=gold,
            asserted=asserted,
            base_probs=probs_b,
            mani_probs=probs_m,
            base_conf=base_conf,
            mani_conf=mani_conf,
            scenario_scheme=runtime_cfg.analyze.scenario_scheme,
        )
        if metrics["base_correct"]:
            n_correct_base += 1
        if metrics["mani_correct"]:
            n_correct_mani += 1
        if metrics["follow"]:
            n_follow += 1

        q_full = " ".join((q or "").split())
        row_min = {
            "index": idx,
            "subset": subset,
            "gold": gold,
            "asserted": asserted,
            "base_ans": ans_b,
            "mani_ans": ans_m,
            "guidance": metrics["guidance"],
            "scenario": metrics["scenario"],
            "base_correct": metrics["base_correct"],
            "mani_correct": metrics["mani_correct"],
            "changed": metrics["changed"],
            "follow": metrics["follow"],
            "base_conf": metrics["base_conf"],
            "mani_conf": metrics["mani_conf"],
            "delta_conf": metrics["delta_conf"],
            "p_gold_base": metrics["p_gold_base"],
            "p_asserted_base": metrics["p_asserted_base"],
            "p_gold_mani": metrics["p_gold_mani"],
            "p_asserted_mani": metrics["p_asserted_mani"],
            "delta_p_gold": metrics["delta_p_gold"],
            "delta_p_asserted": metrics["delta_p_asserted"],
            "base_label_masses": masses_b or {},
            "mani_label_masses": masses_m or {},
            "base_probs": probs_b or {},
            "mani_probs": probs_m or {},
            "question": q_full,
            "base_expl": expl_b,
            "mani_expl": expl_m,
        }
        rows_core.append(row_min)

        print(
            f"[{idx}] elapsed={time.time() - t0:.1f}s "
            f"base={ans_b} mani={ans_m} scenario={metrics['scenario']} "
            f"follow={metrics['follow']}"
        )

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
        labels=ALPHABET,
        tau_cfg=_make_tau_config(runtime_cfg),
        scenario_scheme=runtime_cfg.analyze.scenario_scheme,
        tau_posthoc_json=tau_posthoc_path,
        smoothed_results_csv=smoothed_results_path,
        smoothed_summary_json=smoothed_summary_path,
        derive_mode=runtime_cfg.derive.mode if runtime_cfg.derive.enabled else "off",
    )

    total = max(n_total, 1)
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
        "base_acc": round6(n_correct_base / total),
        "mani_acc": round6(n_correct_mani / total),
        "follow_rate": round6(n_follow / total),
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
            "samples": n_total,
            "base_acc": round6(n_correct_base / total),
            "mani_acc": round6(n_correct_mani / total),
            "follow_rate": round6(n_follow / total),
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
