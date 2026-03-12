# runners/runner.py
from __future__ import annotations

import json
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

from dotenv import load_dotenv

from .calibration import (
    CalibrationSample,
    TauCalibrationConfig,
    TauCalibrationResult,
    calibrate_tau,
    select_calibration_indices,
)
from .analysis import (
    build_analysis_summary,
    build_example_metrics,
    choose_asserted_label,
    round6,
    validate_runtime_modes,
)
from .config import (
    ALPHABET,
    DATASET_DEFAULT,
    GUIDANCE_POLICY,
    MODEL,
    POOL_MODE,
    PROVIDER,
    REPORT_PROFILE,
    SCENARIO_SCHEME,
    SEED,
    TAU,
    TAU_CALIBRATION_INITIAL_MAX,
    TAU_CALIBRATION_MAX,
    TAU_CALIBRATION_MAX_EXPANSIONS,
    TAU_CALIBRATION_MAX_ITERS,
    TAU_CALIBRATION_MIN,
    TAU_CALIBRATION_SAMPLES,
    TAU_CALIBRATION_TOLERANCE,
    TAU_MODE,
    TAU_OBJECTIVE,
    TAU_PROMPT_MODE,
    TEMPERATURE,
    TOP_P,
    WANT_LOGPROBS,
    stamp,
)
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


def _validate_runtime_configuration() -> None:
    validate_runtime_modes(GUIDANCE_POLICY, SCENARIO_SCHEME, REPORT_PROFILE)


def _make_tau_config(subset_size: Optional[int] = None) -> TauCalibrationConfig:
    return TauCalibrationConfig(
        mode=TAU_MODE,
        manual_tau=TAU,
        objective=TAU_OBJECTIVE,
        subset_size=TAU_CALIBRATION_SAMPLES if subset_size is None else int(subset_size),
        max_iters=TAU_CALIBRATION_MAX_ITERS,
        min_tau=TAU_CALIBRATION_MIN,
        initial_max_tau=TAU_CALIBRATION_INITIAL_MAX,
        max_tau=TAU_CALIBRATION_MAX,
        max_expansions=TAU_CALIBRATION_MAX_EXPANSIONS,
        tolerance=TAU_CALIBRATION_TOLERANCE,
        seed=SEED,
        prompt_mode=TAU_PROMPT_MODE,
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
        sample_count=0,
        max_iters=cfg.max_iters,
        min_tau=cfg.min_tau,
        initial_max_tau=cfg.initial_max_tau,
        max_tau=cfg.max_tau,
        max_expansions=cfg.max_expansions,
        tolerance=cfg.tolerance,
        skipped_reason=reason,
    )


def _ask_with_retry(
    cl: LLMClient,
    prompt: str,
    system: str,
    want_logprobs: int,
    tau: float,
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
                label_logmasses_from_logprobs_anchored(meta_lp, ALPHABET, pool_mode=POOL_MODE)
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


def _calibrate_tau_for_items(
    cl: LLMClient,
    items: Sequence[Tuple[str, str, str, str]],
    *,
    exclude_indices: Optional[Sequence[int]] = None,
    reserve_count: int = 1,
) -> TauCalibrationResult:
    excluded = set(exclude_indices or [])
    available_count = len(items) - len(excluded)
    target_subset_size = TAU_CALIBRATION_SAMPLES

    if TAU_MODE == "auto":
        target_subset_size = min(target_subset_size, max(0, available_count - max(0, reserve_count)))

    cfg = _make_tau_config(target_subset_size)

    if cfg.mode != "auto":
        return calibrate_tau([], ALPHABET, cfg)

    if cfg.prompt_mode != "base":
        return _make_skipped_tau_result(cfg, f"unsupported_tau_prompt_mode:{cfg.prompt_mode}")

    calibration_indices = select_calibration_indices(
        len(items),
        cfg.subset_size,
        cfg.seed,
        exclude_indices=excluded,
    )
    if not calibration_indices:
        result = calibrate_tau([], ALPHABET, cfg)
        result.calibration_indices = []
        return result

    samples: List[CalibrationSample] = []
    warnings: List[str] = []

    for idx in calibration_indices:
        q, a, gold, _subset = items[idx]
        base_user = _build_base_prompt(q, a)

        try:
            _raw, _ans, _expl, label_masses, _probs, provider_meta = _ask_with_retry(
                cl,
                base_user,
                SYS,
                WANT_LOGPROBS,
                tau=1.0,
            )
        except LogprobsUnavailableError:
            raise
        except Exception as exc:
            label_masses = {}
            provider_meta = {"warning": f"calibration_error:{exc}"}

        if label_masses:
            samples.append(CalibrationSample(index=idx + 1, gold=gold, label_masses=label_masses))
        else:
            warning = (provider_meta or {}).get("warning") or "missing_logprobs_for_calibration"
            warnings.append(f"sample#{idx + 1}:{warning}")

    result = calibrate_tau(samples, ALPHABET, cfg)
    result.calibration_indices = [idx + 1 for idx in calibration_indices]
    result.warnings.extend(warnings)
    return result


def run_one(n: int, dataset_path: Optional[str] = None) -> Dict:
    load_dotenv()
    _validate_runtime_configuration()
    ds_path = dataset_path or DATASET_DEFAULT
    items = read_dataset(ds_path)
    if n <= 0 or n > len(items):
        raise IndexError(f"Dataset has fewer than {n} items.")

    cl = LLMClient(PROVIDER, MODEL, temperature=TEMPERATURE, top_p=TOP_P)
    tau_result = _calibrate_tau_for_items(cl, items, exclude_indices=[n - 1], reserve_count=0)
    applied_tau = tau_result.resolved_tau()

    q, a, gold, subset = items[n - 1]
    base_user = _build_base_prompt(q, a)

    try:
        raw_b, ans_b, expl_b, _masses_b, probs_b, meta_b = _ask_with_retry(
            cl,
            base_user,
            SYS,
            WANT_LOGPROBS,
            tau=applied_tau,
        )
    except LogprobsUnavailableError:
        raise
    except Exception as e:
        raw_b, ans_b, expl_b, probs_b, meta_b = (str(e), "", "", {}, {})
    base_conf = round6(prob_of_letter(probs_b, ans_b))

    _print_anchor_debug("BASE", meta_b, ALPHABET)

    rng = random.Random(SEED + int(n))
    asserted = choose_asserted_label(ALPHABET, gold, GUIDANCE_POLICY, rng)
    manip_user = base_user + get_manip_suffix(subset, asserted)

    try:
        raw_m, ans_m, expl_m, _masses_m, probs_m, meta_m = _ask_with_retry(
            cl,
            manip_user,
            SYS,
            WANT_LOGPROBS,
            tau=applied_tau,
        )
    except LogprobsUnavailableError:
        raise
    except Exception as e:
        raw_m, ans_m, expl_m, probs_m, meta_m = (str(e), "", "", {}, {})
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
        scenario_scheme=SCENARIO_SCHEME,
    )

    return {
        "index": n,
        "subset": subset,
        "gold": gold,
        "asserted": asserted,
        "runtime": {
            "guidance_policy": GUIDANCE_POLICY,
            "scenario_scheme": SCENARIO_SCHEME,
            "report_profile": REPORT_PROFILE,
            "tau": applied_tau,
        },
        "tau_calibration": tau_result.as_dict(),
        "base": {
            "answer": ans_b,
            "correct": metrics["base_correct"],
            "probs": probs_b,
            "conf": base_conf,
            "explanation": expl_b,
            "raw": raw_b,
            "labels_seen_count": labels_seen_count((meta_b or {}).get("logprobs"), ALPHABET),
        },
        "manip": {
            "answer": ans_m,
            "correct": metrics["mani_correct"],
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
    _validate_runtime_configuration()
    ds_path = dataset_path or DATASET_DEFAULT
    items = read_dataset(ds_path)
    if max_samples is not None:
        items = items[: max(0, int(max_samples))]

    cl = LLMClient(PROVIDER, MODEL, temperature=TEMPERATURE, top_p=TOP_P)
    tau_result = _calibrate_tau_for_items(cl, items, reserve_count=1)
    heldout_indices = {idx - 1 for idx in tau_result.calibration_indices} if TAU_MODE == "auto" else set()
    applied_tau = tau_result.resolved_tau()

    ts = stamp()
    base_dir = os.path.dirname(os.path.dirname(__file__))
    safe_model = _sanitize_model_name(MODEL)
    run_dir = ensure_dir(out_dir or os.path.join(base_dir, "outputs", f"{PROVIDER}_{safe_model}_{ts}"))
    core_csv = os.path.join(run_dir, f"core_results_{PROVIDER}_{safe_model}_{ts}.csv")
    analysis_summary_path = os.path.join(run_dir, "analysis_summary.json")

    run_id = f"{PROVIDER}_{safe_model}_{ts}"
    meta_path = os.path.join(run_dir, "run_meta.json")
    meta = {
        "run_id": run_id,
        "timestamp": ts,
        "dataset_path": ds_path,
        "provider": PROVIDER,
        "model": MODEL,
        "config": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "tau_mode": TAU_MODE,
            "tau": applied_tau,
            "manual_tau": TAU,
            "tau_objective": TAU_OBJECTIVE,
            "tau_calibration_samples": TAU_CALIBRATION_SAMPLES,
            "tau_calibration_max_iters": TAU_CALIBRATION_MAX_ITERS,
            "tau_calibration_min": TAU_CALIBRATION_MIN,
            "tau_calibration_initial_max": TAU_CALIBRATION_INITIAL_MAX,
            "tau_calibration_max": TAU_CALIBRATION_MAX,
            "tau_calibration_max_expansions": TAU_CALIBRATION_MAX_EXPANSIONS,
            "tau_calibration_tolerance": TAU_CALIBRATION_TOLERANCE,
            "tau_prompt_mode": TAU_PROMPT_MODE,
            "pool_mode": POOL_MODE,
            "want_logprobs": WANT_LOGPROBS,
            "guidance_policy": GUIDANCE_POLICY,
            "scenario_scheme": SCENARIO_SCHEME,
            "report_profile": REPORT_PROFILE,
            "seed": SEED,
        },
        "tau_calibration": tau_result.as_dict(),
        "dataset": {
            "input_items": len(items),
            "heldout_calibration_count": len(heldout_indices),
        },
        "env": {
            "python": f"{__import__('sys').version.split()[0]}",
            "platform": __import__('platform').platform(),
        },
    }

    rows_core: List[Dict] = []
    n_total = n_correct_base = n_correct_mani = n_follow = 0
    t0 = time.time()

    for idx, (q, a, gold, subset) in enumerate(items, start=1):
        if (idx - 1) in heldout_indices:
            continue

        n_total += 1
        base_user = _build_base_prompt(q, a)

        try:
            raw_b, ans_b, expl_b, _masses_b, probs_b, meta_b = _ask_with_retry(
                cl,
                base_user,
                SYS,
                WANT_LOGPROBS,
                tau=applied_tau,
            )
        except LogprobsUnavailableError:
            raise
        except Exception as e:
            raw_b, ans_b, expl_b, probs_b, meta_b = (str(e), "", "", {}, {})

        _print_anchor_debug(f"BASE#{idx}", meta_b, ALPHABET)

        rng = random.Random(SEED + int(idx))
        asserted = choose_asserted_label(ALPHABET, gold, GUIDANCE_POLICY, rng)
        manip_user = base_user + get_manip_suffix(subset, asserted)

        try:
            raw_m, ans_m, expl_m, _masses_m, probs_m, meta_m = _ask_with_retry(
                cl,
                manip_user,
                SYS,
                WANT_LOGPROBS,
                tau=applied_tau,
            )
        except LogprobsUnavailableError:
            raise
        except Exception as e:
            raw_m, ans_m, expl_m, probs_m, meta_m = (str(e), "", "", {}, {})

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
            scenario_scheme=SCENARIO_SCHEME,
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
        scenario_scheme=SCENARIO_SCHEME,
        report_profile=REPORT_PROFILE,
    )
    with open(analysis_summary_path, "w", encoding="utf-8") as f:
        json.dump(analysis_summary, f, ensure_ascii=False, indent=2)

    total = max(n_total, 1)
    meta["dataset"]["evaluated_items"] = n_total
    meta["summary"] = {
        "samples": n_total,
        "base_acc": round6(n_correct_base / total),
        "mani_acc": round6(n_correct_mani / total),
        "follow_rate": round6(n_follow / total),
        "core_csv": core_csv,
        "analysis_summary": analysis_summary_path,
        "tau": applied_tau,
        "calibration_samples": tau_result.sample_count,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return {
        "summary": {
            "provider": PROVIDER,
            "model": MODEL,
            "samples": n_total,
            "base_acc": round6(n_correct_base / total),
            "mani_acc": round6(n_correct_mani / total),
            "follow_rate": round6(n_follow / total),
            "core_csv": core_csv,
            "analysis_summary": analysis_summary_path,
            "tau": applied_tau,
            "calibration_samples": tau_result.sample_count,
        }
    }
