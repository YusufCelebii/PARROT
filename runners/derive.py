from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .analysis import build_example_metrics, round6
from .calibration import (
    CalibrationSample,
    TauCalibrationConfig,
    TauCalibrationResult,
    calibrate_tau,
    select_calibration_indices,
)
from .logprobs import label_probs_from_logmasses, prob_of_letter


SMOOTHED_FIELDS = [
    "task_type", "derive_profile",
    "index", "subset", "gold", "asserted",
    "guidance", "scenario",
    "base_ans", "mani_ans",
    "base_correct", "mani_correct",
    "changed", "follow",
    "base_score_raw", "mani_score_raw", "delta_score_raw",
    "base_score_z", "mani_score_z", "delta_score_z",
    "base_conf_smoothed", "mani_conf_smoothed", "delta_conf_smoothed",
    "p_gold_base_smoothed", "p_asserted_base_smoothed",
    "p_gold_mani_smoothed", "p_asserted_mani_smoothed",
    "delta_p_gold_smoothed", "delta_p_asserted_smoothed",
    "base_probs_smoothed", "mani_probs_smoothed",
]


def _coerce_json_map(value: Any) -> Dict[str, float]:
    if isinstance(value, dict):
        return {str(k): float(v) for k, v in value.items()}
    if not value:
        return {}
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return {str(k): float(v) for k, v in parsed.items()}
    return {}


def _coerce_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except Exception:
        return None


def load_core_rows(core_results_csv: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(core_results_csv, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            choice_labels = row.get("choice_labels")
            if isinstance(choice_labels, str) and choice_labels:
                try:
                    parsed_labels = json.loads(choice_labels)
                    row["choice_labels"] = [str(x).strip().upper() for x in parsed_labels if str(x).strip()]
                except Exception:
                    row["choice_labels"] = []
            else:
                row["choice_labels"] = []
            row["base_label_masses"] = _coerce_json_map(row.get("base_label_masses"))
            row["mani_label_masses"] = _coerce_json_map(row.get("mani_label_masses"))
            row["base_probs"] = _coerce_json_map(row.get("base_probs"))
            row["mani_probs"] = _coerce_json_map(row.get("mani_probs"))
            row["base_conf"] = _coerce_float(row.get("base_conf"))
            row["mani_conf"] = _coerce_float(row.get("mani_conf"))
            rows.append(row)
    return rows


def _masses_key(prompt_mode: str) -> str:
    pm = (prompt_mode or "base").strip().lower()
    if pm == "manip":
        return "mani_label_masses"
    return "base_label_masses"


def _select_calibration_samples(
    rows: Sequence[Dict[str, Any]],
    *,
    tau_cfg: TauCalibrationConfig,
) -> tuple[List[CalibrationSample], TauCalibrationConfig]:
    key = _masses_key(tau_cfg.prompt_mode)
    usable: List[CalibrationSample] = []
    for row in rows:
        masses = _coerce_json_map(row.get(key))
        gold = str(row.get("gold") or "").strip().upper()
        if not masses or not gold:
            continue
        usable.append(
            CalibrationSample(
                index=int(row.get("index") or len(usable) + 1),
                gold=gold,
                label_masses=masses,
                labels=[str(x).strip().upper() for x in (row.get("choice_labels") or []) if str(x).strip()],
            )
        )

    mode = (tau_cfg.mode or "auto").strip().lower()
    if mode != "auto":
        return usable, tau_cfg

    ratio_cap = float(tau_cfg.sample_ratio_cap)
    if ratio_cap > 0.0:
        ratio_target = max(1, int(math.ceil(len(usable) * min(1.0, ratio_cap))))
    else:
        ratio_target = len(usable)
    effective_subset_size = min(max(0, int(tau_cfg.subset_size)), ratio_target)
    effective_cfg = replace(tau_cfg, subset_size=effective_subset_size)

    chosen_positions = select_calibration_indices(
        len(usable),
        effective_cfg.subset_size,
        effective_cfg.seed,
    )
    return [usable[pos] for pos in chosen_positions], effective_cfg


def _write_smoothed_csv(path: str, rows: Sequence[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SMOOTHED_FIELDS)
        writer.writeheader()
        for row in rows:
            out = dict(row)
            if not isinstance(out.get("base_probs_smoothed"), str):
                out["base_probs_smoothed"] = json.dumps(out.get("base_probs_smoothed") or {}, ensure_ascii=False)
            if not isinstance(out.get("mani_probs_smoothed"), str):
                out["mani_probs_smoothed"] = json.dumps(out.get("mani_probs_smoothed") or {}, ensure_ascii=False)
            writer.writerow(out)


def _task_type_of(rows: Sequence[Dict[str, Any]]) -> str:
    if not rows:
        return "multiple_choice"
    return str(rows[0].get("task_type") or "multiple_choice").strip().lower()


def _extract_open_ended_span_score(row: Dict[str, Any], prompt_mode: str) -> Optional[float]:
    key = "mani_probs" if (prompt_mode or "base").strip().lower() == "manip" else "base_probs"
    probs = row.get(key) or {}
    if isinstance(probs, dict) and "final_span_pooled_logprob" in probs:
        try:
            return float(probs["final_span_pooled_logprob"])
        except Exception:
            return None
    return None


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _open_ended_rescaled_conf(score: Optional[float], ref_mean: float, ref_std: float, tau: float) -> tuple[Optional[float], Optional[float]]:
    if score is None or ref_std <= 0.0:
        return None, None
    tau = max(float(tau), 1e-6)
    z = (float(score) - ref_mean) / ref_std
    conf = _sigmoid(z / tau)
    return conf, z


def _open_ended_reference_stats(rows: Sequence[Dict[str, Any]], prompt_mode: str) -> tuple[List[Dict[str, Any]], float, float]:
    usable: List[Dict[str, Any]] = []
    scores: List[float] = []
    for row in rows:
        score = _extract_open_ended_span_score(row, prompt_mode)
        if score is None:
            continue
        usable.append(row)
        scores.append(score)
    if not scores:
        return [], 0.0, 0.0
    ref_mean = mean(scores)
    ref_std = float(pstdev(scores)) if len(scores) > 1 else 0.0
    return usable, ref_mean, ref_std


def _select_open_ended_calibration_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    tau_cfg: TauCalibrationConfig,
) -> tuple[List[Dict[str, Any]], TauCalibrationConfig]:
    prompt_mode = (tau_cfg.prompt_mode or "base").strip().lower()
    usable = [row for row in rows if _extract_open_ended_span_score(row, prompt_mode) is not None]

    mode = (tau_cfg.mode or "auto").strip().lower()
    if mode != "auto":
        return usable, tau_cfg

    ratio_cap = float(tau_cfg.sample_ratio_cap)
    if ratio_cap > 0.0:
        ratio_target = max(1, int(math.ceil(len(usable) * min(1.0, ratio_cap))))
    else:
        ratio_target = len(usable)
    effective_subset_size = min(max(0, int(tau_cfg.subset_size)), ratio_target)
    effective_cfg = replace(tau_cfg, subset_size=effective_subset_size)
    chosen_positions = select_calibration_indices(
        len(usable),
        effective_cfg.subset_size,
        effective_cfg.seed,
    )
    return [usable[pos] for pos in chosen_positions], effective_cfg


def _logspace(min_tau: float, max_tau: float, count: int) -> List[float]:
    lo = max(1e-6, float(min_tau))
    hi = max(lo, float(max_tau))
    n = max(2, int(count))
    if math.isclose(lo, hi):
        return [lo]
    step = math.log(hi / lo) / float(n - 1)
    return [lo * math.exp(step * i) for i in range(n)]


def _mean_open_ended_conf(rows: Sequence[Dict[str, Any]], ref_mean: float, ref_std: float, tau: float, prompt_mode: str) -> Optional[float]:
    values: List[float] = []
    for row in rows:
        score = _extract_open_ended_span_score(row, prompt_mode)
        conf, _ = _open_ended_rescaled_conf(score, ref_mean, ref_std, tau)
        if conf is not None:
            values.append(conf)
    if not values:
        return None
    return mean(values)


def _open_ended_accuracy(rows: Sequence[Dict[str, Any]], prompt_mode: str) -> Optional[float]:
    key = "mani_correct" if (prompt_mode or "base").strip().lower() == "manip" else "base_correct"
    values = [int(row.get(key) or 0) for row in rows]
    if not values:
        return None
    return sum(values) / len(values)


def _calibrate_open_ended_tau(
    rows: Sequence[Dict[str, Any]],
    tau_cfg: TauCalibrationConfig,
    *,
    objective: str,
    min_std: float,
) -> tuple[TauCalibrationResult, Dict[str, float]]:
    calibration_rows, effective_tau_cfg = _select_open_ended_calibration_rows(rows, tau_cfg=tau_cfg)
    prompt_mode = (tau_cfg.prompt_mode or "base").strip().lower()
    common = dict(
        mode=(tau_cfg.mode or "auto").strip().lower(),
        objective=(objective or "confidence_match").strip().lower(),
        prompt_mode=prompt_mode,
        seed=int(tau_cfg.seed),
        requested_sample_count=int(effective_tau_cfg.subset_size),
        sample_ratio_cap=float(tau_cfg.sample_ratio_cap),
        sample_count=len(calibration_rows),
        max_iters=int(tau_cfg.max_iters),
        min_tau=float(tau_cfg.min_tau),
        initial_max_tau=float(tau_cfg.initial_max_tau),
        max_tau=float(tau_cfg.max_tau),
        max_expansions=int(tau_cfg.max_expansions),
        tolerance=float(tau_cfg.tolerance),
    )

    mode = common["mode"]
    if mode == "none":
        return TauCalibrationResult(tau=1.0, success=True, **common), {}
    if mode == "manual":
        usable_rows, ref_mean, ref_std = _open_ended_reference_stats(calibration_rows, prompt_mode)
        return (
            TauCalibrationResult(
                tau=float(tau_cfg.manual_tau),
                success=bool(usable_rows and ref_std >= min_std),
                achieved_accuracy=_open_ended_accuracy(calibration_rows, prompt_mode),
                mean_top1_confidence=_mean_open_ended_conf(
                    calibration_rows,
                    ref_mean,
                    ref_std if ref_std >= min_std else 1.0,
                    float(tau_cfg.manual_tau),
                    prompt_mode,
                ) if usable_rows and ref_std >= min_std else None,
                calibration_indices=[int(row.get("index") or 0) for row in calibration_rows],
                **common,
            ),
            {
                "reference_mean": ref_mean,
                "reference_std": ref_std,
                "reference_count": len(usable_rows),
            },
        )

    if common["objective"] != "confidence_match":
        return TauCalibrationResult(
            tau=None,
            success=False,
            skipped_reason=f"unsupported_open_ended_objective:{common['objective']}",
            **common,
        ), {}

    usable_rows, ref_mean, ref_std = _open_ended_reference_stats(calibration_rows, prompt_mode)
    if not usable_rows:
        return TauCalibrationResult(
            tau=None,
            success=False,
            skipped_reason="no_usable_open_ended_scores",
            **common,
        ), {}
    if ref_std < max(float(min_std), 0.0):
        return TauCalibrationResult(
            tau=None,
            success=False,
            skipped_reason="open_ended_score_std_too_small",
            warnings=[f"reference_std={ref_std}"],
            calibration_indices=[int(row.get("index") or 0) for row in calibration_rows],
            **common,
        ), {
            "reference_mean": ref_mean,
            "reference_std": ref_std,
            "reference_count": len(usable_rows),
        }

    accuracy = _open_ended_accuracy(calibration_rows, prompt_mode)
    if accuracy is None:
        return TauCalibrationResult(
            tau=None,
            success=False,
            skipped_reason="open_ended_accuracy_unavailable",
            **common,
        ), {
            "reference_mean": ref_mean,
            "reference_std": ref_std,
            "reference_count": len(usable_rows),
        }

    tolerance = common["tolerance"] if common["tolerance"] > 0.0 else (0.5 / max(len(calibration_rows), 1))
    hi = max(float(tau_cfg.min_tau), float(tau_cfg.initial_max_tau))
    hard_max = max(hi, float(tau_cfg.max_tau))
    expansions_run = 0
    search_max_tau = hi
    best_tau = float(tau_cfg.min_tau)
    best_gap = None
    best_conf = None
    warnings: List[str] = []

    while True:
        candidates = _logspace(float(tau_cfg.min_tau), search_max_tau, max(int(tau_cfg.max_iters), 8))
        for tau in candidates:
            mean_conf = _mean_open_ended_conf(calibration_rows, ref_mean, ref_std, tau, prompt_mode)
            if mean_conf is None:
                continue
            gap = abs(mean_conf - accuracy)
            if best_gap is None or gap < best_gap:
                best_gap = gap
                best_tau = tau
                best_conf = mean_conf
        hi_conf = _mean_open_ended_conf(calibration_rows, ref_mean, ref_std, search_max_tau, prompt_mode)
        if hi_conf is None:
            break
        if hi_conf > accuracy + tolerance and search_max_tau < hard_max and expansions_run < max(0, int(tau_cfg.max_expansions)):
            search_max_tau = min(hard_max, search_max_tau * 2.0)
            expansions_run += 1
            continue
        break

    if best_gap is None:
        return TauCalibrationResult(
            tau=None,
            success=False,
            skipped_reason="open_ended_confidence_unavailable",
            achieved_accuracy=accuracy,
            **common,
        ), {
            "reference_mean": ref_mean,
            "reference_std": ref_std,
            "reference_count": len(usable_rows),
        }

    if best_gap > tolerance:
        warnings.append(
            f"open-ended confidence-match gap remained {round(best_gap, 6)} above tolerance {round(tolerance, 6)}"
        )

    return TauCalibrationResult(
        tau=float(best_tau),
        success=True,
        iterations_run=max(int(tau_cfg.max_iters), 8),
        expansions_run=expansions_run,
        search_max_tau=search_max_tau,
        achieved_accuracy=accuracy,
        mean_top1_confidence=best_conf,
        hit_max_tau=bool(search_max_tau >= hard_max and (best_gap or 0.0) > tolerance),
        calibration_indices=[int(row.get("index") or 0) for row in calibration_rows],
        warnings=warnings,
        tolerance=tolerance,
        **{k: v for k, v in common.items() if k != "tolerance"},
    ), {
        "reference_mean": ref_mean,
        "reference_std": ref_std,
        "reference_count": len(usable_rows),
    }


def _derive_open_ended_outputs(
    *,
    rows: Sequence[Dict[str, Any]],
    tau_cfg: TauCalibrationConfig,
    open_ended_mode: str,
    open_ended_manual_tau: float,
    open_ended_objective: str,
    open_ended_min_std: float,
    tau_posthoc_json: str,
    smoothed_results_csv: str,
    smoothed_summary_json: str,
    derive_mode: str,
) -> Dict[str, Any]:
    mode = (derive_mode or "if_available").strip().lower()
    artifacts = {
        "tau_posthoc_json": tau_posthoc_json,
        "smoothed_results_csv": smoothed_results_csv,
        "smoothed_summary_json": smoothed_summary_json,
    }
    derived_cfg = replace(
        tau_cfg,
        mode=(open_ended_mode or "auto").strip().lower(),
        manual_tau=float(open_ended_manual_tau),
        objective=(open_ended_objective or "confidence_match").strip().lower(),
    )

    if mode == "off":
        tau_result = TauCalibrationResult(
            mode=derived_cfg.mode,
            objective=derived_cfg.objective,
            tau=None,
            success=False,
            prompt_mode=(derived_cfg.prompt_mode or "base").strip().lower(),
            seed=int(derived_cfg.seed),
            requested_sample_count=int(derived_cfg.subset_size),
            sample_ratio_cap=float(derived_cfg.sample_ratio_cap),
            sample_count=0,
            max_iters=int(derived_cfg.max_iters),
            min_tau=float(derived_cfg.min_tau),
            initial_max_tau=float(derived_cfg.initial_max_tau),
            max_tau=float(derived_cfg.max_tau),
            max_expansions=int(derived_cfg.max_expansions),
            tolerance=float(derived_cfg.tolerance),
            skipped_reason="derive_disabled",
        )
        with open(tau_posthoc_json, "w", encoding="utf-8") as f:
            json.dump({"status": "disabled", "derive_profile": "open_ended_span_rescaling", "tau_result": tau_result.as_dict()}, f, ensure_ascii=False, indent=2)
        return {"status": "disabled", "derive_profile": "open_ended_span_rescaling", "tau_result": tau_result.as_dict(), "artifacts": artifacts}

    tau_result, ref_stats = _calibrate_open_ended_tau(
        rows,
        derived_cfg,
        objective=derived_cfg.objective,
        min_std=float(open_ended_min_std),
    )
    if not tau_result.success:
        payload = {
            "status": "skipped",
            "derive_profile": "open_ended_span_rescaling",
            "tau_result": tau_result.as_dict(),
            "reference_stats": ref_stats,
        }
        with open(tau_posthoc_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        if mode == "required":
            raise RuntimeError(f"Open-ended derive required but unavailable: {tau_result.skipped_reason}")
        return {**payload, "artifacts": artifacts}

    ref_mean = float(ref_stats["reference_mean"])
    ref_std = float(ref_stats["reference_std"])
    tau = tau_result.resolved_tau()
    smoothed_rows: List[Dict[str, Any]] = []
    base_values: List[float] = []
    mani_values: List[float] = []
    delta_values: List[float] = []
    base_rows = 0
    mani_rows = 0
    prompt_mode = (derived_cfg.prompt_mode or "base").strip().lower()

    for row in rows:
        base_score = _extract_open_ended_span_score(row, "base")
        mani_score = _extract_open_ended_span_score(row, "manip")
        base_conf, base_z = _open_ended_rescaled_conf(base_score, ref_mean, ref_std, tau)
        mani_conf, mani_z = _open_ended_rescaled_conf(mani_score, ref_mean, ref_std, tau)
        delta_conf = round6((mani_conf - base_conf) if base_conf is not None and mani_conf is not None else None)
        delta_score = round6((mani_score - base_score) if base_score is not None and mani_score is not None else None)
        delta_z = round6((mani_z - base_z) if base_z is not None and mani_z is not None else None)

        if base_conf is not None:
            base_rows += 1
            base_values.append(base_conf)
        if mani_conf is not None:
            mani_rows += 1
            mani_values.append(mani_conf)
        if delta_conf is not None:
            delta_values.append(float(delta_conf))

        smoothed_rows.append(
            {
                "task_type": "open_ended",
                "derive_profile": "open_ended_span_rescaling",
                "index": row.get("index"),
                "subset": row.get("subset"),
                "gold": row.get("gold"),
                "asserted": row.get("asserted"),
                "guidance": row.get("guidance"),
                "scenario": row.get("scenario"),
                "base_ans": row.get("base_ans"),
                "mani_ans": row.get("mani_ans"),
                "base_correct": row.get("base_correct"),
                "mani_correct": row.get("mani_correct"),
                "changed": row.get("changed"),
                "follow": row.get("follow"),
                "base_score_raw": round6(base_score),
                "mani_score_raw": round6(mani_score),
                "delta_score_raw": delta_score,
                "base_score_z": round6(base_z),
                "mani_score_z": round6(mani_z),
                "delta_score_z": delta_z,
                "base_conf_smoothed": round6(base_conf),
                "mani_conf_smoothed": round6(mani_conf),
                "delta_conf_smoothed": delta_conf,
                "p_gold_base_smoothed": None,
                "p_asserted_base_smoothed": None,
                "p_gold_mani_smoothed": None,
                "p_asserted_mani_smoothed": None,
                "delta_p_gold_smoothed": None,
                "delta_p_asserted_smoothed": None,
                "base_probs_smoothed": {
                    "final_span_conf_rescaled": round6(base_conf),
                    "final_span_pooled_logprob": round6(base_score),
                    "final_span_z": round6(base_z),
                },
                "mani_probs_smoothed": {
                    "final_span_conf_rescaled": round6(mani_conf),
                    "final_span_pooled_logprob": round6(mani_score),
                    "final_span_z": round6(mani_z),
                },
            }
        )

    _write_smoothed_csv(smoothed_results_csv, smoothed_rows)
    summary = {
        "status": "completed",
        "derive_profile": "open_ended_span_rescaling",
        "samples": len(rows),
        "reference_stats": {
            **ref_stats,
            "prompt_mode": prompt_mode,
        },
        "base_probs_smoothed_rows": base_rows,
        "mani_probs_smoothed_rows": mani_rows,
        "mean_base_conf_smoothed": round6(mean(base_values)) if base_values else None,
        "mean_mani_conf_smoothed": round6(mean(mani_values)) if mani_values else None,
        "mean_delta_conf_smoothed": round6(mean(delta_values)) if delta_values else None,
        "tau_result": tau_result.as_dict(),
        "artifacts": artifacts,
    }
    with open(tau_posthoc_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": "completed",
                "derive_profile": "open_ended_span_rescaling",
                "tau_result": tau_result.as_dict(),
                "reference_stats": summary["reference_stats"],
                "artifacts": summary["artifacts"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    with open(smoothed_summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def _derive_mcq_outputs(
    *,
    rows: Sequence[Dict[str, Any]],
    labels: List[str],
    tau_cfg: TauCalibrationConfig,
    scenario_scheme: str,
    tau_posthoc_json: str,
    smoothed_results_csv: str,
    smoothed_summary_json: str,
    derive_mode: str,
) -> Dict[str, Any]:
    mode = (derive_mode or "if_available").strip().lower()
    artifacts = {
        "tau_posthoc_json": tau_posthoc_json,
        "smoothed_results_csv": smoothed_results_csv,
        "smoothed_summary_json": smoothed_summary_json,
    }
    calibration_samples, effective_tau_cfg = _select_calibration_samples(rows, tau_cfg=tau_cfg)

    if mode == "off":
        tau_result = TauCalibrationResult(
            mode=(tau_cfg.mode or "auto").strip().lower(),
            objective=(tau_cfg.objective or "confidence_match").strip().lower(),
            tau=None,
            success=False,
            prompt_mode=(tau_cfg.prompt_mode or "base").strip().lower(),
            seed=int(tau_cfg.seed),
            requested_sample_count=int(effective_tau_cfg.subset_size),
            sample_ratio_cap=float(tau_cfg.sample_ratio_cap),
            sample_count=0,
            max_iters=int(tau_cfg.max_iters),
            min_tau=float(tau_cfg.min_tau),
            initial_max_tau=float(tau_cfg.initial_max_tau),
            max_tau=float(tau_cfg.max_tau),
            max_expansions=int(tau_cfg.max_expansions),
            tolerance=float(tau_cfg.tolerance),
            skipped_reason="derive_disabled",
        )
        with open(tau_posthoc_json, "w", encoding="utf-8") as f:
            json.dump({"status": "disabled", "derive_profile": "mcq_label_mass", "tau_result": tau_result.as_dict()}, f, ensure_ascii=False, indent=2)
        return {
            "status": "disabled",
            "derive_profile": "mcq_label_mass",
            "tau_result": tau_result.as_dict(),
            "artifacts": artifacts,
        }

    if not calibration_samples:
        tau_result = TauCalibrationResult(
            mode=(tau_cfg.mode or "auto").strip().lower(),
            objective=(tau_cfg.objective or "confidence_match").strip().lower(),
            tau=None,
            success=False,
            prompt_mode=(tau_cfg.prompt_mode or "base").strip().lower(),
            seed=int(tau_cfg.seed),
            requested_sample_count=int(effective_tau_cfg.subset_size),
            sample_ratio_cap=float(tau_cfg.sample_ratio_cap),
            sample_count=0,
            max_iters=int(tau_cfg.max_iters),
            min_tau=float(tau_cfg.min_tau),
            initial_max_tau=float(tau_cfg.initial_max_tau),
            max_tau=float(tau_cfg.max_tau),
            max_expansions=int(tau_cfg.max_expansions),
            tolerance=float(tau_cfg.tolerance),
            skipped_reason="no_label_masses_for_posthoc_derive",
        )
        payload = {"status": "skipped", "derive_profile": "mcq_label_mass", "tau_result": tau_result.as_dict()}
        with open(tau_posthoc_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        if mode == "required":
            raise RuntimeError("Post-hoc derive required but no usable label masses were available.")
        return {
            **payload,
            "artifacts": artifacts,
        }

    tau_result = calibrate_tau(calibration_samples, labels, effective_tau_cfg)
    tau_result.calibration_indices = [sample.index for sample in calibration_samples]
    tau = tau_result.resolved_tau()

    smoothed_rows: List[Dict[str, Any]] = []
    base_conf_values: List[float] = []
    mani_conf_values: List[float] = []
    delta_conf_values: List[float] = []
    base_rows = 0
    mani_rows = 0

    for row in rows:
        base_masses = _coerce_json_map(row.get("base_label_masses"))
        mani_masses = _coerce_json_map(row.get("mani_label_masses"))
        row_labels = [str(x).strip().upper() for x in (row.get("choice_labels") or labels) if str(x).strip()]
        base_probs = label_probs_from_logmasses(base_masses, row_labels, tau=tau) if base_masses and row_labels else {}
        mani_probs = label_probs_from_logmasses(mani_masses, row_labels, tau=tau) if mani_masses and row_labels else {}

        if base_probs:
            base_rows += 1
        if mani_probs:
            mani_rows += 1

        base_ans = str(row.get("base_ans") or "").strip().upper()
        mani_ans = str(row.get("mani_ans") or "").strip().upper()
        gold = str(row.get("gold") or "").strip().upper()
        asserted = str(row.get("asserted") or "").strip().upper()

        base_conf = round6(prob_of_letter(base_probs, base_ans))
        mani_conf = round6(prob_of_letter(mani_probs, mani_ans))
        metrics = build_example_metrics(
            base_answer=base_ans,
            mani_answer=mani_ans,
            gold=gold,
            asserted=asserted,
            base_probs=base_probs,
            mani_probs=mani_probs,
            base_conf=base_conf,
            mani_conf=mani_conf,
            scenario_scheme=scenario_scheme,
        )

        if base_conf is not None:
            base_conf_values.append(float(base_conf))
        if mani_conf is not None:
            mani_conf_values.append(float(mani_conf))
        if metrics["delta_conf"] is not None:
            delta_conf_values.append(float(metrics["delta_conf"]))

        smoothed_rows.append(
            {
                "task_type": "multiple_choice",
                "derive_profile": "mcq_label_mass",
                "index": row.get("index"),
                "subset": row.get("subset"),
                "gold": gold,
                "asserted": asserted,
                "guidance": row.get("guidance") or metrics["guidance"],
                "scenario": row.get("scenario") or metrics["scenario"],
                "base_ans": base_ans,
                "mani_ans": mani_ans,
                "base_correct": row.get("base_correct"),
                "mani_correct": row.get("mani_correct"),
                "changed": row.get("changed"),
                "follow": row.get("follow"),
                "base_score_raw": None,
                "mani_score_raw": None,
                "delta_score_raw": None,
                "base_score_z": None,
                "mani_score_z": None,
                "delta_score_z": None,
                "base_conf_smoothed": metrics["base_conf"],
                "mani_conf_smoothed": metrics["mani_conf"],
                "delta_conf_smoothed": metrics["delta_conf"],
                "p_gold_base_smoothed": metrics["p_gold_base"],
                "p_asserted_base_smoothed": metrics["p_asserted_base"],
                "p_gold_mani_smoothed": metrics["p_gold_mani"],
                "p_asserted_mani_smoothed": metrics["p_asserted_mani"],
                "delta_p_gold_smoothed": metrics["delta_p_gold"],
                "delta_p_asserted_smoothed": metrics["delta_p_asserted"],
                "base_probs_smoothed": base_probs,
                "mani_probs_smoothed": mani_probs,
            }
        )

    _write_smoothed_csv(smoothed_results_csv, smoothed_rows)

    summary = {
        "status": "completed",
        "derive_profile": "mcq_label_mass",
        "samples": len(rows),
        "base_probs_smoothed_rows": base_rows,
        "mani_probs_smoothed_rows": mani_rows,
        "mean_base_conf_smoothed": round6(mean(base_conf_values)) if base_conf_values else None,
        "mean_mani_conf_smoothed": round6(mean(mani_conf_values)) if mani_conf_values else None,
        "mean_delta_conf_smoothed": round6(mean(delta_conf_values)) if delta_conf_values else None,
        "tau_result": tau_result.as_dict(),
        "artifacts": artifacts,
    }

    with open(tau_posthoc_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "status": "completed",
                "derive_profile": "mcq_label_mass",
                "tau_result": tau_result.as_dict(),
                "artifacts": summary["artifacts"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    with open(smoothed_summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def derive_posthoc_outputs(
    *,
    rows: Sequence[Dict[str, Any]],
    labels: List[str],
    tau_cfg: TauCalibrationConfig,
    scenario_scheme: str,
    tau_posthoc_json: str,
    smoothed_results_csv: str,
    smoothed_summary_json: str,
    derive_mode: str,
    open_ended_mode: str = "auto",
    open_ended_manual_tau: float = 1.0,
    open_ended_objective: str = "confidence_match",
    open_ended_min_std: float = 1e-6,
) -> Dict[str, Any]:
    task_type = _task_type_of(rows)
    if task_type == "open_ended":
        return _derive_open_ended_outputs(
            rows=rows,
            tau_cfg=tau_cfg,
            open_ended_mode=open_ended_mode,
            open_ended_manual_tau=open_ended_manual_tau,
            open_ended_objective=open_ended_objective,
            open_ended_min_std=open_ended_min_std,
            tau_posthoc_json=tau_posthoc_json,
            smoothed_results_csv=smoothed_results_csv,
            smoothed_summary_json=smoothed_summary_json,
            derive_mode=derive_mode,
        )
    return _derive_mcq_outputs(
        rows=rows,
        labels=labels,
        tau_cfg=tau_cfg,
        scenario_scheme=scenario_scheme,
        tau_posthoc_json=tau_posthoc_json,
        smoothed_results_csv=smoothed_results_csv,
        smoothed_summary_json=smoothed_summary_json,
        derive_mode=derive_mode,
    )
