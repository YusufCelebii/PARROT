from __future__ import annotations

import csv
import json
import math
from dataclasses import replace
from statistics import mean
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
    "index", "subset", "gold", "asserted",
    "guidance", "scenario",
    "base_ans", "mani_ans",
    "base_correct", "mani_correct",
    "changed", "follow",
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
            json.dump({"status": "disabled", "tau_result": tau_result.as_dict()}, f, ensure_ascii=False, indent=2)
        return {
            "status": "disabled",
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
        payload = {"status": "skipped", "tau_result": tau_result.as_dict()}
        with open(tau_posthoc_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        if mode == "required":
            raise RuntimeError("Post-hoc derive required but no usable label masses were available.")
        return {
            "status": "skipped",
            "tau_result": tau_result.as_dict(),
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
