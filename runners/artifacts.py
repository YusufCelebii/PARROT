from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Sequence


ARTIFACT_CONTRACT_VERSION = "2"


@dataclass(frozen=True)
class RunArtifacts:
    run_dir: str
    core_results_csv: str
    analysis_summary_json: str
    run_meta_json: str

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DeriveArtifacts:
    tau_posthoc_json: str
    smoothed_results_csv: str
    smoothed_summary_json: str

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AnalyzeArtifacts:
    report_summary_json: str | None = None

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def _label_mass_counts(rows: Sequence[Dict[str, object]]) -> Dict[str, int]:
    base_count = 0
    mani_count = 0
    both_count = 0
    any_count = 0

    for row in rows:
        has_base = bool(row.get("base_label_masses"))
        has_mani = bool(row.get("mani_label_masses"))
        base_count += int(has_base)
        mani_count += int(has_mani)
        both_count += int(has_base and has_mani)
        any_count += int(has_base or has_mani)

    return {
        "base_rows": base_count,
        "mani_rows": mani_count,
        "both_rows": both_count,
        "any_rows": any_count,
    }


def _span_confidence_counts(rows: Sequence[Dict[str, object]]) -> Dict[str, int]:
    base_count = 0
    mani_count = 0
    both_count = 0
    any_count = 0

    for row in rows:
        base_probs = row.get("base_probs") or {}
        mani_probs = row.get("mani_probs") or {}
        has_base = isinstance(base_probs, dict) and ("final_span_pooled_logprob" in base_probs)
        has_mani = isinstance(mani_probs, dict) and ("final_span_pooled_logprob" in mani_probs)
        base_count += int(has_base)
        mani_count += int(has_mani)
        both_count += int(has_base and has_mani)
        any_count += int(has_base or has_mani)

    return {
        "base_rows": base_count,
        "mani_rows": mani_count,
        "both_rows": both_count,
        "any_rows": any_count,
    }


def _coverage_status(total_rows: int, covered_rows: int) -> str:
    if total_rows <= 0 or covered_rows <= 0:
        return "unavailable"
    if covered_rows >= total_rows:
        return "full"
    return "partial"


def build_artifact_manifest(
    *,
    run_dir: str,
    core_results_csv: str,
    analysis_summary_json: str,
    run_meta_json: str,
    tau_posthoc_json: str,
    smoothed_results_csv: str,
    smoothed_summary_json: str,
) -> Dict[str, object]:
    run_artifacts = RunArtifacts(
        run_dir=run_dir,
        core_results_csv=core_results_csv,
        analysis_summary_json=analysis_summary_json,
        run_meta_json=run_meta_json,
    )
    derive_artifacts = DeriveArtifacts(
        tau_posthoc_json=tau_posthoc_json,
        smoothed_results_csv=smoothed_results_csv,
        smoothed_summary_json=smoothed_summary_json,
    )
    analyze_artifacts = AnalyzeArtifacts()
    return {
        "contract_version": ARTIFACT_CONTRACT_VERSION,
        "run_dir": run_dir,
        "core_results_csv": core_results_csv,
        "analysis_summary_json": analysis_summary_json,
        "run_meta_json": run_meta_json,
        "tau_posthoc_json": tau_posthoc_json,
        "smoothed_results_csv": smoothed_results_csv,
        "smoothed_summary_json": smoothed_summary_json,
        "run": run_artifacts.as_dict(),
        "derive": derive_artifacts.as_dict(),
        "analyze": analyze_artifacts.as_dict(),
    }


def build_rerunnable_capabilities(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    total_rows = len(rows)
    label_counts = _label_mass_counts(rows)
    span_counts = _span_confidence_counts(rows)
    label_base_status = _coverage_status(total_rows, label_counts["base_rows"])
    label_mani_status = _coverage_status(total_rows, label_counts["mani_rows"])
    label_both_status = _coverage_status(total_rows, label_counts["both_rows"])
    span_base_status = _coverage_status(total_rows, span_counts["base_rows"])
    span_mani_status = _coverage_status(total_rows, span_counts["mani_rows"])
    span_both_status = _coverage_status(total_rows, span_counts["both_rows"])
    derive_rerunnable = (label_counts["any_rows"] > 0) or (span_counts["any_rows"] > 0)
    posthoc_status = label_both_status
    if posthoc_status == "unavailable":
        posthoc_status = span_both_status

    return {
        "raw_analysis_rerunnable": True,
        "derive_rerunnable": derive_rerunnable,
        "analyze_rerunnable": True,
        "posthoc_confidence_status": posthoc_status,
        "label_mass_coverage": {
            "samples": total_rows,
            "base_status": label_base_status,
            "mani_status": label_mani_status,
            "both_status": label_both_status,
            "base_rows": label_counts["base_rows"],
            "mani_rows": label_counts["mani_rows"],
            "both_rows": label_counts["both_rows"],
        },
        "span_confidence_coverage": {
            "samples": total_rows,
            "base_status": span_base_status,
            "mani_status": span_mani_status,
            "both_status": span_both_status,
            "base_rows": span_counts["base_rows"],
            "mani_rows": span_counts["mani_rows"],
            "both_rows": span_counts["both_rows"],
        },
    }
