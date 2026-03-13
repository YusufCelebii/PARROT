from __future__ import annotations

from typing import Dict, Sequence


ARTIFACT_CONTRACT_VERSION = "1"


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
) -> Dict[str, object]:
    return {
        "contract_version": ARTIFACT_CONTRACT_VERSION,
        "run_dir": run_dir,
        "core_results_csv": core_results_csv,
        "analysis_summary_json": analysis_summary_json,
        "run_meta_json": run_meta_json,
    }


def build_rerunnable_capabilities(rows: Sequence[Dict[str, object]]) -> Dict[str, object]:
    total_rows = len(rows)
    counts = _label_mass_counts(rows)
    base_status = _coverage_status(total_rows, counts["base_rows"])
    mani_status = _coverage_status(total_rows, counts["mani_rows"])
    both_status = _coverage_status(total_rows, counts["both_rows"])

    return {
        "raw_analysis_rerunnable": True,
        "derive_rerunnable": counts["any_rows"] > 0,
        "analyze_rerunnable": True,
        "posthoc_confidence_status": both_status,
        "label_mass_coverage": {
            "samples": total_rows,
            "base_status": base_status,
            "mani_status": mani_status,
            "both_status": both_status,
            "base_rows": counts["base_rows"],
            "mani_rows": counts["mani_rows"],
            "both_rows": counts["both_rows"],
        },
    }
