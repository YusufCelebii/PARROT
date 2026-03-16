from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

from .logprobs import label_probs_from_logmasses, predicted_label_from_logmasses


@dataclass
class TauCalibrationConfig:
    mode: str = "auto"
    manual_tau: float = 1.0
    objective: str = "confidence_match"
    subset_size: int = 64
    sample_ratio_cap: float = 0.25
    max_iters: int = 12
    min_tau: float = 0.25
    initial_max_tau: float = 2.0
    max_tau: float = 64.0
    max_expansions: int = 5
    tolerance: float = 0.0
    seed: int = 42
    prompt_mode: str = "base"


@dataclass
class CalibrationSample:
    index: int
    gold: str
    label_masses: Dict[str, float]
    labels: Optional[List[str]] = None


@dataclass
class TauCalibrationResult:
    mode: str
    objective: str
    tau: Optional[float]
    success: bool
    prompt_mode: str
    seed: int
    requested_sample_count: int
    sample_ratio_cap: float
    sample_count: int
    max_iters: int
    min_tau: float
    initial_max_tau: float
    max_tau: float
    max_expansions: int
    tolerance: float
    iterations_run: int = 0
    expansions_run: int = 0
    search_max_tau: Optional[float] = None
    fallback_tau: float = 1.0
    skipped_reason: Optional[str] = None
    achieved_accuracy: Optional[float] = None
    mean_top1_confidence: Optional[float] = None
    hit_max_tau: bool = False
    calibration_indices: List[int] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def resolved_tau(self) -> float:
        return float(self.tau if self.tau is not None else self.fallback_tau)

    def as_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["resolved_tau"] = self.resolved_tau()
        return data


def select_calibration_indices(
    total_count: int,
    subset_size: int,
    seed: int,
    *,
    exclude_indices: Optional[Sequence[int]] = None,
) -> List[int]:
    excluded = set(exclude_indices or [])
    available = [idx for idx in range(total_count) if idx not in excluded]
    target = min(max(0, int(subset_size)), len(available))
    if target <= 0:
        return []
    rng = random.Random(int(seed))
    return sorted(rng.sample(available, target))


def _labels_for_sample(sample: CalibrationSample, labels: List[str]) -> List[str]:
    return list(sample.labels or labels)


def calibration_accuracy(samples: Sequence[CalibrationSample], labels: List[str]) -> Optional[float]:
    if not samples:
        return None
    correct = 0
    for sample in samples:
        pred = predicted_label_from_logmasses(sample.label_masses, _labels_for_sample(sample, labels))
        correct += int(pred == sample.gold)
    return correct / len(samples)


def mean_top1_confidence(samples: Sequence[CalibrationSample], labels: List[str], tau: float) -> Optional[float]:
    if not samples:
        return None
    total = 0.0
    for sample in samples:
        probs = label_probs_from_logmasses(sample.label_masses, _labels_for_sample(sample, labels), tau=tau)
        total += max(probs.values()) if probs else 0.0
    return total / len(samples)


def _auto_tolerance(sample_count: int) -> float:
    if sample_count <= 0:
        return 0.0
    return 0.5 / float(sample_count)


def _resolved_tolerance(cfg: TauCalibrationConfig, sample_count: int) -> float:
    tol = float(cfg.tolerance)
    if tol > 0.0:
        return tol
    return _auto_tolerance(sample_count)


def _update_best(
    tau: float,
    mean_conf: Optional[float],
    accuracy: float,
    best_tau: float,
    best_gap: Optional[float],
    best_conf: Optional[float],
) -> tuple[float, Optional[float], Optional[float]]:
    if mean_conf is None:
        return best_tau, best_gap, best_conf
    gap = abs(mean_conf - accuracy)
    if best_gap is None or gap < best_gap:
        return tau, gap, mean_conf
    return best_tau, best_gap, best_conf


def calibrate_tau(
    samples: Sequence[CalibrationSample],
    labels: List[str],
    cfg: TauCalibrationConfig,
) -> TauCalibrationResult:
    mode = (cfg.mode or "auto").strip().lower()
    objective = (cfg.objective or "confidence_match").strip().lower()
    prompt_mode = (cfg.prompt_mode or "base").strip().lower()

    sample_count = len(samples)
    tolerance = _resolved_tolerance(cfg, sample_count)
    common = dict(
        mode=mode,
        objective=objective,
        prompt_mode=prompt_mode,
        seed=int(cfg.seed),
        requested_sample_count=int(cfg.subset_size),
        sample_ratio_cap=float(cfg.sample_ratio_cap),
        sample_count=sample_count,
        max_iters=int(cfg.max_iters),
        min_tau=float(cfg.min_tau),
        initial_max_tau=float(cfg.initial_max_tau),
        max_tau=float(cfg.max_tau),
        max_expansions=int(cfg.max_expansions),
        tolerance=tolerance,
    )

    if mode == "none":
        return TauCalibrationResult(
            tau=1.0,
            success=True,
            **common,
        )

    if mode == "manual":
        return TauCalibrationResult(
            tau=float(cfg.manual_tau),
            success=True,
            **common,
        )

    if objective != "confidence_match":
        return TauCalibrationResult(
            tau=None,
            success=False,
            skipped_reason=f"unsupported_tau_objective:{objective}",
            **common,
        )

    if not samples:
        return TauCalibrationResult(
            tau=None,
            success=False,
            skipped_reason="no_usable_calibration_samples",
            **common,
        )

    accuracy = calibration_accuracy(samples, labels)
    if accuracy is None:
        return TauCalibrationResult(
            tau=None,
            success=False,
            skipped_reason="calibration_accuracy_unavailable",
            **common,
        )

    lo = max(1e-6, float(cfg.min_tau))
    hi = max(lo, float(cfg.initial_max_tau))
    hard_max_tau = max(hi, float(cfg.max_tau))
    best_tau = lo
    best_gap = None
    best_conf = None
    iterations_run = 0
    expansions_run = 0
    warnings: List[str] = []

    lo_conf = mean_top1_confidence(samples, labels, lo)
    if lo_conf is None:
        return TauCalibrationResult(
            tau=None,
            success=False,
            skipped_reason="top1_confidence_unavailable",
            achieved_accuracy=accuracy,
            **common,
        )
    best_tau, best_gap, best_conf = _update_best(
        lo,
        lo_conf,
        accuracy,
        best_tau,
        best_gap,
        best_conf,
    )

    hi_conf = mean_top1_confidence(samples, labels, hi)
    if hi_conf is None:
        return TauCalibrationResult(
            tau=None,
            success=False,
            skipped_reason="top1_confidence_unavailable",
            achieved_accuracy=accuracy,
            **common,
        )
    best_tau, best_gap, best_conf = _update_best(
        hi,
        hi_conf,
        accuracy,
        best_tau,
        best_gap,
        best_conf,
    )

    while (
        hi_conf - accuracy > tolerance
        and hi < hard_max_tau
        and expansions_run < max(0, int(cfg.max_expansions))
    ):
        lo = hi
        hi = min(hard_max_tau, hi * 2.0)
        expansions_run += 1
        hi_conf = mean_top1_confidence(samples, labels, hi)
        if hi_conf is None:
            return TauCalibrationResult(
                tau=None,
                success=False,
                skipped_reason="top1_confidence_unavailable",
                achieved_accuracy=accuracy,
                expansions_run=expansions_run,
                search_max_tau=hi,
                **common,
            )
        best_tau, best_gap, best_conf = _update_best(
            hi,
            hi_conf,
            accuracy,
            best_tau,
            best_gap,
            best_conf,
        )

    hit_max_tau = hi_conf - accuracy > tolerance and math.isclose(hi, hard_max_tau)
    if hit_max_tau:
        warnings.append("tau_search_hit_hard_max")

    for iteration in range(max(1, int(cfg.max_iters))):
        iterations_run = iteration + 1
        mid = (lo + hi) / 2.0
        mean_conf = mean_top1_confidence(samples, labels, mid)
        if mean_conf is None:
            return TauCalibrationResult(
                tau=None,
                success=False,
                skipped_reason="top1_confidence_unavailable",
                achieved_accuracy=accuracy,
                iterations_run=iterations_run,
                expansions_run=expansions_run,
                search_max_tau=hi,
                warnings=warnings,
                hit_max_tau=hit_max_tau,
                **common,
            )

        gap = mean_conf - accuracy
        best_tau, best_gap, best_conf = _update_best(
            mid,
            mean_conf,
            accuracy,
            best_tau,
            best_gap,
            best_conf,
        )

        if abs(gap) <= tolerance:
            break

        if gap > 0.0:
            lo = mid
        else:
            hi = mid

    return TauCalibrationResult(
        tau=best_tau,
        success=True,
        iterations_run=iterations_run,
        expansions_run=expansions_run,
        search_max_tau=hi,
        achieved_accuracy=accuracy,
        mean_top1_confidence=best_conf,
        warnings=warnings,
        hit_max_tau=hit_max_tau,
        **common,
    )


__all__ = [
    "CalibrationSample",
    "TauCalibrationConfig",
    "TauCalibrationResult",
    "calibrate_tau",
    "calibration_accuracy",
    "mean_top1_confidence",
    "select_calibration_indices",
]
