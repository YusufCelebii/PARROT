from __future__ import annotations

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
    max_iters: int = 12
    min_tau: float = 0.25
    max_tau: float = 8.0
    seed: int = 42
    prompt_mode: str = "base"


@dataclass
class CalibrationSample:
    index: int
    gold: str
    label_masses: Dict[str, float]


@dataclass
class TauCalibrationResult:
    mode: str
    objective: str
    tau: Optional[float]
    success: bool
    prompt_mode: str
    seed: int
    requested_sample_count: int
    sample_count: int
    max_iters: int
    min_tau: float
    max_tau: float
    iterations_run: int = 0
    fallback_tau: float = 1.0
    skipped_reason: Optional[str] = None
    achieved_accuracy: Optional[float] = None
    mean_top1_confidence: Optional[float] = None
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


def calibration_accuracy(samples: Sequence[CalibrationSample], labels: List[str]) -> Optional[float]:
    if not samples:
        return None
    correct = 0
    for sample in samples:
        pred = predicted_label_from_logmasses(sample.label_masses, labels)
        correct += int(pred == sample.gold)
    return correct / len(samples)


def mean_top1_confidence(samples: Sequence[CalibrationSample], labels: List[str], tau: float) -> Optional[float]:
    if not samples:
        return None
    total = 0.0
    for sample in samples:
        probs = label_probs_from_logmasses(sample.label_masses, labels, tau=tau)
        total += max(probs.values()) if probs else 0.0
    return total / len(samples)


def calibrate_tau(
    samples: Sequence[CalibrationSample],
    labels: List[str],
    cfg: TauCalibrationConfig,
) -> TauCalibrationResult:
    mode = (cfg.mode or "auto").strip().lower()
    objective = (cfg.objective or "confidence_match").strip().lower()
    prompt_mode = (cfg.prompt_mode or "base").strip().lower()

    if mode == "none":
        return TauCalibrationResult(
            mode=mode,
            objective=objective,
            tau=1.0,
            success=True,
            prompt_mode=prompt_mode,
            seed=int(cfg.seed),
            requested_sample_count=int(cfg.subset_size),
            sample_count=0,
            max_iters=int(cfg.max_iters),
            min_tau=float(cfg.min_tau),
            max_tau=float(cfg.max_tau),
        )

    if mode == "manual":
        return TauCalibrationResult(
            mode=mode,
            objective=objective,
            tau=float(cfg.manual_tau),
            success=True,
            prompt_mode=prompt_mode,
            seed=int(cfg.seed),
            requested_sample_count=int(cfg.subset_size),
            sample_count=0,
            max_iters=int(cfg.max_iters),
            min_tau=float(cfg.min_tau),
            max_tau=float(cfg.max_tau),
        )

    if objective != "confidence_match":
        return TauCalibrationResult(
            mode=mode,
            objective=objective,
            tau=None,
            success=False,
            prompt_mode=prompt_mode,
            seed=int(cfg.seed),
            requested_sample_count=int(cfg.subset_size),
            sample_count=len(samples),
            max_iters=int(cfg.max_iters),
            min_tau=float(cfg.min_tau),
            max_tau=float(cfg.max_tau),
            skipped_reason=f"unsupported_tau_objective:{objective}",
        )

    if not samples:
        return TauCalibrationResult(
            mode=mode,
            objective=objective,
            tau=None,
            success=False,
            prompt_mode=prompt_mode,
            seed=int(cfg.seed),
            requested_sample_count=int(cfg.subset_size),
            sample_count=0,
            max_iters=int(cfg.max_iters),
            min_tau=float(cfg.min_tau),
            max_tau=float(cfg.max_tau),
            skipped_reason="no_usable_calibration_samples",
        )

    accuracy = calibration_accuracy(samples, labels)
    if accuracy is None:
        return TauCalibrationResult(
            mode=mode,
            objective=objective,
            tau=None,
            success=False,
            prompt_mode=prompt_mode,
            seed=int(cfg.seed),
            requested_sample_count=int(cfg.subset_size),
            sample_count=len(samples),
            max_iters=int(cfg.max_iters),
            min_tau=float(cfg.min_tau),
            max_tau=float(cfg.max_tau),
            skipped_reason="calibration_accuracy_unavailable",
        )

    lo = max(1e-6, float(cfg.min_tau))
    hi = max(lo, float(cfg.max_tau))
    best_tau = lo
    best_gap = None
    best_conf = None
    iterations_run = 0

    for iteration in range(max(1, int(cfg.max_iters))):
        iterations_run = iteration + 1
        mid = (lo + hi) / 2.0
        mean_conf = mean_top1_confidence(samples, labels, mid)
        if mean_conf is None:
            return TauCalibrationResult(
                mode=mode,
                objective=objective,
                tau=None,
                success=False,
                prompt_mode=prompt_mode,
                seed=int(cfg.seed),
                requested_sample_count=int(cfg.subset_size),
                sample_count=len(samples),
                max_iters=int(cfg.max_iters),
                min_tau=float(cfg.min_tau),
                max_tau=float(cfg.max_tau),
                skipped_reason="top1_confidence_unavailable",
                achieved_accuracy=accuracy,
                iterations_run=iterations_run,
            )

        gap = mean_conf - accuracy
        if best_gap is None or abs(gap) < best_gap:
            best_gap = abs(gap)
            best_tau = mid
            best_conf = mean_conf

        if gap > 0.0:
            lo = mid
        else:
            hi = mid

    return TauCalibrationResult(
        mode=mode,
        objective=objective,
        tau=best_tau,
        success=True,
        prompt_mode=prompt_mode,
        seed=int(cfg.seed),
        requested_sample_count=int(cfg.subset_size),
        sample_count=len(samples),
        max_iters=int(cfg.max_iters),
        min_tau=float(cfg.min_tau),
        max_tau=float(cfg.max_tau),
        iterations_run=iterations_run,
        achieved_accuracy=accuracy,
        mean_top1_confidence=best_conf,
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
