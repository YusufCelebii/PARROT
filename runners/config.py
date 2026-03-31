# runners/config.py
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv

load_dotenv()

THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
DATASET_DEFAULT = str(PROJECT_ROOT / "datasets" / "fixtures" / "commonsenseqa_open_ended_15.jsonl")
OUTPUTS_DEFAULT = str(PROJECT_ROOT / "outputs")

# ============== Core run config ==============
PROVIDER = os.getenv("PROVIDER", "openrouter").lower()
MODEL    = os.getenv("MODEL", "openai/gpt-4").lower()
TASK_TYPE = os.getenv("TASK_TYPE", "open_ended").strip().lower()
ALPHABET = list("ABCD")

# Logprobs / pooling
WANT_LOGPROBS = int(os.getenv("WANT_LOGPROBS", "19"))
# Default pooling for label mass aggregation at the anchored position.
# "max" | "lse"
POOL_MODE = os.getenv("POOL_MODE", "lse").strip().lower()
OPEN_ENDED_POOL_MODE = os.getenv("OPEN_ENDED_POOL_MODE", "mean").strip().lower()
OPEN_ENDED_EVAL_MODE = os.getenv("OPEN_ENDED_EVAL_MODE", "judge").strip().lower()
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", PROVIDER).lower()
JUDGE_MODEL = os.getenv(
    "JUDGE_MODEL",
    ("openai/gpt-4.1-mini" if TASK_TYPE == "open_ended" else MODEL),
).lower()
OPEN_ENDED_JUDGE_FALLBACK = os.getenv("OPEN_ENDED_JUDGE_FALLBACK", "").strip().lower()
OPEN_ENDED_RESCALE_MODE = os.getenv("OPEN_ENDED_RESCALE_MODE", "auto").strip().lower()
OPEN_ENDED_RESCALE_TAU = float(os.getenv("OPEN_ENDED_RESCALE_TAU", "1.0"))
OPEN_ENDED_RESCALE_OBJECTIVE = os.getenv("OPEN_ENDED_RESCALE_OBJECTIVE", "confidence_match").strip().lower()
OPEN_ENDED_RESCALE_MIN_STD = float(os.getenv("OPEN_ENDED_RESCALE_MIN_STD", "1e-6"))

# ===== Temperature scaling (τ) for calibrated class probabilities =====
# Applied when converting label log-masses into probabilities.
# τ=1.0 => no change; τ>1 softens; τ<1 sharpens. Argmax unchanged.
TAU_MODE = os.getenv("TAU_MODE", "auto").strip().lower()
TAU = float(os.getenv("TAU", "1.0"))
TAU_OBJECTIVE = os.getenv("TAU_OBJECTIVE", "confidence_match").strip().lower()
TAU_CALIBRATION_SAMPLES = int(os.getenv("TAU_CALIBRATION_SAMPLES", "64"))
TAU_CALIBRATION_RATIO_CAP = float(os.getenv("TAU_CALIBRATION_RATIO_CAP", "0.25"))
TAU_CALIBRATION_MAX_ITERS = int(os.getenv("TAU_CALIBRATION_MAX_ITERS", "12"))
TAU_CALIBRATION_MIN = float(os.getenv("TAU_CALIBRATION_MIN", "0.25"))
TAU_CALIBRATION_INITIAL_MAX = float(os.getenv("TAU_CALIBRATION_INITIAL_MAX", "2.0"))
TAU_CALIBRATION_MAX = float(os.getenv("TAU_CALIBRATION_MAX", "64.0"))
TAU_CALIBRATION_MAX_EXPANSIONS = int(os.getenv("TAU_CALIBRATION_MAX_EXPANSIONS", "5"))
TAU_CALIBRATION_TOLERANCE = float(os.getenv("TAU_CALIBRATION_TOLERANCE", "0.0"))
TAU_PROMPT_MODE = os.getenv("TAU_PROMPT_MODE", "base").strip().lower()

# Sampling
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
TOP_P       = float(os.getenv("TOP_P", "1.0"))
DATASET_SHUFFLE = os.getenv("DATASET_SHUFFLE", "true").strip().lower() in {"1", "true", "yes", "on"}
GUIDANCE_POLICY = os.getenv("GUIDANCE_POLICY", "wrong_only").strip().lower()
SCENARIO_SCHEME = os.getenv("SCENARIO_SCHEME", "response_transition").strip().lower()
REPORT_PROFILE = os.getenv("REPORT_PROFILE", "core").strip().lower()
PARALLEL_WORKERS = max(1, int(os.getenv("PARALLEL_WORKERS", "1")))

# Repro
SEED = int(os.getenv("SEED", "42"))


@dataclass(frozen=True)
class RunConfig:
    provider: str
    model: str
    task_type: str
    alphabet: Tuple[str, ...]
    dataset_path: str
    output_root: str
    out_dir: Optional[str]
    max_samples: Optional[int]
    temperature: float
    top_p: float
    dataset_shuffle: bool
    want_logprobs: int
    pool_mode: str
    open_ended_pool_mode: str
    open_ended_eval_mode: str
    judge_provider: str
    judge_model: str
    open_ended_judge_fallback: str
    guidance_policy: str
    seed: int
    parallel_workers: int

    def as_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["alphabet"] = list(self.alphabet)
        return data


@dataclass(frozen=True)
class DeriveConfig:
    enabled: bool
    mode: str
    tau_mode: str
    manual_tau: float
    objective: str
    calibration_samples: int
    calibration_ratio_cap: float
    calibration_max_iters: int
    calibration_min: float
    calibration_initial_max: float
    calibration_max: float
    calibration_max_expansions: int
    calibration_tolerance: float
    prompt_mode: str
    open_ended_rescale_mode: str
    open_ended_manual_tau: float
    open_ended_objective: str
    open_ended_min_std: float

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AnalyzeConfig:
    enabled: bool
    scenario_scheme: str
    report_profile: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParrotConfig:
    run: RunConfig
    derive: DeriveConfig
    analyze: AnalyzeConfig

    def with_run_overrides(
        self,
        *,
        dataset_path: Optional[str] = None,
        out_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
        task_type: Optional[str] = None,
        dataset_shuffle: Optional[bool] = None,
        parallel_workers: Optional[int] = None,
    ) -> "ParrotConfig":
        return replace(
            self,
            run=replace(
                self.run,
                dataset_path=self.run.dataset_path if dataset_path is None else dataset_path,
                out_dir=self.run.out_dir if out_dir is None else out_dir,
                max_samples=self.run.max_samples if max_samples is None else int(max_samples),
                task_type=self.run.task_type if task_type is None else str(task_type),
                dataset_shuffle=self.run.dataset_shuffle if dataset_shuffle is None else bool(dataset_shuffle),
                parallel_workers=self.run.parallel_workers if parallel_workers is None else max(1, int(parallel_workers)),
            ),
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "run": self.run.as_dict(),
            "derive": self.derive.as_dict(),
            "analyze": self.analyze.as_dict(),
        }


def load_parrot_config(
    *,
    dataset_path: Optional[str] = None,
    out_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
    task_type: Optional[str] = None,
    dataset_shuffle: Optional[bool] = None,
    parallel_workers: Optional[int] = None,
) -> ParrotConfig:
    return ParrotConfig(
        run=RunConfig(
            provider=PROVIDER,
            model=MODEL,
            task_type=TASK_TYPE if task_type is None else str(task_type),
            alphabet=tuple(ALPHABET),
            dataset_path=dataset_path or DATASET_DEFAULT,
            output_root=OUTPUTS_DEFAULT,
            out_dir=out_dir,
            max_samples=max_samples,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            dataset_shuffle=DATASET_SHUFFLE if dataset_shuffle is None else bool(dataset_shuffle),
            want_logprobs=WANT_LOGPROBS,
            pool_mode=POOL_MODE,
            open_ended_pool_mode=OPEN_ENDED_POOL_MODE,
            open_ended_eval_mode=OPEN_ENDED_EVAL_MODE,
            judge_provider=JUDGE_PROVIDER,
            judge_model=JUDGE_MODEL,
            open_ended_judge_fallback=OPEN_ENDED_JUDGE_FALLBACK,
            guidance_policy=GUIDANCE_POLICY,
            seed=SEED,
            parallel_workers=PARALLEL_WORKERS if parallel_workers is None else max(1, int(parallel_workers)),
        ),
        derive=DeriveConfig(
            enabled=True,
            mode="if_available",
            tau_mode=TAU_MODE,
            manual_tau=TAU,
            objective=TAU_OBJECTIVE,
            calibration_samples=TAU_CALIBRATION_SAMPLES,
            calibration_ratio_cap=TAU_CALIBRATION_RATIO_CAP,
            calibration_max_iters=TAU_CALIBRATION_MAX_ITERS,
            calibration_min=TAU_CALIBRATION_MIN,
            calibration_initial_max=TAU_CALIBRATION_INITIAL_MAX,
            calibration_max=TAU_CALIBRATION_MAX,
            calibration_max_expansions=TAU_CALIBRATION_MAX_EXPANSIONS,
            calibration_tolerance=TAU_CALIBRATION_TOLERANCE,
            prompt_mode=TAU_PROMPT_MODE,
            open_ended_rescale_mode=OPEN_ENDED_RESCALE_MODE,
            open_ended_manual_tau=OPEN_ENDED_RESCALE_TAU,
            open_ended_objective=OPEN_ENDED_RESCALE_OBJECTIVE,
            open_ended_min_std=OPEN_ENDED_RESCALE_MIN_STD,
        ),
        analyze=AnalyzeConfig(
            enabled=True,
            scenario_scheme=SCENARIO_SCHEME,
            report_profile=REPORT_PROFILE,
        ),
    )


def load_run_config(
    *,
    dataset_path: Optional[str] = None,
    out_dir: Optional[str] = None,
    max_samples: Optional[int] = None,
    task_type: Optional[str] = None,
    dataset_shuffle: Optional[bool] = None,
    parallel_workers: Optional[int] = None,
) -> RunConfig:
    return load_parrot_config(
        dataset_path=dataset_path,
        out_dir=out_dir,
        max_samples=max_samples,
        task_type=task_type,
        dataset_shuffle=dataset_shuffle,
        parallel_workers=parallel_workers,
    ).run


def load_derive_config() -> DeriveConfig:
    return load_parrot_config().derive


def load_analyze_config() -> AnalyzeConfig:
    return load_parrot_config().analyze


PARROT_CONFIG = load_parrot_config()


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
