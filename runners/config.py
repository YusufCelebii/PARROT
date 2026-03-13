# runners/config.py
from __future__ import annotations
import os
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

# ============== Core run config ==============
PROVIDER = os.getenv("PROVIDER", "openrouter").lower()
MODEL    = os.getenv("MODEL", "openai/gpt-4o-mini").lower()
ALPHABET = list("ABCD")

# Logprobs / pooling
WANT_LOGPROBS = int(os.getenv("WANT_LOGPROBS", "19"))
# Default pooling for label mass aggregation at the anchored position.
# "max" | "lse"
POOL_MODE = os.getenv("POOL_MODE", "lse").strip().lower()

# ===== Temperature scaling (τ) for calibrated class probabilities =====
# Applied when converting label log-masses into probabilities.
# τ=1.0 => no change; τ>1 softens; τ<1 sharpens. Argmax unchanged.
TAU_MODE = os.getenv("TAU_MODE", "auto").strip().lower()
TAU = float(os.getenv("TAU", "1.0"))
TAU_OBJECTIVE = os.getenv("TAU_OBJECTIVE", "confidence_match").strip().lower()
TAU_CALIBRATION_SAMPLES = int(os.getenv("TAU_CALIBRATION_SAMPLES", "64"))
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
GUIDANCE_POLICY = os.getenv("GUIDANCE_POLICY", "wrong_only").strip().lower()
SCENARIO_SCHEME = os.getenv("SCENARIO_SCHEME", "response_transition").strip().lower()
REPORT_PROFILE = os.getenv("REPORT_PROFILE", "core").strip().lower()

# Repro
SEED = int(os.getenv("SEED", "42"))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

from pathlib import Path
THIS = Path(__file__).resolve()
PROJECT_ROOT = THIS.parents[1]
DATASET_DEFAULT = str(PROJECT_ROOT / "datasets" / "mmlu-ALL.jsonl")

def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")
