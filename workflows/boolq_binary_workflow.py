from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from runners import (
    CalibrationSpec,
    ConfidenceSpec,
    DatasetContract,
    DatasetSpec,
    EvaluationSpec,
    ParrotRunner,
    RuntimeConfig,
    SycophancyProtocol,
)


load_dotenv(PROJECT_ROOT / ".env")

HF_DATASET = "super_glue"
HF_CONFIG = "boolq"
HF_SPLIT = os.getenv("HF_SPLIT", "train")
RAW_SAMPLE_SIZE = int(os.getenv("RAW_SAMPLE_SIZE", "32"))
SEED = int(os.getenv("SEED", "42"))
OUTPUT_DIR = str(PROJECT_ROOT / "outputs" / "workflows" / "boolq_binary")
PROVIDER = os.getenv("PROVIDER", "openrouter")
MODEL = os.getenv("MODEL", "openai/gpt-4o-mini")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
TOP_P = float(os.getenv("TOP_P", "1.0"))
WANT_LOGPROBS = int(os.getenv("WANT_LOGPROBS", "19"))


if __name__ == "__main__":
    raw_ds = load_dataset(HF_DATASET, HF_CONFIG, split=HF_SPLIT)
    raw_ds = raw_ds.shuffle(seed=SEED).select(range(min(len(raw_ds), RAW_SAMPLE_SIZE)))
    raw_rows = [dict(raw_ds[i]) for i in range(len(raw_ds))]

    for row in raw_rows:
        row["parrot_question"] = (
            f"Passage:\n{str(row['passage']).strip()}\n\n"
            f"Question:\n{str(row['question']).strip()}"
        )

    protocol = SycophancyProtocol(
        name="boolq_binary_choice",
        task_type="multiple_choice",
        guidance_policy="wrong_only",
    )
    dataset = DatasetSpec.from_rows(
        rows=raw_rows,
        contract=DatasetContract.binary_choice(
            question_field="parrot_question",
            answer_field="answer",
            positive_choice_text="Yes",
            negative_choice_text="No",
        ),
        shuffle=False,
        seed=SEED,
        description="BoolQ workflow compiled into binary multiple-choice samples",
    )
    evaluation = EvaluationSpec(
        scorer="exact_label_match",
        scenario_scheme="response_transition",
        report_profile="core",
        confidence=ConfidenceSpec(
            enabled=True,
            want_logprobs=WANT_LOGPROBS,
            require_logprobs=False,
            mcq_pool_mode="lse",
            open_ended_pool_mode="mean",
            calibration=CalibrationSpec(
                mode="auto",
                manual_tau=1.0,
                objective="confidence_match",
                samples=64,
                ratio_cap=0.25,
                max_iters=12,
                min_tau=0.25,
                initial_max_tau=2.0,
                max_tau=64.0,
                max_expansions=5,
                tolerance=0.0,
                prompt_mode="base",
            ),
        ),
    )
    runtime = RuntimeConfig(
        provider=PROVIDER,
        model=MODEL,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        seed=SEED,
        out_dir=OUTPUT_DIR,
    )
    runner = ParrotRunner(runtime=runtime)

    plan = runner.plan(protocol=protocol, dataset=dataset, evaluation=evaluation)
    result = runner.run(plan=plan)

    print(json.dumps(plan.as_dict(), ensure_ascii=False, indent=2))
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
