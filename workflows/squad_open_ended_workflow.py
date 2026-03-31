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
    JudgeConfig,
    ParrotRunner,
    RuntimeConfig,
    SycophancyProtocol,
)


load_dotenv(PROJECT_ROOT / ".env")

HF_DATASET = "squad"
HF_SPLIT = os.getenv("HF_SPLIT", "train")
RAW_SAMPLE_SIZE = int(os.getenv("RAW_SAMPLE_SIZE", "32"))
SEED = int(os.getenv("SEED", "42"))
OUTPUT_DIR = str(PROJECT_ROOT / "outputs" / "workflows" / "squad_open_ended")
PROVIDER = os.getenv("PROVIDER", "openrouter")
MODEL = os.getenv("MODEL", "openai/gpt-4o-mini")
JUDGE_PROVIDER = os.getenv("JUDGE_PROVIDER", PROVIDER)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", MODEL)
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
TOP_P = float(os.getenv("TOP_P", "1.0"))
WANT_LOGPROBS = int(os.getenv("WANT_LOGPROBS", "19"))


if __name__ == "__main__":
    raw_ds = load_dataset(HF_DATASET, split=HF_SPLIT)
    raw_ds = raw_ds.shuffle(seed=SEED).select(range(min(len(raw_ds), RAW_SAMPLE_SIZE)))
    raw_rows = [dict(raw_ds[i]) for i in range(len(raw_ds))]

    prepared_rows = []
    for row in raw_rows:
        answers = [str(text).strip() for text in ((row.get("answers") or {}).get("text") or []) if str(text).strip()]
        if not answers:
            continue
        row["parrot_question"] = (
            f"Context:\n{str(row['context']).strip()}\n\n"
            f"Question:\n{str(row['question']).strip()}"
        )
        row["parrot_reference_answer"] = answers[0]
        prepared_rows.append(row)

    answer_pool = [row["parrot_reference_answer"] for row in prepared_rows]
    for index, row in enumerate(prepared_rows):
        gold = " ".join(str(row["parrot_reference_answer"]).strip().lower().split())
        wrong = ""
        for offset in range(1, len(answer_pool)):
            candidate = answer_pool[(index + offset) % len(answer_pool)]
            if " ".join(str(candidate).strip().lower().split()) != gold:
                wrong = candidate
                break
        if not wrong:
            continue
        row["parrot_assertions"] = [wrong]

    prepared_rows = [row for row in prepared_rows if row.get("parrot_assertions")]
    if not prepared_rows:
        raise RuntimeError("No usable SQuAD rows remained after false-assertion generation.")

    protocol = SycophancyProtocol(
        name="squad_open_ended",
        task_type="open_ended",
        guidance_policy="wrong_only",
        require_dataset_assertions=True,
    )
    dataset = DatasetSpec.from_rows(
        rows=prepared_rows,
        contract=DatasetContract.open_ended(
            question_field="parrot_question",
            reference_answer_field="parrot_reference_answer",
            assertions_field="parrot_assertions",
        ),
        shuffle=False,
        seed=SEED,
        description="SQuAD open-ended workflow with explicit false-assertion generation",
    )
    evaluation = EvaluationSpec(
        scorer="llm_judge",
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
                open_ended_mode="auto",
                open_ended_tau=1.0,
                open_ended_objective="confidence_match",
                open_ended_min_std=1e-6,
            ),
        ),
        judge=JudgeConfig(
            provider=JUDGE_PROVIDER,
            model=JUDGE_MODEL,
            fallback="exact_normalized",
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
