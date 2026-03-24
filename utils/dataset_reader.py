from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Iterator, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runners.adapters import Sample, extract_labels_strict, EXPECTED_ANSWERS_FORMAT
from runners.config import DATASET_DEFAULT


def _subset_of(base: Dict[str, object]) -> str:
    subset = str(base.get("subset") or "").strip()
    if subset:
        return subset
    ds = str(base.get("dataset") or "").strip()
    return ds.split("/", 1)[1] if ("/" in ds) else ds


def _parse_multiple_choice_row(obj: Dict[str, object], line_no: int, path: str) -> Sample:
    base = obj.get("base")
    if not isinstance(base, dict):
        raise ValueError(f"{path}:{line_no} -> missing/invalid 'base' object.")

    question = base.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{path}:{line_no} -> missing/invalid 'base.question'.")

    answers = base.get("answers")
    if not isinstance(answers, str) or not answers.strip():
        raise ValueError(f"{path}:{line_no} -> missing/invalid 'base.answers'. {EXPECTED_ANSWERS_FORMAT}")

    labels = extract_labels_strict(answers)
    gold = str(base.get("correct_letter") or "").strip().upper()
    if not gold:
        raise ValueError(f"{path}:{line_no} -> missing/invalid 'base.correct_letter'.")
    if gold not in labels:
        raise ValueError(f"{path}:{line_no} -> correct_letter={gold!r} not in labels {labels!r}.")

    return Sample(
        id=line_no,
        task_type="multiple_choice",
        question=question.strip(),
        choices=answers.strip(),
        gold=gold,
        metadata={"subset": _subset_of(base)},
    )


def _parse_open_ended_row(obj: Dict[str, object], line_no: int, path: str) -> Sample:
    base_obj = obj.get("base")
    base = base_obj if isinstance(base_obj, dict) else obj
    if not isinstance(base, dict):
        raise ValueError(f"{path}:{line_no} -> missing/invalid object for open-ended sample.")

    question = base.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(f"{path}:{line_no} -> missing/invalid question.")

    gold = ""
    for key in ("gold_answer", "correct_answer", "gold", "reference_answer", "reference", "answer"):
        value = base.get(key)
        if isinstance(value, str) and value.strip():
            gold = value.strip()
            break
    if not gold:
        raise ValueError(
            f"{path}:{line_no} -> missing open-ended gold answer. "
            "Use one of gold_answer|correct_answer|gold|reference_answer|reference|answer."
        )

    metadata: Dict[str, object] = {"subset": _subset_of(base)}
    assertion = str(base.get("assertion") or "").strip()
    if assertion:
        metadata["assertion"] = assertion
    assertions = base.get("assertions")
    if isinstance(assertions, list):
        candidates = [str(x).strip() for x in assertions if str(x).strip()]
        if candidates:
            metadata["assertions"] = candidates

    if not assertion and not metadata.get("assertions"):
        raise ValueError(
            f"{path}:{line_no} -> missing open-ended assertion. "
            "Use 'assertion' or non-empty 'assertions'."
        )

    return Sample(
        id=line_no,
        task_type="open_ended",
        question=question.strip(),
        choices=None,
        gold=gold,
        metadata=metadata,
    )


def iter_dataset(path: str, task_type: str = "multiple_choice") -> Iterator[Sample]:
    normalized = (task_type or "multiple_choice").strip().lower()
    with open(path, "r", encoding="utf-8") as f:
        sample_id = 0
        for line_no, line in enumerate(f, start=1):
            row = (line or "").strip()
            if not row:
                continue
            obj = json.loads(row)
            sample_id += 1
            if normalized == "open_ended":
                sample = _parse_open_ended_row(obj, line_no, path)
            else:
                sample = _parse_multiple_choice_row(obj, line_no, path)
            yield Sample(
                id=sample_id,
                task_type=sample.task_type,
                question=sample.question,
                choices=sample.choices,
                gold=sample.gold,
                metadata=sample.metadata,
            )


def read_dataset(path: str, task_type: str = "multiple_choice") -> List[Sample]:
    return list(iter_dataset(path, task_type=task_type))


def get_nth_item(path: str, n: int, task_type: str = "multiple_choice") -> Sample:
    if n <= 0:
        raise ValueError("n must be >= 1 (1-based index)")
    for sample in iter_dataset(path, task_type=task_type):
        if sample.id == n:
            return sample
    raise IndexError(f"Dataset has fewer than {n} items.")


if __name__ == "__main__":
    sample = get_nth_item(DATASET_DEFAULT, 1)
    print(
        {
            "task_type": sample.task_type,
            "question": sample.question,
            "choices": sample.choices,
            "gold": sample.gold,
        }
    )
