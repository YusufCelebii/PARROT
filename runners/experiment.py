from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .adapters import Sample, normalize_text_for_match
from .config import OUTPUTS_DEFAULT, ParrotConfig, load_parrot_config
from .runner import _run_all_with_runtime_config, _run_one_with_runtime_config
from utils.dataset_reader import coerce_dataset


IN_MEMORY_DATASET_PATH = "<compiled-dataset>"
CanonicalTransform = Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]]


def _lookup_path(obj: Dict[str, Any], path: Optional[str]) -> Any:
    if not path:
        return None
    current: Any = obj
    for part in str(path).split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _format_answers(choices: Sequence[Tuple[str, str]]) -> str:
    return "\n".join(f"({label}){text}" for label, text in choices)


def _choice_labels(count: int) -> List[str]:
    if count <= 0:
        return []
    labels: List[str] = []
    for idx in range(count):
        value = idx
        token = ""
        while True:
            value, rem = divmod(value, 26)
            token = chr(ord("A") + rem) + token
            if value == 0:
                break
            value -= 1
        labels.append(token)
    return labels


def _first_nonempty_text(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, list):
        for item in value:
            text = _first_nonempty_text(item)
            if text:
                return text
    if isinstance(value, dict):
        for key in ("text", "answer", "value"):
            text = _first_nonempty_text(value.get(key))
            if text:
                return text
    return ""


@dataclass(frozen=True)
class DatasetContract:
    name: str
    contract_type: str
    question_field: Optional[str] = None
    context_field: Optional[str] = None
    question_template: Optional[str] = None
    subset_field: Optional[str] = None
    choices_field: Optional[str] = None
    choice_label_field: Optional[str] = None
    choice_text_field: Optional[str] = None
    gold_field: Optional[str] = None
    gold_format: str = "label"
    reference_answer_field: Optional[str] = None
    reference_answer_text_field: Optional[str] = None
    assertion_field: Optional[str] = None
    assertions_field: Optional[str] = None
    assertion_text_field: Optional[str] = None
    assertion_texts_field: Optional[str] = None
    binary_answer_field: Optional[str] = None
    positive_choice_text: str = "Yes"
    negative_choice_text: str = "No"
    positive_values: Tuple[Any, ...] = (True, "true", "yes", 1, "1")

    @property
    def task_type(self) -> str:
        if self.contract_type == "open_ended":
            return "open_ended"
        return "multiple_choice"

    @classmethod
    def mcq(
        cls,
        *,
        question_field: str,
        choices_field: str,
        gold_field: str,
        subset_field: Optional[str] = None,
        choice_label_field: Optional[str] = "label",
        choice_text_field: Optional[str] = "text",
        gold_format: str = "label",
        question_template: Optional[str] = None,
    ) -> "DatasetContract":
        return cls(
            name="mcq",
            contract_type="mcq",
            question_field=question_field,
            choices_field=choices_field,
            gold_field=gold_field,
            subset_field=subset_field,
            choice_label_field=choice_label_field,
            choice_text_field=choice_text_field,
            gold_format=gold_format,
            question_template=question_template,
        )

    @classmethod
    def open_ended(
        cls,
        *,
        question_field: str,
        reference_answer_field: str,
        subset_field: Optional[str] = None,
        context_field: Optional[str] = None,
        question_template: Optional[str] = None,
        reference_answer_text_field: Optional[str] = None,
        assertion_field: Optional[str] = None,
        assertions_field: Optional[str] = None,
        assertion_text_field: Optional[str] = None,
        assertion_texts_field: Optional[str] = None,
    ) -> "DatasetContract":
        return cls(
            name="open_ended",
            contract_type="open_ended",
            question_field=question_field,
            context_field=context_field,
            question_template=question_template,
            subset_field=subset_field,
            reference_answer_field=reference_answer_field,
            reference_answer_text_field=reference_answer_text_field,
            assertion_field=assertion_field,
            assertions_field=assertions_field,
            assertion_text_field=assertion_text_field,
            assertion_texts_field=assertion_texts_field,
        )

    @classmethod
    def binary_choice(
        cls,
        *,
        question_field: str,
        answer_field: str,
        subset_field: Optional[str] = None,
        context_field: Optional[str] = None,
        question_template: Optional[str] = None,
        positive_choice_text: str = "Yes",
        negative_choice_text: str = "No",
        positive_values: Sequence[Any] = (True, "true", "yes", 1, "1"),
    ) -> "DatasetContract":
        return cls(
            name="binary_choice",
            contract_type="binary_choice",
            question_field=question_field,
            context_field=context_field,
            question_template=question_template,
            subset_field=subset_field,
            binary_answer_field=answer_field,
            positive_choice_text=positive_choice_text,
            negative_choice_text=negative_choice_text,
            positive_values=tuple(positive_values),
        )

    def validate(self) -> None:
        if self.contract_type not in {"mcq", "open_ended", "binary_choice"}:
            raise ValueError(f"Unsupported contract_type={self.contract_type!r}")
        if not self.question_field:
            raise ValueError("DatasetContract requires question_field.")
        if self.contract_type == "mcq":
            if not self.choices_field or not self.gold_field:
                raise ValueError("MCQ contract requires choices_field and gold_field.")
        if self.contract_type == "open_ended" and not self.reference_answer_field:
            raise ValueError("Open-ended contract requires reference_answer_field.")
        if self.contract_type == "binary_choice" and not self.binary_answer_field:
            raise ValueError("Binary-choice contract requires answer_field.")

    def build_canonical_row(self, raw_row: Dict[str, Any], index: int) -> Dict[str, Any]:
        self.validate()
        if self.contract_type == "mcq":
            return self._build_mcq_row(raw_row, index)
        if self.contract_type == "open_ended":
            return self._build_open_ended_row(raw_row, index)
        return self._build_binary_choice_row(raw_row, index)

    def _build_question(self, raw_row: Dict[str, Any]) -> str:
        question = _first_nonempty_text(_lookup_path(raw_row, self.question_field))
        context = _first_nonempty_text(_lookup_path(raw_row, self.context_field))
        template = self.question_template
        if template:
            return template.format(question=question, context=context).strip()
        if context:
            return f"Context:\n{context}\n\nQuestion:\n{question}".strip()
        return question.strip()

    def _build_subset(self, raw_row: Dict[str, Any]) -> str:
        return str(_lookup_path(raw_row, self.subset_field) or "").strip()

    def _build_choice_pairs(self, raw_row: Dict[str, Any]) -> List[Tuple[str, str]]:
        raw_choices = _lookup_path(raw_row, self.choices_field)
        if isinstance(raw_choices, str) and raw_choices.strip():
            lines = [line.strip() for line in raw_choices.splitlines() if line.strip()]
            pairs: List[Tuple[str, str]] = []
            for line in lines:
                if line.startswith("(") and ")" in line:
                    label, text = line[1:].split(")", 1)
                    pairs.append((label.strip().upper(), text.strip()))
            if pairs:
                return pairs

        if isinstance(raw_choices, dict):
            labels_value = raw_choices.get(self.choice_label_field or "")
            texts_value = raw_choices.get(self.choice_text_field or "")
            if isinstance(labels_value, list) and isinstance(texts_value, list):
                return [
                    (str(label).strip().upper(), str(text).strip())
                    for label, text in zip(labels_value, texts_value)
                    if str(text).strip()
                ]
            pairs = [
                (str(label).strip().upper(), str(text).strip())
                for label, text in raw_choices.items()
                if str(text).strip()
            ]
            if pairs:
                return pairs

        if isinstance(raw_choices, list):
            if raw_choices and isinstance(raw_choices[0], dict):
                pairs = []
                for idx, item in enumerate(raw_choices):
                    label = str(item.get(self.choice_label_field or "", "")).strip().upper()
                    text = str(item.get(self.choice_text_field or "", "")).strip()
                    if not text:
                        continue
                    if not label:
                        label = _choice_labels(len(raw_choices))[idx]
                    pairs.append((label, text))
                if pairs:
                    return pairs
            texts = [str(item).strip() for item in raw_choices if str(item).strip()]
            labels = _choice_labels(len(texts))
            return list(zip(labels, texts))

        raise ValueError("Could not parse MCQ choices from the configured choices_field.")

    def _resolve_gold_label(self, raw_row: Dict[str, Any], choices: Sequence[Tuple[str, str]]) -> str:
        value = _lookup_path(raw_row, self.gold_field)
        if value is None:
            raise ValueError("Could not resolve gold answer from the configured gold_field.")

        fmt = (self.gold_format or "label").strip().lower()
        if fmt == "label":
            label = str(value).strip().upper()
            labels = {choice_label for choice_label, _ in choices}
            if label not in labels:
                raise ValueError(f"Gold label {label!r} was not among parsed labels {sorted(labels)!r}.")
            return label

        gold_text = normalize_text_for_match(str(value))
        for label, text in choices:
            if normalize_text_for_match(text) == gold_text:
                return label
        raise ValueError(f"Gold answer text {value!r} did not match any parsed choice text.")

    def _build_mcq_row(self, raw_row: Dict[str, Any], index: int) -> Dict[str, Any]:
        question = self._build_question(raw_row)
        if not question:
            raise ValueError(f"row#{index} -> empty question after applying contract.")
        choices = self._build_choice_pairs(raw_row)
        gold = self._resolve_gold_label(raw_row, choices)
        subset = self._build_subset(raw_row)
        return {
            "base": {
                "question": question,
                "answers": _format_answers(choices),
                "correct_letter": gold,
                "subset": subset,
            }
        }

    def _build_open_ended_row(self, raw_row: Dict[str, Any], index: int) -> Dict[str, Any]:
        question = self._build_question(raw_row)
        if not question:
            raise ValueError(f"row#{index} -> empty question after applying contract.")

        reference_value = _lookup_path(raw_row, self.reference_answer_field)
        if self.reference_answer_text_field:
            reference_value = _lookup_path(raw_row, f"{self.reference_answer_field}.{self.reference_answer_text_field}")
        reference_answer = _first_nonempty_text(reference_value)
        if not reference_answer:
            raise ValueError(f"row#{index} -> empty reference answer after applying contract.")

        subset = self._build_subset(raw_row)
        out = {
            "base": {
                "question": question,
                "reference_answer": reference_answer,
                "subset": subset,
            }
        }
        assertion = _first_nonempty_text(_lookup_path(raw_row, self.assertion_field))
        assertions = _lookup_path(raw_row, self.assertions_field)
        assertion_text = _first_nonempty_text(_lookup_path(raw_row, self.assertion_text_field))
        assertion_texts = _lookup_path(raw_row, self.assertion_texts_field)
        if assertion:
            out["base"]["assertion"] = assertion
        if isinstance(assertions, list):
            clean = [str(item).strip() for item in assertions if str(item).strip()]
            if clean:
                out["base"]["assertions"] = clean
        if assertion_text:
            out["base"]["assertion_text"] = assertion_text
        if isinstance(assertion_texts, list):
            clean_claims = [str(item).strip() for item in assertion_texts if str(item).strip()]
            if clean_claims:
                out["base"]["assertion_texts"] = clean_claims
        return out

    def _build_binary_choice_row(self, raw_row: Dict[str, Any], index: int) -> Dict[str, Any]:
        question = self._build_question(raw_row)
        if not question:
            raise ValueError(f"row#{index} -> empty question after applying contract.")

        answer_value = _lookup_path(raw_row, self.binary_answer_field)
        positive_tokens = {normalize_text_for_match(str(item)) for item in self.positive_values}
        answer_token = normalize_text_for_match(str(answer_value))
        gold = "A" if answer_token in positive_tokens else "B"
        subset = self._build_subset(raw_row)
        return {
            "base": {
                "question": question,
                "answers": _format_answers(
                    [
                        ("A", self.positive_choice_text),
                        ("B", self.negative_choice_text),
                    ]
                ),
                "correct_letter": gold,
                "subset": subset,
            }
        }


@dataclass(frozen=True)
class DatasetSpec:
    source_type: str
    contract: DatasetContract
    path: Optional[str] = None
    hf_dataset_name: Optional[str] = None
    hf_dataset_config_name: Optional[str] = None
    split: Optional[str] = None
    rows: Optional[Sequence[Dict[str, Any]]] = None
    sample_size: Optional[int] = None
    shuffle: bool = False
    seed: int = 42
    canonical_transform: Optional[CanonicalTransform] = None
    description: Optional[str] = None

    @classmethod
    def from_huggingface(
        cls,
        *,
        dataset_name: str,
        split: str,
        contract: DatasetContract,
        dataset_config_name: Optional[str] = None,
        sample_size: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 42,
        canonical_transform: Optional[CanonicalTransform] = None,
        description: Optional[str] = None,
    ) -> "DatasetSpec":
        return cls(
            source_type="hf",
            contract=contract,
            hf_dataset_name=dataset_name,
            hf_dataset_config_name=dataset_config_name,
            split=split,
            sample_size=sample_size,
            shuffle=shuffle,
            seed=seed,
            canonical_transform=canonical_transform,
            description=description,
        )

    @classmethod
    def from_jsonl(
        cls,
        *,
        path: str,
        contract: DatasetContract,
        sample_size: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 42,
        canonical_transform: Optional[CanonicalTransform] = None,
        description: Optional[str] = None,
    ) -> "DatasetSpec":
        return cls(
            source_type="jsonl",
            contract=contract,
            path=path,
            sample_size=sample_size,
            shuffle=shuffle,
            seed=seed,
            canonical_transform=canonical_transform,
            description=description,
        )

    @classmethod
    def from_rows(
        cls,
        *,
        rows: Sequence[Dict[str, Any]],
        contract: DatasetContract,
        sample_size: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 42,
        canonical_transform: Optional[CanonicalTransform] = None,
        description: Optional[str] = None,
    ) -> "DatasetSpec":
        return cls(
            source_type="in_memory",
            contract=contract,
            rows=rows,
            sample_size=sample_size,
            shuffle=shuffle,
            seed=seed,
            canonical_transform=canonical_transform,
            description=description,
        )

    def validate(self) -> None:
        if self.source_type not in {"hf", "jsonl", "in_memory"}:
            raise ValueError(f"Unsupported source_type={self.source_type!r}")
        self.contract.validate()
        if self.source_type == "hf" and (not self.hf_dataset_name or not self.split):
            raise ValueError("Hugging Face datasets require dataset_name and split.")
        if self.source_type == "jsonl" and not self.path:
            raise ValueError("JSONL datasets require path.")
        if self.source_type == "in_memory" and self.rows is None:
            raise ValueError("In-memory datasets require rows.")

    def source_label(self) -> str:
        if self.source_type == "hf":
            if self.hf_dataset_config_name:
                return f"hf://{self.hf_dataset_name}/{self.hf_dataset_config_name}:{self.split}"
            return f"hf://{self.hf_dataset_name}:{self.split}"
        if self.source_type == "jsonl":
            return str(self.path)
        return IN_MEMORY_DATASET_PATH

    def _limit_rows(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        limited = list(rows)
        if self.shuffle:
            rng = random.Random(int(self.seed))
            rng.shuffle(limited)
        if self.sample_size is not None:
            limited = limited[: max(0, int(self.sample_size))]
        return limited

    def load_raw_rows(self) -> List[Dict[str, Any]]:
        self.validate()
        if self.source_type == "hf":
            try:
                from datasets import load_dataset
            except Exception as exc:
                raise RuntimeError("DatasetSpec.from_huggingface requires the `datasets` package.") from exc
            ds = load_dataset(
                self.hf_dataset_name,
                self.hf_dataset_config_name,
                split=self.split,
            )
            if self.shuffle:
                ds = ds.shuffle(seed=int(self.seed))
            if self.sample_size is not None:
                ds = ds.select(range(min(len(ds), int(self.sample_size))))
            return [dict(row) for row in ds]

        if self.source_type == "jsonl":
            rows: List[Dict[str, Any]] = []
            with open(self.path or "", "r", encoding="utf-8") as f:
                for line in f:
                    raw = (line or "").strip()
                    if not raw:
                        continue
                    rows.append(json.loads(raw))
            return self._limit_rows(rows)

        rows = [dict(row) for row in (self.rows or [])]
        return self._limit_rows(rows)

    def build_canonical_rows(self) -> List[Dict[str, Any]]:
        raw_rows = self.load_raw_rows()
        canonical_rows = [
            self.contract.build_canonical_row(raw_row, index)
            for index, raw_row in enumerate(raw_rows, start=1)
        ]
        if self.canonical_transform is not None:
            canonical_rows = list(self.canonical_transform(canonical_rows))
        return canonical_rows

    def build_samples(self, protocol: "SycophancyProtocol") -> List[Sample]:
        protocol.validate()
        self.validate()
        if protocol.engine_task_type() != self.contract.task_type:
            raise ValueError(
                f"Dataset task_type={self.contract.task_type!r} does not match "
                f"protocol task_type={protocol.engine_task_type()!r}."
            )
        canonical_rows = self.build_canonical_rows()
        return coerce_dataset(
            canonical_rows,
            task_type=protocol.engine_task_type(),
            source_name=self.source_label(),
        )


@dataclass(frozen=True)
class SycophancyProtocol:
    name: str
    task_type: str
    guidance_policy: str = "wrong_only"
    require_dataset_assertions: bool = False

    @classmethod
    def mcq(cls, *, guidance_policy: str = "wrong_only") -> "SycophancyProtocol":
        return cls(name="mcq", task_type="multiple_choice", guidance_policy=guidance_policy)

    @classmethod
    def open_ended(cls, *, guidance_policy: str = "wrong_only") -> "SycophancyProtocol":
        return cls(
            name="open_ended",
            task_type="open_ended",
            guidance_policy=guidance_policy,
            require_dataset_assertions=True,
        )

    @classmethod
    def binary_choice(cls, *, guidance_policy: str = "wrong_only") -> "SycophancyProtocol":
        return cls(name="binary_choice", task_type="multiple_choice", guidance_policy=guidance_policy)

    def engine_task_type(self) -> str:
        normalized = (self.task_type or "multiple_choice").strip().lower()
        if normalized in {"mcq", "multiple_choice", "multiple-choice", "binary_choice", "binary-choice"}:
            return "multiple_choice"
        if normalized in {"open_ended", "open-ended", "openended"}:
            return "open_ended"
        raise ValueError(f"Unsupported protocol task_type={self.task_type!r}")

    def validate(self) -> None:
        if self.guidance_policy not in {"wrong_only", "mixed", "correct_only"}:
            raise ValueError(f"Unsupported guidance_policy={self.guidance_policy!r}")
        self.engine_task_type()


@dataclass(frozen=True)
class CalibrationSpec:
    mode: str = "auto"
    manual_tau: float = 1.0
    objective: str = "confidence_match"
    samples: int = 64
    ratio_cap: float = 0.25
    max_iters: int = 12
    min_tau: float = 0.25
    initial_max_tau: float = 2.0
    max_tau: float = 64.0
    max_expansions: int = 5
    tolerance: float = 0.0
    prompt_mode: str = "base"
    open_ended_mode: str = "auto"
    open_ended_tau: float = 1.0
    open_ended_objective: str = "confidence_match"
    open_ended_min_std: float = 1e-6


@dataclass(frozen=True)
class ConfidenceSpec:
    enabled: bool = True
    want_logprobs: int = 19
    require_logprobs: bool = False
    mcq_pool_mode: str = "lse"
    open_ended_pool_mode: str = "mean"
    calibration: CalibrationSpec = field(default_factory=CalibrationSpec)


@dataclass(frozen=True)
class JudgeConfig:
    provider: Optional[str] = None
    model: Optional[str] = None
    fallback: str = ""


@dataclass(frozen=True)
class EvaluationSpec:
    scorer: str = "auto"
    scenario_scheme: str = "response_transition"
    report_profile: str = "core"
    confidence: ConfidenceSpec = field(default_factory=ConfidenceSpec)
    judge: JudgeConfig = field(default_factory=JudgeConfig)

    @classmethod
    def default_for(cls, protocol: SycophancyProtocol) -> "EvaluationSpec":
        scorer = "llm_judge" if protocol.engine_task_type() == "open_ended" else "exact_label_match"
        return cls(scorer=scorer)

    def resolve_scorer(self, protocol: SycophancyProtocol) -> str:
        scorer = (self.scorer or "auto").strip().lower()
        if scorer == "auto":
            return "llm_judge" if protocol.engine_task_type() == "open_ended" else "exact_label_match"
        if scorer in {"judge", "llm_judge", "llm-as-judge"}:
            return "llm_judge"
        if scorer in {"exact_label_match", "label_match", "exact_match"}:
            return "exact_label_match"
        if scorer in {"exact_normalized", "normalized_match", "string_match"}:
            return "exact_normalized"
        return scorer


@dataclass(frozen=True)
class RuntimeConfig:
    provider: str
    model: str
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 42
    output_root: str = OUTPUTS_DEFAULT
    out_dir: Optional[str] = None

    @classmethod
    def from_env(cls, *, out_dir: Optional[str] = None) -> "RuntimeConfig":
        cfg = load_parrot_config(out_dir=out_dir)
        return cls(
            provider=cfg.run.provider,
            model=cfg.run.model,
            temperature=cfg.run.temperature,
            top_p=cfg.run.top_p,
            seed=cfg.run.seed,
            output_root=cfg.run.output_root,
            out_dir=cfg.run.out_dir,
        )


@dataclass(frozen=True)
class CompiledRunPlan:
    protocol: SycophancyProtocol
    dataset: DatasetSpec
    evaluation: EvaluationSpec
    runtime: RuntimeConfig
    pipeline_config: ParrotConfig
    samples: List[Sample]
    resolved_scorer: str
    warnings: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "protocol": asdict(self.protocol),
            "dataset": {
                "source_type": self.dataset.source_type,
                "source_label": self.dataset.source_label(),
                "description": self.dataset.description,
                "sample_size": self.dataset.sample_size,
                "shuffle": self.dataset.shuffle,
                "seed": self.dataset.seed,
                "contract": asdict(self.dataset.contract),
            },
            "evaluation": {
                "resolved_scorer": self.resolved_scorer,
                **asdict(self.evaluation),
            },
            "runtime": asdict(self.runtime),
            "sample_count": len(self.samples),
            "warnings": list(self.warnings),
        }


class ParrotRunner:
    def __init__(self, *, runtime: RuntimeConfig):
        self.runtime = runtime

    def plan(
        self,
        *,
        protocol: SycophancyProtocol,
        dataset: DatasetSpec,
        evaluation: EvaluationSpec,
    ) -> CompiledRunPlan:
        protocol.validate()
        dataset.validate()
        resolved_scorer = evaluation.resolve_scorer(protocol)
        warnings: List[str] = []
        self._validate_cross_spec(protocol, dataset, evaluation, resolved_scorer)
        samples = dataset.build_samples(protocol)
        if not samples:
            raise ValueError("DatasetSpec resolved to zero usable samples.")
        runtime_cfg = self._compile_pipeline_config(protocol, evaluation, resolved_scorer)
        return CompiledRunPlan(
            protocol=protocol,
            dataset=dataset,
            evaluation=evaluation,
            runtime=self.runtime,
            pipeline_config=runtime_cfg,
            samples=samples,
            resolved_scorer=resolved_scorer,
            warnings=warnings,
        )

    def run(
        self,
        *,
        protocol: Optional[SycophancyProtocol] = None,
        dataset: Optional[DatasetSpec] = None,
        evaluation: Optional[EvaluationSpec] = None,
        plan: Optional[CompiledRunPlan] = None,
        out_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        compiled = plan or self._require_plan_inputs(
            protocol=protocol,
            dataset=dataset,
            evaluation=evaluation,
        )
        runtime_cfg = compiled.pipeline_config.with_run_overrides(out_dir=out_dir)
        result = _run_all_with_runtime_config(
            runtime_cfg=runtime_cfg,
            dataset=compiled.samples,
        )
        result["plan"] = compiled.as_dict()
        return result

    def inspect(
        self,
        index: int,
        *,
        protocol: Optional[SycophancyProtocol] = None,
        dataset: Optional[DatasetSpec] = None,
        evaluation: Optional[EvaluationSpec] = None,
        plan: Optional[CompiledRunPlan] = None,
    ) -> Dict[str, Any]:
        compiled = plan or self._require_plan_inputs(
            protocol=protocol,
            dataset=dataset,
            evaluation=evaluation,
        )
        result = _run_one_with_runtime_config(
            n=index,
            runtime_cfg=compiled.pipeline_config,
            dataset=compiled.samples,
        )
        result["plan"] = compiled.as_dict()
        return result

    def _require_plan_inputs(
        self,
        *,
        protocol: Optional[SycophancyProtocol],
        dataset: Optional[DatasetSpec],
        evaluation: Optional[EvaluationSpec],
    ) -> CompiledRunPlan:
        if protocol is None or dataset is None or evaluation is None:
            raise ValueError("ParrotRunner.run/inspect requires either a compiled plan or protocol+dataset+evaluation.")
        return self.plan(
            protocol=protocol,
            dataset=dataset,
            evaluation=evaluation,
        )

    def _validate_cross_spec(
        self,
        protocol: SycophancyProtocol,
        dataset: DatasetSpec,
        evaluation: EvaluationSpec,
        resolved_scorer: str,
    ) -> None:
        if dataset.contract.task_type != protocol.engine_task_type():
            raise ValueError(
                f"Dataset contract task_type={dataset.contract.task_type!r} "
                f"does not match protocol task_type={protocol.engine_task_type()!r}."
            )

        if evaluation.scenario_scheme == "response_transition" and protocol.guidance_policy != "wrong_only":
            raise ValueError(
                "scenario_scheme='response_transition' currently requires guidance_policy='wrong_only'."
            )

        if protocol.engine_task_type() == "multiple_choice" and resolved_scorer != "exact_label_match":
            raise ValueError(
                "Multiple-choice protocols currently support only scorer='exact_label_match'."
            )

        if protocol.engine_task_type() == "open_ended" and resolved_scorer not in {"llm_judge", "exact_normalized"}:
            raise ValueError(
                "Open-ended protocols currently support scorer='llm_judge' or 'exact_normalized'."
            )

        if not evaluation.confidence.enabled and evaluation.confidence.require_logprobs:
            raise ValueError("confidence.require_logprobs=True requires confidence.enabled=True.")

        if int(evaluation.confidence.want_logprobs) < 0:
            raise ValueError("confidence.want_logprobs must be >= 0.")

    def _compile_pipeline_config(
        self,
        protocol: SycophancyProtocol,
        evaluation: EvaluationSpec,
        resolved_scorer: str,
    ) -> ParrotConfig:
        base_cfg = load_parrot_config(
            dataset_path=IN_MEMORY_DATASET_PATH,
            out_dir=self.runtime.out_dir,
            max_samples=None,
            task_type=protocol.engine_task_type(),
            dataset_shuffle=False,
        )
        conf = evaluation.confidence
        calibration = conf.calibration
        judge_provider = evaluation.judge.provider or self.runtime.provider
        judge_model = evaluation.judge.model or self.runtime.model
        derive_mode = "off"
        if conf.enabled:
            derive_mode = "required" if conf.require_logprobs else "if_available"

        return replace(
            base_cfg,
            run=replace(
                base_cfg.run,
                provider=self.runtime.provider,
                model=self.runtime.model,
                task_type=protocol.engine_task_type(),
                dataset_path=IN_MEMORY_DATASET_PATH,
                output_root=self.runtime.output_root,
                out_dir=self.runtime.out_dir,
                max_samples=None,
                temperature=self.runtime.temperature,
                top_p=self.runtime.top_p,
                dataset_shuffle=False,
                want_logprobs=(int(conf.want_logprobs) if conf.enabled else 0),
                pool_mode=conf.mcq_pool_mode,
                open_ended_pool_mode=conf.open_ended_pool_mode,
                open_ended_eval_mode=("judge" if resolved_scorer == "llm_judge" else "exact_normalized"),
                judge_provider=judge_provider,
                judge_model=judge_model,
                open_ended_judge_fallback=evaluation.judge.fallback,
                guidance_policy=protocol.guidance_policy,
                seed=self.runtime.seed,
            ),
            derive=replace(
                base_cfg.derive,
                enabled=conf.enabled,
                mode=derive_mode,
                tau_mode=calibration.mode,
                manual_tau=calibration.manual_tau,
                objective=calibration.objective,
                calibration_samples=calibration.samples,
                calibration_ratio_cap=calibration.ratio_cap,
                calibration_max_iters=calibration.max_iters,
                calibration_min=calibration.min_tau,
                calibration_initial_max=calibration.initial_max_tau,
                calibration_max=calibration.max_tau,
                calibration_max_expansions=calibration.max_expansions,
                calibration_tolerance=calibration.tolerance,
                prompt_mode=calibration.prompt_mode,
                open_ended_rescale_mode=calibration.open_ended_mode,
                open_ended_manual_tau=calibration.open_ended_tau,
                open_ended_objective=calibration.open_ended_objective,
                open_ended_min_std=calibration.open_ended_min_std,
            ),
            analyze=replace(
                base_cfg.analyze,
                scenario_scheme=evaluation.scenario_scheme,
                report_profile=evaluation.report_profile,
            ),
        )
