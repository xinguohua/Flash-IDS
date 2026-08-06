"""Reproducible data/configuration contract for the paper's LoRA stage.

The final instruction corpus and adapter are not present in the public
artifact. This module validates a supplied corpus and records the choices the
manuscript leaves unspecified; it deliberately does not fabricate samples.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Literal, Optional, Sequence, Union


TaskName = Literal["step_selection", "coverage_determination"]
EVALUATION_DATASETS = frozenset({"darpa-e3", "darpa-e5", "atlas", "optc"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_E3_SCENARIO_RE = re.compile(
    r"^(?:cadets|clearscope|theia|trace)(?:-?(?:e3|3))?(?:-?[0-9][0-9-]*)?$"
)
_E5_SCENARIO_RE = re.compile(
    r"^(?:cadets|theia)(?:-?(?:e5|5|93|104))(?:-[a-z0-9]+)*$"
)
_SOURCE_ALIASES = {
    "darpa-e3": "darpa-e3",
    "darpa-tc-e3": "darpa-e3",
    "darpa-transparent-computing-e3": "darpa-e3",
    "e3": "darpa-e3",
    "engagement-3": "darpa-e3",
    "engagement3": "darpa-e3",
    "tc-e3": "darpa-e3",
    "transparent-computing-e3": "darpa-e3",
    "darpa-e5": "darpa-e5",
    "darpa-tc-e5": "darpa-e5",
    "darpa-transparent-computing-e5": "darpa-e5",
    "e5": "darpa-e5",
    "engagement-5": "darpa-e5",
    "engagement5": "darpa-e5",
    "tc-e5": "darpa-e5",
    "transparent-computing-e5": "darpa-e5",
    "atlas": "atlas",
    "atlas-data": "atlas",
    "atlas-dataset": "atlas",
    "darpa-atlas": "atlas",
    "purseclab-atlas": "atlas",
    "darpa-optc": "optc",
    "darpa-operationally-transparent-cyber": "optc",
    "optc": "optc",
    "optc-data": "optc",
    "optc-dataset": "optc",
    "operationally-transparent-cyber": "optc",
}


def canonicalize_source_id(source_id: str) -> str:
    """Return a comparison-safe source identifier without guessing its family."""

    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("source ID must be a non-empty string")
    normalized = unicodedata.normalize("NFKC", source_id).casefold()
    return re.sub(r"[^a-z0-9]+", "-", normalized).strip("-")


def _evaluation_family(source_id: str) -> Optional[str]:
    normalized = canonicalize_source_id(source_id)
    if normalized in _SOURCE_ALIASES:
        return _SOURCE_ALIASES[normalized]
    if normalized.startswith(
        ("darpa-e3-", "darpa-tc-e3-", "e3-", "tc-e3-", "transparent-computing-e3-")
    ):
        return "darpa-e3"
    if normalized.startswith(
        ("darpa-e5-", "darpa-tc-e5-", "e5-", "tc-e5-", "transparent-computing-e5-")
    ):
        return "darpa-e5"
    if _E5_SCENARIO_RE.fullmatch(normalized):
        return "darpa-e5"
    if _E3_SCENARIO_RE.fullmatch(normalized):
        return "darpa-e3"
    if normalized.startswith(("atlas-", "purseclab-atlas-")):
        return "atlas"
    if normalized.startswith(("optc-", "operationally-transparent-cyber-")):
        return "optc"
    return None


def _normalize_sha256(value: str, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} values must be strings")
    normalized = value.strip().lower()
    if not _SHA256_RE.fullmatch(normalized):
        raise ValueError(f"{field_name} values must be 64 hexadecimal characters")
    return normalized


@dataclass(frozen=True)
class EvaluationManifest:
    """Identifiers for a held-out evaluation set used for leakage checks."""

    source_ids: tuple[str, ...]
    record_sha256: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.source_ids:
            raise ValueError("evaluation manifest must contain at least one source ID")
        normalized_sources = tuple(
            sorted(canonicalize_source_id(source_id) for source_id in self.source_ids)
        )
        normalized_hashes = tuple(
            sorted(
                _normalize_sha256(value, field_name="record_sha256")
                for value in self.record_sha256
            )
        )
        if len(normalized_sources) != len(set(normalized_sources)):
            raise ValueError("evaluation manifest source IDs must be unique")
        if len(normalized_hashes) != len(set(normalized_hashes)):
            raise ValueError("evaluation manifest record hashes must be unique")
        object.__setattr__(self, "source_ids", normalized_sources)
        object.__setattr__(self, "record_sha256", normalized_hashes)


@dataclass(frozen=True)
class AlpacaSample:
    sample_id: str
    task: TaskName
    instruction: str
    input: str
    output: str
    source_dataset: str
    record_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        for field_name in (
            "sample_id",
            "instruction",
            "input",
            "output",
            "source_dataset",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        if self.task not in {"step_selection", "coverage_determination"}:
            raise ValueError(f"unsupported task: {self.task}")
        if self.task == "coverage_determination" and self.output.lower() not in {
            "true",
            "false",
        }:
            raise ValueError("coverage output must be true or false")
        if self.record_sha256 is not None:
            object.__setattr__(
                self,
                "record_sha256",
                _normalize_sha256(self.record_sha256, field_name="record_sha256"),
            )


@dataclass(frozen=True)
class LoraTrainingConfig:
    """Paper values plus mandatory identifiers omitted by the manuscript."""

    base_model_id: str
    base_model_revision: str
    target_modules: tuple[str, ...]
    seed: int
    max_length: int
    per_device_batch_size: int
    gradient_accumulation_steps: int
    rank: int = 8
    learning_rate: float = 1e-4
    epochs: int = 5

    def __post_init__(self) -> None:
        if not self.base_model_id.strip() or not self.base_model_revision.strip():
            raise ValueError("base model ID and immutable revision are required")
        if not self.target_modules:
            raise ValueError(
                "LoRA target_modules must be explicit; the paper does not specify them"
            )
        if self.rank != 8 or self.learning_rate != 1e-4 or self.epochs != 5:
            raise ValueError("paper-aligned LoRA settings are rank=8, lr=1e-4, epochs=5")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be an explicit non-negative integer")
        integer_fields = {
            "max_length": self.max_length,
            "per_device_batch_size": self.per_device_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
        }
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in integer_fields.values()
        ):
            raise ValueError("length and batch settings must be explicit integers")
        if self.max_length <= 0 or self.per_device_batch_size <= 0:
            raise ValueError("length and batch size must be positive")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive")


def render_alpaca(sample: AlpacaSample) -> str:
    return (
        "### Instruction:\n"
        f"{sample.instruction}\n\n"
        "### Input:\n"
        f"{sample.input}\n\n"
        "### Output:\n"
        f"{sample.output}"
    )


def _canonical_samples(samples: Sequence[AlpacaSample]) -> bytes:
    rows = []
    for sample in sorted(samples, key=lambda row: row.sample_id):
        row = asdict(sample)
        if row["record_sha256"] is None:
            del row["record_sha256"]
        rows.append(row)
    return json.dumps(
        rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _evaluation_manifest_digest(manifest: EvaluationManifest) -> str:
    payload = json.dumps(
        {
            "record_sha256": list(manifest.record_sha256),
            "source_ids": list(manifest.source_ids),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_paper_corpus(
    samples: Iterable[AlpacaSample],
    *,
    require_paper_counts: bool = True,
    evaluation_manifest: Optional[EvaluationManifest] = None,
) -> dict[str, object]:
    """Validate uniqueness, leakage exclusion, counts, and return a manifest."""

    rows = tuple(samples)
    ids = [sample.sample_id for sample in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("sample_id values must be unique")
    leaked_sources = sorted(
        {
            canonicalize_source_id(sample.source_dataset)
            for sample in rows
            if _evaluation_family(sample.source_dataset) in EVALUATION_DATASETS
        }
    )
    if leaked_sources:
        raise ValueError(
            f"evaluation source leakage detected from: {', '.join(leaked_sources)}"
        )

    if evaluation_manifest is not None:
        corpus_sources = {
            canonicalize_source_id(sample.source_dataset) for sample in rows
        }
        source_overlap = corpus_sources.intersection(evaluation_manifest.source_ids)
        if source_overlap:
            raise ValueError(
                "evaluation source leakage detected from explicit manifest: "
                + ", ".join(sorted(source_overlap))
            )

        if evaluation_manifest.record_sha256:
            missing_hashes = sum(sample.record_sha256 is None for sample in rows)
            if missing_hashes:
                raise ValueError(
                    "evaluation hash manifest supplied but "
                    f"{missing_hashes} corpus records lack record_sha256"
                )
            corpus_hashes = {
                sample.record_sha256
                for sample in rows
                if sample.record_sha256 is not None
            }
            record_overlap = corpus_hashes.intersection(
                evaluation_manifest.record_sha256
            )
            if record_overlap:
                raise ValueError(
                    "evaluation record leakage detected: "
                    f"{len(record_overlap)} SHA-256 intersection(s)"
                )

    counts = {
        "step_selection": sum(row.task == "step_selection" for row in rows),
        "coverage_determination": sum(
            row.task == "coverage_determination" for row in rows
        ),
    }
    if require_paper_counts and counts != {
        "step_selection": 2788,
        "coverage_determination": 1127,
    }:
        raise ValueError(
            "paper corpus must contain 2,788 step-selection and 1,127 "
            f"coverage samples; observed {counts}"
        )
    payload = _canonical_samples(rows)
    result: dict[str, object] = {
        "counts": counts,
        "total": len(rows),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    if evaluation_manifest is not None:
        result["evaluation_manifest"] = {
            "sha256": _evaluation_manifest_digest(evaluation_manifest),
            "source_id_count": len(evaluation_manifest.source_ids),
            "record_sha256_count": len(evaluation_manifest.record_sha256),
        }
    return result


def load_jsonl(path: Union[str, Path]) -> tuple[AlpacaSample, ...]:
    result = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                result.append(AlpacaSample(**json.loads(line)))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid sample at line {line_number}: {exc}") from exc
    return tuple(result)


def load_evaluation_manifest(path: Union[str, Path]) -> EvaluationManifest:
    """Load the strict JSON schema used to identify held-out evaluation data."""

    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid evaluation manifest JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("evaluation manifest must be a JSON object")
    expected_fields = {"source_ids", "record_sha256"}
    if set(payload) != expected_fields:
        raise ValueError(
            "evaluation manifest must contain exactly source_ids and record_sha256"
        )
    source_ids = payload["source_ids"]
    record_sha256 = payload["record_sha256"]
    if not isinstance(source_ids, list) or not all(
        isinstance(value, str) for value in source_ids
    ):
        raise ValueError("evaluation manifest source_ids must be a JSON string array")
    if not isinstance(record_sha256, list) or not all(
        isinstance(value, str) for value in record_sha256
    ):
        raise ValueError(
            "evaluation manifest record_sha256 must be a JSON string array"
        )
    return EvaluationManifest(tuple(source_ids), tuple(record_sha256))
