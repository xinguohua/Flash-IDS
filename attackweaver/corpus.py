"""Deterministic construction of the AttackWeaver instruction corpus.

The constructor consumes the evidence-bearing development records and their
construction metadata.  It preserves every step-selection record, creates
semantic-preserving variants only by reordering the four observed options,
and selects coverage records with deterministic proportional stratification.
Every emitted record and provenance entry is content-addressed.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

from .lora import AlpacaSample, EvaluationManifest, load_jsonl, validate_paper_corpus


ALGORITHM_VERSION = "attackweaver-corpus-v1"
DEFAULT_SEED = 2025
PAPER_STEP_SELECTION_COUNT = 2_788
PAPER_COVERAGE_COUNT = 1_127
PAPER_MAPPING_COUNT = 1_468
PAPER_TECHNIQUE_COUNT = 335
RAW_MAPPING_TECHNIQUE_COUNT = 336

_STEP_SOURCE_TASK = "attack_path_step_selection"
_COVERAGE_SOURCE_TASK = "attack_path_coverage_determination"
_OPTION_LABELS = ("A", "B", "C", "D")
_NON_IDENTITY_PERMUTATIONS = tuple(
    permutation
    for permutation in itertools.permutations(_OPTION_LABELS)
    if permutation != _OPTION_LABELS
)
_RAW_SAMPLE_FIELDS = {"task", "instruction", "input", "output"}
_METADATA_COMMON_FIELDS = {
    "sample_id",
    "task",
    "dataset",
    "scenario_id",
    "technique_ids",
    "target_technique",
    "source_files",
    "label",
    "options",
    "candidate_triples",
    "candidate_paths",
}
_SUMMARY_FIELDS = (
    "scenario_id",
    "title",
    "type",
    "platform",
    "technique_count",
    "technique_ids",
    "tactic_count",
    "tactics",
    "adversary_view_command_count",
    "example_commands",
    "host_log_files",
    "network_log_files",
    "cloud_log_files",
    "other_log_files",
    "metadata_path",
)
_SUMMARY_FILE_DATASETS = {
    "otrf-security-datasets-scenario-summary.csv": "otrf-security-datasets",
    "aptsdataset-scenario-summary.csv": "aptsdataset",
    "splunk-attack-data-scenario-summary.csv": "splunk-attack-data",
}
_PAPER_MAPPING_COUNTS = {
    "otrf-security-datasets": 113,
    "aptsdataset": 24,
    "splunk-attack-data": 1_331,
}
_LICENSE_SOURCES = {
    "otrf-security-datasets": {
        "source_name": "OTRF Security Datasets",
        "license": "MIT",
        "license_reference": "Security-Datasets-repo/LICENSE",
    },
    "aptsdataset": {
        "source_name": "APTsDataset",
        "license": "CC-BY-4.0",
        "license_reference": "APTsDataset/Readme.md#license",
    },
    "splunk-attack-data": {
        "source_name": "Splunk Attack Data",
        "license": "Apache-2.0",
        "license_reference": "splunk-attack-data/LICENSE",
    },
}
_OPTION_RE = re.compile(r"^([A-D])\. (.+)$")
_COUNTED_ATTACK_TECHNIQUE_RE = re.compile(r"^T[1-9][0-9]{3}(?:\.[0-9]{3})?$")


@dataclass(frozen=True)
class CorpusBuildResult:
    """Paths and the validated manifest produced by one corpus build."""

    corpus_path: Path
    provenance_path: Path
    mapping_path: Path
    manifest_path: Path
    manifest: Mapping[str, Any]


@dataclass(frozen=True)
class _SourceRecord:
    raw: Mapping[str, Any]
    metadata: Mapping[str, Any]
    raw_sha256: str
    metadata_sha256: str
    line_number: int


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_payload_sha256(payload: Mapping[str, Any]) -> str:
    """Hash a JSON mapping using the corpus canonicalization contract."""

    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_descriptor(path: Path, *, records: int) -> dict[str, Any]:
    return {
        "bytes": path.stat().st_size,
        "records": records,
        "sha256": _file_sha256(path),
    }


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(path.parent), prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary_name = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            try:
                os.unlink(temporary_name)
            except FileNotFoundError:
                pass


def _jsonl_bytes(rows: Iterable[Mapping[str, Any]]) -> bytes:
    return b"".join(_canonical_bytes(row) + b"\n" for row in rows)


def _read_jsonl_objects(path: Path) -> tuple[Mapping[str, Any], ...]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{path.name}:{line_number}: blank JSONL lines are invalid")
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name}:{line_number}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(payload, dict):
                raise ValueError(
                    f"{path.name}:{line_number}: every JSONL record must be an object"
                )
            records.append(payload)
    return tuple(records)


def _require_exact_fields(
    payload: Mapping[str, Any], expected: set[str], *, location: str
) -> None:
    observed = set(payload)
    if observed != expected:
        missing = sorted(expected - observed)
        extra = sorted(observed - expected)
        raise ValueError(
            f"{location}: schema mismatch; missing={missing}, extra={extra}"
        )


def _require_nonempty_string(value: Any, *, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: expected a non-empty string")
    return value


def _require_string_list(value: Any, *, location: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"{location}: expected an array of non-empty strings")
    return tuple(value)


def _parse_options(input_text: str) -> tuple[str, Mapping[str, str]]:
    marker = "\nOptions:\n"
    if input_text.count(marker) != 1:
        raise ValueError("step-selection input must contain exactly one Options block")
    prefix, option_block = input_text.split(marker)
    lines = option_block.splitlines()
    if len(lines) != len(_OPTION_LABELS):
        raise ValueError("step-selection Options block must contain exactly four lines")
    parsed: dict[str, str] = {}
    for expected_label, line in zip(_OPTION_LABELS, lines):
        match = _OPTION_RE.fullmatch(line)
        if match is None or match.group(1) != expected_label:
            raise ValueError("step-selection options must be labeled A through D in order")
        parsed[expected_label] = match.group(2)
    return prefix, parsed


def reorder_step_options(
    input_text: str,
    answer: str,
    old_labels_by_new_label: Sequence[str],
) -> tuple[str, str, Mapping[str, str]]:
    """Reorder an observed option block and synchronously remap its answer.

    ``old_labels_by_new_label`` states which old option becomes the new A, B,
    C, and D respectively.  No option text is created or modified.
    """

    permutation = tuple(old_labels_by_new_label)
    if len(permutation) != 4 or set(permutation) != set(_OPTION_LABELS):
        raise ValueError("option permutation must contain A, B, C, and D exactly once")
    if answer not in _OPTION_LABELS:
        raise ValueError("step-selection answer must be one of A, B, C, and D")
    prefix, old_options = _parse_options(input_text)
    new_options = {
        new_label: old_options[old_label]
        for new_label, old_label in zip(_OPTION_LABELS, permutation)
    }
    old_to_new = {
        old_label: new_label
        for new_label, old_label in zip(_OPTION_LABELS, permutation)
    }
    remapped_answer = old_to_new[answer]
    option_lines = "\n".join(
        f"{label}. {new_options[label]}" for label in _OPTION_LABELS
    )
    return (
        f"{prefix}\nOptions:\n{option_lines}",
        remapped_answer,
        old_to_new,
    )


def _parse_int(value: str, *, location: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{location}: expected an integer") from exc
    if parsed < 0:
        raise ValueError(f"{location}: counts must be non-negative")
    return parsed


def _split_semicolon(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(";") if item.strip())


def _counted_attack_techniques(techniques: Iterable[str]) -> set[str]:
    """Apply the paper-count normalization to source technique tokens.

    ATT&CK identifiers start at T1001, so the upstream ``T0000`` sentinel is
    retained in source evidence and provenance but excluded from the ATT&CK
    coverage count.  Cross-domain identifiers such as Mobile T1628.003 remain
    included because they are real ATT&CK identifiers carried by the source.
    """

    return {
        technique
        for technique in techniques
        if _COUNTED_ATTACK_TECHNIQUE_RE.fullmatch(technique)
    }


def _normalize_mapping_row(
    raw: Mapping[str, str], *, source_dataset: str, line_number: int
) -> Mapping[str, Any]:
    location = f"{source_dataset} summary line {line_number}"
    if tuple(raw) != _SUMMARY_FIELDS:
        raise ValueError(
            f"{location}: summary columns must exactly match the construction schema"
        )
    scenario_id = _require_nonempty_string(raw["scenario_id"], location=location)
    techniques = _split_semicolon(raw["technique_ids"])
    tactics = _split_semicolon(raw["tactics"])
    technique_count = _parse_int(raw["technique_count"], location=location)
    tactic_count = _parse_int(raw["tactic_count"], location=location)
    if technique_count != len(techniques):
        raise ValueError(f"{location}: technique_count does not match technique_ids")
    if tactic_count != len(tactics):
        raise ValueError(f"{location}: tactic_count does not match tactics")
    mapping: dict[str, Any] = {
        "mapping_id": f"{source_dataset}:{scenario_id}",
        "source_dataset": source_dataset,
        "scenario_id": scenario_id,
        "title": raw["title"],
        "type": raw["type"],
        "platform": raw["platform"],
        "technique_count": technique_count,
        "technique_ids": list(techniques),
        "tactic_count": tactic_count,
        "tactics": list(tactics),
        "adversary_view_command_count": _parse_int(
            raw["adversary_view_command_count"], location=location
        ),
        "example_commands": raw["example_commands"],
        "log_file_counts": {
            "host": _parse_int(raw["host_log_files"], location=location),
            "network": _parse_int(raw["network_log_files"], location=location),
            "cloud": _parse_int(raw["cloud_log_files"], location=location),
            "other": _parse_int(raw["other_log_files"], location=location),
        },
        "metadata_path": raw["metadata_path"],
    }
    mapping["record_sha256"] = canonical_payload_sha256(mapping)
    return mapping


def _load_mapping_catalogs(
    paths: Sequence[Path], *, require_paper_counts: bool
) -> tuple[tuple[Mapping[str, Any], ...], Mapping[str, Any], set[str]]:
    if len(paths) != len(_SUMMARY_FILE_DATASETS):
        raise ValueError("exactly three source summary CSV files are required")
    rows: list[Mapping[str, Any]] = []
    source_counts: Counter[str] = Counter()
    techniques: set[str] = set()
    seen_ids: set[str] = set()
    observed_files: set[str] = set()
    for path in sorted(paths, key=lambda item: item.name):
        if path.name not in _SUMMARY_FILE_DATASETS:
            raise ValueError(f"unsupported summary file: {path.name}")
        if path.name in observed_files:
            raise ValueError(f"duplicate summary file: {path.name}")
        observed_files.add(path.name)
        source_dataset = _SUMMARY_FILE_DATASETS[path.name]
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != _SUMMARY_FIELDS:
                raise ValueError(f"{path.name}: unexpected CSV header")
            for line_number, raw in enumerate(reader, start=2):
                normalized = _normalize_mapping_row(
                    raw, source_dataset=source_dataset, line_number=line_number
                )
                mapping_id = str(normalized["mapping_id"])
                if mapping_id in seen_ids:
                    raise ValueError(f"duplicate mapping_id: {mapping_id}")
                seen_ids.add(mapping_id)
                source_counts[source_dataset] += 1
                techniques.update(normalized["technique_ids"])
                rows.append(normalized)
    rows.sort(key=lambda row: str(row["mapping_id"]))
    if require_paper_counts:
        if len(rows) != PAPER_MAPPING_COUNT:
            raise ValueError(
                f"paper mapping catalog must contain {PAPER_MAPPING_COUNT} rows; "
                f"observed {len(rows)}"
            )
        if dict(source_counts) != _PAPER_MAPPING_COUNTS:
            raise ValueError(
                "paper mapping source counts do not match the expected catalog"
            )
        if len(techniques) != RAW_MAPPING_TECHNIQUE_COUNT:
            raise ValueError(
                f"raw mapping catalog must contain {RAW_MAPPING_TECHNIQUE_COUNT} "
                f"unique technique tokens; observed {len(techniques)}"
            )
        counted_techniques = _counted_attack_techniques(techniques)
        excluded_tokens = techniques - counted_techniques
        if len(counted_techniques) != PAPER_TECHNIQUE_COUNT or excluded_tokens != {
            "T0000"
        }:
            raise ValueError(
                "paper technique normalization must yield 335 identifiers by "
                "excluding only the T0000 upstream sentinel"
            )
    stats_by_source: dict[str, Any] = {}
    for source_dataset in sorted(source_counts):
        source_rows = [
            row for row in rows if row["source_dataset"] == source_dataset
        ]
        source_techniques = {
            technique
            for row in source_rows
            for technique in row["technique_ids"]
        }
        stats_by_source[source_dataset] = {
            "mappings": len(source_rows),
            "reports_with_techniques": sum(
                bool(row["technique_ids"]) for row in source_rows
            ),
            "reports_without_techniques": sum(
                not row["technique_ids"] for row in source_rows
            ),
            "raw_unique_technique_count": len(source_techniques),
            "construction_used_unique_technique_count": len(
                _counted_attack_techniques(source_techniques)
            ),
        }
    counted_techniques = _counted_attack_techniques(techniques)
    statistics = {
        "by_source_dataset": stats_by_source,
        "report_log_mappings": len(rows),
        "raw_unique_technique_count": len(techniques),
        "construction_used_unique_technique_count": len(counted_techniques),
    }
    return tuple(rows), statistics, techniques


def _validate_raw_sample(
    raw: Mapping[str, Any], *, expected_task: str, location: str
) -> None:
    _require_exact_fields(raw, _RAW_SAMPLE_FIELDS, location=location)
    if raw["task"] != expected_task:
        raise ValueError(f"{location}: unexpected source task {raw['task']!r}")
    for field in _RAW_SAMPLE_FIELDS:
        _require_nonempty_string(raw[field], location=f"{location}.{field}")


def _validate_metadata(
    metadata: Mapping[str, Any], *, expected_task: str, location: str
) -> None:
    fields = set(_METADATA_COMMON_FIELDS)
    if expected_task == _COVERAGE_SOURCE_TASK:
        fields.add("false_reason")
    _require_exact_fields(metadata, fields, location=location)
    for field in (
        "sample_id",
        "task",
        "dataset",
        "scenario_id",
        "label",
    ):
        _require_nonempty_string(metadata[field], location=f"{location}.{field}")
    if metadata["task"] != expected_task:
        raise ValueError(f"{location}: metadata task mismatch")
    if metadata["dataset"] not in _LICENSE_SOURCES:
        raise ValueError(f"{location}: unsupported source dataset")
    _require_string_list(metadata["technique_ids"], location=f"{location}.technique_ids")
    _require_string_list(metadata["source_files"], location=f"{location}.source_files")
    if not isinstance(metadata["target_technique"], str):
        raise ValueError(f"{location}.target_technique: expected a string")
    if not isinstance(metadata["candidate_triples"], list) or not all(
        isinstance(item, str) and item.strip()
        for item in metadata["candidate_triples"]
    ):
        raise ValueError(f"{location}.candidate_triples: invalid array")
    if not isinstance(metadata["candidate_paths"], list) or not all(
        isinstance(item, str) and item.strip() for item in metadata["candidate_paths"]
    ):
        raise ValueError(f"{location}.candidate_paths: invalid array")
    if expected_task == _STEP_SOURCE_TASK:
        options = metadata["options"]
        if not isinstance(options, dict) or tuple(options) != _OPTION_LABELS:
            raise ValueError(f"{location}.options: expected ordered A-D option mapping")
        if not all(isinstance(value, str) and value for value in options.values()):
            raise ValueError(f"{location}.options: option text must be non-empty")
        if metadata["label"] not in _OPTION_LABELS:
            raise ValueError(f"{location}.label: invalid option label")
        if metadata["candidate_triples"] != [options[label] for label in _OPTION_LABELS]:
            raise ValueError(f"{location}: candidate triples do not match options")
        if metadata["candidate_paths"]:
            raise ValueError(f"{location}: step metadata must not contain candidate paths")
    else:
        if metadata["label"].casefold() not in {"true", "false"}:
            raise ValueError(f"{location}.label: invalid coverage label")
        if metadata["options"] != [] or metadata["candidate_triples"] != []:
            raise ValueError(f"{location}: coverage metadata has unexpected options")
        if not metadata["candidate_paths"]:
            raise ValueError(f"{location}: coverage metadata needs candidate paths")
        if not isinstance(metadata["false_reason"], str):
            raise ValueError(f"{location}.false_reason: expected a string")


def _pair_source_records(
    raw_records: Sequence[Mapping[str, Any]],
    metadata_records: Sequence[Mapping[str, Any]],
    *,
    expected_task: str,
    mapping_ids: set[str],
) -> tuple[_SourceRecord, ...]:
    if len(raw_records) != len(metadata_records):
        raise ValueError(
            f"{expected_task}: sample/metadata count mismatch "
            f"({len(raw_records)} != {len(metadata_records)})"
        )
    result = []
    seen_ids: set[str] = set()
    for index, (raw, metadata) in enumerate(
        zip(raw_records, metadata_records), start=1
    ):
        raw_location = f"{expected_task} source line {index}"
        metadata_location = f"{expected_task} metadata line {index}"
        _validate_raw_sample(raw, expected_task=expected_task, location=raw_location)
        _validate_metadata(
            metadata, expected_task=expected_task, location=metadata_location
        )
        sample_id = str(metadata["sample_id"])
        if sample_id in seen_ids:
            raise ValueError(f"duplicate source sample_id: {sample_id}")
        seen_ids.add(sample_id)
        mapping_id = f"{metadata['dataset']}:{metadata['scenario_id']}"
        if mapping_id not in mapping_ids:
            raise ValueError(
                f"{metadata_location}: scenario is absent from mapping catalog"
            )
        if raw["output"] != metadata["label"]:
            raise ValueError(f"{raw_location}: output does not match metadata label")
        dataset_line = f"\nDataset: {metadata['dataset']}\n"
        if dataset_line not in raw["input"]:
            raise ValueError(f"{raw_location}: input dataset does not match metadata")
        if expected_task == _STEP_SOURCE_TASK:
            _, parsed_options = _parse_options(str(raw["input"]))
            if parsed_options != metadata["options"]:
                raise ValueError(f"{raw_location}: input options do not match metadata")
        else:
            path_lines = "\n".join(
                f"{number}. {path}"
                for number, path in enumerate(metadata["candidate_paths"], start=1)
            )
            if not str(raw["input"]).endswith(f"Candidate paths:\n{path_lines}"):
                raise ValueError(
                    f"{raw_location}: candidate paths do not match metadata"
                )
        result.append(
            _SourceRecord(
                raw=raw,
                metadata=metadata,
                raw_sha256=canonical_payload_sha256(raw),
                metadata_sha256=canonical_payload_sha256(metadata),
                line_number=index,
            )
        )
    return tuple(result)


def _rank_digest(seed: int, namespace: str, identity: str) -> str:
    return hashlib.sha256(
        f"{seed}\0{namespace}\0{identity}".encode("utf-8")
    ).hexdigest()


def _proportional_allocations(
    group_sizes: Mapping[tuple[str, ...], int], target_count: int
) -> Mapping[tuple[str, ...], int]:
    total = sum(group_sizes.values())
    if isinstance(target_count, bool) or not isinstance(target_count, int):
        raise ValueError("target_count must be an integer")
    if target_count < 0 or target_count > total:
        raise ValueError("target_count must be between zero and the input count")
    if total == 0:
        return {}
    allocations: dict[tuple[str, ...], int] = {}
    remainders = []
    for group in sorted(group_sizes):
        numerator = group_sizes[group] * target_count
        allocation, remainder = divmod(numerator, total)
        allocations[group] = allocation
        remainders.append((remainder, group))
    remaining = target_count - sum(allocations.values())
    for _, group in sorted(remainders, key=lambda item: (-item[0], item[1]))[
        :remaining
    ]:
        allocations[group] += 1
    if sum(allocations.values()) != target_count:
        raise AssertionError("internal proportional-allocation error")
    return allocations


def deterministic_stratified_select(
    records: Sequence[Mapping[str, Any]],
    *,
    target_count: int,
    seed: int,
    strata_fields: Sequence[str] = ("dataset", "label"),
    identity_field: str = "sample_id",
) -> tuple[Mapping[str, Any], ...]:
    """Select an exact-size proportional sample with stable stratum quotas."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not strata_fields:
        raise ValueError("at least one stratum field is required")
    groups: dict[tuple[str, ...], list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    seen_identities: set[str] = set()
    for index, record in enumerate(records):
        try:
            identity = str(record[identity_field])
            group = tuple(str(record[field]) for field in strata_fields)
        except KeyError as exc:
            raise ValueError(f"stratification record lacks field {exc.args[0]!r}") from exc
        if not identity:
            raise ValueError("stratification identity must be non-empty")
        if identity in seen_identities:
            raise ValueError(f"duplicate stratification identity: {identity}")
        seen_identities.add(identity)
        groups[group].append((index, record))
    allocations = _proportional_allocations(
        {group: len(items) for group, items in groups.items()}, target_count
    )
    selected_indices: set[int] = set()
    for group, items in groups.items():
        namespace = "stratified:" + json.dumps(group, separators=(",", ":"))
        ranked = sorted(
            items,
            key=lambda item: (
                _rank_digest(seed, namespace, str(item[1][identity_field])),
                str(item[1][identity_field]),
            ),
        )
        selected_indices.update(
            index for index, _ in ranked[: allocations[group]]
        )
    return tuple(
        record for index, record in enumerate(records) if index in selected_indices
    )


def _make_sample(
    *,
    sample_id: str,
    task: str,
    instruction: str,
    input_text: str,
    output: str,
    source_dataset: str,
) -> AlpacaSample:
    payload = {
        "sample_id": sample_id,
        "task": task,
        "instruction": instruction,
        "input": input_text,
        "output": output,
        "source_dataset": source_dataset,
    }
    return AlpacaSample(**payload, record_sha256=canonical_payload_sha256(payload))


def _sample_row(sample: AlpacaSample) -> Mapping[str, Any]:
    return asdict(sample)


def _verify_sample_record_hash(sample: AlpacaSample) -> None:
    payload = asdict(sample)
    observed = payload.pop("record_sha256")
    expected = canonical_payload_sha256(payload)
    if observed != expected:
        raise ValueError(f"record hash mismatch for {sample.sample_id}")


def _provenance_base(
    source: _SourceRecord, sample: AlpacaSample, *, mapping_id: str
) -> dict[str, Any]:
    metadata = source.metadata
    return {
        "sample_id": sample.sample_id,
        "task": sample.task,
        "source_dataset": sample.source_dataset,
        "source_sample_id": metadata["sample_id"],
        "source_sample_sha256": source.raw_sha256,
        "source_line_number": source.line_number,
        "source_metadata_sha256": source.metadata_sha256,
        "mapping_id": mapping_id,
        "scenario_id": metadata["scenario_id"],
        "technique_ids": metadata["technique_ids"],
        "target_technique": metadata["target_technique"],
        "source_files": metadata["source_files"],
        "record_sha256": sample.record_sha256,
    }


def _build_step_samples(
    records: Sequence[_SourceRecord], *, target_count: int, seed: int
) -> tuple[tuple[AlpacaSample, ...], tuple[Mapping[str, Any], ...]]:
    if target_count < len(records):
        raise ValueError("step target must preserve every source step record")
    augmentation_count = target_count - len(records)
    if augmentation_count > len(records):
        raise ValueError("this corpus contract permits at most one variant per source step")
    samples: list[AlpacaSample] = []
    provenance: list[Mapping[str, Any]] = []
    for source in records:
        metadata = source.metadata
        sample = _make_sample(
            sample_id=str(metadata["sample_id"]),
            task="step_selection",
            instruction=str(source.raw["instruction"]),
            input_text=str(source.raw["input"]),
            output=str(source.raw["output"]),
            source_dataset=str(metadata["dataset"]),
        )
        samples.append(sample)
        row = _provenance_base(
            source,
            sample,
            mapping_id=f"{metadata['dataset']}:{metadata['scenario_id']}",
        )
        row["transformation"] = {
            "name": "identity",
            "old_labels_by_new_label": list(_OPTION_LABELS),
            "old_to_new_answer_labels": {
                label: label for label in _OPTION_LABELS
            },
        }
        provenance.append(row)
    ranked_sources = sorted(
        records,
        key=lambda source: (
            _rank_digest(seed, "step-augmentation", str(source.metadata["sample_id"])),
            str(source.metadata["sample_id"]),
        ),
    )
    for source in ranked_sources[:augmentation_count]:
        metadata = source.metadata
        permutation_index = int(
            _rank_digest(seed, "option-permutation", str(metadata["sample_id"])), 16
        ) % len(_NON_IDENTITY_PERMUTATIONS)
        permutation = _NON_IDENTITY_PERMUTATIONS[permutation_index]
        input_text, answer, old_to_new = reorder_step_options(
            str(source.raw["input"]), str(source.raw["output"]), permutation
        )
        permutation_name = "".join(permutation).lower()
        sample = _make_sample(
            sample_id=f"{metadata['sample_id']}-perm-{permutation_name}",
            task="step_selection",
            instruction=str(source.raw["instruction"]),
            input_text=input_text,
            output=answer,
            source_dataset=str(metadata["dataset"]),
        )
        samples.append(sample)
        row = _provenance_base(
            source,
            sample,
            mapping_id=f"{metadata['dataset']}:{metadata['scenario_id']}",
        )
        row["transformation"] = {
            "name": "option_permutation",
            "old_labels_by_new_label": list(permutation),
            "old_to_new_answer_labels": dict(old_to_new),
        }
        provenance.append(row)
    return tuple(samples), tuple(provenance)


def _build_coverage_samples(
    records: Sequence[_SourceRecord], *, target_count: int, seed: int
) -> tuple[
    tuple[AlpacaSample, ...],
    tuple[Mapping[str, Any], ...],
    Mapping[str, Any],
]:
    selection_records = [
        {
            "sample_id": source.metadata["sample_id"],
            "dataset": source.metadata["dataset"],
            "label": str(source.metadata["label"]).casefold(),
            "source_index": index,
        }
        for index, source in enumerate(records)
    ]
    selected = deterministic_stratified_select(
        selection_records, target_count=target_count, seed=seed
    )
    selected_indices = {int(row["source_index"]) for row in selected}
    samples: list[AlpacaSample] = []
    provenance: list[Mapping[str, Any]] = []
    input_groups: Counter[tuple[str, str]] = Counter()
    selected_groups: Counter[tuple[str, str]] = Counter()
    for index, source in enumerate(records):
        metadata = source.metadata
        group = (str(metadata["dataset"]), str(metadata["label"]).casefold())
        input_groups[group] += 1
        if index not in selected_indices:
            continue
        selected_groups[group] += 1
        sample = _make_sample(
            sample_id=str(metadata["sample_id"]),
            task="coverage_determination",
            instruction=str(source.raw["instruction"]),
            input_text=str(source.raw["input"]),
            output=str(source.raw["output"]),
            source_dataset=str(metadata["dataset"]),
        )
        samples.append(sample)
        row = _provenance_base(
            source,
            sample,
            mapping_id=f"{metadata['dataset']}:{metadata['scenario_id']}",
        )
        row["transformation"] = {
            "name": "proportional_stratified_selection",
            "stratum": {
                "source_dataset": group[0],
                "label": group[1],
            },
        }
        provenance.append(row)
    strata = {
        f"{source_dataset}|{label}": {
            "input": input_groups[(source_dataset, label)],
            "selected": selected_groups[(source_dataset, label)],
        }
        for source_dataset, label in sorted(input_groups)
    }
    return tuple(samples), tuple(provenance), strata


def _logical_input_descriptors(
    paths: Sequence[Path], counts: Mapping[str, int]
) -> Mapping[str, Any]:
    return {
        path.name: _file_descriptor(path, records=counts[path.name])
        for path in sorted(paths, key=lambda item: item.name)
    }


def build_instruction_corpus(
    source_dir: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    mapping_csv_paths: Optional[Sequence[Union[str, Path]]] = None,
    seed: int = DEFAULT_SEED,
    step_target: int = PAPER_STEP_SELECTION_COUNT,
    coverage_target: int = PAPER_COVERAGE_COUNT,
    evaluation_manifest: Optional[EvaluationManifest] = None,
    require_paper_counts: bool = True,
) -> CorpusBuildResult:
    """Build, validate, content-address, and atomically publish the corpus.

    Defaults enforce every paper-level count.  Tests and downstream extensions
    may set ``require_paper_counts=False`` with smaller explicit targets.
    """

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if require_paper_counts and (
        step_target != PAPER_STEP_SELECTION_COUNT
        or coverage_target != PAPER_COVERAGE_COUNT
    ):
        raise ValueError("paper-count mode requires the published task totals")
    source_root = Path(source_dir)
    output_root = Path(output_dir)
    step_path = source_root / "attack_path_step_selection.jsonl"
    coverage_path = source_root / "attack_path_coverage_determination.jsonl"
    metadata_path = source_root / "dataset_construction_metadata.jsonl"
    input_paths = (step_path, coverage_path, metadata_path)
    if mapping_csv_paths is None:
        mapping_paths = tuple(
            source_root.parent / name for name in _SUMMARY_FILE_DATASETS
        )
    else:
        mapping_paths = tuple(Path(path) for path in mapping_csv_paths)
    for path in (*input_paths, *mapping_paths):
        if not path.is_file():
            raise ValueError(f"required construction input does not exist: {path}")

    mappings, mapping_statistics, techniques = _load_mapping_catalogs(
        mapping_paths, require_paper_counts=require_paper_counts
    )
    mapping_ids = {str(row["mapping_id"]) for row in mappings}
    raw_step = _read_jsonl_objects(step_path)
    raw_coverage = _read_jsonl_objects(coverage_path)
    all_metadata = _read_jsonl_objects(metadata_path)
    step_metadata = tuple(
        row for row in all_metadata if row.get("task") == _STEP_SOURCE_TASK
    )
    coverage_metadata = tuple(
        row for row in all_metadata if row.get("task") == _COVERAGE_SOURCE_TASK
    )
    if len(step_metadata) + len(coverage_metadata) != len(all_metadata):
        raise ValueError("metadata contains an unsupported task")
    if require_paper_counts and (
        len(raw_step) != 1_496
        or len(raw_coverage) != 2_246
        or len(all_metadata) != 3_742
    ):
        raise ValueError("source snapshot counts do not match the construction contract")
    step_sources = _pair_source_records(
        raw_step,
        step_metadata,
        expected_task=_STEP_SOURCE_TASK,
        mapping_ids=mapping_ids,
    )
    coverage_sources = _pair_source_records(
        raw_coverage,
        coverage_metadata,
        expected_task=_COVERAGE_SOURCE_TASK,
        mapping_ids=mapping_ids,
    )
    source_techniques = {
        technique
        for source in (*step_sources, *coverage_sources)
        for technique in source.metadata["technique_ids"]
    }
    construction_techniques = _counted_attack_techniques(source_techniques)
    catalog_construction_techniques = _counted_attack_techniques(techniques)
    if require_paper_counts and (
        len(source_techniques) != RAW_MAPPING_TECHNIQUE_COUNT
        or len(construction_techniques) != PAPER_TECHNIQUE_COUNT
        or construction_techniques != catalog_construction_techniques
    ):
        raise ValueError(
            "source records do not cover the normalized 335-technique catalog"
        )
    step_samples, step_provenance = _build_step_samples(
        step_sources, target_count=step_target, seed=seed
    )
    coverage_samples, coverage_provenance, strata = _build_coverage_samples(
        coverage_sources, target_count=coverage_target, seed=seed
    )
    samples = step_samples + coverage_samples
    provenance = step_provenance + coverage_provenance
    if len(provenance) != len(samples):
        raise AssertionError("internal provenance cardinality error")
    validation = validate_paper_corpus(
        samples,
        require_paper_counts=require_paper_counts,
        evaluation_manifest=evaluation_manifest,
    )
    for sample in samples:
        _verify_sample_record_hash(sample)

    corpus_output = output_root / "attackweaver_instruction_corpus.jsonl"
    provenance_output = output_root / "corpus_provenance.jsonl"
    mappings_output = output_root / "report_log_mappings.jsonl"
    manifest_output = output_root / "corpus_manifest.json"
    _atomic_write(corpus_output, _jsonl_bytes(_sample_row(sample) for sample in samples))
    _atomic_write(provenance_output, _jsonl_bytes(provenance))
    _atomic_write(mappings_output, _jsonl_bytes(mappings))

    reloaded = load_jsonl(corpus_output)
    reloaded_validation = validate_paper_corpus(
        reloaded,
        require_paper_counts=require_paper_counts,
        evaluation_manifest=evaluation_manifest,
    )
    if reloaded_validation != validation:
        raise ValueError("written corpus validation differs from in-memory validation")
    for sample in reloaded:
        _verify_sample_record_hash(sample)

    input_record_counts = {
        step_path.name: len(raw_step),
        coverage_path.name: len(raw_coverage),
        metadata_path.name: len(all_metadata),
        **{
            path.name: _PAPER_MAPPING_COUNTS[_SUMMARY_FILE_DATASETS[path.name]]
            if require_paper_counts
            else sum(
                row["source_dataset"] == _SUMMARY_FILE_DATASETS[path.name]
                for row in mappings
            )
            for path in mapping_paths
        },
    }
    manifest: dict[str, Any] = {
        "artifact": "AttackWeaver paper-aligned instruction corpus",
        "algorithm_version": ALGORITHM_VERSION,
        "seed": seed,
        "counts": validation["counts"],
        "total": validation["total"],
        "canonical_corpus_sha256": validation["sha256"],
        "construction": {
            "step_selection": {
                "source_records_preserved": len(step_sources),
                "option_permutation_variants": step_target - len(step_sources),
                "output_records": len(step_samples),
            },
            "coverage_determination": {
                "source_records": len(coverage_sources),
                "output_records": len(coverage_samples),
                "stratification": "source_dataset x label",
                "strata": strata,
            },
        },
        "leakage_validation": {
            "evaluation_source_families": [
                "atlas",
                "darpa-e3",
                "darpa-e5",
                "optc",
            ],
            "source_overlap_count": 0,
            "explicit_evaluation_manifest": evaluation_manifest is not None,
        },
        "mapping_catalog": mapping_statistics,
        "raw_unique_technique_count": len(techniques),
        "construction_used_unique_technique_count": len(construction_techniques),
        "technique_normalization": {
            "inclusion_rule": "^T[1-9][0-9]{3}(?:\\.[0-9]{3})?$",
            "excluded_source_tokens": [
                {
                    "technique_id": technique,
                    "reason": (
                        "upstream non-ATT&CK sentinel retained verbatim in source "
                        "records and provenance but excluded from technique coverage"
                    ),
                    "source_record_references": sum(
                        technique in source.metadata["technique_ids"]
                        for source in (*step_sources, *coverage_sources)
                    ),
                }
                for technique in sorted(source_techniques - construction_techniques)
            ],
            "retained_cross_domain_identifiers": [
                {
                    "technique_id": "T1628.003",
                    "domain": "MITRE ATT&CK Mobile",
                    "name": "Hide Artifacts: Conceal Multimedia Files",
                    "authority": "https://attack.mitre.org/techniques/T1628/003/",
                }
            ]
            if "T1628.003" in construction_techniques
            else [],
            "preservation_policy": (
                "source evidence is never rewritten or discarded; normalization "
                "changes only the reported ATT&CK coverage count"
            ),
        },
        "license_sources": [
            {
                "source_dataset": source_dataset,
                **_LICENSE_SOURCES[source_dataset],
            }
            for source_dataset in sorted(_LICENSE_SOURCES)
        ],
        "inputs": _logical_input_descriptors(
            (*input_paths, *mapping_paths), input_record_counts
        ),
        "outputs": {
            corpus_output.name: _file_descriptor(
                corpus_output, records=len(samples)
            ),
            provenance_output.name: _file_descriptor(
                provenance_output, records=len(provenance)
            ),
            mappings_output.name: _file_descriptor(
                mappings_output, records=len(mappings)
            ),
        },
    }
    if evaluation_manifest is not None:
        manifest["evaluation_manifest"] = validation["evaluation_manifest"]
    _atomic_write(
        manifest_output,
        json.dumps(
            manifest, ensure_ascii=False, indent=2, sort_keys=True
        ).encode("utf-8")
        + b"\n",
    )
    return CorpusBuildResult(
        corpus_path=corpus_output,
        provenance_path=provenance_output,
        mapping_path=mappings_output,
        manifest_path=manifest_output,
        manifest=manifest,
    )
