"""Raw-log-grounded instruction-corpus materialization.

The historical :mod:`attackweaver.corpus` builder is a deterministic
construction scaffold.  This module defines the stricter evidence contract
needed by the paper: every candidate triple and every path step resolves to
one or more normalized audit events, byte-addressed records in immutable raw
logs, and an edge in a content-addressed canonical graph.

The materializer is deliberately fail-closed.  It never synthesizes missing
records, graph edges, report spans, review evidence, or evaluation exclusions.
Development-sized fixtures are supported for pipeline verification, but only
an exact 2,788/1,127 build with a 26-scenario exclusion manifest is labelled a
paper-count materialization.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from .graph import CanonicalEdge, CanonicalGraph
from .lora import AlpacaSample, canonicalize_source_id, load_jsonl
from .query import canonical_graph_from_dict, canonical_graph_sha256


BUILD_SPEC_VERSION = "attackweaver-corpus-v2-build-spec-v1"
EVALUATION_MANIFEST_VERSION = (
    "attackweaver-corpus-v2-evaluation-exclusion-v1"
)
NORMALIZED_EVENT_VERSION = "attackweaver-corpus-v2-normalized-event-v1"
CONSTRUCTION_RECORD_VERSION = "attackweaver-corpus-v2-construction-record-v1"
PROVENANCE_VERSION = "attackweaver-corpus-v2-provenance-v1"
MANIFEST_VERSION = "attackweaver-corpus-v2-manifest-v1"
EDGE_ID_VERSION = "attackweaver-canonical-edge-id-v1"

PAPER_STEP_SELECTION_COUNT = 2_788
PAPER_COVERAGE_COUNT = 1_127
PAPER_TOTAL_COUNT = PAPER_STEP_SELECTION_COUNT + PAPER_COVERAGE_COUNT
PAPER_EVALUATION_SCENARIO_COUNT = 26

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_OPTION_LABELS = ("A", "B", "C", "D")

_SPEC_FIELDS = {
    "format_version",
    "raw_sources",
    "reports",
    "canonical_graphs",
    "normalized_events",
    "records",
}
_RAW_SOURCE_FIELDS = {
    "source_id",
    "source_dataset",
    "path",
    "file_sha256",
    "snapshot_manifest_path",
    "raw_log_snapshot_sha256",
    "window",
    "window_sha256",
}
_WINDOW_FIELDS = {
    "byte_start",
    "byte_end",
    "start_timestamp",
    "end_timestamp",
    "timezone",
}
_REPORT_FIELDS = {
    "report_id",
    "source_dataset",
    "path",
    "file_sha256",
}
_GRAPH_FIELDS = {
    "graph_id",
    "source_dataset",
    "path",
    "file_sha256",
    "graph_sha256",
}
_FILE_REF_FIELDS = {"path", "file_sha256"}
_NORMALIZED_EVENT_FIELDS = {
    "format_version",
    "normalized_event_id",
    "raw_source_id",
    "raw_record_id",
    "byte_span",
    "raw_record_sha256",
    "canonical_graph_id",
    "canonical_edge_id",
}
_BYTE_SPAN_FIELDS = {"start", "end"}
_CONSTRUCTION_RECORD_FIELDS = {
    "format_version",
    "sample",
    "report_evidence",
    "canonical_graph_id",
    "technique_ids",
    "candidate_triples",
    "candidate_paths",
    "selection_options",
}
_SAMPLE_FIELDS = {
    "sample_id",
    "task",
    "instruction",
    "input",
    "output",
    "source_dataset",
}
_REPORT_EVIDENCE_FIELDS = {"report_id", "byte_span", "span_sha256"}
_CANDIDATE_TRIPLE_FIELDS = {
    "candidate_id",
    "canonical_edge_id",
    "normalized_event_ids",
}
_CANDIDATE_PATH_FIELDS = {"candidate_path_id", "steps"}
_PATH_STEP_FIELDS = {
    "canonical_edge_id",
    "direction",
    "normalized_event_ids",
}
_EVALUATION_FIELDS = {"format_version", "scenarios"}
_EVALUATION_SCENARIO_FIELDS = {
    "scenario_id",
    "source_ids",
    "report_sha256",
    "raw_log_snapshot_sha256",
    "raw_file_sha256",
    "raw_record_sha256",
    "raw_window_sha256",
    "canonical_graph_sha256",
    "query_artifact_sha256",
    "instruction_record_sha256",
}
_EVALUATION_HASH_FIELDS = tuple(
    sorted(
        _EVALUATION_SCENARIO_FIELDS
        - {"scenario_id", "source_ids"}
    )
)
_OUTPUT_MANIFEST_FIELDS = {
    "format_version",
    "artifact",
    "materialization_status",
    "paper_count_claim",
    "counts",
    "total",
    "evidence_requirements",
    "evaluation_exclusion",
    "inputs",
    "outputs",
}


@dataclass(frozen=True)
class CorpusV2BuildResult:
    """Files emitted by one successful raw-log-grounded build."""

    corpus_path: Path
    provenance_path: Path
    manifest_path: Path
    manifest_sha256_path: Path
    manifest: Mapping[str, Any]


@dataclass(frozen=True)
class _RawSource:
    source_id: str
    source_dataset: str
    path: Path
    file_sha256: str
    raw_log_snapshot_sha256: str
    window: Mapping[str, Any]
    window_sha256: str


@dataclass(frozen=True)
class _Report:
    report_id: str
    source_dataset: str
    path: Path
    file_sha256: str


@dataclass(frozen=True)
class _Graph:
    graph_id: str
    source_dataset: str
    path: Path
    file_sha256: str
    graph_sha256: str
    graph: CanonicalGraph
    edge_by_id: Mapping[str, CanonicalEdge]


@dataclass(frozen=True)
class _NormalizedEvent:
    normalized_event_id: str
    raw_source: _RawSource
    raw_record_id: str
    byte_span: Mapping[str, int]
    raw_record_sha256: str
    graph: _Graph
    canonical_edge_id: str


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_object(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _load_json_object(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant {value}")
            ),
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return payload


def _load_jsonl_objects(path: Path) -> tuple[Mapping[str, Any], ...]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: blank JSONL line")
            try:
                payload = json.loads(
                    line,
                    object_pairs_hook=_unique_object,
                    parse_constant=lambda value: (_ for _ in ()).throw(
                        ValueError(f"non-finite JSON constant {value}")
                    ),
                )
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(payload, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(payload)
    return tuple(rows)


def _exact_fields(
    payload: Any, expected: set[str], *, location: str
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{location}: expected a JSON object")
    observed = set(payload)
    if observed != expected:
        raise ValueError(
            f"{location}: schema mismatch; "
            f"missing={sorted(expected - observed)}, "
            f"extra={sorted(observed - expected)}"
        )
    return payload


def _nonempty(value: Any, *, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: expected non-empty text")
    return value.strip()


def _sha256(value: Any, *, location: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{location}: expected lowercase SHA-256 hex")
    return value


def _nonnegative_int(value: Any, *, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{location}: expected a non-negative integer")
    return value


def _string_list(
    value: Any, *, location: str, allow_empty: bool = False
) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{location}: expected an array")
    result = tuple(
        _nonempty(item, location=f"{location}[{index}]")
        for index, item in enumerate(value)
    )
    if not allow_empty and not result:
        raise ValueError(f"{location}: expected at least one value")
    if len(result) != len(set(result)):
        raise ValueError(f"{location}: duplicate values are forbidden")
    return result


def _hash_list(value: Any, *, location: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{location}: expected an array")
    result = tuple(
        _sha256(item, location=f"{location}[{index}]")
        for index, item in enumerate(value)
    )
    if len(result) != len(set(result)):
        raise ValueError(f"{location}: duplicate hashes are forbidden")
    return result


def _byte_span(value: Any, *, location: str) -> Mapping[str, int]:
    raw = _exact_fields(value, _BYTE_SPAN_FIELDS, location=location)
    start = _nonnegative_int(raw["start"], location=f"{location}.start")
    end = _nonnegative_int(raw["end"], location=f"{location}.end")
    if end <= start:
        raise ValueError(f"{location}: end must be greater than start")
    return {"start": start, "end": end}


def _resolve_file(base: Path, value: Any, *, location: str) -> Path:
    relative = Path(_nonempty(value, location=location))
    path = relative if relative.is_absolute() else base / relative
    if not path.is_file():
        raise ValueError(f"{location}: file does not exist: {path}")
    return path


def _verify_file(path: Path, expected: Any, *, location: str) -> str:
    expected_hash = _sha256(expected, location=location)
    observed_hash = _file_sha256(path)
    if observed_hash != expected_hash:
        raise ValueError(
            f"{location}: file hash mismatch for {path.name}; "
            f"expected {expected_hash}, observed {observed_hash}"
        )
    return observed_hash


def canonical_edge_id(edge_or_head: Any, relation: Any = None, tail: Any = None) -> str:
    """Return the v2 content identity of one canonical graph edge."""

    if isinstance(edge_or_head, CanonicalEdge):
        head = edge_or_head.head
        relation_value = edge_or_head.relation
        tail_value = edge_or_head.tail
    else:
        head = edge_or_head
        relation_value = relation
        tail_value = tail
    for name, value in (
        ("head", head),
        ("relation", relation_value),
        ("tail", tail_value),
    ):
        _nonempty(value, location=f"canonical edge {name}")
    return _canonical_sha256(
        {
            "format_version": EDGE_ID_VERSION,
            "head": head,
            "relation": relation_value,
            "tail": tail_value,
        }
    )


def raw_window_sha256(file_sha256: str, window: Mapping[str, Any]) -> str:
    """Hash an exact byte/time window within one immutable raw-log file."""

    file_hash = _sha256(file_sha256, location="raw window file_sha256")
    raw = _exact_fields(window, _WINDOW_FIELDS, location="raw window")
    start = _nonnegative_int(raw["byte_start"], location="raw window.byte_start")
    end = _nonnegative_int(raw["byte_end"], location="raw window.byte_end")
    if end <= start:
        raise ValueError("raw window.byte_end must be greater than byte_start")
    timezone = _nonempty(raw["timezone"], location="raw window.timezone")
    for name in ("start_timestamp", "end_timestamp"):
        if raw[name] is not None and not isinstance(raw[name], (str, int, float)):
            raise ValueError(f"raw window.{name}: expected scalar or null")
        if isinstance(raw[name], bool):
            raise ValueError(f"raw window.{name}: booleans are invalid")
    normalized = {
        "byte_start": start,
        "byte_end": end,
        "start_timestamp": raw["start_timestamp"],
        "end_timestamp": raw["end_timestamp"],
        "timezone": timezone,
    }
    return _canonical_sha256(
        {
            "format_version": "attackweaver-raw-log-window-v1",
            "file_sha256": file_hash,
            "window": normalized,
        }
    )


def _load_raw_sources(
    rows: Any, *, base: Path
) -> Mapping[str, _RawSource]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("build spec.raw_sources must be a non-empty array")
    result: dict[str, _RawSource] = {}
    for index, value in enumerate(rows):
        location = f"build spec.raw_sources[{index}]"
        row = _exact_fields(value, _RAW_SOURCE_FIELDS, location=location)
        source_id = _nonempty(row["source_id"], location=f"{location}.source_id")
        if source_id in result:
            raise ValueError(f"{location}: duplicate source_id {source_id!r}")
        source_dataset = _nonempty(
            row["source_dataset"], location=f"{location}.source_dataset"
        )
        path = _resolve_file(base, row["path"], location=f"{location}.path")
        file_hash = _verify_file(
            path, row["file_sha256"], location=f"{location}.file_sha256"
        )
        snapshot_manifest = _resolve_file(
            base,
            row["snapshot_manifest_path"],
            location=f"{location}.snapshot_manifest_path",
        )
        snapshot_hash = _verify_file(
            snapshot_manifest,
            row["raw_log_snapshot_sha256"],
            location=f"{location}.raw_log_snapshot_sha256",
        )
        window = _exact_fields(
            row["window"], _WINDOW_FIELDS, location=f"{location}.window"
        )
        byte_start = _nonnegative_int(
            window["byte_start"], location=f"{location}.window.byte_start"
        )
        byte_end = _nonnegative_int(
            window["byte_end"], location=f"{location}.window.byte_end"
        )
        if byte_end <= byte_start or byte_end > path.stat().st_size:
            raise ValueError(f"{location}.window: invalid raw-file byte range")
        normalized_window = {
            "byte_start": byte_start,
            "byte_end": byte_end,
            "start_timestamp": window["start_timestamp"],
            "end_timestamp": window["end_timestamp"],
            "timezone": _nonempty(
                window["timezone"], location=f"{location}.window.timezone"
            ),
        }
        expected_window_hash = raw_window_sha256(file_hash, normalized_window)
        observed_window_hash = _sha256(
            row["window_sha256"], location=f"{location}.window_sha256"
        )
        if expected_window_hash != observed_window_hash:
            raise ValueError(f"{location}.window_sha256: contract hash mismatch")
        result[source_id] = _RawSource(
            source_id=source_id,
            source_dataset=source_dataset,
            path=path,
            file_sha256=file_hash,
            raw_log_snapshot_sha256=snapshot_hash,
            window=normalized_window,
            window_sha256=observed_window_hash,
        )
    return result


def _load_reports(rows: Any, *, base: Path) -> Mapping[str, _Report]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("build spec.reports must be a non-empty array")
    result: dict[str, _Report] = {}
    for index, value in enumerate(rows):
        location = f"build spec.reports[{index}]"
        row = _exact_fields(value, _REPORT_FIELDS, location=location)
        report_id = _nonempty(row["report_id"], location=f"{location}.report_id")
        if report_id in result:
            raise ValueError(f"{location}: duplicate report_id {report_id!r}")
        path = _resolve_file(base, row["path"], location=f"{location}.path")
        result[report_id] = _Report(
            report_id=report_id,
            source_dataset=_nonempty(
                row["source_dataset"], location=f"{location}.source_dataset"
            ),
            path=path,
            file_sha256=_verify_file(
                path,
                row["file_sha256"],
                location=f"{location}.file_sha256",
            ),
        )
    return result


def _load_graphs(rows: Any, *, base: Path) -> Mapping[str, _Graph]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("build spec.canonical_graphs must be a non-empty array")
    result: dict[str, _Graph] = {}
    for index, value in enumerate(rows):
        location = f"build spec.canonical_graphs[{index}]"
        row = _exact_fields(value, _GRAPH_FIELDS, location=location)
        graph_id = _nonempty(row["graph_id"], location=f"{location}.graph_id")
        if graph_id in result:
            raise ValueError(f"{location}: duplicate graph_id {graph_id!r}")
        path = _resolve_file(base, row["path"], location=f"{location}.path")
        file_hash = _verify_file(
            path, row["file_sha256"], location=f"{location}.file_sha256"
        )
        graph = canonical_graph_from_dict(_load_json_object(path))
        graph_hash = canonical_graph_sha256(graph)
        expected_graph_hash = _sha256(
            row["graph_sha256"], location=f"{location}.graph_sha256"
        )
        if graph_hash != expected_graph_hash:
            raise ValueError(f"{location}.graph_sha256: canonical hash mismatch")
        edge_by_id = {canonical_edge_id(edge): edge for edge in graph.edges}
        if len(edge_by_id) != len(graph.edges):
            raise ValueError(f"{location}: canonical edge identity collision")
        result[graph_id] = _Graph(
            graph_id=graph_id,
            source_dataset=_nonempty(
                row["source_dataset"], location=f"{location}.source_dataset"
            ),
            path=path,
            file_sha256=file_hash,
            graph_sha256=graph_hash,
            graph=graph,
            edge_by_id=edge_by_id,
        )
    return result


def _load_file_ref(value: Any, *, base: Path, location: str) -> Path:
    row = _exact_fields(value, _FILE_REF_FIELDS, location=location)
    path = _resolve_file(base, row["path"], location=f"{location}.path")
    _verify_file(path, row["file_sha256"], location=f"{location}.file_sha256")
    return path


def _load_normalized_events(
    path: Path,
    *,
    raw_sources: Mapping[str, _RawSource],
    graphs: Mapping[str, _Graph],
) -> Mapping[str, _NormalizedEvent]:
    result: dict[str, _NormalizedEvent] = {}
    for index, value in enumerate(_load_jsonl_objects(path), start=1):
        location = f"{path.name}:{index}"
        row = _exact_fields(value, _NORMALIZED_EVENT_FIELDS, location=location)
        if row["format_version"] != NORMALIZED_EVENT_VERSION:
            raise ValueError(f"{location}: unsupported normalized-event version")
        event_id = _nonempty(
            row["normalized_event_id"],
            location=f"{location}.normalized_event_id",
        )
        if event_id in result:
            raise ValueError(f"{location}: duplicate normalized_event_id {event_id!r}")
        source_id = _nonempty(
            row["raw_source_id"], location=f"{location}.raw_source_id"
        )
        graph_id = _nonempty(
            row["canonical_graph_id"],
            location=f"{location}.canonical_graph_id",
        )
        if source_id not in raw_sources:
            raise ValueError(f"{location}: unknown raw_source_id {source_id!r}")
        if graph_id not in graphs:
            raise ValueError(f"{location}: unknown canonical_graph_id {graph_id!r}")
        source = raw_sources[source_id]
        graph = graphs[graph_id]
        if source.source_dataset != graph.source_dataset:
            raise ValueError(f"{location}: raw source and graph datasets differ")
        edge_id = _sha256(
            row["canonical_edge_id"],
            location=f"{location}.canonical_edge_id",
        )
        if edge_id not in graph.edge_by_id:
            raise ValueError(f"{location}: canonical edge is absent from graph")
        span = _byte_span(row["byte_span"], location=f"{location}.byte_span")
        window_start = int(source.window["byte_start"])
        window_end = int(source.window["byte_end"])
        if span["start"] < window_start or span["end"] > window_end:
            raise ValueError(f"{location}: record byte span is outside source window")
        with source.path.open("rb") as handle:
            handle.seek(span["start"])
            record_bytes = handle.read(span["end"] - span["start"])
        record_hash = hashlib.sha256(record_bytes).hexdigest()
        expected_record_hash = _sha256(
            row["raw_record_sha256"],
            location=f"{location}.raw_record_sha256",
        )
        if record_hash != expected_record_hash:
            raise ValueError(f"{location}: raw-record byte hash mismatch")
        result[event_id] = _NormalizedEvent(
            normalized_event_id=event_id,
            raw_source=source,
            raw_record_id=_nonempty(
                row["raw_record_id"], location=f"{location}.raw_record_id"
            ),
            byte_span=span,
            raw_record_sha256=record_hash,
            graph=graph,
            canonical_edge_id=edge_id,
        )
    if not result:
        raise ValueError("normalized event index must contain at least one row")
    return result


def load_evaluation_exclusion_manifest_v2(
    path: Path, *, require_paper_scenarios: bool = True
) -> Mapping[str, Any]:
    """Load the exact held-out evaluation evidence manifest."""

    payload = _exact_fields(
        _load_json_object(path), _EVALUATION_FIELDS, location="evaluation manifest"
    )
    if payload["format_version"] != EVALUATION_MANIFEST_VERSION:
        raise ValueError("unsupported corpus-v2 evaluation manifest version")
    scenarios = payload["scenarios"]
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("evaluation manifest.scenarios must be a non-empty array")
    normalized = []
    scenario_ids: set[str] = set()
    for index, value in enumerate(scenarios):
        location = f"evaluation manifest.scenarios[{index}]"
        row = _exact_fields(
            value, _EVALUATION_SCENARIO_FIELDS, location=location
        )
        scenario_id = _nonempty(
            row["scenario_id"], location=f"{location}.scenario_id"
        )
        if scenario_id in scenario_ids:
            raise ValueError(f"{location}: duplicate scenario_id {scenario_id!r}")
        scenario_ids.add(scenario_id)
        source_ids = tuple(
            sorted(
                canonicalize_source_id(value)
                for value in _string_list(
                    row["source_ids"], location=f"{location}.source_ids"
                )
            )
        )
        hashes = {
            field: tuple(
                sorted(_hash_list(row[field], location=f"{location}.{field}"))
            )
            for field in _EVALUATION_HASH_FIELDS
        }
        if require_paper_scenarios:
            for field in (
                "report_sha256",
                "raw_log_snapshot_sha256",
                "raw_file_sha256",
                "raw_window_sha256",
                "canonical_graph_sha256",
                "query_artifact_sha256",
            ):
                if not hashes[field]:
                    raise ValueError(
                        f"{location}.{field}: paper manifest requires evidence"
                    )
        normalized.append(
            {
                "scenario_id": scenario_id,
                "source_ids": list(source_ids),
                **{field: list(hashes[field]) for field in _EVALUATION_HASH_FIELDS},
            }
        )
    if require_paper_scenarios and len(normalized) != PAPER_EVALUATION_SCENARIO_COUNT:
        raise ValueError(
            "paper evaluation exclusion manifest must contain exactly "
            f"{PAPER_EVALUATION_SCENARIO_COUNT} scenarios; observed {len(normalized)}"
        )
    return {
        "format_version": EVALUATION_MANIFEST_VERSION,
        "scenarios": normalized,
    }


def _evaluation_sets(manifest: Mapping[str, Any]) -> Mapping[str, set[str]]:
    sets: dict[str, set[str]] = {
        "source_ids": set(),
        **{field: set() for field in _EVALUATION_HASH_FIELDS},
    }
    for row in manifest["scenarios"]:
        sets["source_ids"].update(row["source_ids"])
        for field in _EVALUATION_HASH_FIELDS:
            sets[field].update(row[field])
    return sets


def _event_binding(event: _NormalizedEvent) -> Mapping[str, Any]:
    return {
        "normalized_event_id": event.normalized_event_id,
        "raw_source_id": event.raw_source.source_id,
        "raw_record_id": event.raw_record_id,
        "byte_span": dict(event.byte_span),
        "raw_record_sha256": event.raw_record_sha256,
        "raw_file_sha256": event.raw_source.file_sha256,
        "raw_log_snapshot_sha256": event.raw_source.raw_log_snapshot_sha256,
        "raw_window_sha256": event.raw_source.window_sha256,
        "canonical_graph_id": event.graph.graph_id,
        "canonical_graph_sha256": event.graph.graph_sha256,
        "canonical_edge_id": event.canonical_edge_id,
    }


def _resolve_event_ids(
    value: Any,
    *,
    events: Mapping[str, _NormalizedEvent],
    graph: _Graph,
    edge_id: str,
    location: str,
) -> tuple[_NormalizedEvent, ...]:
    event_ids = _string_list(value, location=location)
    resolved = []
    for event_id in event_ids:
        event = events.get(event_id)
        if event is None:
            raise ValueError(f"{location}: unknown normalized event {event_id!r}")
        if event.graph.graph_id != graph.graph_id:
            raise ValueError(f"{location}: normalized event belongs to another graph")
        if event.canonical_edge_id != edge_id:
            raise ValueError(f"{location}: event-to-canonical-edge mismatch")
        resolved.append(event)
    return tuple(resolved)


def _validate_sample(value: Any, *, location: str) -> AlpacaSample:
    row = _exact_fields(value, _SAMPLE_FIELDS, location=location)
    try:
        return AlpacaSample(**dict(row))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{location}: {exc}") from exc


def _sample_payload(sample: AlpacaSample) -> Mapping[str, Any]:
    row = asdict(sample)
    row.pop("record_sha256", None)
    row["record_sha256"] = _canonical_sha256(row)
    return row


def _build_record(
    row: Mapping[str, Any],
    *,
    location: str,
    reports: Mapping[str, _Report],
    graphs: Mapping[str, _Graph],
    events: Mapping[str, _NormalizedEvent],
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, set[str]]]:
    raw = _exact_fields(row, _CONSTRUCTION_RECORD_FIELDS, location=location)
    if raw["format_version"] != CONSTRUCTION_RECORD_VERSION:
        raise ValueError(f"{location}: unsupported construction-record version")
    sample = _validate_sample(raw["sample"], location=f"{location}.sample")
    sample_row = _sample_payload(sample)
    graph_id = _nonempty(
        raw["canonical_graph_id"], location=f"{location}.canonical_graph_id"
    )
    graph = graphs.get(graph_id)
    if graph is None:
        raise ValueError(f"{location}: unknown canonical_graph_id {graph_id!r}")
    if graph.source_dataset != sample.source_dataset:
        raise ValueError(f"{location}: sample and graph datasets differ")

    report_evidence = _exact_fields(
        raw["report_evidence"],
        _REPORT_EVIDENCE_FIELDS,
        location=f"{location}.report_evidence",
    )
    report_id = _nonempty(
        report_evidence["report_id"],
        location=f"{location}.report_evidence.report_id",
    )
    report = reports.get(report_id)
    if report is None:
        raise ValueError(f"{location}: unknown report_id {report_id!r}")
    if report.source_dataset != sample.source_dataset:
        raise ValueError(f"{location}: sample and report datasets differ")
    report_span = _byte_span(
        report_evidence["byte_span"],
        location=f"{location}.report_evidence.byte_span",
    )
    if report_span["end"] > report.path.stat().st_size:
        raise ValueError(f"{location}: report span exceeds report file")
    with report.path.open("rb") as handle:
        handle.seek(report_span["start"])
        report_bytes = handle.read(report_span["end"] - report_span["start"])
    span_hash = hashlib.sha256(report_bytes).hexdigest()
    if span_hash != _sha256(
        report_evidence["span_sha256"],
        location=f"{location}.report_evidence.span_sha256",
    ):
        raise ValueError(f"{location}: report span hash mismatch")

    technique_ids = _string_list(
        raw["technique_ids"], location=f"{location}.technique_ids"
    )
    raw_triples = raw["candidate_triples"]
    if not isinstance(raw_triples, list):
        raise ValueError(f"{location}.candidate_triples: expected an array")
    triples = []
    candidate_ids: set[str] = set()
    used_events: list[_NormalizedEvent] = []
    for index, value in enumerate(raw_triples):
        triple_location = f"{location}.candidate_triples[{index}]"
        triple = _exact_fields(
            value, _CANDIDATE_TRIPLE_FIELDS, location=triple_location
        )
        candidate_id = _nonempty(
            triple["candidate_id"], location=f"{triple_location}.candidate_id"
        )
        if candidate_id in candidate_ids:
            raise ValueError(f"{triple_location}: duplicate candidate_id")
        candidate_ids.add(candidate_id)
        edge_id = _sha256(
            triple["canonical_edge_id"],
            location=f"{triple_location}.canonical_edge_id",
        )
        edge = graph.edge_by_id.get(edge_id)
        if edge is None:
            raise ValueError(f"{triple_location}: edge is absent from canonical graph")
        resolved = _resolve_event_ids(
            triple["normalized_event_ids"],
            events=events,
            graph=graph,
            edge_id=edge_id,
            location=f"{triple_location}.normalized_event_ids",
        )
        used_events.extend(resolved)
        triples.append(
            {
                "candidate_id": candidate_id,
                "canonical_edge_id": edge_id,
                "head": edge.head,
                "relation": edge.relation,
                "tail": edge.tail,
                "evidence": [_event_binding(event) for event in resolved],
            }
        )

    raw_paths = raw["candidate_paths"]
    if not isinstance(raw_paths, list):
        raise ValueError(f"{location}.candidate_paths: expected an array")
    paths = []
    path_ids: set[str] = set()
    for path_index, value in enumerate(raw_paths):
        path_location = f"{location}.candidate_paths[{path_index}]"
        path = _exact_fields(value, _CANDIDATE_PATH_FIELDS, location=path_location)
        path_id = _nonempty(
            path["candidate_path_id"],
            location=f"{path_location}.candidate_path_id",
        )
        if path_id in path_ids:
            raise ValueError(f"{path_location}: duplicate candidate_path_id")
        path_ids.add(path_id)
        raw_steps = path["steps"]
        if not isinstance(raw_steps, list) or not raw_steps:
            raise ValueError(f"{path_location}.steps: expected a non-empty array")
        steps = []
        previous_exit: Optional[str] = None
        path_events: list[_NormalizedEvent] = []
        for step_index, value in enumerate(raw_steps):
            step_location = f"{path_location}.steps[{step_index}]"
            step = _exact_fields(value, _PATH_STEP_FIELDS, location=step_location)
            edge_id = _sha256(
                step["canonical_edge_id"],
                location=f"{step_location}.canonical_edge_id",
            )
            edge = graph.edge_by_id.get(edge_id)
            if edge is None:
                raise ValueError(f"{step_location}: edge is absent from graph")
            direction = _nonempty(
                step["direction"], location=f"{step_location}.direction"
            )
            if direction not in {"forward", "reverse"}:
                raise ValueError(
                    f"{step_location}.direction: expected 'forward' or 'reverse'"
                )
            entry, exit_node = (
                (edge.head, edge.tail)
                if direction == "forward"
                else (edge.tail, edge.head)
            )
            if previous_exit is not None and previous_exit != entry:
                raise ValueError(
                    f"{step_location}: path is not contiguous in traversal order"
                )
            previous_exit = exit_node
            resolved = _resolve_event_ids(
                step["normalized_event_ids"],
                events=events,
                graph=graph,
                edge_id=edge_id,
                location=f"{step_location}.normalized_event_ids",
            )
            path_events.extend(resolved)
            used_events.extend(resolved)
            steps.append(
                {
                    "canonical_edge_id": edge_id,
                    "head": edge.head,
                    "relation": edge.relation,
                    "tail": edge.tail,
                    "direction": direction,
                    "traversal_entry": entry,
                    "traversal_exit": exit_node,
                    "evidence": [_event_binding(event) for event in resolved],
                }
            )
        bindings = [_event_binding(event) for event in path_events]
        paths.append(
            {
                "candidate_path_id": path_id,
                "steps": steps,
                "binding_summary": {
                    "raw_log_snapshot_sha256": sorted(
                        {item["raw_log_snapshot_sha256"] for item in bindings}
                    ),
                    "raw_record_ids": sorted(
                        {
                            f"{item['raw_source_id']}:{item['raw_record_id']}"
                            for item in bindings
                        }
                    ),
                    "byte_spans": sorted(
                        {
                            (
                                item["raw_source_id"],
                                item["byte_span"]["start"],
                                item["byte_span"]["end"],
                            )
                            for item in bindings
                        }
                    ),
                    "normalized_event_ids": sorted(
                        {item["normalized_event_id"] for item in bindings}
                    ),
                    "canonical_edge_ids": [
                        step["canonical_edge_id"] for step in steps
                    ],
                },
            }
        )

    selection_options = raw["selection_options"]
    if sample.task == "step_selection":
        if not triples:
            raise ValueError(f"{location}: step-selection needs candidate triples")
        options = _exact_fields(
            selection_options,
            set(_OPTION_LABELS),
            location=f"{location}.selection_options",
        )
        option_ids = tuple(
            _nonempty(options[label], location=f"{location}.selection_options.{label}")
            for label in _OPTION_LABELS
        )
        if len(set(option_ids)) != len(option_ids):
            raise ValueError(f"{location}: selection options must be distinct")
        if set(option_ids) != candidate_ids:
            raise ValueError(
                f"{location}: A-D options must bind every candidate triple exactly"
            )
        if sample.output not in _OPTION_LABELS:
            raise ValueError(f"{location}: step-selection output must be A-D")
        normalized_options: Optional[Mapping[str, str]] = {
            label: options[label] for label in _OPTION_LABELS
        }
    else:
        if selection_options is not None:
            raise ValueError(f"{location}: coverage record cannot have A-D options")
        if not paths:
            raise ValueError(f"{location}: coverage record needs candidate paths")
        normalized_options = None

    evidence_sets: dict[str, set[str]] = {
        "source_ids": {canonicalize_source_id(sample.source_dataset)},
        "report_sha256": {report.file_sha256},
        "raw_log_snapshot_sha256": {
            event.raw_source.raw_log_snapshot_sha256 for event in used_events
        },
        "raw_file_sha256": {
            event.raw_source.file_sha256 for event in used_events
        },
        "raw_record_sha256": {
            event.raw_record_sha256 for event in used_events
        },
        "raw_window_sha256": {
            event.raw_source.window_sha256 for event in used_events
        },
        "canonical_graph_sha256": {graph.graph_sha256},
        "query_artifact_sha256": set(),
        "instruction_record_sha256": {str(sample_row["record_sha256"])},
    }
    provenance: dict[str, Any] = {
        "format_version": PROVENANCE_VERSION,
        "sample_id": sample.sample_id,
        "record_sha256": sample_row["record_sha256"],
        "source_dataset": sample.source_dataset,
        "technique_ids": list(technique_ids),
        "report_evidence": {
            "report_id": report.report_id,
            "report_file_sha256": report.file_sha256,
            "byte_span": dict(report_span),
            "span_sha256": span_hash,
        },
        "canonical_graph": {
            "graph_id": graph.graph_id,
            "graph_file_sha256": graph.file_sha256,
            "graph_sha256": graph.graph_sha256,
        },
        "candidate_triples": triples,
        "candidate_paths": paths,
        "selection_options": normalized_options,
    }
    provenance["evidence_sha256"] = _canonical_sha256(provenance)
    return sample_row, provenance, evidence_sets


def _check_evaluation_exclusion(
    evidence_sets: Mapping[str, set[str]],
    evaluation_manifest: Mapping[str, Any],
) -> Mapping[str, Any]:
    held_out = _evaluation_sets(evaluation_manifest)
    overlaps: dict[str, list[str]] = {}
    for field, values in evidence_sets.items():
        intersection = sorted(values.intersection(held_out[field]))
        if intersection:
            overlaps[field] = intersection
    if overlaps:
        summary = ", ".join(
            f"{field}={len(values)}" for field, values in sorted(overlaps.items())
        )
        raise ValueError(f"evaluation evidence leakage detected: {summary}")
    return {
        "scenario_count": len(evaluation_manifest["scenarios"]),
        "compared_fields": sorted(evidence_sets),
        "overlap_count": 0,
    }


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(_canonical_bytes(row) + b"\n" for row in rows)


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(path.parent), prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def _descriptor(path: Path, *, records: Optional[int] = None) -> Mapping[str, Any]:
    result: dict[str, Any] = {
        "bytes": path.stat().st_size,
        "sha256": _file_sha256(path),
    }
    if records is not None:
        result["records"] = records
    return result


def materialize_raw_log_grounded_corpus_v2(
    build_spec_path: Path,
    evaluation_manifest_path: Path,
    output_dir: Path,
    *,
    require_paper_counts: bool = True,
) -> CorpusV2BuildResult:
    """Validate all evidence and atomically materialize corpus-v2 artifacts."""

    spec_path = Path(build_spec_path)
    evaluation_path = Path(evaluation_manifest_path)
    output_root = Path(output_dir)
    spec = _exact_fields(
        _load_json_object(spec_path), _SPEC_FIELDS, location="corpus-v2 build spec"
    )
    if spec["format_version"] != BUILD_SPEC_VERSION:
        raise ValueError("unsupported corpus-v2 build-spec version")
    base = spec_path.parent
    raw_sources = _load_raw_sources(spec["raw_sources"], base=base)
    reports = _load_reports(spec["reports"], base=base)
    graphs = _load_graphs(spec["canonical_graphs"], base=base)
    normalized_events_path = _load_file_ref(
        spec["normalized_events"],
        base=base,
        location="build spec.normalized_events",
    )
    records_path = _load_file_ref(
        spec["records"], base=base, location="build spec.records"
    )
    events = _load_normalized_events(
        normalized_events_path, raw_sources=raw_sources, graphs=graphs
    )
    evaluation = load_evaluation_exclusion_manifest_v2(
        evaluation_path, require_paper_scenarios=require_paper_counts
    )

    samples = []
    provenance = []
    aggregate_evidence: dict[str, set[str]] = {
        "source_ids": set(),
        **{field: set() for field in _EVALUATION_HASH_FIELDS},
    }
    seen_sample_ids: set[str] = set()
    for index, row in enumerate(_load_jsonl_objects(records_path), start=1):
        sample, evidence, evidence_sets = _build_record(
            row,
            location=f"{records_path.name}:{index}",
            reports=reports,
            graphs=graphs,
            events=events,
        )
        sample_id = str(sample["sample_id"])
        if sample_id in seen_sample_ids:
            raise ValueError(f"duplicate sample_id {sample_id!r}")
        seen_sample_ids.add(sample_id)
        samples.append(sample)
        provenance.append(evidence)
        for field, values in evidence_sets.items():
            aggregate_evidence[field].update(values)
    if not samples:
        raise ValueError("construction record file must contain at least one sample")

    counts = Counter(str(row["task"]) for row in samples)
    expected_counts = {
        "step_selection": PAPER_STEP_SELECTION_COUNT,
        "coverage_determination": PAPER_COVERAGE_COUNT,
    }
    observed_counts = {
        "step_selection": counts["step_selection"],
        "coverage_determination": counts["coverage_determination"],
    }
    if require_paper_counts and observed_counts != expected_counts:
        raise ValueError(
            f"paper corpus requires {expected_counts}; observed {observed_counts}"
        )
    exclusion = _check_evaluation_exclusion(aggregate_evidence, evaluation)

    corpus_path = output_root / "attackweaver_instruction_corpus_v2.jsonl"
    provenance_path = output_root / "corpus_v2_provenance.jsonl"
    manifest_path = output_root / "corpus_v2_manifest.json"
    manifest_sha256_path = output_root / "corpus_v2_manifest.sha256"
    _atomic_write(corpus_path, _jsonl_bytes(samples))
    _atomic_write(provenance_path, _jsonl_bytes(provenance))

    manifest: dict[str, Any] = {
        "format_version": MANIFEST_VERSION,
        "artifact": "AttackWeaver raw-log-grounded instruction corpus v2",
        "materialization_status": (
            "paper-count-raw-log-grounded"
            if require_paper_counts
            else "development-subset-raw-log-grounded"
        ),
        "paper_count_claim": require_paper_counts,
        "counts": observed_counts,
        "total": len(samples),
        "evidence_requirements": {
            "raw_log_snapshot_sha256": True,
            "raw_record_id": True,
            "raw_record_byte_span": True,
            "normalized_event_id": True,
            "canonical_edge_id": True,
            "contiguous_canonical_paths": True,
        },
        "evaluation_exclusion": {
            **exclusion,
            "manifest_sha256": _file_sha256(evaluation_path),
        },
        "inputs": {
            "build_spec": _descriptor(spec_path),
            "evaluation_manifest": _descriptor(evaluation_path),
            "normalized_events": _descriptor(
                normalized_events_path, records=len(events)
            ),
            "construction_records": _descriptor(
                records_path, records=len(samples)
            ),
            "raw_sources": {
                source_id: {
                    "file_sha256": source.file_sha256,
                    "raw_log_snapshot_sha256": source.raw_log_snapshot_sha256,
                    "raw_window_sha256": source.window_sha256,
                }
                for source_id, source in sorted(raw_sources.items())
            },
            "reports": {
                report_id: {"file_sha256": report.file_sha256}
                for report_id, report in sorted(reports.items())
            },
            "canonical_graphs": {
                graph_id: {
                    "file_sha256": graph.file_sha256,
                    "graph_sha256": graph.graph_sha256,
                    "edge_count": len(graph.graph.edges),
                    "node_count": len(graph.graph.nodes),
                }
                for graph_id, graph in sorted(graphs.items())
            },
        },
        "outputs": {
            corpus_path.name: _descriptor(corpus_path, records=len(samples)),
            provenance_path.name: _descriptor(
                provenance_path, records=len(provenance)
            ),
        },
    }
    _atomic_write(
        manifest_path,
        json.dumps(
            manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        ).encode("utf-8")
        + b"\n",
    )
    manifest_hash = _file_sha256(manifest_path)
    _atomic_write(
        manifest_sha256_path,
        f"{manifest_hash}  {manifest_path.name}\n".encode("ascii"),
    )
    validate_raw_log_grounded_corpus_v2(
        corpus_path,
        provenance_path,
        manifest_path,
        manifest_sha256_path,
        evaluation_path,
        require_paper_counts=require_paper_counts,
    )
    return CorpusV2BuildResult(
        corpus_path=corpus_path,
        provenance_path=provenance_path,
        manifest_path=manifest_path,
        manifest_sha256_path=manifest_sha256_path,
        manifest=manifest,
    )


def _validate_binding(value: Any, *, location: str) -> Mapping[str, Any]:
    expected = {
        "normalized_event_id",
        "raw_source_id",
        "raw_record_id",
        "byte_span",
        "raw_record_sha256",
        "raw_file_sha256",
        "raw_log_snapshot_sha256",
        "raw_window_sha256",
        "canonical_graph_id",
        "canonical_graph_sha256",
        "canonical_edge_id",
    }
    row = _exact_fields(value, expected, location=location)
    for field in ("normalized_event_id", "raw_source_id", "raw_record_id", "canonical_graph_id"):
        _nonempty(row[field], location=f"{location}.{field}")
    _byte_span(row["byte_span"], location=f"{location}.byte_span")
    for field in expected - {
        "normalized_event_id",
        "raw_source_id",
        "raw_record_id",
        "byte_span",
        "canonical_graph_id",
    }:
        _sha256(row[field], location=f"{location}.{field}")
    return row


def _validate_provenance_row(
    row: Mapping[str, Any], *, sample: Mapping[str, Any], location: str
) -> None:
    expected = {
        "format_version",
        "sample_id",
        "record_sha256",
        "source_dataset",
        "technique_ids",
        "report_evidence",
        "canonical_graph",
        "candidate_triples",
        "candidate_paths",
        "selection_options",
        "evidence_sha256",
    }
    payload = _exact_fields(row, expected, location=location)
    if payload["format_version"] != PROVENANCE_VERSION:
        raise ValueError(f"{location}: unsupported provenance version")
    if payload["sample_id"] != sample["sample_id"]:
        raise ValueError(f"{location}: sample_id does not align with corpus")
    if payload["record_sha256"] != sample["record_sha256"]:
        raise ValueError(f"{location}: record hash does not align with corpus")
    if payload["source_dataset"] != sample["source_dataset"]:
        raise ValueError(f"{location}: source dataset does not align with corpus")
    _string_list(payload["technique_ids"], location=f"{location}.technique_ids")
    report_evidence = _exact_fields(
        payload["report_evidence"],
        {"report_id", "report_file_sha256", "byte_span", "span_sha256"},
        location=f"{location}.report_evidence",
    )
    _nonempty(
        report_evidence["report_id"],
        location=f"{location}.report_evidence.report_id",
    )
    _sha256(
        report_evidence["report_file_sha256"],
        location=f"{location}.report_evidence.report_file_sha256",
    )
    _byte_span(
        report_evidence["byte_span"],
        location=f"{location}.report_evidence.byte_span",
    )
    _sha256(
        report_evidence["span_sha256"],
        location=f"{location}.report_evidence.span_sha256",
    )
    graph_evidence = _exact_fields(
        payload["canonical_graph"],
        {"graph_id", "graph_file_sha256", "graph_sha256"},
        location=f"{location}.canonical_graph",
    )
    _nonempty(
        graph_evidence["graph_id"],
        location=f"{location}.canonical_graph.graph_id",
    )
    for field in ("graph_file_sha256", "graph_sha256"):
        _sha256(
            graph_evidence[field],
            location=f"{location}.canonical_graph.{field}",
        )
    observed_evidence_hash = _sha256(
        payload["evidence_sha256"], location=f"{location}.evidence_sha256"
    )
    unhashed = dict(payload)
    del unhashed["evidence_sha256"]
    if _canonical_sha256(unhashed) != observed_evidence_hash:
        raise ValueError(f"{location}: evidence_sha256 mismatch")
    triples = payload["candidate_triples"]
    paths = payload["candidate_paths"]
    if not isinstance(triples, list) or not isinstance(paths, list):
        raise ValueError(f"{location}: candidate collections must be arrays")
    candidate_ids: set[str] = set()
    for triple_index, triple in enumerate(triples):
        triple_location = f"{location}.candidate_triples[{triple_index}]"
        value = _exact_fields(
            triple,
            {"candidate_id", "canonical_edge_id", "head", "relation", "tail", "evidence"},
            location=triple_location,
        )
        evidence = value["evidence"]
        candidate_id = _nonempty(
            value["candidate_id"], location=f"{triple_location}.candidate_id"
        )
        if candidate_id in candidate_ids:
            raise ValueError(f"{triple_location}: duplicate candidate_id")
        candidate_ids.add(candidate_id)
        expected_edge_id = canonical_edge_id(
            value["head"], value["relation"], value["tail"]
        )
        if value["canonical_edge_id"] != expected_edge_id:
            raise ValueError(f"{triple_location}: canonical edge identity mismatch")
        if not isinstance(evidence, list) or not evidence:
            raise ValueError(f"{triple_location}: evidence must be non-empty")
        for evidence_index, binding in enumerate(evidence):
            checked = _validate_binding(
                binding,
                location=f"{triple_location}.evidence[{evidence_index}]",
            )
            if checked["canonical_edge_id"] != value["canonical_edge_id"]:
                raise ValueError(f"{triple_location}: binding edge mismatch")
            if (
                checked["canonical_graph_id"] != graph_evidence["graph_id"]
                or checked["canonical_graph_sha256"]
                != graph_evidence["graph_sha256"]
            ):
                raise ValueError(f"{triple_location}: binding graph mismatch")
    path_ids: set[str] = set()
    for path_index, path in enumerate(paths):
        path_location = f"{location}.candidate_paths[{path_index}]"
        value = _exact_fields(
            path,
            {"candidate_path_id", "steps", "binding_summary"},
            location=path_location,
        )
        steps = value["steps"]
        path_id = _nonempty(
            value["candidate_path_id"],
            location=f"{path_location}.candidate_path_id",
        )
        if path_id in path_ids:
            raise ValueError(f"{path_location}: duplicate candidate_path_id")
        path_ids.add(path_id)
        if not isinstance(steps, list) or not steps:
            raise ValueError(f"{path_location}.steps must be non-empty")
        previous_exit = None
        all_bindings = []
        for step_index, step in enumerate(steps):
            step_location = f"{path_location}.steps[{step_index}]"
            step_value = _exact_fields(
                step,
                {
                    "canonical_edge_id",
                    "head",
                    "relation",
                    "tail",
                    "direction",
                    "traversal_entry",
                    "traversal_exit",
                    "evidence",
                },
                location=step_location,
            )
            expected_edge_id = canonical_edge_id(
                step_value["head"],
                step_value["relation"],
                step_value["tail"],
            )
            if step_value["canonical_edge_id"] != expected_edge_id:
                raise ValueError(f"{step_location}: canonical edge identity mismatch")
            direction = step_value["direction"]
            if direction == "forward":
                expected_entry = step_value["head"]
                expected_exit = step_value["tail"]
            elif direction == "reverse":
                expected_entry = step_value["tail"]
                expected_exit = step_value["head"]
            else:
                raise ValueError(f"{step_location}: invalid traversal direction")
            if (
                step_value["traversal_entry"] != expected_entry
                or step_value["traversal_exit"] != expected_exit
            ):
                raise ValueError(f"{step_location}: traversal orientation mismatch")
            if previous_exit is not None and previous_exit != step_value["traversal_entry"]:
                raise ValueError(f"{step_location}: non-contiguous stored path")
            previous_exit = step_value["traversal_exit"]
            evidence = step_value["evidence"]
            if not isinstance(evidence, list) or not evidence:
                raise ValueError(f"{step_location}: evidence must be non-empty")
            for evidence_index, binding in enumerate(evidence):
                checked = _validate_binding(
                    binding,
                    location=f"{step_location}.evidence[{evidence_index}]",
                )
                if checked["canonical_edge_id"] != step_value["canonical_edge_id"]:
                    raise ValueError(f"{step_location}: binding edge mismatch")
                if (
                    checked["canonical_graph_id"] != graph_evidence["graph_id"]
                    or checked["canonical_graph_sha256"]
                    != graph_evidence["graph_sha256"]
                ):
                    raise ValueError(f"{step_location}: binding graph mismatch")
                all_bindings.append(checked)
        summary = _exact_fields(
            value["binding_summary"],
            {
                "raw_log_snapshot_sha256",
                "raw_record_ids",
                "byte_spans",
                "normalized_event_ids",
                "canonical_edge_ids",
            },
            location=f"{path_location}.binding_summary",
        )
        expected_snapshot_hashes = sorted(
            {binding["raw_log_snapshot_sha256"] for binding in all_bindings}
        )
        expected_record_ids = sorted(
            {
                f"{binding['raw_source_id']}:{binding['raw_record_id']}"
                for binding in all_bindings
            }
        )
        expected_spans = sorted(
            {
                (
                    binding["raw_source_id"],
                    binding["byte_span"]["start"],
                    binding["byte_span"]["end"],
                )
                for binding in all_bindings
            }
        )
        expected_event_ids = sorted(
            {binding["normalized_event_id"] for binding in all_bindings}
        )
        expected_edge_ids = [step["canonical_edge_id"] for step in steps]
        observed_spans = [tuple(value) for value in summary["byte_spans"]]
        if (
            summary["raw_log_snapshot_sha256"] != expected_snapshot_hashes
            or summary["raw_record_ids"] != expected_record_ids
            or observed_spans != expected_spans
            or summary["normalized_event_ids"] != expected_event_ids
            or summary["canonical_edge_ids"] != expected_edge_ids
        ):
            raise ValueError(f"{path_location}: binding summary mismatch")
        for item in summary["raw_log_snapshot_sha256"]:
            _sha256(item, location=f"{path_location}.binding_summary snapshot")
        for item in summary["canonical_edge_ids"]:
            _sha256(item, location=f"{path_location}.binding_summary edge")
    if sample["task"] == "step_selection":
        options = _exact_fields(
            payload["selection_options"],
            set(_OPTION_LABELS),
            location=f"{location}.selection_options",
        )
        option_ids = tuple(options[label] for label in _OPTION_LABELS)
        if len(set(option_ids)) != 4 or set(option_ids) != candidate_ids:
            raise ValueError(f"{location}: stored selection-option binding mismatch")
        if sample["output"] not in _OPTION_LABELS:
            raise ValueError(f"{location}: invalid step-selection output")
    elif payload["selection_options"] is not None or not paths:
        raise ValueError(f"{location}: invalid coverage candidate contract")


def validate_raw_log_grounded_corpus_v2(
    corpus_path: Path,
    provenance_path: Path,
    manifest_path: Path,
    manifest_sha256_path: Path,
    evaluation_manifest_path: Path,
    *,
    require_paper_counts: bool = True,
) -> Mapping[str, Any]:
    """Revalidate a materialized v2 corpus without trusting its manifest."""

    corpus_file = Path(corpus_path)
    provenance_file = Path(provenance_path)
    manifest_file = Path(manifest_path)
    sidecar_file = Path(manifest_sha256_path)
    evaluation_file = Path(evaluation_manifest_path)
    for path in (
        corpus_file,
        provenance_file,
        manifest_file,
        sidecar_file,
        evaluation_file,
    ):
        if not path.is_file():
            raise ValueError(f"required corpus-v2 artifact is absent: {path}")
    sidecar_parts = sidecar_file.read_text(encoding="ascii").strip().split()
    if len(sidecar_parts) != 2 or sidecar_parts[1] != manifest_file.name:
        raise ValueError("invalid corpus-v2 manifest SHA-256 sidecar")
    if _sha256(sidecar_parts[0], location="manifest sidecar") != _file_sha256(
        manifest_file
    ):
        raise ValueError("corpus-v2 manifest sidecar hash mismatch")
    manifest = _exact_fields(
        _load_json_object(manifest_file),
        _OUTPUT_MANIFEST_FIELDS,
        location="corpus-v2 output manifest",
    )
    if manifest["format_version"] != MANIFEST_VERSION:
        raise ValueError("unsupported corpus-v2 output manifest version")
    if manifest["artifact"] != "AttackWeaver raw-log-grounded instruction corpus v2":
        raise ValueError("unexpected corpus-v2 artifact identity")
    expected_status = (
        "paper-count-raw-log-grounded"
        if require_paper_counts
        else "development-subset-raw-log-grounded"
    )
    if manifest["materialization_status"] != expected_status:
        raise ValueError("manifest materialization status disagrees with validation mode")
    evidence_requirements = _exact_fields(
        manifest["evidence_requirements"],
        {
            "raw_log_snapshot_sha256",
            "raw_record_id",
            "raw_record_byte_span",
            "normalized_event_id",
            "canonical_edge_id",
            "contiguous_canonical_paths",
        },
        location="manifest.evidence_requirements",
    )
    if any(value is not True for value in evidence_requirements.values()):
        raise ValueError("manifest does not assert every corpus-v2 evidence invariant")
    outputs = manifest["outputs"]
    if not isinstance(outputs, Mapping):
        raise ValueError("corpus-v2 manifest outputs must be an object")
    for path in (corpus_file, provenance_file):
        descriptor = outputs.get(path.name)
        if not isinstance(descriptor, Mapping):
            raise ValueError(f"manifest lacks output descriptor for {path.name}")
        descriptor = _exact_fields(
            descriptor,
            {"bytes", "records", "sha256"},
            location=f"manifest.outputs.{path.name}",
        )
        if descriptor.get("sha256") != _file_sha256(path):
            raise ValueError(f"manifest output hash mismatch for {path.name}")
        if descriptor.get("bytes") != path.stat().st_size:
            raise ValueError(f"manifest output size mismatch for {path.name}")

    samples = _load_jsonl_objects(corpus_file)
    provenance = _load_jsonl_objects(provenance_file)
    if len(samples) != len(provenance):
        raise ValueError("corpus-v2 sample/provenance cardinality mismatch")
    # Also exercise the public Alpaca loader and its task/output checks.
    loaded_samples = load_jsonl(corpus_file)
    if len(loaded_samples) != len(samples):
        raise ValueError("corpus-v2 Alpaca reload cardinality mismatch")
    seen_ids: set[str] = set()
    aggregate_evidence: dict[str, set[str]] = {
        "source_ids": set(),
        **{field: set() for field in _EVALUATION_HASH_FIELDS},
    }
    for index, (sample, evidence) in enumerate(zip(samples, provenance), start=1):
        location = f"corpus-v2 row {index}"
        _exact_fields(sample, _SAMPLE_FIELDS | {"record_sha256"}, location=location)
        sample_id = _nonempty(sample["sample_id"], location=f"{location}.sample_id")
        if sample_id in seen_ids:
            raise ValueError(f"{location}: duplicate sample_id")
        seen_ids.add(sample_id)
        observed_hash = _sha256(
            sample["record_sha256"], location=f"{location}.record_sha256"
        )
        unhashed = dict(sample)
        del unhashed["record_sha256"]
        if _canonical_sha256(unhashed) != observed_hash:
            raise ValueError(f"{location}: record_sha256 mismatch")
        _validate_provenance_row(evidence, sample=sample, location=location)
        aggregate_evidence["source_ids"].add(
            canonicalize_source_id(str(sample["source_dataset"]))
        )
        aggregate_evidence["instruction_record_sha256"].add(observed_hash)
        aggregate_evidence["report_sha256"].add(
            str(evidence["report_evidence"]["report_file_sha256"])
        )
        aggregate_evidence["canonical_graph_sha256"].add(
            str(evidence["canonical_graph"]["graph_sha256"])
        )
        for triple in evidence["candidate_triples"]:
            for binding in triple["evidence"]:
                for field in (
                    "raw_log_snapshot_sha256",
                    "raw_file_sha256",
                    "raw_record_sha256",
                    "raw_window_sha256",
                ):
                    aggregate_evidence[field].add(str(binding[field]))
        for path in evidence["candidate_paths"]:
            for step in path["steps"]:
                for binding in step["evidence"]:
                    for field in (
                        "raw_log_snapshot_sha256",
                        "raw_file_sha256",
                        "raw_record_sha256",
                        "raw_window_sha256",
                    ):
                        aggregate_evidence[field].add(str(binding[field]))

    counts = Counter(str(row["task"]) for row in samples)
    observed_counts = {
        "step_selection": counts["step_selection"],
        "coverage_determination": counts["coverage_determination"],
    }
    expected_counts = {
        "step_selection": PAPER_STEP_SELECTION_COUNT,
        "coverage_determination": PAPER_COVERAGE_COUNT,
    }
    if require_paper_counts and observed_counts != expected_counts:
        raise ValueError(
            f"paper corpus requires {expected_counts}; observed {observed_counts}"
        )
    if bool(manifest.get("paper_count_claim")) != require_paper_counts:
        raise ValueError("manifest paper_count_claim disagrees with validation mode")
    if manifest.get("counts") != observed_counts or manifest.get("total") != len(samples):
        raise ValueError("manifest corpus counts do not match materialized records")
    if set(outputs) != {corpus_file.name, provenance_file.name}:
        raise ValueError("manifest output inventory differs from corpus-v2 contract")
    for path in (corpus_file, provenance_file):
        if outputs[path.name]["records"] != len(samples):
            raise ValueError(f"manifest output record count mismatch for {path.name}")
    evaluation = load_evaluation_exclusion_manifest_v2(
        evaluation_file, require_paper_scenarios=require_paper_counts
    )
    exclusion = _check_evaluation_exclusion(aggregate_evidence, evaluation)
    manifest_exclusion = _exact_fields(
        manifest["evaluation_exclusion"],
        {"scenario_count", "compared_fields", "overlap_count", "manifest_sha256"},
        location="manifest.evaluation_exclusion",
    )
    if (
        manifest_exclusion["scenario_count"] != exclusion["scenario_count"]
        or manifest_exclusion["compared_fields"] != exclusion["compared_fields"]
        or manifest_exclusion["overlap_count"] != 0
        or manifest_exclusion["manifest_sha256"] != _file_sha256(evaluation_file)
    ):
        raise ValueError("manifest evaluation-exclusion record is inconsistent")
    return {
        "format_version": MANIFEST_VERSION,
        "materialization_status": manifest.get("materialization_status"),
        "paper_count_claim": require_paper_counts,
        "counts": observed_counts,
        "total": len(samples),
        "corpus_sha256": _file_sha256(corpus_file),
        "provenance_sha256": _file_sha256(provenance_file),
        "manifest_sha256": _file_sha256(manifest_file),
        "evaluation_exclusion": exclusion,
    }


__all__ = [
    "BUILD_SPEC_VERSION",
    "CONSTRUCTION_RECORD_VERSION",
    "CorpusV2BuildResult",
    "EVALUATION_MANIFEST_VERSION",
    "MANIFEST_VERSION",
    "NORMALIZED_EVENT_VERSION",
    "canonical_edge_id",
    "load_evaluation_exclusion_manifest_v2",
    "materialize_raw_log_grounded_corpus_v2",
    "raw_window_sha256",
    "validate_raw_log_grounded_corpus_v2",
]
