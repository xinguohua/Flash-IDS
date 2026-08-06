"""Tamper-evident graph-pair loading, batching, and matcher training.

This module is the executable boundary between :class:`GraphPairArtifact`
records and the paper-fixed :class:`MatchingTrainer`.  It deliberately keeps
data provenance and sampling state beside the tensors so a resumed run sees
the same batch at every absolute optimization step.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, ClassVar, Iterable, Literal, Mapping, Optional, Sequence, Tuple, Union

import torch

from .config import MatchingConfig
from .embedding import TransEEmbedder
from .matching import AttackWeaverMatcher, GraphTensor
from .pairs import GraphPairArtifact
from .pipeline import PipelineAlignmentError, tensorize_canonical_graph
from .query import canonical_json_sha256, require_sha256
from .splits import TimedItem, chronological_8_1_1
from .training import (
    MatchingBatch,
    MatchingStepResult,
    MatchingTrainer,
    MatchingTrainingConfig,
    MatchingTrainingSummary,
    PAPER_GNN_BATCH_SIZE,
)


PathLike = Union[str, Path]
SamplingMode = Literal["without_replacement", "with_replacement"]


class PairTrainingError(RuntimeError):
    """Base class for fail-closed graph-pair training errors."""


class PairDatasetError(PairTrainingError):
    """Raised when a graph-pair JSONL file is malformed or inconsistent."""


class PairSplitError(PairTrainingError):
    """Raised when a split permits report-derived data or data leakage."""


class PairTensorizationError(PairTrainingError):
    """Raised when a pair cannot be represented by the fitted TransE model."""


class PairTrainingCheckpointError(PairTrainingError):
    """Raised when a joint trainer/factory checkpoint is incompatible."""


def _exact_keys(
    payload: Mapping[str, Any], expected: Iterable[str], artifact_name: str
) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{artifact_name} must be a JSON object")
    required = set(expected)
    actual = set(payload)
    if actual != required:
        raise ValueError(
            f"invalid {artifact_name} keys; "
            f"missing={sorted(required - actual)}, extra={sorted(actual - required)}"
        )


def _strict_json_object(text: str, artifact_name: str) -> Mapping[str, Any]:
    def reject_duplicate_keys(items: Sequence[Tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        payload = json.loads(
            text,
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON number {value}")
            ),
        )
    except (json.JSONDecodeError, TypeError, ValueError) as error:
        raise PairDatasetError(f"invalid {artifact_name}: {error}") from error
    if not isinstance(payload, Mapping):
        raise PairDatasetError(f"{artifact_name} must be a JSON object")
    return payload


@dataclass(frozen=True)
class GraphPairDatasetManifest:
    """Immutable identity and class accounting for one JSONL pair corpus."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-pair-dataset-manifest-v1"

    file_sha256: str
    record_count: int
    negative_count: int
    positive_count: int
    pair_sha256: Tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "file_sha256",
            require_sha256(self.file_sha256, "file_sha256"),
        )
        pair_hashes = tuple(self.pair_sha256)
        object.__setattr__(self, "pair_sha256", pair_hashes)
        for value in pair_hashes:
            require_sha256(value, "pair_sha256")
        for name in ("record_count", "negative_count", "positive_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.record_count == 0:
            raise ValueError("a graph-pair dataset must contain at least one record")
        if self.record_count != len(pair_hashes):
            raise ValueError("record_count must equal the number of pair hashes")
        if self.negative_count + self.positive_count != self.record_count:
            raise ValueError("label distribution must sum to record_count")
        if len(set(pair_hashes)) != len(pair_hashes):
            raise ValueError("pair_sha256 values must be unique")

    @property
    def label_distribution(self) -> Mapping[str, int]:
        return {"0": self.negative_count, "1": self.positive_count}

    def _content_dict(self) -> dict[str, object]:
        return {
            "file_sha256": self.file_sha256,
            "format_version": self.FORMAT_VERSION,
            "label_distribution": dict(self.label_distribution),
            "pair_sha256": list(self.pair_sha256),
            "record_count": self.record_count,
        }

    @property
    def manifest_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload


@dataclass(frozen=True)
class GraphPairDataset:
    """Strictly decoded graph-pair records and their raw-file manifest."""

    pairs: Tuple[GraphPairArtifact, ...]
    manifest: GraphPairDatasetManifest

    def __post_init__(self) -> None:
        pairs = tuple(self.pairs)
        object.__setattr__(self, "pairs", pairs)
        if not pairs or not all(isinstance(pair, GraphPairArtifact) for pair in pairs):
            raise PairDatasetError("pairs must contain GraphPairArtifact values")
        if tuple(pair.pair_sha256 for pair in pairs) != self.manifest.pair_sha256:
            raise PairDatasetError("dataset records do not match the dataset manifest")
        positive_count = sum(int(pair.manifest.label) for pair in pairs)
        if (
            positive_count != self.manifest.positive_count
            or len(pairs) - positive_count != self.manifest.negative_count
        ):
            raise PairDatasetError("dataset labels do not match the dataset manifest")
        pair_ids = tuple(pair.manifest.pair_id for pair in pairs)
        if len(set(pair_ids)) != len(pair_ids):
            raise PairDatasetError("graph-pair IDs must be unique")

    @property
    def by_hash(self) -> Mapping[str, GraphPairArtifact]:
        return {pair.pair_sha256: pair for pair in self.pairs}


def load_graph_pair_jsonl(path: PathLike) -> GraphPairDataset:
    """Load one artifact per non-empty UTF-8 JSONL line and hash raw bytes."""

    source = Path(path)
    try:
        raw = source.read_bytes()
    except OSError as error:
        raise PairDatasetError(f"cannot read graph-pair file {source}: {error}") from error
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise PairDatasetError("graph-pair JSONL must be valid UTF-8") from error
    if text.startswith("\ufeff"):
        raise PairDatasetError("graph-pair JSONL must not contain a UTF-8 BOM")
    lines = text.splitlines()
    if not lines:
        raise PairDatasetError("graph-pair JSONL must contain at least one record")

    pairs = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise PairDatasetError(
                f"blank graph-pair JSONL record at line {line_number}"
            )
        payload = _strict_json_object(line, f"graph-pair JSON at line {line_number}")
        try:
            pair = GraphPairArtifact.from_dict(payload)
        except (TypeError, ValueError) as error:
            raise PairDatasetError(
                f"invalid GraphPairArtifact at line {line_number}: {error}"
            ) from error
        pairs.append(pair)
    hashes = tuple(pair.pair_sha256 for pair in pairs)
    if len(set(hashes)) != len(hashes):
        raise PairDatasetError("graph-pair JSONL contains duplicate pair hashes")
    pair_ids = tuple(pair.manifest.pair_id for pair in pairs)
    if len(set(pair_ids)) != len(pair_ids):
        raise PairDatasetError("graph-pair JSONL contains duplicate pair IDs")
    positive_count = sum(int(pair.manifest.label) for pair in pairs)
    manifest = GraphPairDatasetManifest(
        file_sha256=hashlib.sha256(raw).hexdigest(),
        record_count=len(pairs),
        negative_count=len(pairs) - positive_count,
        positive_count=positive_count,
        pair_sha256=hashes,
    )
    return GraphPairDataset(tuple(pairs), manifest)


def _strict_timestamp(value: object, field_name: str) -> float:
    """Normalize numeric or timezone-qualified ISO-8601 timestamps to UTC."""

    if isinstance(value, bool) or value is None:
        raise PairSplitError(f"{field_name} is missing a verifiable timestamp")
    if isinstance(value, (int, float)):
        timestamp = float(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise PairSplitError(f"{field_name} is missing a verifiable timestamp")
        try:
            timestamp = float(text)
        except ValueError:
            iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
            try:
                parsed = datetime.fromisoformat(iso_text)
            except ValueError as error:
                raise PairSplitError(
                    f"{field_name} must be numeric or ISO-8601 with a timezone"
                ) from error
            if parsed.tzinfo is None:
                raise PairSplitError(
                    f"{field_name} ISO-8601 value must include a timezone"
                )
            timestamp = parsed.astimezone(timezone.utc).timestamp()
    else:
        raise PairSplitError(
            f"{field_name} must be numeric or ISO-8601 with a timezone"
        )
    if not math.isfinite(timestamp):
        raise PairSplitError(f"{field_name} must be finite")
    return timestamp


def _canonical_graph_interval(graph: object, field_name: str) -> Tuple[float, float]:
    """Derive a closed interval from every edge without filling absent time."""

    edges = getattr(graph, "edges", None)
    if not isinstance(edges, tuple) or not edges:
        raise PairSplitError(f"{field_name} has no timestamped canonical edges")
    starts = []
    ends = []
    for edge_index, edge in enumerate(edges):
        first = _strict_timestamp(
            getattr(edge, "first_timestamp", None),
            f"{field_name}.edges[{edge_index}].first_timestamp",
        )
        last = _strict_timestamp(
            getattr(edge, "last_timestamp", None),
            f"{field_name}.edges[{edge_index}].last_timestamp",
        )
        if first > last:
            raise PairSplitError(
                f"{field_name}.edges[{edge_index}] first_timestamp exceeds last_timestamp"
            )
        starts.append(first)
        ends.append(last)
    return min(starts), max(ends)


@dataclass(frozen=True)
class PairTemporalObservation:
    """One graph's time interval bound to pair, source, and graph hashes."""

    pair_sha256: str
    pair_id: str
    pair_kind: Literal["benign_derived", "report_derived"]
    role: Literal["query", "candidate"]
    source_id: str
    source_sha256: str
    graph_sha256: str
    first_timestamp: float
    last_timestamp: float

    def __post_init__(self) -> None:
        for name in ("pair_sha256", "source_sha256", "graph_sha256"):
            object.__setattr__(self, name, require_sha256(getattr(self, name), name))
        for name in ("pair_id", "source_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty text")
            object.__setattr__(self, name, value.strip())
        if self.pair_kind not in {"benign_derived", "report_derived"}:
            raise ValueError("pair_kind must be benign_derived or report_derived")
        if self.role not in {"query", "candidate"}:
            raise ValueError("role must be query or candidate")
        if self.pair_kind == "report_derived" and self.role != "candidate":
            raise ValueError(
                "report-derived temporal evidence describes the attack-log candidate"
            )
        for name in ("first_timestamp", "last_timestamp"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite numeric UTC timestamp")
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.first_timestamp > self.last_timestamp:
            raise ValueError("first_timestamp cannot exceed last_timestamp")

    def to_dict(self) -> dict[str, object]:
        return {
            "first_timestamp": self.first_timestamp,
            "graph_sha256": self.graph_sha256,
            "last_timestamp": self.last_timestamp,
            "pair_id": self.pair_id,
            "pair_kind": self.pair_kind,
            "pair_sha256": self.pair_sha256,
            "role": self.role,
            "source_id": self.source_id,
            "source_sha256": self.source_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PairTemporalObservation":
        _exact_keys(
            payload,
            (
                "first_timestamp",
                "graph_sha256",
                "last_timestamp",
                "pair_id",
                "pair_kind",
                "pair_sha256",
                "role",
                "source_id",
                "source_sha256",
            ),
            "pair temporal observation",
        )
        return cls(
            pair_sha256=payload["pair_sha256"],
            pair_id=payload["pair_id"],
            pair_kind=payload["pair_kind"],
            role=payload["role"],
            source_id=payload["source_id"],
            source_sha256=payload["source_sha256"],
            graph_sha256=payload["graph_sha256"],
            first_timestamp=payload["first_timestamp"],
            last_timestamp=payload["last_timestamp"],
        )


@dataclass(frozen=True)
class PairTemporalEvidenceManifest:
    """Canonical temporal observations derived directly from pair graphs."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-pair-temporal-evidence-v1"

    dataset_file_sha256: str
    observations: Tuple[PairTemporalObservation, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "dataset_file_sha256",
            require_sha256(self.dataset_file_sha256, "dataset_file_sha256"),
        )
        observations = tuple(self.observations)
        object.__setattr__(self, "observations", observations)
        if not observations or not all(
            isinstance(item, PairTemporalObservation) for item in observations
        ):
            raise ValueError("temporal evidence must contain observations")
        keys = tuple((item.pair_sha256, item.role) for item in observations)
        if len(keys) != len(set(keys)):
            raise ValueError("temporal evidence contains duplicate pair-role records")
        if keys != tuple(sorted(keys)):
            raise ValueError("temporal observations must use canonical pair-role order")

    def _content_dict(self) -> dict[str, object]:
        return {
            "dataset_file_sha256": self.dataset_file_sha256,
            "format_version": self.FORMAT_VERSION,
            "observations": [item.to_dict() for item in self.observations],
        }

    @property
    def manifest_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PairTemporalEvidenceManifest":
        _exact_keys(
            payload,
            (
                "dataset_file_sha256",
                "format_version",
                "manifest_sha256",
                "observations",
            ),
            "pair temporal evidence manifest",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported temporal evidence format_version")
        if not isinstance(payload["observations"], list):
            raise ValueError("temporal observations must be a JSON array")
        manifest = cls(
            dataset_file_sha256=payload["dataset_file_sha256"],
            observations=tuple(
                PairTemporalObservation.from_dict(item)
                for item in payload["observations"]
            ),
        )
        if payload["manifest_sha256"] != manifest.manifest_sha256:
            raise ValueError("manifest_sha256 does not match temporal evidence")
        if manifest.to_dict() != dict(payload):
            raise ValueError("pair temporal evidence manifest is not canonical")
        return manifest


def derive_pair_temporal_evidence(
    dataset: GraphPairDataset,
) -> PairTemporalEvidenceManifest:
    """Derive all relevant source-window times without imputing missing values."""

    observations = []
    for pair in dataset.pairs:
        members = (
            (("query", pair.query_graph), ("candidate", pair.candidate_graph))
            if pair.manifest.pair_kind == "benign_derived"
            else (("candidate", pair.candidate_graph),)
        )
        for role, graph in members:
            first, last = _canonical_graph_interval(
                graph, f"pair {pair.manifest.pair_id!r} {role} graph"
            )
            if role == "query":
                source_id = pair.manifest.query_source_id
                source_sha256 = pair.manifest.query_source_sha256
                graph_sha256 = pair.manifest.query_graph_sha256
            else:
                source_id = pair.manifest.candidate_source_id
                source_sha256 = pair.manifest.candidate_source_sha256
                graph_sha256 = pair.manifest.candidate_graph_sha256
            observations.append(
                PairTemporalObservation(
                    pair_sha256=pair.pair_sha256,
                    pair_id=pair.manifest.pair_id,
                    pair_kind=pair.manifest.pair_kind,
                    role=role,
                    source_id=source_id,
                    source_sha256=source_sha256,
                    graph_sha256=graph_sha256,
                    first_timestamp=first,
                    last_timestamp=last,
                )
            )
    return PairTemporalEvidenceManifest(
        dataset_file_sha256=dataset.manifest.file_sha256,
        observations=tuple(
            sorted(observations, key=lambda item: (item.pair_sha256, item.role))
        ),
    )


@dataclass(frozen=True)
class PairSplitManifest:
    """Hash-bound train/validation/test membership for a pair corpus."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-pair-split-v1"
    TEMPORAL_FORMAT_VERSION: ClassVar[str] = "attackweaver-pair-split-v2"

    dataset_file_sha256: str
    train_pair_sha256: Tuple[str, ...]
    validation_pair_sha256: Tuple[str, ...]
    test_pair_sha256: Tuple[str, ...]
    temporal_evidence: Optional[PairTemporalEvidenceManifest] = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "dataset_file_sha256",
            require_sha256(self.dataset_file_sha256, "dataset_file_sha256"),
        )
        for name in (
            "train_pair_sha256",
            "validation_pair_sha256",
            "test_pair_sha256",
        ):
            values = tuple(getattr(self, name))
            object.__setattr__(self, name, values)
            for value in values:
                require_sha256(value, name)
            if len(values) != len(set(values)):
                raise ValueError(f"{name} contains duplicate pair hashes")
        groups = (
            set(self.train_pair_sha256),
            set(self.validation_pair_sha256),
            set(self.test_pair_sha256),
        )
        if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
            raise ValueError("pair split membership must be disjoint")
        if not self.train_pair_sha256:
            raise ValueError("training split must contain at least one pair")
        if self.temporal_evidence is not None:
            if not isinstance(self.temporal_evidence, PairTemporalEvidenceManifest):
                raise ValueError(
                    "temporal_evidence must be a PairTemporalEvidenceManifest"
                )
            if (
                self.temporal_evidence.dataset_file_sha256
                != self.dataset_file_sha256
            ):
                raise ValueError(
                    "temporal evidence targets a different pair dataset file"
                )

    def _content_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "dataset_file_sha256": self.dataset_file_sha256,
            "format_version": (
                self.TEMPORAL_FORMAT_VERSION
                if self.temporal_evidence is not None
                else self.FORMAT_VERSION
            ),
            "test_pair_sha256": list(self.test_pair_sha256),
            "train_pair_sha256": list(self.train_pair_sha256),
            "validation_pair_sha256": list(self.validation_pair_sha256),
        }
        if self.temporal_evidence is not None:
            payload["temporal_evidence"] = self.temporal_evidence.to_dict()
        return payload

    @property
    def manifest_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PairSplitManifest":
        if not isinstance(payload, Mapping):
            raise TypeError("pair split manifest must be a JSON object")
        version = payload.get("format_version")
        temporal = version == cls.TEMPORAL_FORMAT_VERSION
        if version not in {cls.FORMAT_VERSION, cls.TEMPORAL_FORMAT_VERSION}:
            raise ValueError("unsupported pair split manifest format_version")
        _exact_keys(
            payload,
            (
                "dataset_file_sha256",
                "format_version",
                "manifest_sha256",
                "test_pair_sha256",
                *(("temporal_evidence",) if temporal else ()),
                "train_pair_sha256",
                "validation_pair_sha256",
            ),
            "pair split manifest",
        )
        for name in (
            "train_pair_sha256",
            "validation_pair_sha256",
            "test_pair_sha256",
        ):
            if not isinstance(payload[name], list):
                raise ValueError(f"{name} must be a JSON array")
        manifest = cls(
            dataset_file_sha256=payload["dataset_file_sha256"],
            train_pair_sha256=tuple(payload["train_pair_sha256"]),
            validation_pair_sha256=tuple(payload["validation_pair_sha256"]),
            test_pair_sha256=tuple(payload["test_pair_sha256"]),
            temporal_evidence=(
                PairTemporalEvidenceManifest.from_dict(
                    payload["temporal_evidence"]
                )
                if temporal
                else None
            ),
        )
        if payload["manifest_sha256"] != manifest.manifest_sha256:
            raise ValueError("manifest_sha256 does not match pair split manifest")
        if manifest.to_dict() != dict(payload):
            raise ValueError("pair split manifest is not canonical")
        return manifest


def load_pair_split_manifest(path: PathLike) -> PairSplitManifest:
    """Load a strict, canonical split manifest from JSON."""

    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise PairSplitError(f"cannot read pair split manifest {source}: {error}") from error
    payload = _strict_json_object(text, "pair split manifest JSON")
    try:
        return PairSplitManifest.from_dict(payload)
    except (TypeError, ValueError) as error:
        raise PairSplitError(f"invalid pair split manifest: {error}") from error


def _lineage_hashes(pair: GraphPairArtifact) -> set[str]:
    manifest = pair.manifest
    return {
        manifest.query_source_sha256,
        manifest.candidate_source_sha256,
        manifest.query_parent_graph_sha256,
        manifest.candidate_parent_graph_sha256,
        manifest.query_graph_sha256,
        manifest.candidate_graph_sha256,
    }


@dataclass(frozen=True)
class _SourceWindow:
    source_id: str
    source_sha256: str
    pair_kind: Literal["benign_derived", "report_derived"]
    first_timestamp: float
    last_timestamp: float


def _source_windows(
    evidence: PairTemporalEvidenceManifest,
) -> Mapping[str, _SourceWindow]:
    """Aggregate sampled graph intervals by immutable raw-source identity."""

    source_id_to_hash: dict[str, str] = {}
    source_hash_to_id: dict[str, str] = {}
    grouped: dict[str, list[PairTemporalObservation]] = {}
    for item in evidence.observations:
        prior_hash = source_id_to_hash.setdefault(item.source_id, item.source_sha256)
        if prior_hash != item.source_sha256:
            raise PairSplitError(
                f"source ID {item.source_id!r} maps to multiple source hashes"
            )
        prior_id = source_hash_to_id.setdefault(item.source_sha256, item.source_id)
        if prior_id != item.source_id:
            raise PairSplitError(
                f"source hash {item.source_sha256!r} maps to multiple source IDs"
            )
        grouped.setdefault(item.source_sha256, []).append(item)

    windows = {}
    for source_sha256, rows in grouped.items():
        kinds = {row.pair_kind for row in rows}
        if len(kinds) != 1:
            raise PairSplitError(
                "one immutable source window cannot be both benign- and report-derived"
            )
        windows[source_sha256] = _SourceWindow(
            source_id=rows[0].source_id,
            source_sha256=source_sha256,
            pair_kind=rows[0].pair_kind,
            first_timestamp=min(row.first_timestamp for row in rows),
            last_timestamp=max(row.last_timestamp for row in rows),
        )
    return windows


def _assert_nonoverlapping_boundaries(
    earlier: Sequence[_SourceWindow],
    later: Sequence[_SourceWindow],
    boundary_name: str,
) -> None:
    if not earlier or not later:
        raise PairSplitError(f"{boundary_name} requires non-empty source-window groups")
    latest_earlier = max(window.last_timestamp for window in earlier)
    earliest_later = min(window.first_timestamp for window in later)
    if earliest_later <= latest_earlier:
        raise PairSplitError(
            f"{boundary_name} source windows overlap or tie: "
            f"earlier_end={latest_earlier}, later_start={earliest_later}"
        )


def _chronological_memberships(
    dataset: GraphPairDataset,
    evidence: PairTemporalEvidenceManifest,
) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """Derive pair memberships from chronological benign source windows."""

    if evidence.dataset_file_sha256 != dataset.manifest.file_sha256:
        raise PairSplitError("temporal evidence targets a different pair dataset file")
    windows = _source_windows(evidence)
    benign_windows = tuple(
        window
        for window in windows.values()
        if window.pair_kind == "benign_derived"
    )
    if len(benign_windows) < 10:
        raise PairSplitError(
            "chronological 8:1:1 requires at least ten benign source windows"
        )
    timed = tuple(
        TimedItem(window.first_timestamp, window.source_sha256)
        for window in benign_windows
    )
    try:
        window_split = chronological_8_1_1(timed)
    except ValueError as error:
        raise PairSplitError(f"cannot split benign source windows: {error}") from error
    window_groups = {
        "train": {item.item_id for item in window_split.train},
        "validation": {item.item_id for item in window_split.validation},
        "test": {item.item_id for item in window_split.test},
    }
    by_hash = windows
    _assert_nonoverlapping_boundaries(
        [by_hash[value] for value in window_groups["train"]],
        [by_hash[value] for value in window_groups["validation"]],
        "train/validation",
    )
    _assert_nonoverlapping_boundaries(
        [by_hash[value] for value in window_groups["validation"]],
        [by_hash[value] for value in window_groups["test"]],
        "validation/test",
    )

    latest_benign = max(window.last_timestamp for window in benign_windows)
    attack_windows = tuple(
        window
        for window in windows.values()
        if window.pair_kind == "report_derived"
    )
    for window in attack_windows:
        if window.first_timestamp <= latest_benign:
            raise PairSplitError(
                "report-derived attack window must start strictly after every "
                f"benign window; attack_source={window.source_id!r}, "
                f"attack_start={window.first_timestamp}, benign_end={latest_benign}"
            )

    observations_by_pair: dict[str, list[PairTemporalObservation]] = {}
    for item in evidence.observations:
        observations_by_pair.setdefault(item.pair_sha256, []).append(item)
    train = []
    validation = []
    test = []
    for pair in dataset.pairs:
        rows = observations_by_pair.get(pair.pair_sha256, [])
        if pair.manifest.pair_kind == "report_derived":
            if len(rows) != 1 or rows[0].role != "candidate":
                raise PairSplitError(
                    f"report pair {pair.manifest.pair_id!r} lacks one attack-window record"
                )
            test.append(pair.pair_sha256)
            continue
        if len(rows) != 2 or {row.role for row in rows} != {"query", "candidate"}:
            raise PairSplitError(
                f"benign pair {pair.manifest.pair_id!r} lacks query/candidate time records"
            )
        source_hashes = {row.source_sha256 for row in rows}
        memberships = {
            group
            for group, hashes in window_groups.items()
            if source_hashes.issubset(hashes)
        }
        if len(memberships) != 1:
            raise PairSplitError(
                f"benign pair {pair.manifest.pair_id!r} crosses chronological "
                "source-window boundaries"
            )
        membership = memberships.pop()
        if membership == "train":
            train.append(pair.pair_sha256)
        elif membership == "validation":
            validation.append(pair.pair_sha256)
        else:
            test.append(pair.pair_sha256)
    if not train or not validation or not test:
        raise PairSplitError(
            "chronological source-window split must yield non-empty pair groups"
        )
    return tuple(train), tuple(validation), tuple(test)


def validate_pair_split(
    dataset: GraphPairDataset, split: PairSplitManifest
) -> Tuple[GraphPairArtifact, ...]:
    """Return training pairs only after provenance and leakage validation."""

    if split.dataset_file_sha256 != dataset.manifest.file_sha256:
        raise PairSplitError("split manifest targets a different pair dataset file")
    if split.temporal_evidence is not None:
        expected_evidence = derive_pair_temporal_evidence(dataset)
        if split.temporal_evidence != expected_evidence:
            raise PairSplitError(
                "split temporal evidence does not match canonical pair timestamps"
            )
        expected_memberships = _chronological_memberships(
            dataset, split.temporal_evidence
        )
        actual_memberships = (
            split.train_pair_sha256,
            split.validation_pair_sha256,
            split.test_pair_sha256,
        )
        if actual_memberships != expected_memberships:
            raise PairSplitError(
                "pair memberships do not match the chronological temporal evidence"
            )
    declared = (
        set(split.train_pair_sha256)
        | set(split.validation_pair_sha256)
        | set(split.test_pair_sha256)
    )
    available = set(dataset.manifest.pair_sha256)
    if declared != available:
        raise PairSplitError(
            "split manifest must assign every dataset pair exactly once; "
            f"missing={sorted(available - declared)}, unknown={sorted(declared - available)}"
        )
    by_hash = dataset.by_hash
    train = tuple(by_hash[value] for value in split.train_pair_sha256)
    non_benign = [
        pair.manifest.pair_id
        for pair in train
        if pair.manifest.pair_kind != "benign_derived"
    ]
    if non_benign:
        raise PairSplitError(
            "matching training accepts only benign-derived pairs; "
            f"report-derived pair IDs={non_benign}"
        )

    evaluation_hashes = split.validation_pair_sha256 + split.test_pair_sha256
    train_lineage = set().union(*(_lineage_hashes(pair) for pair in train))
    evaluation_lineage = set().union(
        *(_lineage_hashes(by_hash[value]) for value in evaluation_hashes)
    ) if evaluation_hashes else set()
    overlap = sorted(train_lineage & evaluation_lineage)
    if overlap:
        raise PairSplitError(
            "training/evaluation lineage leakage detected for SHA-256 values "
            f"{overlap}"
        )
    return train


def build_pair_split_manifest(
    dataset: GraphPairDataset,
    *,
    train_pair_sha256: Sequence[str],
    validation_pair_sha256: Sequence[str] = (),
    test_pair_sha256: Sequence[str] = (),
) -> PairSplitManifest:
    """Construct and immediately validate a corpus-bound split manifest."""

    split = PairSplitManifest(
        dataset_file_sha256=dataset.manifest.file_sha256,
        train_pair_sha256=tuple(train_pair_sha256),
        validation_pair_sha256=tuple(validation_pair_sha256),
        test_pair_sha256=tuple(test_pair_sha256),
    )
    validate_pair_split(dataset, split)
    return split


def build_chronological_pair_split(
    dataset: GraphPairDataset,
) -> PairSplitManifest:
    """Build a hash-bound 8:1:1 split from observed canonical-edge time.

    Benign raw-source windows are split chronologically.  Each benign pair's
    query and candidate sources must land in the same group; crossing a time
    boundary is rejected instead of silently dropping the pair.  Every
    report-derived candidate is assigned to test only after its attack-log
    window is verified to start strictly after all benign windows.
    """

    evidence = derive_pair_temporal_evidence(dataset)
    train, validation, test = _chronological_memberships(dataset, evidence)
    split = PairSplitManifest(
        dataset_file_sha256=dataset.manifest.file_sha256,
        train_pair_sha256=train,
        validation_pair_sha256=validation,
        test_pair_sha256=test,
        temporal_evidence=evidence,
    )
    validate_pair_split(dataset, split)
    return split


@dataclass(frozen=True)
class TensorizedGraphPair:
    """One graph-pair artifact represented in a shared TransE space."""

    pair_sha256: str
    pair_id: str
    query: GraphTensor
    provenance: GraphTensor
    label: bool

    def __post_init__(self) -> None:
        require_sha256(self.pair_sha256, "pair_sha256")
        if not isinstance(self.pair_id, str) or not self.pair_id:
            raise ValueError("pair_id must be non-empty text")
        self.query.validate()
        self.provenance.validate()
        if self.query.num_graphs != 1 or self.provenance.num_graphs != 1:
            raise ValueError("each TensorizedGraphPair must contain two single graphs")
        if not isinstance(self.label, bool):
            raise TypeError("label must be boolean")


def _graph_with_dtype(tensor: GraphTensor, dtype: torch.dtype) -> GraphTensor:
    if not dtype.is_floating_point:
        raise TypeError("graph feature dtype must be floating point")
    return GraphTensor(
        node_features=tensor.node_features.to(dtype=dtype),
        edge_index=tensor.edge_index,
        edge_features=tensor.edge_features.to(dtype=dtype),
        node_types=tensor.node_types,
        batch=tensor.batch,
    )


def _reject_oov(
    pair: GraphPairArtifact,
    embedder: TransEEmbedder,
    *,
    role: Literal["query", "provenance"],
) -> None:
    graph = pair.query_graph if role == "query" else pair.candidate_graph
    missing_entities = sorted(
        {node.id for node in graph.nodes}.difference(embedder.entity_ids)
    )
    missing_relations = sorted(
        {edge.relation for edge in graph.edges}.difference(embedder.relation_ids)
    )
    if missing_entities or missing_relations:
        raise PairTensorizationError(
            f"{role} graph for pair {pair.manifest.pair_id!r} is outside the fitted "
            "TransE vocabulary; "
            f"entities={missing_entities}, relations={missing_relations}"
        )


def tensorize_graph_pair(
    pair: GraphPairArtifact,
    embedder: TransEEmbedder,
    *,
    device: Union[str, torch.device] = "cpu",
    dtype: torch.dtype = torch.float32,
) -> TensorizedGraphPair:
    """Tensorize a pair without inventing query or provenance OOV vectors."""

    if not isinstance(pair, GraphPairArtifact):
        raise TypeError("pair must be a GraphPairArtifact")
    if not isinstance(embedder, TransEEmbedder) or not embedder.is_fitted:
        raise PairTensorizationError("pair tensorization requires a fitted TransEEmbedder")
    target = torch.device(device)
    _reject_oov(pair, embedder, role="query")
    _reject_oov(pair, embedder, role="provenance")
    try:
        query = tensorize_canonical_graph(pair.query_graph, embedder, device=target).tensor
        provenance = tensorize_canonical_graph(
            pair.candidate_graph, embedder, device=target
        ).tensor
    except PipelineAlignmentError as error:
        raise PairTensorizationError(
            f"pair {pair.manifest.pair_id!r} cannot be tensorized: {error}"
        ) from error
    return TensorizedGraphPair(
        pair_sha256=pair.pair_sha256,
        pair_id=pair.manifest.pair_id,
        query=_graph_with_dtype(query, dtype),
        provenance=_graph_with_dtype(provenance, dtype),
        label=pair.manifest.label,
    )


def collate_graph_tensors(graphs: Sequence[GraphTensor]) -> GraphTensor:
    """Concatenate single graphs with exact node offsets and graph IDs."""

    items = tuple(graphs)
    if not items:
        raise ValueError("at least one GraphTensor is required for collation")
    for graph in items:
        if not isinstance(graph, GraphTensor):
            raise TypeError("graphs must contain GraphTensor values")
        graph.validate()
        if graph.num_graphs != 1:
            raise ValueError("collation inputs must each contain exactly one graph")
    reference = items[0]
    for graph in items[1:]:
        if graph.node_feature_dim != reference.node_feature_dim:
            raise ValueError("all graphs must share the node feature dimension")
        if graph.edge_feature_dim != reference.edge_feature_dim:
            raise ValueError("all graphs must share the edge feature dimension")
        if graph.node_features.device != reference.node_features.device:
            raise ValueError("all graph tensors must share one device")
        if graph.node_features.dtype != reference.node_features.dtype:
            raise TypeError("all graph tensors must share one feature dtype")

    node_features = torch.cat([graph.node_features for graph in items], dim=0)
    edge_features = torch.cat([graph.edge_features for graph in items], dim=0)
    node_types = torch.cat([graph.node_types for graph in items], dim=0)
    edge_columns = []
    batch_rows = []
    node_offset = 0
    for graph_id, graph in enumerate(items):
        edge_columns.append(graph.edge_index + node_offset)
        batch_rows.append(
            torch.full(
                (graph.num_nodes,),
                graph_id,
                dtype=torch.long,
                device=graph.batch.device,
            )
        )
        node_offset += graph.num_nodes
    edge_index = torch.cat(edge_columns, dim=1)
    batch = torch.cat(batch_rows)
    result = GraphTensor(
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        node_types=node_types,
        batch=batch,
    )
    expected_edge_batch = torch.cat(
        [
            torch.full(
                (graph.num_edges,),
                graph_id,
                dtype=torch.long,
                device=graph.edge_index.device,
            )
            for graph_id, graph in enumerate(items)
        ]
    )
    if not torch.equal(result.edge_batch, expected_edge_batch):
        raise RuntimeError("collation produced an inconsistent edge_batch")
    return result


def collate_graph_pairs(
    pairs: Sequence[TensorizedGraphPair],
    *,
    expected_pairs: int = PAPER_GNN_BATCH_SIZE,
) -> MatchingBatch:
    """Collate exactly ``expected_pairs`` aligned query/provenance graphs."""

    items = tuple(pairs)
    if len(items) != expected_pairs:
        raise ValueError(f"collation requires exactly {expected_pairs} graph pairs")
    if not all(isinstance(pair, TensorizedGraphPair) for pair in items):
        raise TypeError("pairs must contain TensorizedGraphPair values")
    query = collate_graph_tensors([pair.query for pair in items])
    provenance = collate_graph_tensors([pair.provenance for pair in items])
    labels = torch.tensor(
        [float(pair.label) for pair in items],
        dtype=query.node_features.dtype,
        device=query.node_features.device,
    )
    batch = MatchingBatch(query=query, provenance=provenance, labels=labels)
    batch.validate(expected_pairs)
    return batch


def _step_seed(seed: int, absolute_step: int, epoch: int) -> int:
    payload = f"attackweaver-pair-batch-v1\x1f{seed}\x1f{absolute_step}\x1f{epoch}"
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")


class PaperPairBatchFactory:
    """Absolute-step deterministic paper-size batch factory with resume state."""

    STATE_VERSION = 1

    def __init__(
        self,
        dataset: GraphPairDataset,
        split: PairSplitManifest,
        embedder: TransEEmbedder,
        *,
        seed: int,
        sampling: SamplingMode = "without_replacement",
        device: Union[str, torch.device] = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be an explicit non-negative integer")
        if sampling not in {"without_replacement", "with_replacement"}:
            raise ValueError(
                "sampling must be 'without_replacement' or 'with_replacement'"
            )
        training_pairs = validate_pair_split(dataset, split)
        if sampling == "without_replacement" and len(training_pairs) < PAPER_GNN_BATCH_SIZE:
            raise PairSplitError(
                "without-replacement training requires at least 20 training pairs"
            )
        self.dataset_manifest = dataset.manifest
        self.split = split
        self.seed = seed
        self.sampling = sampling
        self.device = torch.device(device)
        self.dtype = dtype
        self._pairs = tuple(training_pairs)
        self._tensorized = tuple(
            tensorize_graph_pair(
                pair, embedder, device=self.device, dtype=self.dtype
            )
            for pair in self._pairs
        )
        self.next_step = 0

    @property
    def batches_per_epoch(self) -> int:
        if self.sampling == "with_replacement":
            return 1
        return len(self._tensorized) // PAPER_GNN_BATCH_SIZE

    def indices_for_step(self, absolute_step: int) -> Tuple[int, ...]:
        """Return the deterministic sample indices for an absolute step."""

        if (
            isinstance(absolute_step, bool)
            or not isinstance(absolute_step, int)
            or absolute_step < 0
        ):
            raise ValueError("absolute_step must be a non-negative integer")
        if self.sampling == "with_replacement":
            generator = random.Random(_step_seed(self.seed, absolute_step, absolute_step))
            return tuple(
                generator.randrange(len(self._tensorized))
                for _ in range(PAPER_GNN_BATCH_SIZE)
            )

        per_epoch = self.batches_per_epoch
        epoch = absolute_step // per_epoch
        within_epoch = absolute_step % per_epoch
        order = list(range(len(self._tensorized)))
        random.Random(_step_seed(self.seed, 0, epoch)).shuffle(order)
        start = within_epoch * PAPER_GNN_BATCH_SIZE
        selection = tuple(order[start : start + PAPER_GNN_BATCH_SIZE])
        if len(selection) != PAPER_GNN_BATCH_SIZE or len(set(selection)) != len(selection):
            raise RuntimeError("without-replacement sampler violated batch cardinality")
        return selection

    def batch_for_step(self, absolute_step: int) -> MatchingBatch:
        indices = self.indices_for_step(absolute_step)
        return collate_graph_pairs([self._tensorized[index] for index in indices])

    def __call__(self, absolute_step: int) -> MatchingBatch:
        if absolute_step != self.next_step:
            raise PairTrainingError(
                f"batch factory expected absolute step {self.next_step}, "
                f"received {absolute_step}"
            )
        batch = self.batch_for_step(absolute_step)
        self.next_step += 1
        return batch

    def _contract(self) -> Mapping[str, object]:
        return {
            "batch_size": PAPER_GNN_BATCH_SIZE,
            "dataset_manifest_sha256": self.dataset_manifest.manifest_sha256,
            "device": str(self.device),
            "dtype": str(self.dtype),
            "sampling": self.sampling,
            "seed": self.seed,
            "split_manifest_sha256": self.split.manifest_sha256,
            "training_pair_sha256": tuple(
                pair.pair_sha256 for pair in self._tensorized
            ),
        }

    def state_dict(self) -> Mapping[str, object]:
        return {
            "contract": dict(self._contract()),
            "next_step": self.next_step,
            "version": self.STATE_VERSION,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        required = {"contract", "next_step", "version"}
        if not isinstance(state, Mapping) or set(state) != required:
            raise PairTrainingCheckpointError("batch-factory state has an invalid schema")
        if state["version"] != self.STATE_VERSION:
            raise PairTrainingCheckpointError("unsupported batch-factory state version")
        if state["contract"] != self._contract():
            raise PairTrainingCheckpointError("batch-factory contract does not match")
        next_step = state["next_step"]
        if isinstance(next_step, bool) or not isinstance(next_step, int) or next_step < 0:
            raise PairTrainingCheckpointError("batch-factory next_step is invalid")
        self.next_step = next_step


@dataclass(frozen=True)
class PairTrainingRun:
    """Live components and bounded/full training result."""

    trainer: MatchingTrainer
    batch_factory: PaperPairBatchFactory
    summary: MatchingTrainingSummary
    dataset_manifest: GraphPairDatasetManifest
    split_manifest: PairSplitManifest


def _load_joint_checkpoint(
    path: PathLike,
    trainer: MatchingTrainer,
    factory: PaperPairBatchFactory,
) -> None:
    try:
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, TypeError) as error:
        raise PairTrainingCheckpointError(
            f"pair-training checkpoint cannot be loaded safely: {error}"
        ) from error
    required = {"factory_state", "trainer_state", "version"}
    if not isinstance(state, Mapping) or set(state) != required:
        raise PairTrainingCheckpointError("pair-training checkpoint has an invalid schema")
    if state["version"] != 1:
        raise PairTrainingCheckpointError("unsupported pair-training checkpoint version")
    trainer.load_state_dict(state["trainer_state"])  # type: ignore[arg-type]
    factory.load_state_dict(state["factory_state"])  # type: ignore[arg-type]
    if trainer.current_step != factory.next_step:
        raise PairTrainingCheckpointError(
            "trainer step and batch-factory step differ after checkpoint restore"
        )


def _save_joint_checkpoint(
    path: PathLike,
    trainer: MatchingTrainer,
    factory: PaperPairBatchFactory,
) -> None:
    if trainer.current_step != factory.next_step:
        raise PairTrainingCheckpointError(
            "trainer step and batch-factory step must match before checkpointing"
        )
    torch.save(
        {
            "factory_state": dict(factory.state_dict()),
            "trainer_state": dict(trainer.state_dict()),
            "version": 1,
        },
        Path(path),
    )


def train_matching_from_pairs(
    *,
    pair_jsonl_path: PathLike,
    split_manifest_path: PathLike,
    transe_checkpoint_path: PathLike,
    matching_config: MatchingConfig,
    seed: int,
    sampling: SamplingMode = "without_replacement",
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    resume_from: Optional[PathLike] = None,
    checkpoint_path: Optional[PathLike] = None,
    max_steps: Optional[int] = None,
) -> PairTrainingRun:
    """Execute paper-fixed matcher training from immutable pair artifacts.

    The production default, ``max_steps=None``, calls ``MatchingTrainer.fit``
    and therefore completes all 500,000 paper-fixed steps.  A positive
    ``max_steps`` creates a deliberately partial, resumable checkpoint while
    retaining the same 500,000-step trainer contract; it is intended for
    smoke tests, preemption windows, and scheduled checkpointing.
    """

    if not isinstance(matching_config, MatchingConfig):
        raise TypeError("matching_config must be a MatchingConfig")
    if max_steps is not None and (
        isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0
    ):
        raise ValueError("max_steps must be a positive integer when specified")
    dataset = load_graph_pair_jsonl(pair_jsonl_path)
    split = load_pair_split_manifest(split_manifest_path)
    embedder = TransEEmbedder.load(transe_checkpoint_path, device=device)
    factory = PaperPairBatchFactory(
        dataset,
        split,
        embedder,
        seed=seed,
        sampling=sampling,
        device=device,
        dtype=dtype,
    )
    # Model initialization is derived from the same explicit run seed without
    # consuming the caller's ambient CPU RNG stream.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = AttackWeaverMatcher(
            node_feature_dim=embedder.config.embedding_dim,
            edge_feature_dim=embedder.config.embedding_dim,
            config=matching_config,
        ).to(device=torch.device(device), dtype=dtype)
    trainer = MatchingTrainer(model, MatchingTrainingConfig(seed=seed))
    if resume_from is not None:
        _load_joint_checkpoint(resume_from, trainer, factory)

    start_step = trainer.current_step
    last_result: Optional[MatchingStepResult] = None
    try:
        if max_steps is None:
            summary = trainer.fit(factory)
        else:
            target = min(trainer.config.total_steps, trainer.current_step + max_steps)
            while trainer.current_step < target:
                last_result = trainer._train_one_step(factory(trainer.current_step))
            summary = MatchingTrainingSummary(
                start_step=start_step,
                final_step=trainer.current_step,
                last_result=last_result,
            )
    except Exception:
        # A factory hands a batch to the trainer before optimization.  If the
        # trainer rejects that batch/loss, roll the cursor back to the last
        # committed optimization step so an inspected live run stays coherent.
        factory.next_step = trainer.current_step
        raise
    if checkpoint_path is not None:
        _save_joint_checkpoint(checkpoint_path, trainer, factory)
    return PairTrainingRun(trainer, factory, summary, dataset.manifest, split)


__all__ = [
    "GraphPairDataset",
    "GraphPairDatasetManifest",
    "PairDatasetError",
    "PairSplitError",
    "PairSplitManifest",
    "PairTemporalEvidenceManifest",
    "PairTemporalObservation",
    "PairTensorizationError",
    "PairTrainingCheckpointError",
    "PairTrainingError",
    "PairTrainingRun",
    "PaperPairBatchFactory",
    "SamplingMode",
    "TensorizedGraphPair",
    "build_chronological_pair_split",
    "build_pair_split_manifest",
    "collate_graph_pairs",
    "collate_graph_tensors",
    "derive_pair_temporal_evidence",
    "load_graph_pair_jsonl",
    "load_pair_split_manifest",
    "tensorize_graph_pair",
    "train_matching_from_pairs",
    "validate_pair_split",
]
