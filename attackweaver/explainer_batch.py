"""Dataset-family RQ2 execution over a hash-bound graph-pair test split.

The single-pair explainers in :mod:`attackweaver.explainers` are intentionally
small algorithm implementations.  This module supplies their production batch
boundary: it verifies the pair/split/TransE/matcher lineage, fits PGExplainer
and CGIB only on the declared training membership, explains every test pair,
binds every score to complete per-edge labels, and emits one canonical
``ExplanationArtifact`` file per method/pair plus a strict batch manifest.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch

from .explainers import (
    AttackWeaverExplainer,
    AttackWeaverExplainerConfig,
    CGIBExplainer,
    CGIBExplainerConfig,
    ExplanationArtifact,
    GNNExplainer,
    GNNExplainerConfig,
    PGExplainer,
    PGExplainerConfig,
    verify_explanation_artifact,
)
from .edge_observations import (
    PairEdgeObservation,
    canonical_edge_observation_source_id,
    pair_scoped_edge_observation_id,
)
from .edge_label_truth import (
    EdgeLabelSourceBinding,
    ReviewedEdgeAnnotationArtifact,
    load_edge_label_source,
)
from .json_protocol import parse_strict_json_object
from .matcher_inference import (
    BoundMatcherRuntime,
    MatcherInferenceError,
    PathLike,
    load_bound_matcher_runtime,
)
from .pair_training import tensorize_graph_pair
from .perturbations import canonical_edge_identifier
from .query import QueryGraphArtifact, canonical_json_sha256, require_sha256
from .training import PAPER_GNN_TRAINING_STEPS


_METHODS = ("attackweaver", "gnnexplainer", "pgexplainer", "cgib")
_LABEL_VERSION = "attackweaver.rq2-edge-labels.v3"
_BATCH_VERSION = "attackweaver.explanation-batch.v2"
_BATCH_RECORD_VERSION = "attackweaver.explanation-batch-record.v1"

ExplainerConfiguration = Union[
    AttackWeaverExplainerConfig,
    GNNExplainerConfig,
    PGExplainerConfig,
    CGIBExplainerConfig,
]


class ExplainerBatchError(RuntimeError):
    """Raised when an RQ2 batch input or output is incomplete or unbound."""


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _file_sha256(path: PathLike) -> str:
    source = Path(path)
    try:
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError as error:
        raise ExplainerBatchError(f"cannot hash artifact {source}: {error}") from error


def _exact_keys(
    payload: Mapping[str, Any], expected: Iterable[str], artifact_name: str
) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{artifact_name} must be a JSON object")
    required = set(expected)
    actual = set(payload)
    if actual != required:
        raise ValueError(
            f"invalid {artifact_name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field_name} must be trimmed non-empty text")
    return value


def _read_strict_object(path: PathLike, artifact_name: str) -> Mapping[str, object]:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise ExplainerBatchError(f"cannot read {artifact_name} {source}: {error}") from error
    try:
        return parse_strict_json_object(text)
    except ValueError as error:
        raise ExplainerBatchError(f"invalid {artifact_name}: {error}") from error


def _atomic_write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_bytes(payload) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _configuration_class(method: str):
    return {
        "attackweaver": AttackWeaverExplainerConfig,
        "gnnexplainer": GNNExplainerConfig,
        "pgexplainer": PGExplainerConfig,
        "cgib": CGIBExplainerConfig,
    }[method]


def _validate_method_configuration(
    method: str, configuration: object
) -> ExplainerConfiguration:
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}")
    expected = _configuration_class(method)
    if not isinstance(configuration, expected):
        raise TypeError(f"{method} requires {expected.__name__}")
    return configuration


@dataclass(frozen=True)
class EdgeLabelRecord:
    """Complete, ordered labels for every candidate edge in one test pair."""

    pair_id: str
    pair_sha256: str
    canonical_edge_ids: Tuple[str, ...]
    observation_edge_ids: Tuple[str, ...]
    labels: Tuple[bool, ...]
    annotation_source: EdgeLabelSourceBinding

    def __post_init__(self) -> None:
        object.__setattr__(self, "pair_id", _text(self.pair_id, "pair_id"))
        require_sha256(self.pair_sha256, "pair_sha256")
        canonical_edge_ids = tuple(
            canonical_edge_observation_source_id(value)
            for value in self.canonical_edge_ids
        )
        observation_edge_ids = tuple(
            _text(value, "observation edge ID") for value in self.observation_edge_ids
        )
        labels = tuple(self.labels)
        if (
            not canonical_edge_ids
            or len(canonical_edge_ids) != len(labels)
            or len(observation_edge_ids) != len(labels)
        ):
            raise ValueError(
                "canonical IDs, observation IDs, and labels must align and be non-empty"
            )
        if len(set(canonical_edge_ids)) != len(canonical_edge_ids) or len(
            set(observation_edge_ids)
        ) != len(observation_edge_ids):
            raise ValueError("edge identities must be unique within one pair")
        if any(not isinstance(value, bool) for value in labels):
            raise ValueError("edge labels must be boolean")
        if not isinstance(self.annotation_source, EdgeLabelSourceBinding):
            raise TypeError("annotation_source must be an EdgeLabelSourceBinding")
        expected_by_edge = self.annotation_source.expected_labels_by_edge_id
        if self.annotation_source.source_kind == "reviewed_edge_annotation":
            reviewed = self.annotation_source.source_artifact
            assert isinstance(reviewed, ReviewedEdgeAnnotationArtifact)
            if (
                reviewed.pair_id != self.pair_id
                or reviewed.pair_sha256 != self.pair_sha256
                or reviewed.canonical_edge_ids != canonical_edge_ids
            ):
                raise ValueError(
                    "reviewed edge annotation differs from its edge-label record"
                )
        replayed = tuple(bool(expected_by_edge.get(edge_id, False)) for edge_id in canonical_edge_ids)
        if labels != replayed:
            raise ValueError("edge labels do not replay from their annotation source")
        expected_observation_ids = tuple(
            pair_scoped_edge_observation_id(
                self.pair_id, self.pair_sha256, canonical_edge_id
            )
            for canonical_edge_id in canonical_edge_ids
        )
        if observation_edge_ids != expected_observation_ids:
            raise ValueError(
                "observation edge IDs do not bind the record pair and canonical edges"
            )
        object.__setattr__(self, "canonical_edge_ids", canonical_edge_ids)
        object.__setattr__(self, "observation_edge_ids", observation_edge_ids)
        object.__setattr__(self, "labels", labels)

    @property
    def edge_ids(self) -> Tuple[str, ...]:
        """IDs consumed by explainers and long-form RQ2 evaluators."""

        return self.observation_edge_ids

    @property
    def observations(self) -> Tuple[PairEdgeObservation, ...]:
        return tuple(
            PairEdgeObservation(
                pair_id=self.pair_id,
                pair_sha256=self.pair_sha256,
                canonical_edge_id=canonical_edge_id,
                observation_edge_id=observation_edge_id,
                label=label,
            )
            for canonical_edge_id, observation_edge_id, label in zip(
                self.canonical_edge_ids,
                self.observation_edge_ids,
                self.labels,
            )
        )

    def _content_dict(self) -> Dict[str, object]:
        return {
            "annotation_source": self.annotation_source.to_dict(),
            "canonical_edge_ids": list(self.canonical_edge_ids),
            "labels": list(self.labels),
            "observation_edge_ids": list(self.observation_edge_ids),
            "pair_id": self.pair_id,
            "pair_sha256": self.pair_sha256,
        }

    @property
    def record_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["record_sha256"] = self.record_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EdgeLabelRecord":
        _exact_keys(
            payload,
            (
                "canonical_edge_ids",
                "annotation_source",
                "labels",
                "observation_edge_ids",
                "pair_id",
                "pair_sha256",
                "record_sha256",
            ),
            "edge label record",
        )
        for name in ("canonical_edge_ids", "observation_edge_ids", "labels"):
            if not isinstance(payload[name], list):
                raise ValueError("edge label identities and labels must be arrays")
        if not isinstance(payload["annotation_source"], Mapping):
            raise ValueError("edge-label annotation_source must be an object")
        record = cls(
            pair_id=payload["pair_id"],
            pair_sha256=payload["pair_sha256"],
            canonical_edge_ids=tuple(payload["canonical_edge_ids"]),
            observation_edge_ids=tuple(payload["observation_edge_ids"]),
            labels=tuple(payload["labels"]),
            annotation_source=EdgeLabelSourceBinding.from_dict(
                payload["annotation_source"]
            ),
        )
        if payload["record_sha256"] != record.record_sha256:
            raise ValueError("edge label record_sha256 mismatch")
        return record


@dataclass(frozen=True)
class ExplanationEdgeLabelArtifact:
    """Dataset-family edge truth bound to one exact test split."""

    dataset_family: str
    pair_dataset_manifest_sha256: str
    pair_dataset_file_sha256: str
    pair_split_manifest_sha256: str
    test_pair_sha256: Tuple[str, ...]
    records: Tuple[EdgeLabelRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "dataset_family", _text(self.dataset_family, "dataset_family")
        )
        for name in (
            "pair_dataset_manifest_sha256",
            "pair_dataset_file_sha256",
            "pair_split_manifest_sha256",
        ):
            require_sha256(getattr(self, name), name)
        test_hashes = tuple(self.test_pair_sha256)
        for value in test_hashes:
            require_sha256(value, "test_pair_sha256")
        if not test_hashes or len(set(test_hashes)) != len(test_hashes):
            raise ValueError("test_pair_sha256 must be non-empty and unique")
        records = tuple(self.records)
        if not records or not all(isinstance(row, EdgeLabelRecord) for row in records):
            raise ValueError("edge label artifact requires records")
        if tuple(row.pair_sha256 for row in records) != test_hashes:
            raise ValueError("edge label record membership/order differs from test split")
        if len({row.pair_id for row in records}) != len(records):
            raise ValueError("edge label pair IDs must be unique")
        observation_ids = tuple(
            observation.observation_edge_id
            for row in records
            for observation in row.observations
        )
        if len(set(observation_ids)) != len(observation_ids):
            raise ValueError(
                "pair-scoped observation edge IDs must be globally unique"
            )
        observed_classes = {label for row in records for label in row.labels}
        if observed_classes != {False, True}:
            raise ValueError(
                "dataset-family edge labels must include positive and negative edges"
            )
        object.__setattr__(self, "test_pair_sha256", test_hashes)
        object.__setattr__(self, "records", records)

    @property
    def by_pair_sha256(self) -> Mapping[str, EdgeLabelRecord]:
        return MappingProxyType({row.pair_sha256: row for row in self.records})

    @property
    def observations(self) -> Tuple[PairEdgeObservation, ...]:
        """Flatten exact test-split order for long-form RQ2 production."""

        return tuple(
            observation
            for record in self.records
            for observation in record.observations
        )

    @property
    def observation_labels(self) -> Mapping[str, bool]:
        """Global observation ID -> reviewed edge label mapping."""

        return MappingProxyType(
            {
                observation.observation_edge_id: observation.label
                for observation in self.observations
            }
        )

    @property
    def observation_bindings(self) -> Mapping[str, Mapping[str, object]]:
        """Global IDs with pair/canonical provenance for raw-evidence producers."""

        return MappingProxyType(
            {
                observation.observation_edge_id: MappingProxyType(
                    observation.to_dict()
                )
                for observation in self.observations
            }
        )

    def _content_dict(self) -> Dict[str, object]:
        return {
            "dataset_family": self.dataset_family,
            "format_version": _LABEL_VERSION,
            "pair_dataset_file_sha256": self.pair_dataset_file_sha256,
            "pair_dataset_manifest_sha256": self.pair_dataset_manifest_sha256,
            "pair_split_manifest_sha256": self.pair_split_manifest_sha256,
            "partition": "test",
            "records": [row.to_dict() for row in self.records],
            "test_pair_sha256": list(self.test_pair_sha256),
        }

    @property
    def artifact_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExplanationEdgeLabelArtifact":
        _exact_keys(
            payload,
            (
                "artifact_sha256",
                "dataset_family",
                "format_version",
                "pair_dataset_file_sha256",
                "pair_dataset_manifest_sha256",
                "pair_split_manifest_sha256",
                "partition",
                "records",
                "test_pair_sha256",
            ),
            "RQ2 edge label artifact",
        )
        if payload["format_version"] != _LABEL_VERSION or payload["partition"] != "test":
            raise ValueError("unsupported RQ2 edge label artifact version/partition")
        if not isinstance(payload["records"], list) or not isinstance(
            payload["test_pair_sha256"], list
        ):
            raise ValueError("RQ2 edge-label records and membership must be arrays")
        artifact = cls(
            dataset_family=payload["dataset_family"],
            pair_dataset_manifest_sha256=payload["pair_dataset_manifest_sha256"],
            pair_dataset_file_sha256=payload["pair_dataset_file_sha256"],
            pair_split_manifest_sha256=payload["pair_split_manifest_sha256"],
            test_pair_sha256=tuple(payload["test_pair_sha256"]),
            records=tuple(EdgeLabelRecord.from_dict(row) for row in payload["records"]),
        )
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("RQ2 edge label artifact_sha256 mismatch")
        if artifact.to_dict() != dict(payload):
            raise ValueError("RQ2 edge label artifact is not canonical")
        return artifact


def _reviewed_annotation_sha256(query: QueryGraphArtifact) -> str:
    review = query.reviews[0]
    return canonical_json_sha256(
        {
            "attack_edges": [
                {"head": edge.head, "relation": edge.relation, "tail": edge.tail}
                for edge in review.attack_edges
            ],
            "attack_node_ids": list(review.attack_node_ids),
            "audit_sha256": query.audit_sha256,
            "audit_source_id": query.audit_source_id,
            "consensus_sha256": query.consensus_sha256,
            "format_version": "attackweaver-report-annotation-v1",
        }
    )


def _verify_annotation_source_pair_binding(
    source: EdgeLabelSourceBinding, pair: object
) -> None:
    """Bind one replayable edge source to the exact graph-pair candidate."""

    if not hasattr(pair, "manifest") or not hasattr(pair, "candidate_graph"):
        raise TypeError("pair must be a GraphPairArtifact")
    manifest = pair.manifest
    if source.source_kind == "query_graph_artifact":
        query = source.source_artifact
        assert isinstance(query, QueryGraphArtifact)
        if manifest.pair_kind != "report_derived":
            raise ValueError(
                "QueryGraphArtifact edge truth is valid only for report-derived pairs"
            )
        query_nodes = {node.id for node in query.graph.nodes}
        query_edges = {edge.triple for edge in query.graph.edges}
        review = query.reviews[0]
        if not set(review.attack_node_ids).issubset(query_nodes) or not set(
            review.attack_edges
        ).issubset(query_edges):
            raise ValueError(
                "query consensus attack annotation is not grounded in its query graph"
            )
        lineage = {
            "annotation_sha256": _reviewed_annotation_sha256(query),
            "candidate_source_id": query.audit_source_id,
            "candidate_source_sha256": query.audit_sha256,
            "query_artifact_sha256": query.artifact_sha256,
            "query_config_sha256": query.extractor_config_sha256,
            "query_graph_sha256": query.graph_sha256,
            "query_parent_graph_sha256": query.graph_sha256,
            "query_source_id": query.report_source_id,
            "query_source_sha256": query.report_sha256,
            "review_consensus_sha256": query.consensus_sha256,
        }
        mismatches = [
            name for name, expected in lineage.items() if getattr(manifest, name) != expected
        ]
        if mismatches:
            raise ValueError(
                "query edge-label source differs from graph-pair lineage: "
                + ", ".join(sorted(mismatches))
            )
        candidate_nodes = {node.id for node in pair.candidate_graph.nodes}
        candidate_edges = {edge.triple for edge in pair.candidate_graph.edges}
        replayed_pair_label = set(review.attack_node_ids).issubset(
            candidate_nodes
        ) and set(review.attack_edges).issubset(candidate_edges)
        if manifest.label is not replayed_pair_label:
            raise ValueError(
                "report-derived graph-pair label does not replay from query consensus"
            )
        return

    annotation = source.source_artifact
    assert isinstance(annotation, ReviewedEdgeAnnotationArtifact)
    if manifest.pair_kind != "benign_derived":
        raise ValueError(
            "report-derived pairs must use their QueryGraphArtifact annotation"
        )
    if (
        annotation.pair_id != manifest.pair_id
        or annotation.pair_sha256 != pair.pair_sha256
        or annotation.candidate_graph_sha256 != manifest.candidate_graph_sha256
    ):
        raise ValueError("reviewed edge annotation targets a different graph pair")
    expected_edge_ids = tuple(
        canonical_edge_identifier(edge) for edge in pair.candidate_graph.edges
    )
    if annotation.canonical_edge_ids != expected_edge_ids:
        raise ValueError(
            "reviewed edge annotation does not cover candidate edges exactly"
        )


def build_explanation_edge_labels(
    *,
    pair_jsonl_path: PathLike,
    split_manifest_path: PathLike,
    dataset_family: str,
    annotation_source_paths_by_pair_id: Mapping[str, PathLike],
) -> ExplanationEdgeLabelArtifact:
    """Replay reviewed sources over exact pair and candidate-edge membership."""

    from .pair_training import load_graph_pair_jsonl, load_pair_split_manifest, validate_pair_split

    if not isinstance(annotation_source_paths_by_pair_id, Mapping):
        raise TypeError("annotation_source_paths_by_pair_id must be a mapping")
    dataset = load_graph_pair_jsonl(pair_jsonl_path)
    split = load_pair_split_manifest(split_manifest_path)
    validate_pair_split(dataset, split)
    test_pairs = tuple(dataset.by_hash[value] for value in split.test_pair_sha256)
    expected_ids = {pair.manifest.pair_id for pair in test_pairs}
    if set(annotation_source_paths_by_pair_id) != expected_ids:
        raise ValueError("annotation-source pair membership must equal the test split exactly")
    records = []
    for pair in test_pairs:
        edge_ids = tuple(
            canonical_edge_identifier(edge) for edge in pair.candidate_graph.edges
        )
        source = load_edge_label_source(
            annotation_source_paths_by_pair_id[pair.manifest.pair_id]
        )
        _verify_annotation_source_pair_binding(source, pair)
        replayed = source.expected_labels_by_edge_id
        records.append(
            EdgeLabelRecord(
                pair_id=pair.manifest.pair_id,
                pair_sha256=pair.pair_sha256,
                canonical_edge_ids=edge_ids,
                observation_edge_ids=tuple(
                    pair_scoped_edge_observation_id(
                        pair.manifest.pair_id,
                        pair.pair_sha256,
                        edge_id,
                    )
                    for edge_id in edge_ids
                ),
                labels=tuple(bool(replayed.get(edge_id, False)) for edge_id in edge_ids),
                annotation_source=source,
            )
        )
    return ExplanationEdgeLabelArtifact(
        dataset_family=dataset_family,
        pair_dataset_manifest_sha256=dataset.manifest.manifest_sha256,
        pair_dataset_file_sha256=dataset.manifest.file_sha256,
        pair_split_manifest_sha256=split.manifest_sha256,
        test_pair_sha256=split.test_pair_sha256,
        records=tuple(records),
    )


def load_explanation_edge_labels(path: PathLike) -> ExplanationEdgeLabelArtifact:
    payload = _read_strict_object(path, "RQ2 edge label artifact")
    try:
        return ExplanationEdgeLabelArtifact.from_dict(payload)
    except (TypeError, ValueError) as error:
        raise ExplainerBatchError(f"invalid RQ2 edge label artifact: {error}") from error


def write_explanation_edge_labels(
    artifact: ExplanationEdgeLabelArtifact, path: PathLike
) -> None:
    if not isinstance(artifact, ExplanationEdgeLabelArtifact):
        raise TypeError("artifact must be an ExplanationEdgeLabelArtifact")
    _atomic_write(Path(path), artifact.to_dict())


def _safe_relative_path(value: object) -> str:
    text = _text(value, "artifact_relative_path")
    if "\\" in text or "\x00" in text:
        raise ValueError("artifact_relative_path contains an unsafe separator")
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or "." in path.parts:
        raise ValueError("artifact_relative_path must be a safe relative POSIX path")
    if len(path.parts) != 2 or path.suffix != ".json":
        raise ValueError("artifact_relative_path must be method/file.json")
    return text


@dataclass(frozen=True)
class ExplanationBatchRecord:
    """Manifest reference to one separately persisted explanation artifact."""

    method: str
    pair_id: str
    pair_sha256: str
    edge_label_record_sha256: str
    explanation_artifact_sha256: str
    artifact_relative_path: str
    artifact_file_sha256: str

    def __post_init__(self) -> None:
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}")
        object.__setattr__(self, "pair_id", _text(self.pair_id, "pair_id"))
        for name in (
            "pair_sha256",
            "edge_label_record_sha256",
            "explanation_artifact_sha256",
            "artifact_file_sha256",
        ):
            require_sha256(getattr(self, name), name)
        object.__setattr__(
            self, "artifact_relative_path", _safe_relative_path(self.artifact_relative_path)
        )
        if PurePosixPath(self.artifact_relative_path).parts[0] != self.method:
            raise ValueError("artifact_relative_path must be rooted under its method")

    def _content_dict(self) -> Dict[str, object]:
        return {
            "artifact_file_sha256": self.artifact_file_sha256,
            "artifact_relative_path": self.artifact_relative_path,
            "edge_label_record_sha256": self.edge_label_record_sha256,
            "explanation_artifact_sha256": self.explanation_artifact_sha256,
            "format_version": _BATCH_RECORD_VERSION,
            "method": self.method,
            "pair_id": self.pair_id,
            "pair_sha256": self.pair_sha256,
        }

    @property
    def record_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["record_sha256"] = self.record_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExplanationBatchRecord":
        _exact_keys(
            payload,
            (
                "artifact_file_sha256",
                "artifact_relative_path",
                "edge_label_record_sha256",
                "explanation_artifact_sha256",
                "format_version",
                "method",
                "pair_id",
                "pair_sha256",
                "record_sha256",
            ),
            "explanation batch record",
        )
        if payload["format_version"] != _BATCH_RECORD_VERSION:
            raise ValueError("unsupported explanation batch record version")
        record = cls(
            method=payload["method"],
            pair_id=payload["pair_id"],
            pair_sha256=payload["pair_sha256"],
            edge_label_record_sha256=payload["edge_label_record_sha256"],
            explanation_artifact_sha256=payload["explanation_artifact_sha256"],
            artifact_relative_path=payload["artifact_relative_path"],
            artifact_file_sha256=payload["artifact_file_sha256"],
        )
        if payload["record_sha256"] != record.record_sha256:
            raise ValueError("explanation batch record_sha256 mismatch")
        return record


@dataclass(frozen=True)
class ExplanationBatchManifest:
    """Strict Cartesian method-by-test-pair RQ2 execution manifest."""

    dataset_family: str
    methods: Tuple[str, ...]
    pair_dataset_manifest_sha256: str
    pair_dataset_file_sha256: str
    pair_split_manifest_sha256: str
    pair_split_file_sha256: str
    training_pair_sha256: Tuple[str, ...]
    test_pair_sha256: Tuple[str, ...]
    transe_checkpoint_sha256: str
    matcher_checkpoint_sha256: str
    matcher_training_manifest_sha256: str
    matcher_training_manifest_file_sha256: str
    matcher_model_sha256: str
    matcher_training_final_step: int
    matcher_training_complete: bool
    require_complete_checkpoint: bool
    edge_label_artifact_sha256: str
    edge_label_file_sha256: str
    configurations: Mapping[str, Mapping[str, object]]
    configuration_sha256: Mapping[str, str]
    records: Tuple[ExplanationBatchRecord, ...]
    execution_seed: Optional[int]
    matcher_training_seed: int
    seed_semantics: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "dataset_family", _text(self.dataset_family, "dataset_family")
        )
        methods = tuple(self.methods)
        if not methods or len(set(methods)) != len(methods) or any(
            method not in _METHODS for method in methods
        ):
            raise ValueError("methods must be a non-empty unique subset of RQ2 methods")
        if tuple(method for method in _METHODS if method in methods) != methods:
            raise ValueError("methods must follow canonical RQ2 method order")
        object.__setattr__(self, "methods", methods)
        for name in (
            "pair_dataset_manifest_sha256",
            "pair_dataset_file_sha256",
            "pair_split_manifest_sha256",
            "pair_split_file_sha256",
            "transe_checkpoint_sha256",
            "matcher_checkpoint_sha256",
            "matcher_training_manifest_sha256",
            "matcher_training_manifest_file_sha256",
            "matcher_model_sha256",
            "edge_label_artifact_sha256",
            "edge_label_file_sha256",
        ):
            require_sha256(getattr(self, name), name)
        training = tuple(self.training_pair_sha256)
        testing = tuple(self.test_pair_sha256)
        for name, values in (("training_pair_sha256", training), ("test_pair_sha256", testing)):
            for value in values:
                require_sha256(value, name)
            if not values or len(set(values)) != len(values):
                raise ValueError(f"{name} must be non-empty and unique")
        if set(training) & set(testing):
            raise ValueError("training and test membership must be disjoint")
        object.__setattr__(self, "training_pair_sha256", training)
        object.__setattr__(self, "test_pair_sha256", testing)
        if not isinstance(self.require_complete_checkpoint, bool):
            raise TypeError("require_complete_checkpoint must be boolean")
        if (
            isinstance(self.matcher_training_seed, bool)
            or not isinstance(self.matcher_training_seed, int)
            or self.matcher_training_seed < 0
        ):
            raise ValueError("matcher_training_seed must be non-negative")
        if self.execution_seed is not None:
            if (
                isinstance(self.execution_seed, bool)
                or not isinstance(self.execution_seed, int)
                or self.execution_seed < 0
            ):
                raise ValueError("execution_seed must be null or non-negative")
            if self.execution_seed != self.matcher_training_seed:
                raise ValueError(
                    "paper explanation execution seed must match the matcher training seed"
                )
        if (
            isinstance(self.matcher_training_final_step, bool)
            or not isinstance(self.matcher_training_final_step, int)
            or self.matcher_training_final_step < 0
        ):
            raise ValueError("matcher_training_final_step must be non-negative")
        if not isinstance(self.matcher_training_complete, bool):
            raise TypeError("matcher_training_complete must be boolean")
        if self.matcher_training_complete != (
            self.matcher_training_final_step == PAPER_GNN_TRAINING_STEPS
        ):
            raise ValueError("matcher training completion and final step disagree")
        if self.require_complete_checkpoint and not self.matcher_training_complete:
            raise ValueError("batch requires a complete matcher checkpoint")
        if set(self.configurations) != set(methods) or set(self.configuration_sha256) != set(methods):
            raise ValueError("configuration membership must equal method membership")
        configurations: Dict[str, Mapping[str, object]] = {}
        hashes: Dict[str, str] = {}
        for method in methods:
            raw = self.configurations[method]
            if not isinstance(raw, Mapping):
                raise ValueError(f"{method} configuration must be an object")
            normalized = json.loads(_canonical_bytes(dict(raw)))
            try:
                configuration = _configuration_class(method)(**normalized)
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid {method} configuration: {error}") from error
            supplied_hash = self.configuration_sha256[method]
            require_sha256(supplied_hash, f"configuration_sha256[{method}]")
            if configuration.config_sha256 != supplied_hash:
                raise ValueError(f"{method} configuration SHA-256 mismatch")
            configured_seed = getattr(configuration, "seed", None)
            if (
                self.execution_seed is not None
                and configured_seed is not None
                and configured_seed != self.execution_seed
            ):
                raise ValueError(
                    f"{method} configuration seed differs from execution_seed"
                )
            configurations[method] = MappingProxyType(normalized)
            hashes[method] = supplied_hash
        object.__setattr__(self, "configurations", MappingProxyType(configurations))
        object.__setattr__(self, "configuration_sha256", MappingProxyType(hashes))
        expected_semantics = {
            method: (
                "deterministic_from_seeded_matcher"
                if method == "attackweaver"
                else (
                    "configuration_seeded_stochastic"
                    if self.execution_seed is None
                    else "execution_seeded_stochastic"
                )
            )
            for method in methods
        }
        if dict(self.seed_semantics) != expected_semantics:
            raise ValueError("explanation seed_semantics differs from method execution")
        object.__setattr__(
            self,
            "seed_semantics",
            MappingProxyType(dict(sorted(expected_semantics.items()))),
        )
        records = tuple(self.records)
        expected_membership = tuple(
            (method, pair_sha256)
            for method in methods
            for pair_sha256 in testing
        )
        actual_membership = tuple((row.method, row.pair_sha256) for row in records)
        if actual_membership != expected_membership:
            raise ValueError(
                "batch records must exactly cover methods x test split in canonical order"
            )
        if len({row.artifact_relative_path for row in records}) != len(records):
            raise ValueError("explanation artifact paths must be unique")
        object.__setattr__(self, "records", records)

    def _content_dict(self) -> Dict[str, object]:
        return {
            "configuration_sha256": dict(self.configuration_sha256),
            "configurations": {
                method: dict(self.configurations[method]) for method in self.methods
            },
            "dataset_family": self.dataset_family,
            "edge_label_artifact_sha256": self.edge_label_artifact_sha256,
            "edge_label_file_sha256": self.edge_label_file_sha256,
            "execution_seed": self.execution_seed,
            "format_version": _BATCH_VERSION,
            "matcher_checkpoint_sha256": self.matcher_checkpoint_sha256,
            "matcher_model_sha256": self.matcher_model_sha256,
            "matcher_training_complete": self.matcher_training_complete,
            "matcher_training_final_step": self.matcher_training_final_step,
            "matcher_training_manifest_file_sha256": self.matcher_training_manifest_file_sha256,
            "matcher_training_manifest_sha256": self.matcher_training_manifest_sha256,
            "matcher_training_seed": self.matcher_training_seed,
            "methods": list(self.methods),
            "pair_dataset_file_sha256": self.pair_dataset_file_sha256,
            "pair_dataset_manifest_sha256": self.pair_dataset_manifest_sha256,
            "pair_split_file_sha256": self.pair_split_file_sha256,
            "pair_split_manifest_sha256": self.pair_split_manifest_sha256,
            "partition": "test",
            "records": [row.to_dict() for row in self.records],
            "require_complete_checkpoint": self.require_complete_checkpoint,
            "seed_semantics": dict(self.seed_semantics),
            "test_pair_sha256": list(self.test_pair_sha256),
            "training_pair_sha256": list(self.training_pair_sha256),
            "transe_checkpoint_sha256": self.transe_checkpoint_sha256,
        }

    @property
    def manifest_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExplanationBatchManifest":
        expected = {
            "configuration_sha256",
            "configurations",
            "dataset_family",
            "edge_label_artifact_sha256",
            "edge_label_file_sha256",
            "execution_seed",
            "format_version",
            "manifest_sha256",
            "matcher_checkpoint_sha256",
            "matcher_model_sha256",
            "matcher_training_complete",
            "matcher_training_final_step",
            "matcher_training_manifest_file_sha256",
            "matcher_training_manifest_sha256",
            "matcher_training_seed",
            "methods",
            "pair_dataset_file_sha256",
            "pair_dataset_manifest_sha256",
            "pair_split_file_sha256",
            "pair_split_manifest_sha256",
            "partition",
            "records",
            "require_complete_checkpoint",
            "seed_semantics",
            "test_pair_sha256",
            "training_pair_sha256",
            "transe_checkpoint_sha256",
        }
        _exact_keys(payload, expected, "explanation batch manifest")
        if payload["format_version"] != _BATCH_VERSION or payload["partition"] != "test":
            raise ValueError("unsupported explanation batch version/partition")
        for name in ("methods", "records", "test_pair_sha256", "training_pair_sha256"):
            if not isinstance(payload[name], list):
                raise ValueError(f"{name} must be an array")
        for name in ("configurations", "configuration_sha256", "seed_semantics"):
            if not isinstance(payload[name], Mapping):
                raise ValueError(f"{name} must be an object")
        manifest = cls(
            dataset_family=payload["dataset_family"],
            methods=tuple(payload["methods"]),
            pair_dataset_manifest_sha256=payload["pair_dataset_manifest_sha256"],
            pair_dataset_file_sha256=payload["pair_dataset_file_sha256"],
            pair_split_manifest_sha256=payload["pair_split_manifest_sha256"],
            pair_split_file_sha256=payload["pair_split_file_sha256"],
            training_pair_sha256=tuple(payload["training_pair_sha256"]),
            test_pair_sha256=tuple(payload["test_pair_sha256"]),
            transe_checkpoint_sha256=payload["transe_checkpoint_sha256"],
            matcher_checkpoint_sha256=payload["matcher_checkpoint_sha256"],
            matcher_training_manifest_sha256=payload["matcher_training_manifest_sha256"],
            matcher_training_manifest_file_sha256=payload[
                "matcher_training_manifest_file_sha256"
            ],
            matcher_model_sha256=payload["matcher_model_sha256"],
            matcher_training_final_step=payload["matcher_training_final_step"],
            matcher_training_complete=payload["matcher_training_complete"],
            require_complete_checkpoint=payload["require_complete_checkpoint"],
            edge_label_artifact_sha256=payload["edge_label_artifact_sha256"],
            edge_label_file_sha256=payload["edge_label_file_sha256"],
            configurations=payload["configurations"],
            configuration_sha256=payload["configuration_sha256"],
            records=tuple(ExplanationBatchRecord.from_dict(row) for row in payload["records"]),
            execution_seed=payload["execution_seed"],
            matcher_training_seed=payload["matcher_training_seed"],
            seed_semantics=payload["seed_semantics"],
        )
        if payload["manifest_sha256"] != manifest.manifest_sha256:
            raise ValueError("explanation batch manifest_sha256 mismatch")
        if manifest.to_dict() != dict(payload):
            raise ValueError("explanation batch manifest is not canonical")
        return manifest


@dataclass(frozen=True)
class ExplanationBatchResult:
    """In-memory batch result paired with its separately writable manifest."""

    manifest: ExplanationBatchManifest
    artifacts: Tuple[ExplanationArtifact, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.manifest, ExplanationBatchManifest):
            raise TypeError("manifest must be an ExplanationBatchManifest")
        artifacts = tuple(self.artifacts)
        if len(artifacts) != len(self.manifest.records) or not all(
            isinstance(artifact, ExplanationArtifact) for artifact in artifacts
        ):
            raise ValueError("artifacts must align one-to-one with batch records")
        for record, artifact in zip(self.manifest.records, artifacts):
            if (
                artifact.method != record.method
                or artifact.pair_id != record.pair_id
                or artifact.pair_sha256 != record.pair_sha256
                or artifact.artifact_sha256 != record.explanation_artifact_sha256
            ):
                raise ValueError("batch record differs from its explanation artifact")
            if artifact.model_sha256 != self.manifest.matcher_model_sha256:
                raise ValueError("explanation artifact targets a different matcher")
            if (
                artifact.config_sha256
                != self.manifest.configuration_sha256[record.method]
            ):
                raise ValueError("explanation artifact uses a different configuration")
            encoded = _canonical_bytes(artifact.to_dict()) + b"\n"
            if hashlib.sha256(encoded).hexdigest() != record.artifact_file_sha256:
                raise ValueError("explanation canonical file SHA-256 mismatch")
        object.__setattr__(self, "artifacts", artifacts)


def _verify_edge_label_binding(
    labels: ExplanationEdgeLabelArtifact, runtime: BoundMatcherRuntime
) -> None:
    checks = {
        "pair_dataset_manifest_sha256": runtime.dataset.manifest.manifest_sha256,
        "pair_dataset_file_sha256": runtime.dataset.manifest.file_sha256,
        "pair_split_manifest_sha256": runtime.split.manifest_sha256,
    }
    mismatches = [name for name, value in checks.items() if getattr(labels, name) != value]
    if mismatches:
        raise ExplainerBatchError(
            "RQ2 edge labels differ from matcher inputs: " + ", ".join(sorted(mismatches))
        )
    if labels.test_pair_sha256 != runtime.split.test_pair_sha256:
        raise ExplainerBatchError("RQ2 edge-label membership differs from the test split")
    for pair_sha256 in runtime.split.test_pair_sha256:
        pair = runtime.dataset.by_hash[pair_sha256]
        record = labels.by_pair_sha256[pair_sha256]
        expected_edge_ids = tuple(
            canonical_edge_identifier(edge) for edge in pair.candidate_graph.edges
        )
        expected_observation_ids = tuple(
            pair_scoped_edge_observation_id(
                pair.manifest.pair_id,
                pair.pair_sha256,
                edge_id,
            )
            for edge_id in expected_edge_ids
        )
        if (
            record.pair_id != pair.manifest.pair_id
            or record.canonical_edge_ids != expected_edge_ids
            or record.observation_edge_ids != expected_observation_ids
        ):
            raise ExplainerBatchError(
                f"RQ2 edge labels do not align with pair {pair.manifest.pair_id!r}"
            )
        try:
            _verify_annotation_source_pair_binding(record.annotation_source, pair)
        except (TypeError, ValueError) as error:
            raise ExplainerBatchError(
                f"RQ2 annotation source does not bind pair "
                f"{pair.manifest.pair_id!r}: {error}"
            ) from error


def _make_explainer(method: str, model: object, configuration: ExplainerConfiguration):
    if method == "attackweaver":
        return AttackWeaverExplainer(configuration)
    if method == "gnnexplainer":
        return GNNExplainer(configuration)
    if method == "pgexplainer":
        return PGExplainer(model, configuration)
    return CGIBExplainer(model, configuration)


def run_explainer_batch(
    *,
    pair_jsonl_path: PathLike,
    split_manifest_path: PathLike,
    transe_checkpoint_path: PathLike,
    matcher_checkpoint_path: PathLike,
    edge_labels_path: PathLike,
    configurations: Mapping[str, ExplainerConfiguration],
    methods: Sequence[str] = _METHODS,
    matcher_training_manifest_path: Optional[PathLike] = None,
    device: str = "cpu",
    require_complete_checkpoint: bool = True,
    seed: Optional[int] = None,
) -> ExplanationBatchResult:
    """Execute selected RQ2 methods for every pair in the bound test split."""

    selected = tuple(methods)
    if not selected or len(set(selected)) != len(selected) or any(
        method not in _METHODS for method in selected
    ):
        raise ValueError("methods must be a non-empty unique subset of RQ2 methods")
    canonical_selected = tuple(method for method in _METHODS if method in selected)
    if selected != canonical_selected:
        raise ValueError("methods must follow canonical RQ2 method order")
    if not isinstance(configurations, Mapping) or set(configurations) != set(selected):
        raise ValueError("configurations must cover selected methods exactly")
    normalized_configurations = {
        method: _validate_method_configuration(method, configurations[method])
        for method in selected
    }
    runtime = load_bound_matcher_runtime(
        pair_jsonl_path=pair_jsonl_path,
        split_manifest_path=split_manifest_path,
        transe_checkpoint_path=transe_checkpoint_path,
        matcher_checkpoint_path=matcher_checkpoint_path,
        matcher_training_manifest_path=matcher_training_manifest_path,
        device=device,
        require_complete_checkpoint=require_complete_checkpoint,
        expected_training_seed=seed,
    )
    labels = load_explanation_edge_labels(edge_labels_path)
    _verify_edge_label_binding(labels, runtime)
    if not runtime.split.test_pair_sha256:
        raise ExplainerBatchError("RQ2 requires a non-empty test split")
    if any(method in {"pgexplainer", "cgib"} for method in selected) and not runtime.split.train_pair_sha256:
        raise ExplainerBatchError("dataset-trained explainers require a non-empty training split")

    model = runtime.matcher
    parameter = next(model.parameters())
    dtype = parameter.dtype
    if dtype not in {torch.float32, torch.float64}:
        raise ExplainerBatchError("matcher uses an unsupported feature dtype")
    needs_training_pairs = any(
        method in {"pgexplainer", "cgib"} for method in selected
    )
    training_tensorized = (
        tuple(
            tensorize_graph_pair(
                runtime.dataset.by_hash[pair_sha256],
                runtime.embedder,
                device=parameter.device,
                dtype=dtype,
            )
            for pair_sha256 in runtime.split.train_pair_sha256
        )
        if needs_training_pairs
        else tuple()
    )
    test_pairs = tuple(
        runtime.dataset.by_hash[pair_sha256]
        for pair_sha256 in runtime.split.test_pair_sha256
    )
    test_tensorized = tuple(
        tensorize_graph_pair(
            pair,
            runtime.embedder,
            device=parameter.device,
            dtype=dtype,
        )
        for pair in test_pairs
    )

    artifacts = []
    records = []
    for method in selected:
        configuration = normalized_configurations[method]
        explainer = _make_explainer(method, model, configuration)
        if method in {"pgexplainer", "cgib"}:
            explainer.fit(
                model,
                tuple((pair.query, pair.provenance) for pair in training_tensorized),
            )
        for index, (pair, tensorized) in enumerate(zip(test_pairs, test_tensorized)):
            edge_label_record = labels.by_pair_sha256[pair.pair_sha256]
            artifact = explainer.explain(
                model,
                tensorized.query,
                tensorized.provenance,
                edge_ids=edge_label_record.edge_ids,
                pair_id=pair.manifest.pair_id,
                pair_sha256=pair.pair_sha256,
            )
            verify_explanation_artifact(
                artifact,
                model,
                tensorized.query,
                tensorized.provenance,
                edge_ids=edge_label_record.edge_ids,
                pair_id=pair.manifest.pair_id,
                pair_sha256=pair.pair_sha256,
                config=configuration,
                explainer=(explainer if method in {"pgexplainer", "cgib"} else None),
            )
            relative_path = f"{method}/{index:06d}-{pair.pair_sha256}.json"
            canonical_file = _canonical_bytes(artifact.to_dict()) + b"\n"
            artifacts.append(artifact)
            records.append(
                ExplanationBatchRecord(
                    method=method,
                    pair_id=pair.manifest.pair_id,
                    pair_sha256=pair.pair_sha256,
                    edge_label_record_sha256=edge_label_record.record_sha256,
                    explanation_artifact_sha256=artifact.artifact_sha256,
                    artifact_relative_path=relative_path,
                    artifact_file_sha256=hashlib.sha256(canonical_file).hexdigest(),
                )
            )
    manifest = ExplanationBatchManifest(
        dataset_family=labels.dataset_family,
        methods=selected,
        pair_dataset_manifest_sha256=runtime.dataset.manifest.manifest_sha256,
        pair_dataset_file_sha256=runtime.dataset.manifest.file_sha256,
        pair_split_manifest_sha256=runtime.split.manifest_sha256,
        pair_split_file_sha256=runtime.pair_split_file_sha256,
        training_pair_sha256=runtime.split.train_pair_sha256,
        test_pair_sha256=runtime.split.test_pair_sha256,
        transe_checkpoint_sha256=runtime.transe_checkpoint_sha256,
        matcher_checkpoint_sha256=runtime.training_binding.checkpoint_sha256,
        matcher_training_manifest_sha256=runtime.training_binding.manifest_sha256,
        matcher_training_manifest_file_sha256=runtime.training_binding.manifest_file_sha256,
        matcher_model_sha256=runtime.model_sha256,
        matcher_training_final_step=runtime.training_binding.final_step,
        matcher_training_complete=runtime.training_binding.complete,
        require_complete_checkpoint=require_complete_checkpoint,
        edge_label_artifact_sha256=labels.artifact_sha256,
        edge_label_file_sha256=_file_sha256(edge_labels_path),
        configurations={
            method: normalized_configurations[method].to_dict() for method in selected
        },
        configuration_sha256={
            method: normalized_configurations[method].config_sha256 for method in selected
        },
        records=tuple(records),
        execution_seed=seed,
        matcher_training_seed=runtime.training_binding.training_seed,
        seed_semantics={
            method: (
                "deterministic_from_seeded_matcher"
                if method == "attackweaver"
                else (
                    "configuration_seeded_stochastic"
                    if seed is None
                    else "execution_seeded_stochastic"
                )
            )
            for method in selected
        },
    )
    return ExplanationBatchResult(manifest=manifest, artifacts=tuple(artifacts))


def write_explanation_batch(
    result: ExplanationBatchResult, output_directory: PathLike
) -> Path:
    """Write per-pair artifacts first and publish the batch manifest last."""

    if not isinstance(result, ExplanationBatchResult):
        raise TypeError("result must be an ExplanationBatchResult")
    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=True)
    for record, artifact in zip(result.manifest.records, result.artifacts):
        destination = root.joinpath(*PurePosixPath(record.artifact_relative_path).parts)
        _atomic_write(destination, artifact.to_dict())
        if _file_sha256(destination) != record.artifact_file_sha256:
            raise ExplainerBatchError("persisted explanation file SHA-256 mismatch")
    manifest_path = root / "manifest.json"
    _atomic_write(manifest_path, result.manifest.to_dict())
    return manifest_path


def load_explanation_batch(
    output_directory: PathLike,
    *,
    edge_labels_path: Optional[PathLike] = None,
) -> ExplanationBatchResult:
    """Load every referenced artifact and reject membership, bytes, or label drift."""

    root = Path(output_directory)
    payload = _read_strict_object(root / "manifest.json", "explanation batch manifest")
    try:
        manifest = ExplanationBatchManifest.from_dict(payload)
    except (TypeError, ValueError) as error:
        raise ExplainerBatchError(f"invalid explanation batch manifest: {error}") from error
    labels: Optional[ExplanationEdgeLabelArtifact] = None
    if edge_labels_path is not None:
        labels = load_explanation_edge_labels(edge_labels_path)
        if (
            labels.artifact_sha256 != manifest.edge_label_artifact_sha256
            or _file_sha256(edge_labels_path) != manifest.edge_label_file_sha256
        ):
            raise ExplainerBatchError("edge-label artifact differs from batch manifest")
        label_by_hash = labels.by_pair_sha256
        for record in manifest.records:
            label_record = label_by_hash[record.pair_sha256]
            if (
                label_record.record_sha256 != record.edge_label_record_sha256
                or label_record.pair_id != record.pair_id
            ):
                raise ExplainerBatchError("edge-label record differs from batch manifest")
    artifacts = []
    for record in manifest.records:
        path = root.joinpath(*PurePosixPath(record.artifact_relative_path).parts)
        if _file_sha256(path) != record.artifact_file_sha256:
            raise ExplainerBatchError(
                f"explanation file hash mismatch for {record.artifact_relative_path}"
            )
        artifact_payload = _read_strict_object(path, "explanation artifact")
        try:
            artifact = ExplanationArtifact.from_dict(artifact_payload)
        except (TypeError, ValueError) as error:
            raise ExplainerBatchError(
                f"invalid explanation artifact {record.artifact_relative_path}: {error}"
            ) from error
        if labels is not None:
            label_record = labels.by_pair_sha256[record.pair_sha256]
            if artifact.edge_ids != label_record.edge_ids:
                raise ExplainerBatchError(
                    "explanation edge membership differs from its edge labels"
                )
        artifacts.append(artifact)
    return ExplanationBatchResult(manifest=manifest, artifacts=tuple(artifacts))


__all__ = [
    "EdgeLabelSourceBinding",
    "EdgeLabelRecord",
    "ExplainerBatchError",
    "ExplanationBatchManifest",
    "ExplanationBatchRecord",
    "ExplanationBatchResult",
    "ExplanationEdgeLabelArtifact",
    "PairEdgeObservation",
    "build_explanation_edge_labels",
    "load_explanation_batch",
    "load_explanation_edge_labels",
    "pair_scoped_edge_observation_id",
    "run_explainer_batch",
    "write_explanation_batch",
    "write_explanation_edge_labels",
]
