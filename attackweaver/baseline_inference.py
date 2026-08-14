"""Hash-bound inference and binary evaluation for the five paper baselines.

The inference boundary accepts only a verified baseline checkpoint and the
exact graph-pair corpus, temporal split, and TransE checkpoint named by its
training manifest.  It executes the real first-party forward path and records
per-pair graph decisions plus node/edge reconstruction scores without filling
or estimating any prediction.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from .baseline_training import (
    BaselineCheckpointError,
    load_baseline_checkpoint,
    load_baseline_checkpoint_manifest,
    load_report_embeddings,
)
from .baselines import (
    APTCGLPBaseline,
    BaselineManifest,
    BaselineOutput,
    ProvGSearcherBaseline,
)
from .community_pair_map import CommunityPairMapArtifact
from .embedding import TransEEmbedder
from .external_events import StrictJsonlEventSource
from .graph import GraphBuildConfig
from .pair_training import (
    GraphPairDataset,
    PairSplitManifest,
    collate_graph_pairs,
    load_graph_pair_jsonl,
    load_pair_split_manifest,
    tensorize_graph_pair,
    validate_pair_split,
)
from .pairs import GraphPairArtifact
from .pipeline import build_external_grounded_graph, simplify_grounded_graph
from .query import (
    QueryGraphArtifact,
    canonical_graph_dict,
    canonical_graph_sha256,
    canonical_json_sha256,
    require_sha256,
)
from .resource_monitor import StageResourceBook
from .scenario_evaluation import GroundTruthArtifact
from .simplification import SimplificationConfig


PathLike = Union[str, Path]
_PREDICTION_VERSION = "attackweaver.baseline-predictions.v3"
_METRICS_VERSION = "attackweaver.baseline-pair-metrics.v1"
_PARTITIONS = ("train", "validation", "test")
_SEED_SEMANTICS = "deterministic_inference_from_seeded_checkpoint"
_SCENARIO_LINEAGE_KEYS = frozenset(
    {
        "audit_events",
        "community_pair_map",
        "graph_pairs",
        "ground_truth",
        "pair_split",
        "parent_graph",
        "query_artifact",
        "query_artifact_semantic",
        "report",
    }
)


class BaselineInferenceError(RuntimeError):
    """Raised when an inference input or output breaks its signed contract."""


def _file_sha256(path: PathLike) -> str:
    source = Path(path)
    try:
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError as error:
        raise BaselineInferenceError(f"cannot hash artifact {source}: {error}") from error


def _strict_json_text(payload: object) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _strict_json_loads(text: str) -> object:
    def reject_duplicates(items: Sequence[Tuple[str, object]]) -> Dict[str, object]:
        result: Dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(
        text,
        object_pairs_hook=reject_duplicates,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"non-finite JSON number {value}")
        ),
    )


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


def _finite_probability(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{field_name} must be finite and lie in [0, 1]")
    return result


def _finite_number(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be finite")
    return result


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field_name} must be trimmed non-empty text")
    return value


def _timestamp(value: object, field_name: str) -> object:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be boolean")
    if isinstance(value, (int, float)):
        return _finite_number(value, field_name)
    if isinstance(value, str) and value.strip() and value == value.strip():
        return value
    raise ValueError(f"{field_name} must be null, finite numeric, or trimmed text")


@dataclass(frozen=True)
class BaselinePairPrediction:
    """One measured graph-pair decision with aligned reconstruction evidence."""

    pair_id: str
    pair_sha256: str
    label: bool
    logit: float
    probability: float
    matched: bool
    candidate_node_ids: Tuple[str, ...]
    node_scores: Tuple[float, ...]
    candidate_edges: Tuple[Mapping[str, object], ...]
    edge_scores: Tuple[float, ...]
    forward_manifest_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "pair_id", _text(self.pair_id, "pair_id"))
        require_sha256(self.pair_sha256, "pair_sha256")
        require_sha256(self.forward_manifest_sha256, "forward_manifest_sha256")
        if not isinstance(self.label, bool) or not isinstance(self.matched, bool):
            raise TypeError("label and matched must be boolean")
        object.__setattr__(self, "logit", _finite_number(self.logit, "logit"))
        object.__setattr__(
            self,
            "probability",
            _finite_probability(self.probability, "probability"),
        )
        node_ids = tuple(
            _text(value, "candidate_node_ids item") for value in self.candidate_node_ids
        )
        node_scores = tuple(
            _finite_probability(value, "node_scores item") for value in self.node_scores
        )
        edges = tuple(dict(edge) for edge in self.candidate_edges)
        edge_scores = tuple(
            _finite_probability(value, "edge_scores item") for value in self.edge_scores
        )
        if not node_ids or len(node_ids) != len(node_scores):
            raise ValueError("candidate node IDs and scores must align and be non-empty")
        if not edges or len(edges) != len(edge_scores):
            raise ValueError("candidate edges and scores must align and be non-empty")
        if len(set(node_ids)) != len(node_ids):
            raise ValueError("candidate node IDs must be unique")
        expected_edge_keys = {
            "count",
            "head",
            "relation",
            "tail",
            "first_timestamp",
            "last_timestamp",
        }
        for index, edge in enumerate(edges):
            if set(edge) != expected_edge_keys:
                raise ValueError(f"candidate_edges[{index}] has an invalid schema")
            for name in ("head", "relation", "tail"):
                _text(edge[name], f"candidate_edges[{index}].{name}")
            if (
                isinstance(edge["count"], bool)
                or not isinstance(edge["count"], int)
                or edge["count"] <= 0
            ):
                raise ValueError(f"candidate_edges[{index}].count must be positive")
            _timestamp(
                edge["first_timestamp"],
                f"candidate_edges[{index}].first_timestamp",
            )
            _timestamp(
                edge["last_timestamp"],
                f"candidate_edges[{index}].last_timestamp",
            )
        object.__setattr__(self, "candidate_node_ids", node_ids)
        object.__setattr__(self, "node_scores", node_scores)
        object.__setattr__(self, "candidate_edges", edges)
        object.__setattr__(self, "edge_scores", edge_scores)

    def to_dict(self) -> Dict[str, object]:
        return {
            "candidate_edges": [dict(edge) for edge in self.candidate_edges],
            "candidate_node_ids": list(self.candidate_node_ids),
            "edge_scores": list(self.edge_scores),
            "forward_manifest_sha256": self.forward_manifest_sha256,
            "label": self.label,
            "logit": self.logit,
            "matched": self.matched,
            "node_scores": list(self.node_scores),
            "pair_id": self.pair_id,
            "pair_sha256": self.pair_sha256,
            "probability": self.probability,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BaselinePairPrediction":
        _exact_keys(
            payload,
            (
                "candidate_edges",
                "candidate_node_ids",
                "edge_scores",
                "forward_manifest_sha256",
                "label",
                "logit",
                "matched",
                "node_scores",
                "pair_id",
                "pair_sha256",
                "probability",
            ),
            "baseline pair prediction",
        )
        for name in (
            "candidate_edges",
            "candidate_node_ids",
            "edge_scores",
            "node_scores",
        ):
            if not isinstance(payload[name], list):
                raise ValueError(f"{name} must be a JSON array")
        return cls(
            pair_id=payload["pair_id"],
            pair_sha256=payload["pair_sha256"],
            label=payload["label"],
            logit=payload["logit"],
            probability=payload["probability"],
            matched=payload["matched"],
            candidate_node_ids=tuple(payload["candidate_node_ids"]),
            node_scores=tuple(payload["node_scores"]),
            candidate_edges=tuple(payload["candidate_edges"]),
            edge_scores=tuple(payload["edge_scores"]),
            forward_manifest_sha256=payload["forward_manifest_sha256"],
        )


@dataclass(frozen=True)
class BaselinePredictionArtifact:
    """Canonical prediction ledger bound to all executable inference inputs."""

    method: str
    partition: str
    pair_dataset_manifest_sha256: str
    pair_dataset_file_sha256: str
    pair_split_manifest_sha256: str
    transe_checkpoint_sha256: str
    baseline_checkpoint_sha256: str
    baseline_checkpoint_manifest_sha256: str
    baseline_model_state_sha256: str
    report_embedding_artifact_sha256: Optional[str]
    report_embedding_file_sha256: Optional[str]
    require_paper_complete_checkpoint: bool
    forward_manifests: Mapping[str, Mapping[str, object]]
    records: Tuple[BaselinePairPrediction, ...]
    stage_seconds: Mapping[str, float]
    stage_resources: Mapping[str, Mapping[str, object]]
    stage_intervals: Mapping[str, Mapping[str, int]]
    execution_seed: int = 0
    seed_semantics: str = _SEED_SEMANTICS
    scenario_id: Optional[str] = None
    scenario_dataset_id: Optional[str] = None
    scenario_input_sha256: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", _text(self.method, "method"))
        if (
            isinstance(self.execution_seed, bool)
            or not isinstance(self.execution_seed, int)
            or self.execution_seed < 0
        ):
            raise ValueError("execution_seed must be a non-negative integer")
        if self.seed_semantics != _SEED_SEMANTICS:
            raise ValueError("unsupported baseline inference seed semantics")
        if self.partition not in _PARTITIONS:
            raise ValueError(f"partition must be one of {_PARTITIONS}")
        for name in (
            "pair_dataset_manifest_sha256",
            "pair_dataset_file_sha256",
            "pair_split_manifest_sha256",
            "transe_checkpoint_sha256",
            "baseline_checkpoint_sha256",
            "baseline_checkpoint_manifest_sha256",
            "baseline_model_state_sha256",
        ):
            require_sha256(getattr(self, name), name)
        for name in (
            "report_embedding_artifact_sha256",
            "report_embedding_file_sha256",
        ):
            value = getattr(self, name)
            if value is not None:
                require_sha256(value, name)
        if (self.report_embedding_artifact_sha256 is None) != (
            self.report_embedding_file_sha256 is None
        ):
            raise ValueError("report embedding identity fields must appear together")
        if not isinstance(self.require_paper_complete_checkpoint, bool):
            raise TypeError("require_paper_complete_checkpoint must be boolean")
        if not isinstance(self.forward_manifests, Mapping) or not self.forward_manifests:
            raise ValueError("forward_manifests must contain verified batch manifests")
        manifests: Dict[str, Mapping[str, object]] = {}
        for supplied_sha256, payload in self.forward_manifests.items():
            require_sha256(supplied_sha256, "forward_manifests key")
            manifest = BaselineManifest.from_dict(payload)
            if supplied_sha256 != manifest.manifest_sha256:
                raise ValueError("forward manifest key differs from its manifest SHA-256")
            if manifest.method != self.method:
                raise ValueError("forward manifest method differs from artifact method")
            if manifest.model_state_sha256 != self.baseline_model_state_sha256:
                raise ValueError("forward manifest model state differs from checkpoint")
            manifests[supplied_sha256] = manifest.to_dict()
        object.__setattr__(self, "forward_manifests", dict(sorted(manifests.items())))
        records = tuple(self.records)
        if not records or not all(
            isinstance(record, BaselinePairPrediction) for record in records
        ):
            raise ValueError("prediction artifact must contain measured records")
        pair_ids = tuple(record.pair_id for record in records)
        pair_hashes = tuple(record.pair_sha256 for record in records)
        if len(set(pair_ids)) != len(pair_ids) or len(set(pair_hashes)) != len(
            pair_hashes
        ):
            raise ValueError("prediction records must have unique pair IDs and hashes")
        referenced = {record.forward_manifest_sha256 for record in records}
        if referenced != set(manifests):
            raise ValueError("prediction records and forward manifests must match exactly")
        object.__setattr__(self, "records", records)
        if not isinstance(self.scenario_input_sha256, Mapping):
            raise TypeError("scenario_input_sha256 must be a mapping")
        scenario_hashes = {
            _text(name, "scenario lineage name"): require_sha256(
                value, f"scenario_input_sha256[{name!r}]"
            )
            for name, value in self.scenario_input_sha256.items()
        }
        if scenario_hashes:
            if set(scenario_hashes) != _SCENARIO_LINEAGE_KEYS:
                raise ValueError("scenario_input_sha256 has an invalid schema")
            object.__setattr__(
                self, "scenario_id", _text(self.scenario_id, "scenario_id")
            )
            object.__setattr__(
                self,
                "scenario_dataset_id",
                _text(self.scenario_dataset_id, "scenario_dataset_id"),
            )
        elif self.scenario_id is not None or self.scenario_dataset_id is not None:
            raise ValueError(
                "scenario identity requires the complete scenario input lineage"
            )
        object.__setattr__(
            self, "scenario_input_sha256", dict(sorted(scenario_hashes.items()))
        )
        expected_stages = (
            {"partition", "search", "reconstruction"}
            if self.method == "ProvG-Searcher"
            else {"search"}
        )
        if not all(
            isinstance(value, Mapping)
            for value in (self.stage_seconds, self.stage_resources, self.stage_intervals)
        ):
            raise TypeError("baseline stage measurements must be mappings")
        stage_names = set(self.stage_seconds)
        if stage_names != set(self.stage_resources) or stage_names != set(self.stage_intervals):
            raise ValueError("baseline stage seconds, resources, and intervals must align")
        if stage_names and stage_names != expected_stages:
            raise ValueError("baseline artifact contains non-native stage measurements")
        seconds: Dict[str, float] = {}
        resources: Dict[str, Mapping[str, object]] = {}
        intervals: Dict[str, Mapping[str, int]] = {}
        for name in sorted(stage_names):
            duration = self.stage_seconds[name]
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not math.isfinite(float(duration))
                or duration < 0
            ):
                raise ValueError("baseline stage duration must be finite and non-negative")
            resource = self.stage_resources[name]
            interval = self.stage_intervals[name]
            if not isinstance(resource, Mapping) or not isinstance(interval, Mapping):
                raise TypeError("baseline stage resource/interval must be objects")
            if set(interval) != {"ended_monotonic_ns", "started_monotonic_ns"}:
                raise ValueError("baseline stage interval has an invalid schema")
            started = interval["started_monotonic_ns"]
            ended = interval["ended_monotonic_ns"]
            if (
                isinstance(started, bool)
                or not isinstance(started, int)
                or isinstance(ended, bool)
                or not isinstance(ended, int)
                or started < 0
                or ended <= started
            ):
                raise ValueError("baseline stage interval must be increasing integers")
            seconds[name] = float(duration)
            resources[name] = dict(resource)
            intervals[name] = {
                "ended_monotonic_ns": ended,
                "started_monotonic_ns": started,
            }
        object.__setattr__(self, "stage_seconds", dict(sorted(seconds.items())))
        object.__setattr__(self, "stage_resources", dict(sorted(resources.items())))
        object.__setattr__(self, "stage_intervals", dict(sorted(intervals.items())))

    def _content_dict(self) -> Dict[str, object]:
        return {
            "schema_version": _PREDICTION_VERSION,
            "method": self.method,
            "partition": self.partition,
            "pair_dataset_manifest_sha256": self.pair_dataset_manifest_sha256,
            "pair_dataset_file_sha256": self.pair_dataset_file_sha256,
            "pair_split_manifest_sha256": self.pair_split_manifest_sha256,
            "transe_checkpoint_sha256": self.transe_checkpoint_sha256,
            "baseline_checkpoint_sha256": self.baseline_checkpoint_sha256,
            "baseline_checkpoint_manifest_sha256": (
                self.baseline_checkpoint_manifest_sha256
            ),
            "baseline_model_state_sha256": self.baseline_model_state_sha256,
            "report_embedding_artifact_sha256": (
                self.report_embedding_artifact_sha256
            ),
            "report_embedding_file_sha256": self.report_embedding_file_sha256,
            "require_paper_complete_checkpoint": (
                self.require_paper_complete_checkpoint
            ),
            "forward_manifests": {
                key: dict(value) for key, value in self.forward_manifests.items()
            },
            "execution_seed": self.execution_seed,
            "records": [record.to_dict() for record in self.records],
            "scenario_dataset_id": self.scenario_dataset_id,
            "scenario_id": self.scenario_id,
            "scenario_input_sha256": dict(self.scenario_input_sha256),
            "seed_semantics": self.seed_semantics,
            "stage_intervals": {
                key: dict(value) for key, value in self.stage_intervals.items()
            },
            "stage_resources": {
                key: dict(value) for key, value in self.stage_resources.items()
            },
            "stage_seconds": dict(self.stage_seconds),
        }

    @property
    def artifact_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BaselinePredictionArtifact":
        expected = {
            "artifact_sha256",
            "schema_version",
            "method",
            "partition",
            "pair_dataset_manifest_sha256",
            "pair_dataset_file_sha256",
            "pair_split_manifest_sha256",
            "transe_checkpoint_sha256",
            "baseline_checkpoint_sha256",
            "baseline_checkpoint_manifest_sha256",
            "baseline_model_state_sha256",
            "report_embedding_artifact_sha256",
            "report_embedding_file_sha256",
            "require_paper_complete_checkpoint",
            "forward_manifests",
            "execution_seed",
            "records",
            "scenario_dataset_id",
            "scenario_id",
            "scenario_input_sha256",
            "seed_semantics",
            "stage_intervals",
            "stage_resources",
            "stage_seconds",
        }
        _exact_keys(payload, expected, "baseline prediction artifact")
        if payload["schema_version"] != _PREDICTION_VERSION:
            raise ValueError("unsupported baseline prediction schema_version")
        if not isinstance(payload["records"], list):
            raise ValueError("prediction records must be a JSON array")
        if not isinstance(payload["forward_manifests"], Mapping):
            raise ValueError("forward_manifests must be a JSON object")
        artifact = cls(
            method=payload["method"],
            partition=payload["partition"],
            pair_dataset_manifest_sha256=payload["pair_dataset_manifest_sha256"],
            pair_dataset_file_sha256=payload["pair_dataset_file_sha256"],
            pair_split_manifest_sha256=payload["pair_split_manifest_sha256"],
            transe_checkpoint_sha256=payload["transe_checkpoint_sha256"],
            baseline_checkpoint_sha256=payload["baseline_checkpoint_sha256"],
            baseline_checkpoint_manifest_sha256=payload[
                "baseline_checkpoint_manifest_sha256"
            ],
            baseline_model_state_sha256=payload["baseline_model_state_sha256"],
            report_embedding_artifact_sha256=payload[
                "report_embedding_artifact_sha256"
            ],
            report_embedding_file_sha256=payload["report_embedding_file_sha256"],
            require_paper_complete_checkpoint=payload[
                "require_paper_complete_checkpoint"
            ],
            forward_manifests=payload["forward_manifests"],
            records=tuple(
                BaselinePairPrediction.from_dict(row) for row in payload["records"]
            ),
            execution_seed=payload["execution_seed"],
            seed_semantics=payload["seed_semantics"],
            scenario_id=payload["scenario_id"],
            scenario_dataset_id=payload["scenario_dataset_id"],
            scenario_input_sha256=payload["scenario_input_sha256"],
            stage_intervals=payload["stage_intervals"],
            stage_resources=payload["stage_resources"],
            stage_seconds=payload["stage_seconds"],
        )
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("baseline prediction artifact_sha256 mismatch")
        if artifact.to_dict() != dict(payload):
            raise ValueError("baseline prediction artifact is not canonical")
        return artifact

    @classmethod
    def from_json(cls, text: str) -> "BaselinePredictionArtifact":
        try:
            payload = _strict_json_loads(text)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("invalid baseline prediction JSON") from error
        if not isinstance(payload, Mapping):
            raise ValueError("baseline prediction JSON must be an object")
        return cls.from_dict(payload)


@dataclass(frozen=True)
class BaselinePairMetrics:
    """Exact binary metrics derived solely from a signed prediction artifact."""

    prediction_artifact_sha256: str
    method: str
    partition: str
    record_count: int
    tp: int
    tn: int
    fp: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float

    def _content_dict(self) -> Dict[str, object]:
        return {
            "schema_version": _METRICS_VERSION,
            "prediction_artifact_sha256": self.prediction_artifact_sha256,
            "method": self.method,
            "partition": self.partition,
            "record_count": self.record_count,
            "confusion": {"fn": self.fn, "fp": self.fp, "tn": self.tn, "tp": self.tp},
            "metrics": {
                "accuracy": self.accuracy,
                "f1": self.f1,
                "false_positive_rate": self.false_positive_rate,
                "precision": self.precision,
                "recall": self.recall,
            },
        }

    @property
    def artifact_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload


def _partition_hashes(split: PairSplitManifest, partition: str) -> Tuple[str, ...]:
    if partition not in _PARTITIONS:
        raise ValueError(f"partition must be one of {_PARTITIONS}")
    return tuple(getattr(split, f"{partition}_pair_sha256"))


def _verify_upstream_contract(
    dataset: GraphPairDataset,
    split: PairSplitManifest,
    transe_path: PathLike,
    checkpoint_manifest: object,
) -> str:
    validate_pair_split(dataset, split)
    transe_sha256 = _file_sha256(transe_path)
    checks = {
        "pair_dataset_manifest_sha256": dataset.manifest.manifest_sha256,
        "pair_dataset_file_sha256": dataset.manifest.file_sha256,
        "pair_split_manifest_sha256": split.manifest_sha256,
        "transe_checkpoint_sha256": transe_sha256,
    }
    mismatches = [
        name
        for name, value in checks.items()
        if getattr(checkpoint_manifest, name, None) != value
    ]
    if mismatches:
        raise BaselineCheckpointError(
            "inference inputs differ from checkpoint contract: "
            + ", ".join(sorted(mismatches))
        )
    return transe_sha256


def _candidate_edge_payload(pair: GraphPairArtifact) -> Tuple[Mapping[str, object], ...]:
    canonical_edges = canonical_graph_dict(pair.candidate_graph)["edges"]
    if not isinstance(canonical_edges, list):
        raise BaselineInferenceError("canonical candidate edges are invalid")
    by_triple = {
        (edge["head"], edge["relation"], edge["tail"]): edge
        for edge in canonical_edges
    }
    return tuple(
        dict(by_triple[(edge.head, edge.relation, edge.tail)])
        for edge in pair.candidate_graph.edges
    )


def _records_from_batch(
    pairs: Sequence[GraphPairArtifact], output: BaselineOutput
) -> Tuple[BaselinePairPrediction, ...]:
    if len(pairs) != output.logits.numel():
        raise BaselineInferenceError("baseline output batch cardinality mismatch")
    node_offset = 0
    edge_offset = 0
    records = []
    for index, pair in enumerate(pairs):
        node_count = len(pair.candidate_graph.nodes)
        edge_count = len(pair.candidate_graph.edges)
        node_slice = output.node_scores[node_offset : node_offset + node_count]
        edge_slice = output.edge_scores[edge_offset : edge_offset + edge_count]
        if node_slice.numel() != node_count or edge_slice.numel() != edge_count:
            raise BaselineInferenceError(
                f"reconstruction score cardinality mismatch for {pair.manifest.pair_id!r}"
            )
        records.append(
            BaselinePairPrediction(
                pair_id=pair.manifest.pair_id,
                pair_sha256=pair.pair_sha256,
                label=pair.manifest.label,
                logit=float(output.logits[index].detach().cpu()),
                probability=float(output.probabilities[index].detach().cpu()),
                matched=bool(output.matched[index].detach().cpu()),
                candidate_node_ids=tuple(
                    node.id for node in pair.candidate_graph.nodes
                ),
                node_scores=tuple(
                    float(value) for value in node_slice.detach().cpu().tolist()
                ),
                candidate_edges=_candidate_edge_payload(pair),
                edge_scores=tuple(
                    float(value) for value in edge_slice.detach().cpu().tolist()
                ),
                forward_manifest_sha256=output.manifest.manifest_sha256,
            )
        )
        node_offset += node_count
        edge_offset += edge_count
    if node_offset != output.node_scores.numel() or edge_offset != output.edge_scores.numel():
        raise BaselineInferenceError("baseline emitted unassigned reconstruction scores")
    return tuple(records)


_SIMPLIFICATION_CONFIG_KEYS = (
    "compress_isomorphic_components",
    "gih_iterations",
    "initialization_attribute_values",
    "maintenance_relations",
    "merge_functionally_equivalent_nodes",
    "minor_attribute_keys",
    "protected_node_ids",
    "prune_self_loops",
    "read_only_initialization_relations",
    "remove_isolated_nodes",
    "remove_read_only_initialization",
)


def _rq6_simplification_config(value: object) -> SimplificationConfig:
    """Decode the exact JSON policy signed into a community-pair map."""

    if not isinstance(value, Mapping):
        raise BaselineInferenceError("RQ6 simplification config must be an object")
    try:
        _exact_keys(value, _SIMPLIFICATION_CONFIG_KEYS, "RQ6 simplification config")
        sequence_fields = (
            "maintenance_relations",
            "minor_attribute_keys",
            "protected_node_ids",
            "read_only_initialization_relations",
        )
        for name in sequence_fields:
            if not isinstance(value[name], list):
                raise TypeError(f"{name} must be an array")
        raw_initialization = value["initialization_attribute_values"]
        if not isinstance(raw_initialization, Mapping):
            raise TypeError("initialization_attribute_values must be an object")
        initialization = {}
        for name, values in raw_initialization.items():
            if not isinstance(values, list):
                raise TypeError(
                    "initialization_attribute_values entries must be arrays"
                )
            initialization[name] = frozenset(values)
        config = SimplificationConfig(
            maintenance_relations=frozenset(value["maintenance_relations"]),
            prune_self_loops=value["prune_self_loops"],
            merge_functionally_equivalent_nodes=value[
                "merge_functionally_equivalent_nodes"
            ],
            minor_attribute_keys=frozenset(value["minor_attribute_keys"]),
            remove_read_only_initialization=value[
                "remove_read_only_initialization"
            ],
            read_only_initialization_relations=frozenset(
                value["read_only_initialization_relations"]
            ),
            initialization_attribute_values=initialization,
            remove_isolated_nodes=value["remove_isolated_nodes"],
            compress_isomorphic_components=value[
                "compress_isomorphic_components"
            ],
            protected_node_ids=frozenset(value["protected_node_ids"]),
            gih_iterations=value["gih_iterations"],
        )
    except (KeyError, TypeError, ValueError) as error:
        raise BaselineInferenceError(
            f"invalid RQ6 simplification config: {error}"
        ) from error
    if config.to_dict() != dict(value):
        raise BaselineInferenceError(
            "RQ6 simplification config is not in canonical normalized form"
        )
    return config


def _rq6_scenario_lineage(
    *,
    dataset: GraphPairDataset,
    selected_pairs: Sequence[GraphPairArtifact],
    pair_split_path: PathLike,
    ground_truth_path: PathLike,
    report_path: PathLike,
    query_artifact_path: PathLike,
    events_path: PathLike,
    community_pair_map_path: PathLike,
) -> Tuple[str, str, Mapping[str, str]]:
    """Validate that an RQ6 test split is derived from one scenario bundle."""

    ground_truth_file = Path(ground_truth_path)
    report_file = Path(report_path)
    query_file = Path(query_artifact_path)
    events_file = Path(events_path)
    community_file = Path(community_pair_map_path)
    pair_split_file = Path(pair_split_path)
    try:
        ground_truth = GroundTruthArtifact.from_json(
            ground_truth_file.read_text(encoding="utf-8")
        )
        query_artifact = QueryGraphArtifact.from_json(
            query_file.read_text(encoding="utf-8")
        )
        community = CommunityPairMapArtifact.from_json(
            community_file.read_text(encoding="utf-8")
        )
        report_text = report_file.read_text(encoding="utf-8")
    except (OSError, UnicodeError, TypeError, ValueError) as error:
        raise BaselineInferenceError(
            f"cannot load verified RQ6 scenario provenance: {error}"
        ) from error
    if not report_text.strip():
        raise BaselineInferenceError("RQ6 scenario report must contain text")

    report_sha256 = _file_sha256(report_file)
    query_sha256 = _file_sha256(query_file)
    events_sha256 = _file_sha256(events_file)
    ground_truth_sha256 = _file_sha256(ground_truth_file)
    community_sha256 = _file_sha256(community_file)
    pair_split_sha256 = _file_sha256(pair_split_file)
    if query_artifact.report_sha256 != report_sha256:
        raise BaselineInferenceError(
            "RQ6 query artifact is derived from a different report"
        )
    if query_artifact.audit_sha256 != events_sha256:
        raise BaselineInferenceError(
            "RQ6 query artifact is derived from a different audit-event stream"
        )
    if (community.scenario_id, community.dataset_id) != (
        ground_truth.scenario_id,
        ground_truth.dataset_id,
    ):
        raise BaselineInferenceError(
            "RQ6 community map and ground truth identify different scenarios"
        )
    if community.ground_truth_sha256 != ground_truth.artifact_sha256:
        raise BaselineInferenceError("RQ6 community map binds different ground truth")
    if community.query_artifact_sha256 != query_artifact.artifact_sha256:
        raise BaselineInferenceError("RQ6 community map binds a different query artifact")
    if community.reviewed_query_graph_sha256 != query_artifact.graph_sha256:
        raise BaselineInferenceError(
            "RQ6 community map binds a different reviewed query graph"
        )
    if community.query_graph_sha256 != query_artifact.graph_sha256:
        raise BaselineInferenceError("RQ6 community map binds a different query graph")
    if "query_perturbation" in community.source_sha256:
        raise BaselineInferenceError("RQ6 baseline cannot consume a perturbed query")
    if community.graph_pair_file_sha256 != dataset.manifest.file_sha256:
        raise BaselineInferenceError("RQ6 community map binds a different graph-pair file")
    expected_source_files = {
        "audit_events": events_sha256,
        "graph_pairs": dataset.manifest.file_sha256,
        "ground_truth": ground_truth_sha256,
        "pair_split": pair_split_sha256,
        "query_artifact": query_sha256,
    }
    for name, expected in expected_source_files.items():
        if community.source_sha256.get(name) != expected:
            raise BaselineInferenceError(
                f"RQ6 community map binds a different {name} source"
            )

    labels = ground_truth.graph_pair_labels
    if labels is None:
        raise BaselineInferenceError("RQ6 ground truth lacks graph-pair labels")
    selected_by_id = {pair.manifest.pair_id: pair for pair in selected_pairs}
    if set(labels) != set(selected_by_id):
        raise BaselineInferenceError(
            "RQ6 ground-truth graph labels must exactly cover the selected test split"
        )
    if any(
        labels[pair_id] is not pair.manifest.label
        for pair_id, pair in selected_by_id.items()
    ):
        raise BaselineInferenceError("RQ6 graph-pair labels differ from ground truth")
    community_by_id = {binding.pair_id: binding for binding in community.bindings}
    if set(community_by_id) != set(selected_by_id):
        raise BaselineInferenceError(
            "RQ6 community map must exactly cover the selected test split"
        )
    for pair_id, pair in selected_by_id.items():
        binding = community_by_id[pair_id]
        if binding.pair_sha256 != pair.pair_sha256 or binding.label is not labels[pair_id]:
            raise BaselineInferenceError(
                f"RQ6 community binding differs from graph pair {pair_id!r}"
            )

    graph_payload = community.graph_build_config
    if "node_attributes" in community.source_sha256:
        raise BaselineInferenceError(
            "RQ6 community map uses node attributes that are not bound as a "
            "baseline scenario input"
        )
    try:
        graph_config = GraphBuildConfig(
            namespace=graph_payload["namespace"],
            prune_self_loops=graph_payload["prune_self_loops"],
            maintenance_relations=frozenset(graph_payload["maintenance_relations"]),
            relation_directions=graph_payload["relation_directions"],
            default_direction=graph_payload["default_direction"],
        )
        grounded = build_external_grounded_graph(
            StrictJsonlEventSource(events_file), graph_config
        )
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise BaselineInferenceError(
            f"cannot rebuild the RQ6 parent provenance graph: {error}"
        ) from error
    try:
        simplification = community.simplification
        if not isinstance(simplification, Mapping) or set(simplification) != {
            "config",
            "enabled",
            "manifest",
        }:
            raise BaselineInferenceError(
                "RQ6 community map has an invalid simplification contract"
            )
        enabled = simplification["enabled"]
        if not isinstance(enabled, bool):
            raise BaselineInferenceError(
                "RQ6 simplification enabled flag must be boolean"
            )
        if enabled:
            config = _rq6_simplification_config(simplification["config"])
            simplified, manifest = simplify_grounded_graph(grounded, config)
            expected_manifest = simplification["manifest"]
            if not isinstance(expected_manifest, Mapping) or manifest.to_dict() != dict(
                expected_manifest
            ):
                raise BaselineInferenceError(
                    "RQ6 rebuilt simplification manifest differs from the community map"
                )
            parent_graph_sha256 = canonical_graph_sha256(simplified.graph)
        else:
            if simplification["config"] is not None or simplification["manifest"] is not None:
                raise BaselineInferenceError(
                    "disabled RQ6 simplification must use null config and manifest"
                )
            parent_graph_sha256 = canonical_graph_sha256(grounded.graph)
        if parent_graph_sha256 != community.provenance_graph_sha256:
            raise BaselineInferenceError(
                "RQ6 rebuilt parent graph differs from the community map"
            )
    finally:
        if grounded.external_store is not None:
            grounded.external_store.close()

    for pair in selected_pairs:
        manifest = pair.manifest
        if manifest.pair_kind != "report_derived":
            raise BaselineInferenceError(
                "RQ6 test split may contain only reviewed report-derived pairs"
            )
        if manifest.query_artifact_sha256 != query_artifact.artifact_sha256:
            raise BaselineInferenceError(
                f"RQ6 graph pair {manifest.pair_id!r} binds a different query artifact"
            )
        if manifest.query_graph_sha256 != query_artifact.graph_sha256:
            raise BaselineInferenceError(
                f"RQ6 graph pair {manifest.pair_id!r} binds a different query graph"
            )
        if manifest.query_source_sha256 != report_sha256:
            raise BaselineInferenceError(
                f"RQ6 graph pair {manifest.pair_id!r} binds a different report"
            )
        if manifest.candidate_source_sha256 != events_sha256:
            raise BaselineInferenceError(
                f"RQ6 graph pair {manifest.pair_id!r} binds different audit events"
            )
        if (
            manifest.candidate_parent_graph_sha256 != parent_graph_sha256
            or manifest.candidate_parent_graph_sha256
            != community.provenance_graph_sha256
        ):
            raise BaselineInferenceError(
                f"RQ6 graph pair {manifest.pair_id!r} binds a different parent graph"
            )

    return (
        ground_truth.scenario_id,
        ground_truth.dataset_id,
        MappingProxyType(
            {
                "audit_events": events_sha256,
                "community_pair_map": community_sha256,
                "graph_pairs": dataset.manifest.file_sha256,
                "ground_truth": ground_truth_sha256,
                "pair_split": pair_split_sha256,
                "parent_graph": parent_graph_sha256,
                "query_artifact": query_sha256,
                "query_artifact_semantic": query_artifact.artifact_sha256,
                "report": report_sha256,
            }
        ),
    )


def predict_baseline_from_pairs(
    *,
    pair_jsonl_path: PathLike,
    split_manifest_path: PathLike,
    transe_checkpoint_path: PathLike,
    baseline_checkpoint_path: PathLike,
    baseline_checkpoint_manifest_path: Optional[PathLike] = None,
    report_embeddings_path: Optional[PathLike] = None,
    partition: str = "test",
    batch_size: int = 20,
    device: str = "cpu",
    require_paper_complete_checkpoint: bool = True,
    stage_resource_book: Optional[StageResourceBook] = None,
    execution_seed: Optional[int] = None,
    scenario_ground_truth_path: Optional[PathLike] = None,
    scenario_report_path: Optional[PathLike] = None,
    scenario_query_artifact_path: Optional[PathLike] = None,
    scenario_events_path: Optional[PathLike] = None,
    scenario_community_pair_map_path: Optional[PathLike] = None,
) -> BaselinePredictionArtifact:
    """Execute one verified baseline on an explicitly selected pair partition."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    dataset = load_graph_pair_jsonl(pair_jsonl_path)
    split = load_pair_split_manifest(split_manifest_path)
    manifest_path = (
        Path(baseline_checkpoint_manifest_path)
        if baseline_checkpoint_manifest_path is not None
        else Path(str(baseline_checkpoint_path) + ".manifest.json")
    )
    checkpoint_manifest = load_baseline_checkpoint_manifest(manifest_path)
    checkpoint_seed = checkpoint_manifest.training_config["seed"]
    if (
        isinstance(checkpoint_seed, bool)
        or not isinstance(checkpoint_seed, int)
        or checkpoint_seed < 0
    ):
        raise BaselineInferenceError("checkpoint training seed is invalid")
    effective_seed = checkpoint_seed if execution_seed is None else execution_seed
    if (
        isinstance(effective_seed, bool)
        or not isinstance(effective_seed, int)
        or effective_seed < 0
    ):
        raise ValueError("execution_seed must be a non-negative integer")
    if effective_seed != checkpoint_seed:
        raise BaselineInferenceError(
            "requested inference seed differs from the checkpoint training seed"
        )
    transe_sha256 = _verify_upstream_contract(
        dataset, split, transe_checkpoint_path, checkpoint_manifest
    )
    selected_hashes = _partition_hashes(split, partition)
    if not selected_hashes:
        raise BaselineInferenceError(f"selected {partition} partition is empty")
    selected_pairs = tuple(dataset.by_hash[value] for value in selected_hashes)
    scenario_paths = (
        scenario_ground_truth_path,
        scenario_report_path,
        scenario_query_artifact_path,
        scenario_events_path,
        scenario_community_pair_map_path,
    )
    if any(value is not None for value in scenario_paths) and not all(
        value is not None for value in scenario_paths
    ):
        raise ValueError("RQ6 scenario provenance inputs must be supplied together")
    scenario_id = None
    scenario_dataset_id = None
    scenario_input_sha256: Mapping[str, str] = {}
    if all(value is not None for value in scenario_paths):
        assert scenario_ground_truth_path is not None
        assert scenario_report_path is not None
        assert scenario_query_artifact_path is not None
        assert scenario_events_path is not None
        assert scenario_community_pair_map_path is not None
        scenario_id, scenario_dataset_id, scenario_input_sha256 = _rq6_scenario_lineage(
            dataset=dataset,
            selected_pairs=selected_pairs,
            pair_split_path=split_manifest_path,
            ground_truth_path=scenario_ground_truth_path,
            report_path=scenario_report_path,
            query_artifact_path=scenario_query_artifact_path,
            events_path=scenario_events_path,
            community_pair_map_path=scenario_community_pair_map_path,
        )

    training_dtype = checkpoint_manifest.training_config["dtype"]
    dtype = {"float32": torch.float32, "float64": torch.float64}[training_dtype]
    target = torch.device(device)
    model = load_baseline_checkpoint(
        baseline_checkpoint_path,
        manifest_path=manifest_path,
        device=device,
        require_complete=require_paper_complete_checkpoint,
    )
    embedder = TransEEmbedder.load(transe_checkpoint_path, device=device)
    tensorized = tuple(
        tensorize_graph_pair(pair, embedder, device=target, dtype=dtype)
        for pair in selected_pairs
    )

    report_artifact = None
    report_file_sha256 = None
    if checkpoint_manifest.method == "APT-CGLP":
        if report_embeddings_path is None:
            raise BaselineInferenceError(
                "APT-CGLP inference requires a hash-bound report embedding artifact"
            )
        report_artifact = load_report_embeddings(report_embeddings_path)
        report_file_sha256 = _file_sha256(report_embeddings_path)
        expected_dim = int(
            checkpoint_manifest.baseline_config["hyperparameters"][
                "report_embedding_dim"
            ]
        )
        if report_artifact.embedding_dim != expected_dim:
            raise BaselineInferenceError(
                "report embedding dimension differs from checkpoint configuration"
            )
        selected_ids = {pair.manifest.pair_id for pair in selected_pairs}
        supplied_ids = set(report_artifact.embeddings)
        if supplied_ids != selected_ids:
            raise BaselineInferenceError(
                "report embedding membership must exactly match the selected partition; "
                f"missing={sorted(selected_ids - supplied_ids)}, "
                f"extra={sorted(supplied_ids - selected_ids)}"
            )
    elif report_embeddings_path is not None:
        raise BaselineInferenceError(
            "report embeddings are accepted only by the APT-CGLP forward path"
        )

    records = []
    forward_manifests: Dict[str, Mapping[str, object]] = {}
    model.eval()
    batches = tuple(
        (
            selected_pairs[start : start + batch_size],
            tensorized[start : start + batch_size],
        )
        for start in range(0, len(selected_pairs), batch_size)
    )

    def execute_batches() -> None:
        for pair_batch, tensor_batch in batches:
            collated = collate_graph_pairs(
                tensor_batch, expected_pairs=len(tensor_batch)
            )
            if checkpoint_manifest.method == "APT-CGLP":
                if not isinstance(model, APTCGLPBaseline) or report_artifact is None:
                    raise BaselineInferenceError("APT-CGLP checkpoint type is inconsistent")
                report_batch = torch.tensor(
                    [
                        report_artifact.embeddings[pair.manifest.pair_id]
                        for pair in pair_batch
                    ],
                    dtype=dtype,
                    device=target,
                )
                output = model(collated.provenance, report_batch)
            else:
                output = model(collated.query, collated.provenance)
            forward_manifests[output.manifest.manifest_sha256] = (
                output.manifest.to_dict()
            )
            records.extend(_records_from_batch(pair_batch, output))

    with torch.no_grad():
        if stage_resource_book is not None and isinstance(
            model, ProvGSearcherBaseline
        ):
            collated_batches = tuple(
                collate_graph_pairs(
                    tensor_batch, expected_pairs=len(tensor_batch)
                )
                for _, tensor_batch in batches
            )
            with stage_resource_book.measure("partition"):
                partitions = tuple(
                    model.partition_phase(collated.provenance)
                    for collated in collated_batches
                )
            with stage_resource_book.measure("search"):
                search_states = tuple(
                    tuple(
                        value.detach().cpu()
                        for value in model.search_phase(
                            collated.query, collated.provenance
                        )
                    )
                    for collated in collated_batches
                )
            with stage_resource_book.measure("reconstruction"):
                for (pair_batch, _), collated, components, search_state in zip(
                    batches, collated_batches, partitions, search_states
                ):
                    output = model.reconstruction_phase(
                        collated.query,
                        collated.provenance,
                        components,
                        tuple(value.to(target) for value in search_state),
                    )
                    forward_manifests[output.manifest.manifest_sha256] = (
                        output.manifest.to_dict()
                    )
                    records.extend(_records_from_batch(pair_batch, output))
        elif stage_resource_book is not None:
            with stage_resource_book.measure("search"):
                execute_batches()
        else:
            execute_batches()

    stage_resources = (
        {} if stage_resource_book is None else stage_resource_book.to_dict()
    )
    stage_intervals = (
        {}
        if stage_resource_book is None
        else {
            name: {
                "ended_monotonic_ns": interval[1],
                "started_monotonic_ns": interval[0],
            }
            for name, interval in stage_resource_book.monotonic_intervals.items()
        }
    )
    stage_seconds = {
        name: float(payload["elapsed_seconds"])
        for name, payload in stage_resources.items()
    }

    artifact = BaselinePredictionArtifact(
        method=checkpoint_manifest.method,
        partition=partition,
        pair_dataset_manifest_sha256=dataset.manifest.manifest_sha256,
        pair_dataset_file_sha256=dataset.manifest.file_sha256,
        pair_split_manifest_sha256=split.manifest_sha256,
        transe_checkpoint_sha256=transe_sha256,
        baseline_checkpoint_sha256=_file_sha256(baseline_checkpoint_path),
        baseline_checkpoint_manifest_sha256=checkpoint_manifest.manifest_sha256,
        baseline_model_state_sha256=checkpoint_manifest.model_state_sha256,
        report_embedding_artifact_sha256=(
            report_artifact.artifact_sha256 if report_artifact is not None else None
        ),
        report_embedding_file_sha256=report_file_sha256,
        require_paper_complete_checkpoint=require_paper_complete_checkpoint,
        forward_manifests=forward_manifests,
        records=tuple(records),
        stage_intervals=stage_intervals,
        stage_resources=stage_resources,
        stage_seconds=stage_seconds,
        execution_seed=effective_seed,
        seed_semantics=_SEED_SEMANTICS,
        scenario_id=scenario_id,
        scenario_dataset_id=scenario_dataset_id,
        scenario_input_sha256=scenario_input_sha256,
    )
    if tuple(record.pair_sha256 for record in artifact.records) != selected_hashes:
        raise BaselineInferenceError("prediction record ordering differs from split")
    return artifact


def evaluate_baseline_predictions(
    artifact: BaselinePredictionArtifact,
) -> BaselinePairMetrics:
    """Compute exact pair-level binary metrics from recorded decisions."""

    if not isinstance(artifact, BaselinePredictionArtifact):
        raise TypeError("artifact must be a BaselinePredictionArtifact")
    tp = sum(record.label and record.matched for record in artifact.records)
    tn = sum(not record.label and not record.matched for record in artifact.records)
    fp = sum(not record.label and record.matched for record in artifact.records)
    fn = sum(record.label and not record.matched for record in artifact.records)
    count = len(artifact.records)
    if tp + fn == 0:
        raise BaselineInferenceError(
            "pair recall requires at least one positive record"
        )
    if fp + tn == 0:
        raise BaselineInferenceError(
            "pair false-positive rate requires at least one negative record"
        )
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn)
    return BaselinePairMetrics(
        prediction_artifact_sha256=artifact.artifact_sha256,
        method=artifact.method,
        partition=artifact.partition,
        record_count=count,
        tp=int(tp),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        accuracy=(tp + tn) / count,
        precision=precision,
        recall=recall,
        f1=f1,
        false_positive_rate=fpr,
    )


def load_baseline_predictions(path: PathLike) -> BaselinePredictionArtifact:
    try:
        return BaselinePredictionArtifact.from_json(Path(path).read_text("utf-8"))
    except (OSError, UnicodeError) as error:
        raise BaselineInferenceError(
            f"cannot read baseline prediction artifact {path}: {error}"
        ) from error


def write_baseline_predictions(
    artifact: BaselinePredictionArtifact, path: PathLike
) -> None:
    if not isinstance(artifact, BaselinePredictionArtifact):
        raise TypeError("artifact must be a BaselinePredictionArtifact")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(_strict_json_text(artifact.to_dict()) + "\n", "utf-8")
