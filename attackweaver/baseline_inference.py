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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from .baseline_training import (
    BaselineCheckpointError,
    load_baseline_checkpoint,
    load_baseline_checkpoint_manifest,
    load_report_embeddings,
)
from .baselines import APTCGLPBaseline, BaselineManifest, BaselineOutput
from .embedding import TransEEmbedder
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
from .query import canonical_graph_dict, canonical_json_sha256, require_sha256


PathLike = Union[str, Path]
_PREDICTION_VERSION = "attackweaver.baseline-predictions.v1"
_METRICS_VERSION = "attackweaver.baseline-pair-metrics.v1"
_PARTITIONS = ("train", "validation", "test")


class BaselineInferenceError(RuntimeError):
    """Raised when an inference input or output breaks its signed contract."""


def _file_sha256(path: PathLike) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError as error:
        raise BaselineInferenceError(f"cannot hash artifact {path}: {error}") from error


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

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", _text(self.method, "method"))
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
            "records": [record.to_dict() for record in self.records],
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
            "records",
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
    transe_sha256 = _verify_upstream_contract(
        dataset, split, transe_checkpoint_path, checkpoint_manifest
    )
    selected_hashes = _partition_hashes(split, partition)
    if not selected_hashes:
        raise BaselineInferenceError(f"selected {partition} partition is empty")
    selected_pairs = tuple(dataset.by_hash[value] for value in selected_hashes)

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
    with torch.no_grad():
        for start in range(0, len(selected_pairs), batch_size):
            pair_batch = selected_pairs[start : start + batch_size]
            tensor_batch = tensorized[start : start + batch_size]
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
