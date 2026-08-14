"""Strict, measured batch inference for the trained AttackWeaver matcher.

This module is the production boundary between graph-pair training artifacts
and scenario evaluation.  It accepts no caller-supplied decisions or metrics:
every decision, node score, and edge score is emitted by a real
``AttackWeaverMatcher.forward`` call over the partition named by a verified
split manifest.  The resulting canonical artifact binds the pair corpus,
split, TransE state, completed matcher checkpoint, training sidecar, exact
partition membership, and the measured search interval/resources.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from time import monotonic_ns
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch

from .config import MatchingConfig
from .edge_observations import pair_scoped_edge_observation_id
from .embedding import TransEEmbedder
from .explainers import matcher_sha256
from .graph import CanonicalEdge
from .json_protocol import parse_strict_json_object
from .matching import AttackWeaverMatcher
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
from .perturbations import canonical_edge_identifier
from .query import canonical_graph_dict, canonical_json_sha256, require_sha256
from .resource_monitor import ResourceMonitor, ResourcePolicy, ResourceSnapshot
from .scenario_evaluation import (
    GroundTruthArtifact,
    PredictionArtifact,
    evaluate_scenario,
)
from .training import (
    MatchingCheckpointError,
    PAPER_GNN_TRAINING_STEPS,
    load_matcher_checkpoint,
)


PathLike = Union[str, Path]
_PARTITIONS = ("train", "validation", "test")
_PREDICTION_VERSION = "attackweaver.matcher-predictions.v2"
_POLICY_VERSION = "attackweaver.matcher-prediction-policy.v1"
_TRAINING_MANIFEST_VERSION = "attackweaver-matcher-training-manifest-v1"


class MatcherInferenceError(RuntimeError):
    """Raised when a matcher inference input or output is not fully bound."""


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
        raise MatcherInferenceError(f"cannot hash artifact {source}: {error}") from error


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


def _finite(value: object, field_name: str, *, minimum: Optional[float] = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (minimum is not None and result < minimum):
        suffix = "" if minimum is None else f" and >= {minimum}"
        raise ValueError(f"{field_name} must be finite{suffix}")
    return result


def _probability(value: object, field_name: str) -> float:
    result = _finite(value, field_name)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{field_name} must lie in [0, 1]")
    return result


def _sigmoid(value: float) -> float:
    """Numerically stable scalar sigmoid used for artifact cross-checking."""

    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponential = math.exp(value)
    return exponential / (1.0 + exponential)


def _nonnegative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _positive_int(value: object, field_name: str) -> int:
    result = _nonnegative_int(value, field_name)
    if result == 0:
        raise ValueError(f"{field_name} must be positive")
    return result


def _timestamp(value: object, field_name: str) -> object:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be boolean")
    if isinstance(value, (int, float)):
        return _finite(value, field_name)
    return _text(value, field_name)


def _read_strict_object(path: PathLike, artifact_name: str) -> Mapping[str, object]:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise MatcherInferenceError(f"cannot read {artifact_name} {source}: {error}") from error
    try:
        return parse_strict_json_object(text)
    except ValueError as error:
        raise MatcherInferenceError(f"invalid {artifact_name}: {error}") from error


def _atomic_write(path: PathLike, payload: object) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = _canonical_bytes(payload) + b"\n"
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=str(destination.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


@dataclass(frozen=True)
class MatcherTrainingBinding:
    """Verified identities extracted from the matcher training sidecar."""

    manifest_sha256: str
    manifest_file_sha256: str
    checkpoint_sha256: str
    training_seed: int
    final_step: int
    complete: bool
    matching_configuration_sha256: str

    def __post_init__(self) -> None:
        for name in (
            "manifest_sha256",
            "manifest_file_sha256",
            "checkpoint_sha256",
            "matching_configuration_sha256",
        ):
            require_sha256(getattr(self, name), name)
        _nonnegative_int(self.final_step, "final_step")
        _nonnegative_int(self.training_seed, "training_seed")
        if not isinstance(self.complete, bool):
            raise TypeError("complete must be boolean")


@dataclass(frozen=True)
class MatcherCheckpointSeedBinding:
    """Minimal signed checkpoint/seed identity usable by hunt inference."""

    manifest_sha256: str
    manifest_file_sha256: str
    checkpoint_sha256: str
    training_seed: int
    final_step: int
    complete: bool

    def __post_init__(self) -> None:
        for name in (
            "manifest_sha256",
            "manifest_file_sha256",
            "checkpoint_sha256",
        ):
            require_sha256(getattr(self, name), name)
        _nonnegative_int(self.training_seed, "training_seed")
        _nonnegative_int(self.final_step, "final_step")
        if not isinstance(self.complete, bool):
            raise TypeError("complete must be boolean")


def verify_matcher_checkpoint_seed(
    *,
    manifest_path: PathLike,
    checkpoint_path: PathLike,
    transe_checkpoint_path: Optional[PathLike] = None,
    expected_training_seed: int,
    require_complete: bool = True,
) -> MatcherCheckpointSeedBinding:
    """Verify the seed/completion/checkpoint closure without training data.

    Hunt execution does not consume the matcher training pair corpus, but it
    must still prove that the selected checkpoint was trained for the paper
    point's exact seed.  The complete matcher verifier performs the stronger
    pair/split/TransE checks for RQ1/RQ2.
    """

    _nonnegative_int(expected_training_seed, "expected_training_seed")
    payload = _read_strict_object(manifest_path, "matcher training manifest")
    expected = {
        "format_version",
        "pairs_path",
        "pair_dataset",
        "pair_split",
        "transe_checkpoint_path",
        "transe_checkpoint_sha256",
        "matching_configuration",
        "matching_configuration_sha256",
        "training_seed",
        "sampling",
        "start_step",
        "final_step",
        "paper_training_steps",
        "complete",
        "last_result",
        "joint_checkpoint_path",
        "joint_checkpoint_sha256",
        "matcher_checkpoint_path",
        "matcher_checkpoint_sha256",
    }
    _exact_keys(payload, expected, "matcher training manifest")
    if payload["format_version"] != _TRAINING_MANIFEST_VERSION:
        raise MatcherInferenceError("unsupported matcher training manifest version")
    for name in ("start_step", "final_step", "paper_training_steps", "training_seed"):
        _nonnegative_int(payload[name], name)
    training_seed = int(payload["training_seed"])
    if training_seed != expected_training_seed:
        raise MatchingCheckpointError(
            "matcher training seed differs from the requested execution seed"
        )
    checkpoint_sha256 = _file_sha256(checkpoint_path)
    if payload["matcher_checkpoint_sha256"] != checkpoint_sha256:
        raise MatchingCheckpointError(
            "matcher checkpoint differs from its training manifest"
        )
    if transe_checkpoint_path is not None:
        transe_sha256 = _file_sha256(transe_checkpoint_path)
        if payload["transe_checkpoint_sha256"] != transe_sha256:
            raise MatchingCheckpointError(
                "TransE checkpoint differs from the matcher training manifest"
            )
    final_step = int(payload["final_step"])
    paper_steps = int(payload["paper_training_steps"])
    complete = payload["complete"]
    if not isinstance(complete, bool):
        raise MatcherInferenceError("matcher training complete flag must be boolean")
    if paper_steps != PAPER_GNN_TRAINING_STEPS:
        raise MatchingCheckpointError("training manifest changes the paper step count")
    if complete != (final_step == paper_steps):
        raise MatchingCheckpointError(
            "training manifest complete flag and final step disagree"
        )
    if require_complete and not complete:
        raise MatchingCheckpointError(
            "inference requires the completed 500,000-step matching checkpoint"
        )
    return MatcherCheckpointSeedBinding(
        manifest_sha256=canonical_json_sha256(payload),
        manifest_file_sha256=_file_sha256(manifest_path),
        checkpoint_sha256=checkpoint_sha256,
        training_seed=training_seed,
        final_step=final_step,
        complete=complete,
    )


def verify_matcher_training_manifest(
    *,
    manifest_path: PathLike,
    checkpoint_path: PathLike,
    dataset: GraphPairDataset,
    split: PairSplitManifest,
    transe_checkpoint_path: PathLike,
    model: torch.nn.Module,
    require_complete: bool,
    expected_training_seed: Optional[int] = None,
) -> MatcherTrainingBinding:
    """Verify the sidecar produced by ``train-matcher`` against live inputs."""

    payload = _read_strict_object(manifest_path, "matcher training manifest")
    expected = {
        "format_version",
        "pairs_path",
        "pair_dataset",
        "pair_split",
        "transe_checkpoint_path",
        "transe_checkpoint_sha256",
        "matching_configuration",
        "matching_configuration_sha256",
        "training_seed",
        "sampling",
        "start_step",
        "final_step",
        "paper_training_steps",
        "complete",
        "last_result",
        "joint_checkpoint_path",
        "joint_checkpoint_sha256",
        "matcher_checkpoint_path",
        "matcher_checkpoint_sha256",
    }
    _exact_keys(payload, expected, "matcher training manifest")
    if payload["format_version"] != _TRAINING_MANIFEST_VERSION:
        raise MatcherInferenceError("unsupported matcher training manifest version")
    if payload["pair_dataset"] != dataset.manifest.to_dict():
        raise MatchingCheckpointError(
            "pair dataset differs from the matcher training manifest"
        )
    if payload["pair_split"] != split.to_dict():
        raise MatchingCheckpointError(
            "pair split differs from the matcher training manifest"
        )
    transe_sha256 = _file_sha256(transe_checkpoint_path)
    if payload["transe_checkpoint_sha256"] != transe_sha256:
        raise MatchingCheckpointError(
            "TransE checkpoint differs from the matcher training manifest"
        )
    checkpoint_sha256 = _file_sha256(checkpoint_path)
    if payload["matcher_checkpoint_sha256"] != checkpoint_sha256:
        raise MatchingCheckpointError(
            "matcher checkpoint differs from its training manifest"
        )
    if not hasattr(model, "config"):
        raise MatchingCheckpointError("loaded matcher lacks its matching configuration")
    configuration = asdict(model.config)  # type: ignore[arg-type]
    configuration_sha256 = canonical_json_sha256(configuration)
    if payload["matching_configuration"] != configuration:
        raise MatchingCheckpointError(
            "loaded matcher configuration differs from the training manifest"
        )
    if payload["matching_configuration_sha256"] != configuration_sha256:
        raise MatchingCheckpointError(
            "matching configuration hash differs from the training manifest"
        )
    for name in ("start_step", "final_step", "paper_training_steps", "training_seed"):
        _nonnegative_int(payload[name], name)
    training_seed = int(payload["training_seed"])
    if expected_training_seed is not None:
        _nonnegative_int(expected_training_seed, "expected_training_seed")
        if training_seed != expected_training_seed:
            raise MatchingCheckpointError(
                "matcher training seed differs from the requested execution seed"
            )
    final_step = int(payload["final_step"])
    paper_steps = int(payload["paper_training_steps"])
    complete = payload["complete"]
    if not isinstance(complete, bool):
        raise MatcherInferenceError("matcher training complete flag must be boolean")
    if paper_steps != PAPER_GNN_TRAINING_STEPS:
        raise MatchingCheckpointError("training manifest changes the paper step count")
    if complete != (final_step == paper_steps):
        raise MatchingCheckpointError(
            "training manifest complete flag and final step disagree"
        )
    if require_complete and not complete:
        raise MatchingCheckpointError(
            "inference requires the completed 500,000-step matching checkpoint"
        )
    if payload["sampling"] not in {"with_replacement", "without_replacement"}:
        raise MatcherInferenceError("matcher training sampling mode is invalid")
    require_sha256(payload["joint_checkpoint_sha256"], "joint_checkpoint_sha256")
    for name in (
        "pairs_path",
        "transe_checkpoint_path",
        "joint_checkpoint_path",
        "matcher_checkpoint_path",
    ):
        _text(payload[name], name)
    return MatcherTrainingBinding(
        manifest_sha256=canonical_json_sha256(payload),
        manifest_file_sha256=_file_sha256(manifest_path),
        checkpoint_sha256=checkpoint_sha256,
        training_seed=training_seed,
        final_step=final_step,
        complete=complete,
        matching_configuration_sha256=configuration_sha256,
    )


@dataclass(frozen=True)
class MatcherInferenceMeasurement:
    """Actual process-monotonic interval and resource snapshot for forward calls."""

    started_monotonic_ns: int
    ended_monotonic_ns: int
    resources: ResourceSnapshot

    def __post_init__(self) -> None:
        _nonnegative_int(self.started_monotonic_ns, "started_monotonic_ns")
        _positive_int(self.ended_monotonic_ns, "ended_monotonic_ns")
        if self.ended_monotonic_ns <= self.started_monotonic_ns:
            raise ValueError("matcher inference interval must have positive duration")
        if not isinstance(self.resources, ResourceSnapshot):
            raise TypeError("resources must be a ResourceSnapshot")

    def to_dict(self) -> Dict[str, object]:
        return {
            "clock": "time.monotonic_ns",
            "ended_monotonic_ns": self.ended_monotonic_ns,
            "resources": self.resources.to_dict(),
            "started_monotonic_ns": self.started_monotonic_ns,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MatcherInferenceMeasurement":
        _exact_keys(
            payload,
            ("clock", "ended_monotonic_ns", "resources", "started_monotonic_ns"),
            "matcher inference measurement",
        )
        if payload["clock"] != "time.monotonic_ns":
            raise ValueError("unsupported matcher inference interval clock")
        resources = payload["resources"]
        if not isinstance(resources, Mapping):
            raise ValueError("matcher inference resources must be an object")
        _exact_keys(
            resources,
            (
                "elapsed_seconds",
                "host_peak_rss_bytes",
                "gpu_peak_allocated_bytes",
                "gpu_peak_reserved_bytes",
                "gpu_peak_nvidia_smi_bytes",
                "host_available",
                "gpu_available",
                "nvidia_smi_available",
                "notices",
            ),
            "resource snapshot",
        )
        if not isinstance(resources["notices"], list):
            raise ValueError("resource notices must be an array")
        for name in ("host_available", "gpu_available", "nvidia_smi_available"):
            if not isinstance(resources[name], bool):
                raise ValueError(f"resource {name} must be boolean")
        snapshot = ResourceSnapshot(
            elapsed_seconds=_finite(
                resources["elapsed_seconds"], "elapsed_seconds", minimum=0.0
            ),
            host_peak_rss_bytes=resources["host_peak_rss_bytes"],
            gpu_peak_allocated_bytes=resources["gpu_peak_allocated_bytes"],
            gpu_peak_reserved_bytes=resources["gpu_peak_reserved_bytes"],
            gpu_peak_nvidia_smi_bytes=resources["gpu_peak_nvidia_smi_bytes"],
            host_available=resources["host_available"],
            gpu_available=resources["gpu_available"],
            nvidia_smi_available=resources["nvidia_smi_available"],
            notices=tuple(_text(value, "resource notice") for value in resources["notices"]),
        )
        return cls(
            started_monotonic_ns=payload["started_monotonic_ns"],
            ended_monotonic_ns=payload["ended_monotonic_ns"],
            resources=snapshot,
        )


def _candidate_edge_payload(pair: GraphPairArtifact) -> Tuple[Mapping[str, object], ...]:
    canonical_edges = canonical_graph_dict(pair.candidate_graph)["edges"]
    if not isinstance(canonical_edges, list):
        raise MatcherInferenceError("canonical candidate edges are invalid")
    by_triple = {
        (edge["head"], edge["relation"], edge["tail"]): edge
        for edge in canonical_edges
    }
    return tuple(
        dict(by_triple[(edge.head, edge.relation, edge.tail)])
        for edge in pair.candidate_graph.edges
    )


@dataclass(frozen=True)
class MatcherPairPrediction:
    """One measured decision and its aligned candidate-graph evidence."""

    pair_id: str
    pair_sha256: str
    label: bool
    query_graph_sha256: str
    candidate_graph_sha256: str
    logit: float
    probability: float
    matched: bool
    candidate_node_ids: Tuple[str, ...]
    node_scores: Tuple[float, ...]
    candidate_edge_ids: Tuple[str, ...]
    candidate_observation_edge_ids: Tuple[str, ...]
    candidate_edges: Tuple[Mapping[str, object], ...]
    edge_scores: Tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "pair_id", _text(self.pair_id, "pair_id"))
        for name in (
            "pair_sha256",
            "query_graph_sha256",
            "candidate_graph_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if not isinstance(self.label, bool) or not isinstance(self.matched, bool):
            raise TypeError("label and matched must be boolean")
        object.__setattr__(self, "logit", _finite(self.logit, "logit"))
        object.__setattr__(
            self, "probability", _probability(self.probability, "probability")
        )
        node_ids = tuple(_text(value, "candidate node ID") for value in self.candidate_node_ids)
        node_scores = tuple(_probability(value, "node score") for value in self.node_scores)
        edge_ids = tuple(_text(value, "candidate edge ID") for value in self.candidate_edge_ids)
        observation_edge_ids = tuple(
            _text(value, "candidate observation edge ID")
            for value in self.candidate_observation_edge_ids
        )
        edge_scores = tuple(_probability(value, "edge score") for value in self.edge_scores)
        edges = tuple(dict(edge) for edge in self.candidate_edges)
        if not node_ids or len(node_ids) != len(node_scores):
            raise ValueError("candidate node IDs and scores must align and be non-empty")
        if (
            not edge_ids
            or len(edge_ids) != len(edge_scores)
            or len(edge_ids) != len(edges)
            or len(observation_edge_ids) != len(edge_ids)
        ):
            raise ValueError(
                "candidate canonical IDs, observation IDs, payloads, and scores must align"
            )
        if (
            len(set(node_ids)) != len(node_ids)
            or len(set(edge_ids)) != len(edge_ids)
            or len(set(observation_edge_ids)) != len(observation_edge_ids)
        ):
            raise ValueError("candidate node and edge identities must be unique per pair")
        expected_observation_ids = tuple(
            pair_scoped_edge_observation_id(self.pair_id, self.pair_sha256, edge_id)
            for edge_id in edge_ids
        )
        if observation_edge_ids != expected_observation_ids:
            raise ValueError(
                "candidate observation edge IDs do not bind their pair and canonical IDs"
            )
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
            _positive_int(edge["count"], f"candidate_edges[{index}].count")
            _timestamp(edge["first_timestamp"], f"candidate_edges[{index}].first_timestamp")
            _timestamp(edge["last_timestamp"], f"candidate_edges[{index}].last_timestamp")
            canonical_edge = CanonicalEdge(
                head=edge["head"],
                relation=edge["relation"],
                tail=edge["tail"],
                count=edge["count"],
                first_timestamp=edge["first_timestamp"],
                last_timestamp=edge["last_timestamp"],
            )
            if canonical_edge_identifier(canonical_edge) != edge_ids[index]:
                raise ValueError(
                    f"candidate_edge_ids[{index}] does not identify its edge payload"
                )
        expected_node_scores = {node_id: [0.0, 0] for node_id in node_ids}
        for edge, score in zip(edges, edge_scores):
            for node_id in (edge["head"], edge["tail"]):
                if node_id not in expected_node_scores:
                    raise ValueError("candidate edge endpoint is absent from candidate nodes")
                expected_node_scores[node_id][0] += score
                expected_node_scores[node_id][1] += 1
        for node_id, score in zip(node_ids, node_scores):
            total, count = expected_node_scores[node_id]
            expected_score = total / count if count else 0.0
            if not math.isclose(score, expected_score, rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(
                    "node score does not equal the incident-edge probability mean"
                )
        object.__setattr__(self, "candidate_node_ids", node_ids)
        object.__setattr__(self, "node_scores", node_scores)
        object.__setattr__(self, "candidate_edge_ids", edge_ids)
        object.__setattr__(
            self, "candidate_observation_edge_ids", observation_edge_ids
        )
        object.__setattr__(self, "candidate_edges", edges)
        object.__setattr__(self, "edge_scores", edge_scores)

    def _content_dict(self) -> Dict[str, object]:
        return {
            "candidate_edge_ids": list(self.candidate_edge_ids),
            "candidate_observation_edge_ids": list(
                self.candidate_observation_edge_ids
            ),
            "candidate_edges": [dict(edge) for edge in self.candidate_edges],
            "candidate_graph_sha256": self.candidate_graph_sha256,
            "candidate_node_ids": list(self.candidate_node_ids),
            "edge_scores": list(self.edge_scores),
            "label": self.label,
            "logit": self.logit,
            "matched": self.matched,
            "node_scores": list(self.node_scores),
            "pair_id": self.pair_id,
            "pair_sha256": self.pair_sha256,
            "probability": self.probability,
            "query_graph_sha256": self.query_graph_sha256,
        }

    @property
    def record_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["record_sha256"] = self.record_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MatcherPairPrediction":
        _exact_keys(
            payload,
            (
                "candidate_edge_ids",
                "candidate_observation_edge_ids",
                "candidate_edges",
                "candidate_graph_sha256",
                "candidate_node_ids",
                "edge_scores",
                "label",
                "logit",
                "matched",
                "node_scores",
                "pair_id",
                "pair_sha256",
                "probability",
                "query_graph_sha256",
                "record_sha256",
            ),
            "matcher pair prediction",
        )
        for name in (
            "candidate_edge_ids",
            "candidate_observation_edge_ids",
            "candidate_edges",
            "candidate_node_ids",
            "edge_scores",
            "node_scores",
        ):
            if not isinstance(payload[name], list):
                raise ValueError(f"{name} must be a JSON array")
        record = cls(
            pair_id=payload["pair_id"],
            pair_sha256=payload["pair_sha256"],
            label=payload["label"],
            query_graph_sha256=payload["query_graph_sha256"],
            candidate_graph_sha256=payload["candidate_graph_sha256"],
            logit=payload["logit"],
            probability=payload["probability"],
            matched=payload["matched"],
            candidate_node_ids=tuple(payload["candidate_node_ids"]),
            node_scores=tuple(payload["node_scores"]),
            candidate_edge_ids=tuple(payload["candidate_edge_ids"]),
            candidate_observation_edge_ids=tuple(
                payload["candidate_observation_edge_ids"]
            ),
            candidate_edges=tuple(payload["candidate_edges"]),
            edge_scores=tuple(payload["edge_scores"]),
        )
        if payload["record_sha256"] != record.record_sha256:
            raise ValueError("matcher pair prediction record_sha256 mismatch")
        return record


@dataclass(frozen=True)
class MatcherPredictionArtifact:
    """Canonical ledger for one real matcher pass over one split partition."""

    partition: str
    partition_pair_sha256: Tuple[str, ...]
    pair_dataset_manifest_sha256: str
    pair_dataset_file_sha256: str
    pair_split_manifest_sha256: str
    pair_split_file_sha256: str
    transe_checkpoint_sha256: str
    matcher_checkpoint_sha256: str
    matcher_training_manifest_sha256: str
    matcher_training_manifest_file_sha256: str
    matcher_model_sha256: str
    matcher_training_final_step: int
    matcher_training_complete: bool
    matching_configuration: Mapping[str, object]
    matching_configuration_sha256: str
    require_complete_checkpoint: bool
    batch_size: int
    device: str
    dtype: str
    measurement: MatcherInferenceMeasurement
    records: Tuple[MatcherPairPrediction, ...]
    execution_seed: int
    matcher_training_seed: int
    seed_semantics: str

    def __post_init__(self) -> None:
        if self.partition not in _PARTITIONS:
            raise ValueError(f"partition must be one of {_PARTITIONS}")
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
            "matching_configuration_sha256",
        ):
            require_sha256(getattr(self, name), name)
        partition_hashes = tuple(self.partition_pair_sha256)
        for value in partition_hashes:
            require_sha256(value, "partition_pair_sha256")
        if not partition_hashes or len(set(partition_hashes)) != len(partition_hashes):
            raise ValueError("partition_pair_sha256 must be non-empty and unique")
        object.__setattr__(self, "partition_pair_sha256", partition_hashes)
        _nonnegative_int(self.matcher_training_final_step, "matcher_training_final_step")
        _nonnegative_int(self.execution_seed, "execution_seed")
        _nonnegative_int(self.matcher_training_seed, "matcher_training_seed")
        if self.execution_seed != self.matcher_training_seed:
            raise ValueError(
                "deterministic matcher inference requires execution and training seeds to match"
            )
        if self.seed_semantics != "deterministic_inference_from_seeded_checkpoint":
            raise ValueError("matcher seed_semantics is invalid")
        if not isinstance(self.matcher_training_complete, bool):
            raise TypeError("matcher_training_complete must be boolean")
        if self.matcher_training_complete != (
            self.matcher_training_final_step == PAPER_GNN_TRAINING_STEPS
        ):
            raise ValueError("matcher training completion and final step disagree")
        if self.require_complete_checkpoint and not self.matcher_training_complete:
            raise ValueError("artifact requires a complete matcher checkpoint")
        configuration = json.loads(_canonical_bytes(dict(self.matching_configuration)))
        if not isinstance(configuration, dict):
            raise ValueError("matching_configuration must be a JSON object")
        try:
            parsed_configuration = MatchingConfig(**configuration)
        except (TypeError, ValueError) as error:
            raise ValueError("matching_configuration is invalid") from error
        if asdict(parsed_configuration) != configuration:
            raise ValueError("matching_configuration is not canonical")
        if canonical_json_sha256(configuration) != self.matching_configuration_sha256:
            raise ValueError("matching configuration hash mismatch")
        object.__setattr__(self, "matching_configuration", MappingProxyType(configuration))
        if not isinstance(self.require_complete_checkpoint, bool):
            raise TypeError("require_complete_checkpoint must be boolean")
        _positive_int(self.batch_size, "batch_size")
        device_text = _text(self.device, "device")
        try:
            parsed_device = torch.device(device_text)
        except (TypeError, RuntimeError) as error:
            raise ValueError("device is not a valid torch device") from error
        if parsed_device.type not in {"cpu", "cuda"} or str(parsed_device) != device_text:
            raise ValueError("device must be a canonical CPU or CUDA torch device")
        object.__setattr__(self, "device", device_text)
        if self.dtype not in {"torch.float32", "torch.float64"}:
            raise ValueError("dtype must identify a supported matcher floating dtype")
        if not isinstance(self.measurement, MatcherInferenceMeasurement):
            raise TypeError("measurement must be a MatcherInferenceMeasurement")
        records = tuple(self.records)
        if not records or not all(isinstance(row, MatcherPairPrediction) for row in records):
            raise ValueError("records must contain measured matcher predictions")
        if tuple(row.pair_sha256 for row in records) != partition_hashes:
            raise ValueError("record ordering/membership differs from the selected partition")
        pair_ids = tuple(row.pair_id for row in records)
        if len(set(pair_ids)) != len(pair_ids):
            raise ValueError("matcher prediction pair IDs must be unique")
        observation_edge_ids = tuple(
            edge_id
            for row in records
            for edge_id in row.candidate_observation_edge_ids
        )
        if len(set(observation_edge_ids)) != len(observation_edge_ids):
            raise ValueError(
                "pair-scoped observation edge IDs must be globally unique"
            )
        threshold = parsed_configuration.match_threshold
        for row in records:
            expected_probability = _sigmoid(row.logit)
            if not math.isclose(
                row.probability,
                expected_probability,
                rel_tol=1e-6,
                abs_tol=1e-7,
            ):
                raise ValueError("pair probability does not equal sigmoid(logit)")
            if row.matched != (row.probability >= threshold):
                raise ValueError("pair decision differs from the configured threshold")
        object.__setattr__(self, "records", records)

    def _content_dict(self) -> Dict[str, object]:
        return {
            "batch_size": self.batch_size,
            "device": self.device,
            "dtype": self.dtype,
            "execution_seed": self.execution_seed,
            "format_version": _PREDICTION_VERSION,
            "matcher_checkpoint_sha256": self.matcher_checkpoint_sha256,
            "matcher_model_sha256": self.matcher_model_sha256,
            "matcher_training_complete": self.matcher_training_complete,
            "matcher_training_final_step": self.matcher_training_final_step,
            "matcher_training_manifest_file_sha256": self.matcher_training_manifest_file_sha256,
            "matcher_training_manifest_sha256": self.matcher_training_manifest_sha256,
            "matcher_training_seed": self.matcher_training_seed,
            "matching_configuration": dict(self.matching_configuration),
            "matching_configuration_sha256": self.matching_configuration_sha256,
            "measurement": self.measurement.to_dict(),
            "pair_dataset_file_sha256": self.pair_dataset_file_sha256,
            "pair_dataset_manifest_sha256": self.pair_dataset_manifest_sha256,
            "pair_split_file_sha256": self.pair_split_file_sha256,
            "pair_split_manifest_sha256": self.pair_split_manifest_sha256,
            "partition": self.partition,
            "partition_pair_sha256": list(self.partition_pair_sha256),
            "records": [row.to_dict() for row in self.records],
            "require_complete_checkpoint": self.require_complete_checkpoint,
            "seed_semantics": self.seed_semantics,
            "transe_checkpoint_sha256": self.transe_checkpoint_sha256,
        }

    @property
    def artifact_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MatcherPredictionArtifact":
        expected = {
            "artifact_sha256",
            "batch_size",
            "device",
            "dtype",
            "execution_seed",
            "format_version",
            "matcher_checkpoint_sha256",
            "matcher_model_sha256",
            "matcher_training_complete",
            "matcher_training_final_step",
            "matcher_training_manifest_file_sha256",
            "matcher_training_manifest_sha256",
            "matcher_training_seed",
            "matching_configuration",
            "matching_configuration_sha256",
            "measurement",
            "pair_dataset_file_sha256",
            "pair_dataset_manifest_sha256",
            "pair_split_file_sha256",
            "pair_split_manifest_sha256",
            "partition",
            "partition_pair_sha256",
            "records",
            "require_complete_checkpoint",
            "seed_semantics",
            "transe_checkpoint_sha256",
        }
        _exact_keys(payload, expected, "matcher prediction artifact")
        if payload["format_version"] != _PREDICTION_VERSION:
            raise ValueError("unsupported matcher prediction format version")
        if not isinstance(payload["partition_pair_sha256"], list):
            raise ValueError("partition_pair_sha256 must be an array")
        if not isinstance(payload["records"], list):
            raise ValueError("matcher prediction records must be an array")
        if not isinstance(payload["matching_configuration"], Mapping):
            raise ValueError("matching_configuration must be an object")
        if not isinstance(payload["measurement"], Mapping):
            raise ValueError("measurement must be an object")
        artifact = cls(
            partition=payload["partition"],
            partition_pair_sha256=tuple(payload["partition_pair_sha256"]),
            pair_dataset_manifest_sha256=payload["pair_dataset_manifest_sha256"],
            pair_dataset_file_sha256=payload["pair_dataset_file_sha256"],
            pair_split_manifest_sha256=payload["pair_split_manifest_sha256"],
            pair_split_file_sha256=payload["pair_split_file_sha256"],
            transe_checkpoint_sha256=payload["transe_checkpoint_sha256"],
            matcher_checkpoint_sha256=payload["matcher_checkpoint_sha256"],
            matcher_training_manifest_sha256=payload["matcher_training_manifest_sha256"],
            matcher_training_manifest_file_sha256=payload[
                "matcher_training_manifest_file_sha256"
            ],
            matcher_model_sha256=payload["matcher_model_sha256"],
            matcher_training_final_step=payload["matcher_training_final_step"],
            matcher_training_complete=payload["matcher_training_complete"],
            matching_configuration=payload["matching_configuration"],
            matching_configuration_sha256=payload["matching_configuration_sha256"],
            require_complete_checkpoint=payload["require_complete_checkpoint"],
            batch_size=payload["batch_size"],
            device=payload["device"],
            dtype=payload["dtype"],
            measurement=MatcherInferenceMeasurement.from_dict(payload["measurement"]),
            records=tuple(MatcherPairPrediction.from_dict(row) for row in payload["records"]),
            execution_seed=payload["execution_seed"],
            matcher_training_seed=payload["matcher_training_seed"],
            seed_semantics=payload["seed_semantics"],
        )
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("matcher prediction artifact_sha256 mismatch")
        if artifact.to_dict() != dict(payload):
            raise ValueError("matcher prediction artifact is not canonical")
        return artifact


@dataclass(frozen=True)
class BoundMatcherRuntime:
    """Loaded and verified runtime shared by inference and batch explainers."""

    dataset: GraphPairDataset
    split: PairSplitManifest
    embedder: TransEEmbedder
    matcher: AttackWeaverMatcher
    training_binding: MatcherTrainingBinding
    pair_split_file_sha256: str
    transe_checkpoint_sha256: str
    model_sha256: str


def load_bound_matcher_runtime(
    *,
    pair_jsonl_path: PathLike,
    split_manifest_path: PathLike,
    transe_checkpoint_path: PathLike,
    matcher_checkpoint_path: PathLike,
    matcher_training_manifest_path: Optional[PathLike] = None,
    device: str = "cpu",
    require_complete_checkpoint: bool = True,
    expected_training_seed: Optional[int] = None,
) -> BoundMatcherRuntime:
    """Load every matcher input and reject any sidecar or hash mismatch."""

    dataset = load_graph_pair_jsonl(pair_jsonl_path)
    split = load_pair_split_manifest(split_manifest_path)
    validate_pair_split(dataset, split)
    manifest_path = (
        Path(matcher_training_manifest_path)
        if matcher_training_manifest_path is not None
        else Path(str(matcher_checkpoint_path) + ".manifest.json")
    )
    matcher = load_matcher_checkpoint(
        matcher_checkpoint_path,
        device=device,
        require_complete=require_complete_checkpoint,
    )
    binding = verify_matcher_training_manifest(
        manifest_path=manifest_path,
        checkpoint_path=matcher_checkpoint_path,
        dataset=dataset,
        split=split,
        transe_checkpoint_path=transe_checkpoint_path,
        model=matcher,
        require_complete=require_complete_checkpoint,
        expected_training_seed=expected_training_seed,
    )
    embedder = TransEEmbedder.load(transe_checkpoint_path, device=device)
    return BoundMatcherRuntime(
        dataset=dataset,
        split=split,
        embedder=embedder,
        matcher=matcher,
        training_binding=binding,
        pair_split_file_sha256=_file_sha256(split_manifest_path),
        transe_checkpoint_sha256=_file_sha256(transe_checkpoint_path),
        model_sha256=matcher_sha256(matcher),  # type: ignore[arg-type]
    )


def _partition_hashes(split: PairSplitManifest, partition: str) -> Tuple[str, ...]:
    if partition not in _PARTITIONS:
        raise ValueError(f"partition must be one of {_PARTITIONS}")
    return tuple(getattr(split, f"{partition}_pair_sha256"))


def _records_from_forward(
    pairs: Sequence[GraphPairArtifact], output: object
) -> Tuple[MatcherPairPrediction, ...]:
    required = (
        "logits",
        "probabilities",
        "matched",
        "edge_probabilities",
        "node_anchor_scores",
    )
    if any(not hasattr(output, name) for name in required):
        raise MatcherInferenceError("matcher forward output has an invalid contract")
    logits = output.logits
    probabilities = output.probabilities
    matched = output.matched
    edge_probabilities = output.edge_probabilities
    node_anchor_scores = output.node_anchor_scores
    if len(pairs) != logits.numel():
        raise MatcherInferenceError("matcher output batch cardinality mismatch")
    node_offset = 0
    edge_offset = 0
    records = []
    for index, pair in enumerate(pairs):
        node_count = len(pair.candidate_graph.nodes)
        edge_count = len(pair.candidate_graph.edges)
        node_slice = node_anchor_scores[node_offset : node_offset + node_count]
        edge_slice = edge_probabilities[edge_offset : edge_offset + edge_count]
        if node_slice.numel() != node_count or edge_slice.numel() != edge_count:
            raise MatcherInferenceError(
                f"evidence score cardinality mismatch for {pair.manifest.pair_id!r}"
            )
        records.append(
            MatcherPairPrediction(
                pair_id=pair.manifest.pair_id,
                pair_sha256=pair.pair_sha256,
                label=pair.manifest.label,
                query_graph_sha256=pair.manifest.query_graph_sha256,
                candidate_graph_sha256=pair.manifest.candidate_graph_sha256,
                logit=float(logits[index].detach().cpu()),
                probability=float(probabilities[index].detach().cpu()),
                matched=bool(matched[index].detach().cpu()),
                candidate_node_ids=tuple(node.id for node in pair.candidate_graph.nodes),
                node_scores=tuple(float(value) for value in node_slice.detach().cpu().tolist()),
                candidate_edge_ids=tuple(
                    canonical_edge_identifier(edge) for edge in pair.candidate_graph.edges
                ),
                candidate_observation_edge_ids=tuple(
                    pair_scoped_edge_observation_id(
                        pair.manifest.pair_id,
                        pair.pair_sha256,
                        canonical_edge_identifier(edge),
                    )
                    for edge in pair.candidate_graph.edges
                ),
                candidate_edges=_candidate_edge_payload(pair),
                edge_scores=tuple(float(value) for value in edge_slice.detach().cpu().tolist()),
            )
        )
        node_offset += node_count
        edge_offset += edge_count
    if node_offset != node_anchor_scores.numel() or edge_offset != edge_probabilities.numel():
        raise MatcherInferenceError("matcher emitted unassigned node or edge scores")
    return tuple(records)


def _default_resource_policy(device: torch.device) -> ResourcePolicy:
    if device.type == "cuda":
        cuda_device: Union[int, str] = 0 if device.index is None else device.index
        return ResourcePolicy(
            host="optional",
            gpu="optional",
            nvidia_smi="optional",
            cuda_device=cuda_device,
        )
    return ResourcePolicy(host="optional", gpu="disabled", nvidia_smi="disabled")


def predict_matcher_from_pairs(
    *,
    pair_jsonl_path: PathLike,
    split_manifest_path: PathLike,
    transe_checkpoint_path: PathLike,
    matcher_checkpoint_path: PathLike,
    matcher_training_manifest_path: Optional[PathLike] = None,
    partition: str = "test",
    batch_size: int = 20,
    device: str = "cpu",
    require_complete_checkpoint: bool = True,
    resource_policy: Optional[ResourcePolicy] = None,
    seed: Optional[int] = None,
) -> MatcherPredictionArtifact:
    """Run the real matcher over exactly one hash-bound split partition."""

    _positive_int(batch_size, "batch_size")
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
    selected_hashes = _partition_hashes(runtime.split, partition)
    if not selected_hashes:
        raise MatcherInferenceError(f"selected {partition} partition is empty")
    selected_pairs = tuple(runtime.dataset.by_hash[value] for value in selected_hashes)
    model_parameter = next(runtime.matcher.parameters())
    dtype = model_parameter.dtype
    if dtype not in {torch.float32, torch.float64}:
        raise MatcherInferenceError("matcher checkpoint uses an unsupported floating dtype")
    target = model_parameter.device
    tensorized = tuple(
        tensorize_graph_pair(
            pair,
            runtime.embedder,
            device=target,
            dtype=dtype,
        )
        for pair in selected_pairs
    )

    policy = resource_policy or _default_resource_policy(target)
    monitor = ResourceMonitor(policy)
    records = []
    if target.type == "cuda":
        torch.cuda.synchronize(target)
    started = monotonic_ns()
    with monitor, torch.no_grad():
        for start in range(0, len(selected_pairs), batch_size):
            pair_batch = selected_pairs[start : start + batch_size]
            tensor_batch = tensorized[start : start + batch_size]
            collated = collate_graph_pairs(
                tensor_batch, expected_pairs=len(tensor_batch)
            )
            output = runtime.matcher(collated.query, collated.provenance)
            records.extend(_records_from_forward(pair_batch, output))
        if target.type == "cuda":
            torch.cuda.synchronize(target)
    ended = monotonic_ns()
    measurement = MatcherInferenceMeasurement(started, ended, monitor.snapshot)
    configuration = asdict(runtime.matcher.config)  # type: ignore[arg-type]
    artifact = MatcherPredictionArtifact(
        partition=partition,
        partition_pair_sha256=selected_hashes,
        pair_dataset_manifest_sha256=runtime.dataset.manifest.manifest_sha256,
        pair_dataset_file_sha256=runtime.dataset.manifest.file_sha256,
        pair_split_manifest_sha256=runtime.split.manifest_sha256,
        pair_split_file_sha256=runtime.pair_split_file_sha256,
        transe_checkpoint_sha256=runtime.transe_checkpoint_sha256,
        matcher_checkpoint_sha256=runtime.training_binding.checkpoint_sha256,
        matcher_training_manifest_sha256=runtime.training_binding.manifest_sha256,
        matcher_training_manifest_file_sha256=(
            runtime.training_binding.manifest_file_sha256
        ),
        matcher_model_sha256=runtime.model_sha256,
        matcher_training_final_step=runtime.training_binding.final_step,
        matcher_training_complete=runtime.training_binding.complete,
        matching_configuration=configuration,
        matching_configuration_sha256=canonical_json_sha256(configuration),
        require_complete_checkpoint=require_complete_checkpoint,
        batch_size=batch_size,
        device=str(target),
        dtype=str(dtype),
        measurement=measurement,
        records=tuple(records),
        execution_seed=runtime.training_binding.training_seed,
        matcher_training_seed=runtime.training_binding.training_seed,
        seed_semantics="deterministic_inference_from_seeded_checkpoint",
    )
    return artifact


def load_matcher_predictions(path: PathLike) -> MatcherPredictionArtifact:
    payload = _read_strict_object(path, "matcher prediction artifact")
    try:
        return MatcherPredictionArtifact.from_dict(payload)
    except (TypeError, ValueError) as error:
        raise MatcherInferenceError(f"invalid matcher prediction artifact: {error}") from error


def write_matcher_predictions(
    artifact: MatcherPredictionArtifact, path: PathLike
) -> None:
    if not isinstance(artifact, MatcherPredictionArtifact):
        raise TypeError("artifact must be a MatcherPredictionArtifact")
    _atomic_write(path, artifact.to_dict())


@dataclass(frozen=True)
class MatcherPredictionPolicy:
    """Explicit evidence thresholds used only by the scenario adapter."""

    node_score_threshold: float
    edge_score_threshold: float
    emit_edge_ids: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "node_score_threshold",
            _probability(self.node_score_threshold, "node_score_threshold"),
        )
        object.__setattr__(
            self,
            "edge_score_threshold",
            _probability(self.edge_score_threshold, "edge_score_threshold"),
        )
        if not isinstance(self.emit_edge_ids, bool):
            raise TypeError("emit_edge_ids must be boolean")

    def _content_dict(self) -> Dict[str, object]:
        return {
            "edge_score_threshold": self.edge_score_threshold,
            "emit_edge_ids": self.emit_edge_ids,
            "format_version": _POLICY_VERSION,
            "node_score_threshold": self.node_score_threshold,
        }

    @property
    def policy_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["policy_sha256"] = self.policy_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MatcherPredictionPolicy":
        _exact_keys(
            payload,
            (
                "edge_score_threshold",
                "emit_edge_ids",
                "format_version",
                "node_score_threshold",
                "policy_sha256",
            ),
            "matcher prediction policy",
        )
        if payload["format_version"] != _POLICY_VERSION:
            raise ValueError("unsupported matcher prediction policy version")
        policy = cls(
            node_score_threshold=payload["node_score_threshold"],
            edge_score_threshold=payload["edge_score_threshold"],
            emit_edge_ids=payload["emit_edge_ids"],
        )
        if payload["policy_sha256"] != policy.policy_sha256:
            raise ValueError("matcher prediction policy_sha256 mismatch")
        return policy


def prediction_from_matcher(
    artifact: MatcherPredictionArtifact,
    ground_truth: GroundTruthArtifact,
    policy: MatcherPredictionPolicy,
) -> PredictionArtifact:
    """Convert measured matcher evidence into a domain-checked prediction."""

    if not isinstance(artifact, MatcherPredictionArtifact):
        raise TypeError("artifact must be a MatcherPredictionArtifact")
    if not isinstance(ground_truth, GroundTruthArtifact):
        raise TypeError("ground_truth must be a GroundTruthArtifact")
    if not isinstance(policy, MatcherPredictionPolicy):
        raise TypeError("policy must be a MatcherPredictionPolicy")
    labels = ground_truth.graph_pair_labels
    if labels is None:
        raise ValueError(
            "matcher conversion requires complete ground_truth.graph_pair_labels"
        )
    records_by_id = {record.pair_id: record for record in artifact.records}
    if set(records_by_id) != set(labels):
        raise ValueError(
            "matcher records must cover the graph-pair ground-truth domain exactly"
        )
    mismatched_labels = sorted(
        pair_id
        for pair_id, label in labels.items()
        if records_by_id[pair_id].label is not label
    )
    if mismatched_labels:
        raise ValueError(
            "matcher pair labels differ from ground truth for "
            + ", ".join(mismatched_labels)
        )
    matched_pair_ids = tuple(
        sorted(record.pair_id for record in artifact.records if record.matched)
    )
    nodes = set()
    edges = set()
    for record in artifact.records:
        if not record.matched:
            continue
        nodes.update(
            node_id
            for node_id, score in zip(record.candidate_node_ids, record.node_scores)
            if score >= policy.node_score_threshold
        )
        if policy.emit_edge_ids:
            edges.update(
                edge_id
                for edge_id, score in zip(
                    record.candidate_observation_edge_ids, record.edge_scores
                )
                if score >= policy.edge_score_threshold
            )
    outside_nodes = nodes - set(ground_truth.all_node_ids)
    if outside_nodes:
        raise ValueError(
            f"matcher reconstruction has out-of-domain nodes: {sorted(outside_nodes)}"
        )
    if ground_truth.edge_labels is None:
        if edges:
            raise ValueError(
                "matcher emitted edge IDs but ground truth declares no edge-label domain; "
                "set emit_edge_ids=False explicitly"
            )
    else:
        outside_edges = edges - set(ground_truth.edge_labels)
        if outside_edges:
            raise ValueError(
                f"matcher reconstruction has out-of-domain edges: {sorted(outside_edges)}"
            )
    prediction = PredictionArtifact(
        scenario_id=ground_truth.scenario_id,
        dataset_id=ground_truth.dataset_id,
        ground_truth_sha256=ground_truth.artifact_sha256,
        dataset_sha256=ground_truth.dataset_sha256,
        source_sha256=ground_truth.source_sha256,
        matched_pair_ids=matched_pair_ids,
        reconstructed_node_ids=tuple(sorted(nodes)),
        reconstructed_event_ids=tuple(sorted(edges)),
        hunt_manifest_sha256=artifact.artifact_sha256,
        checkpoint_sha256=artifact.matcher_checkpoint_sha256,
        config_sha256=canonical_json_sha256(
            {
                "matcher_prediction_artifact_sha256": artifact.artifact_sha256,
                "matching_configuration_sha256": artifact.matching_configuration_sha256,
                "partition": artifact.partition,
                "policy_sha256": policy.policy_sha256,
            }
        ),
    )
    evaluate_scenario(ground_truth, prediction)
    return prediction


def adapt_matcher_prediction(
    matcher_prediction_path: PathLike,
    ground_truth_path: PathLike,
    policy_path: PathLike,
) -> PredictionArtifact:
    """Path-based strict adapter for scenario evaluator entrypoints."""

    artifact = load_matcher_predictions(matcher_prediction_path)
    truth_payload = _read_strict_object(ground_truth_path, "ground-truth artifact")
    policy_payload = _read_strict_object(policy_path, "matcher prediction policy")
    try:
        truth = GroundTruthArtifact.from_dict(truth_payload)
        policy = MatcherPredictionPolicy.from_dict(policy_payload)
    except (TypeError, ValueError) as error:
        raise MatcherInferenceError(f"invalid scenario adapter input: {error}") from error
    return prediction_from_matcher(artifact, truth, policy)


def write_matcher_prediction_adapter(
    matcher_prediction_path: PathLike,
    ground_truth_path: PathLike,
    policy_path: PathLike,
    output_path: PathLike,
) -> PredictionArtifact:
    prediction = adapt_matcher_prediction(
        matcher_prediction_path, ground_truth_path, policy_path
    )
    _atomic_write(output_path, prediction.to_dict())
    return prediction


__all__ = [
    "BoundMatcherRuntime",
    "MatcherInferenceError",
    "MatcherInferenceMeasurement",
    "MatcherPairPrediction",
    "MatcherCheckpointSeedBinding",
    "MatcherPredictionArtifact",
    "MatcherPredictionPolicy",
    "MatcherTrainingBinding",
    "adapt_matcher_prediction",
    "load_bound_matcher_runtime",
    "load_matcher_predictions",
    "predict_matcher_from_pairs",
    "prediction_from_matcher",
    "verify_matcher_checkpoint_seed",
    "verify_matcher_training_manifest",
    "write_matcher_prediction_adapter",
    "write_matcher_predictions",
]
