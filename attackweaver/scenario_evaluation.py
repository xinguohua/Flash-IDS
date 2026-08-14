"""Strict bindings from scenario ground truth to measured paper metrics.

The module never infers labels or pads a reported result.  Every prediction is
bound to the exact scenario, dataset, source files, hunt manifest, checkpoint,
and configuration that produced it.  Domain validation occurs before any
confusion count is computed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
from types import MappingProxyType
from typing import Any, ClassVar, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from .experiments import (
    FiveRunPlan,
    FiveRunSummary,
    RunRecord,
    aggregate_five_runs,
)
from .hunt import HuntResult


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    if value != value.strip():
        raise ValueError(f"{name} cannot contain leading or trailing whitespace")
    return value


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256 digest")
    return value


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _require_finite(name: str, value: object, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")
    return result


def _exact_keys(payload: Mapping[str, Any], expected: Sequence[str], name: str) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    actual = set(payload)
    required = set(expected)
    if actual != required:
        raise ValueError(
            f"invalid {name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


def _normalize_ids(
    name: str, values: Iterable[str], *, allow_empty: bool = True
) -> Tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of identifiers")
    normalized = tuple(_require_text(f"{name} item", value) for value in values)
    if not allow_empty and not normalized:
        raise ValueError(f"{name} cannot be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must contain unique identifiers")
    return tuple(sorted(normalized))


def _normalize_hashes(name: str, values: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError(f"{name} must be a non-empty mapping")
    result: Dict[str, str] = {}
    for raw_key, raw_digest in values.items():
        key = _require_text(f"{name} key", raw_key)
        if key in result:
            raise ValueError(f"{name} contains duplicate keys")
        result[key] = _require_sha256(f"{name}[{key!r}]", raw_digest)
    return MappingProxyType(dict(sorted(result.items())))


def _normalize_labels(
    name: str, values: Optional[Mapping[str, bool]]
) -> Optional[Mapping[str, bool]]:
    if values is None:
        return None
    if not isinstance(values, Mapping) or not values:
        raise ValueError(f"{name} must be a non-empty mapping or None")
    result: Dict[str, bool] = {}
    for raw_key, raw_label in values.items():
        key = _require_text(f"{name} key", raw_key)
        if not isinstance(raw_label, bool):
            raise ValueError(f"{name}[{key!r}] must be boolean")
        if key in result:
            raise ValueError(f"{name} contains duplicate keys")
        result[key] = raw_label
    return MappingProxyType(dict(sorted(result.items())))


def _strict_json_loads(payload: str) -> Any:
    def reject_duplicates(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(payload, object_pairs_hook=reject_duplicates)


def _require_json_array(name: str, value: object) -> Tuple[Any, ...]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a JSON array")
    return tuple(value)


@dataclass(frozen=True)
class ConfusionCounts:
    """One exact binary confusion matrix."""

    tp: int
    tn: int
    fp: int
    fn: int

    def __post_init__(self) -> None:
        for name in ("tp", "tn", "fp", "fn"):
            _require_int(name, getattr(self, name))
        if self.total == 0:
            raise ValueError("confusion counts cannot be empty")

    @property
    def total(self) -> int:
        return self.tp + self.tn + self.fp + self.fn

    def to_dict(self) -> Dict[str, int]:
        return {"fn": self.fn, "fp": self.fp, "tn": self.tn, "tp": self.tp}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ConfusionCounts":
        _exact_keys(payload, ("fn", "fp", "tn", "tp"), "confusion counts")
        return cls(
            tp=_require_int("tp", payload["tp"]),
            tn=_require_int("tn", payload["tn"]),
            fp=_require_int("fp", payload["fp"]),
            fn=_require_int("fn", payload["fn"]),
        )

    @classmethod
    def sum(cls, rows: Sequence["ConfusionCounts"]) -> "ConfusionCounts":
        if not rows:
            raise ValueError("at least one confusion matrix is required")
        return cls(
            tp=sum(row.tp for row in rows),
            tn=sum(row.tn for row in rows),
            fp=sum(row.fp for row in rows),
            fn=sum(row.fn for row in rows),
        )


def _confusion(
    universe: Iterable[str], positives: Iterable[str], predictions: Iterable[str]
) -> ConfusionCounts:
    domain = set(universe)
    truth = set(positives)
    predicted = set(predictions)
    if not truth.issubset(domain):
        raise ValueError("ground-truth positives fall outside their declared domain")
    outside = predicted - domain
    if outside:
        raise ValueError(f"prediction contains out-of-domain IDs: {sorted(outside)}")
    return ConfusionCounts(
        tp=len(predicted & truth),
        tn=len(domain - truth - predicted),
        fp=len(predicted - truth),
        fn=len(truth - predicted),
    )


def _binary_rates(prefix: str, counts: ConfusionCounts) -> Dict[str, float]:
    if counts.tp + counts.fn == 0:
        raise ValueError(f"{prefix} recall requires at least one positive label")
    if counts.fp + counts.tn == 0:
        raise ValueError(f"{prefix} FPR requires at least one negative label")
    precision_denominator = counts.tp + counts.fp
    precision = (
        counts.tp / precision_denominator if precision_denominator > 0 else 0.0
    )
    recall = counts.tp / (counts.tp + counts.fn)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        f"{prefix}.accuracy": (counts.tp + counts.tn) / counts.total,
        f"{prefix}.f1": f1,
        f"{prefix}.false_positive_rate": counts.fp / (counts.fp + counts.tn),
        f"{prefix}.precision": precision,
        f"{prefix}.recall": recall,
    }


def _node_rates(counts: ConfusionCounts) -> Dict[str, float]:
    if counts.tp + counts.fn == 0:
        raise ValueError("node coverage requires at least one attack node")
    if counts.fp + counts.tn == 0:
        raise ValueError("node FPR requires at least one benign node")
    selected = counts.tp + counts.fp
    return {
        "node.coverage": counts.tp / (counts.tp + counts.fn),
        "node.false_positive_rate": counts.fp / (counts.fp + counts.tn),
        "node.precision": counts.tp / selected if selected > 0 else 0.0,
        "node.workload_reduction": 1.0 - selected / counts.total,
    }


@dataclass(frozen=True)
class GroundTruthArtifact:
    """Complete evaluation domain and labels for one attack scenario."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-ground-truth-v1"

    scenario_id: str
    dataset_id: str
    scenario_sha256: str
    dataset_sha256: str
    source_sha256: Mapping[str, str]
    all_node_ids: Tuple[str, ...]
    attack_node_ids: Tuple[str, ...]
    graph_pair_labels: Optional[Mapping[str, bool]] = None
    edge_labels: Optional[Mapping[str, bool]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenario_id", _require_text("scenario_id", self.scenario_id))
        object.__setattr__(self, "dataset_id", _require_text("dataset_id", self.dataset_id))
        object.__setattr__(
            self, "scenario_sha256", _require_sha256("scenario_sha256", self.scenario_sha256)
        )
        object.__setattr__(
            self, "dataset_sha256", _require_sha256("dataset_sha256", self.dataset_sha256)
        )
        sources = _normalize_hashes("source_sha256", self.source_sha256)
        if self.scenario_sha256 not in sources.values():
            raise ValueError("source_sha256 must include the scenario source hash")
        if self.dataset_sha256 not in sources.values():
            raise ValueError("source_sha256 must include the dataset source hash")
        object.__setattr__(self, "source_sha256", sources)
        all_nodes = _normalize_ids("all_node_ids", self.all_node_ids, allow_empty=False)
        attack_nodes = _normalize_ids(
            "attack_node_ids", self.attack_node_ids, allow_empty=True
        )
        if not set(attack_nodes).issubset(all_nodes):
            raise ValueError("attack_node_ids must be a subset of all_node_ids")
        if set(attack_nodes) == set(all_nodes):
            raise ValueError("all_node_ids must include at least one benign node")
        object.__setattr__(self, "all_node_ids", all_nodes)
        object.__setattr__(self, "attack_node_ids", attack_nodes)
        graph_labels = _normalize_labels("graph_pair_labels", self.graph_pair_labels)
        if graph_labels is not None and set(graph_labels.values()) != {False, True}:
            raise ValueError(
                "graph_pair_labels must include positive and negative examples"
            )
        object.__setattr__(self, "graph_pair_labels", graph_labels)
        object.__setattr__(
            self, "edge_labels", _normalize_labels("edge_labels", self.edge_labels)
        )
        if not attack_nodes:
            if graph_labels is not None:
                raise ValueError(
                    "attack-free ground truth cannot declare graph-pair labels"
                )
            normalized_edges = self.edge_labels
            if normalized_edges is None or not normalized_edges or any(
                normalized_edges.values()
            ):
                raise ValueError(
                    "attack-free ground truth requires a non-empty all-benign "
                    "event-label domain"
                )

    def _content_dict(self) -> Dict[str, object]:
        return {
            "all_node_ids": list(self.all_node_ids),
            "attack_node_ids": list(self.attack_node_ids),
            "dataset_id": self.dataset_id,
            "dataset_sha256": self.dataset_sha256,
            "edge_labels": dict(self.edge_labels) if self.edge_labels is not None else None,
            "format_version": self.FORMAT_VERSION,
            "graph_pair_labels": dict(self.graph_pair_labels)
            if self.graph_pair_labels is not None
            else None,
            "scenario_id": self.scenario_id,
            "scenario_sha256": self.scenario_sha256,
            "source_sha256": dict(self.source_sha256),
        }

    @property
    def artifact_sha256(self) -> str:
        return _canonical_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    def to_json(self) -> str:
        return _canonical_json_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GroundTruthArtifact":
        expected = (
            "all_node_ids",
            "artifact_sha256",
            "attack_node_ids",
            "dataset_id",
            "dataset_sha256",
            "edge_labels",
            "format_version",
            "graph_pair_labels",
            "scenario_id",
            "scenario_sha256",
            "source_sha256",
        )
        _exact_keys(payload, expected, "ground-truth artifact")
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported ground-truth format_version")
        artifact = cls(
            scenario_id=payload["scenario_id"],
            dataset_id=payload["dataset_id"],
            scenario_sha256=payload["scenario_sha256"],
            dataset_sha256=payload["dataset_sha256"],
            source_sha256=payload["source_sha256"],
            all_node_ids=_require_json_array("all_node_ids", payload["all_node_ids"]),
            attack_node_ids=_require_json_array(
                "attack_node_ids", payload["attack_node_ids"]
            ),
            graph_pair_labels=payload["graph_pair_labels"],
            edge_labels=payload["edge_labels"],
        )
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("ground-truth artifact_sha256 mismatch")
        return artifact

    @classmethod
    def from_json(cls, payload: str) -> "GroundTruthArtifact":
        decoded = _strict_json_loads(payload)
        if not isinstance(decoded, Mapping):
            raise TypeError("ground-truth JSON must contain an object")
        return cls.from_dict(decoded)


@dataclass(frozen=True)
class PredictionArtifact:
    """Domain-bound output IDs from one complete hunt execution."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-prediction-v1"

    scenario_id: str
    dataset_id: str
    ground_truth_sha256: str
    dataset_sha256: str
    source_sha256: Mapping[str, str]
    matched_pair_ids: Tuple[str, ...]
    reconstructed_node_ids: Tuple[str, ...]
    reconstructed_event_ids: Tuple[str, ...]
    hunt_manifest_sha256: str
    checkpoint_sha256: str
    config_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenario_id", _require_text("scenario_id", self.scenario_id))
        object.__setattr__(self, "dataset_id", _require_text("dataset_id", self.dataset_id))
        for name in (
            "ground_truth_sha256",
            "dataset_sha256",
            "hunt_manifest_sha256",
            "checkpoint_sha256",
            "config_sha256",
        ):
            object.__setattr__(self, name, _require_sha256(name, getattr(self, name)))
        object.__setattr__(
            self, "source_sha256", _normalize_hashes("source_sha256", self.source_sha256)
        )
        for name in (
            "matched_pair_ids",
            "reconstructed_node_ids",
            "reconstructed_event_ids",
        ):
            object.__setattr__(self, name, _normalize_ids(name, getattr(self, name)))

    def _content_dict(self) -> Dict[str, object]:
        return {
            "checkpoint_sha256": self.checkpoint_sha256,
            "config_sha256": self.config_sha256,
            "dataset_id": self.dataset_id,
            "dataset_sha256": self.dataset_sha256,
            "format_version": self.FORMAT_VERSION,
            "ground_truth_sha256": self.ground_truth_sha256,
            "hunt_manifest_sha256": self.hunt_manifest_sha256,
            "matched_pair_ids": list(self.matched_pair_ids),
            "reconstructed_event_ids": list(self.reconstructed_event_ids),
            "reconstructed_node_ids": list(self.reconstructed_node_ids),
            "scenario_id": self.scenario_id,
            "source_sha256": dict(self.source_sha256),
        }

    @property
    def artifact_sha256(self) -> str:
        return _canonical_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    def to_json(self) -> str:
        return _canonical_json_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PredictionArtifact":
        expected = (
            "artifact_sha256",
            "checkpoint_sha256",
            "config_sha256",
            "dataset_id",
            "dataset_sha256",
            "format_version",
            "ground_truth_sha256",
            "hunt_manifest_sha256",
            "matched_pair_ids",
            "reconstructed_event_ids",
            "reconstructed_node_ids",
            "scenario_id",
            "source_sha256",
        )
        _exact_keys(payload, expected, "prediction artifact")
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported prediction format_version")
        artifact = cls(
            scenario_id=payload["scenario_id"],
            dataset_id=payload["dataset_id"],
            ground_truth_sha256=payload["ground_truth_sha256"],
            dataset_sha256=payload["dataset_sha256"],
            source_sha256=payload["source_sha256"],
            matched_pair_ids=_require_json_array(
                "matched_pair_ids", payload["matched_pair_ids"]
            ),
            reconstructed_node_ids=_require_json_array(
                "reconstructed_node_ids", payload["reconstructed_node_ids"]
            ),
            reconstructed_event_ids=_require_json_array(
                "reconstructed_event_ids", payload["reconstructed_event_ids"]
            ),
            hunt_manifest_sha256=payload["hunt_manifest_sha256"],
            checkpoint_sha256=payload["checkpoint_sha256"],
            config_sha256=payload["config_sha256"],
        )
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("prediction artifact_sha256 mismatch")
        return artifact

    @classmethod
    def from_json(cls, payload: str) -> "PredictionArtifact":
        decoded = _strict_json_loads(payload)
        if not isinstance(decoded, Mapping):
            raise TypeError("prediction JSON must contain an object")
        return cls.from_dict(decoded)


@dataclass(frozen=True)
class ScenarioEvaluationManifest:
    """Exact scenario confusion counts, rates, and provenance identities."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-scenario-evaluation-v1"

    scenario_id: str
    dataset_id: str
    ground_truth_sha256: str
    prediction_sha256: str
    hunt_manifest_sha256: str
    checkpoint_sha256: str
    config_sha256: str
    graph_confusion: Optional[ConfusionCounts]
    node_confusion: ConfusionCounts
    edge_confusion: Optional[ConfusionCounts]
    metrics: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenario_id", _require_text("scenario_id", self.scenario_id))
        object.__setattr__(self, "dataset_id", _require_text("dataset_id", self.dataset_id))
        for name in (
            "ground_truth_sha256",
            "prediction_sha256",
            "hunt_manifest_sha256",
            "checkpoint_sha256",
            "config_sha256",
        ):
            object.__setattr__(self, name, _require_sha256(name, getattr(self, name)))
        if self.graph_confusion is not None and not isinstance(
            self.graph_confusion, ConfusionCounts
        ):
            raise TypeError("graph_confusion must be ConfusionCounts or None")
        if not isinstance(self.node_confusion, ConfusionCounts):
            raise TypeError("node_confusion must be ConfusionCounts")
        if self.edge_confusion is not None and not isinstance(
            self.edge_confusion, ConfusionCounts
        ):
            raise TypeError("edge_confusion must be ConfusionCounts or None")
        expected: Dict[str, float] = _node_rates(self.node_confusion)
        if self.graph_confusion is not None:
            expected.update(_binary_rates("graph", self.graph_confusion))
        if not isinstance(self.metrics, Mapping):
            raise TypeError("metrics must be a mapping")
        if set(self.metrics) != set(expected):
            raise ValueError("metrics do not match the confusion-matrix metric schema")
        normalized: Dict[str, float] = {}
        for name, value in self.metrics.items():
            number = _require_finite(f"metrics[{name!r}]", value)
            if not math.isclose(number, expected[name], rel_tol=0.0, abs_tol=1e-15):
                raise ValueError(f"metric {name!r} does not match its confusion counts")
            normalized[name] = number
        object.__setattr__(self, "metrics", MappingProxyType(dict(sorted(normalized.items()))))

    def _content_dict(self) -> Dict[str, object]:
        return {
            "checkpoint_sha256": self.checkpoint_sha256,
            "config_sha256": self.config_sha256,
            "dataset_id": self.dataset_id,
            "edge_confusion": self.edge_confusion.to_dict()
            if self.edge_confusion is not None
            else None,
            "format_version": self.FORMAT_VERSION,
            "graph_confusion": self.graph_confusion.to_dict()
            if self.graph_confusion is not None
            else None,
            "ground_truth_sha256": self.ground_truth_sha256,
            "hunt_manifest_sha256": self.hunt_manifest_sha256,
            "metrics": dict(self.metrics),
            "node_confusion": self.node_confusion.to_dict(),
            "prediction_sha256": self.prediction_sha256,
            "scenario_id": self.scenario_id,
        }

    @property
    def manifest_sha256(self) -> str:
        return _canonical_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload

    def to_json(self) -> str:
        return _canonical_json_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ScenarioEvaluationManifest":
        expected = (
            "checkpoint_sha256",
            "config_sha256",
            "dataset_id",
            "edge_confusion",
            "format_version",
            "graph_confusion",
            "ground_truth_sha256",
            "hunt_manifest_sha256",
            "manifest_sha256",
            "metrics",
            "node_confusion",
            "prediction_sha256",
            "scenario_id",
        )
        _exact_keys(payload, expected, "scenario evaluation manifest")
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported scenario-evaluation format_version")
        graph = payload["graph_confusion"]
        edge = payload["edge_confusion"]
        manifest = cls(
            scenario_id=payload["scenario_id"],
            dataset_id=payload["dataset_id"],
            ground_truth_sha256=payload["ground_truth_sha256"],
            prediction_sha256=payload["prediction_sha256"],
            hunt_manifest_sha256=payload["hunt_manifest_sha256"],
            checkpoint_sha256=payload["checkpoint_sha256"],
            config_sha256=payload["config_sha256"],
            graph_confusion=ConfusionCounts.from_dict(graph)
            if graph is not None
            else None,
            node_confusion=ConfusionCounts.from_dict(payload["node_confusion"]),
            edge_confusion=ConfusionCounts.from_dict(edge) if edge is not None else None,
            metrics=payload["metrics"],
        )
        if payload["manifest_sha256"] != manifest.manifest_sha256:
            raise ValueError("scenario evaluation manifest_sha256 mismatch")
        return manifest

    @classmethod
    def from_json(cls, payload: str) -> "ScenarioEvaluationManifest":
        decoded = _strict_json_loads(payload)
        if not isinstance(decoded, Mapping):
            raise TypeError("scenario-evaluation JSON must contain an object")
        return cls.from_dict(decoded)


def evaluate_scenario(
    ground_truth: GroundTruthArtifact, prediction: PredictionArtifact
) -> ScenarioEvaluationManifest:
    """Validate one prediction against its source domain, then score it."""

    if not isinstance(ground_truth, GroundTruthArtifact):
        raise TypeError("ground_truth must be a GroundTruthArtifact")
    if not isinstance(prediction, PredictionArtifact):
        raise TypeError("prediction must be a PredictionArtifact")
    if prediction.scenario_id != ground_truth.scenario_id:
        raise ValueError("prediction scenario_id does not match ground truth")
    if prediction.dataset_id != ground_truth.dataset_id:
        raise ValueError("prediction dataset_id does not match ground truth")
    if prediction.ground_truth_sha256 != ground_truth.artifact_sha256:
        raise ValueError("prediction is bound to a different ground-truth artifact")
    if prediction.dataset_sha256 != ground_truth.dataset_sha256:
        raise ValueError("prediction dataset hash does not match ground truth")
    if dict(prediction.source_sha256) != dict(ground_truth.source_sha256):
        raise ValueError("prediction source hashes do not match ground truth")

    node_confusion = _confusion(
        ground_truth.all_node_ids,
        ground_truth.attack_node_ids,
        prediction.reconstructed_node_ids,
    )

    graph_confusion: Optional[ConfusionCounts] = None
    if ground_truth.graph_pair_labels is None:
        if prediction.matched_pair_ids:
            raise ValueError(
                "matched pair IDs require a declared graph-pair label domain"
            )
    else:
        graph_confusion = _confusion(
            ground_truth.graph_pair_labels,
            (
                pair_id
                for pair_id, label in ground_truth.graph_pair_labels.items()
                if label
            ),
            prediction.matched_pair_ids,
        )

    edge_confusion: Optional[ConfusionCounts] = None
    if ground_truth.edge_labels is None:
        if prediction.reconstructed_event_ids:
            raise ValueError(
                "reconstructed event IDs require a declared edge-label domain"
            )
    else:
        edge_confusion = _confusion(
            ground_truth.edge_labels,
            (
                event_id
                for event_id, label in ground_truth.edge_labels.items()
                if label
            ),
            prediction.reconstructed_event_ids,
        )

    metrics = _node_rates(node_confusion)
    if graph_confusion is not None:
        metrics.update(_binary_rates("graph", graph_confusion))
    return ScenarioEvaluationManifest(
        scenario_id=ground_truth.scenario_id,
        dataset_id=ground_truth.dataset_id,
        ground_truth_sha256=ground_truth.artifact_sha256,
        prediction_sha256=prediction.artifact_sha256,
        hunt_manifest_sha256=prediction.hunt_manifest_sha256,
        checkpoint_sha256=prediction.checkpoint_sha256,
        config_sha256=prediction.config_sha256,
        graph_confusion=graph_confusion,
        node_confusion=node_confusion,
        edge_confusion=edge_confusion,
        metrics=metrics,
    )


def prediction_from_hunt(
    result: HuntResult,
    ground_truth: GroundTruthArtifact,
    *,
    checkpoint_sha256: str,
    community_pair_map: object,
    graph_pairs_path: Path,
    pair_split_path: Path,
) -> PredictionArtifact:
    """Build a prediction from a hunt and its graph/hash-bound pair artifact."""

    if not isinstance(result, HuntResult):
        raise TypeError("result must be a HuntResult")
    if not isinstance(ground_truth, GroundTruthArtifact):
        raise TypeError("ground_truth must be a GroundTruthArtifact")
    checkpoint = _require_sha256("checkpoint_sha256", checkpoint_sha256)
    hunt_assets = dict(result.manifest.asset_sha256)
    if checkpoint not in hunt_assets.values():
        raise ValueError("checkpoint_sha256 is not bound by the hunt manifest")
    for name, digest in ground_truth.source_sha256.items():
        if hunt_assets.get(name) != digest:
            raise ValueError(
                f"hunt manifest source hash {name!r} does not match ground truth"
            )

    # Local import avoids a module cycle: the producer artifact itself binds a
    # GroundTruthArtifact and HuntResult.
    from .community_pair_map import (
        CommunityPairMapArtifact,
        validate_community_pair_map_for_hunt,
    )

    if not isinstance(community_pair_map, CommunityPairMapArtifact):
        raise TypeError(
            "community_pair_map must be a typed CommunityPairMapArtifact"
        )
    mapping = validate_community_pair_map_for_hunt(
        community_pair_map,
        result,
        ground_truth,
        graph_pairs_path=graph_pairs_path,
        pair_split_path=pair_split_path,
    )
    matched_pair_ids = []
    for community_id in result.matched_community_ids:
        if community_id not in mapping:
            raise ValueError(
                f"matched community {community_id} has no graph-pair ID binding"
            )
        matched_pair_ids.append(_require_text("graph-pair ID", mapping[community_id]))

    reconstructed_nodes = set()
    if result.reasoning is not None:
        for path in result.reasoning.paths:
            reconstructed_nodes.update(path.entity_ids)
    manifest_payload = result.manifest.as_dict()
    simplification = manifest_payload["simplification"]
    if not isinstance(simplification, Mapping):
        raise TypeError("hunt simplification manifest must be a mapping")
    simplification_enabled = simplification.get("enabled", False)
    if not isinstance(simplification_enabled, bool):
        raise ValueError("hunt simplification enabled flag must be boolean")
    simplification_config = {
        "enabled": simplification_enabled,
        "config": simplification.get("config"),
    }
    config_payload = {
        "embedding": manifest_payload["embedding_config"],
        "matching": manifest_payload["matching_config"],
        "partition": manifest_payload["partition_config"],
        "reasoning": manifest_payload["reasoning_config"],
        # The simplification manifest contains graph-specific merge results;
        # only its policy belongs to the cross-scenario configuration hash.
        "simplification": simplification_config,
    }
    prediction = PredictionArtifact(
        scenario_id=ground_truth.scenario_id,
        dataset_id=ground_truth.dataset_id,
        ground_truth_sha256=ground_truth.artifact_sha256,
        dataset_sha256=ground_truth.dataset_sha256,
        source_sha256=ground_truth.source_sha256,
        matched_pair_ids=tuple(matched_pair_ids),
        reconstructed_node_ids=tuple(reconstructed_nodes),
        reconstructed_event_ids=result.attack_event_ids,
        hunt_manifest_sha256=_canonical_sha256(manifest_payload),
        checkpoint_sha256=checkpoint,
        config_sha256=_canonical_sha256(config_payload),
    )
    # Fail before persistence if the hunt emitted any identifier outside the
    # scenario's declared evaluation domain.
    evaluate_scenario(ground_truth, prediction)
    return prediction


@dataclass(frozen=True)
class ScenarioMacroAverage:
    """Macro average across exactly the manuscript's 26 scenarios."""

    scenario_ids: Tuple[str, ...]
    scenario_manifest_sha256: Mapping[str, str]
    metrics: Mapping[str, float]

    def __post_init__(self) -> None:
        scenario_ids = _normalize_ids("scenario_ids", self.scenario_ids, allow_empty=False)
        if len(scenario_ids) != 26:
            raise ValueError("the paper-aligned macro average requires exactly 26 scenarios")
        object.__setattr__(self, "scenario_ids", scenario_ids)
        hashes = _normalize_hashes(
            "scenario_manifest_sha256", self.scenario_manifest_sha256
        )
        if set(hashes) != set(scenario_ids):
            raise ValueError("scenario manifest hashes must cover all 26 scenarios")
        object.__setattr__(self, "scenario_manifest_sha256", hashes)
        normalized: Dict[str, float] = {}
        for name, value in self.metrics.items():
            normalized[_require_text("metric name", name)] = _require_finite(
                f"metrics[{name!r}]", value
            )
        if not normalized:
            raise ValueError("macro metrics cannot be empty")
        object.__setattr__(self, "metrics", MappingProxyType(dict(sorted(normalized.items()))))

    @property
    def summary_sha256(self) -> str:
        return _canonical_sha256(self._content_dict())

    def _content_dict(self) -> Dict[str, object]:
        return {
            "metrics": dict(self.metrics),
            "scenario_count": 26,
            "scenario_ids": list(self.scenario_ids),
            "scenario_manifest_sha256": dict(self.scenario_manifest_sha256),
            "standard": "arithmetic macro mean",
        }

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["summary_sha256"] = self.summary_sha256
        return payload


def aggregate_26_scenarios(
    manifests: Sequence[ScenarioEvaluationManifest],
) -> ScenarioMacroAverage:
    """Compute an unweighted macro mean over exactly 26 unique scenarios."""

    if len(manifests) != 26:
        raise ValueError("exactly 26 scenario evaluation manifests are required")
    if not all(isinstance(row, ScenarioEvaluationManifest) for row in manifests):
        raise TypeError("manifests must contain ScenarioEvaluationManifest values")
    by_id = {row.scenario_id: row for row in manifests}
    if len(by_id) != 26:
        raise ValueError("the 26 scenario IDs must be unique")
    keys = set(manifests[0].metrics)
    if any(set(row.metrics) != keys for row in manifests[1:]):
        raise ValueError("all scenarios must expose the same metric set")
    metrics = {
        name: mean(float(row.metrics[name]) for row in manifests)
        for name in sorted(keys)
    }
    return ScenarioMacroAverage(
        scenario_ids=tuple(by_id),
        scenario_manifest_sha256={
            scenario_id: row.manifest_sha256 for scenario_id, row in by_id.items()
        },
        metrics=metrics,
    )


def export_scenario_jsonl(
    manifests: Sequence[ScenarioEvaluationManifest], path: Union[str, Path]
) -> ScenarioMacroAverage:
    """Write 26 verified scenario manifests as canonical, ordered JSONL."""

    summary = aggregate_26_scenarios(manifests)
    by_id = {row.scenario_id: row for row in manifests}
    content = b"".join(
        _canonical_json_bytes(by_id[scenario_id].to_dict()) + b"\n"
        for scenario_id in summary.scenario_ids
    )
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content)
    return summary


def load_scenario_jsonl(
    path: Union[str, Path]
) -> Tuple[Tuple[ScenarioEvaluationManifest, ...], ScenarioMacroAverage]:
    """Load, verify, and aggregate one complete 26-scenario JSONL file."""

    manifests, summary, _ = load_scenario_jsonl_bound(path)
    return manifests, summary


def load_scenario_jsonl_bound(
    path: Union[str, Path]
) -> Tuple[Tuple[ScenarioEvaluationManifest, ...], ScenarioMacroAverage, str]:
    """Load one stable JSONL snapshot and return its exact file SHA-256."""

    source = Path(path).expanduser()
    if source.is_symlink() or not source.is_file():
        raise ValueError("scenario evaluation JSONL must be a regular file")
    source = source.resolve()
    before = source.stat()
    content = source.read_bytes()
    after = source.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("scenario evaluation JSONL changed while it was read")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("scenario evaluation JSONL must be UTF-8") from error
    rows = []
    for line_number, raw_line in enumerate(
        text.splitlines(), start=1
    ):
        if not raw_line.strip():
            raise ValueError(f"blank JSONL record at line {line_number}")
        try:
            payload = _strict_json_loads(raw_line)
            rows.append(ScenarioEvaluationManifest.from_dict(payload))
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(
                f"invalid scenario evaluation at line {line_number}: {error}"
            ) from error
    manifests = tuple(rows)
    return (
        manifests,
        aggregate_26_scenarios(manifests),
        hashlib.sha256(content).hexdigest(),
    )


@dataclass(frozen=True)
class MeasuredRunRecord:
    """Measured system/resource/LLM data bound to 26 scored scenarios."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-measured-run-v3"
    REQUIRED_MEASUREMENT_SOURCES: ClassVar[frozenset[str]] = frozenset(
        {
            "evaluation_file",
            "execution_evidence_file",
            "execution_record_file",
            "execution_spec",
            "execution_trace_file",
            "observation_domain_file",
            "producer_manifest",
            "producer_manifest_file",
        }
    )

    run_id: str
    seed: int
    scenarios: Tuple[ScenarioEvaluationManifest, ...]
    measurement_source_sha256: Mapping[str, str]
    stage_seconds: Mapping[str, float]
    host_peak_rss_bytes: Optional[int]
    gpu_peak_allocated_bytes: Optional[int]
    gpu_peak_reserved_bytes: Optional[int]
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    perturbation_manifest_sha256: Optional[str] = None
    gpu_peak_nvidia_smi_bytes: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _require_text("run_id", self.run_id))
        _require_int("seed", self.seed)
        scenarios = tuple(sorted(self.scenarios, key=lambda row: row.scenario_id))
        aggregate_26_scenarios(scenarios)
        if any(row.graph_confusion is None for row in scenarios):
            raise ValueError(
                "a measured run requires graph-pair labels for all 26 scenarios"
            )
        config_hashes = {row.config_sha256 for row in scenarios}
        checkpoint_hashes = {row.checkpoint_sha256 for row in scenarios}
        if len(config_hashes) != 1:
            raise ValueError("all 26 scenarios in one run must use one configuration")
        if len(checkpoint_hashes) != 1:
            raise ValueError("all 26 scenarios in one run must use one checkpoint")
        object.__setattr__(self, "scenarios", scenarios)
        sources = _normalize_hashes(
            "measurement_source_sha256", self.measurement_source_sha256
        )
        if set(sources) != self.REQUIRED_MEASUREMENT_SOURCES:
            raise ValueError(
                "measurement_source_sha256 must bind evaluation, producer, "
                "domain, execution-record, trace, and specification hashes"
            )
        object.__setattr__(self, "measurement_source_sha256", sources)
        if not isinstance(self.stage_seconds, Mapping) or not self.stage_seconds:
            raise ValueError("stage_seconds must be a non-empty mapping")
        stages: Dict[str, float] = {}
        for name, duration in self.stage_seconds.items():
            stages[_require_text("stage name", name)] = _require_finite(
                f"stage_seconds[{name!r}]", duration
            )
        object.__setattr__(self, "stage_seconds", MappingProxyType(dict(sorted(stages.items()))))
        for name in (
            "host_peak_rss_bytes",
            "gpu_peak_allocated_bytes",
            "gpu_peak_reserved_bytes",
            "gpu_peak_nvidia_smi_bytes",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_int(name, value)
        for name in ("llm_calls", "prompt_tokens", "completion_tokens"):
            _require_int(name, getattr(self, name))
        _require_finite("estimated_cost_usd", self.estimated_cost_usd)
        if self.perturbation_manifest_sha256 is not None:
            object.__setattr__(
                self,
                "perturbation_manifest_sha256",
                _require_sha256(
                    "perturbation_manifest_sha256",
                    self.perturbation_manifest_sha256,
                ),
            )

    def _content_dict(self) -> Dict[str, object]:
        return {
            "format_version": self.FORMAT_VERSION,
            "llm_usage": {
                "calls": self.llm_calls,
                "completion_tokens": self.completion_tokens,
                "estimated_cost_usd": self.estimated_cost_usd,
                "prompt_tokens": self.prompt_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
            },
            "measurement_source_sha256": dict(self.measurement_source_sha256),
            "perturbation_manifest_sha256": self.perturbation_manifest_sha256,
            "resources": {
                "gpu_peak_allocated_bytes": self.gpu_peak_allocated_bytes,
                "gpu_peak_nvidia_smi_bytes": self.gpu_peak_nvidia_smi_bytes,
                "gpu_peak_reserved_bytes": self.gpu_peak_reserved_bytes,
                "host_peak_rss_bytes": self.host_peak_rss_bytes,
            },
            "run_id": self.run_id,
            "scenario_manifests": [row.to_dict() for row in self.scenarios],
            "seed": self.seed,
            "stage_seconds": dict(self.stage_seconds),
        }

    @property
    def artifact_sha256(self) -> str:
        return _canonical_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        payload["run_record"] = self.to_run_record().to_dict()
        return payload

    def to_json(self) -> str:
        return _canonical_json_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "MeasuredRunRecord":
        _exact_keys(
            payload,
            (
                "artifact_sha256",
                "format_version",
                "llm_usage",
                "measurement_source_sha256",
                "perturbation_manifest_sha256",
                "resources",
                "run_id",
                "run_record",
                "scenario_manifests",
                "seed",
                "stage_seconds",
            ),
            "measured run record",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported measured-run format_version")
        resources = payload["resources"]
        usage = payload["llm_usage"]
        _exact_keys(
            resources,
            (
                "gpu_peak_allocated_bytes",
                "gpu_peak_nvidia_smi_bytes",
                "gpu_peak_reserved_bytes",
                "host_peak_rss_bytes",
            ),
            "measured-run resources",
        )
        _exact_keys(
            usage,
            (
                "calls",
                "completion_tokens",
                "estimated_cost_usd",
                "prompt_tokens",
                "total_tokens",
            ),
            "measured-run llm_usage",
        )
        scenario_payloads = _require_json_array(
            "scenario_manifests", payload["scenario_manifests"]
        )
        artifact = cls(
            run_id=payload["run_id"],
            seed=payload["seed"],
            scenarios=tuple(
                ScenarioEvaluationManifest.from_dict(row)
                for row in scenario_payloads
            ),
            measurement_source_sha256=payload["measurement_source_sha256"],
            stage_seconds=payload["stage_seconds"],
            host_peak_rss_bytes=resources["host_peak_rss_bytes"],
            gpu_peak_allocated_bytes=resources["gpu_peak_allocated_bytes"],
            gpu_peak_reserved_bytes=resources["gpu_peak_reserved_bytes"],
            gpu_peak_nvidia_smi_bytes=resources[
                "gpu_peak_nvidia_smi_bytes"
            ],
            llm_calls=usage["calls"],
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            estimated_cost_usd=usage["estimated_cost_usd"],
            perturbation_manifest_sha256=payload["perturbation_manifest_sha256"],
        )
        if usage["total_tokens"] != artifact.prompt_tokens + artifact.completion_tokens:
            raise ValueError("measured-run total_tokens does not match token counts")
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("measured-run artifact_sha256 mismatch")
        encoded_run = RunRecord.from_dict(payload["run_record"])
        if encoded_run.to_dict() != artifact.to_run_record().to_dict():
            raise ValueError("derived run_record does not match measured inputs")
        return artifact

    @classmethod
    def from_json(cls, payload: str) -> "MeasuredRunRecord":
        decoded = _strict_json_loads(payload)
        if not isinstance(decoded, Mapping):
            raise TypeError("measured-run JSON must contain an object")
        return cls.from_dict(decoded)

    def to_run_record(self) -> RunRecord:
        """Combine 26 exact confusion matrices into one five-run input row."""

        graph = ConfusionCounts.sum(
            [
                row.graph_confusion
                for row in self.scenarios
                if row.graph_confusion is not None
            ]
        )
        node = ConfusionCounts.sum([row.node_confusion for row in self.scenarios])
        assets: Dict[str, str] = {}
        for row in sorted(self.scenarios, key=lambda item: item.scenario_id):
            assets[f"ground_truth.{row.scenario_id}"] = row.ground_truth_sha256
            assets[f"prediction.{row.scenario_id}"] = row.prediction_sha256
        for name, digest in self.measurement_source_sha256.items():
            assets[f"measurement.{name}"] = digest
        first = self.scenarios[0]
        return RunRecord(
            run_id=self.run_id,
            seed=self.seed,
            tp=graph.tp,
            tn=graph.tn,
            fp=graph.fp,
            fn=graph.fn,
            attack_nodes_total=node.tp + node.fn,
            attack_nodes_recovered=node.tp,
            stage_seconds=self.stage_seconds,
            host_peak_rss_bytes=self.host_peak_rss_bytes,
            gpu_peak_allocated_bytes=self.gpu_peak_allocated_bytes,
            gpu_peak_reserved_bytes=self.gpu_peak_reserved_bytes,
            gpu_peak_nvidia_smi_bytes=self.gpu_peak_nvidia_smi_bytes,
            llm_calls=self.llm_calls,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            estimated_cost_usd=self.estimated_cost_usd,
            asset_sha256=assets,
            config_sha256=first.config_sha256,
            checkpoint_sha256=first.checkpoint_sha256,
            perturbation_manifest_sha256=self.perturbation_manifest_sha256,
            node_confusion=node.to_dict(),
        )


@dataclass(frozen=True)
class FiveRunScenarioInputs:
    """Exactly five comparable 26-scenario measured evaluation inputs."""

    plan: FiveRunPlan
    runs: Tuple[MeasuredRunRecord, ...]
    _run_records: Tuple[RunRecord, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.plan, FiveRunPlan):
            raise TypeError("plan must be a FiveRunPlan")
        runs = tuple(self.runs)
        if len(runs) != 5 or not all(isinstance(row, MeasuredRunRecord) for row in runs):
            raise ValueError("runs must contain exactly five MeasuredRunRecord values")
        records = tuple(row.to_run_record() for row in runs)
        self.plan.validate_records(records)
        by_seed = {run.seed: (run, record) for run, record in zip(runs, records)}
        ordered_runs = tuple(by_seed[seed][0] for seed in self.plan.seeds)
        ordered_records = tuple(by_seed[seed][1] for seed in self.plan.seeds)
        if len({record.config_sha256 for record in ordered_records}) != 1:
            raise ValueError("all five runs must use one evaluation configuration")
        baseline = {
            row.scenario_id: row.ground_truth_sha256
            for row in ordered_runs[0].scenarios
        }
        for run in ordered_runs[1:]:
            current = {
                row.scenario_id: row.ground_truth_sha256 for row in run.scenarios
            }
            if current != baseline:
                raise ValueError(
                    "all five runs must evaluate identical scenario ground truth"
                )
        object.__setattr__(self, "runs", ordered_runs)
        object.__setattr__(self, "_run_records", ordered_records)

    def to_run_records(self) -> Tuple[RunRecord, ...]:
        return self._run_records

    def aggregate(self) -> FiveRunSummary:
        return aggregate_five_runs(self.plan, self._run_records)


# ``Artifact`` is a discoverable synonym for callers that organize all
# persisted evaluation records by artifact type.
ScenarioEvaluationArtifact = ScenarioEvaluationManifest


__all__ = [
    "ConfusionCounts",
    "FiveRunScenarioInputs",
    "GroundTruthArtifact",
    "MeasuredRunRecord",
    "PredictionArtifact",
    "ScenarioEvaluationManifest",
    "ScenarioEvaluationArtifact",
    "ScenarioMacroAverage",
    "aggregate_26_scenarios",
    "evaluate_scenario",
    "export_scenario_jsonl",
    "load_scenario_jsonl",
    "load_scenario_jsonl_bound",
    "prediction_from_hunt",
]
