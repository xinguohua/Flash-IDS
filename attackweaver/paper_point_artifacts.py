"""Adapters from first-party runtime outputs to typed paper evidence artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Union

from .baseline_inference import BaselinePredictionArtifact
from .json_protocol import parse_strict_json_object
from .query import canonical_json_sha256
from .scenario_evaluation import (
    GroundTruthArtifact,
    PredictionArtifact,
    evaluate_scenario,
)


PREDICTION_POLICY_VERSION = "attackweaver.paper-prediction-policy.v1"


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _probability(name: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be finite and lie in [0, 1]")
    return float(value)


@dataclass(frozen=True)
class PaperPredictionPolicy:
    """Explicit reconstruction thresholds; never hidden adapter defaults."""

    node_score_threshold: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "node_score_threshold",
            _probability("node_score_threshold", self.node_score_threshold),
        )

    def _content(self) -> Mapping[str, object]:
        return {
            "format_version": PREDICTION_POLICY_VERSION,
            "node_score_threshold": self.node_score_threshold,
        }

    @property
    def policy_sha256(self) -> str:
        return canonical_json_sha256(self._content())

    def to_dict(self) -> Mapping[str, object]:
        return {**self._content(), "policy_sha256": self.policy_sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PaperPredictionPolicy":
        if set(value) != {
            "format_version",
            "node_score_threshold",
            "policy_sha256",
        }:
            raise ValueError("paper prediction policy has invalid keys")
        if value["format_version"] != PREDICTION_POLICY_VERSION:
            raise ValueError("unsupported paper prediction policy format_version")
        policy = cls(node_score_threshold=value["node_score_threshold"])
        if value["policy_sha256"] != policy.policy_sha256:
            raise ValueError("paper prediction policy_sha256 mismatch")
        return policy


def _read_canonical_object(path: Union[str, Path], name: str) -> Mapping[str, object]:
    source = Path(path).expanduser()
    if not source.is_absolute():
        source = source.resolve()
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"{name} must be a regular file")
    content = source.read_bytes()
    try:
        payload = parse_strict_json_object(content.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"{name} must contain strict JSON") from exc
    if content != _canonical_bytes(payload) + b"\n":
        raise ValueError(f"{name} must be canonical JSON plus newline")
    return payload


def adapt_baseline_prediction(
    baseline_path: Union[str, Path],
    ground_truth_path: Union[str, Path],
    policy_path: Union[str, Path],
) -> PredictionArtifact:
    """Derive IDs from measured baseline records, never from supplied counts."""

    baseline_payload = _read_canonical_object(
        baseline_path, "baseline prediction artifact"
    )
    ground_truth_payload = _read_canonical_object(
        ground_truth_path, "ground-truth artifact"
    )
    policy_payload = _read_canonical_object(policy_path, "prediction policy")
    baseline = BaselinePredictionArtifact.from_dict(baseline_payload)
    truth = GroundTruthArtifact.from_dict(ground_truth_payload)
    policy = PaperPredictionPolicy.from_dict(policy_payload)

    pair_ids = {record.pair_id for record in baseline.records}
    labels = truth.graph_pair_labels
    if labels is not None and pair_ids != set(labels):
        raise ValueError(
            "baseline records must cover the graph-pair ground-truth domain exactly"
        )
    matched_pair_ids = (
        tuple(sorted(record.pair_id for record in baseline.records if record.matched))
        if labels is not None
        else tuple()
    )
    reconstructed_nodes = set()
    for record in baseline.records:
        if not record.matched:
            continue
        for node_id, score in zip(record.candidate_node_ids, record.node_scores):
            if score >= policy.node_score_threshold:
                reconstructed_nodes.add(node_id)
    outside = reconstructed_nodes - set(truth.all_node_ids)
    if outside:
        raise ValueError(
            f"baseline reconstruction has out-of-domain nodes: {sorted(outside)}"
        )

    artifact = PredictionArtifact(
        scenario_id=truth.scenario_id,
        dataset_id=truth.dataset_id,
        ground_truth_sha256=truth.artifact_sha256,
        dataset_sha256=truth.dataset_sha256,
        source_sha256=truth.source_sha256,
        matched_pair_ids=matched_pair_ids,
        reconstructed_node_ids=tuple(sorted(reconstructed_nodes)),
        reconstructed_event_ids=tuple(),
        hunt_manifest_sha256=baseline.artifact_sha256,
        checkpoint_sha256=baseline.baseline_checkpoint_sha256,
        config_sha256=canonical_json_sha256(
            {
                "baseline_artifact_sha256": baseline.artifact_sha256,
                "method": baseline.method,
                "partition": baseline.partition,
                "policy_sha256": policy.policy_sha256,
            }
        ),
    )
    evaluate_scenario(truth, artifact)
    return artifact


def write_baseline_prediction_adapter(
    baseline_path: Union[str, Path],
    ground_truth_path: Union[str, Path],
    policy_path: Union[str, Path],
    output_path: Union[str, Path],
) -> PredictionArtifact:
    artifact = adapt_baseline_prediction(
        baseline_path, ground_truth_path, policy_path
    )
    target = Path(output_path).expanduser()
    if not target.is_absolute():
        target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    content = _canonical_bytes(artifact.to_dict()) + b"\n"
    descriptor = target.open("xb")
    try:
        descriptor.write(content)
        descriptor.flush()
    finally:
        descriptor.close()
    return artifact


__all__ = [
    "PREDICTION_POLICY_VERSION",
    "PaperPredictionPolicy",
    "adapt_baseline_prediction",
    "write_baseline_prediction_adapter",
]
