"""Typed, first-party bindings between hunt communities and graph pairs.

A graph-pair label is meaningful only for the exact candidate graph that was
partitioned from the audited event stream.  This module materializes that
relationship from the real event file and the released graph-pair corpus.  It
never assigns pair IDs by position, cardinality, or an inferred attack label.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Dict, Mapping, Optional, Sequence, Tuple

from .config import PartitionConfig
from .ablation_runtime import PROCESS_ROOTED_PROTOCOL_ID
from .benign_truth import load_benign_ground_truth
from .external_events import StrictJsonlEventSource
from .graph import CanonicalGraph, EntityType, GraphBuildConfig
from .hunt import HuntResult
from .pair_training import (
    load_graph_pair_jsonl,
    load_pair_split_manifest,
    validate_pair_split,
)
from .partition import PartitionResult, partition_graph
from .perturbations import graph_edge_identifier_map
from .pairs import ReportContainmentConfig
from .pipeline import (
    build_external_grounded_graph,
    canonical_graph_fingerprint,
    induced_community_subgraph,
    simplify_grounded_graph,
)
from .query import QueryGraphArtifact, canonical_graph_sha256
from .scenario_evaluation import GroundTruthArtifact
from .simplification import SimplificationConfig


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
Partitioner = Callable[[CanonicalGraph, PartitionConfig], PartitionResult]
_EVENT_PERTURBATION_VERSION = "attackweaver.event-perturbation.v3"


def _partition_membership_sha256(result: PartitionResult) -> str:
    return _digest([sorted(community) for community in result.communities])


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be canonical non-empty text")
    return value


def _sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be lowercase SHA-256")
    return value


def _exact(payload: Mapping[str, Any], expected: Sequence[str], name: str) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must be an object")
    actual = set(payload)
    required = set(expected)
    if actual != required:
        raise ValueError(
            f"invalid {name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


def _strict_object(payload: str) -> Mapping[str, Any]:
    def reject_duplicates(items: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    decoded = json.loads(payload, object_pairs_hook=reject_duplicates)
    if not isinstance(decoded, Mapping):
        raise TypeError("community-pair artifact JSON must contain an object")
    return decoded


def _graph_build_dict(config: GraphBuildConfig) -> Mapping[str, object]:
    return {
        "default_direction": (
            None if config.default_direction is None else config.default_direction.value
        ),
        "maintenance_relations": sorted(config.maintenance_relations),
        "namespace": config.namespace,
        "prune_self_loops": config.prune_self_loops,
        "relation_directions": {
            key: value.value for key, value in sorted(config.relation_directions.items())
        },
    }


def partition_result_dict(result: PartitionResult) -> Mapping[str, object]:
    if not isinstance(result, PartitionResult):
        raise TypeError("result must be a PartitionResult")
    return {
        "communities": [sorted(community) for community in result.communities],
        "gamma": result.gamma,
        "seed": result.seed,
        "weighted_edges": [
            {"source": edge.source, "target": edge.target, "weight": edge.weight}
            for edge in result.weighted_edges
        ],
    }


def partition_result_sha256(result: PartitionResult) -> str:
    return _digest(partition_result_dict(result))


def community_condition_sha256(
    *,
    events_sha256: str,
    reviewed_query_graph_sha256: str,
    effective_query_graph_sha256: str,
    query_artifact_sha256: str,
    graph_build_config: Mapping[str, object],
    simplification: Mapping[str, object],
    partitioner_id: str,
    partition_config: Mapping[str, object],
    partition: PartitionResult,
    parent_provenance_graph_sha256: str,
    provenance_graph_sha256: str,
    condition_source_sha256: Optional[Mapping[str, str]] = None,
    node_attributes: Optional[Mapping[str, Mapping[str, object]]] = None,
) -> str:
    """Hash every input that can change a condition-specific pair domain."""

    sources = {
        _text("condition source name", name): _sha256(
            f"condition_source_sha256[{name!r}]", value
        )
        for name, value in (condition_source_sha256 or {}).items()
    }
    return _digest(
        {
            "effective_query_graph_sha256": _sha256(
                "effective_query_graph_sha256", effective_query_graph_sha256
            ),
            "events_sha256": _sha256("events_sha256", events_sha256),
            "graph_build_config": dict(graph_build_config),
            "node_attributes_sha256": (
                None if node_attributes is None else _digest(node_attributes)
            ),
            "parent_provenance_graph_sha256": _sha256(
                "parent_provenance_graph_sha256",
                parent_provenance_graph_sha256,
            ),
            "partition": partition_result_dict(partition),
            "partition_config": dict(partition_config),
            "partitioner_id": _text("partitioner_id", partitioner_id),
            "provenance_graph_sha256": _sha256(
                "provenance_graph_sha256", provenance_graph_sha256
            ),
            "query_artifact_sha256": _sha256(
                "query_artifact_sha256", query_artifact_sha256
            ),
            "reviewed_query_graph_sha256": _sha256(
                "reviewed_query_graph_sha256", reviewed_query_graph_sha256
            ),
            "simplification": dict(simplification),
            "source_sha256": dict(sorted(sources.items())),
            "version": "attackweaver-community-condition-v1",
        }
    )


def condition_query_config_sha256(
    *,
    extractor_config_sha256: str,
    reviewed_query_graph_sha256: str,
    effective_query_graph_sha256: str,
    query_perturbation_sha256: Optional[str],
) -> str:
    """Bind a pair query to its reviewed parent and optional signed transform."""

    return _digest(
        {
            "effective_query_graph_sha256": _sha256(
                "effective_query_graph_sha256", effective_query_graph_sha256
            ),
            "extractor_config_sha256": _sha256(
                "extractor_config_sha256", extractor_config_sha256
            ),
            "query_perturbation_sha256": (
                None
                if query_perturbation_sha256 is None
                else _sha256(
                    "query_perturbation_sha256", query_perturbation_sha256
                )
            ),
            "reviewed_query_graph_sha256": _sha256(
                "reviewed_query_graph_sha256", reviewed_query_graph_sha256
            ),
            "version": "attackweaver-condition-query-config-v1",
        }
    )


def community_candidate_config_sha256(
    *,
    condition_sha256: str,
    community_id: int,
    node_ids: Sequence[str],
    community_graph_sha256: str,
    candidate_root_id: Optional[str] = None,
    candidate_protocol_sha256: Optional[str] = None,
) -> str:
    """Bind one candidate record to a concrete condition and community graph."""

    if (
        isinstance(community_id, bool)
        or not isinstance(community_id, int)
        or community_id < 0
    ):
        raise ValueError("community_id must be a non-negative integer")
    normalized_nodes = tuple(sorted(_text("node_id", value) for value in node_ids))
    if not normalized_nodes or len(normalized_nodes) != len(set(normalized_nodes)):
        raise ValueError("node_ids must be non-empty and unique")
    normalized_root = (
        None
        if candidate_root_id is None
        else _text("candidate_root_id", candidate_root_id)
    )
    normalized_protocol = (
        None
        if candidate_protocol_sha256 is None
        else _sha256("candidate_protocol_sha256", candidate_protocol_sha256)
    )
    if (normalized_root is None) != (normalized_protocol is None):
        raise ValueError(
            "candidate_root_id and candidate_protocol_sha256 must be supplied together"
        )
    if normalized_root is not None and normalized_root not in normalized_nodes:
        raise ValueError("candidate_root_id must belong to the candidate node set")
    return _digest(
        {
            "candidate_protocol_sha256": normalized_protocol,
            "candidate_root_id": normalized_root,
            "community_graph_sha256": _sha256(
                "community_graph_sha256", community_graph_sha256
            ),
            "community_id": community_id,
            "condition_sha256": _sha256("condition_sha256", condition_sha256),
            "node_ids": list(normalized_nodes),
            "rule": (
                "process-rooted-induced-runtime-candidate-v1"
                if normalized_root is not None
                else "complete-induced-runtime-community-v1"
            ),
        }
    )


def condition_pair_id(
    *,
    scenario_id: str,
    condition_sha256: str,
    community_id: int,
    candidate_root_id: Optional[str] = None,
) -> str:
    """Build the unambiguous identity of one condition-specific candidate."""

    scenario = _text("scenario_id", scenario_id)
    condition = _sha256("condition_sha256", condition_sha256)
    if (
        isinstance(community_id, bool)
        or not isinstance(community_id, int)
        or community_id < 0
    ):
        raise ValueError("community_id must be a non-negative integer")
    result = f"{scenario}:condition:{condition}:community:{community_id}"
    if candidate_root_id is not None:
        result += f":root:{_text('candidate_root_id', candidate_root_id)}"
    return result


def partition_candidate_root_ids(
    *,
    graph: CanonicalGraph,
    partition: PartitionResult,
    partitioner_id: str,
) -> Tuple[Optional[str], ...]:
    """Recover stable process roots for the declared process-root provider."""

    if not isinstance(graph, CanonicalGraph):
        raise TypeError("graph must be a CanonicalGraph")
    if not isinstance(partition, PartitionResult):
        raise TypeError("partition must be a PartitionResult")
    provider = _text("partitioner_id", partitioner_id)
    is_process_rooted = provider == PROCESS_ROOTED_PROTOCOL_ID or provider.endswith(
        f":{PROCESS_ROOTED_PROTOCOL_ID}"
    )
    if not is_process_rooted:
        return tuple(None for _ in partition.communities)
    roots = tuple(
        sorted(node.id for node in graph.nodes if node.type is EntityType.PROCESS)
    )
    if len(roots) != len(partition.communities):
        raise ValueError(
            "process-root provider must emit exactly one candidate per process root"
        )
    for index, (root_id, node_ids) in enumerate(zip(roots, partition.communities)):
        if root_id not in node_ids:
            raise ValueError(
                f"process-root candidate {index} does not contain root {root_id!r}"
            )
    return tuple(roots)


def reviewed_labeling_config_sha256(query_artifact: QueryGraphArtifact) -> str:
    """Hash the immutable reviewed containment rule used for dynamic labels."""

    if not isinstance(query_artifact, QueryGraphArtifact):
        raise TypeError("query_artifact must be a QueryGraphArtifact")
    return _digest(
        {
            "query_consensus_sha256": query_artifact.consensus_sha256,
            "reviewed_query_graph_sha256": query_artifact.graph_sha256,
            "rule": "reviewed-query-full-containment-v1",
        }
    )


def reviewed_annotation_sha256(query_artifact: QueryGraphArtifact) -> str:
    """Hash the exact consensus annotation embedded in a query artifact."""

    if not isinstance(query_artifact, QueryGraphArtifact):
        raise TypeError("query_artifact must be a QueryGraphArtifact")
    review = query_artifact.reviews[0]
    return _digest(
        {
            "attack_edges": [
                {"head": edge.head, "relation": edge.relation, "tail": edge.tail}
                for edge in review.attack_edges
            ],
            "attack_node_ids": list(review.attack_node_ids),
            "audit_sha256": query_artifact.audit_sha256,
            "audit_source_id": query_artifact.audit_source_id,
            "consensus_sha256": query_artifact.consensus_sha256,
            "format_version": "attackweaver-report-annotation-v1",
        }
    )


@dataclass(frozen=True)
class CommunityPairBinding:
    """One exact partition community and its released graph-pair record."""

    community_id: int
    node_ids: Tuple[str, ...]
    community_graph_sha256: str
    community_fingerprint: str
    ancestor_graph_sha256: str
    added_edge_ids: Tuple[str, ...]
    pair_id: str
    pair_sha256: str
    label: bool
    candidate_source_sha256: str
    candidate_root_id: Optional[str] = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.community_id, bool)
            or not isinstance(self.community_id, int)
            or self.community_id < 0
        ):
            raise ValueError("community_id must be a non-negative integer")
        nodes = tuple(_text("node_id", value) for value in self.node_ids)
        if not nodes or nodes != tuple(sorted(nodes)) or len(nodes) != len(set(nodes)):
            raise ValueError("node_ids must be a non-empty sorted unique tuple")
        object.__setattr__(self, "node_ids", nodes)
        for name in (
            "community_graph_sha256",
            "community_fingerprint",
            "ancestor_graph_sha256",
            "pair_sha256",
            "candidate_source_sha256",
        ):
            object.__setattr__(self, name, _sha256(name, getattr(self, name)))
        object.__setattr__(self, "pair_id", _text("pair_id", self.pair_id))
        if self.candidate_root_id is not None:
            root_id = _text("candidate_root_id", self.candidate_root_id)
            if root_id not in nodes:
                raise ValueError("candidate_root_id must belong to binding node_ids")
            object.__setattr__(self, "candidate_root_id", root_id)
        added_edges = tuple(_text("added_edge_id", value) for value in self.added_edge_ids)
        if added_edges != tuple(sorted(added_edges)) or len(added_edges) != len(
            set(added_edges)
        ):
            raise ValueError("added_edge_ids must be a sorted unique tuple")
        object.__setattr__(self, "added_edge_ids", added_edges)
        if not isinstance(self.label, bool):
            raise TypeError("label must be boolean")

    def to_dict(self) -> Mapping[str, object]:
        return {
            "added_edge_ids": list(self.added_edge_ids),
            "ancestor_graph_sha256": self.ancestor_graph_sha256,
            "candidate_root_id": self.candidate_root_id,
            "candidate_source_sha256": self.candidate_source_sha256,
            "community_fingerprint": self.community_fingerprint,
            "community_graph_sha256": self.community_graph_sha256,
            "community_id": self.community_id,
            "label": self.label,
            "node_ids": list(self.node_ids),
            "pair_id": self.pair_id,
            "pair_sha256": self.pair_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CommunityPairBinding":
        _exact(
            payload,
            (
                "added_edge_ids",
                "ancestor_graph_sha256",
                "candidate_root_id",
                "candidate_source_sha256",
                "community_fingerprint",
                "community_graph_sha256",
                "community_id",
                "label",
                "node_ids",
                "pair_id",
                "pair_sha256",
            ),
            "community-pair binding",
        )
        if not isinstance(payload["node_ids"], list) or not isinstance(
            payload["added_edge_ids"], list
        ):
            raise TypeError("binding node_ids and added_edge_ids must be arrays")
        return cls(
            community_id=payload["community_id"],
            node_ids=tuple(payload["node_ids"]),
            community_graph_sha256=payload["community_graph_sha256"],
            community_fingerprint=payload["community_fingerprint"],
            ancestor_graph_sha256=payload["ancestor_graph_sha256"],
            candidate_root_id=payload["candidate_root_id"],
            added_edge_ids=tuple(payload["added_edge_ids"]),
            pair_id=payload["pair_id"],
            pair_sha256=payload["pair_sha256"],
            label=payload["label"],
            candidate_source_sha256=payload["candidate_source_sha256"],
        )


@dataclass(frozen=True)
class CommunityPairMapArtifact:
    """Hash-closed mapping produced from one concrete partition execution."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver.community-pair-map.v1"

    scenario_id: str
    dataset_id: str
    binding_mode: str
    source_sha256: Mapping[str, str]
    query_artifact_sha256: str
    reviewed_query_graph_sha256: str
    query_graph_sha256: str
    query_fingerprint: str
    ground_truth_sha256: str
    graph_pair_file_sha256: str
    graph_build_config: Mapping[str, object]
    simplification: Mapping[str, object]
    partitioner_id: str
    partition_config: Mapping[str, object]
    perturbation: Optional[Mapping[str, object]]
    parent_provenance_graph_sha256: str
    provenance_graph_sha256: str
    provenance_fingerprint: str
    partition_sha256: str
    bindings: Tuple[CommunityPairBinding, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenario_id", _text("scenario_id", self.scenario_id))
        object.__setattr__(self, "dataset_id", _text("dataset_id", self.dataset_id))
        if self.binding_mode not in {"exact", "signed_benign_camouflage"}:
            raise ValueError("unsupported community binding_mode")
        object.__setattr__(self, "partitioner_id", _text("partitioner_id", self.partitioner_id))
        for name in (
            "query_artifact_sha256",
            "reviewed_query_graph_sha256",
            "query_graph_sha256",
            "query_fingerprint",
            "ground_truth_sha256",
            "graph_pair_file_sha256",
            "parent_provenance_graph_sha256",
            "provenance_graph_sha256",
            "provenance_fingerprint",
            "partition_sha256",
        ):
            object.__setattr__(self, name, _sha256(name, getattr(self, name)))
        if not isinstance(self.source_sha256, Mapping) or not self.source_sha256:
            raise ValueError("source_sha256 must be a non-empty mapping")
        sources = {
            _text("source name", name): _sha256(f"source_sha256[{name!r}]", value)
            for name, value in self.source_sha256.items()
        }
        required_sources = {
            "audit_events",
            "graph_pairs",
            "ground_truth",
            "pair_split",
            "query_artifact",
        }
        if not required_sources.issubset(sources):
            raise ValueError("source_sha256 lacks a required producer input")
        query_is_perturbed = (
            self.query_graph_sha256 != self.reviewed_query_graph_sha256
        )
        has_query_perturbation = "query_perturbation" in sources
        if query_is_perturbed != has_query_perturbation:
            if query_is_perturbed:
                raise ValueError(
                    "a transformed query requires a signed query_perturbation source"
                )
            raise ValueError(
                "an unchanged query cannot claim a query_perturbation source"
            )
        if self.binding_mode == "signed_benign_camouflage" and query_is_perturbed:
            raise ValueError("event camouflage cannot also transform the query")
        camouflage_sources = {
            "benign_ground_truth",
            "event_perturbation",
            "perturbation_parent_events",
            "perturbation_source_events",
        }
        if self.binding_mode == "signed_benign_camouflage":
            if not camouflage_sources.issubset(sources):
                raise ValueError("camouflage binding lacks signed perturbation sources")
            if self.perturbation is None:
                raise ValueError("camouflage binding requires a perturbation proof")
        elif camouflage_sources.intersection(sources) or self.perturbation is not None:
            raise ValueError("exact binding cannot claim a camouflage perturbation")
        if sources["graph_pairs"] != self.graph_pair_file_sha256:
            raise ValueError("graph-pair source hash differs from graph_pair_file_sha256")
        dynamic_sources = {
            "condition_contract",
            "condition_graph_pairs",
            "condition_pair_split",
            "domain_template",
            "source_pairs",
            "source_split",
        }
        present_dynamic_sources = dynamic_sources.intersection(sources)
        if present_dynamic_sources and present_dynamic_sources != dynamic_sources:
            raise ValueError(
                "condition-derived map lacks complete dynamic producer lineage"
            )
        object.__setattr__(
            self, "source_sha256", MappingProxyType(dict(sorted(sources.items())))
        )
        for name in ("graph_build_config", "simplification", "partition_config"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping")
            # Round-trip through strict JSON to freeze a JSON-compatible copy.
            normalized = json.loads(_canonical_bytes(value).decode("utf-8"))
            object.__setattr__(self, name, MappingProxyType(normalized))
        if self.perturbation is not None:
            if not isinstance(self.perturbation, Mapping):
                raise TypeError("perturbation must be a mapping or None")
            normalized_perturbation = json.loads(
                _canonical_bytes(self.perturbation).decode("utf-8")
            )
            object.__setattr__(
                self,
                "perturbation",
                MappingProxyType(normalized_perturbation),
            )
        rows = tuple(self.bindings)
        if not rows or not all(isinstance(row, CommunityPairBinding) for row in rows):
            raise ValueError("bindings must contain CommunityPairBinding values")
        expected_ids = tuple(range(len(rows)))
        if tuple(row.community_id for row in rows) != expected_ids:
            raise ValueError("bindings must cover canonical community IDs in order")
        if len({row.pair_id for row in rows}) != len(rows):
            raise ValueError("one graph-pair ID cannot bind multiple communities")
        if len({row.pair_sha256 for row in rows}) != len(rows):
            raise ValueError("one graph-pair artifact cannot bind multiple communities")
        condition_contract = sources.get("condition_contract")
        if condition_contract is not None:
            expected_pair_ids = tuple(
                condition_pair_id(
                    scenario_id=self.scenario_id,
                    condition_sha256=condition_contract,
                    community_id=row.community_id,
                    candidate_root_id=row.candidate_root_id,
                )
                for row in rows
            )
            if tuple(row.pair_id for row in rows) != expected_pair_ids:
                raise ValueError(
                    "condition-derived bindings do not encode their condition contract"
                )
        if self.binding_mode == "exact":
            if self.parent_provenance_graph_sha256 != self.provenance_graph_sha256:
                raise ValueError("exact binding parent and runtime graphs must match")
            if any(
                row.ancestor_graph_sha256 != row.community_graph_sha256
                or row.added_edge_ids
                for row in rows
            ):
                raise ValueError("exact bindings cannot contain transformed communities")
        else:
            raw_selected = self.perturbation.get("selected_edge_ids")  # type: ignore[union-attr]
            raw_inter = self.perturbation.get(  # type: ignore[union-attr]
                "inter_community_edge_ids"
            )
            if not isinstance(raw_selected, list) or any(
                not isinstance(value, str) for value in raw_selected
            ):
                raise ValueError("camouflage perturbation lacks selected_edge_ids")
            if not isinstance(raw_inter, list) or any(
                not isinstance(value, str) for value in raw_inter
            ):
                raise ValueError(
                    "camouflage perturbation lacks inter_community_edge_ids"
                )
            selected = tuple(sorted(raw_selected))
            inter = tuple(sorted(raw_inter))
            if len(inter) != len(set(inter)):
                raise ValueError(
                    "inter_community_edge_ids must be unique"
                )
            added = tuple(sorted(edge for row in rows for edge in row.added_edge_ids))
            if (
                set(inter).intersection(added)
                or selected != tuple(sorted((*added, *inter)))
                or len(added) != len(set(added))
            ):
                raise ValueError(
                    "camouflage community edge proofs must exactly cover selected edges"
                )
        object.__setattr__(self, "bindings", rows)

    @property
    def pair_id_by_community(self) -> Mapping[int, str]:
        return MappingProxyType(
            {row.community_id: row.pair_id for row in self.bindings}
        )

    def _content_dict(self) -> Mapping[str, object]:
        return {
            "bindings": [row.to_dict() for row in self.bindings],
            "binding_mode": self.binding_mode,
            "dataset_id": self.dataset_id,
            "format_version": self.FORMAT_VERSION,
            "graph_build_config": dict(self.graph_build_config),
            "graph_pair_file_sha256": self.graph_pair_file_sha256,
            "ground_truth_sha256": self.ground_truth_sha256,
            "partition_config": dict(self.partition_config),
            "partition_sha256": self.partition_sha256,
            "partitioner_id": self.partitioner_id,
            "parent_provenance_graph_sha256": self.parent_provenance_graph_sha256,
            "perturbation": (
                None if self.perturbation is None else dict(self.perturbation)
            ),
            "provenance_fingerprint": self.provenance_fingerprint,
            "provenance_graph_sha256": self.provenance_graph_sha256,
            "query_artifact_sha256": self.query_artifact_sha256,
            "reviewed_query_graph_sha256": self.reviewed_query_graph_sha256,
            "query_fingerprint": self.query_fingerprint,
            "query_graph_sha256": self.query_graph_sha256,
            "scenario_id": self.scenario_id,
            "simplification": dict(self.simplification),
            "source_sha256": dict(self.source_sha256),
        }

    @property
    def artifact_sha256(self) -> str:
        return _digest(self._content_dict())

    def to_dict(self) -> Mapping[str, object]:
        result = dict(self._content_dict())
        result["artifact_sha256"] = self.artifact_sha256
        return result

    def to_json(self) -> str:
        return _canonical_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CommunityPairMapArtifact":
        _exact(
            payload,
            (
                "artifact_sha256",
                "binding_mode",
                "bindings",
                "dataset_id",
                "format_version",
                "graph_build_config",
                "graph_pair_file_sha256",
                "ground_truth_sha256",
                "partition_config",
                "partition_sha256",
                "partitioner_id",
                "parent_provenance_graph_sha256",
                "perturbation",
                "provenance_fingerprint",
                "provenance_graph_sha256",
                "query_artifact_sha256",
                "query_fingerprint",
                "query_graph_sha256",
                "reviewed_query_graph_sha256",
                "scenario_id",
                "simplification",
                "source_sha256",
            ),
            "community-pair artifact",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported community-pair artifact format_version")
        if not isinstance(payload["bindings"], list):
            raise TypeError("community-pair bindings must be an array")
        artifact = cls(
            scenario_id=payload["scenario_id"],
            dataset_id=payload["dataset_id"],
            binding_mode=payload["binding_mode"],
            source_sha256=payload["source_sha256"],
            query_artifact_sha256=payload["query_artifact_sha256"],
            reviewed_query_graph_sha256=payload[
                "reviewed_query_graph_sha256"
            ],
            query_graph_sha256=payload["query_graph_sha256"],
            query_fingerprint=payload["query_fingerprint"],
            ground_truth_sha256=payload["ground_truth_sha256"],
            graph_pair_file_sha256=payload["graph_pair_file_sha256"],
            graph_build_config=payload["graph_build_config"],
            simplification=payload["simplification"],
            partitioner_id=payload["partitioner_id"],
            partition_config=payload["partition_config"],
            perturbation=payload["perturbation"],
            parent_provenance_graph_sha256=payload[
                "parent_provenance_graph_sha256"
            ],
            provenance_graph_sha256=payload["provenance_graph_sha256"],
            provenance_fingerprint=payload["provenance_fingerprint"],
            partition_sha256=payload["partition_sha256"],
            bindings=tuple(
                CommunityPairBinding.from_dict(row) for row in payload["bindings"]
            ),
        )
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("community-pair artifact_sha256 mismatch")
        if dict(artifact.to_dict()) != dict(payload):
            raise ValueError("community-pair artifact is not canonical")
        return artifact

    @classmethod
    def from_json(cls, payload: str) -> "CommunityPairMapArtifact":
        return cls.from_dict(_strict_object(payload))


def materialize_community_pair_map(
    *,
    events_path: Path,
    query_artifact_path: Path,
    ground_truth_path: Path,
    graph_pairs_path: Path,
    pair_split_path: Path,
    partition_config: PartitionConfig,
    effective_query_graph: Optional[CanonicalGraph] = None,
    graph_build_config: Optional[GraphBuildConfig] = None,
    simplification_config: Optional[SimplificationConfig] = SimplificationConfig(),
    node_attributes: Optional[Mapping[str, Mapping[str, object]]] = None,
    node_attributes_path: Optional[Path] = None,
    partitioner: Partitioner = partition_graph,
    partitioner_id: str = "weighted-leiden",
    extra_source_sha256: Optional[Mapping[str, str]] = None,
    event_perturbation_path: Optional[Path] = None,
    perturbation_parent_events_path: Optional[Path] = None,
    perturbation_source_events_path: Optional[Path] = None,
    benign_ground_truth_path: Optional[Path] = None,
) -> CommunityPairMapArtifact:
    """Partition the real event stream and bind every community by graph hash."""

    if not isinstance(partition_config, PartitionConfig):
        raise TypeError("partition_config must be a PartitionConfig")
    if not callable(partitioner):
        raise TypeError("partitioner must be callable")
    camouflage_inputs = (
        event_perturbation_path,
        perturbation_parent_events_path,
        perturbation_source_events_path,
        benign_ground_truth_path,
    )
    if any(value is None for value in camouflage_inputs) and not all(
        value is None for value in camouflage_inputs
    ):
        raise ValueError(
            "event camouflage requires its signed artifact, parent/source events, "
            "and independent benign ground truth together"
        )
    binding_mode = (
        "exact" if event_perturbation_path is None else "signed_benign_camouflage"
    )
    query_artifact = QueryGraphArtifact.from_json(
        Path(query_artifact_path).read_text(encoding="utf-8")
    )
    ground_truth = GroundTruthArtifact.from_json(
        Path(ground_truth_path).read_text(encoding="utf-8")
    )
    condition_contract = ground_truth.source_sha256.get("condition_contract")
    dynamic_condition = condition_contract is not None
    if dynamic_condition:
        required_condition_truth_sources = {
            "condition_graph_pairs",
            "condition_pair_split",
            "domain_template",
            "query_artifact",
            "source_pairs",
            "source_split",
        }
        if not required_condition_truth_sources.issubset(
            ground_truth.source_sha256
        ):
            raise ValueError(
                "condition-derived ground truth lacks complete producer lineage"
            )
    if ground_truth.graph_pair_labels is None:
        raise ValueError("ground truth requires a complete graph-pair label domain")
    if ground_truth.source_sha256.get("query_graph_artifact") not in {
        None,
        query_artifact.artifact_sha256,
    }:
        raise ValueError("ground truth binds a different reviewed query artifact")
    query_graph = query_artifact.graph if effective_query_graph is None else effective_query_graph
    if not isinstance(query_graph, CanonicalGraph):
        raise TypeError("effective_query_graph must be a CanonicalGraph or None")
    reviewed_query_graph_sha256 = query_artifact.graph_sha256
    effective_query_graph_sha256 = canonical_graph_sha256(query_graph)
    if (
        effective_query_graph_sha256 != reviewed_query_graph_sha256
        and (
            not extra_source_sha256
            or "query_perturbation" not in extra_source_sha256
        )
    ):
        raise ValueError(
            "an effective query different from the reviewed query requires a "
            "signed query_perturbation source"
        )
    if (
        binding_mode == "signed_benign_camouflage"
        and effective_query_graph_sha256 != reviewed_query_graph_sha256
    ):
        raise ValueError("event camouflage cannot also perturb the reviewed query")

    pairs = load_graph_pair_jsonl(graph_pairs_path)
    split = load_pair_split_manifest(pair_split_path)
    validate_pair_split(pairs, split)
    events_sha256 = _file_sha256(Path(events_path))
    perturbation_payload: Optional[Mapping[str, Any]] = None
    expected_candidate_source_sha256 = events_sha256
    if event_perturbation_path is not None:
        assert perturbation_parent_events_path is not None
        assert perturbation_source_events_path is not None
        assert benign_ground_truth_path is not None
        perturbation_payload = _strict_object(
            Path(event_perturbation_path).read_text(encoding="utf-8")
        )
        required_perturbation_fields = {
            "application_sha256",
            "attack_node_ids",
            "benign_events_sha256",
            "benign_ground_truth_artifact_sha256",
            "benign_ground_truth_sha256",
            "format_version",
            "graph_build_config",
            "ground_truth_sha256",
            "parent_graph_sha256",
            "parent_partition_sha256",
            "parent_runtime_graph_sha256",
            "partition_config",
            "provenance_events_sha256",
            "result_events_sha256",
            "result_graph_sha256",
            "result_partition_sha256",
            "result_runtime_graph_sha256",
            "selected_edge_event_ids",
            "selected_edge_ids",
            "selected_event_ids",
            "simplification",
        }
        if (
            not required_perturbation_fields.issubset(perturbation_payload)
            or perturbation_payload.get("format_version")
            != _EVENT_PERTURBATION_VERSION
        ):
            raise ValueError("invalid signed event-camouflage artifact")
        unsigned_perturbation = dict(perturbation_payload)
        supplied_application_sha256 = unsigned_perturbation.pop(
            "application_sha256"
        )
        if supplied_application_sha256 != _digest(unsigned_perturbation):
            raise ValueError("event camouflage application SHA-256 mismatch")
        parent_events_sha256 = _file_sha256(Path(perturbation_parent_events_path))
        if not dynamic_condition:
            expected_candidate_source_sha256 = parent_events_sha256
        accepted_truth_sha256 = {ground_truth.artifact_sha256}
        reviewed_truth_sha256 = ground_truth.source_sha256.get(
            "node_ground_truth_artifact"
        )
        if reviewed_truth_sha256 is not None:
            accepted_truth_sha256.add(reviewed_truth_sha256)
        if (
            perturbation_payload["provenance_events_sha256"]
            != parent_events_sha256
            or perturbation_payload["benign_events_sha256"]
            != _file_sha256(Path(perturbation_source_events_path))
            or perturbation_payload["benign_ground_truth_sha256"]
            != _file_sha256(Path(benign_ground_truth_path))
            or perturbation_payload["result_events_sha256"] != events_sha256
            or perturbation_payload["ground_truth_sha256"]
            not in accepted_truth_sha256
            or perturbation_payload["attack_node_ids"]
            != list(sorted(ground_truth.attack_node_ids))
            or perturbation_payload["partition_config"]
            != asdict(partition_config)
        ):
            raise ValueError("event camouflage source/truth/partition binding mismatch")
    by_id = {pair.manifest.pair_id: pair for pair in pairs.pairs}
    expected_labels = dict(ground_truth.graph_pair_labels)
    if set(by_id).intersection(expected_labels) != set(expected_labels):
        missing = sorted(set(expected_labels) - set(by_id))
        raise ValueError(f"graph-pair corpus lacks ground-truth pair IDs: {missing}")
    selected = tuple(by_id[pair_id] for pair_id in sorted(expected_labels))
    if {pair.pair_sha256 for pair in selected} != set(split.test_pair_sha256):
        raise ValueError(
            "ground-truth graph pairs must equal the bound test split exactly"
        )
    for pair in selected:
        pair_id = pair.manifest.pair_id
        if pair.manifest.label is not expected_labels[pair_id]:
            raise ValueError(f"graph-pair label differs from ground truth for {pair_id!r}")
        expected_pair_query_sha256 = (
            effective_query_graph_sha256
            if dynamic_condition
            else reviewed_query_graph_sha256
        )
        if pair.manifest.query_graph_sha256 != expected_pair_query_sha256:
            raise ValueError(
                f"graph pair {pair_id!r} binds a different condition query graph"
            )
        if pair.manifest.pair_kind != "report_derived":
            raise ValueError("hunt community bindings require reviewed report-derived pairs")
        if pair.manifest.query_artifact_sha256 != query_artifact.artifact_sha256:
            raise ValueError(f"graph pair {pair_id!r} binds a different query artifact")
        if (
            pair.manifest.query_source_id != query_artifact.report_source_id
            or pair.manifest.query_source_sha256 != query_artifact.report_sha256
            or pair.manifest.query_parent_graph_sha256 != query_artifact.graph_sha256
            or pair.manifest.review_consensus_sha256
            != query_artifact.consensus_sha256
            or pair.manifest.annotation_sha256
            != reviewed_annotation_sha256(query_artifact)
        ):
            raise ValueError(
                f"graph pair {pair_id!r} binds different reviewed-query lineage"
            )
        if pair.manifest.candidate_source_sha256 != expected_candidate_source_sha256:
            raise ValueError(
                f"graph pair {pair_id!r} binds different audit events"
            )

    graph_config = graph_build_config or GraphBuildConfig()
    parent_evidence = None
    source_evidence = None
    evidence = build_external_grounded_graph(
        StrictJsonlEventSource(Path(events_path)), graph_config
    )
    try:
        if simplification_config is None:
            simplified = evidence
            simplification_payload: Mapping[str, object] = {
                "config": None,
                "enabled": False,
                "manifest": None,
            }
        else:
            simplified, simplification_manifest = simplify_grounded_graph(
                evidence,
                simplification_config,
                node_attributes=node_attributes,
            )
            simplification_payload = {
                "config": simplification_config.to_dict(),
                "enabled": True,
                "manifest": simplification_manifest.to_dict(),
            }
        provenance_graph_sha256 = canonical_graph_sha256(simplified.graph)
        parent_simplified = simplified
        signed_added_edges: Tuple[str, ...] = tuple()
        perturbation_proof: Optional[Mapping[str, object]] = None
        if perturbation_payload is not None:
            assert perturbation_parent_events_path is not None
            assert perturbation_source_events_path is not None
            assert benign_ground_truth_path is not None
            expected_graph_config = _graph_build_dict(graph_config)
            expected_simplification_policy = {
                "config": (
                    None
                    if simplification_config is None
                    else simplification_config.to_dict()
                ),
                "enabled": simplification_config is not None,
            }
            if (
                perturbation_payload["graph_build_config"] != expected_graph_config
                or perturbation_payload["simplification"]
                != expected_simplification_policy
            ):
                raise ValueError(
                    "event camouflage graph/simplification policy differs from hunt"
                )
            parent_evidence = build_external_grounded_graph(
                StrictJsonlEventSource(Path(perturbation_parent_events_path)),
                graph_config,
            )
            source_evidence = build_external_grounded_graph(
                StrictJsonlEventSource(Path(perturbation_source_events_path)),
                graph_config,
            )
            benign_ground_truth, benign_truth_event_ids = load_benign_ground_truth(
                benign_ground_truth_path,
                events_path=perturbation_source_events_path,
                graph_build_config=graph_config,
            )
            if (
                perturbation_payload["benign_ground_truth_artifact_sha256"]
                != benign_ground_truth.artifact_sha256
            ):
                raise ValueError(
                    "event camouflage binds a different benign-ground-truth artifact"
                )
            if simplification_config is None:
                parent_simplified = parent_evidence
            else:
                parent_simplified, _ = simplify_grounded_graph(
                    parent_evidence,
                    simplification_config,
                    node_attributes=node_attributes,
                )
            parent_provenance_graph_sha256 = canonical_graph_sha256(
                parent_simplified.graph
            )
            if (
                perturbation_payload["parent_graph_sha256"]
                != canonical_graph_sha256(parent_evidence.graph)
                or perturbation_payload["result_graph_sha256"]
                != canonical_graph_sha256(evidence.graph)
                or perturbation_payload["parent_runtime_graph_sha256"]
                != parent_provenance_graph_sha256
                or perturbation_payload["result_runtime_graph_sha256"]
                != provenance_graph_sha256
            ):
                raise ValueError("event camouflage graph proof mismatch")
            parent_edges = graph_edge_identifier_map(parent_evidence.graph)
            runtime_edges = graph_edge_identifier_map(evidence.graph)
            source_edges = graph_edge_identifier_map(source_evidence.graph)
            signed_added_edges = tuple(
                sorted(perturbation_payload["selected_edge_ids"])
            )
            raw_edge_event_ids = perturbation_payload["selected_edge_event_ids"]
            raw_selected_event_ids = perturbation_payload["selected_event_ids"]
            if (
                not isinstance(raw_edge_event_ids, Mapping)
                or set(raw_edge_event_ids) != set(signed_added_edges)
                or not isinstance(raw_selected_event_ids, list)
                or any(not isinstance(value, str) for value in raw_selected_event_ids)
            ):
                raise ValueError("event camouflage edge/event proof is malformed")
            flattened_event_ids = []
            for edge_id in signed_added_edges:
                event_ids = raw_edge_event_ids[edge_id]
                if (
                    not isinstance(event_ids, list)
                    or not event_ids
                    or any(not isinstance(value, str) for value in event_ids)
                    or len(event_ids) != len(set(event_ids))
                ):
                    raise ValueError(
                        "event camouflage edge/event proof contains invalid IDs"
                    )
                flattened_event_ids.extend(event_ids)
            parent_nodes = parent_evidence.graph.node_map
            runtime_nodes = evidence.graph.node_map
            source_nodes = source_evidence.graph.node_map
            expected_added_node_ids = {
                endpoint
                for edge_id in signed_added_edges
                for endpoint in (
                    runtime_edges[edge_id].head,
                    runtime_edges[edge_id].tail,
                )
                if endpoint not in parent_nodes
            }
            actual_added_node_ids = set(runtime_nodes) - set(parent_nodes)
            if (
                len(signed_added_edges)
                != len(set(signed_added_edges))
                or len(flattened_event_ids) != len(set(flattened_event_ids))
                or sorted(flattened_event_ids) != sorted(raw_selected_event_ids)
                or set(runtime_edges) - set(parent_edges) != set(signed_added_edges)
                or not set(parent_edges).issubset(runtime_edges)
                or any(runtime_edges[key] != value for key, value in parent_edges.items())
                or any(
                    key not in source_edges or runtime_edges[key] != source_edges[key]
                    for key in signed_added_edges
                )
                or not set(parent_nodes).issubset(runtime_nodes)
                or any(
                    runtime_nodes[key] != value for key, value in parent_nodes.items()
                )
                or actual_added_node_ids != expected_added_node_ids
                or any(
                    key not in source_nodes or runtime_nodes[key] != source_nodes[key]
                    for key in actual_added_node_ids
                )
            ):
                raise ValueError(
                    "runtime camouflage graph is not the exact signed benign-edge "
                    "extension of its parent"
                )
            if ground_truth.edge_labels is None or any(
                ground_truth.edge_labels.get(event_id) is not False
                for event_id in raw_selected_event_ids
            ):
                raise ValueError(
                    "derived ground truth must label every signed camouflage event "
                    "as benign"
                )
            if any(
                benign_ground_truth.edge_labels.get(event_id) is not False
                for event_id in raw_selected_event_ids
            ) or not set(raw_selected_event_ids).issubset(benign_truth_event_ids):
                raise ValueError(
                    "signed camouflage events lack independent benign labels"
                )
            runtime_simplified_edges = graph_edge_identifier_map(simplified.graph)
            if not set(signed_added_edges).issubset(runtime_simplified_edges):
                raise ValueError(
                    "a signed camouflage edge was removed by runtime simplification"
                )
        else:
            parent_provenance_graph_sha256 = provenance_graph_sha256

        partition = partitioner(simplified.graph, partition_config)
        parent_partition = partitioner(parent_simplified.graph, partition_config)
        if not isinstance(partition, PartitionResult) or not isinstance(
            parent_partition, PartitionResult
        ):
            raise TypeError("partitioner returned an invalid PartitionResult")
        if perturbation_payload is not None:
            if (
                perturbation_payload["parent_partition_sha256"]
                != _partition_membership_sha256(parent_partition)
                or perturbation_payload["result_partition_sha256"]
                != _partition_membership_sha256(partition)
            ):
                raise ValueError("event camouflage partition proof mismatch")
            perturbation_proof = {
                "application_sha256": perturbation_payload["application_sha256"],
                "benign_ground_truth_artifact_sha256": perturbation_payload[
                    "benign_ground_truth_artifact_sha256"
                ],
                "benign_ground_truth_sha256": perturbation_payload[
                    "benign_ground_truth_sha256"
                ],
                "format_version": perturbation_payload["format_version"],
                "parent_graph_sha256": perturbation_payload["parent_graph_sha256"],
                "parent_partition_sha256": perturbation_payload[
                    "parent_partition_sha256"
                ],
                "parent_runtime_graph_sha256": parent_provenance_graph_sha256,
                "result_graph_sha256": perturbation_payload["result_graph_sha256"],
                "result_partition_sha256": perturbation_payload[
                    "result_partition_sha256"
                ],
                "result_runtime_graph_sha256": provenance_graph_sha256,
                "selected_edge_event_ids": {
                    edge_id: list(raw_edge_event_ids[edge_id])
                    for edge_id in signed_added_edges
                },
                "selected_edge_ids": list(signed_added_edges),
                "selected_event_ids": list(
                    sorted(perturbation_payload["selected_event_ids"])
                ),
            }
        condition_sources = dict(extra_source_sha256 or {})
        if node_attributes_path is not None:
            node_attributes_sha256 = _file_sha256(Path(node_attributes_path))
            existing_node_attributes = condition_sources.get("node_attributes")
            if existing_node_attributes not in {None, node_attributes_sha256}:
                raise ValueError("conflicting node-attribute condition source hash")
            condition_sources["node_attributes"] = node_attributes_sha256
        if event_perturbation_path is not None:
            assert perturbation_parent_events_path is not None
            assert perturbation_source_events_path is not None
            assert benign_ground_truth_path is not None
            event_sources = {
                "benign_ground_truth": _file_sha256(
                    Path(benign_ground_truth_path)
                ),
                "event_perturbation": _file_sha256(Path(event_perturbation_path)),
                "perturbation_parent_events": _file_sha256(
                    Path(perturbation_parent_events_path)
                ),
                "perturbation_source_events": _file_sha256(
                    Path(perturbation_source_events_path)
                ),
            }
            for name, value in event_sources.items():
                if condition_sources.get(name) not in {None, value}:
                    raise ValueError(f"conflicting condition source SHA-256 for {name!r}")
                condition_sources[name] = value
        candidate_root_ids = partition_candidate_root_ids(
            graph=simplified.graph,
            partition=partition,
            partitioner_id=partitioner_id,
        )
        candidate_protocol_sha256 = condition_sources.get(
            "rq3_process_rooted_candidate"
        )
        if any(root_id is not None for root_id in candidate_root_ids):
            if not dynamic_condition:
                raise ValueError(
                    "process-root candidates require condition-derived graph pairs"
                )
            if candidate_protocol_sha256 is None:
                raise ValueError(
                    "process-root candidates require the signed reviewer-facing "
                    "candidate protocol config"
                )
        condition_sha256 = community_condition_sha256(
            events_sha256=events_sha256,
            reviewed_query_graph_sha256=reviewed_query_graph_sha256,
            effective_query_graph_sha256=effective_query_graph_sha256,
            query_artifact_sha256=query_artifact.artifact_sha256,
            graph_build_config=_graph_build_dict(graph_config),
            simplification=simplification_payload,
            partitioner_id=partitioner_id,
            partition_config=asdict(partition_config),
            partition=partition,
            parent_provenance_graph_sha256=parent_provenance_graph_sha256,
            provenance_graph_sha256=provenance_graph_sha256,
            condition_source_sha256=condition_sources,
            node_attributes=node_attributes,
        )
        expected_query_config_sha256 = condition_query_config_sha256(
            extractor_config_sha256=query_artifact.extractor_config_sha256,
            reviewed_query_graph_sha256=reviewed_query_graph_sha256,
            effective_query_graph_sha256=effective_query_graph_sha256,
            query_perturbation_sha256=condition_sources.get("query_perturbation"),
        )
        expected_labeling_config_sha256 = reviewed_labeling_config_sha256(
            query_artifact
        )
        static_labeling_config_sha256 = ReportContainmentConfig(
            containment_rule="all_annotated_nodes_and_edges",
            require_review_source_match=True,
        ).config_sha256
        if dynamic_condition and condition_contract != condition_sha256:
            raise ValueError(
                "derived ground-truth condition_contract differs from the actual "
                "query/graph/partition condition"
            )
        if dynamic_condition:
            truth_source_expectations = {
                "condition_graph_pairs": pairs.manifest.file_sha256,
                "condition_pair_split": _file_sha256(Path(pair_split_path)),
                "condition_contract": condition_sha256,
                "query_artifact": _file_sha256(Path(query_artifact_path)),
            }
            for name, expected in truth_source_expectations.items():
                if ground_truth.source_sha256.get(name) != expected:
                    raise ValueError(
                        f"derived ground truth binds a different {name!r} input"
                    )
            for name in ("domain_template", "source_pairs", "source_split"):
                if ground_truth.source_sha256[name] != condition_sources.get(name):
                    raise ValueError(
                        f"derived ground truth and condition disagree on {name!r}"
                    )
        for pair in selected:
            expected_candidate_parent = (
                provenance_graph_sha256
                if dynamic_condition or binding_mode == "exact"
                else parent_provenance_graph_sha256
            )
            if pair.manifest.candidate_parent_graph_sha256 != expected_candidate_parent:
                raise ValueError(
                    f"graph pair {pair.manifest.pair_id!r} binds a different "
                    "provenance graph"
                )
            if dynamic_condition and (
                pair.manifest.query_config_sha256
                != expected_query_config_sha256
                or pair.manifest.labeling_config_sha256
                != expected_labeling_config_sha256
            ):
                raise ValueError(
                    f"graph pair {pair.manifest.pair_id!r} binds a different "
                    "condition configuration"
                )
            if not dynamic_condition and (
                pair.manifest.query_config_sha256
                != query_artifact.extractor_config_sha256
                or pair.manifest.labeling_config_sha256
                != static_labeling_config_sha256
            ):
                raise ValueError(
                    f"static graph pair {pair.manifest.pair_id!r} binds a different "
                    "query extractor configuration"
                )
        candidate_by_hash: Dict[str, list] = {}
        for pair in selected:
            candidate_by_hash.setdefault(pair.manifest.candidate_graph_sha256, []).append(pair)
        candidate_by_id = {pair.manifest.pair_id: pair for pair in selected}
        bindings = []
        used_pair_ids = set()
        covered_added_edges = set()
        runtime_membership = (
            partition.membership if perturbation_payload is not None else {}
        )
        for community_id, node_ids in enumerate(partition.communities):
            candidate_root_id = candidate_root_ids[community_id]
            community = induced_community_subgraph(simplified, node_ids).graph
            community_sha = canonical_graph_sha256(community)
            selected_parent_nodes = set(node_ids).intersection(
                parent_simplified.graph.node_map
            )
            ancestor = CanonicalGraph(
                nodes=tuple(
                    node
                    for node in parent_simplified.graph.nodes
                    if node.id in selected_parent_nodes
                ),
                edges=tuple(
                    edge
                    for edge in parent_simplified.graph.edges
                    if edge.head in selected_parent_nodes
                    and edge.tail in selected_parent_nodes
                ),
            )
            ancestor_sha = canonical_graph_sha256(ancestor)
            if dynamic_condition:
                expected_pair_id = condition_pair_id(
                    scenario_id=ground_truth.scenario_id,
                    condition_sha256=condition_sha256,
                    community_id=community_id,
                    candidate_root_id=candidate_root_id,
                )
                matched = candidate_by_id.get(expected_pair_id)
                matches = [] if matched is None else [matched]
            else:
                candidate_match_sha = (
                    community_sha if binding_mode == "exact" else ancestor_sha
                )
                matches = candidate_by_hash.get(candidate_match_sha, [])
            if len(matches) != 1:
                raise ValueError(
                    f"community {community_id} has {len(matches)} exact runtime "
                    "graph-pair bindings"
                )
            pair = matches[0]
            if tuple(sorted(node.id for node in pair.candidate_graph.nodes)) != tuple(
                sorted(node_ids)
            ):
                raise ValueError("candidate graph node set differs from its community")
            if pair.manifest.pair_id in used_pair_ids:
                raise ValueError("one graph pair matched multiple communities")
            if dynamic_condition:
                expected_candidate_config_sha256 = community_candidate_config_sha256(
                    condition_sha256=condition_sha256,
                    community_id=community_id,
                    node_ids=tuple(node_ids),
                    community_graph_sha256=community_sha,
                    candidate_root_id=candidate_root_id,
                    candidate_protocol_sha256=(
                        candidate_protocol_sha256
                        if candidate_root_id is not None
                        else None
                    ),
                )
                if (
                    pair.manifest.pair_id != expected_pair_id
                    or pair.manifest.candidate_config_sha256
                    != expected_candidate_config_sha256
                ):
                    raise ValueError(
                        f"community {community_id} graph pair does not bind its "
                        "complete condition hash"
                    )
            ancestor_edges = graph_edge_identifier_map(ancestor)
            community_edges = graph_edge_identifier_map(community)
            if not set(ancestor_edges).issubset(community_edges) or any(
                community_edges[key] != value
                for key, value in ancestor_edges.items()
            ):
                raise ValueError("runtime community changed an ancestor edge")
            added_edge_ids = tuple(
                sorted(set(community_edges) - set(ancestor_edges))
            )
            if not set(added_edge_ids).issubset(signed_added_edges):
                raise ValueError(
                    "runtime community contains an unsigned camouflage edge"
                )
            covered_added_edges.update(added_edge_ids)
            used_pair_ids.add(pair.manifest.pair_id)
            bindings.append(
                CommunityPairBinding(
                    community_id=community_id,
                    node_ids=tuple(sorted(node_ids)),
                    community_graph_sha256=community_sha,
                    community_fingerprint=canonical_graph_fingerprint(community),
                    ancestor_graph_sha256=ancestor_sha,
                    added_edge_ids=added_edge_ids,
                    pair_id=pair.manifest.pair_id,
                    pair_sha256=pair.pair_sha256,
                    label=pair.manifest.label,
                    candidate_source_sha256=pair.manifest.candidate_source_sha256,
                    candidate_root_id=candidate_root_id,
                )
            )
        if covered_added_edges != set(signed_added_edges):
            inter_community_edge_ids = tuple(
                sorted(set(signed_added_edges) - covered_added_edges)
            )
            if any(
                runtime_membership.get(provenance_edge.head)
                == runtime_membership.get(provenance_edge.tail)
                for edge_id in inter_community_edge_ids
                for provenance_edge in [
                    graph_edge_identifier_map(simplified.graph)[edge_id]
                ]
            ):
                raise ValueError(
                    "an uncovered camouflage edge is not inter-community"
                )
        else:
            inter_community_edge_ids = tuple()
        if perturbation_proof is not None:
            perturbation_proof = {
                **perturbation_proof,
                "inter_community_edge_ids": list(inter_community_edge_ids),
            }
        if used_pair_ids != set(expected_labels):
            unused = sorted(set(expected_labels) - used_pair_ids)
            raise ValueError(f"ground-truth graph pairs do not map to communities: {unused}")

        sources = {
            "audit_events": events_sha256,
            "graph_pairs": pairs.manifest.file_sha256,
            "ground_truth": _file_sha256(Path(ground_truth_path)),
            "pair_split": _file_sha256(Path(pair_split_path)),
            "query_artifact": _file_sha256(Path(query_artifact_path)),
        }
        if event_perturbation_path is not None:
            assert perturbation_parent_events_path is not None
            assert perturbation_source_events_path is not None
            assert benign_ground_truth_path is not None
            sources.update(
                {
                    "benign_ground_truth": _file_sha256(
                        Path(benign_ground_truth_path)
                    ),
                    "event_perturbation": _file_sha256(
                        Path(event_perturbation_path)
                    ),
                    "perturbation_parent_events": _file_sha256(
                        Path(perturbation_parent_events_path)
                    ),
                    "perturbation_source_events": _file_sha256(
                        Path(perturbation_source_events_path)
                    ),
                }
            )
        if node_attributes_path is not None:
            sources["node_attributes"] = _file_sha256(Path(node_attributes_path))
        if extra_source_sha256:
            for name, value in extra_source_sha256.items():
                if name in sources and sources[name] != value:
                    raise ValueError(f"conflicting source SHA-256 for {name!r}")
                sources[name] = value
        if dynamic_condition:
            sources.update(
                {
                    "condition_contract": condition_sha256,
                    "condition_graph_pairs": pairs.manifest.file_sha256,
                    "condition_pair_split": _file_sha256(Path(pair_split_path)),
                }
            )
        return CommunityPairMapArtifact(
            scenario_id=ground_truth.scenario_id,
            dataset_id=ground_truth.dataset_id,
            binding_mode=binding_mode,
            source_sha256=sources,
            query_artifact_sha256=query_artifact.artifact_sha256,
            reviewed_query_graph_sha256=reviewed_query_graph_sha256,
            query_graph_sha256=effective_query_graph_sha256,
            query_fingerprint=canonical_graph_fingerprint(query_graph),
            ground_truth_sha256=ground_truth.artifact_sha256,
            graph_pair_file_sha256=pairs.manifest.file_sha256,
            graph_build_config=_graph_build_dict(graph_config),
            simplification=simplification_payload,
            partitioner_id=partitioner_id,
            partition_config=asdict(partition_config),
            perturbation=perturbation_proof,
            parent_provenance_graph_sha256=parent_provenance_graph_sha256,
            provenance_graph_sha256=provenance_graph_sha256,
            provenance_fingerprint=canonical_graph_fingerprint(simplified.graph),
            partition_sha256=partition_result_sha256(partition),
            bindings=tuple(bindings),
        )
    finally:
        if evidence.external_store is not None:
            evidence.external_store.close()
        if parent_evidence is not None and parent_evidence.external_store is not None:
            parent_evidence.external_store.close()
        if source_evidence is not None and source_evidence.external_store is not None:
            source_evidence.external_store.close()


def validate_community_pair_map_for_hunt(
    artifact: CommunityPairMapArtifact,
    result: HuntResult,
    ground_truth: GroundTruthArtifact,
    *,
    graph_pairs_path: Path,
    pair_split_path: Path,
) -> Mapping[int, str]:
    """Validate every producer parent against the current in-memory hunt."""

    if not isinstance(artifact, CommunityPairMapArtifact):
        raise TypeError("artifact must be a CommunityPairMapArtifact")
    if not isinstance(result, HuntResult):
        raise TypeError("result must be a HuntResult")
    if not isinstance(ground_truth, GroundTruthArtifact):
        raise TypeError("ground_truth must be a GroundTruthArtifact")
    if (artifact.scenario_id, artifact.dataset_id) != (
        ground_truth.scenario_id,
        ground_truth.dataset_id,
    ):
        raise ValueError("community-pair artifact belongs to another scenario")
    if artifact.ground_truth_sha256 != ground_truth.artifact_sha256:
        raise ValueError("community-pair artifact binds different ground truth")
    if ground_truth.graph_pair_labels is None:
        raise ValueError("ground truth lacks graph-pair labels")
    labels = {row.pair_id: row.label for row in artifact.bindings}
    if labels != dict(ground_truth.graph_pair_labels):
        raise ValueError("community-pair labels differ from ground truth")

    pairs = load_graph_pair_jsonl(graph_pairs_path)
    split = load_pair_split_manifest(pair_split_path)
    validate_pair_split(pairs, split)
    if pairs.manifest.file_sha256 != artifact.graph_pair_file_sha256:
        raise ValueError("community-pair artifact binds a different graph-pair file")
    if _file_sha256(Path(pair_split_path)) != artifact.source_sha256["pair_split"]:
        raise ValueError("community-pair artifact binds a different pair split")
    pair_by_id = {pair.manifest.pair_id: pair for pair in pairs.pairs}
    if set(pair_by_id).intersection(labels) != set(labels):
        raise ValueError("graph-pair file lacks a community-bound pair record")
    if {pair_by_id[pair_id].pair_sha256 for pair_id in labels} != set(
        split.test_pair_sha256
    ):
        raise ValueError("community-bound graph pairs differ from the test split")
    dynamic_condition = "condition_contract" in artifact.source_sha256
    for binding in artifact.bindings:
        pair = pair_by_id[binding.pair_id]
        expected_candidate_source = (
            artifact.source_sha256["audit_events"]
            if dynamic_condition or artifact.binding_mode == "exact"
            else artifact.source_sha256["perturbation_parent_events"]
        )
        expected_candidate_graph = (
            binding.community_graph_sha256
            if dynamic_condition or artifact.binding_mode == "exact"
            else binding.ancestor_graph_sha256
        )
        expected_candidate_parent = (
            artifact.provenance_graph_sha256
            if dynamic_condition or artifact.binding_mode == "exact"
            else artifact.parent_provenance_graph_sha256
        )
        expected_pair_query = (
            artifact.query_graph_sha256
            if dynamic_condition
            else artifact.reviewed_query_graph_sha256
        )
        if (
            pair.pair_sha256 != binding.pair_sha256
            or pair.manifest.label is not binding.label
            or pair.manifest.candidate_graph_sha256
            != expected_candidate_graph
            or pair.manifest.candidate_source_sha256
            != binding.candidate_source_sha256
            or pair.manifest.candidate_source_sha256
            != expected_candidate_source
            or pair.manifest.candidate_parent_graph_sha256
            != expected_candidate_parent
            or pair.manifest.query_graph_sha256
            != expected_pair_query
            or pair.manifest.query_parent_graph_sha256
            != artifact.reviewed_query_graph_sha256
            or pair.manifest.query_artifact_sha256
            != artifact.query_artifact_sha256
            or tuple(sorted(node.id for node in pair.candidate_graph.nodes))
            != binding.node_ids
        ):
            raise ValueError(
                f"community binding differs from graph-pair record {binding.pair_id!r}"
            )

    manifest = result.manifest
    if artifact.query_fingerprint != manifest.query_fingerprint:
        raise ValueError("community-pair query fingerprint differs from hunt")
    if artifact.provenance_fingerprint != manifest.provenance_fingerprint:
        raise ValueError("community-pair provenance fingerprint differs from hunt")
    if dict(artifact.partition_config) != dict(manifest.partition_config):
        raise ValueError("community-pair partition configuration differs from hunt")
    if artifact.partition_sha256 != partition_result_sha256(result.partition):
        raise ValueError("community-pair partition result differs from hunt")
    for source_name, manifest_name in (
        ("audit_events", "audit_events"),
        ("graph_pairs", "graph_pairs"),
        ("pair_split", "pair_split"),
        ("ground_truth", "ground_truth"),
        ("query_artifact", "query_artifact"),
    ):
        if artifact.source_sha256[source_name] != manifest.asset_sha256.get(manifest_name):
            raise ValueError(f"community-pair {source_name} source differs from hunt")
    for source_name in (
        "node_attributes",
        "rq3_ablation_registry",
        "rq3_process_rooted_candidate",
    ):
        source_sha256 = artifact.source_sha256.get(source_name)
        if source_sha256 is not None and source_sha256 != manifest.asset_sha256.get(
            source_name
        ):
            raise ValueError(f"community-pair {source_name} source differs from hunt")
    perturbation_sha256 = artifact.source_sha256.get("query_perturbation")
    if perturbation_sha256 is not None and perturbation_sha256 != manifest.asset_sha256.get(
        "perturbation_artifact"
    ):
        raise ValueError("community-pair query perturbation source differs from hunt")
    if artifact.binding_mode == "signed_benign_camouflage":
        for source_name, manifest_name in (
            ("benign_ground_truth", "perturbation_benign_ground_truth"),
            ("event_perturbation", "perturbation_artifact"),
            ("perturbation_parent_events", "perturbation_parent_events"),
            ("perturbation_source_events", "perturbation_source_events"),
        ):
            if artifact.source_sha256[source_name] != manifest.asset_sha256.get(
                manifest_name
            ):
                raise ValueError(
                    f"community-pair {source_name} source differs from hunt"
                )
    hunt_simplification = dict(manifest.simplification)
    comparable_simplification = {
        "config": hunt_simplification.get("config"),
        "enabled": hunt_simplification.get("enabled"),
        "manifest": hunt_simplification.get("manifest"),
    }
    if dict(artifact.simplification) != comparable_simplification:
        raise ValueError("community-pair simplification result differs from hunt")

    if len(artifact.bindings) != len(result.partition.communities):
        raise ValueError("community-pair artifact does not cover the hunt partition")
    hunt_communities = {community.community_id: community for community in result.communities}
    for binding, nodes in zip(artifact.bindings, result.partition.communities):
        if binding.node_ids != tuple(sorted(nodes)):
            raise ValueError("community-pair node set differs from hunt partition")
        emitted = hunt_communities.get(binding.community_id)
        if emitted is not None:
            if emitted.node_ids != binding.node_ids:
                raise ValueError("hunt community nodes differ from partition binding")
            if emitted.graph_fingerprint != binding.community_fingerprint:
                raise ValueError("community graph fingerprint differs from hunt")
    return artifact.pair_id_by_community


def write_community_pair_map(
    artifact: CommunityPairMapArtifact, output_path: Path
) -> None:
    if not isinstance(artifact, CommunityPairMapArtifact):
        raise TypeError("artifact must be a CommunityPairMapArtifact")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(artifact.to_json() + "\n", encoding="utf-8")


__all__ = [
    "CommunityPairBinding",
    "CommunityPairMapArtifact",
    "community_candidate_config_sha256",
    "community_condition_sha256",
    "condition_pair_id",
    "condition_query_config_sha256",
    "materialize_community_pair_map",
    "partition_result_dict",
    "partition_candidate_root_ids",
    "partition_result_sha256",
    "reviewed_annotation_sha256",
    "reviewed_labeling_config_sha256",
    "validate_community_pair_map_for_hunt",
    "write_community_pair_map",
]
