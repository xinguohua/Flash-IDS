"""Deterministic graph-pair construction and paper-aligned labels.

Benign-derived pairs are sampled independently with connected breadth-first
traversal and labeled with directed, typed VF2.  Report-derived pairs use the
three-reviewer consensus stored in :mod:`attackweaver.query`; code never
invents a missing annotation or silently substitutes a graph-matching label.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, ClassVar, Literal, Mapping, Optional, Sequence, Tuple

import networkx as nx
from networkx.algorithms import isomorphism

from .graph import CanonicalEdge, CanonicalGraph, CanonicalTriple
from .query import (
    QueryGraphArtifact,
    canonical_graph_dict,
    canonical_graph_from_dict,
    canonical_graph_sha256,
    canonical_json_sha256,
    require_sha256,
)


TraversalMode = Literal["weak", "out", "in"]
NeighborOrder = Literal["lexicographic", "seeded"]
SubgraphSemantics = Literal["induced", "monomorphic"]
PairKind = Literal["benign_derived", "report_derived"]


def _nonempty_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text")
    return value.strip()


def _exact_keys(
    payload: Mapping[str, Any], expected: Sequence[str], artifact_name: str
) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{artifact_name} must be a JSON object")
    actual = set(payload)
    required = set(expected)
    if actual != required:
        raise ValueError(
            f"invalid {artifact_name} keys; "
            f"missing={sorted(required - actual)}, extra={sorted(actual - required)}"
        )


@dataclass(frozen=True)
class BFSSubgraphConfig:
    """Every choice needed for deterministic connected BFS sampling.

    ``start_node_id=None`` explicitly requests seeded root selection.  Edges
    are always induced over the visited nodes; callers must state that policy
    so a manifest cannot hide a tree-versus-induced choice.
    """

    target_size: int
    seed: int
    start_node_id: Optional[str]
    traversal: TraversalMode
    neighbor_order: NeighborOrder
    edge_policy: Literal["induced"]

    def __post_init__(self) -> None:
        if (
            isinstance(self.target_size, bool)
            or not isinstance(self.target_size, int)
            or self.target_size <= 0
        ):
            raise ValueError("target_size must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be an explicit non-negative integer")
        if self.start_node_id is not None:
            object.__setattr__(
                self,
                "start_node_id",
                _nonempty_text(self.start_node_id, "start_node_id"),
            )
        if self.traversal not in {"weak", "out", "in"}:
            raise ValueError("traversal must be 'weak', 'out', or 'in'")
        if self.neighbor_order not in {"lexicographic", "seeded"}:
            raise ValueError("neighbor_order must be 'lexicographic' or 'seeded'")
        if self.edge_policy != "induced":
            raise ValueError("the release supports only explicit induced-edge sampling")

    def to_dict(self) -> dict[str, object]:
        return {
            "edge_policy": self.edge_policy,
            "neighbor_order": self.neighbor_order,
            "seed": self.seed,
            "start_node_id": self.start_node_id,
            "target_size": self.target_size,
            "traversal": self.traversal,
        }

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(
            {"format_version": "attackweaver-bfs-config-v1", **self.to_dict()}
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BFSSubgraphConfig":
        _exact_keys(
            payload,
            (
                "edge_policy",
                "neighbor_order",
                "seed",
                "start_node_id",
                "target_size",
                "traversal",
            ),
            "BFS config",
        )
        return cls(
            target_size=payload["target_size"],
            seed=payload["seed"],
            start_node_id=payload["start_node_id"],
            traversal=payload["traversal"],
            neighbor_order=payload["neighbor_order"],
            edge_policy=payload["edge_policy"],
        )


def _seed_rank(seed: int, *parts: str) -> bytes:
    payload = "\x1f".join((str(seed),) + tuple(parts)).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _adjacency(graph: CanonicalGraph, traversal: TraversalMode) -> dict[str, set[str]]:
    adjacency = {node.id: set() for node in graph.nodes}
    for edge in graph.edges:
        if traversal in {"weak", "out"}:
            adjacency[edge.head].add(edge.tail)
        if traversal in {"weak", "in"}:
            adjacency[edge.tail].add(edge.head)
    return adjacency


def _ordered_neighbors(
    neighbors: set[str],
    *,
    config: BFSSubgraphConfig,
    root_id: str,
    current_id: str,
) -> list[str]:
    if config.neighbor_order == "lexicographic":
        return sorted(neighbors)
    return sorted(
        neighbors,
        key=lambda node_id: (
            _seed_rank(config.seed, "neighbor", root_id, current_id, node_id),
            node_id,
        ),
    )


def _bfs_nodes(
    adjacency: Mapping[str, set[str]], root_id: str, config: BFSSubgraphConfig
) -> Tuple[str, ...]:
    selected = []
    seen = {root_id}
    queue = [root_id]
    cursor = 0
    while cursor < len(queue) and len(selected) < config.target_size:
        current = queue[cursor]
        cursor += 1
        selected.append(current)
        for neighbor in _ordered_neighbors(
            adjacency[current], config=config, root_id=root_id, current_id=current
        ):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return tuple(selected)


def sample_connected_bfs_subgraph(
    graph: CanonicalGraph, config: BFSSubgraphConfig
) -> CanonicalGraph:
    """Sample exactly ``target_size`` traversal-connected nodes and induce edges."""

    if not isinstance(graph, CanonicalGraph):
        raise TypeError("graph must be a CanonicalGraph")
    if not isinstance(config, BFSSubgraphConfig):
        raise TypeError("config must be a BFSSubgraphConfig")
    if not graph.nodes:
        raise ValueError("cannot sample an empty graph")
    if config.target_size > len(graph.nodes):
        raise ValueError("target_size exceeds the number of graph nodes")
    node_ids = {node.id for node in graph.nodes}
    if config.start_node_id is not None and config.start_node_id not in node_ids:
        raise ValueError("start_node_id is absent from the source graph")

    adjacency = _adjacency(graph, config.traversal)
    if config.start_node_id is None:
        roots = sorted(
            node_ids,
            key=lambda node_id: (
                _seed_rank(config.seed, "root", node_id),
                node_id,
            ),
        )
    else:
        roots = [config.start_node_id]

    selected: Tuple[str, ...] = ()
    chosen_root = None
    for root_id in roots:
        candidate = _bfs_nodes(adjacency, root_id, config)
        if len(candidate) == config.target_size:
            selected = candidate
            chosen_root = root_id
            break
    if chosen_root is None:
        if config.start_node_id is None:
            raise ValueError(
                "no traversal-connected component can satisfy target_size"
            )
        raise ValueError("the configured start node cannot reach target_size nodes")

    selected_set = set(selected)
    nodes = tuple(sorted(
        (node for node in graph.nodes if node.id in selected_set),
        key=lambda node: node.id,
    ))
    edges = tuple(sorted(
        (
            edge
            for edge in graph.edges
            if edge.head in selected_set and edge.tail in selected_set
        ),
        key=lambda edge: (edge.head, edge.relation, edge.tail),
    ))
    sampled = CanonicalGraph(nodes=nodes, edges=edges)
    if len(sampled.nodes) != config.target_size:
        raise RuntimeError("BFS sampling failed its exact-size postcondition")
    return sampled


# Concise discoverable alias.
sample_bfs_subgraph = sample_connected_bfs_subgraph


@dataclass(frozen=True)
class VF2LabelConfig:
    """Directed VF2 protocol required for benign-derived pair labels."""

    subgraph_semantics: SubgraphSemantics
    node_label: Literal["type"]
    edge_label: Literal["relation"]
    respect_direction: Literal[True]

    def __post_init__(self) -> None:
        if self.subgraph_semantics not in {"induced", "monomorphic"}:
            raise ValueError("subgraph_semantics must be induced or monomorphic")
        if self.node_label != "type" or self.edge_label != "relation":
            raise ValueError("the paper protocol labels nodes by type and edges by relation")
        if self.respect_direction is not True:
            raise ValueError("VF2 labels must preserve audit-event direction")

    def to_dict(self) -> dict[str, object]:
        return {
            "edge_label": self.edge_label,
            "node_label": self.node_label,
            "respect_direction": self.respect_direction,
            "subgraph_semantics": self.subgraph_semantics,
        }

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(
            {"format_version": "attackweaver-vf2-config-v1", **self.to_dict()}
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "VF2LabelConfig":
        _exact_keys(
            payload,
            ("edge_label", "node_label", "respect_direction", "subgraph_semantics"),
            "VF2 config",
        )
        return cls(
            subgraph_semantics=payload["subgraph_semantics"],
            node_label=payload["node_label"],
            edge_label=payload["edge_label"],
            respect_direction=payload["respect_direction"],
        )


def to_vf2_multidigraph(graph: CanonicalGraph) -> nx.MultiDiGraph:
    """Encode only the node/edge labels stated by the manuscript."""

    if not isinstance(graph, CanonicalGraph):
        raise TypeError("graph must be a CanonicalGraph")
    converted = nx.MultiDiGraph()
    for node in graph.nodes:
        converted.add_node(node.id, type=node.type.value)
    for edge in graph.edges:
        converted.add_edge(edge.head, edge.tail, key=edge.relation, relation=edge.relation)
    return converted


def vf2_subgraph_label(
    query: CanonicalGraph,
    candidate: CanonicalGraph,
    config: VF2LabelConfig,
) -> bool:
    """Return whether ``query`` occurs in ``candidate`` under typed directed VF2."""

    if not isinstance(config, VF2LabelConfig):
        raise TypeError("config must be a VF2LabelConfig")
    query_nx = to_vf2_multidigraph(query)
    candidate_nx = to_vf2_multidigraph(candidate)
    node_match = isomorphism.categorical_node_match("type", None)
    def relation_labels(attributes: Mapping[object, Mapping[str, object]]) -> set[object]:
        return {edge_attributes.get("relation") for edge_attributes in attributes.values()}

    def edge_match(
        candidate_attributes: Mapping[object, Mapping[str, object]],
        query_attributes: Mapping[object, Mapping[str, object]],
    ) -> bool:
        candidate_relations = relation_labels(candidate_attributes)
        query_relations = relation_labels(query_attributes)
        if None in candidate_relations or None in query_relations:
            return False
        if config.subgraph_semantics == "monomorphic":
            return query_relations.issubset(candidate_relations)
        return candidate_relations == query_relations

    matcher = isomorphism.MultiDiGraphMatcher(
        candidate_nx,
        query_nx,
        node_match=node_match,
        edge_match=edge_match,
    )
    if config.subgraph_semantics == "induced":
        return bool(matcher.subgraph_is_isomorphic())
    return bool(matcher.subgraph_is_monomorphic())


# Concise discoverable alias.
vf2_label = vf2_subgraph_label


@dataclass(frozen=True)
class ReportContainmentConfig:
    """Explicit report-pair label rule from the expert annotation."""

    containment_rule: Literal["all_annotated_nodes_and_edges"]
    require_review_source_match: Literal[True]

    def __post_init__(self) -> None:
        if self.containment_rule != "all_annotated_nodes_and_edges":
            raise ValueError("unsupported report-pair containment rule")
        if self.require_review_source_match is not True:
            raise ValueError("report pairs must match the reviewed audit source")

    def to_dict(self) -> dict[str, object]:
        return {
            "containment_rule": self.containment_rule,
            "require_review_source_match": self.require_review_source_match,
        }

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(
            {
                "format_version": "attackweaver-report-label-config-v1",
                **self.to_dict(),
            }
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReportContainmentConfig":
        _exact_keys(
            payload,
            ("containment_rule", "require_review_source_match"),
            "report containment config",
        )
        return cls(
            containment_rule=payload["containment_rule"],
            require_review_source_match=payload["require_review_source_match"],
        )


@dataclass(frozen=True)
class GraphPairManifest:
    """Tamper-evident source, graph, and configuration lineage for one pair."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-graph-pair-manifest-v1"

    pair_id: str
    pair_kind: PairKind
    label: bool
    query_source_id: str
    query_source_sha256: str
    candidate_source_id: str
    candidate_source_sha256: str
    query_parent_graph_sha256: str
    candidate_parent_graph_sha256: str
    query_graph_sha256: str
    candidate_graph_sha256: str
    query_config_sha256: str
    candidate_config_sha256: str
    labeling_config_sha256: str
    query_artifact_sha256: Optional[str]
    review_consensus_sha256: Optional[str]
    annotation_sha256: Optional[str]

    def __post_init__(self) -> None:
        for field_name in ("pair_id", "query_source_id", "candidate_source_id"):
            object.__setattr__(
                self, field_name, _nonempty_text(getattr(self, field_name), field_name)
            )
        if self.pair_kind not in {"benign_derived", "report_derived"}:
            raise ValueError("pair_kind must be benign_derived or report_derived")
        if not isinstance(self.label, bool):
            raise ValueError("label must be boolean")
        required_hashes = (
            "query_source_sha256",
            "candidate_source_sha256",
            "query_parent_graph_sha256",
            "candidate_parent_graph_sha256",
            "query_graph_sha256",
            "candidate_graph_sha256",
            "query_config_sha256",
            "candidate_config_sha256",
            "labeling_config_sha256",
        )
        for field_name in required_hashes:
            object.__setattr__(
                self, field_name, require_sha256(getattr(self, field_name), field_name)
            )
        optional_hashes = (
            "query_artifact_sha256",
            "review_consensus_sha256",
            "annotation_sha256",
        )
        for field_name in optional_hashes:
            value = getattr(self, field_name)
            if value is not None:
                object.__setattr__(self, field_name, require_sha256(value, field_name))
        report_fields = tuple(getattr(self, name) for name in optional_hashes)
        if self.pair_kind == "benign_derived" and any(
            value is not None for value in report_fields
        ):
            raise ValueError("benign-derived manifests cannot claim expert annotations")
        if self.pair_kind == "report_derived" and any(
            value is None for value in report_fields
        ):
            raise ValueError("report-derived manifests require artifact and review hashes")

    def _content_dict(self) -> dict[str, object]:
        return {
            "annotation_sha256": self.annotation_sha256,
            "candidate_config_sha256": self.candidate_config_sha256,
            "candidate_graph_sha256": self.candidate_graph_sha256,
            "candidate_parent_graph_sha256": self.candidate_parent_graph_sha256,
            "candidate_source_id": self.candidate_source_id,
            "candidate_source_sha256": self.candidate_source_sha256,
            "format_version": self.FORMAT_VERSION,
            "label": self.label,
            "labeling_config_sha256": self.labeling_config_sha256,
            "pair_id": self.pair_id,
            "pair_kind": self.pair_kind,
            "query_artifact_sha256": self.query_artifact_sha256,
            "query_config_sha256": self.query_config_sha256,
            "query_graph_sha256": self.query_graph_sha256,
            "query_parent_graph_sha256": self.query_parent_graph_sha256,
            "query_source_id": self.query_source_id,
            "query_source_sha256": self.query_source_sha256,
            "review_consensus_sha256": self.review_consensus_sha256,
        }

    @property
    def manifest_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GraphPairManifest":
        expected = (
            "annotation_sha256",
            "candidate_config_sha256",
            "candidate_graph_sha256",
            "candidate_parent_graph_sha256",
            "candidate_source_id",
            "candidate_source_sha256",
            "format_version",
            "label",
            "labeling_config_sha256",
            "manifest_sha256",
            "pair_id",
            "pair_kind",
            "query_artifact_sha256",
            "query_config_sha256",
            "query_graph_sha256",
            "query_parent_graph_sha256",
            "query_source_id",
            "query_source_sha256",
            "review_consensus_sha256",
        )
        _exact_keys(payload, expected, "graph-pair manifest")
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported graph-pair manifest format_version")
        manifest = cls(
            pair_id=payload["pair_id"],
            pair_kind=payload["pair_kind"],
            label=payload["label"],
            query_source_id=payload["query_source_id"],
            query_source_sha256=payload["query_source_sha256"],
            candidate_source_id=payload["candidate_source_id"],
            candidate_source_sha256=payload["candidate_source_sha256"],
            query_parent_graph_sha256=payload["query_parent_graph_sha256"],
            candidate_parent_graph_sha256=payload["candidate_parent_graph_sha256"],
            query_graph_sha256=payload["query_graph_sha256"],
            candidate_graph_sha256=payload["candidate_graph_sha256"],
            query_config_sha256=payload["query_config_sha256"],
            candidate_config_sha256=payload["candidate_config_sha256"],
            labeling_config_sha256=payload["labeling_config_sha256"],
            query_artifact_sha256=payload["query_artifact_sha256"],
            review_consensus_sha256=payload["review_consensus_sha256"],
            annotation_sha256=payload["annotation_sha256"],
        )
        if payload["manifest_sha256"] != manifest.manifest_sha256:
            raise ValueError("manifest_sha256 does not match graph-pair manifest")
        if manifest.to_dict() != dict(payload):
            raise ValueError("graph-pair manifest is not canonical")
        return manifest


@dataclass(frozen=True)
class GraphPairArtifact:
    """The two concrete graphs plus their validated construction manifest."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-graph-pair-v1"

    query_graph: CanonicalGraph
    candidate_graph: CanonicalGraph
    manifest: GraphPairManifest

    def __post_init__(self) -> None:
        if not isinstance(self.query_graph, CanonicalGraph) or not isinstance(
            self.candidate_graph, CanonicalGraph
        ):
            raise TypeError("graph pair members must be CanonicalGraph values")
        if not isinstance(self.manifest, GraphPairManifest):
            raise TypeError("manifest must be a GraphPairManifest")
        if canonical_graph_sha256(self.query_graph) != self.manifest.query_graph_sha256:
            raise ValueError("query graph does not match graph-pair manifest")
        if (
            canonical_graph_sha256(self.candidate_graph)
            != self.manifest.candidate_graph_sha256
        ):
            raise ValueError("candidate graph does not match graph-pair manifest")

    def _content_dict(self) -> dict[str, object]:
        return {
            "candidate_graph": canonical_graph_dict(self.candidate_graph),
            "format_version": self.FORMAT_VERSION,
            "manifest": self.manifest.to_dict(),
            "query_graph": canonical_graph_dict(self.query_graph),
        }

    @property
    def pair_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["pair_sha256"] = self.pair_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GraphPairArtifact":
        expected = (
            "candidate_graph",
            "format_version",
            "manifest",
            "pair_sha256",
            "query_graph",
        )
        _exact_keys(payload, expected, "graph-pair artifact")
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported graph-pair format_version")
        if not isinstance(payload["manifest"], Mapping):
            raise ValueError("graph-pair manifest must be a JSON object")
        pair = cls(
            query_graph=canonical_graph_from_dict(payload["query_graph"]),
            candidate_graph=canonical_graph_from_dict(payload["candidate_graph"]),
            manifest=GraphPairManifest.from_dict(payload["manifest"]),
        )
        if payload["pair_sha256"] != pair.pair_sha256:
            raise ValueError("pair_sha256 does not match graph-pair artifact")
        if pair.to_dict() != dict(payload):
            raise ValueError("graph-pair artifact is not canonical")
        return pair


# A short alias for training/evaluation code.
GraphPair = GraphPairArtifact


def _source_args(source_id: str, source_sha256: str) -> tuple[str, str]:
    return (
        _nonempty_text(source_id, "source_id"),
        require_sha256(source_sha256, "source_sha256"),
    )


def build_benign_graph_pair(
    *,
    pair_id: str,
    query_source_graph: CanonicalGraph,
    query_source_id: str,
    query_source_sha256: str,
    candidate_source_graph: CanonicalGraph,
    candidate_source_id: str,
    candidate_source_sha256: str,
    query_sampling: BFSSubgraphConfig,
    candidate_sampling: BFSSubgraphConfig,
    labeling: VF2LabelConfig,
) -> GraphPairArtifact:
    """Independently sample and VF2-label one benign-derived graph pair."""

    query_id, query_hash = _source_args(query_source_id, query_source_sha256)
    candidate_id, candidate_hash = _source_args(
        candidate_source_id, candidate_source_sha256
    )
    query = sample_connected_bfs_subgraph(query_source_graph, query_sampling)
    candidate = sample_connected_bfs_subgraph(
        candidate_source_graph, candidate_sampling
    )
    label = vf2_subgraph_label(query, candidate, labeling)
    manifest = GraphPairManifest(
        pair_id=pair_id,
        pair_kind="benign_derived",
        label=label,
        query_source_id=query_id,
        query_source_sha256=query_hash,
        candidate_source_id=candidate_id,
        candidate_source_sha256=candidate_hash,
        query_parent_graph_sha256=canonical_graph_sha256(query_source_graph),
        candidate_parent_graph_sha256=canonical_graph_sha256(candidate_source_graph),
        query_graph_sha256=canonical_graph_sha256(query),
        candidate_graph_sha256=canonical_graph_sha256(candidate),
        query_config_sha256=query_sampling.config_sha256,
        candidate_config_sha256=candidate_sampling.config_sha256,
        labeling_config_sha256=labeling.config_sha256,
        query_artifact_sha256=None,
        review_consensus_sha256=None,
        annotation_sha256=None,
    )
    return GraphPairArtifact(query_graph=query, candidate_graph=candidate, manifest=manifest)


def _consensus_annotation_payload(artifact: QueryGraphArtifact) -> dict[str, object]:
    review = artifact.reviews[0]
    return {
        "attack_edges": [
            {"head": edge.head, "relation": edge.relation, "tail": edge.tail}
            for edge in review.attack_edges
        ],
        "attack_node_ids": list(review.attack_node_ids),
        "audit_sha256": artifact.audit_sha256,
        "audit_source_id": artifact.audit_source_id,
        "consensus_sha256": artifact.consensus_sha256,
        "format_version": "attackweaver-report-annotation-v1",
    }


def _validate_annotation_in_source(
    source_graph: CanonicalGraph, artifact: QueryGraphArtifact
) -> None:
    review = artifact.reviews[0]
    source_nodes = {node.id for node in source_graph.nodes}
    source_edges = {edge.triple for edge in source_graph.edges}
    missing_nodes = sorted(set(review.attack_node_ids) - source_nodes)
    missing_edges = sorted(set(review.attack_edges) - source_edges)
    if missing_nodes or missing_edges:
        raise ValueError(
            "expert annotation is not grounded in the supplied attack graph; "
            f"missing_nodes={missing_nodes}, missing_edges={missing_edges}"
        )


def _candidate_contains_annotation(
    candidate: CanonicalGraph, artifact: QueryGraphArtifact
) -> bool:
    review = artifact.reviews[0]
    candidate_nodes = {node.id for node in candidate.nodes}
    candidate_edges = {edge.triple for edge in candidate.edges}
    return set(review.attack_node_ids).issubset(candidate_nodes) and set(
        review.attack_edges
    ).issubset(candidate_edges)


def build_report_graph_pair(
    *,
    pair_id: str,
    query_artifact: QueryGraphArtifact,
    attack_source_graph: CanonicalGraph,
    attack_source_id: str,
    attack_source_sha256: str,
    candidate_sampling: BFSSubgraphConfig,
    labeling: ReportContainmentConfig,
) -> GraphPairArtifact:
    """Pair a verified report query with one sampled attack-log candidate."""

    if not isinstance(query_artifact, QueryGraphArtifact):
        raise TypeError("query_artifact must be a QueryGraphArtifact")
    if not isinstance(labeling, ReportContainmentConfig):
        raise TypeError("labeling must be a ReportContainmentConfig")
    source_id, source_hash = _source_args(attack_source_id, attack_source_sha256)
    if (
        source_id != query_artifact.audit_source_id
        or source_hash != query_artifact.audit_sha256
    ):
        raise ValueError("attack source does not match the three-reviewer record")
    _validate_annotation_in_source(attack_source_graph, query_artifact)
    candidate = sample_connected_bfs_subgraph(attack_source_graph, candidate_sampling)
    label = _candidate_contains_annotation(candidate, query_artifact)
    annotation_sha256 = canonical_json_sha256(
        _consensus_annotation_payload(query_artifact)
    )
    manifest = GraphPairManifest(
        pair_id=pair_id,
        pair_kind="report_derived",
        label=label,
        query_source_id=query_artifact.report_source_id,
        query_source_sha256=query_artifact.report_sha256,
        candidate_source_id=source_id,
        candidate_source_sha256=source_hash,
        query_parent_graph_sha256=query_artifact.graph_sha256,
        candidate_parent_graph_sha256=canonical_graph_sha256(attack_source_graph),
        query_graph_sha256=query_artifact.graph_sha256,
        candidate_graph_sha256=canonical_graph_sha256(candidate),
        query_config_sha256=query_artifact.extractor_config_sha256,
        candidate_config_sha256=candidate_sampling.config_sha256,
        labeling_config_sha256=labeling.config_sha256,
        query_artifact_sha256=query_artifact.artifact_sha256,
        review_consensus_sha256=query_artifact.consensus_sha256,
        annotation_sha256=annotation_sha256,
    )
    return GraphPairArtifact(
        query_graph=query_artifact.graph,
        candidate_graph=candidate,
        manifest=manifest,
    )


__all__ = [
    "BFSSubgraphConfig",
    "GraphPair",
    "GraphPairArtifact",
    "GraphPairManifest",
    "ReportContainmentConfig",
    "VF2LabelConfig",
    "build_benign_graph_pair",
    "build_report_graph_pair",
    "sample_bfs_subgraph",
    "sample_connected_bfs_subgraph",
    "to_vf2_multidigraph",
    "vf2_label",
    "vf2_subgraph_label",
]
