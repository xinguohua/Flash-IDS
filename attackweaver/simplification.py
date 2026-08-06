"""Deterministic, auditable provenance-graph simplification.

The canonical graph builder normalizes raw audit events.  This module applies
the next, paper-level simplification stage without relying on fuzzy similarity
or input iteration order:

* self-loops and explicitly configured maintenance relations are removed;
* exact parallel relations are combined while preserving counts and time span;
* functionally equivalent nodes are merged only when type, non-minor
  attributes, and directed upstream/downstream signatures agree;
* explicitly marked read-only initialization nodes and isolated nodes are pruned;
* repeated, disjoint weak components are compressed only after exact directed
  typed multirelation isomorphism verification;
* directed Weisfeiler--Lehman/graph-isomorphism hashes are emitted together
  with an exact-payload collision check.

Every transformation is recorded in :class:`SimplificationManifest`.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, Iterable, Mapping, Optional, Sequence, Tuple
import unicodedata

import networkx as nx

from .graph import (
    CanonicalEdge,
    CanonicalGraph,
    CanonicalNode,
    EntityType,
    Timestamp,
    canonical_relation,
)


_DEFAULT_MINOR_ATTRIBUTES = frozenset({"pid", "start_time"})
_DEFAULT_READ_ONLY_RELATIONS = frozenset(
    {"LOAD", "MMAP", "PREAD", "READ", "READV"}
)
_DEFAULT_INITIALIZATION_ATTRIBUTES = {
    "initialization": frozenset({"1", "true", "yes"}),
    "is_initialization": frozenset({"1", "true", "yes"}),
    "lifecycle_phase": frozenset({"boot", "initialization", "startup"}),
    "phase": frozenset({"boot", "initialization", "startup"}),
}


def _normalized_attribute_key(value: Any) -> str:
    key = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    if not key:
        raise ValueError("node attribute keys must be non-empty")
    return key


def _json_value(value: Any) -> str:
    """Return an unambiguous, stable representation of one attribute value."""

    try:
        return json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("node attributes must contain JSON-serializable values") from error


def _semantic_attribute_value(value: Any) -> str:
    """Normalize a scalar policy value without conflating structured values."""

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)) and not isinstance(value, complex):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("initialization attribute values must be finite")
        return unicodedata.normalize("NFKC", str(value)).strip().casefold()
    raise TypeError("initialization attribute values must be scalar")


def _timestamp_key(value: Timestamp) -> Tuple[int, Any, str]:
    """Order numeric/ISO timestamps chronologically and textual values stably."""

    if isinstance(value, bool):
        raise TypeError("boolean is not a valid timestamp")
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError("timestamp must be finite")
        decimal = Decimal(str(value))
        return (0, decimal, str(value))
    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text:
        raise ValueError("timestamp must not be blank")
    try:
        return (0, Decimal(text), text)
    except InvalidOperation:
        pass
    iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(iso_text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        epoch = Decimal(str(parsed.astimezone(timezone.utc).timestamp()))
        return (0, epoch, text)
    except ValueError:
        return (1, text, text)


def _digest(payload: str) -> str:
    """Hash helper kept separate so collision handling can be unit-tested."""

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SimplificationConfig:
    """Explicit policy for the deterministic simplification pass."""

    maintenance_relations: FrozenSet[str] = field(default_factory=frozenset)
    prune_self_loops: bool = True
    merge_functionally_equivalent_nodes: bool = True
    minor_attribute_keys: FrozenSet[str] = field(
        default_factory=lambda: _DEFAULT_MINOR_ATTRIBUTES
    )
    remove_read_only_initialization: bool = True
    read_only_initialization_relations: FrozenSet[str] = field(
        default_factory=lambda: _DEFAULT_READ_ONLY_RELATIONS
    )
    initialization_attribute_values: Mapping[str, FrozenSet[str]] = field(
        default_factory=lambda: _DEFAULT_INITIALIZATION_ATTRIBUTES
    )
    remove_isolated_nodes: bool = True
    compress_isomorphic_components: bool = True
    protected_node_ids: FrozenSet[str] = field(default_factory=frozenset)
    gih_iterations: int = 3

    def __post_init__(self) -> None:
        if not isinstance(self.prune_self_loops, bool):
            raise TypeError("prune_self_loops must be boolean")
        if not isinstance(self.merge_functionally_equivalent_nodes, bool):
            raise TypeError("merge_functionally_equivalent_nodes must be boolean")
        if not isinstance(self.remove_read_only_initialization, bool):
            raise TypeError("remove_read_only_initialization must be boolean")
        if not isinstance(self.remove_isolated_nodes, bool):
            raise TypeError("remove_isolated_nodes must be boolean")
        if not isinstance(self.compress_isomorphic_components, bool):
            raise TypeError("compress_isomorphic_components must be boolean")
        if (
            isinstance(self.gih_iterations, bool)
            or not isinstance(self.gih_iterations, int)
            or self.gih_iterations < 1
        ):
            raise ValueError("gih_iterations must be a positive integer")
        maintenance = frozenset(
            canonical_relation(relation) for relation in self.maintenance_relations
        )
        read_only = frozenset(
            canonical_relation(relation)
            for relation in self.read_only_initialization_relations
        )
        if self.remove_read_only_initialization and not read_only:
            raise ValueError(
                "read_only_initialization_relations cannot be empty when removal is enabled"
            )
        if not isinstance(self.initialization_attribute_values, Mapping):
            raise TypeError("initialization_attribute_values must be a mapping")
        initialization_values: Dict[str, FrozenSet[str]] = {}
        for raw_key, raw_values in self.initialization_attribute_values.items():
            key = _normalized_attribute_key(raw_key)
            if key in initialization_values:
                raise ValueError("initialization attribute keys must be unique")
            if isinstance(raw_values, (str, bytes)):
                raise TypeError("each initialization attribute rule must be a value set")
            try:
                values = frozenset(
                    _semantic_attribute_value(value) for value in raw_values
                )
            except TypeError as error:
                raise TypeError(
                    "each initialization attribute rule must be an iterable of scalar values"
                ) from error
            if not values or "" in values:
                raise ValueError("initialization attribute value sets must be non-empty")
            initialization_values[key] = values
        if self.remove_read_only_initialization and not initialization_values:
            raise ValueError(
                "initialization_attribute_values cannot be empty when removal is enabled"
            )
        minor = frozenset(
            _normalized_attribute_key(key) for key in self.minor_attribute_keys
        )
        protected = frozenset(str(node_id) for node_id in self.protected_node_ids)
        if any(not node_id for node_id in protected):
            raise ValueError("protected_node_ids must contain non-empty IDs")
        object.__setattr__(self, "maintenance_relations", maintenance)
        object.__setattr__(self, "read_only_initialization_relations", read_only)
        object.__setattr__(
            self,
            "initialization_attribute_values",
            MappingProxyType(dict(sorted(initialization_values.items()))),
        )
        object.__setattr__(self, "minor_attribute_keys", minor)
        object.__setattr__(self, "protected_node_ids", protected)

    def to_dict(self) -> Dict[str, Any]:
        """Return a canonical JSON-compatible policy representation."""

        return {
            "maintenance_relations": sorted(self.maintenance_relations),
            "prune_self_loops": self.prune_self_loops,
            "merge_functionally_equivalent_nodes": (
                self.merge_functionally_equivalent_nodes
            ),
            "minor_attribute_keys": sorted(self.minor_attribute_keys),
            "remove_read_only_initialization": self.remove_read_only_initialization,
            "read_only_initialization_relations": sorted(
                self.read_only_initialization_relations
            ),
            "initialization_attribute_values": {
                key: sorted(values)
                for key, values in self.initialization_attribute_values.items()
            },
            "remove_isolated_nodes": self.remove_isolated_nodes,
            "compress_isomorphic_components": self.compress_isomorphic_components,
            "protected_node_ids": sorted(self.protected_node_ids),
            "gih_iterations": self.gih_iterations,
        }


@dataclass(frozen=True, order=True)
class RemovedNode:
    node_id: str
    reason: str


@dataclass(frozen=True)
class NodeMerge:
    representative: str
    members: Tuple[str, ...]

    def __post_init__(self) -> None:
        members = tuple(self.members)
        if len(members) < 2 or len(members) != len(set(members)):
            raise ValueError("a node merge must contain at least two unique members")
        if self.representative not in members:
            raise ValueError("representative must be one of the merged members")
        object.__setattr__(self, "members", members)


@dataclass(frozen=True)
class HashCollisionCheck:
    """Exact verification for nodes sharing one final WL/GIH digest."""

    digest: str
    node_ids: Tuple[str, ...]
    exact_signature_groups: Tuple[Tuple[str, ...], ...]

    @property
    def verified_equivalent(self) -> bool:
        return len(self.exact_signature_groups) == 1


@dataclass(frozen=True)
class StructuralHashManifest:
    algorithm: str
    iterations: int
    node_hashes: Mapping[str, str]
    graph_hash: str
    collision_checks: Tuple[HashCollisionCheck, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "node_hashes",
            MappingProxyType(dict(sorted(self.node_hashes.items()))),
        )

    @property
    def rejected_collision_count(self) -> int:
        return sum(not check.verified_equivalent for check in self.collision_checks)


@dataclass(frozen=True)
class ComponentHashCheck:
    """Exact-isomorphism partition of one shared component GIH digest."""

    digest: str
    components: Tuple[Tuple[str, ...], ...]
    isomorphic_groups: Tuple[Tuple[Tuple[str, ...], ...], ...]

    @property
    def collision_detected(self) -> bool:
        return len(self.isomorphic_groups) > 1


@dataclass(frozen=True)
class ComponentMerge:
    """One representative weak component and its exact duplicate components."""

    digest: str
    representative_nodes: Tuple[str, ...]
    merged_components: Tuple[Tuple[str, ...], ...]
    representative_by_node: Mapping[str, str]

    def __post_init__(self) -> None:
        if not self.representative_nodes:
            raise ValueError("representative component cannot be empty")
        if not self.merged_components:
            raise ValueError("component merge must contain at least one duplicate")
        object.__setattr__(
            self,
            "representative_by_node",
            MappingProxyType(dict(sorted(self.representative_by_node.items()))),
        )


@dataclass(frozen=True)
class SimplificationManifest:
    input_node_count: int
    input_edge_count: int
    output_node_count: int
    output_edge_count: int
    maintenance_edges_removed: int
    self_loops_removed: int
    incident_edges_removed: int
    parallel_edges_collapsed: int
    removed_nodes: Tuple[RemovedNode, ...]
    representative_by_node: Mapping[str, str]
    node_merges: Tuple[NodeMerge, ...]
    component_merges: Tuple[ComponentMerge, ...]
    component_hash_checks: Tuple[ComponentHashCheck, ...]
    initialization_attribute_values: Mapping[str, FrozenSet[str]]
    structural_hashes: StructuralHashManifest

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "representative_by_node",
            MappingProxyType(dict(sorted(self.representative_by_node.items()))),
        )
        object.__setattr__(
            self,
            "initialization_attribute_values",
            MappingProxyType(
                {
                    key: frozenset(values)
                    for key, values in sorted(
                        self.initialization_attribute_values.items()
                    )
                }
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        structural = self.structural_hashes
        return {
            "input": {
                "nodes": self.input_node_count,
                "edges": self.input_edge_count,
            },
            "output": {
                "nodes": self.output_node_count,
                "edges": self.output_edge_count,
            },
            "edge_actions": {
                "maintenance_removed": self.maintenance_edges_removed,
                "self_loops_removed": self.self_loops_removed,
                "incident_removed": self.incident_edges_removed,
                "parallel_collapsed": self.parallel_edges_collapsed,
            },
            "removed_nodes": [
                {"node_id": item.node_id, "reason": item.reason}
                for item in self.removed_nodes
            ],
            "representative_by_node": dict(self.representative_by_node),
            "node_merges": [
                {
                    "representative": merge.representative,
                    "members": list(merge.members),
                }
                for merge in self.node_merges
            ],
            "component_merges": [
                {
                    "digest": merge.digest,
                    "representative_nodes": list(merge.representative_nodes),
                    "merged_components": [
                        list(component) for component in merge.merged_components
                    ],
                    "representative_by_node": dict(merge.representative_by_node),
                }
                for merge in self.component_merges
            ],
            "component_hash_checks": [
                {
                    "digest": check.digest,
                    "components": [list(component) for component in check.components],
                    "isomorphic_groups": [
                        [list(component) for component in group]
                        for group in check.isomorphic_groups
                    ],
                    "collision_detected": check.collision_detected,
                }
                for check in self.component_hash_checks
            ],
            "read_only_initialization_policy": {
                key: sorted(values)
                for key, values in self.initialization_attribute_values.items()
            },
            "structural_hashes": {
                "algorithm": structural.algorithm,
                "iterations": structural.iterations,
                "node_hashes": dict(structural.node_hashes),
                "graph_hash": structural.graph_hash,
                "rejected_collision_count": structural.rejected_collision_count,
                "collision_checks": [
                    {
                        "digest": check.digest,
                        "node_ids": list(check.node_ids),
                        "exact_signature_groups": [
                            list(group) for group in check.exact_signature_groups
                        ],
                        "verified_equivalent": check.verified_equivalent,
                    }
                    for check in structural.collision_checks
                ],
            },
        }


@dataclass(frozen=True)
class SimplificationResult:
    graph: CanonicalGraph
    manifest: SimplificationManifest


def _normalize_attributes(
    graph: CanonicalGraph,
    attributes: Optional[Mapping[str, Mapping[str, Any]]],
) -> Mapping[str, Tuple[Tuple[str, str], ...]]:
    node_ids = {node.id for node in graph.nodes}
    source = attributes or {}
    unknown = sorted(set(source) - node_ids)
    if unknown:
        raise ValueError(
            "node_attributes contains IDs outside the graph: " + ", ".join(unknown)
        )
    normalized: Dict[str, Tuple[Tuple[str, str], ...]] = {}
    for node in graph.nodes:
        raw = source.get(node.id, {})
        if not isinstance(raw, Mapping):
            raise TypeError("each node_attributes value must be a mapping")
        pairs = []
        seen = set()
        for key, value in raw.items():
            normalized_key = _normalized_attribute_key(key)
            if normalized_key in seen:
                raise ValueError(
                    f"node {node.id!r} has duplicate normalized attribute keys"
                )
            seen.add(normalized_key)
            pairs.append((normalized_key, _json_value(value)))
        normalized[node.id] = tuple(sorted(pairs))
    return MappingProxyType(normalized)


def _functional_attributes(
    attributes: Mapping[str, Tuple[Tuple[str, str], ...]],
    node_id: str,
    minor_keys: FrozenSet[str],
) -> Tuple[Tuple[str, str], ...]:
    return tuple(
        (key, value) for key, value in attributes[node_id] if key not in minor_keys
    )


def _aggregate_edges(
    edges: Iterable[CanonicalEdge],
) -> Tuple[Tuple[CanonicalEdge, ...], int]:
    buckets: Dict[Tuple[str, str, str], list[CanonicalEdge]] = defaultdict(list)
    for edge in edges:
        buckets[(edge.head, edge.relation, edge.tail)].append(edge)
    merged = []
    collapsed = 0
    for (head, relation, tail), group in sorted(buckets.items()):
        collapsed += len(group) - 1
        first_values = [
            edge.first_timestamp
            for edge in group
            if edge.first_timestamp is not None
        ]
        last_values = [
            edge.last_timestamp for edge in group if edge.last_timestamp is not None
        ]
        first = min(first_values, key=_timestamp_key) if first_values else None
        last = max(last_values, key=_timestamp_key) if last_values else None
        merged.append(
            CanonicalEdge(
                head=head,
                relation=relation,
                tail=tail,
                count=sum(edge.count for edge in group),
                first_timestamp=first,
                last_timestamp=last,
            )
        )
    return tuple(merged), collapsed


def _incident_maps(
    nodes: Sequence[CanonicalNode], edges: Sequence[CanonicalEdge]
) -> Tuple[Mapping[str, Tuple[CanonicalEdge, ...]], Mapping[str, Tuple[CanonicalEdge, ...]]]:
    incoming: Dict[str, list[CanonicalEdge]] = {node.id: [] for node in nodes}
    outgoing: Dict[str, list[CanonicalEdge]] = {node.id: [] for node in nodes}
    for edge in edges:
        outgoing[edge.head].append(edge)
        incoming[edge.tail].append(edge)
    return (
        MappingProxyType(
            {key: tuple(sorted(value, key=lambda e: (e.relation, e.head, e.tail))) for key, value in incoming.items()}
        ),
        MappingProxyType(
            {key: tuple(sorted(value, key=lambda e: (e.relation, e.head, e.tail))) for key, value in outgoing.items()}
        ),
    )


def _node_first_seen(
    node_id: str,
    incoming: Mapping[str, Tuple[CanonicalEdge, ...]],
    outgoing: Mapping[str, Tuple[CanonicalEdge, ...]],
) -> Tuple[int, Any, str]:
    values = [
        edge.first_timestamp
        for edge in (*incoming[node_id], *outgoing[node_id])
        if edge.first_timestamp is not None
    ]
    if not values:
        return (2, "", node_id)
    earliest = min(values, key=_timestamp_key)
    category, value, text = _timestamp_key(earliest)
    return (category, value, f"{text}\x00{node_id}")


def _functional_merge_map(
    nodes: Sequence[CanonicalNode],
    edges: Sequence[CanonicalEdge],
    attributes: Mapping[str, Tuple[Tuple[str, str], ...]],
    config: SimplificationConfig,
) -> Tuple[Mapping[str, str], Tuple[NodeMerge, ...]]:
    if not config.merge_functionally_equivalent_nodes:
        return MappingProxyType({node.id: node.id for node in nodes}), tuple()
    node_map = {node.id: node for node in nodes}
    incoming, outgoing = _incident_maps(nodes, edges)
    buckets: Dict[Any, list[str]] = defaultdict(list)
    for node in nodes:
        if node.id in config.protected_node_ids:
            buckets[("protected", node.id)].append(node.id)
            continue
        upstream = tuple(
            sorted(
                (edge.relation, edge.head, node_map[edge.head].type.value)
                for edge in incoming[node.id]
            )
        )
        downstream = tuple(
            sorted(
                (edge.relation, edge.tail, node_map[edge.tail].type.value)
                for edge in outgoing[node.id]
            )
        )
        signature = (
            node.type.value,
            _functional_attributes(attributes, node.id, config.minor_attribute_keys),
            upstream,
            downstream,
        )
        buckets[signature].append(node.id)

    representative: Dict[str, str] = {}
    merges = []
    for members in buckets.values():
        ordered = tuple(sorted(members))
        chosen = min(
            ordered,
            key=lambda node_id: (_node_first_seen(node_id, incoming, outgoing), node_id),
        )
        for node_id in ordered:
            representative[node_id] = chosen
        if len(ordered) > 1:
            merges.append(NodeMerge(chosen, ordered))
    return (
        MappingProxyType(dict(sorted(representative.items()))),
        tuple(sorted(merges, key=lambda merge: merge.representative)),
    )


def structural_hash_manifest(
    graph: CanonicalGraph,
    *,
    node_attributes: Optional[Mapping[str, Mapping[str, Any]]] = None,
    minor_attribute_keys: FrozenSet[str] = _DEFAULT_MINOR_ATTRIBUTES,
    iterations: int = 3,
) -> StructuralHashManifest:
    """Compute directed WL/GIH hashes and verify every shared digest exactly."""

    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    minor = frozenset(_normalized_attribute_key(key) for key in minor_attribute_keys)
    attributes = _normalize_attributes(graph, node_attributes)
    node_map = graph.node_map
    incoming, outgoing = _incident_maps(graph.nodes, graph.edges)

    exact_payloads: Dict[str, str] = {}
    labels: Dict[str, str] = {}
    for node in graph.nodes:
        payload = json.dumps(
            [
                "base",
                node.type.value,
                _functional_attributes(attributes, node.id, minor),
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        exact_payloads[node.id] = payload
        labels[node.id] = _digest(payload)

    def exact_colors(payloads: Mapping[str, str]) -> Dict[str, str]:
        """Assign collision-independent IDs to exact refinement classes."""

        class_by_payload = {
            payload: f"c{index}"
            for index, payload in enumerate(sorted(set(payloads.values())))
        }
        return {
            node_id: class_by_payload[payload]
            for node_id, payload in payloads.items()
        }

    verification_colors = exact_colors(exact_payloads)

    for _ in range(iterations):
        next_labels: Dict[str, str] = {}
        next_exact_payloads: Dict[str, str] = {}
        for node in graph.nodes:
            upstream = sorted(
                (edge.relation, node_map[edge.head].type.value, labels[edge.head])
                for edge in incoming[node.id]
            )
            downstream = sorted(
                (edge.relation, node_map[edge.tail].type.value, labels[edge.tail])
                for edge in outgoing[node.id]
            )
            payload = json.dumps(
                ["gih", labels[node.id], upstream, downstream],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            next_labels[node.id] = _digest(payload)
            exact_upstream = sorted(
                (
                    edge.relation,
                    node_map[edge.head].type.value,
                    verification_colors[edge.head],
                )
                for edge in incoming[node.id]
            )
            exact_downstream = sorted(
                (
                    edge.relation,
                    node_map[edge.tail].type.value,
                    verification_colors[edge.tail],
                )
                for edge in outgoing[node.id]
            )
            next_exact_payloads[node.id] = json.dumps(
                [
                    "gih-exact",
                    verification_colors[node.id],
                    exact_upstream,
                    exact_downstream,
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            )
        exact_payloads, labels = next_exact_payloads, next_labels
        verification_colors = exact_colors(exact_payloads)

    digest_buckets: Dict[str, list[str]] = defaultdict(list)
    for node_id, digest in labels.items():
        digest_buckets[digest].append(node_id)
    checks = []
    for digest, node_ids in sorted(digest_buckets.items()):
        if len(node_ids) < 2:
            continue
        signature_buckets: Dict[str, list[str]] = defaultdict(list)
        for node_id in sorted(node_ids):
            signature_buckets[verification_colors[node_id]].append(node_id)
        groups = tuple(
            sorted(
                (tuple(sorted(group)) for group in signature_buckets.values()),
                key=lambda group: group[0],
            )
        )
        checks.append(HashCollisionCheck(digest, tuple(sorted(node_ids)), groups))

    graph_payload = json.dumps(
        {
            "nodes": sorted(labels.values()),
            "edges": sorted(
                (
                    labels[edge.head],
                    edge.relation,
                    labels[edge.tail],
                )
                for edge in graph.edges
            ),
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return StructuralHashManifest(
        algorithm="directed-wl-gih-sha256",
        iterations=iterations,
        node_hashes=labels,
        graph_hash=_digest(graph_payload),
        collision_checks=tuple(checks),
    )


def _is_explicit_initialization_node(
    node_id: str,
    attributes: Mapping[str, Tuple[Tuple[str, str], ...]],
    config: SimplificationConfig,
) -> bool:
    """Require an explicit lifecycle marker before read-only pruning."""

    for key, encoded_value in attributes[node_id]:
        permitted = config.initialization_attribute_values.get(key)
        if permitted is None:
            continue
        value = json.loads(encoded_value)
        try:
            normalized = _semantic_attribute_value(value)
        except TypeError:
            continue
        if normalized in permitted:
            return True
    return False


def _weak_components(graph: CanonicalGraph) -> Tuple[Tuple[str, ...], ...]:
    adjacency: Dict[str, set[str]] = {node.id: set() for node in graph.nodes}
    for edge in graph.edges:
        adjacency[edge.head].add(edge.tail)
        adjacency[edge.tail].add(edge.head)
    unseen = set(adjacency)
    components = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        pending = [start]
        members = []
        while pending:
            current = pending.pop()
            members.append(current)
            for neighbor in sorted(adjacency[current], reverse=True):
                if neighbor in unseen:
                    unseen.remove(neighbor)
                    pending.append(neighbor)
        components.append(tuple(sorted(members)))
    return tuple(sorted(components))


def _induced_graph(
    graph: CanonicalGraph,
    component: Sequence[str],
) -> CanonicalGraph:
    selected = frozenset(component)
    return CanonicalGraph(
        nodes=tuple(node for node in graph.nodes if node.id in selected),
        edges=tuple(
            edge
            for edge in graph.edges
            if edge.head in selected and edge.tail in selected
        ),
    )


def _decoded_attributes(
    attributes: Mapping[str, Tuple[Tuple[str, str], ...]],
    node_ids: Iterable[str],
) -> Dict[str, Dict[str, Any]]:
    return {
        node_id: {key: json.loads(value) for key, value in attributes[node_id]}
        for node_id in node_ids
    }


def _isomorphism_graph(
    graph: CanonicalGraph,
    attributes: Mapping[str, Tuple[Tuple[str, str], ...]],
    minor_keys: FrozenSet[str],
) -> nx.MultiDiGraph:
    encoded = nx.MultiDiGraph()
    for node in sorted(graph.nodes, key=lambda item: item.id):
        encoded.add_node(
            node.id,
            signature=(
                node.type.value,
                _functional_attributes(attributes, node.id, minor_keys),
            ),
        )
    for edge in sorted(graph.edges, key=lambda item: (item.head, item.relation, item.tail)):
        encoded.add_edge(edge.head, edge.tail, relation=edge.relation)
    return encoded


def _edge_relation_multiset(bundle: Mapping[Any, Any]) -> Tuple[str, ...]:
    if "relation" in bundle:
        return (str(bundle["relation"]),)
    return tuple(sorted(str(values["relation"]) for values in bundle.values()))


def _exact_component_mapping(
    representative: CanonicalGraph,
    candidate: CanonicalGraph,
    attributes: Mapping[str, Tuple[Tuple[str, str], ...]],
    minor_keys: FrozenSet[str],
) -> Optional[Mapping[str, str]]:
    """Return candidate-to-representative mapping after exact VF2 validation."""

    left = _isomorphism_graph(representative, attributes, minor_keys)
    right = _isomorphism_graph(candidate, attributes, minor_keys)
    matcher = nx.algorithms.isomorphism.MultiDiGraphMatcher(
        left,
        right,
        node_match=lambda first, second: first["signature"] == second["signature"],
        edge_match=lambda first, second: (
            _edge_relation_multiset(first) == _edge_relation_multiset(second)
        ),
    )
    mapping = next(matcher.isomorphisms_iter(), None)
    if mapping is None:
        return None
    # MultiDiGraphMatcher maps representative IDs to candidate IDs.
    return MappingProxyType(
        dict(sorted((candidate_id, representative_id) for representative_id, candidate_id in mapping.items()))
    )


def _component_rank(
    component: Tuple[str, ...],
    incoming: Mapping[str, Tuple[CanonicalEdge, ...]],
    outgoing: Mapping[str, Tuple[CanonicalEdge, ...]],
) -> Tuple[Any, Tuple[str, ...]]:
    earliest = min(_node_first_seen(node_id, incoming, outgoing) for node_id in component)
    return earliest, component


def _compress_components(
    graph: CanonicalGraph,
    attributes: Mapping[str, Tuple[Tuple[str, str], ...]],
    config: SimplificationConfig,
) -> Tuple[
    CanonicalGraph,
    Mapping[str, str],
    Tuple[ComponentMerge, ...],
    Tuple[ComponentHashCheck, ...],
    int,
]:
    identity = MappingProxyType({node.id: node.id for node in graph.nodes})
    if not config.compress_isomorphic_components:
        return graph, identity, tuple(), tuple(), 0
    components = tuple(
        component
        for component in _weak_components(graph)
        if not (set(component) & config.protected_node_ids)
    )
    if len(components) < 2:
        return graph, identity, tuple(), tuple(), 0

    incoming, outgoing = _incident_maps(graph.nodes, graph.edges)
    component_graphs = {
        component: _induced_graph(graph, component) for component in components
    }
    hashes: Dict[str, list[Tuple[str, ...]]] = defaultdict(list)
    for component, component_graph in component_graphs.items():
        component_attributes = _decoded_attributes(attributes, component)
        digest = structural_hash_manifest(
            component_graph,
            node_attributes=component_attributes,
            minor_attribute_keys=config.minor_attribute_keys,
            iterations=config.gih_iterations,
        ).graph_hash
        hashes[digest].append(component)

    representative_by_node = {node.id: node.id for node in graph.nodes}
    merges = []
    checks = []
    for digest, bucket in sorted(hashes.items()):
        if len(bucket) < 2:
            continue
        ordered = sorted(
            bucket,
            key=lambda component: _component_rank(component, incoming, outgoing),
        )
        # Each entry stores (component, candidate-to-group-representative mapping).
        exact_groups: list[list[Tuple[Tuple[str, ...], Mapping[str, str]]]] = []
        for component in ordered:
            matched = False
            for group in exact_groups:
                group_representative = group[0][0]
                mapping = _exact_component_mapping(
                    component_graphs[group_representative],
                    component_graphs[component],
                    attributes,
                    config.minor_attribute_keys,
                )
                if mapping is not None:
                    group.append((component, mapping))
                    matched = True
                    break
            if not matched:
                exact_groups.append(
                    [(component, MappingProxyType({node_id: node_id for node_id in component}))]
                )

        check_groups = tuple(
            tuple(item[0] for item in group) for group in exact_groups
        )
        checks.append(
            ComponentHashCheck(
                digest=digest,
                components=tuple(ordered),
                isomorphic_groups=check_groups,
            )
        )
        for group in exact_groups:
            if len(group) < 2:
                continue
            representative_component = group[0][0]
            duplicate_components = tuple(item[0] for item in group[1:])
            duplicate_mapping: Dict[str, str] = {}
            for _, mapping in group[1:]:
                duplicate_mapping.update(mapping)
                representative_by_node.update(mapping)
            merges.append(
                ComponentMerge(
                    digest=digest,
                    representative_nodes=representative_component,
                    merged_components=duplicate_components,
                    representative_by_node=duplicate_mapping,
                )
            )

    if not merges:
        return graph, identity, tuple(), tuple(checks), 0
    retained_nodes = tuple(
        node
        for node in graph.nodes
        if representative_by_node[node.id] == node.id
    )
    rewritten = tuple(
        CanonicalEdge(
            head=representative_by_node[edge.head],
            relation=edge.relation,
            tail=representative_by_node[edge.tail],
            count=edge.count,
            first_timestamp=edge.first_timestamp,
            last_timestamp=edge.last_timestamp,
        )
        for edge in graph.edges
    )
    compressed_edges, collapsed = _aggregate_edges(rewritten)
    compressed = CanonicalGraph(
        nodes=tuple(sorted(retained_nodes, key=lambda node: node.id)),
        edges=tuple(sorted(compressed_edges, key=lambda edge: (edge.head, edge.relation, edge.tail))),
    )
    return (
        compressed,
        MappingProxyType(dict(sorted(representative_by_node.items()))),
        tuple(sorted(merges, key=lambda merge: merge.representative_nodes)),
        tuple(checks),
        collapsed,
    )


def simplify_graph(
    graph: CanonicalGraph,
    config: Optional[SimplificationConfig] = None,
    *,
    node_attributes: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> SimplificationResult:
    """Apply the configured graph simplifications and return an audit manifest."""

    if not isinstance(graph, CanonicalGraph):
        raise TypeError("graph must be a CanonicalGraph")
    cfg = config or SimplificationConfig()
    node_ids = {node.id for node in graph.nodes}
    unknown_protected = sorted(cfg.protected_node_ids - node_ids)
    if unknown_protected:
        raise ValueError(
            "protected_node_ids contains IDs outside the graph: "
            + ", ".join(unknown_protected)
        )
    attributes = _normalize_attributes(graph, node_attributes)

    maintenance_removed = 0
    self_loops_removed = 0
    retained_edges = []
    for edge in graph.edges:
        if edge.relation in cfg.maintenance_relations:
            maintenance_removed += 1
            continue
        if cfg.prune_self_loops and edge.head == edge.tail:
            self_loops_removed += 1
            continue
        retained_edges.append(edge)
    filtered_edges, initial_collapsed = _aggregate_edges(retained_edges)

    incoming, outgoing = _incident_maps(graph.nodes, filtered_edges)
    removed_reasons: Dict[str, str] = {}
    if cfg.remove_read_only_initialization:
        for node in graph.nodes:
            if node.id in cfg.protected_node_ids or node.type is EntityType.PROCESS:
                continue
            incident = (*incoming[node.id], *outgoing[node.id])
            if (
                incident
                and not incoming[node.id]
                and _is_explicit_initialization_node(node.id, attributes, cfg)
                and all(
                    edge.relation in cfg.read_only_initialization_relations
                    for edge in outgoing[node.id]
                )
            ):
                removed_reasons[node.id] = "read_only_initialization"

    edges_after_read_only = tuple(
        edge
        for edge in filtered_edges
        if edge.head not in removed_reasons and edge.tail not in removed_reasons
    )
    incident_removed = len(filtered_edges) - len(edges_after_read_only)
    surviving_nodes = tuple(
        node for node in graph.nodes if node.id not in removed_reasons
    )

    if cfg.remove_isolated_nodes:
        incident_ids = {
            endpoint
            for edge in edges_after_read_only
            for endpoint in (edge.head, edge.tail)
        }
        for node in surviving_nodes:
            if node.id not in incident_ids and node.id not in cfg.protected_node_ids:
                removed_reasons[node.id] = "isolated"
        surviving_nodes = tuple(
            node for node in surviving_nodes if node.id not in removed_reasons
        )

    representative, merges = _functional_merge_map(
        surviving_nodes,
        edges_after_read_only,
        attributes,
        cfg,
    )
    representative_nodes = {
        representative[node.id]: graph.node_map[representative[node.id]]
        for node in surviving_nodes
    }
    rewritten_edges = []
    for edge in edges_after_read_only:
        head, tail = representative[edge.head], representative[edge.tail]
        if cfg.prune_self_loops and head == tail:
            self_loops_removed += 1
            continue
        rewritten_edges.append(
            CanonicalEdge(
                head=head,
                relation=edge.relation,
                tail=tail,
                count=edge.count,
                first_timestamp=edge.first_timestamp,
                last_timestamp=edge.last_timestamp,
            )
        )
    output_edges, merge_collapsed = _aggregate_edges(rewritten_edges)

    if cfg.remove_isolated_nodes:
        final_incident = {
            endpoint for edge in output_edges for endpoint in (edge.head, edge.tail)
        }
        for node_id in tuple(representative_nodes):
            if node_id not in final_incident and node_id not in cfg.protected_node_ids:
                removed_reasons.setdefault(node_id, "isolated_after_merge")
                del representative_nodes[node_id]
        output_edges = tuple(
            edge
            for edge in output_edges
            if edge.head in representative_nodes and edge.tail in representative_nodes
        )

    precompression_graph = CanonicalGraph(
        nodes=tuple(sorted(representative_nodes.values(), key=lambda node: node.id)),
        edges=tuple(sorted(output_edges, key=lambda edge: (edge.head, edge.relation, edge.tail))),
    )
    (
        output_graph,
        component_representative,
        component_merges,
        component_hash_checks,
        component_collapsed,
    ) = _compress_components(precompression_graph, attributes, cfg)
    representative = MappingProxyType(
        {
            original: component_representative[functional_representative]
            for original, functional_representative in representative.items()
            if functional_representative in component_representative
        }
    )
    output_attributes = {
        node.id: {
            key: json.loads(value)
            for key, value in attributes[node.id]
        }
        for node in output_graph.nodes
    }
    structural = structural_hash_manifest(
        output_graph,
        node_attributes=output_attributes,
        minor_attribute_keys=cfg.minor_attribute_keys,
        iterations=cfg.gih_iterations,
    )
    manifest = SimplificationManifest(
        input_node_count=len(graph.nodes),
        input_edge_count=len(graph.edges),
        output_node_count=len(output_graph.nodes),
        output_edge_count=len(output_graph.edges),
        maintenance_edges_removed=maintenance_removed,
        self_loops_removed=self_loops_removed,
        incident_edges_removed=incident_removed,
        parallel_edges_collapsed=(
            initial_collapsed + merge_collapsed + component_collapsed
        ),
        removed_nodes=tuple(
            RemovedNode(node_id, reason)
            for node_id, reason in sorted(removed_reasons.items())
        ),
        representative_by_node=representative,
        node_merges=merges,
        component_merges=component_merges,
        component_hash_checks=component_hash_checks,
        initialization_attribute_values=cfg.initialization_attribute_values,
        structural_hashes=structural,
    )
    return SimplificationResult(output_graph, manifest)


__all__ = [
    "ComponentHashCheck",
    "ComponentMerge",
    "HashCollisionCheck",
    "NodeMerge",
    "RemovedNode",
    "SimplificationConfig",
    "SimplificationManifest",
    "SimplificationResult",
    "StructuralHashManifest",
    "simplify_graph",
    "structural_hash_manifest",
]
