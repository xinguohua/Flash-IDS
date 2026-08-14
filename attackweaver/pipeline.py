"""Fail-closed integration between graph, matching, and grounded reasoning.

The graph layer intentionally merges repeated equal triples, while the
reasoning layer requires one stable ID per observed audit event.  This module
is the lossless bridge between those contracts.  It keeps explicit alignment
tables at every boundary and refuses to continue when a tensor or matcher
output cannot be mapped back to observed evidence exactly.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor

from .config import ReasoningConfig
from .embedding import TransEEmbedder
from .graph import (
    AuditEvent,
    CanonicalGraph,
    CanonicalTriple,
    EntityType,
    GraphBuildConfig,
    Timestamp,
    build_canonical_graph,
    canonical_relation,
)
from .matching import AttackWeaverMatcher, GraphTensor, MatchingOutput
from .reasoning import (
    AnchorEntity,
    GroundedReasoner,
    ObservedTriple,
    ReasoningBackend,
    ReasoningResult,
)
from .simplification import (
    SimplificationConfig,
    SimplificationManifest,
    simplify_graph,
)


class PipelineError(RuntimeError):
    """Base class for release-pipeline contract failures."""


class PipelineAlignmentError(PipelineError):
    """Raised when an artifact cannot be grounded in its source graph/events."""


class PipelineMatchError(PipelineError):
    """Raised when matching fails or returns a malformed output."""


class MatchRejectedError(PipelineMatchError):
    """Raised when reasoning is requested for a graph pair not marked matched."""


@dataclass(frozen=True)
class IdentifiedAuditEvent:
    """An audit event with the stable identity required by reasoning."""

    event_id: str
    actor_id: str
    actor_type: Union[EntityType, str, int]
    object_id: str
    object_type: Union[EntityType, str, int]
    relation: str
    timestamp: Optional[Timestamp] = None
    namespace: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str) or not self.event_id.strip():
            raise ValueError("event_id must be non-empty text")
        object.__setattr__(self, "event_id", self.event_id.strip())

    def as_audit_event(self) -> AuditEvent:
        return AuditEvent(
            actor_id=self.actor_id,
            actor_type=self.actor_type,
            object_id=self.object_id,
            object_type=self.object_type,
            relation=self.relation,
            timestamp=self.timestamp,
            namespace=self.namespace,
        )


# Discoverable aliases for callers that prefer record/pipeline terminology.
EventRecord = IdentifiedAuditEvent
PipelineEvent = IdentifiedAuditEvent


def _reasoning_timestamp(value: Optional[Timestamp]) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise PipelineAlignmentError("boolean is not a valid event timestamp")
    if isinstance(value, (int, float)):
        timestamp = float(value)
    else:
        text = str(value).strip()
        if not text:
            raise PipelineAlignmentError("event timestamp must not be blank")
        try:
            timestamp = float(text)
        except ValueError:
            iso_text = (
                text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
            )
            try:
                parsed = datetime.fromisoformat(iso_text)
            except ValueError as error:
                raise PipelineAlignmentError(
                    "grounded reasoning requires a numeric or ISO-8601 timestamp"
                ) from error
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            timestamp = parsed.astimezone(timezone.utc).timestamp()
    if not math.isfinite(timestamp):
        raise PipelineAlignmentError("event timestamp must be finite")
    return timestamp


def _edge_key(edge: object) -> CanonicalTriple:
    return CanonicalTriple(edge.head, edge.relation, edge.tail)  # type: ignore[attr-defined]


@dataclass(frozen=True)
class GroundedCanonicalGraph:
    """Canonical graph plus a lossless merged-edge-to-event alignment."""

    graph: CanonicalGraph
    observed_triples: Tuple[ObservedTriple, ...] = ()
    edge_event_ids: Tuple[Tuple[str, ...], ...] = ()
    dropped_event_ids: Tuple[str, ...] = ()
    external_store: Optional[Any] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        observed = tuple(self.observed_triples)
        edge_event_ids = tuple(tuple(ids) for ids in self.edge_event_ids)
        dropped = tuple(self.dropped_event_ids)
        object.__setattr__(self, "observed_triples", observed)
        object.__setattr__(self, "edge_event_ids", edge_event_ids)
        object.__setattr__(self, "dropped_event_ids", dropped)
        if self.external_store is not None:
            if observed or edge_event_ids or dropped:
                raise PipelineAlignmentError(
                    "external grounding cannot also contain in-memory event rows"
                )
            from .external_events import ExternalGroundedEventStore

            if not isinstance(self.external_store, ExternalGroundedEventStore):
                raise PipelineAlignmentError(
                    "external_store must be an ExternalGroundedEventStore"
                )
            self.external_store.validate_graph(self.graph)
            if self.external_store.event_count_for_graph(self.graph) <= 0:
                raise PipelineAlignmentError(
                    "external grounding must contain retained observed events"
                )
            return
        if len(edge_event_ids) != len(self.graph.edges):
            raise PipelineAlignmentError(
                "edge_event_ids must align one-to-one with canonical graph edges"
            )
        observed_map = {}
        for triple in observed:
            if not isinstance(triple, ObservedTriple):
                raise PipelineAlignmentError(
                    "observed_triples must contain ObservedTriple values"
                )
            if triple.edge_id in observed_map:
                raise PipelineAlignmentError(
                    f"duplicate observed event ID: {triple.edge_id}"
                )
            observed_map[triple.edge_id] = triple
        aligned_ids = []
        for edge, event_ids in zip(self.graph.edges, edge_event_ids):
            if not event_ids:
                raise PipelineAlignmentError(
                    "every canonical edge must map to at least one raw event ID"
                )
            if len(event_ids) != edge.count:
                raise PipelineAlignmentError(
                    "canonical edge count does not equal its raw-event mapping"
                )
            if len(event_ids) != len(set(event_ids)):
                raise PipelineAlignmentError(
                    "a canonical edge cannot repeat a raw event ID"
                )
            for event_id in event_ids:
                raw = observed_map.get(event_id)
                if raw is None:
                    raise PipelineAlignmentError(
                        f"canonical edge maps to unknown event ID: {event_id}"
                    )
                if (raw.source, raw.relation, raw.target) != (
                    edge.head,
                    edge.relation,
                    edge.tail,
                ):
                    raise PipelineAlignmentError(
                        "raw event direction/relation differs from its canonical edge"
                    )
                aligned_ids.append(event_id)
        if len(aligned_ids) != len(set(aligned_ids)):
            raise PipelineAlignmentError(
                "a raw event ID cannot map to multiple canonical edges"
            )
        if set(aligned_ids) != set(observed_map):
            raise PipelineAlignmentError(
                "every retained observed event must map to one canonical edge"
            )
        if len(dropped) != len(set(dropped)):
            raise PipelineAlignmentError("dropped_event_ids must be unique")
        if set(dropped) & set(observed_map):
            raise PipelineAlignmentError("retained and dropped event IDs must be disjoint")

    @property
    def observed_by_id(self) -> Mapping[str, ObservedTriple]:
        if self.external_store is not None:
            return self.materialize().observed_by_id
        return MappingProxyType(
            {triple.edge_id: triple for triple in self.observed_triples}
        )

    @property
    def event_to_edge_index(self) -> Mapping[str, int]:
        if self.external_store is not None:
            return self.materialize().event_to_edge_index
        return MappingProxyType(
            {
                event_id: edge_index
                for edge_index, event_ids in enumerate(self.edge_event_ids)
                for event_id in event_ids
            }
        )

    @property
    def edge_to_event_ids(self) -> Mapping[CanonicalTriple, Tuple[str, ...]]:
        if self.external_store is not None:
            return self.materialize().edge_to_event_ids
        return MappingProxyType(
            {
                _edge_key(edge): event_ids
                for edge, event_ids in zip(self.graph.edges, self.edge_event_ids)
            }
        )

    @property
    def is_external(self) -> bool:
        return self.external_store is not None

    @property
    def observed_event_count(self) -> int:
        if self.external_store is None:
            return len(self.observed_triples)
        return self.external_store.event_count_for_graph(self.graph)

    def materialize(self) -> "GroundedCanonicalGraph":
        if self.external_store is None:
            return self
        return self.external_store.materialize(self.graph)


def build_external_grounded_graph(
    source: object,
    config: Optional[GraphBuildConfig] = None,
) -> GroundedCanonicalGraph:
    """Aggregate a strict JSONL source without retaining raw events in RAM."""

    from .external_events import ExternalGroundedEventStore, StrictJsonlEventSource

    if not isinstance(source, StrictJsonlEventSource):
        raise TypeError("source must be a StrictJsonlEventSource")
    store, graph = ExternalGroundedEventStore.from_source(source, config)
    try:
        return GroundedCanonicalGraph(graph=graph, external_store=store)
    except BaseException:
        store.close()
        raise


def build_grounded_canonical_graph(
    events: Iterable[IdentifiedAuditEvent],
    config: Optional[GraphBuildConfig] = None,
) -> GroundedCanonicalGraph:
    """Build a merged canonical graph without losing concrete event identity."""

    records = tuple(events)
    if not records:
        raise ValueError("at least one identified audit event is required")
    if not all(isinstance(record, IdentifiedAuditEvent) for record in records):
        raise TypeError("events must contain IdentifiedAuditEvent values")
    event_ids = [record.event_id for record in records]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("event IDs must be globally unique")
    cfg = config or GraphBuildConfig()
    graph = build_canonical_graph(
        (record.as_audit_event() for record in records), config=cfg
    )

    observed = []
    dropped = []
    event_ids_by_key = {}
    for record in records:
        single = build_canonical_graph([record.as_audit_event()], config=cfg)
        if not single.edges:
            dropped.append(record.event_id)
            continue
        if len(single.edges) != 1:
            raise PipelineAlignmentError(
                "one raw audit event unexpectedly produced multiple canonical edges"
            )
        edge = single.edges[0]
        key = _edge_key(edge)
        event_ids_by_key.setdefault(key, []).append(record.event_id)
        observed.append(
            ObservedTriple(
                edge_id=record.event_id,
                source=edge.head,
                relation=edge.relation,
                target=edge.tail,
                timestamp=_reasoning_timestamp(record.timestamp),
            )
        )

    combined_keys = {_edge_key(edge) for edge in graph.edges}
    if set(event_ids_by_key) != combined_keys:
        raise PipelineAlignmentError(
            "per-event canonicalization differs from combined graph construction"
        )
    edge_event_ids = tuple(
        tuple(sorted(event_ids_by_key[_edge_key(edge)])) for edge in graph.edges
    )
    return GroundedCanonicalGraph(
        graph=graph,
        observed_triples=tuple(sorted(observed, key=lambda triple: triple.edge_id)),
        edge_event_ids=edge_event_ids,
        dropped_event_ids=tuple(sorted(dropped)),
    )


# Short alias for orchestration code.
build_grounded_graph = build_grounded_canonical_graph


def simplify_grounded_graph(
    evidence: GroundedCanonicalGraph,
    config: Optional[SimplificationConfig] = None,
    *,
    node_attributes: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> Tuple[GroundedCanonicalGraph, SimplificationManifest]:
    """Simplify a canonical graph while retaining every surviving event ID.

    Node merges rewrite the endpoints of the corresponding observed triples;
    filtered edges move their raw IDs into ``dropped_event_ids``.  The output
    is validated by :class:`GroundedCanonicalGraph`, including the invariant
    that each aggregated edge count equals its concrete event-ID population.
    """

    if not isinstance(evidence, GroundedCanonicalGraph):
        raise TypeError("evidence must be a GroundedCanonicalGraph")
    simplified = simplify_graph(
        evidence.graph, config, node_attributes=node_attributes
    )
    representatives = simplified.manifest.representative_by_node
    if evidence.external_store is not None:
        evidence.external_store.rewrite_for_simplification(
            simplified.graph, representatives
        )
        return (
            GroundedCanonicalGraph(
                graph=simplified.graph,
                external_store=evidence.external_store,
            ),
            simplified.manifest,
        )
    output_keys = {_edge_key(edge) for edge in simplified.graph.edges}
    original_by_id = evidence.observed_by_id
    ids_by_key = {key: [] for key in output_keys}
    rewritten = {}
    newly_dropped = []

    for edge, event_ids in zip(evidence.graph.edges, evidence.edge_event_ids):
        head = representatives.get(edge.head)
        tail = representatives.get(edge.tail)
        key = (
            None
            if head is None or tail is None
            else CanonicalTriple(head, edge.relation, tail)
        )
        if key is None or key not in output_keys:
            newly_dropped.extend(event_ids)
            continue
        ids_by_key[key].extend(event_ids)
        for event_id in event_ids:
            original = original_by_id[event_id]
            rewritten[event_id] = ObservedTriple(
                edge_id=original.edge_id,
                source=head,
                relation=original.relation,
                target=tail,
                timestamp=original.timestamp,
                relation_importance_score=original.relation_importance_score,
                source_entity_importance_score=(
                    original.source_entity_importance_score
                ),
                target_entity_importance_score=(
                    original.target_entity_importance_score
                ),
            )

    edge_event_ids = tuple(
        tuple(sorted(ids_by_key[_edge_key(edge)]))
        for edge in simplified.graph.edges
    )
    grounded = GroundedCanonicalGraph(
        graph=simplified.graph,
        observed_triples=tuple(rewritten[event_id] for event_id in sorted(rewritten)),
        edge_event_ids=edge_event_ids,
        dropped_event_ids=tuple(
            sorted(set(evidence.dropped_event_ids).union(newly_dropped))
        ),
    )
    return grounded, simplified.manifest


def induced_community_subgraph(
    evidence: GroundedCanonicalGraph,
    community_node_ids: Iterable[str],
) -> GroundedCanonicalGraph:
    """Return the exact induced community with raw-event alignment preserved."""

    selected = frozenset(str(node_id) for node_id in community_node_ids)
    if not selected:
        raise ValueError("community must contain at least one node")
    node_map = evidence.graph.node_map
    unknown = sorted(selected - set(node_map))
    if unknown:
        raise PipelineAlignmentError(
            "community contains unknown canonical node IDs: " + ", ".join(unknown)
        )
    kept_indices = tuple(
        index
        for index, edge in enumerate(evidence.graph.edges)
        if edge.head in selected and edge.tail in selected
    )
    graph = CanonicalGraph(
        nodes=tuple(node for node in evidence.graph.nodes if node.id in selected),
        edges=tuple(evidence.graph.edges[index] for index in kept_indices),
    )
    if evidence.external_store is not None:
        if not graph.edges:
            # Empty induced communities carry no matching evidence and are
            # skipped by the hunt loop before tensorization.
            return GroundedCanonicalGraph(
                graph=graph,
                observed_triples=(),
                edge_event_ids=(),
            )
        return GroundedCanonicalGraph(
            graph=graph,
            external_store=evidence.external_store,
        )
    kept_event_ids = {
        event_id
        for index in kept_indices
        for event_id in evidence.edge_event_ids[index]
    }
    observed = tuple(
        triple
        for triple in evidence.observed_triples
        if triple.edge_id in kept_event_ids
    )
    edge_event_ids = tuple(evidence.edge_event_ids[index] for index in kept_indices)
    return GroundedCanonicalGraph(
        graph=graph,
        observed_triples=observed,
        edge_event_ids=edge_event_ids,
        dropped_event_ids=evidence.dropped_event_ids,
    )


# Naming alias matching the mathematical operation.
induced_subgraph = induced_community_subgraph


_NODE_TYPE_IDS = MappingProxyType(
    {
        EntityType.PROCESS: 0,
        EntityType.FILE: 1,
        EntityType.SOCKET: 2,
        EntityType.OTHER: 3,
    }
)


VectorLike = Union[Tensor, Sequence[float]]


def _freeze_vector_mapping(
    values: Mapping[str, VectorLike], *, relations: bool
) -> Mapping[str, Tensor]:
    if not isinstance(values, Mapping):
        raise TypeError("OOV vectors must be supplied as a mapping")
    frozen = {}
    for raw_key, raw_vector in values.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError("OOV vector IDs must be non-empty text")
        key = canonical_relation(raw_key) if relations else raw_key
        if key in frozen:
            raise ValueError(f"duplicate OOV vector ID after normalization: {key}")
        try:
            if isinstance(raw_vector, Tensor):
                vector = raw_vector.detach().cpu().clone()
                if not vector.is_floating_point():
                    raise TypeError(
                        "tensor-valued OOV vectors must use a floating dtype"
                    )
            else:
                vector = torch.as_tensor(tuple(raw_vector), dtype=torch.float32)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(f"invalid OOV vector for {key!r}: {error}") from error
        if vector.ndim != 1 or vector.numel() == 0:
            raise ValueError(f"OOV vector for {key!r} must be one-dimensional")
        if not torch.isfinite(vector).all().item():
            raise ValueError(f"OOV vector for {key!r} must be finite")
        frozen[key] = vector
    return MappingProxyType(frozen)


@dataclass(frozen=True)
class OOVEmbeddingVectors:
    """Explicit vectors supplied by the caller for one tensorized graph.

    The manuscript does not specify the TransE fit scope or an out-of-
    vocabulary policy.  Consequently, the pipeline never initializes,
    hashes, averages, or otherwise invents an OOV vector.  The two mappings
    must name exactly the entity and relation IDs absent from the fitted
    embedder for the graph being tensorized.
    """

    entity_vectors: Mapping[str, VectorLike] = field(default_factory=dict)
    relation_vectors: Mapping[str, VectorLike] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "entity_vectors",
            _freeze_vector_mapping(self.entity_vectors, relations=False),
        )
        object.__setattr__(
            self,
            "relation_vectors",
            _freeze_vector_mapping(self.relation_vectors, relations=True),
        )


def _canonical_graph_fingerprint(graph: CanonicalGraph) -> str:
    """Hash stable node/edge identities and their canonical row ordering."""

    payload = {
        "nodes": [(node.id, node.type.value) for node in graph.nodes],
        "edges": [
            (edge.head, edge.relation, edge.tail) for edge in graph.edges
        ],
    }
    serialized = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


# Public name used by typed producer artifacts that must agree exactly with
# the matcher/hunt graph identity (which intentionally omits counts/times).
canonical_graph_fingerprint = _canonical_graph_fingerprint


@dataclass(frozen=True)
class TensorizedGraph:
    """GraphTensor plus immutable row/column alignment metadata."""

    tensor: GraphTensor
    graph: CanonicalGraph
    node_ids: Tuple[str, ...]
    edge_triples: Tuple[CanonicalTriple, ...]
    evidence: Optional[GroundedCanonicalGraph] = None
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        node_ids = tuple(self.node_ids)
        edge_triples = tuple(self.edge_triples)
        object.__setattr__(self, "node_ids", node_ids)
        object.__setattr__(self, "edge_triples", edge_triples)
        if node_ids != tuple(node.id for node in self.graph.nodes):
            raise PipelineAlignmentError(
                "tensor node rows do not match canonical graph node order"
            )
        if edge_triples != self.graph.triples:
            raise PipelineAlignmentError(
                "tensor edge columns do not match canonical graph edge order"
            )
        if self.tensor.num_nodes != len(node_ids):
            raise PipelineAlignmentError("tensor node count is misaligned")
        if self.tensor.num_edges != len(edge_triples):
            raise PipelineAlignmentError("tensor edge count is misaligned")
        if self.evidence is not None and self.evidence.graph != self.graph:
            raise PipelineAlignmentError(
                "grounding evidence graph differs from tensorized graph"
            )
        object.__setattr__(
            self, "fingerprint", _canonical_graph_fingerprint(self.graph)
        )

    @property
    def node_index(self) -> Mapping[str, int]:
        return MappingProxyType(
            {node_id: index for index, node_id in enumerate(self.node_ids)}
        )


def tensorize_canonical_graph(
    graph_or_evidence: Union[CanonicalGraph, GroundedCanonicalGraph],
    embedder: TransEEmbedder,
    *,
    oov_vectors: Optional[OOVEmbeddingVectors] = None,
    device: Union[str, torch.device] = "cpu",
) -> TensorizedGraph:
    """Tensorize in canonical order from fitted and explicitly supplied vectors.

    The manuscript leaves both the TransE fitting scope and inference-time OOV
    policy unspecified.  Fitted vocabulary is therefore used verbatim.  If a
    graph contains unseen entity or relation IDs, the caller must pass an
    :class:`OOVEmbeddingVectors` handoff naming every unseen ID exactly; this
    function never synthesizes an embedding.
    """

    if not isinstance(embedder, TransEEmbedder) or not embedder.is_fitted:
        raise PipelineAlignmentError("tensorization requires a fitted TransEEmbedder")
    if isinstance(graph_or_evidence, GroundedCanonicalGraph):
        evidence = graph_or_evidence
        graph = evidence.graph
    elif isinstance(graph_or_evidence, CanonicalGraph):
        evidence = None
        graph = graph_or_evidence
    else:
        raise TypeError("expected CanonicalGraph or GroundedCanonicalGraph")
    if not graph.nodes:
        raise PipelineAlignmentError("cannot tensorize an empty canonical graph")

    node_ids = tuple(node.id for node in graph.nodes)
    edge_triples = graph.triples
    node_index = {node_id: index for index, node_id in enumerate(node_ids)}
    relation_ids = tuple(edge.relation for edge in graph.edges)
    missing_entities = set(node_ids).difference(embedder.entity_ids)
    missing_relations = set(relation_ids).difference(embedder.relation_ids)
    supplied_entities = (
        set(oov_vectors.entity_vectors) if oov_vectors is not None else set()
    )
    supplied_relations = (
        set(oov_vectors.relation_vectors) if oov_vectors is not None else set()
    )
    for label, missing, supplied in (
        ("entity", missing_entities, supplied_entities),
        ("relation", missing_relations, supplied_relations),
    ):
        if missing != supplied:
            absent = sorted(missing.difference(supplied))
            unexpected = sorted(supplied.difference(missing))
            details = []
            if absent:
                details.append(f"missing={absent}")
            if unexpected:
                details.append(f"unexpected={unexpected}")
            raise PipelineAlignmentError(
                f"explicit OOV {label} vector IDs must match exactly: "
                + ", ".join(details)
            )

    embedding_dim = embedder.config.embedding_dim
    try:
        entity_dtype = embedder.entity_vectors(embedder.entity_ids[:1]).dtype
        fitted_node_ids = tuple(
            node_id for node_id in node_ids if node_id not in missing_entities
        )
        fitted_node_values = embedder.entity_vectors(fitted_node_ids)
        fitted_nodes = {
            node_id: fitted_node_values[index]
            for index, node_id in enumerate(fitted_node_ids)
        }
        node_rows = []
        for node_id in node_ids:
            vector = (
                oov_vectors.entity_vectors[node_id]
                if node_id in missing_entities and oov_vectors is not None
                else fitted_nodes[node_id]
            )
            if tuple(vector.shape) != (embedding_dim,):
                raise ValueError(
                    f"entity vector for {node_id!r} must have shape "
                    f"({embedding_dim},)"
                )
            node_rows.append(vector.to(dtype=entity_dtype))
        node_features = torch.stack(node_rows)
        if graph.edges:
            relation_dtype = embedder.relation_vectors(
                embedder.relation_ids[:1]
            ).dtype
            fitted_relation_ids = tuple(
                relation
                for relation in relation_ids
                if relation not in missing_relations
            )
            # A relation can label multiple edges; fetch each fitted ID once.
            unique_fitted_relations = tuple(sorted(set(fitted_relation_ids)))
            fitted_relation_values = embedder.relation_vectors(
                unique_fitted_relations
            )
            fitted_relations = {
                relation: fitted_relation_values[index]
                for index, relation in enumerate(unique_fitted_relations)
            }
            edge_rows = []
            for relation in relation_ids:
                vector = (
                    oov_vectors.relation_vectors[relation]
                    if relation in missing_relations and oov_vectors is not None
                    else fitted_relations[relation]
                )
                if tuple(vector.shape) != (embedding_dim,):
                    raise ValueError(
                        f"relation vector for {relation!r} must have shape "
                        f"({embedding_dim},)"
                    )
                edge_rows.append(vector.to(dtype=relation_dtype))
            edge_features = torch.stack(edge_rows)
        else:
            edge_features = torch.empty(
                (0, embedder.config.embedding_dim), dtype=node_features.dtype
            )
    except (KeyError, ValueError, RuntimeError) as error:
        raise PipelineAlignmentError(
            f"TransE vocabulary does not align with canonical graph: {error}"
        ) from error

    edge_index = torch.tensor(
        [
            [node_index[edge.head] for edge in graph.edges],
            [node_index[edge.tail] for edge in graph.edges],
        ],
        dtype=torch.long,
    )
    if not graph.edges:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    node_types = torch.tensor(
        [_NODE_TYPE_IDS[node.type] for node in graph.nodes], dtype=torch.long
    )
    batch = torch.zeros(len(node_ids), dtype=torch.long)
    target = torch.device(device)
    tensor = GraphTensor(
        node_features=node_features.to(target),
        edge_index=edge_index.to(target),
        edge_features=edge_features.to(target),
        node_types=node_types.to(target),
        batch=batch.to(target),
    )
    return TensorizedGraph(
        tensor=tensor,
        graph=graph,
        node_ids=node_ids,
        edge_triples=edge_triples,
        evidence=evidence,
    )


tensorize_graph = tensorize_canonical_graph


@dataclass(frozen=True)
class BoundMatchingOutput(MatchingOutput):
    """Matcher output bound to the stable identities of both input graphs."""

    query_fingerprint: str
    provenance_fingerprint: str

    def __post_init__(self) -> None:
        for name, value in (
            ("query_fingerprint", self.query_fingerprint),
            ("provenance_fingerprint", self.provenance_fingerprint),
        ):
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{name} must be a SHA-256 hexadecimal digest")


def _validate_matching_output(
    output: MatchingOutput,
    query: TensorizedGraph,
    provenance: TensorizedGraph,
) -> None:
    if not isinstance(output, MatchingOutput):
        raise PipelineMatchError("matcher returned an invalid output type")
    expected_shapes = {
        "logits": (1,),
        "probabilities": (1,),
        "matched": (1,),
        "edge_logits": (provenance.tensor.num_edges,),
        "edge_probabilities": (provenance.tensor.num_edges,),
        "evidence_weights": (provenance.tensor.num_edges,),
        "node_anchor_scores": (provenance.tensor.num_nodes,),
    }
    for field_name, expected in expected_shapes.items():
        value = getattr(output, field_name)
        if not isinstance(value, Tensor) or tuple(value.shape) != expected:
            raise PipelineMatchError(
                f"matcher {field_name} shape must be {expected}"
            )
    if output.matched.dtype is not torch.bool:
        raise PipelineMatchError("matcher matched output must be boolean")
    floating_fields = (
        output.logits,
        output.probabilities,
        output.edge_logits,
        output.edge_probabilities,
        output.evidence_weights,
        output.node_anchor_scores,
        output.query_node_states,
        output.provenance_node_states,
    )
    if any(not torch.isfinite(value).all().item() for value in floating_fields):
        raise PipelineMatchError("matcher output contains NaN or infinity")
    if tuple(output.query_node_states.shape[:1]) != (query.tensor.num_nodes,):
        raise PipelineMatchError("query node-state rows are misaligned")
    if tuple(output.provenance_node_states.shape[:1]) != (
        provenance.tensor.num_nodes,
    ):
        raise PipelineMatchError("provenance node-state rows are misaligned")
    for name, value in (
        ("probabilities", output.probabilities),
        ("edge_probabilities", output.edge_probabilities),
        ("evidence_weights", output.evidence_weights),
        ("node_anchor_scores", output.node_anchor_scores),
    ):
        if torch.any((value < 0) | (value > 1)).item():
            raise PipelineMatchError(f"matcher {name} must lie in [0, 1]")


def execute_match(
    matcher: AttackWeaverMatcher,
    query: TensorizedGraph,
    provenance: TensorizedGraph,
) -> BoundMatchingOutput:
    """Execute deterministic inference and fail closed on any contract error."""

    if not isinstance(matcher, AttackWeaverMatcher):
        raise TypeError("matcher must be an AttackWeaverMatcher")
    if matcher.training:
        raise PipelineMatchError(
            "matcher must be in eval mode; training uses stochastic edge masks"
        )
    try:
        with torch.no_grad():
            output = matcher(query.tensor, provenance.tensor)
    except Exception as error:
        raise PipelineMatchError(f"matching failed: {error}") from error
    _validate_matching_output(output, query, provenance)
    expected_match = output.probabilities >= matcher.config.match_threshold
    if not torch.equal(output.matched, expected_match):
        raise PipelineMatchError("matcher decision is inconsistent with its threshold")
    return BoundMatchingOutput(
        logits=output.logits,
        probabilities=output.probabilities,
        matched=output.matched,
        edge_logits=output.edge_logits,
        edge_probabilities=output.edge_probabilities,
        evidence_weights=output.evidence_weights,
        node_anchor_scores=output.node_anchor_scores,
        query_node_states=output.query_node_states,
        provenance_node_states=output.provenance_node_states,
        query_fingerprint=query.fingerprint,
        provenance_fingerprint=provenance.fingerprint,
    )


run_match = execute_match


@dataclass(frozen=True)
class GroundedReasoningInputs:
    observed_triples: Tuple[ObservedTriple, ...]
    anchors: Tuple[AnchorEntity, ...]
    match_probability: float
    canonical_edge_scores: Tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "observed_triples", tuple(self.observed_triples))
        object.__setattr__(self, "anchors", tuple(self.anchors))
        object.__setattr__(
            self, "canonical_edge_scores", tuple(self.canonical_edge_scores)
        )
        if not self.observed_triples:
            raise PipelineAlignmentError("reasoning requires observed event evidence")
        if not self.anchors:
            raise PipelineAlignmentError("reasoning requires grounded anchor entities")
        if len({triple.edge_id for triple in self.observed_triples}) != len(
            self.observed_triples
        ):
            raise PipelineAlignmentError("reasoning event IDs must be unique")
        if not 0.0 <= self.match_probability <= 1.0:
            raise PipelineAlignmentError("match probability must lie in [0, 1]")


def matching_output_to_reasoning_inputs(
    output: BoundMatchingOutput,
    query: TensorizedGraph,
    provenance: TensorizedGraph,
    *,
    require_match: bool = True,
) -> GroundedReasoningInputs:
    """Ground scores only when they are bound to this exact canonical pair."""

    if not isinstance(query, TensorizedGraph) or not isinstance(
        provenance, TensorizedGraph
    ):
        raise TypeError("query and provenance must be TensorizedGraph instances")
    if not isinstance(output, BoundMatchingOutput):
        raise PipelineMatchError(
            "reasoning conversion requires graph-bound output from execute_match"
        )
    if output.query_fingerprint != query.fingerprint:
        raise PipelineAlignmentError(
            "matcher output query fingerprint does not match the supplied graph"
        )
    if output.provenance_fingerprint != provenance.fingerprint:
        raise PipelineAlignmentError(
            "matcher output provenance fingerprint does not match the supplied graph"
        )
    if provenance.evidence is None:
        raise PipelineAlignmentError(
            "reasoning conversion requires raw-event grounding evidence"
        )
    evidence = provenance.evidence.materialize()
    if tuple(output.matched.shape) != (1,) or output.matched.dtype is not torch.bool:
        raise PipelineMatchError("matched output must be one boolean decision")
    if require_match and not bool(output.matched[0].item()):
        raise MatchRejectedError("graph pair was not matched; reasoning is blocked")
    if tuple(output.probabilities.shape) != (1,) or not torch.isfinite(
        output.probabilities
    ).all().item():
        raise PipelineMatchError("match probability is malformed")
    if tuple(output.edge_probabilities.shape) != (len(provenance.edge_triples),):
        raise PipelineAlignmentError(
            "edge probabilities do not align with canonical provenance edges"
        )
    if tuple(output.node_anchor_scores.shape) != (len(provenance.node_ids),):
        raise PipelineAlignmentError(
            "node anchor scores do not align with canonical provenance nodes"
        )
    if not torch.isfinite(output.edge_probabilities).all().item() or not torch.isfinite(
        output.node_anchor_scores
    ).all().item():
        raise PipelineMatchError("grounding scores must be finite")
    if torch.any(
        (output.edge_probabilities < 0) | (output.edge_probabilities > 1)
    ).item():
        raise PipelineMatchError("edge probabilities must lie in [0, 1]")
    if torch.any(
        (output.node_anchor_scores < 0) | (output.node_anchor_scores > 1)
    ).item():
        raise PipelineMatchError("node anchor scores must lie in [0, 1]")

    observed_map = evidence.observed_by_id
    grounded_events = []
    edge_scores = tuple(
        float(value) for value in output.edge_probabilities.detach().cpu().tolist()
    )
    for edge_index, (edge, score) in enumerate(
        zip(evidence.graph.edges, edge_scores)
    ):
        event_ids = evidence.edge_event_ids[edge_index]
        if not event_ids:
            raise PipelineAlignmentError(
                "canonical edge has no raw events during reasoning conversion"
            )
        for event_id in event_ids:
            original = observed_map.get(event_id)
            if original is None:
                raise PipelineAlignmentError(
                    f"reasoning conversion refers to unknown event: {event_id}"
                )
            if (original.source, original.relation, original.target) != (
                edge.head,
                edge.relation,
                edge.tail,
            ):
                raise PipelineAlignmentError(
                    "reasoning conversion would invent or reverse an event"
                )
            grounded_events.append(
                replace(original, relation_importance_score=score)
            )

    grounded_events.sort(key=lambda triple: triple.edge_id)
    incident_nodes = {
        node_id
        for triple in grounded_events
        for node_id in (triple.source, triple.target)
    }
    node_scores = output.node_anchor_scores.detach().cpu().tolist()
    node_score_by_id = {
        node_id: float(node_scores[index])
        for index, node_id in enumerate(provenance.node_ids)
    }
    grounded_events = [
        replace(
            triple,
            source_entity_importance_score=node_score_by_id[triple.source],
            target_entity_importance_score=node_score_by_id[triple.target],
        )
        for triple in grounded_events
    ]
    anchors = tuple(
        sorted(
            (
                AnchorEntity(node_id, node_score_by_id[node_id])
                for index, node_id in enumerate(provenance.node_ids)
                if node_id in incident_nodes
            ),
            key=lambda anchor: (-anchor.score, anchor.entity_id),
        )
    )
    probability = float(output.probabilities[0].detach().cpu())
    if not 0.0 <= probability <= 1.0:
        raise PipelineMatchError("match probability must lie in [0, 1]")
    return GroundedReasoningInputs(
        observed_triples=tuple(grounded_events),
        anchors=anchors,
        match_probability=probability,
        canonical_edge_scores=edge_scores,
    )


ground_reasoning_inputs = matching_output_to_reasoning_inputs


def execute_reasoning(
    report: str,
    inputs: GroundedReasoningInputs,
    *,
    backend: Optional[ReasoningBackend] = None,
    config: Optional[ReasoningConfig] = None,
) -> ReasoningResult:
    """Run the existing bounded reasoner over matcher-grounded events only."""

    if not isinstance(inputs, GroundedReasoningInputs):
        raise TypeError("inputs must be GroundedReasoningInputs")
    reasoner = GroundedReasoner(
        inputs.observed_triples, backend=backend, config=config
    )
    return reasoner.reason(report, inputs.anchors)


run_reasoning = execute_reasoning


__all__ = [
    "BoundMatchingOutput",
    "EventRecord",
    "GroundedCanonicalGraph",
    "GroundedReasoningInputs",
    "IdentifiedAuditEvent",
    "MatchRejectedError",
    "OOVEmbeddingVectors",
    "PipelineAlignmentError",
    "PipelineError",
    "PipelineEvent",
    "PipelineMatchError",
    "TensorizedGraph",
    "build_grounded_canonical_graph",
    "build_grounded_graph",
    "build_external_grounded_graph",
    "canonical_graph_fingerprint",
    "execute_match",
    "execute_reasoning",
    "ground_reasoning_inputs",
    "induced_community_subgraph",
    "induced_subgraph",
    "matching_output_to_reasoning_inputs",
    "run_match",
    "run_reasoning",
    "simplify_grounded_graph",
    "tensorize_canonical_graph",
    "tensorize_graph",
]
