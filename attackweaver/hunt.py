"""End-to-end AttackWeaver threat-hunting orchestration.

The orchestration layer keeps every boundary auditable: raw event IDs survive
canonicalization and partitioning, each community match is graph-bound, and
the final attack paths contain only events from the supplied audit stream.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from contextlib import nullcontext
import math
from time import perf_counter
from types import MappingProxyType
from typing import Callable, Dict, Iterable, Mapping, Optional, Tuple

from .config import PartitionConfig, ReasoningConfig
from .embedding import TransEEmbedder
from .graph import CanonicalGraph, CanonicalTriple, GraphBuildConfig
from .external_events import (
    ExternalGroundedReasoner,
    StrictJsonlEventSource,
    ordered_event_id_sha256,
    ordered_relation_score_sha256,
)
from .matching import AttackWeaverMatcher
from .partition import PartitionResult, partition_graph
from .pipeline import (
    BoundMatchingOutput,
    GroundedCanonicalGraph,
    GroundedReasoningInputs,
    IdentifiedAuditEvent,
    OOVEmbeddingVectors,
    build_external_grounded_graph,
    build_grounded_graph,
    execute_match,
    execute_reasoning,
    ground_reasoning_inputs,
    induced_community_subgraph,
    simplify_grounded_graph,
    TensorizedGraph,
    tensorize_graph,
)
from .reasoning import AnchorEntity, ObservedTriple, ReasoningBackend, ReasoningResult
from .query import (
    QueryGraphArtifact,
    canonical_graph_sha256,
    canonical_json_sha256,
)
from .resource_monitor import StageResourceBook
from .simplification import SimplificationConfig


class HuntPipelineError(RuntimeError):
    """Raised when an end-to-end hunt violates its release contract."""


_REVIEWED_QUERY_CONTAINMENT_VERSION = (
    "attackweaver.reviewed-query-containment.v1"
)
_REVIEWED_QUERY_CONTAINMENT_SCOPE = (
    "full_grounded_graph_before_simplification"
)


OOVResolver = Callable[[CanonicalGraph], Optional[OOVEmbeddingVectors]]
Partitioner = Callable[[CanonicalGraph, PartitionConfig], PartitionResult]
MatchExecutor = Callable[
    [AttackWeaverMatcher, TensorizedGraph, TensorizedGraph], BoundMatchingOutput
]
ReasoningInputTransform = Callable[[GroundedReasoningInputs], GroundedReasoningInputs]
RuntimeTensorizer = Callable[
    [object], TensorizedGraph
]
TensorizerFactory = Callable[[CanonicalGraph, CanonicalGraph], RuntimeTensorizer]


def _jsonable(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items())}
    if isinstance(value, (set, frozenset, tuple, list)):
        items = [_jsonable(item) for item in value]
        return sorted(items) if isinstance(value, (set, frozenset)) else items
    return value


def _validate_sha256_mapping(values: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(values, Mapping):
        raise TypeError("asset_sha256 must be a mapping")
    normalized: Dict[str, str] = {}
    for name, digest in values.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("asset hash names must be non-empty text")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"asset hash for {name!r} must be lowercase SHA-256")
        normalized[name.strip()] = digest
    return MappingProxyType(dict(sorted(normalized.items())))


def _validate_reviewed_query_containment(
    value: Optional[Mapping[str, object]],
) -> Optional[Mapping[str, object]]:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError("reviewed_query_containment must be a mapping or None")
    expected = {
        "attack_edge_count",
        "attack_node_count",
        "contained",
        "format_version",
        "full_graph_sha256",
        "query_artifact_sha256",
        "review_consensus_sha256",
        "reviewed_attack_annotation_sha256",
        "reviewed_query_graph_sha256",
        "verification_scope",
    }
    if set(value) != expected:
        raise ValueError(
            "reviewed_query_containment has an invalid signed result schema"
        )
    if value["format_version"] != _REVIEWED_QUERY_CONTAINMENT_VERSION:
        raise ValueError("unsupported reviewed-query containment format")
    if value["verification_scope"] != _REVIEWED_QUERY_CONTAINMENT_SCOPE:
        raise ValueError("reviewed-query containment uses the wrong graph scope")
    if value["contained"] is not True:
        raise ValueError("a hunt manifest cannot record failed containment")
    for name in ("attack_node_count", "attack_edge_count"):
        count = value[name]
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"reviewed-query {name} must be a positive integer")
    for name in (
        "full_graph_sha256",
        "query_artifact_sha256",
        "review_consensus_sha256",
        "reviewed_attack_annotation_sha256",
        "reviewed_query_graph_sha256",
    ):
        digest = value[name]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"reviewed-query {name} must be lowercase SHA-256")
    return MappingProxyType(dict(value))


def verify_reviewed_query_containment(
    query_artifact: QueryGraphArtifact, full_graph: CanonicalGraph
) -> Mapping[str, object]:
    """Require every three-review attack annotation in the built audit graph.

    This gate intentionally runs on the already-built full provenance graph,
    before simplification or partitioning.  It proves that a scalability slice
    contains the fixed reviewed attack scenario without reading any evaluation
    ground-truth artifact or rescanning the source release.
    """

    if not isinstance(query_artifact, QueryGraphArtifact):
        raise TypeError("query_artifact must be a QueryGraphArtifact")
    if not isinstance(full_graph, CanonicalGraph):
        raise TypeError("full_graph must be a CanonicalGraph")
    review = query_artifact.reviews[0]
    graph_nodes = {node.id for node in full_graph.nodes}
    missing_nodes = tuple(sorted(set(review.attack_node_ids) - graph_nodes))
    if missing_nodes:
        raise HuntPipelineError(
            "reviewed query containment failed: full graph is missing attack "
            f"nodes {missing_nodes!r}"
        )
    graph_edges = set(full_graph.triples)
    missing_edges = tuple(sorted(set(review.attack_edges) - graph_edges))
    if missing_edges:
        rendered = tuple(
            (edge.head, edge.relation, edge.tail) for edge in missing_edges
        )
        raise HuntPipelineError(
            "reviewed query containment failed: full graph is missing attack "
            f"edges {rendered!r}"
        )
    annotation = {
        "attack_edges": [
            {"head": edge.head, "relation": edge.relation, "tail": edge.tail}
            for edge in review.attack_edges
        ],
        "attack_node_ids": list(review.attack_node_ids),
    }
    result: Mapping[str, object] = {
        "attack_edge_count": len(review.attack_edges),
        "attack_node_count": len(review.attack_node_ids),
        "contained": True,
        "format_version": _REVIEWED_QUERY_CONTAINMENT_VERSION,
        "full_graph_sha256": canonical_graph_sha256(full_graph),
        "query_artifact_sha256": query_artifact.artifact_sha256,
        "review_consensus_sha256": query_artifact.consensus_sha256,
        "reviewed_attack_annotation_sha256": canonical_json_sha256(annotation),
        "reviewed_query_graph_sha256": query_artifact.graph_sha256,
        "verification_scope": _REVIEWED_QUERY_CONTAINMENT_SCOPE,
    }
    verified = _validate_reviewed_query_containment(result)
    assert verified is not None
    return verified


@dataclass(frozen=True)
class HuntManifest:
    """Configuration and asset identities bound to one hunt result."""

    query_fingerprint: str
    provenance_fingerprint: str
    partition_config: Mapping[str, object]
    matching_config: Mapping[str, object]
    reasoning_config: Mapping[str, object]
    embedding_config: Mapping[str, object]
    simplification: Mapping[str, object]
    asset_sha256: Mapping[str, str]
    reviewed_query_containment: Optional[Mapping[str, object]] = None

    def __post_init__(self) -> None:
        for name in ("query_fingerprint", "provenance_fingerprint"):
            value = getattr(self, name)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        for name in (
            "partition_config",
            "matching_config",
            "reasoning_config",
            "embedding_config",
            "simplification",
        ):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping")
            object.__setattr__(self, name, MappingProxyType(dict(value)))
        object.__setattr__(
            self, "asset_sha256", _validate_sha256_mapping(self.asset_sha256)
        )
        object.__setattr__(
            self,
            "reviewed_query_containment",
            _validate_reviewed_query_containment(
                self.reviewed_query_containment
            ),
        )

    def as_dict(self) -> Dict[str, object]:
        payload = {
            "query_fingerprint": self.query_fingerprint,
            "provenance_fingerprint": self.provenance_fingerprint,
            "partition_config": dict(self.partition_config),
            "matching_config": dict(self.matching_config),
            "reasoning_config": dict(self.reasoning_config),
            "embedding_config": dict(self.embedding_config),
            "simplification": dict(self.simplification),
            "asset_sha256": dict(self.asset_sha256),
        }
        if self.reviewed_query_containment is not None:
            payload["reviewed_query_containment"] = dict(
                self.reviewed_query_containment
            )
        return payload


@dataclass(frozen=True)
class CommunityHuntResult:
    """One provenance community and its graph-bound matching evidence."""

    community_id: int
    node_ids: Tuple[str, ...]
    graph_fingerprint: str
    match_probability: float
    matched: bool
    raw_event_ids: Tuple[str, ...]
    relation_scores: Tuple[Tuple[str, float], ...]
    entity_scores: Tuple[Tuple[str, float], ...]
    raw_event_count: Optional[int] = None
    raw_event_ids_sha256: Optional[str] = None
    relation_scores_sha256: Optional[str] = None
    compact_lineage: bool = False

    def __post_init__(self) -> None:
        if self.community_id < 0:
            raise ValueError("community_id must be non-negative")
        object.__setattr__(self, "node_ids", tuple(self.node_ids))
        raw_event_ids = tuple(self.raw_event_ids)
        relation_scores = tuple(self.relation_scores)
        object.__setattr__(self, "raw_event_ids", raw_event_ids)
        object.__setattr__(self, "relation_scores", relation_scores)
        object.__setattr__(self, "entity_scores", tuple(self.entity_scores))
        if not math.isfinite(self.match_probability) or not (
            0.0 <= self.match_probability <= 1.0
        ):
            raise ValueError("match_probability must lie in [0, 1]")
        if tuple(sorted(raw_event_ids)) != raw_event_ids or len(raw_event_ids) != len(
            set(raw_event_ids)
        ):
            raise ValueError("raw_event_ids must be sorted and unique")
        if tuple(sorted(relation_scores)) != relation_scores:
            raise ValueError("relation_scores must be sorted by event ID")
        score_ids = tuple(event_id for event_id, _ in relation_scores)
        if len(score_ids) != len(set(score_ids)) or not set(score_ids).issubset(
            raw_event_ids
        ):
            raise ValueError(
                "relation_scores must identify unique inline raw events"
            )
        if not isinstance(self.compact_lineage, bool):
            raise TypeError("compact_lineage must be boolean")
        count = len(raw_event_ids) if self.raw_event_count is None else self.raw_event_count
        if isinstance(count, bool) or not isinstance(count, int) or count < len(raw_event_ids):
            raise ValueError("raw_event_count must cover every inline event ID")
        if not self.compact_lineage and count != len(raw_event_ids):
            raise ValueError("non-compact lineage must inline every event ID")
        object.__setattr__(self, "raw_event_count", count)
        expected_ids_digest = ordered_event_id_sha256(raw_event_ids)
        expected_scores_digest = ordered_relation_score_sha256(relation_scores)
        for name, supplied, expected in (
            ("raw_event_ids_sha256", self.raw_event_ids_sha256, expected_ids_digest),
            ("relation_scores_sha256", self.relation_scores_sha256, expected_scores_digest),
        ):
            if supplied is None:
                if self.compact_lineage:
                    raise ValueError(f"compact lineage requires {name}")
                supplied = expected
            if (
                not isinstance(supplied, str)
                or len(supplied) != 64
                or any(character not in "0123456789abcdef" for character in supplied)
            ):
                raise ValueError(f"{name} must be lowercase SHA-256")
            if not self.compact_lineage and supplied != expected:
                raise ValueError(f"{name} differs from inline lineage")
            object.__setattr__(self, name, supplied)


@dataclass(frozen=True)
class HuntResult:
    """Complete, provenance-grounded output for one threat report."""

    manifest: HuntManifest
    partition: PartitionResult
    communities: Tuple[CommunityHuntResult, ...]
    reasoning: Optional[ReasoningResult]
    attack_event_ids: Tuple[str, ...]
    observed_event_count: int
    stage_seconds: Mapping[str, float] = field(default_factory=dict)
    stage_resources: Mapping[str, Mapping[str, object]] = field(
        default_factory=dict
    )
    stage_intervals: Mapping[str, Tuple[int, int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "communities", tuple(self.communities))
        object.__setattr__(self, "attack_event_ids", tuple(self.attack_event_ids))
        if self.observed_event_count <= 0:
            raise ValueError("observed_event_count must be positive")
        if len(set(self.attack_event_ids)) != len(self.attack_event_ids):
            raise ValueError("attack_event_ids must be unique")
        if self.reasoning is None and self.attack_event_ids:
            raise ValueError("attack events require a grounded reasoning result")
        stages: Dict[str, float] = {}
        for name, duration in self.stage_seconds.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("stage names must be non-empty text")
            if (
                isinstance(duration, bool)
                or not isinstance(duration, (int, float))
                or not math.isfinite(float(duration))
                or duration < 0
            ):
                raise ValueError("stage durations must be finite and non-negative")
            stages[name] = float(duration)
        object.__setattr__(
            self, "stage_seconds", MappingProxyType(dict(sorted(stages.items())))
        )
        resources: Dict[str, Mapping[str, object]] = {}
        for name, payload in self.stage_resources.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("stage resource names must be non-empty text")
            if not isinstance(payload, Mapping):
                raise TypeError("stage resource payloads must be mappings")
            resources[name] = MappingProxyType(dict(payload))
        object.__setattr__(
            self,
            "stage_resources",
            MappingProxyType(dict(sorted(resources.items()))),
        )
        intervals: Dict[str, Tuple[int, int]] = {}
        for name, raw_interval in self.stage_intervals.items():
            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(raw_interval, (tuple, list))
                or len(raw_interval) != 2
            ):
                raise ValueError("stage intervals must map names to start/end pairs")
            started, ended = raw_interval
            if (
                isinstance(started, bool)
                or not isinstance(started, int)
                or isinstance(ended, bool)
                or not isinstance(ended, int)
                or started < 0
                or ended <= started
            ):
                raise ValueError("stage monotonic intervals must be increasing integers")
            intervals[name] = (started, ended)
        if intervals and set(intervals) != set(resources):
            raise ValueError("stage intervals and resource snapshots must align")
        object.__setattr__(
            self,
            "stage_intervals",
            MappingProxyType(dict(sorted(intervals.items()))),
        )

    @property
    def matched_community_ids(self) -> Tuple[int, ...]:
        return tuple(
            community.community_id
            for community in self.communities
            if community.matched
        )


class AttackWeaverPipeline:
    """Execute partition, match, score binding, and global grounded reasoning."""

    def __init__(
        self,
        *,
        embedder: TransEEmbedder,
        matcher: AttackWeaverMatcher,
        partition_config: PartitionConfig,
        reasoning_config: Optional[ReasoningConfig] = None,
        reasoning_backend: Optional[ReasoningBackend] = None,
        graph_build_config: Optional[GraphBuildConfig] = None,
        simplification_config: Optional[SimplificationConfig] = SimplificationConfig(),
        query_oov_vectors: Optional[OOVEmbeddingVectors] = None,
        provenance_oov_resolver: Optional[OOVResolver] = None,
        partitioner: Partitioner = partition_graph,
        match_executor: MatchExecutor = execute_match,
        reasoning_input_transform: Optional[ReasoningInputTransform] = None,
        reasoning_enabled: bool = True,
        tensorizer_factory: Optional[TensorizerFactory] = None,
        embedding_config_override: Optional[Mapping[str, object]] = None,
        asset_sha256: Optional[Mapping[str, str]] = None,
        external_inline_event_limit: int = 100_000,
        external_candidate_limit: int = 4096,
    ) -> None:
        if not isinstance(embedder, TransEEmbedder) or not embedder.is_fitted:
            raise TypeError("embedder must be a fitted TransEEmbedder")
        if not isinstance(matcher, AttackWeaverMatcher):
            raise TypeError("matcher must be an AttackWeaverMatcher")
        if matcher.training:
            raise ValueError("matcher must be in deterministic evaluation mode")
        if not isinstance(partition_config, PartitionConfig):
            raise TypeError("partition_config must be a PartitionConfig")
        if not callable(partitioner):
            raise TypeError("partitioner must be callable")
        if not callable(match_executor):
            raise TypeError("match_executor must be callable")
        if reasoning_input_transform is not None and not callable(
            reasoning_input_transform
        ):
            raise TypeError("reasoning_input_transform must be callable")
        if not isinstance(reasoning_enabled, bool):
            raise TypeError("reasoning_enabled must be boolean")
        if tensorizer_factory is not None and not callable(tensorizer_factory):
            raise TypeError("tensorizer_factory must be callable")
        if embedding_config_override is not None and not isinstance(
            embedding_config_override, Mapping
        ):
            raise TypeError("embedding_config_override must be a mapping")
        if provenance_oov_resolver is not None and not callable(
            provenance_oov_resolver
        ):
            raise TypeError("provenance_oov_resolver must be callable")
        for name, value in (
            ("external_inline_event_limit", external_inline_event_limit),
            ("external_candidate_limit", external_candidate_limit),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.embedder = embedder
        self.matcher = matcher
        self.partition_config = partition_config
        self.reasoning_config = reasoning_config or ReasoningConfig()
        if external_candidate_limit < self.reasoning_config.top_k:
            raise ValueError("external_candidate_limit must be at least reasoning top_k")
        self.reasoning_backend = reasoning_backend
        self.graph_build_config = graph_build_config
        if simplification_config is not None and not isinstance(
            simplification_config, SimplificationConfig
        ):
            raise TypeError(
                "simplification_config must be SimplificationConfig or None"
            )
        self.simplification_config = simplification_config
        self.query_oov_vectors = query_oov_vectors
        self.provenance_oov_resolver = provenance_oov_resolver
        self.partitioner = partitioner
        self.match_executor = match_executor
        self.reasoning_input_transform = reasoning_input_transform
        self.reasoning_enabled = reasoning_enabled
        self.tensorizer_factory = tensorizer_factory
        self.embedding_config_override = (
            None
            if embedding_config_override is None
            else MappingProxyType(dict(embedding_config_override))
        )
        self.asset_sha256 = _validate_sha256_mapping(asset_sha256 or {})
        self.external_inline_event_limit = external_inline_event_limit
        self.external_candidate_limit = external_candidate_limit

    def _oov_for(self, graph: CanonicalGraph) -> Optional[OOVEmbeddingVectors]:
        if self.provenance_oov_resolver is None:
            return None
        result = self.provenance_oov_resolver(graph)
        if result is not None and not isinstance(result, OOVEmbeddingVectors):
            raise HuntPipelineError(
                "provenance_oov_resolver must return OOVEmbeddingVectors or None"
            )
        return result

    @staticmethod
    def _merge_reasoning_inputs(
        full_observed: Tuple[ObservedTriple, ...],
        matched_inputs: Tuple[GroundedReasoningInputs, ...],
    ) -> GroundedReasoningInputs:
        if not matched_inputs:
            raise HuntPipelineError("at least one matched community is required")
        by_event = {triple.edge_id: triple for triple in full_observed}
        anchors: Dict[str, AnchorEntity] = {}
        probabilities = []
        for inputs in matched_inputs:
            probabilities.append(inputs.match_probability)
            for triple in inputs.observed_triples:
                original = by_event.get(triple.edge_id)
                if original is None:
                    raise HuntPipelineError(
                        "matched community refers to an event outside the audit stream"
                    )
                by_event[triple.edge_id] = ObservedTriple(
                    edge_id=original.edge_id,
                    source=original.source,
                    relation=original.relation,
                    target=original.target,
                    timestamp=original.timestamp,
                    relation_importance_score=max(
                        original.relation_importance_score,
                        triple.relation_importance_score,
                    ),
                    source_entity_importance_score=max(
                        original.source_entity_importance_score,
                        triple.source_entity_importance_score,
                    ),
                    target_entity_importance_score=max(
                        original.target_entity_importance_score,
                        triple.target_entity_importance_score,
                    ),
                )
            for anchor in inputs.anchors:
                current = anchors.get(anchor.entity_id)
                if current is None or anchor.score > current.score:
                    anchors[anchor.entity_id] = anchor
        return GroundedReasoningInputs(
            observed_triples=tuple(by_event[event_id] for event_id in sorted(by_event)),
            anchors=tuple(
                sorted(
                    anchors.values(),
                    key=lambda anchor: (-anchor.score, anchor.entity_id),
                )
            ),
            match_probability=max(probabilities),
            canonical_edge_scores=tuple(
                by_event[event_id].relation_importance_score
                for event_id in sorted(by_event)
            ),
        )

    def hunt(
        self,
        report: str,
        query_graph: CanonicalGraph,
        audit_events: Iterable[IdentifiedAuditEvent],
        *,
        node_attributes: Optional[Mapping[str, Mapping[str, object]]] = None,
        stage_resource_book: Optional[StageResourceBook] = None,
        required_reviewed_query: Optional[QueryGraphArtifact] = None,
    ) -> HuntResult:
        """Run a hunt and deterministically release any external event store."""

        external_stores = []
        try:
            return self._hunt_impl(
                report,
                query_graph,
                audit_events,
                node_attributes=node_attributes,
                stage_resource_book=stage_resource_book,
                required_reviewed_query=required_reviewed_query,
                _external_stores=external_stores,
            )
        finally:
            for store in reversed(external_stores):
                store.close()

    def _hunt_impl(
        self,
        report: str,
        query_graph: CanonicalGraph,
        audit_events: Iterable[IdentifiedAuditEvent],
        *,
        node_attributes: Optional[Mapping[str, Mapping[str, object]]] = None,
        stage_resource_book: Optional[StageResourceBook] = None,
        required_reviewed_query: Optional[QueryGraphArtifact] = None,
        _external_stores: Optional[list] = None,
    ) -> HuntResult:
        if not isinstance(report, str) or not report.strip():
            raise ValueError("report must be non-empty text")
        if not isinstance(query_graph, CanonicalGraph):
            raise TypeError("query_graph must be a CanonicalGraph")
        if stage_resource_book is not None and not isinstance(
            stage_resource_book, StageResourceBook
        ):
            raise TypeError("stage_resource_book must be a StageResourceBook or None")
        if required_reviewed_query is not None and not isinstance(
            required_reviewed_query, QueryGraphArtifact
        ):
            raise TypeError(
                "required_reviewed_query must be a QueryGraphArtifact or None"
            )
        measure = (
            (lambda name: nullcontext())
            if stage_resource_book is None
            else stage_resource_book.measure
        )
        total_started = perf_counter()
        preparation_started = total_started
        with measure("graph_preparation"):
            if isinstance(audit_events, StrictJsonlEventSource):
                full_evidence = build_external_grounded_graph(
                    audit_events, self.graph_build_config
                )
                if _external_stores is not None:
                    assert full_evidence.external_store is not None
                    _external_stores.append(full_evidence.external_store)
            else:
                full_evidence = build_grounded_graph(
                    audit_events, self.graph_build_config
                )
            reviewed_query_containment = (
                None
                if required_reviewed_query is None
                else verify_reviewed_query_containment(
                    required_reviewed_query, full_evidence.graph
                )
            )
            simplification_payload: Dict[str, object] = {"enabled": False}
            if self.simplification_config is not None:
                full_evidence, simplification_manifest = simplify_grounded_graph(
                    full_evidence,
                    self.simplification_config,
                    node_attributes=node_attributes,
                )
                simplification_payload = {
                    "enabled": True,
                    "config": self.simplification_config.to_dict(),
                    "manifest": simplification_manifest.to_dict(),
                }
            compact_mode = (
                full_evidence.is_external
                and full_evidence.observed_event_count
                > self.external_inline_event_limit
            )
            if compact_mode:
                simplification_payload["grounding_storage"] = {
                    "candidate_limit": self.external_candidate_limit,
                    "compact_lineage": compact_mode,
                    "inline_event_limit": self.external_inline_event_limit,
                    "mode": "sqlite",
                }
            if full_evidence.is_external and not compact_mode:
                # Preserve byte-for-byte result semantics for normal small
                # inputs while still exercising the streaming/SQLite reader.
                full_evidence = full_evidence.materialize()
        preparation_seconds = perf_counter() - preparation_started
        partition_started = perf_counter()
        with measure("partition"):
            partition = self.partitioner(full_evidence.graph, self.partition_config)
            if not isinstance(partition, PartitionResult):
                raise HuntPipelineError("partitioner returned an invalid result")
        partition_seconds = perf_counter() - partition_started
        search_started = perf_counter()
        with measure("search"):
            runtime_tensorizer = (
                None
                if self.tensorizer_factory is None
                else self.tensorizer_factory(query_graph, full_evidence.graph)
            )
            if runtime_tensorizer is not None and not callable(runtime_tensorizer):
                raise HuntPipelineError("tensorizer_factory returned a non-callable")

            def tensorize_runtime(
                value: object,
                *,
                oov_vectors: Optional[OOVEmbeddingVectors] = None,
            ) -> TensorizedGraph:
                if runtime_tensorizer is not None:
                    result = runtime_tensorizer(value)
                    if not isinstance(result, TensorizedGraph):
                        raise HuntPipelineError(
                            "runtime tensorizer returned an invalid graph"
                        )
                    return result
                return tensorize_graph(
                    value,  # type: ignore[arg-type]
                    self.embedder,
                    oov_vectors=oov_vectors,
                )

            query = tensorize_runtime(
                query_graph, oov_vectors=self.query_oov_vectors
            )
            full_tensor = tensorize_runtime(
                full_evidence,
                oov_vectors=self._oov_for(full_evidence.graph),
            )

            community_results = []
            matched_inputs = []
            compact_communities = []
            external_edge_scores: Dict[CanonicalTriple, float] = {}
            external_node_scores: Dict[str, float] = {}
            external_anchors: Dict[str, AnchorEntity] = {}
            for community_id, node_ids in enumerate(partition.communities):
                evidence = induced_community_subgraph(full_evidence, node_ids)
                if evidence.observed_event_count == 0:
                    continue
                tensorized = tensorize_runtime(
                    evidence,
                    oov_vectors=self._oov_for(evidence.graph),
                )
                output = self.match_executor(self.matcher, query, tensorized)
                probability = float(output.probabilities[0].detach().cpu())
                matched = bool(output.matched[0].detach().cpu())
                event_scores = []
                node_scores = tuple(
                    (
                        node_id,
                        float(output.node_anchor_scores[index].detach().cpu()),
                    )
                    for index, node_id in enumerate(tensorized.node_ids)
                )
                edge_scores = {
                    CanonicalTriple(edge.head, edge.relation, edge.tail): float(
                        output.edge_probabilities[index].detach().cpu()
                    )
                    for index, edge in enumerate(evidence.graph.edges)
                }
                if compact_mode:
                    assert evidence.external_store is not None
                    lineage = evidence.external_store.lineage(
                        evidence.graph, edge_scores
                    )
                    if matched:
                        incident_nodes = {
                            endpoint
                            for edge in evidence.graph.edges
                            for endpoint in (edge.head, edge.tail)
                        }
                        for node_id, score in node_scores:
                            external_node_scores[node_id] = max(
                                external_node_scores.get(node_id, 0.0), score
                            )
                            if node_id in incident_nodes:
                                current = external_anchors.get(node_id)
                                if current is None or score > current.score:
                                    external_anchors[node_id] = AnchorEntity(
                                        node_id, score
                                    )
                        for triple, score in edge_scores.items():
                            external_edge_scores[triple] = max(
                                external_edge_scores.get(triple, 0.0), score
                            )
                    compact_communities.append(
                        (len(community_results), evidence.graph, edge_scores)
                    )
                    community_results.append(
                        CommunityHuntResult(
                            community_id=community_id,
                            node_ids=tuple(sorted(node_ids)),
                            graph_fingerprint=tensorized.fingerprint,
                            match_probability=probability,
                            matched=matched,
                            raw_event_ids=(),
                            relation_scores=(),
                            entity_scores=tuple(sorted(node_scores)),
                            raw_event_count=lineage.event_count,
                            raw_event_ids_sha256=(
                                lineage.ordered_event_ids_sha256
                            ),
                            relation_scores_sha256=(
                                lineage.ordered_relation_scores_sha256
                            ),
                            compact_lineage=True,
                        )
                    )
                    continue
                if matched:
                    grounded = ground_reasoning_inputs(output, query, tensorized)
                    matched_inputs.append(grounded)
                    event_scores = [
                        (triple.edge_id, triple.relation_importance_score)
                        for triple in grounded.observed_triples
                    ]
                else:
                    for edge_index, event_ids in enumerate(evidence.edge_event_ids):
                        score = float(
                            output.edge_probabilities[edge_index].detach().cpu()
                        )
                        event_scores.extend(
                            (event_id, score) for event_id in event_ids
                        )
                community_results.append(
                    CommunityHuntResult(
                        community_id=community_id,
                        node_ids=tuple(sorted(node_ids)),
                        graph_fingerprint=tensorized.fingerprint,
                        match_probability=probability,
                        matched=matched,
                        raw_event_ids=tuple(
                            sorted(
                                triple.edge_id
                                for triple in evidence.observed_triples
                            )
                        ),
                        relation_scores=tuple(sorted(event_scores)),
                        entity_scores=tuple(sorted(node_scores)),
                    )
                )
        search_seconds = perf_counter() - search_started

        reconstruction_started = perf_counter()
        with measure("reconstruction"):
            reasoning: Optional[ReasoningResult] = None
            attack_event_ids: Tuple[str, ...] = tuple()
            if compact_mode and external_anchors and self.reasoning_enabled:
                if self.reasoning_input_transform is not None:
                    raise HuntPipelineError(
                        "external compact reasoning does not accept an in-memory "
                        "reasoning_input_transform"
                    )
                assert full_evidence.external_store is not None
                backend = self.reasoning_backend
                if backend is None:
                    from .backends import DeterministicScoreBackend

                    backend = DeterministicScoreBackend()
                reasoner = ExternalGroundedReasoner(
                    full_evidence.external_store,
                    external_edge_scores,
                    external_node_scores,
                    backend,
                    self.reasoning_config,
                    candidate_limit=self.external_candidate_limit,
                )
                reasoning = reasoner.reason(
                    report,
                    tuple(
                        sorted(
                            external_anchors.values(),
                            key=lambda anchor: (-anchor.score, anchor.entity_id),
                        )
                    ),
                )
                attack_event_ids = tuple(
                    sorted(
                        {
                            edge_id
                            for path in reasoning.paths
                            for edge_id in path.edge_ids
                        }
                    )
                )
                for result_index, community_graph, edge_scores in compact_communities:
                    inline_ids, inline_scores = (
                        full_evidence.external_store.selected_event_rows(
                            community_graph, attack_event_ids, edge_scores
                        )
                    )
                    community_results[result_index] = replace(
                        community_results[result_index],
                        raw_event_ids=inline_ids,
                        relation_scores=inline_scores,
                    )
            elif matched_inputs and self.reasoning_enabled:
                global_inputs = self._merge_reasoning_inputs(
                    full_evidence.observed_triples, tuple(matched_inputs)
                )
                if self.reasoning_input_transform is not None:
                    transformed = self.reasoning_input_transform(global_inputs)
                    if not isinstance(transformed, GroundedReasoningInputs):
                        raise HuntPipelineError(
                            "reasoning input transform returned an invalid value"
                        )
                    global_inputs = transformed
                reasoning = execute_reasoning(
                    report,
                    global_inputs,
                    backend=self.reasoning_backend,
                    config=self.reasoning_config,
                )
                attack_event_ids = tuple(
                    sorted(
                        {
                            edge_id
                            for path in reasoning.paths
                            for edge_id in path.edge_ids
                        }
                    )
                )
        reconstruction_seconds = perf_counter() - reconstruction_started

        manifest = HuntManifest(
            query_fingerprint=query.fingerprint,
            provenance_fingerprint=full_tensor.fingerprint,
            partition_config=asdict(self.partition_config),
            matching_config=asdict(self.matcher.config),
            reasoning_config=asdict(self.reasoning_config),
            embedding_config=(
                asdict(self.embedder.config)
                if self.embedding_config_override is None
                else dict(self.embedding_config_override)
            ),
            simplification=simplification_payload,
            asset_sha256=self.asset_sha256,
            reviewed_query_containment=reviewed_query_containment,
        )
        observed_event_count = full_evidence.observed_event_count
        result = HuntResult(
            manifest=manifest,
            partition=partition,
            communities=tuple(community_results),
            reasoning=reasoning,
            attack_event_ids=attack_event_ids,
            observed_event_count=observed_event_count,
            stage_seconds={
                "graph_preparation": preparation_seconds,
                "partition": partition_seconds,
                "search": search_seconds,
                "reconstruction": reconstruction_seconds,
                "total": perf_counter() - total_started,
            },
            stage_resources=(
                {}
                if stage_resource_book is None
                else stage_resource_book.to_dict()
            ),
            stage_intervals=(
                {}
                if stage_resource_book is None
                else stage_resource_book.monotonic_intervals
            ),
        )
        return result


__all__ = [
    "AttackWeaverPipeline",
    "CommunityHuntResult",
    "HuntManifest",
    "HuntPipelineError",
    "HuntResult",
    "OOVResolver",
    "Partitioner",
    "verify_reviewed_query_containment",
]
