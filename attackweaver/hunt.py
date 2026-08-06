"""End-to-end AttackWeaver threat-hunting orchestration.

The orchestration layer keeps every boundary auditable: raw event IDs survive
canonicalization and partitioning, each community match is graph-bound, and
the final attack paths contain only events from the supplied audit stream.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from contextlib import nullcontext
import math
from time import perf_counter
from types import MappingProxyType
from typing import Callable, Dict, Iterable, Mapping, Optional, Tuple

from .config import PartitionConfig, ReasoningConfig
from .embedding import TransEEmbedder
from .graph import CanonicalGraph, GraphBuildConfig
from .matching import AttackWeaverMatcher
from .partition import PartitionResult, partition_graph
from .pipeline import (
    GroundedReasoningInputs,
    IdentifiedAuditEvent,
    OOVEmbeddingVectors,
    build_grounded_graph,
    execute_match,
    execute_reasoning,
    ground_reasoning_inputs,
    induced_community_subgraph,
    simplify_grounded_graph,
    tensorize_graph,
)
from .reasoning import AnchorEntity, ObservedTriple, ReasoningBackend, ReasoningResult
from .resource_monitor import StageResourceBook
from .simplification import SimplificationConfig


class HuntPipelineError(RuntimeError):
    """Raised when an end-to-end hunt violates its release contract."""


OOVResolver = Callable[[CanonicalGraph], Optional[OOVEmbeddingVectors]]
Partitioner = Callable[[CanonicalGraph, PartitionConfig], PartitionResult]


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

    def as_dict(self) -> Dict[str, object]:
        return {
            "query_fingerprint": self.query_fingerprint,
            "provenance_fingerprint": self.provenance_fingerprint,
            "partition_config": dict(self.partition_config),
            "matching_config": dict(self.matching_config),
            "reasoning_config": dict(self.reasoning_config),
            "embedding_config": dict(self.embedding_config),
            "simplification": dict(self.simplification),
            "asset_sha256": dict(self.asset_sha256),
        }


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

    def __post_init__(self) -> None:
        if self.community_id < 0:
            raise ValueError("community_id must be non-negative")
        object.__setattr__(self, "node_ids", tuple(self.node_ids))
        object.__setattr__(self, "raw_event_ids", tuple(self.raw_event_ids))
        object.__setattr__(self, "relation_scores", tuple(self.relation_scores))
        object.__setattr__(self, "entity_scores", tuple(self.entity_scores))
        if not math.isfinite(self.match_probability) or not (
            0.0 <= self.match_probability <= 1.0
        ):
            raise ValueError("match_probability must lie in [0, 1]")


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
        asset_sha256: Optional[Mapping[str, str]] = None,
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
        if provenance_oov_resolver is not None and not callable(
            provenance_oov_resolver
        ):
            raise TypeError("provenance_oov_resolver must be callable")
        self.embedder = embedder
        self.matcher = matcher
        self.partition_config = partition_config
        self.reasoning_config = reasoning_config or ReasoningConfig()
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
        self.asset_sha256 = _validate_sha256_mapping(asset_sha256 or {})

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
    ) -> HuntResult:
        if not isinstance(report, str) or not report.strip():
            raise ValueError("report must be non-empty text")
        if not isinstance(query_graph, CanonicalGraph):
            raise TypeError("query_graph must be a CanonicalGraph")
        if stage_resource_book is not None and not isinstance(
            stage_resource_book, StageResourceBook
        ):
            raise TypeError("stage_resource_book must be a StageResourceBook or None")
        measure = (
            (lambda name: nullcontext())
            if stage_resource_book is None
            else stage_resource_book.measure
        )
        total_started = perf_counter()
        preparation_started = total_started
        with measure("graph_preparation"):
            records = tuple(audit_events)
            full_evidence = build_grounded_graph(records, self.graph_build_config)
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
        preparation_seconds = perf_counter() - preparation_started
        partition_started = perf_counter()
        with measure("partition"):
            partition = self.partitioner(full_evidence.graph, self.partition_config)
            if not isinstance(partition, PartitionResult):
                raise HuntPipelineError("partitioner returned an invalid result")
        partition_seconds = perf_counter() - partition_started
        search_started = perf_counter()
        with measure("search"):
            query = tensorize_graph(
                query_graph,
                self.embedder,
                oov_vectors=self.query_oov_vectors,
            )
            full_tensor = tensorize_graph(
                full_evidence,
                self.embedder,
                oov_vectors=self._oov_for(full_evidence.graph),
            )

            community_results = []
            matched_inputs = []
            for community_id, node_ids in enumerate(partition.communities):
                evidence = induced_community_subgraph(full_evidence, node_ids)
                if not evidence.observed_triples:
                    continue
                tensorized = tensorize_graph(
                    evidence,
                    self.embedder,
                    oov_vectors=self._oov_for(evidence.graph),
                )
                output = execute_match(self.matcher, query, tensorized)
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
            if matched_inputs:
                global_inputs = self._merge_reasoning_inputs(
                    full_evidence.observed_triples, tuple(matched_inputs)
                )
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
            embedding_config=asdict(self.embedder.config),
            simplification=simplification_payload,
            asset_sha256=self.asset_sha256,
        )
        return HuntResult(
            manifest=manifest,
            partition=partition,
            communities=tuple(community_results),
            reasoning=reasoning,
            attack_event_ids=attack_event_ids,
            observed_event_count=len(full_evidence.observed_triples),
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
        )


__all__ = [
    "AttackWeaverPipeline",
    "CommunityHuntResult",
    "HuntManifest",
    "HuntPipelineError",
    "HuntResult",
    "OOVResolver",
    "Partitioner",
]
