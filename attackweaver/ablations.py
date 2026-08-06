"""RQ2 edge-explainer evaluation and RQ3 ablation contracts.

This module defines interfaces and statistics, not reported measurements.
Callers supply trained models and observed labels; the resulting records keep
each run, seed, edge ID, and score aligned without importing explainer-specific
packages such as PyTorch Geometric.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from statistics import mean, stdev
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    Dict,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

from .matching import GraphTensor, MatchingOutput


class ExplainerMethod(str, Enum):
    ATTACKWEAVER = "attackweaver"
    GNNEXPLAINER = "gnnexplainer"
    PGEXPLAINER = "pgexplainer"
    CGIB = "cgib"


@dataclass(frozen=True)
class EdgeScoreResult:
    """One explainer's finite score vector aligned to stable edge IDs."""

    method: ExplainerMethod
    edge_ids: Tuple[str, ...]
    scores: Tuple[float, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        method = ExplainerMethod(self.method)
        edge_ids = tuple(self.edge_ids)
        scores = tuple(float(score) for score in self.scores)
        if not edge_ids:
            raise ValueError("edge score results must contain at least one edge")
        if len(edge_ids) != len(scores):
            raise ValueError("edge_ids and scores must have equal length")
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("edge_ids must be unique")
        if any(not isinstance(edge_id, str) or not edge_id for edge_id in edge_ids):
            raise ValueError("edge_ids must contain non-empty strings")
        if any(not math.isfinite(score) for score in scores):
            raise ValueError("edge scores must be finite")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "edge_ids", edge_ids)
        object.__setattr__(self, "scores", scores)
        object.__setattr__(
            self,
            "metadata",
            MappingProxyType(dict(sorted(self.metadata.items()))),
        )


@runtime_checkable
class EdgeScoreExplainer(Protocol):
    """Common edge-scoring surface for AttackWeaver and RQ2 baselines."""

    @property
    def method(self) -> ExplainerMethod:
        ...

    def score_edges(
        self,
        query: GraphTensor,
        provenance: GraphTensor,
        edge_ids: Sequence[str],
    ) -> EdgeScoreResult:
        ...


def _vector_from_value(value: Any) -> Tuple[float, ...]:
    """Convert a tensor/array/sequence to floats without optional imports."""

    current = value
    if hasattr(current, "detach") and callable(current.detach):
        current = current.detach()
    if hasattr(current, "cpu") and callable(current.cpu):
        current = current.cpu()
    if hasattr(current, "tolist") and callable(current.tolist):
        current = current.tolist()
    if isinstance(current, (str, bytes)) or not isinstance(current, Sequence):
        raise TypeError("an explainer must return a one-dimensional score sequence")
    values = tuple(current)
    if any(isinstance(item, Sequence) and not isinstance(item, (str, bytes)) for item in values):
        raise ValueError("edge scores must be one-dimensional")
    try:
        scores = tuple(float(item) for item in values)
    except (TypeError, ValueError) as error:
        raise TypeError("edge scores must be numeric") from error
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("edge scores must be finite")
    return scores


def _result_from_callback(
    method: ExplainerMethod,
    raw: Any,
    edge_ids: Sequence[str],
) -> EdgeScoreResult:
    identifiers = tuple(edge_ids)
    if isinstance(raw, EdgeScoreResult):
        if raw.method is not method:
            raise ValueError("callback result method differs from its adapter")
        if raw.edge_ids != identifiers:
            raise ValueError("callback result edge IDs differ from the requested order")
        return raw
    if isinstance(raw, Mapping):
        if set(raw) != set(identifiers):
            raise ValueError("score mapping keys must exactly equal the requested edge IDs")
        scores = tuple(float(raw[edge_id]) for edge_id in identifiers)
    else:
        scores = _vector_from_value(raw)
    return EdgeScoreResult(method, identifiers, scores)


class AttackWeaverScoreAdapter:
    """Expose a trained matcher selector's edge probabilities as RQ2 scores."""

    method = ExplainerMethod.ATTACKWEAVER

    def __init__(self, matcher: Callable[[GraphTensor, GraphTensor], MatchingOutput]) -> None:
        if not callable(matcher):
            raise TypeError("matcher must be callable")
        self.matcher = matcher

    def score_edges(
        self,
        query: GraphTensor,
        provenance: GraphTensor,
        edge_ids: Sequence[str],
    ) -> EdgeScoreResult:
        if hasattr(self.matcher, "training") and bool(self.matcher.training):
            raise ValueError("AttackWeaver edge evaluation requires matcher.eval() mode")
        output = self.matcher(query, provenance)
        if not isinstance(output, MatchingOutput):
            raise TypeError("AttackWeaver matcher must return MatchingOutput")
        if len(tuple(edge_ids)) != provenance.num_edges:
            raise ValueError("edge_ids must align one-to-one with provenance edges")
        return EdgeScoreResult(
            method=self.method,
            edge_ids=tuple(edge_ids),
            scores=_vector_from_value(output.edge_probabilities),
            metadata={"score": "selector_edge_probability"},
        )


class CallerSuppliedExplainerAdapter:
    """Adapter for caller-provided GNNExplainer, PGExplainer, or CGIB code.

    ``scorer`` receives ``(query, provenance)`` and may return either a score
    sequence, an ``edge_id -> score`` mapping, or a validated
    :class:`EdgeScoreResult`.  No baseline-specific dependency is imported.
    """

    _EXTERNAL_METHODS = frozenset(
        {
            ExplainerMethod.GNNEXPLAINER,
            ExplainerMethod.PGEXPLAINER,
            ExplainerMethod.CGIB,
        }
    )

    def __init__(
        self,
        method: ExplainerMethod,
        scorer: Callable[[GraphTensor, GraphTensor], Any],
    ) -> None:
        resolved = ExplainerMethod(method)
        if resolved not in self._EXTERNAL_METHODS:
            raise ValueError("caller-supplied adapters are for RQ2 baseline explainers")
        if not callable(scorer):
            raise TypeError("scorer must be callable")
        self._method = resolved
        self.scorer = scorer

    @property
    def method(self) -> ExplainerMethod:
        return self._method

    def score_edges(
        self,
        query: GraphTensor,
        provenance: GraphTensor,
        edge_ids: Sequence[str],
    ) -> EdgeScoreResult:
        identifiers = tuple(edge_ids)
        if len(identifiers) != provenance.num_edges:
            raise ValueError("edge_ids must align one-to-one with provenance edges")
        return _result_from_callback(
            self.method,
            self.scorer(query, provenance),
            identifiers,
        )


BinaryLabels = Union[Sequence[int], Mapping[str, int]]


def _aligned_labels(result: EdgeScoreResult, labels: BinaryLabels) -> Tuple[int, ...]:
    if isinstance(labels, Mapping):
        if set(labels) != set(result.edge_ids):
            raise ValueError("label mapping keys must exactly equal scored edge IDs")
        values = tuple(labels[edge_id] for edge_id in result.edge_ids)
    else:
        values = tuple(labels)
    if len(values) != len(result.edge_ids):
        raise ValueError("labels must align one-to-one with scored edges")
    normalized = []
    for value in values:
        if isinstance(value, bool):
            normalized.append(int(value))
        elif isinstance(value, int) and value in {0, 1}:
            normalized.append(value)
        else:
            raise ValueError("edge labels must contain only integer/bool 0 and 1")
    if len(set(normalized)) != 2:
        raise ValueError("ROC-AUC requires at least one positive and one negative edge")
    return tuple(normalized)


def edge_roc_auc(result: EdgeScoreResult, labels: BinaryLabels) -> float:
    """Tie-aware binary edge ROC-AUC via the Mann--Whitney rank statistic."""

    if not isinstance(result, EdgeScoreResult):
        raise TypeError("result must be an EdgeScoreResult")
    aligned = _aligned_labels(result, labels)
    ordered = sorted(
        enumerate(result.scores),
        key=lambda item: (item[1], result.edge_ids[item[0]]),
    )
    ranks = [0.0] * len(ordered)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][1] == ordered[start][1]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[ordered[position][0]] = average_rank
        start = end
    positive_count = sum(aligned)
    negative_count = len(aligned) - positive_count
    positive_rank_sum = sum(
        rank for rank, label in zip(ranks, aligned) if label == 1
    )
    return (
        positive_rank_sum - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)


@dataclass(frozen=True)
class EdgeAucRun:
    """Auditable input record for one RQ2 explainer run."""

    run_id: str
    seed: int
    result: EdgeScoreResult
    labels: Tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(self.result, EdgeScoreResult):
            raise TypeError("result must be an EdgeScoreResult")
        normalized = _aligned_labels(self.result, tuple(self.labels))
        object.__setattr__(self, "labels", normalized)

    @property
    def roc_auc(self) -> float:
        return edge_roc_auc(self.result, self.labels)


@dataclass(frozen=True)
class FiveRunEdgeAucSummary:
    method: ExplainerMethod
    run_ids: Tuple[str, str, str, str, str]
    seeds: Tuple[int, int, int, int, int]
    roc_auc_by_run: Tuple[float, float, float, float, float]
    mean_roc_auc: float
    sample_std_roc_auc: float


def summarize_five_run_edge_auc(
    runs: Sequence[EdgeAucRun],
) -> FiveRunEdgeAucSummary:
    """Validate exactly five comparable runs and report mean/sample std."""

    records = tuple(runs)
    if len(records) != 5:
        raise ValueError("the paper-aligned RQ2 contract requires exactly five runs")
    if any(not isinstance(record, EdgeAucRun) for record in records):
        raise TypeError("runs must contain EdgeAucRun records")
    if len({record.run_id for record in records}) != 5:
        raise ValueError("five-run run_id values must be unique")
    if len({record.seed for record in records}) != 5:
        raise ValueError("five-run seeds must be distinct")
    methods = {record.result.method for record in records}
    if len(methods) != 1:
        raise ValueError("all five runs must evaluate the same explainer method")
    reference_ids = records[0].result.edge_ids
    reference_labels = records[0].labels
    if any(record.result.edge_ids != reference_ids for record in records[1:]):
        raise ValueError("all five runs must score the same ordered edge IDs")
    if any(record.labels != reference_labels for record in records[1:]):
        raise ValueError("all five runs must use the same ground-truth labels")
    aucs = tuple(record.roc_auc for record in records)
    return FiveRunEdgeAucSummary(
        method=records[0].result.method,
        run_ids=tuple(record.run_id for record in records),  # type: ignore[arg-type]
        seeds=tuple(record.seed for record in records),  # type: ignore[arg-type]
        roc_auc_by_run=aucs,  # type: ignore[arg-type]
        mean_roc_auc=mean(aucs),
        sample_std_roc_auc=stdev(aucs),
    )


class EmbeddingVariant(str, Enum):
    WORD2VEC = "word2vec"
    TRANSE = "transe"


class PartitionVariant(str, Enum):
    ENHANCED_WEIGHTED = "enhanced_weighted"
    WITHOUT_PROCESS_RELATION_WEIGHT = "without_process_relation_weight"
    WITHOUT_RESOURCE_ACCESS_WEIGHT = "without_resource_access_weight"
    PROCESS_LEVEL = "process_level"


class EvidenceCompressionVariant(str, Enum):
    CROSS_GRAPH_SELECTOR = "cross_graph_selector"
    NO_CROSS_GRAPH_PROPAGATION = "no_cross_graph_propagation"
    NO_EVIDENCE_COMPRESSION = "no_evidence_compression"


class ReasoningVariant(str, Enum):
    SCORE_CONDITIONED_LORA = "score_conditioned_lora"
    NO_REASONING = "no_reasoning"
    NO_IMPORTANCE_SCORES = "no_importance_scores"
    ZERO_SHOT_QWEN = "zero_shot_qwen2.5_14b"
    ZERO_SHOT_GPT4O = "zero_shot_gpt4o_2024_11_20"


@dataclass(frozen=True, order=True)
class AblationConfig:
    """One executable point in the four-axis RQ3 ablation space."""

    embedding: EmbeddingVariant = EmbeddingVariant.TRANSE
    partition: PartitionVariant = PartitionVariant.ENHANCED_WEIGHTED
    evidence_compression: EvidenceCompressionVariant = (
        EvidenceCompressionVariant.CROSS_GRAPH_SELECTOR
    )
    reasoning: ReasoningVariant = ReasoningVariant.SCORE_CONDITIONED_LORA

    def __post_init__(self) -> None:
        object.__setattr__(self, "embedding", EmbeddingVariant(self.embedding))
        object.__setattr__(self, "partition", PartitionVariant(self.partition))
        object.__setattr__(
            self,
            "evidence_compression",
            EvidenceCompressionVariant(self.evidence_compression),
        )
        object.__setattr__(self, "reasoning", ReasoningVariant(self.reasoning))

    @property
    def experiment_id(self) -> str:
        return "__".join(
            (
                f"embedding={self.embedding.value}",
                f"partition={self.partition.value}",
                f"evidence={self.evidence_compression.value}",
                f"reasoning={self.reasoning.value}",
            )
        )

    def to_dict(self) -> Dict[str, str]:
        return {
            "experiment_id": self.experiment_id,
            "embedding": self.embedding.value,
            "partition": self.partition.value,
            "evidence_compression": self.evidence_compression.value,
            "reasoning": self.reasoning.value,
        }


def full_ablation_matrix() -> Tuple[AblationConfig, ...]:
    """Return the stable 2 x 4 x 2 x 3 full-factorial RQ3 matrix."""

    return tuple(
        AblationConfig(embedding, partition, evidence, reasoning)
        for embedding in EmbeddingVariant
        for partition in PartitionVariant
        for evidence in EvidenceCompressionVariant
        for reasoning in ReasoningVariant
    )


def one_factor_ablation_matrix(
    baseline: Optional[AblationConfig] = None,
) -> Tuple[AblationConfig, ...]:
    """Return baseline plus every single-axis departure, without duplicates."""

    reference = baseline or AblationConfig()
    candidates = [reference]
    candidates.extend(
        AblationConfig(value, reference.partition, reference.evidence_compression, reference.reasoning)
        for value in EmbeddingVariant
        if value is not reference.embedding
    )
    candidates.extend(
        AblationConfig(reference.embedding, value, reference.evidence_compression, reference.reasoning)
        for value in PartitionVariant
        if value is not reference.partition
    )
    candidates.extend(
        AblationConfig(reference.embedding, reference.partition, value, reference.reasoning)
        for value in EvidenceCompressionVariant
        if value is not reference.evidence_compression
    )
    candidates.extend(
        AblationConfig(reference.embedding, reference.partition, reference.evidence_compression, value)
        for value in ReasoningVariant
        if value is not reference.reasoning
    )
    return tuple(candidates)


__all__ = [
    "AblationConfig",
    "AttackWeaverScoreAdapter",
    "CallerSuppliedExplainerAdapter",
    "EdgeAucRun",
    "EdgeScoreExplainer",
    "EdgeScoreResult",
    "EmbeddingVariant",
    "EvidenceCompressionVariant",
    "ExplainerMethod",
    "FiveRunEdgeAucSummary",
    "PartitionVariant",
    "ReasoningVariant",
    "edge_roc_auc",
    "full_ablation_matrix",
    "one_factor_ablation_matrix",
    "summarize_five_run_edge_auc",
]
