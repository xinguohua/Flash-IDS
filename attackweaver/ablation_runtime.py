"""Executable single-factor runtimes for the ten RQ3 ablations.

Every runtime changes exactly one axis relative to :class:`AblationConfig`'s
baseline and binds the concrete assets, budgets, implementation settings, and
newly measured outputs to a versioned SHA-256 manifest.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import combinations
import hashlib
import math
import random
from types import MappingProxyType
from typing import Any, ClassVar, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .ablations import (
    AblationConfig,
    EmbeddingVariant,
    EvidenceCompressionVariant,
    PartitionVariant,
    ReasoningVariant,
)
from .config import PartitionConfig, ReasoningConfig
from .graph import CanonicalGraph, EntityType
from .matching import (
    AttackWeaverMatcher,
    GraphTensor,
    MatchingOutput,
    incident_edge_mean,
    mean_pool,
)
from .partition import (
    DEFAULT_LINEAGE_RELATIONS,
    PartitionResult,
    WeightedProjectionEdge,
    partition_inputs,
    process_process_weight,
    process_resource_weight,
)
from .pipeline import (
    BoundMatchingOutput,
    GroundedReasoningInputs,
    TensorizedGraph,
    _validate_matching_output,
    execute_reasoning,
)
from .query import canonical_graph_sha256, canonical_json_sha256, require_sha256
from .reasoning import (
    AnchorEntity,
    CoverageDecision,
    ObservedTriple,
    PathExtensionCandidate,
    ReasoningBackend,
    ReasoningPath,
    ReasoningResult,
)


PROCESS_ROOTED_RADIUS = 2
PROCESS_ROOTED_PROTOCOL_ID = "process-rooted-undirected-radius-2-v1"
PROCESS_ROOTED_CANDIDATE_CONFIG = MappingProxyType(
    {
        "edge_policy": "induced",
        "overlap": "allowed",
        "radius": PROCESS_ROOTED_RADIUS,
        "root_type": "process",
        "traversal": "undirected",
    }
)


def process_rooted_candidate_config() -> Mapping[str, object]:
    """Return the canonical reviewer-facing process-root candidate policy."""

    return MappingProxyType(dict(PROCESS_ROOTED_CANDIDATE_CONFIG))


def validate_process_rooted_candidate_config(
    value: object,
) -> Mapping[str, object]:
    """Reject a registry whose declared process-root policy differs from code."""

    if not isinstance(value, Mapping):
        raise TypeError("process_rooted_candidate runtime config must be an object")
    normalized = dict(value)
    if normalized != dict(PROCESS_ROOTED_CANDIDATE_CONFIG):
        raise ValueError(
            "process_rooted_candidate runtime config differs from the executable "
            "provider policy"
        )
    return process_rooted_candidate_config()


class AblationRuntimeError(RuntimeError):
    """Raised when an ablation cannot execute its declared single change."""


class AblationIntegrityError(AblationRuntimeError):
    """Raised when assets or a runtime manifest no longer match their hashes."""


def _seed(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= 2**63 - 1
    ):
        raise ValueError("seed must be an explicit non-negative integer")
    return value


def _positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _positive_float(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError(f"{field_name} must be a finite positive number")
    return float(value)


def _exact_keys(
    payload: Mapping[str, Any], expected: Iterable[str], artifact_name: str
) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{artifact_name} must be a JSON object")
    required = set(expected)
    actual = set(payload)
    if actual != required:
        raise ValueError(
            f"invalid {artifact_name} keys; "
            f"missing={sorted(required - actual)}, extra={sorted(actual - required)}"
        )


def _tensor_sha256(tensor: Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    raw = value.view(torch.uint8).numpy().tobytes()
    return canonical_json_sha256(
        {
            "bytes_sha256": hashlib.sha256(raw).hexdigest(),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
        }
    )


def _graph_tensor_sha256(graph: GraphTensor) -> str:
    graph.validate()
    return canonical_json_sha256(
        {
            "batch": _tensor_sha256(graph.batch),
            "edge_features": _tensor_sha256(graph.edge_features),
            "edge_index": _tensor_sha256(graph.edge_index),
            "node_features": _tensor_sha256(graph.node_features),
            "node_types": _tensor_sha256(graph.node_types),
        }
    )


def _module_sha256(module: nn.Module) -> str:
    return canonical_json_sha256(
        {
            "class": f"{type(module).__module__}.{type(module).__qualname__}",
            "state": {
                name: _tensor_sha256(value)
                for name, value in sorted(module.state_dict().items())
            },
        }
    )


def _matcher_sha256(model: AttackWeaverMatcher) -> str:
    return canonical_json_sha256(
        {
            "config": asdict(model.config),
            "edge_feature_dim": model.edge_feature_dim,
            "node_feature_dim": model.node_feature_dim,
            "state_sha256": _module_sha256(model),
        }
    )


@dataclass(frozen=True)
class Word2VecConfig:
    """All choices for the native deterministic skip-gram replacement."""

    seed: int
    embedding_dim: int
    window_size: int = 2
    epochs: int = 20
    learning_rate: float = 1e-2
    negatives_per_positive: int = 2

    def __post_init__(self) -> None:
        _seed(self.seed)
        _positive_int(self.embedding_dim, "embedding_dim")
        _positive_int(self.window_size, "window_size")
        _positive_int(self.epochs, "epochs")
        _positive_float(self.learning_rate, "learning_rate")
        _positive_int(self.negatives_per_positive, "negatives_per_positive")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(
            {"format_version": "attackweaver-word2vec-config-v1", **self.to_dict()}
        )


def _node_token(node_id: str) -> str:
    return "node::" + node_id


def _relation_token(relation: str) -> str:
    return "relation::" + relation


def graph_skipgram_corpus(graphs: Sequence[CanonicalGraph]) -> Tuple[Tuple[str, ...], ...]:
    """Create directed head-relation-tail sentences from canonical graphs."""

    records = tuple(graphs)
    if not records or not all(isinstance(graph, CanonicalGraph) for graph in records):
        raise ValueError("graphs must contain at least one CanonicalGraph")
    sentences = tuple(
        (_node_token(edge.head), _relation_token(edge.relation), _node_token(edge.tail))
        for graph in records
        for edge in graph.edges
    )
    if not sentences:
        raise ValueError("Word2Vec training requires at least one canonical edge")
    return sentences


class DeterministicWord2Vec(nn.Module):
    """Small native-PyTorch skip-gram model with strict fit/OOV semantics."""

    def __init__(self, config: Word2VecConfig) -> None:
        super().__init__()
        if not isinstance(config, Word2VecConfig):
            raise TypeError("config must be a Word2VecConfig")
        self.config = config
        self.input_embeddings: Optional[nn.Embedding] = None
        self.output_embeddings: Optional[nn.Embedding] = None
        self._vocabulary: Tuple[str, ...] = ()
        self._token_to_index: Mapping[str, int] = MappingProxyType({})
        self._corpus_sha256: Optional[str] = None
        self._loss_history: Tuple[float, ...] = ()

    @property
    def is_fitted(self) -> bool:
        return self.input_embeddings is not None

    @property
    def vocabulary(self) -> Tuple[str, ...]:
        return self._vocabulary

    @property
    def corpus_sha256(self) -> str:
        if self._corpus_sha256 is None:
            raise AblationRuntimeError("fit Word2Vec before reading its corpus hash")
        return self._corpus_sha256

    @property
    def loss_history(self) -> Tuple[float, ...]:
        return self._loss_history

    def fit(self, corpus: Iterable[Sequence[str]]) -> "DeterministicWord2Vec":
        if self.is_fitted:
            raise AblationRuntimeError("Word2Vec is already fitted")
        sentences = []
        for sentence_index, raw in enumerate(corpus):
            if isinstance(raw, (str, bytes)):
                raise ValueError("each Word2Vec sentence must be a token sequence")
            sentence = tuple(raw)
            if not sentence:
                raise ValueError("Word2Vec sentences cannot be empty")
            if any(not isinstance(token, str) or not token for token in sentence):
                raise ValueError(
                    f"Word2Vec sentence {sentence_index} has an invalid token"
                )
            sentences.append(sentence)
        if not sentences:
            raise ValueError("Word2Vec corpus must contain at least one sentence")
        vocabulary = tuple(sorted({token for sentence in sentences for token in sentence}))
        if len(vocabulary) < 2:
            raise ValueError("Word2Vec negative sampling requires two vocabulary tokens")
        token_to_index = {token: index for index, token in enumerate(vocabulary)}
        positive_pairs = []
        for sentence in sentences:
            for center_index, center in enumerate(sentence):
                lower = max(0, center_index - self.config.window_size)
                upper = min(len(sentence), center_index + self.config.window_size + 1)
                for context_index in range(lower, upper):
                    if context_index != center_index:
                        positive_pairs.append(
                            (token_to_index[center], token_to_index[sentence[context_index]])
                        )
        if not positive_pairs:
            raise ValueError("Word2Vec corpus produces no skip-gram pairs")

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.config.seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.config.seed)
            input_embeddings = nn.Embedding(len(vocabulary), self.config.embedding_dim)
            output_embeddings = nn.Embedding(len(vocabulary), self.config.embedding_dim)
        bound = 0.5 / self.config.embedding_dim
        with torch.no_grad():
            input_embeddings.weight.uniform_(-bound, bound, generator=generator)
            output_embeddings.weight.zero_()
        optimizer = torch.optim.Adam(
            tuple(input_embeddings.parameters()) + tuple(output_embeddings.parameters()),
            lr=self.config.learning_rate,
        )
        pair_tensor = torch.tensor(positive_pairs, dtype=torch.long)
        history = []
        for _epoch in range(self.config.epochs):
            order = torch.randperm(len(positive_pairs), generator=generator)
            centers = pair_tensor[order, 0]
            contexts = pair_tensor[order, 1]
            negative_rows = []
            for context in contexts.tolist():
                row = []
                while len(row) < self.config.negatives_per_positive:
                    candidate = int(
                        torch.randint(len(vocabulary), (), generator=generator).item()
                    )
                    if candidate != context:
                        row.append(candidate)
                negative_rows.append(row)
            negatives = torch.tensor(negative_rows, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            center_vectors = input_embeddings(centers)
            positive_vectors = output_embeddings(contexts)
            negative_vectors = output_embeddings(negatives)
            positive_logits = (center_vectors * positive_vectors).sum(dim=-1)
            negative_logits = torch.einsum("bd,bnd->bn", center_vectors, negative_vectors)
            loss = -(
                F.logsigmoid(positive_logits).mean()
                + F.logsigmoid(-negative_logits).mean()
            )
            if not torch.isfinite(loss).item():
                raise AblationRuntimeError("Word2Vec loss is NaN or infinity")
            loss.backward()
            optimizer.step()
            history.append(float(loss.detach()))
        input_embeddings.eval()
        output_embeddings.eval()
        self.input_embeddings = input_embeddings
        self.output_embeddings = output_embeddings
        self._vocabulary = vocabulary
        self._token_to_index = MappingProxyType(token_to_index)
        self._corpus_sha256 = canonical_json_sha256(
            {
                "format_version": "attackweaver-skipgram-corpus-v1",
                "sentences": [list(sentence) for sentence in sentences],
            }
        )
        self._loss_history = tuple(history)
        return self

    def vectors(self, tokens: Iterable[str]) -> Tensor:
        if self.input_embeddings is None:
            raise AblationRuntimeError("fit Word2Vec before requesting vectors")
        requested = tuple(tokens)
        missing = sorted(set(requested).difference(self._token_to_index))
        if missing:
            raise KeyError(f"Word2Vec OOV tokens: {missing}")
        indices = torch.tensor(
            [self._token_to_index[token] for token in requested], dtype=torch.long
        )
        with torch.no_grad():
            return self.input_embeddings(indices).detach().clone()

    @property
    def state_sha256(self) -> str:
        if not self.is_fitted:
            raise AblationRuntimeError("fit Word2Vec before hashing its state")
        return canonical_json_sha256(
            {
                "config_sha256": self.config.config_sha256,
                "corpus_sha256": self.corpus_sha256,
                "module_sha256": _module_sha256(self),
                "vocabulary": list(self.vocabulary),
            }
        )

    def tensorize_graph(self, graph: CanonicalGraph) -> GraphTensor:
        if not isinstance(graph, CanonicalGraph):
            raise TypeError("graph must be a CanonicalGraph")
        if not graph.nodes:
            raise ValueError("cannot tensorize an empty graph")
        node_ids = tuple(node.id for node in graph.nodes)
        node_index = {node_id: index for index, node_id in enumerate(node_ids)}
        node_features = self.vectors(_node_token(node_id) for node_id in node_ids)
        if graph.edges:
            edge_features = self.vectors(
                _relation_token(edge.relation) for edge in graph.edges
            )
            edge_index = torch.tensor(
                (
                    [node_index[edge.head] for edge in graph.edges],
                    [node_index[edge.tail] for edge in graph.edges],
                ),
                dtype=torch.long,
            )
        else:
            edge_features = torch.empty((0, self.config.embedding_dim))
            edge_index = torch.empty((2, 0), dtype=torch.long)
        type_ids = {
            EntityType.PROCESS: 0,
            EntityType.FILE: 1,
            EntityType.SOCKET: 2,
            EntityType.OTHER: 3,
        }
        return GraphTensor(
            node_features=node_features,
            edge_index=edge_index,
            edge_features=edge_features,
            node_types=torch.tensor([type_ids[node.type] for node in graph.nodes]),
            batch=torch.zeros(len(graph.nodes), dtype=torch.long),
        )


@dataclass(frozen=True)
class ReasoningBudget:
    top_k: int
    max_depth: int
    max_backend_calls: int
    max_output_tokens: int

    def __post_init__(self) -> None:
        for name in ("top_k", "max_depth", "max_backend_calls", "max_output_tokens"):
            _positive_int(getattr(self, name), name)

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @property
    def budget_sha256(self) -> str:
        return canonical_json_sha256(
            {"format_version": "attackweaver-reasoning-budget-v1", **self.to_dict()}
        )


@dataclass(frozen=True)
class BackendAsset:
    """A callable backend bound to immutable model coordinates and budget."""

    backend: ReasoningBackend
    backend_id: str
    provider: str
    model_id: str
    model_revision_sha256: str
    tuning: str
    adapter_sha256: Optional[str]
    backend_config_sha256: str
    budget: ReasoningBudget

    def __post_init__(self) -> None:
        if not callable(getattr(self.backend, "select_candidates", None)) or not callable(
            getattr(self.backend, "assess_coverage", None)
        ):
            raise TypeError("backend must implement the ReasoningBackend protocol")
        for name in ("backend_id", "provider", "model_id", "tuning"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be non-empty text")
        for name in ("model_revision_sha256", "backend_config_sha256"):
            require_sha256(getattr(self, name), name)
        if self.adapter_sha256 is not None:
            require_sha256(self.adapter_sha256, "adapter_sha256")
        if self.tuning not in {"base", "lora"}:
            raise ValueError("tuning must be base or lora")
        if self.tuning == "base" and self.adapter_sha256 is not None:
            raise ValueError("base-model backends cannot declare an adapter hash")
        if self.tuning == "lora" and self.adapter_sha256 is None:
            raise ValueError("LoRA backends require an adapter hash")
        if not isinstance(self.budget, ReasoningBudget):
            raise TypeError("budget must be a ReasoningBudget")

    @property
    def coordinate_sha256(self) -> str:
        return canonical_json_sha256(
            {
                "adapter_sha256": self.adapter_sha256,
                "backend_config_sha256": self.backend_config_sha256,
                "backend_id": self.backend_id,
                "budget_sha256": self.budget.budget_sha256,
                "model_id": self.model_id,
                "model_revision_sha256": self.model_revision_sha256,
                "provider": self.provider,
                "tuning": self.tuning,
            }
        )


@dataclass(frozen=True)
class AblationAssets:
    """Concrete assets shared across single-factor runtime builds."""

    seed: int
    canonical_graph: Optional[CanonicalGraph] = None
    embedding_graphs: Tuple[CanonicalGraph, ...] = ()
    word2vec_config: Optional[Word2VecConfig] = None
    word2vec_corpus: Tuple[Tuple[str, ...], ...] = ()
    partition_config: Optional[PartitionConfig] = None
    matcher: Optional[AttackWeaverMatcher] = None
    query: Optional[GraphTensor] = None
    provenance: Optional[GraphTensor] = None
    reasoning_inputs: Optional[GroundedReasoningInputs] = None
    score_lora_backend: Optional[BackendAsset] = None
    zero_shot_qwen_backend: Optional[BackendAsset] = None
    zero_shot_gpt4o_backend: Optional[BackendAsset] = None

    def __post_init__(self) -> None:
        _seed(self.seed)
        object.__setattr__(self, "embedding_graphs", tuple(self.embedding_graphs))
        object.__setattr__(
            self,
            "word2vec_corpus",
            tuple(tuple(sentence) for sentence in self.word2vec_corpus),
        )


def _reasoning_inputs_sha256(inputs: GroundedReasoningInputs) -> str:
    return canonical_json_sha256(
        {
            "anchors": [asdict(anchor) for anchor in inputs.anchors],
            "canonical_edge_scores": list(inputs.canonical_edge_scores),
            "match_probability": inputs.match_probability,
            "observed_triples": [asdict(triple) for triple in inputs.observed_triples],
        }
    )


def _asset_hashes(assets: AblationAssets) -> Mapping[str, str]:
    hashes = {"seed": canonical_json_sha256({"seed": assets.seed})}
    if assets.canonical_graph is not None:
        hashes["canonical_graph"] = canonical_graph_sha256(assets.canonical_graph)
    if assets.embedding_graphs:
        hashes["embedding_graphs"] = canonical_json_sha256(
            [canonical_graph_sha256(graph) for graph in assets.embedding_graphs]
        )
    if assets.word2vec_config is not None:
        hashes["word2vec_config"] = assets.word2vec_config.config_sha256
    if assets.word2vec_corpus:
        hashes["word2vec_corpus"] = canonical_json_sha256(
            [list(sentence) for sentence in assets.word2vec_corpus]
        )
    if assets.partition_config is not None:
        hashes["partition_config"] = canonical_json_sha256(asdict(assets.partition_config))
    if assets.matcher is not None:
        hashes["matcher"] = _matcher_sha256(assets.matcher)
    if assets.query is not None:
        hashes["query"] = _graph_tensor_sha256(assets.query)
    if assets.provenance is not None:
        hashes["provenance"] = _graph_tensor_sha256(assets.provenance)
    if assets.reasoning_inputs is not None:
        hashes["reasoning_inputs"] = _reasoning_inputs_sha256(assets.reasoning_inputs)
    for name in (
        "score_lora_backend",
        "zero_shot_qwen_backend",
        "zero_shot_gpt4o_backend",
    ):
        binding = getattr(assets, name)
        if binding is not None:
            hashes[name] = binding.coordinate_sha256
    return MappingProxyType(dict(sorted(hashes.items())))


@dataclass(frozen=True)
class AblationRuntimeManifest:
    """Strict binding for one executable, single-axis RQ3 runtime."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-ablation-runtime-v1"

    experiment_id: str
    changed_axis: str
    config: Mapping[str, str]
    baseline_config_sha256: str
    runtime_config_sha256: str
    asset_sha256: Mapping[str, str]
    budget_sha256: Optional[str]

    def __post_init__(self) -> None:
        if self.changed_axis not in {
            "embedding",
            "partition",
            "evidence_compression",
            "reasoning",
        }:
            raise ValueError("changed_axis is invalid")
        if not isinstance(self.experiment_id, str) or not self.experiment_id:
            raise ValueError("experiment_id must be non-empty")
        config = dict(self.config)
        assets = dict(self.asset_sha256)
        object.__setattr__(self, "config", MappingProxyType(config))
        object.__setattr__(self, "asset_sha256", MappingProxyType(dict(sorted(assets.items()))))
        for name in ("baseline_config_sha256", "runtime_config_sha256"):
            require_sha256(getattr(self, name), name)
        for name, value in assets.items():
            if not isinstance(name, str) or not name:
                raise ValueError("asset hash names must be non-empty")
            require_sha256(value, f"asset_sha256[{name}]")
        if self.budget_sha256 is not None:
            require_sha256(self.budget_sha256, "budget_sha256")
        rebuilt = AblationConfig(
            embedding=config.get("embedding", ""),
            partition=config.get("partition", ""),
            evidence_compression=config.get("evidence_compression", ""),
            reasoning=config.get("reasoning", ""),
        )
        if rebuilt.to_dict() != config or rebuilt.experiment_id != self.experiment_id:
            raise ValueError("manifest config is not a canonical AblationConfig")
        baseline = AblationConfig()
        differences = tuple(
            name
            for name in (
                "embedding",
                "partition",
                "evidence_compression",
                "reasoning",
            )
            if getattr(rebuilt, name) != getattr(baseline, name)
        )
        if differences != (self.changed_axis,):
            raise ValueError("changed_axis does not match the single config difference")
        if self.baseline_config_sha256 != canonical_json_sha256(baseline.to_dict()):
            raise ValueError("baseline_config_sha256 does not match the RQ3 baseline")

    def _content_dict(self) -> dict[str, object]:
        return {
            "asset_sha256": dict(self.asset_sha256),
            "baseline_config_sha256": self.baseline_config_sha256,
            "budget_sha256": self.budget_sha256,
            "changed_axis": self.changed_axis,
            "config": dict(self.config),
            "experiment_id": self.experiment_id,
            "format_version": self.FORMAT_VERSION,
            "runtime_config_sha256": self.runtime_config_sha256,
        }

    @property
    def manifest_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AblationRuntimeManifest":
        _exact_keys(
            payload,
            (
                "asset_sha256",
                "baseline_config_sha256",
                "budget_sha256",
                "changed_axis",
                "config",
                "experiment_id",
                "format_version",
                "manifest_sha256",
                "runtime_config_sha256",
            ),
            "ablation runtime manifest",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported ablation runtime format_version")
        manifest = cls(
            experiment_id=payload["experiment_id"],
            changed_axis=payload["changed_axis"],
            config=payload["config"],
            baseline_config_sha256=payload["baseline_config_sha256"],
            runtime_config_sha256=payload["runtime_config_sha256"],
            asset_sha256=payload["asset_sha256"],
            budget_sha256=payload["budget_sha256"],
        )
        if payload["manifest_sha256"] != manifest.manifest_sha256:
            raise ValueError("manifest_sha256 does not match ablation runtime")
        if manifest.to_dict() != dict(payload):
            raise ValueError("ablation runtime manifest is not canonical")
        return manifest


@dataclass(frozen=True)
class EmbeddingExecution:
    embedder: DeterministicWord2Vec
    tensors: Tuple[GraphTensor, ...]
    state_sha256: str
    corpus_sha256: str


@dataclass(frozen=True)
class PartitionExecution:
    variant: PartitionVariant
    result: PartitionResult
    node_scope: Tuple[str, ...]
    algorithm: str
    execution_sha256: str


@dataclass(frozen=True)
class MatchingExecution:
    variant: EvidenceCompressionVariant
    output: MatchingOutput
    cross_graph_propagation: bool
    evidence_selector_executed: bool
    full_community_used: bool
    checkpoint_sha256: str
    execution_sha256: str


@dataclass(frozen=True)
class ReasoningExecution:
    variant: ReasoningVariant
    backend_id: str
    pipeline_executed: bool
    score_conditioned: bool
    evidence: Tuple[ObservedTriple, ...]
    result: Optional[ReasoningResult]
    backend_calls: int
    topology_sha256: str
    effective_input_sha256: str
    execution_sha256: str


def _projection_for_variant(
    graph: CanonicalGraph,
    config: PartitionConfig,
    variant: PartitionVariant,
) -> Tuple[Tuple[str, ...], Tuple[WeightedProjectionEdge, ...]]:
    relation_set = frozenset(DEFAULT_LINEAGE_RELATIONS)
    lineage, accesses = partition_inputs(graph, relation_set)
    node_map = graph.node_map
    accumulated: dict[Tuple[str, str], float] = {}

    def add(left: str, right: str, weight: float) -> None:
        if left == right:
            return
        key = tuple(sorted((left, right)))
        accumulated[key] = accumulated.get(key, 0.0) + float(weight)

    if variant is PartitionVariant.PROCESS_LEVEL:
        process_ids = tuple(
            sorted(node.id for node in graph.nodes if node.type is EntityType.PROCESS)
        )
        for parent, children in lineage.items():
            for child in children:
                add(parent, child, config.base_weight)
        resource_processes: dict[str, list[str]] = {}
        for process, resources in accesses.items():
            for resource in resources:
                resource_processes.setdefault(resource, []).append(process)
        for processes in resource_processes.values():
            for left, right in combinations(sorted(set(processes)), 2):
                add(left, right, config.base_weight)
        return process_ids, tuple(
            WeightedProjectionEdge(left, right, weight)
            for (left, right), weight in sorted(accumulated.items())
        )

    for edge in graph.edges:
        head_type = node_map[edge.head].type
        tail_type = node_map[edge.tail].type
        weight = config.base_weight
        if (
            head_type is EntityType.PROCESS
            and tail_type is EntityType.PROCESS
            and edge.relation in relation_set
        ):
            if variant is not PartitionVariant.WITHOUT_PROCESS_RELATION_WEIGHT:
                weight = process_process_weight(
                    edge.head, edge.tail, lineage, accesses, config.base_weight
                )
        elif head_type is EntityType.PROCESS and tail_type in {
            EntityType.FILE,
            EntityType.SOCKET,
        }:
            if variant is not PartitionVariant.WITHOUT_RESOURCE_ACCESS_WEIGHT:
                weight = process_resource_weight(
                    edge.head, edge.tail, lineage, accesses, config.base_weight
                )
        elif tail_type is EntityType.PROCESS and head_type in {
            EntityType.FILE,
            EntityType.SOCKET,
        }:
            if variant is not PartitionVariant.WITHOUT_RESOURCE_ACCESS_WEIGHT:
                weight = process_resource_weight(
                    edge.tail, edge.head, lineage, accesses, config.base_weight
                )
        add(edge.head, edge.tail, weight)
    node_ids = tuple(sorted(node.id for node in graph.nodes))
    return node_ids, tuple(
        WeightedProjectionEdge(left, right, weight)
        for (left, right), weight in sorted(accumulated.items())
    )


def _partition_backend_name() -> str:
    try:
        import igraph  # noqa: F401
    except ImportError:
        return "networkx-louvain"
    return "igraph-leiden"


def _leiden(
    node_ids: Sequence[str],
    edges: Sequence[WeightedProjectionEdge],
    config: PartitionConfig,
) -> Tuple[Tuple[frozenset[str], ...], str]:
    if not node_ids:
        raise AblationRuntimeError("partition ablation has no nodes in scope")
    try:
        import igraph as ig
    except ImportError:
        import networkx as nx

        graph = nx.Graph()
        graph.add_nodes_from(node_ids)
        graph.add_weighted_edges_from(
            (edge.source, edge.target, edge.weight) for edge in edges
        )
        communities = nx.community.louvain_communities(
            graph,
            weight="weight",
            resolution=config.gamma,
            seed=config.seed,
        )
        result = tuple(
            sorted(
                (frozenset(values) for values in communities),
                key=lambda values: tuple(sorted(values)),
            )
        )
        return result, "networkx-louvain"
    if not edges:
        return tuple(frozenset((node_id,)) for node_id in node_ids), "igraph-leiden"
    indices = {node_id: index for index, node_id in enumerate(node_ids)}
    graph = ig.Graph(
        n=len(node_ids),
        edges=[(indices[edge.source], indices[edge.target]) for edge in edges],
        directed=False,
    )
    ig.set_random_number_generator(random.Random(config.seed))
    try:
        clustering = graph.community_leiden(
            objective_function="modularity",
            weights=[edge.weight for edge in edges],
            resolution=config.gamma,
            n_iterations=-1,
        )
    finally:
        ig.set_random_number_generator(None)
    grouped: dict[int, set[str]] = {}
    for node_id, membership in zip(node_ids, clustering.membership):
        grouped.setdefault(int(membership), set()).add(node_id)
    return tuple(
        sorted(
            (frozenset(values) for values in grouped.values()),
            key=lambda values: tuple(sorted(values)),
        )
    ), "igraph-leiden"


def _aggregate_intra(
    layer: nn.Module,
    node_states: Tensor,
    edge_index: Tensor,
    edge_states: Tensor,
    edge_weights: Tensor,
) -> Tensor:
    result = node_states.new_zeros(node_states.shape)
    if edge_index.shape[1] == 0:
        return result
    source, target = edge_index
    messages = layer.message_mlp(  # type: ignore[attr-defined]
        torch.cat((node_states[source], edge_states), dim=-1)
    )
    result.index_add_(0, target, messages * edge_weights.unsqueeze(-1))
    return result


def _encode_without_cross(
    model: AttackWeaverMatcher,
    query: GraphTensor,
    provenance: GraphTensor,
    provenance_weights: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    encoder = model.encoder
    query_nodes = encoder.node_encoder(query.node_features)
    provenance_nodes = encoder.node_encoder(provenance.node_features)
    query_edges = encoder.edge_encoder(query.edge_features)
    provenance_edges = encoder.edge_encoder(provenance.edge_features)
    if provenance_weights is None:
        provenance_weights = provenance_nodes.new_ones(provenance.num_edges)
    query_weights = query_nodes.new_ones(query.num_edges)
    for layer in encoder.layers:
        query_intra = _aggregate_intra(
            layer, query_nodes, query.edge_index, query_edges, query_weights
        )
        provenance_intra = _aggregate_intra(
            layer,
            provenance_nodes,
            provenance.edge_index,
            provenance_edges,
            provenance_weights,
        )
        query_nodes = layer.update(  # type: ignore[attr-defined]
            torch.cat((query_intra, torch.zeros_like(query_nodes)), dim=-1),
            query_nodes,
        )
        provenance_nodes = layer.update(  # type: ignore[attr-defined]
            torch.cat((provenance_intra, torch.zeros_like(provenance_nodes)), dim=-1),
            provenance_nodes,
        )
    return query_nodes, provenance_nodes, query_edges, provenance_edges


def _matching_output(
    model: AttackWeaverMatcher,
    query: GraphTensor,
    provenance: GraphTensor,
    variant: EvidenceCompressionVariant,
) -> MatchingOutput:
    if variant is EvidenceCompressionVariant.NO_CROSS_GRAPH_PROPAGATION:
        initial_q, initial_p, _, initial_e = _encode_without_cross(
            model, query, provenance
        )
        edge_logits = model.selector(initial_p, initial_e, provenance.edge_index)
        probabilities = torch.sigmoid(edge_logits)
        query_nodes, provenance_nodes, _, _ = _encode_without_cross(
            model, query, provenance, probabilities
        )
        evidence_weights = probabilities
    elif variant is EvidenceCompressionVariant.NO_EVIDENCE_COMPRESSION:
        probabilities = provenance.node_features.new_ones(provenance.num_edges)
        edge_logits = provenance.node_features.new_zeros(provenance.num_edges)
        evidence_weights = probabilities
        encoded = model.encoder(query, provenance, evidence_weights)
        query_nodes = encoded.query_nodes
        provenance_nodes = encoded.provenance_nodes
    else:
        raise AblationRuntimeError("matching runtime requires a non-baseline variant")
    query_graph = mean_pool(query_nodes, query.batch, query.num_graphs)
    provenance_graph = mean_pool(
        provenance_nodes, provenance.batch, provenance.num_graphs
    )
    logits = model.matching_head(torch.cat((query_graph, provenance_graph), dim=-1)).squeeze(-1)
    match_probabilities = torch.sigmoid(logits)
    return MatchingOutput(
        logits=logits,
        probabilities=match_probabilities,
        matched=match_probabilities >= model.config.match_threshold,
        edge_logits=edge_logits,
        edge_probabilities=probabilities,
        evidence_weights=evidence_weights,
        node_anchor_scores=incident_edge_mean(
            probabilities, provenance.edge_index, provenance.num_nodes
        ),
        query_node_states=query_nodes,
        provenance_node_states=provenance_nodes,
    )


def execute_matching_ablation(
    model: AttackWeaverMatcher,
    query: TensorizedGraph,
    provenance: TensorizedGraph,
    variant: EvidenceCompressionVariant,
) -> BoundMatchingOutput:
    """Execute one non-baseline selector ablation with normal hunt bindings."""

    if model.training:
        raise AblationRuntimeError("matching ablations require matcher eval mode")
    with torch.no_grad():
        output = _matching_output(model, query.tensor, provenance.tensor, variant)
    _validate_matching_output(output, query, provenance)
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


def execute_partition_ablation(
    graph: CanonicalGraph,
    config: PartitionConfig,
    variant: PartitionVariant,
) -> PartitionResult:
    """Execute one paper partition variant as a normal hunt partitioner."""

    node_ids, projection = _projection_for_variant(graph, config, variant)
    if variant is PartitionVariant.PROCESS_LEVEL:
        # ProvG-style comparison: one independently expanded, bounded
        # candidate per process root.  Candidates intentionally overlap; this
        # is not a second community partition with resources assigned once.
        radius = PROCESS_ROOTED_RADIUS
        adjacency = {node.id: set() for node in graph.nodes}
        for edge in graph.edges:
            adjacency[edge.head].add(edge.tail)
            adjacency[edge.tail].add(edge.head)
        rooted = []
        for root in node_ids:
            selected = {root}
            frontier = {root}
            for _ in range(radius):
                frontier = {
                    neighbor
                    for current in frontier
                    for neighbor in adjacency[current]
                    if neighbor not in selected
                }
                selected.update(frontier)
                if not frontier:
                    break
            rooted.append(frozenset(selected))
        communities = tuple(rooted)
    else:
        communities, _ = _leiden(node_ids, projection, config)
    return PartitionResult(
        communities=communities,
        gamma=config.gamma,
        seed=config.seed,
        weighted_edges=projection,
    )


def remove_reasoning_importance_scores(
    inputs: GroundedReasoningInputs,
) -> GroundedReasoningInputs:
    """Public topology-preserving transform for the RQ3 no-score runtime."""

    return _zero_scores(inputs)


def _topology_sha256(inputs: GroundedReasoningInputs) -> str:
    return canonical_json_sha256(
        {
            "anchors": [anchor.entity_id for anchor in inputs.anchors],
            "edges": [
                {
                    "edge_id": triple.edge_id,
                    "relation": triple.relation,
                    "source": triple.source,
                    "target": triple.target,
                    "timestamp": triple.timestamp,
                }
                for triple in inputs.observed_triples
            ],
        }
    )


class _BudgetedBackend:
    def __init__(self, binding: BackendAsset) -> None:
        self.binding = binding
        self.calls = 0
        self.exceeded = False

    def _take(self) -> None:
        if self.calls >= self.binding.budget.max_backend_calls:
            self.exceeded = True
            raise AblationRuntimeError("reasoning backend call budget exceeded")
        self.calls += 1

    def select_candidates(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        candidates: Sequence[PathExtensionCandidate],
        limit: int,
    ) -> Sequence[str]:
        self._take()
        return self.binding.backend.select_candidates(report, paths, candidates, limit)

    def assess_coverage(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        observed: Mapping[str, ObservedTriple],
    ) -> CoverageDecision:
        self._take()
        return self.binding.backend.assess_coverage(report, paths, observed)


def _zero_scores(inputs: GroundedReasoningInputs) -> GroundedReasoningInputs:
    return GroundedReasoningInputs(
        observed_triples=tuple(
            replace(
                triple,
                relation_importance_score=0.0,
                source_entity_importance_score=0.0,
                target_entity_importance_score=0.0,
            )
            for triple in inputs.observed_triples
        ),
        anchors=tuple(AnchorEntity(anchor.entity_id, 0.0) for anchor in inputs.anchors),
        match_probability=inputs.match_probability,
        canonical_edge_scores=tuple(0.0 for _ in inputs.canonical_edge_scores),
    )


class AblationRuntime:
    def __init__(
        self,
        config: AblationConfig,
        assets: AblationAssets,
        changed_axis: str,
        manifest: AblationRuntimeManifest,
    ) -> None:
        self.config = config
        self.assets = assets
        self.changed_axis = changed_axis
        self.manifest = manifest

    def _assert_assets_unchanged(self) -> None:
        if dict(_asset_hashes(self.assets)) != dict(self.manifest.asset_sha256):
            raise AblationIntegrityError("ablation assets changed after runtime build")

    def execute(
        self, *, report: Optional[str] = None
    ) -> Union[EmbeddingExecution, PartitionExecution, MatchingExecution, ReasoningExecution]:
        self._assert_assets_unchanged()
        if self.changed_axis == "embedding":
            return self._execute_embedding()
        if self.changed_axis == "partition":
            return self._execute_partition()
        if self.changed_axis == "evidence_compression":
            return self._execute_matching()
        return self._execute_reasoning(report)

    def _execute_embedding(self) -> EmbeddingExecution:
        config = self.assets.word2vec_config
        if config is None:
            raise AblationRuntimeError("Word2Vec config is unavailable")
        corpus = self.assets.word2vec_corpus or graph_skipgram_corpus(
            self.assets.embedding_graphs
        )
        model = DeterministicWord2Vec(config).fit(corpus)
        tensors = tuple(
            model.tensorize_graph(graph) for graph in self.assets.embedding_graphs
        )
        return EmbeddingExecution(
            embedder=model,
            tensors=tensors,
            state_sha256=model.state_sha256,
            corpus_sha256=model.corpus_sha256,
        )

    def _execute_partition(self) -> PartitionExecution:
        graph = self.assets.canonical_graph
        partition_config = self.assets.partition_config
        if graph is None or partition_config is None:
            raise AblationRuntimeError("partition assets are unavailable")
        node_ids, projection = _projection_for_variant(
            graph, partition_config, self.config.partition
        )
        if self.config.partition is PartitionVariant.PROCESS_LEVEL:
            result = execute_partition_ablation(
                graph,
                partition_config,
                PartitionVariant.PROCESS_LEVEL,
            )
            communities = result.communities
            algorithm = PROCESS_ROOTED_PROTOCOL_ID
        else:
            communities, algorithm = _leiden(node_ids, projection, partition_config)
            result = PartitionResult(
                communities=communities,
                gamma=partition_config.gamma,
                seed=partition_config.seed,
                weighted_edges=projection,
            )
        execution_hash = canonical_json_sha256(
            {
                "communities": [sorted(group) for group in communities],
                "algorithm": algorithm,
                "process_rooted_candidate": (
                    dict(PROCESS_ROOTED_CANDIDATE_CONFIG)
                    if self.config.partition is PartitionVariant.PROCESS_LEVEL
                    else None
                ),
                "projection": [asdict(edge) for edge in projection],
                "variant": self.config.partition.value,
            }
        )
        return PartitionExecution(
            self.config.partition, result, tuple(node_ids), algorithm, execution_hash
        )

    def _execute_matching(self) -> MatchingExecution:
        model, query, provenance = (
            self.assets.matcher,
            self.assets.query,
            self.assets.provenance,
        )
        if model is None or query is None or provenance is None:
            raise AblationRuntimeError("matching assets are unavailable")
        was_training = model.training
        checkpoint = _matcher_sha256(model)
        model.eval()
        try:
            with torch.no_grad():
                output = _matching_output(
                    model, query, provenance, self.config.evidence_compression
                )
        finally:
            model.train(was_training)
        if _matcher_sha256(model) != checkpoint:
            raise AblationIntegrityError("matching ablation modified the common checkpoint")
        no_cross = (
            self.config.evidence_compression
            is EvidenceCompressionVariant.NO_CROSS_GRAPH_PROPAGATION
        )
        no_selector = (
            self.config.evidence_compression
            is EvidenceCompressionVariant.NO_EVIDENCE_COMPRESSION
        )
        execution_hash = canonical_json_sha256(
            {
                "edge_probabilities": _tensor_sha256(output.edge_probabilities),
                "logits": _tensor_sha256(output.logits),
                "variant": self.config.evidence_compression.value,
            }
        )
        return MatchingExecution(
            variant=self.config.evidence_compression,
            output=output,
            cross_graph_propagation=not no_cross,
            evidence_selector_executed=not no_selector,
            full_community_used=no_selector,
            checkpoint_sha256=checkpoint,
            execution_sha256=execution_hash,
        )

    def _reasoning_binding(self) -> Optional[BackendAsset]:
        variant = self.config.reasoning
        if variant is ReasoningVariant.NO_REASONING:
            return None
        if variant is ReasoningVariant.NO_IMPORTANCE_SCORES:
            return self.assets.score_lora_backend
        if variant is ReasoningVariant.ZERO_SHOT_QWEN:
            return self.assets.zero_shot_qwen_backend
        if variant is ReasoningVariant.ZERO_SHOT_GPT4O:
            return self.assets.zero_shot_gpt4o_backend
        raise AblationRuntimeError("reasoning runtime requires a non-baseline variant")

    def _execute_reasoning(self, report: Optional[str]) -> ReasoningExecution:
        inputs = self.assets.reasoning_inputs
        if inputs is None:
            raise AblationRuntimeError("reasoning inputs are unavailable")
        topology_hash = _topology_sha256(inputs)
        if self.config.reasoning is ReasoningVariant.NO_REASONING:
            execution_hash = canonical_json_sha256(
                {
                    "evidence_sha256": _reasoning_inputs_sha256(inputs),
                    "pipeline_executed": False,
                    "variant": self.config.reasoning.value,
                }
            )
            return ReasoningExecution(
                variant=self.config.reasoning,
                backend_id="none",
                pipeline_executed=False,
                score_conditioned=True,
                evidence=inputs.observed_triples,
                result=None,
                backend_calls=0,
                topology_sha256=topology_hash,
                effective_input_sha256=_reasoning_inputs_sha256(inputs),
                execution_sha256=execution_hash,
            )
        if not isinstance(report, str) or not report.strip():
            raise AblationRuntimeError("executed reasoning variants require a report")
        binding = self._reasoning_binding()
        if binding is None:
            raise AblationRuntimeError("reasoning backend binding is unavailable")
        effective = (
            _zero_scores(inputs)
            if self.config.reasoning is ReasoningVariant.NO_IMPORTANCE_SCORES
            else inputs
        )
        if _topology_sha256(effective) != topology_hash:
            raise AblationIntegrityError("score removal changed reasoning topology")
        backend = _BudgetedBackend(binding)
        result = execute_reasoning(
            report,
            effective,
            backend=backend,
            config=ReasoningConfig(
                top_k=binding.budget.top_k,
                max_depth=binding.budget.max_depth,
            ),
        )
        if backend.exceeded:
            raise AblationRuntimeError("reasoning exceeded its bound backend-call budget")
        effective_hash = _reasoning_inputs_sha256(effective)
        execution_hash = canonical_json_sha256(
            {
                "backend_calls": backend.calls,
                "backend_coordinate_sha256": binding.coordinate_sha256,
                "effective_input_sha256": effective_hash,
                "result": {
                    "backend_rejections": list(result.backend_rejections),
                    "rounds": result.rounds,
                    "termination": result.termination,
                },
                "variant": self.config.reasoning.value,
            }
        )
        return ReasoningExecution(
            variant=self.config.reasoning,
            backend_id=binding.backend_id,
            pipeline_executed=True,
            score_conditioned=(
                self.config.reasoning is not ReasoningVariant.NO_IMPORTANCE_SCORES
            ),
            evidence=effective.observed_triples,
            result=result,
            backend_calls=backend.calls,
            topology_sha256=topology_hash,
            effective_input_sha256=effective_hash,
            execution_sha256=execution_hash,
        )


def _changed_axis(config: AblationConfig) -> str:
    baseline = AblationConfig()
    differences = [
        name
        for name in (
            "embedding",
            "partition",
            "evidence_compression",
            "reasoning",
        )
        if getattr(config, name) != getattr(baseline, name)
    ]
    if len(differences) != 1:
        raise AblationRuntimeError(
            "RQ3 runtime requires exactly one axis to differ from the baseline"
        )
    return differences[0]


def _validate_backend_variant(config: AblationConfig, assets: AblationAssets) -> Optional[BackendAsset]:
    variant = config.reasoning
    if variant is ReasoningVariant.NO_REASONING:
        return None
    if variant is ReasoningVariant.NO_IMPORTANCE_SCORES:
        binding = assets.score_lora_backend
        if binding is None or binding.tuning != "lora":
            raise AblationRuntimeError("no-score runtime requires the common LoRA backend")
        return binding
    if variant is ReasoningVariant.ZERO_SHOT_QWEN:
        binding = assets.zero_shot_qwen_backend
        if (
            binding is None
            or binding.provider != "local"
            or binding.tuning != "base"
            or binding.model_id != "Qwen/Qwen2.5-14B"
        ):
            raise AblationRuntimeError(
                "zero-shot Qwen requires the local Qwen/Qwen2.5-14B base backend"
            )
        return binding
    if variant is ReasoningVariant.ZERO_SHOT_GPT4O:
        binding = assets.zero_shot_gpt4o_backend
        if (
            binding is None
            or binding.provider != "openai"
            or binding.tuning != "base"
            or binding.model_id != "gpt-4o-2024-11-20"
        ):
            raise AblationRuntimeError(
                "zero-shot GPT-4o requires the pinned gpt-4o-2024-11-20 backend"
            )
        return binding
    raise AblationRuntimeError("baseline reasoning is not a single-factor runtime")


def build_ablation_runtime(
    config: AblationConfig, assets: AblationAssets
) -> AblationRuntime:
    """Validate and build one of the ten executable single-factor runtimes."""

    if not isinstance(config, AblationConfig):
        raise TypeError("config must be an AblationConfig")
    if not isinstance(assets, AblationAssets):
        raise TypeError("assets must be AblationAssets")
    axis = _changed_axis(config)
    budget = None
    if axis == "embedding":
        if config.embedding is not EmbeddingVariant.WORD2VEC:
            raise AblationRuntimeError("unsupported embedding single-factor variant")
        if not assets.embedding_graphs or assets.word2vec_config is None:
            raise AblationRuntimeError("Word2Vec requires graphs and an explicit config")
        if assets.matcher is not None and (
            assets.word2vec_config.embedding_dim != assets.matcher.node_feature_dim
            or assets.word2vec_config.embedding_dim != assets.matcher.edge_feature_dim
        ):
            raise AblationRuntimeError(
                "Word2Vec dimensions must preserve the common matcher input contract"
            )
        corpus = assets.word2vec_corpus or graph_skipgram_corpus(assets.embedding_graphs)
        runtime_config_hash = canonical_json_sha256(
            {
                "corpus_sha256": canonical_json_sha256(
                    [list(sentence) for sentence in corpus]
                ),
                "word2vec_config_sha256": assets.word2vec_config.config_sha256,
            }
        )
    elif axis == "partition":
        if assets.canonical_graph is None or assets.partition_config is None:
            raise AblationRuntimeError("partition variants require graph and config assets")
        runtime_config_hash = canonical_json_sha256(
            {
                "partition_config": asdict(assets.partition_config),
                "partition_backend": _partition_backend_name(),
                "partition_candidate_protocol": (
                    PROCESS_ROOTED_PROTOCOL_ID
                    if config.partition is PartitionVariant.PROCESS_LEVEL
                    else "disjoint-leiden-community-v1"
                ),
                "process_rooted_candidate": (
                    dict(PROCESS_ROOTED_CANDIDATE_CONFIG)
                    if config.partition is PartitionVariant.PROCESS_LEVEL
                    else None
                ),
                "variant": config.partition.value,
            }
        )
    elif axis == "evidence_compression":
        if assets.matcher is None or assets.query is None or assets.provenance is None:
            raise AblationRuntimeError("matching variants require matcher and graph tensors")
        if assets.query.num_graphs != assets.provenance.num_graphs:
            raise AblationRuntimeError("matching graph batches must align")
        if assets.provenance.num_edges == 0:
            raise AblationRuntimeError("matching ablation requires provenance edges")
        runtime_config_hash = canonical_json_sha256(
            {
                "common_checkpoint_sha256": _matcher_sha256(assets.matcher),
                "variant": config.evidence_compression.value,
            }
        )
    else:
        if assets.reasoning_inputs is None:
            raise AblationRuntimeError("reasoning variants require grounded inputs")
        binding = _validate_backend_variant(config, assets)
        budget = binding.budget if binding is not None else None
        runtime_config_hash = canonical_json_sha256(
            {
                "backend_coordinate_sha256": (
                    binding.coordinate_sha256 if binding is not None else None
                ),
                "variant": config.reasoning.value,
            }
        )

    baseline_hash = canonical_json_sha256(AblationConfig().to_dict())
    manifest = AblationRuntimeManifest(
        experiment_id=config.experiment_id,
        changed_axis=axis,
        config=config.to_dict(),
        baseline_config_sha256=baseline_hash,
        runtime_config_sha256=runtime_config_hash,
        asset_sha256=_asset_hashes(assets),
        budget_sha256=budget.budget_sha256 if budget is not None else None,
    )
    return AblationRuntime(config, assets, axis, manifest)


__all__ = [
    "AblationAssets",
    "AblationIntegrityError",
    "AblationRuntime",
    "AblationRuntimeError",
    "AblationRuntimeManifest",
    "BackendAsset",
    "DeterministicWord2Vec",
    "EmbeddingExecution",
    "MatchingExecution",
    "PartitionExecution",
    "PROCESS_ROOTED_PROTOCOL_ID",
    "PROCESS_ROOTED_RADIUS",
    "PROCESS_ROOTED_CANDIDATE_CONFIG",
    "ReasoningBudget",
    "ReasoningExecution",
    "Word2VecConfig",
    "build_ablation_runtime",
    "execute_matching_ablation",
    "execute_partition_ablation",
    "process_rooted_candidate_config",
    "validate_process_rooted_candidate_config",
    "graph_skipgram_corpus",
    "remove_reasoning_importance_scores",
]
