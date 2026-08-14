"""Executable RQ2 graph-matcher explanation baselines.

The implementations in this module operate on a frozen
:class:`~attackweaver.matching.AttackWeaverMatcher` and optimize only an
instance mask or an explainer gate.  They produce no benchmark claims: every
returned score is computed from the supplied model and graph pair and is
bound to those exact inputs by SHA-256 manifests.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, ClassVar, Iterable, Mapping, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .matching import AttackWeaverMatcher, GraphTensor, mean_pool
from .query import canonical_json_sha256, require_sha256


class ExplanationError(RuntimeError):
    """Base class for fail-closed explanation errors."""


class ExplanationInputError(ExplanationError):
    """Raised when model, graph, identity, or edge alignment is invalid."""


class ExplanationIntegrityError(ExplanationError):
    """Raised when a serialized artifact or verification binding differs."""


def _positive_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
    return value


def _nonnegative_float(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0
    ):
        raise ValueError(f"{field_name} must be a finite non-negative number")
    return float(value)


def _positive_float(value: object, field_name: str) -> float:
    result = _nonnegative_float(value, field_name)
    if result == 0:
        raise ValueError(f"{field_name} must be positive")
    return result


def _threshold(value: object) -> float:
    result = _positive_float(value, "threshold")
    if result >= 1:
        raise ValueError("threshold must lie in (0, 1)")
    return result


def _seed(value: object) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= 2**63 - 1
    ):
        raise ValueError("seed must be an explicit non-negative integer")
    return value


@dataclass(frozen=True)
class GNNExplainerConfig:
    """Explicit optimization choices for the instance-level mask."""

    seed: int
    steps: int = 100
    learning_rate: float = 1e-2
    sparsity_weight: float = 1e-2
    entropy_weight: float = 1e-2
    threshold: float = 0.5

    def __post_init__(self) -> None:
        _seed(self.seed)
        _positive_int(self.steps, "steps")
        _positive_float(self.learning_rate, "learning_rate")
        _nonnegative_float(self.sparsity_weight, "sparsity_weight")
        _nonnegative_float(self.entropy_weight, "entropy_weight")
        _threshold(self.threshold)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(
            {"method": "gnnexplainer", **self.to_dict()}
        )


@dataclass(frozen=True)
class PGExplainerConfig:
    """Explicit training and Concrete-gate choices for PGExplainer."""

    seed: int
    epochs: int = 30
    learning_rate: float = 1e-3
    hidden_dim: int = 64
    temperature: float = 0.5
    sparsity_weight: float = 1e-2
    entropy_weight: float = 1e-2
    threshold: float = 0.5

    def __post_init__(self) -> None:
        _seed(self.seed)
        _positive_int(self.epochs, "epochs")
        _positive_float(self.learning_rate, "learning_rate")
        _positive_int(self.hidden_dim, "hidden_dim")
        _positive_float(self.temperature, "temperature")
        _nonnegative_float(self.sparsity_weight, "sparsity_weight")
        _nonnegative_float(self.entropy_weight, "entropy_weight")
        _threshold(self.threshold)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(
            {"method": "pgexplainer", **self.to_dict()}
        )


@dataclass(frozen=True)
class CGIBExplainerConfig:
    """Explicit conditional information-bottleneck gate choices."""

    seed: int
    epochs: int = 30
    learning_rate: float = 1e-3
    hidden_dim: int = 64
    temperature: float = 0.5
    compression_weight: float = 1e-2
    prior_probability: float = 0.1
    threshold: float = 0.5

    def __post_init__(self) -> None:
        _seed(self.seed)
        _positive_int(self.epochs, "epochs")
        _positive_float(self.learning_rate, "learning_rate")
        _positive_int(self.hidden_dim, "hidden_dim")
        _positive_float(self.temperature, "temperature")
        _nonnegative_float(self.compression_weight, "compression_weight")
        prior = _positive_float(self.prior_probability, "prior_probability")
        if prior >= 1:
            raise ValueError("prior_probability must lie in (0, 1)")
        _threshold(self.threshold)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256({"method": "cgib", **self.to_dict()})


@dataclass(frozen=True)
class AttackWeaverExplainerConfig:
    """Threshold for the matcher selector probabilities used by AttackWeaver."""

    threshold: float = 0.5

    def __post_init__(self) -> None:
        _threshold(self.threshold)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(
            {"method": "attackweaver", **self.to_dict()}
        )


ExplainerConfig = (
    GNNExplainerConfig,
    PGExplainerConfig,
    CGIBExplainerConfig,
    AttackWeaverExplainerConfig,
)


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


def _edge_alignment_sha256(
    provenance_input_sha256: str, edge_ids: Sequence[str]
) -> str:
    return canonical_json_sha256(
        {
            "edge_ids": list(edge_ids),
            "format_version": "attackweaver-edge-alignment-v1",
            "provenance_input_sha256": provenance_input_sha256,
        }
    )


@dataclass(frozen=True)
class ExplanationArtifact:
    """Strict JSON artifact binding scores to model, inputs, and edge order."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-explanation-v1"
    METHODS: ClassVar[Tuple[str, ...]] = (
        "attackweaver",
        "gnnexplainer",
        "pgexplainer",
        "cgib",
    )

    method: str
    pair_id: str
    pair_sha256: str
    model_sha256: str
    explainer_state_sha256: str
    config: Mapping[str, object]
    config_sha256: str
    query_input_sha256: str
    provenance_input_sha256: str
    edge_id_alignment_sha256: str
    edge_ids: Tuple[str, ...]
    edge_scores: Tuple[float, ...]
    threshold: float
    selected_mask: Tuple[bool, ...]

    def __post_init__(self) -> None:
        if self.method not in self.METHODS:
            raise ValueError(f"method must be one of {self.METHODS}")
        if not isinstance(self.pair_id, str) or not self.pair_id.strip():
            raise ValueError("pair_id must be non-empty text")
        object.__setattr__(self, "pair_id", self.pair_id.strip())
        for name in (
            "pair_sha256",
            "model_sha256",
            "explainer_state_sha256",
            "config_sha256",
            "query_input_sha256",
            "provenance_input_sha256",
            "edge_id_alignment_sha256",
        ):
            object.__setattr__(self, name, require_sha256(getattr(self, name), name))
        if not isinstance(self.config, Mapping):
            raise TypeError("config must be a JSON object")
        config = dict(self.config)
        try:
            encoded = json.dumps(
                config,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            normalized_config = json.loads(encoded)
        except (TypeError, ValueError) as error:
            raise ValueError("config must contain strict JSON values") from error
        if not isinstance(normalized_config, dict):
            raise ValueError("config must be a JSON object")
        config_class = {
            "attackweaver": AttackWeaverExplainerConfig,
            "gnnexplainer": GNNExplainerConfig,
            "pgexplainer": PGExplainerConfig,
            "cgib": CGIBExplainerConfig,
        }[self.method]
        try:
            parsed_config = config_class(**normalized_config)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"config is not valid for method {self.method!r}: {error}"
            ) from error
        if parsed_config.to_dict() != normalized_config:
            raise ValueError("config payload is not canonical")
        object.__setattr__(self, "config", MappingProxyType(normalized_config))
        expected_config_hash = parsed_config.config_sha256
        if self.config_sha256 != expected_config_hash:
            raise ValueError("config_sha256 does not match explanation config")

        edge_ids = tuple(self.edge_ids)
        scores = tuple(self.edge_scores)
        selected = tuple(self.selected_mask)
        object.__setattr__(self, "edge_ids", edge_ids)
        object.__setattr__(self, "edge_scores", scores)
        object.__setattr__(self, "selected_mask", selected)
        if not edge_ids:
            raise ValueError("an explanation must contain at least one edge")
        if len(edge_ids) != len(set(edge_ids)):
            raise ValueError("edge_ids must be unique")
        if any(not isinstance(value, str) or not value.strip() for value in edge_ids):
            raise ValueError("edge_ids must contain non-empty strings")
        if len(scores) != len(edge_ids) or len(selected) != len(edge_ids):
            raise ValueError("edge IDs, scores, and masks must have equal length")
        normalized_scores = []
        for value in scores:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("edge scores must be numeric")
            score = float(value)
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("edge scores must be finite probabilities in [0, 1]")
            normalized_scores.append(score)
        object.__setattr__(self, "edge_scores", tuple(normalized_scores))
        if any(not isinstance(value, bool) for value in selected):
            raise ValueError("selected_mask must contain booleans")
        threshold = _threshold(self.threshold)
        object.__setattr__(self, "threshold", threshold)
        expected_mask = tuple(score >= threshold for score in normalized_scores)
        if selected != expected_mask:
            raise ValueError("selected_mask does not equal score >= threshold")
        expected_alignment = _edge_alignment_sha256(
            self.provenance_input_sha256, edge_ids
        )
        if self.edge_id_alignment_sha256 != expected_alignment:
            raise ValueError("edge alignment hash does not match input and edge IDs")

    def _content_dict(self) -> dict[str, object]:
        return {
            "config": dict(self.config),
            "config_sha256": self.config_sha256,
            "edge_id_alignment_sha256": self.edge_id_alignment_sha256,
            "edge_ids": list(self.edge_ids),
            "edge_scores": list(self.edge_scores),
            "explainer_state_sha256": self.explainer_state_sha256,
            "format_version": self.FORMAT_VERSION,
            "method": self.method,
            "model_sha256": self.model_sha256,
            "pair_id": self.pair_id,
            "pair_sha256": self.pair_sha256,
            "provenance_input_sha256": self.provenance_input_sha256,
            "query_input_sha256": self.query_input_sha256,
            "selected_mask": list(self.selected_mask),
            "threshold": self.threshold,
        }

    @property
    def artifact_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExplanationArtifact":
        _exact_keys(
            payload,
            (
                "artifact_sha256",
                "config",
                "config_sha256",
                "edge_id_alignment_sha256",
                "edge_ids",
                "edge_scores",
                "explainer_state_sha256",
                "format_version",
                "method",
                "model_sha256",
                "pair_id",
                "pair_sha256",
                "provenance_input_sha256",
                "query_input_sha256",
                "selected_mask",
                "threshold",
            ),
            "explanation artifact",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported explanation artifact format_version")
        for name in ("edge_ids", "edge_scores", "selected_mask"):
            if not isinstance(payload[name], list):
                raise ValueError(f"{name} must be a JSON array")
        artifact = cls(
            method=payload["method"],
            pair_id=payload["pair_id"],
            pair_sha256=payload["pair_sha256"],
            model_sha256=payload["model_sha256"],
            explainer_state_sha256=payload["explainer_state_sha256"],
            config=payload["config"],
            config_sha256=payload["config_sha256"],
            query_input_sha256=payload["query_input_sha256"],
            provenance_input_sha256=payload["provenance_input_sha256"],
            edge_id_alignment_sha256=payload["edge_id_alignment_sha256"],
            edge_ids=tuple(payload["edge_ids"]),
            edge_scores=tuple(payload["edge_scores"]),
            threshold=payload["threshold"],
            selected_mask=tuple(payload["selected_mask"]),
        )
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("artifact_sha256 does not match explanation content")
        if artifact.to_dict() != dict(payload):
            raise ValueError("explanation artifact is not canonical")
        return artifact


def _tensor_sha256(tensor: Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    raw = value.view(torch.uint8).numpy().tobytes()
    return canonical_json_sha256(
        {
            "data_sha256": hashlib.sha256(raw).hexdigest(),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
        }
    )


def graph_tensor_sha256(graph: GraphTensor) -> str:
    """Hash every GraphTensor field, including exact dtype and row order."""

    if not isinstance(graph, GraphTensor):
        raise TypeError("graph must be a GraphTensor")
    graph.validate()
    return canonical_json_sha256(
        {
            "batch": _tensor_sha256(graph.batch),
            "edge_features": _tensor_sha256(graph.edge_features),
            "edge_index": _tensor_sha256(graph.edge_index),
            "format_version": "attackweaver-graph-tensor-v1",
            "node_features": _tensor_sha256(graph.node_features),
            "node_types": _tensor_sha256(graph.node_types),
        }
    )


def _module_state_sha256(module: nn.Module) -> str:
    return canonical_json_sha256(
        {
            "class": f"{type(module).__module__}.{type(module).__qualname__}",
            "state": {
                name: _tensor_sha256(value)
                for name, value in sorted(module.state_dict().items())
            },
        }
    )


def matcher_sha256(model: AttackWeaverMatcher) -> str:
    """Hash matcher architecture, configuration, parameters, and buffers."""

    if not isinstance(model, AttackWeaverMatcher):
        raise TypeError("model must be an AttackWeaverMatcher")
    return canonical_json_sha256(
        {
            "class": f"{type(model).__module__}.{type(model).__qualname__}",
            "edge_feature_dim": model.edge_feature_dim,
            "matching_config": asdict(model.config),
            "node_feature_dim": model.node_feature_dim,
            "state_sha256": _module_state_sha256(model),
        }
    )


def _validate_request(
    model: AttackWeaverMatcher,
    query: GraphTensor,
    provenance: GraphTensor,
    edge_ids: Sequence[str],
    pair_id: str,
    pair_sha256: str,
) -> Tuple[str, ...]:
    if not isinstance(model, AttackWeaverMatcher):
        raise ExplanationInputError("model must be an AttackWeaverMatcher")
    if not isinstance(query, GraphTensor) or not isinstance(provenance, GraphTensor):
        raise ExplanationInputError("query and provenance must be GraphTensor values")
    try:
        query.validate()
        provenance.validate()
    except (TypeError, ValueError) as error:
        raise ExplanationInputError(f"invalid graph tensor: {error}") from error
    if query.num_graphs != 1 or provenance.num_graphs != 1:
        raise ExplanationInputError("explainers require exactly one graph pair")
    if provenance.num_edges == 0:
        raise ExplanationInputError("cannot explain a provenance graph with no edges")
    if query.num_graphs != provenance.num_graphs:
        raise ExplanationInputError("query and provenance graph counts differ")
    if query.node_feature_dim != model.node_feature_dim or (
        provenance.node_feature_dim != model.node_feature_dim
    ):
        raise ExplanationInputError("graph node feature dimension differs from matcher")
    if query.edge_feature_dim != model.edge_feature_dim or (
        provenance.edge_feature_dim != model.edge_feature_dim
    ):
        raise ExplanationInputError("graph edge feature dimension differs from matcher")
    parameters = tuple(model.parameters())
    if not parameters:
        raise ExplanationInputError("matcher has no parameters")
    device = parameters[0].device
    dtype = parameters[0].dtype
    if query.node_features.device != provenance.node_features.device or (
        query.node_features.device != device
    ):
        raise ExplanationInputError("matcher and graph pair must share one device")
    if query.node_features.dtype != provenance.node_features.dtype or (
        query.node_features.dtype != dtype
    ):
        raise ExplanationInputError("matcher and graph features must share one dtype")
    identifiers = tuple(edge_ids)
    if len(identifiers) != provenance.num_edges:
        raise ExplanationInputError(
            "edge_ids must align one-to-one with provenance edge columns"
        )
    if len(set(identifiers)) != len(identifiers) or any(
        not isinstance(value, str) or not value.strip() for value in identifiers
    ):
        raise ExplanationInputError("edge_ids must be unique non-empty strings")
    if not isinstance(pair_id, str) or not pair_id.strip():
        raise ExplanationInputError("pair_id must be non-empty text")
    try:
        require_sha256(pair_sha256, "pair_sha256")
    except ValueError as error:
        raise ExplanationInputError(str(error)) from error
    return identifiers


@contextmanager
def _frozen_matcher(model: AttackWeaverMatcher):
    parameters = tuple(model.parameters())
    requires_grad = tuple(parameter.requires_grad for parameter in parameters)
    was_training = model.training
    model.eval()
    for parameter in parameters:
        parameter.requires_grad_(False)
    try:
        yield
    finally:
        for parameter, required in zip(parameters, requires_grad):
            parameter.requires_grad_(required)
        model.train(was_training)


def _entropy(probabilities: Tensor, eps: float = 1e-8) -> Tensor:
    values = probabilities.clamp(min=eps, max=1 - eps)
    return -(
        values * torch.log(values) + (1 - values) * torch.log(1 - values)
    ).mean()


def _masked_logits(
    model: AttackWeaverMatcher,
    query: GraphTensor,
    provenance: GraphTensor,
    edge_weights: Tensor,
) -> Tensor:
    if edge_weights.ndim != 1 or edge_weights.shape[0] != provenance.num_edges:
        raise ExplanationInputError("edge mask must align with provenance edges")
    encoded = model.encoder(query, provenance, edge_weights)
    query_graph = mean_pool(encoded.query_nodes, query.batch, query.num_graphs)
    provenance_graph = mean_pool(
        encoded.provenance_nodes, provenance.batch, provenance.num_graphs
    )
    return model.matching_head(
        torch.cat((query_graph, provenance_graph), dim=-1)
    ).squeeze(-1)


def _reference(
    model: AttackWeaverMatcher, query: GraphTensor, provenance: GraphTensor
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    with torch.no_grad():
        output = model(query, provenance)
        initial = model.encoder(query, provenance)
    return (
        output.probabilities.detach(),
        output.edge_probabilities.detach(),
        initial.query_nodes.detach(),
        initial.provenance_nodes.detach(),
        initial.provenance_edges.detach(),
    )


def _make_artifact(
    *,
    method: str,
    model: AttackWeaverMatcher,
    config: object,
    explainer_state_sha256: str,
    query: GraphTensor,
    provenance: GraphTensor,
    edge_ids: Tuple[str, ...],
    scores: Tensor,
    pair_id: str,
    pair_sha256: str,
) -> ExplanationArtifact:
    if not isinstance(config, ExplainerConfig):
        raise TypeError("config is not an explainer configuration")
    values = tuple(float(value) for value in scores.detach().cpu().tolist())
    threshold = float(config.threshold)  # type: ignore[attr-defined]
    provenance_hash = graph_tensor_sha256(provenance)
    return ExplanationArtifact(
        method=method,
        pair_id=pair_id,
        pair_sha256=pair_sha256,
        model_sha256=matcher_sha256(model),
        explainer_state_sha256=explainer_state_sha256,
        config=config.to_dict(),  # type: ignore[union-attr]
        config_sha256=config.config_sha256,  # type: ignore[union-attr]
        query_input_sha256=graph_tensor_sha256(query),
        provenance_input_sha256=provenance_hash,
        edge_id_alignment_sha256=_edge_alignment_sha256(
            provenance_hash, edge_ids
        ),
        edge_ids=edge_ids,
        edge_scores=values,
        threshold=threshold,
        selected_mask=tuple(value >= threshold for value in values),
    )


class GNNExplainer:
    """Instance-level learnable edge mask with fidelity and regularization."""

    def __init__(self, config: GNNExplainerConfig) -> None:
        if not isinstance(config, GNNExplainerConfig):
            raise TypeError("config must be a GNNExplainerConfig")
        self.config = config

    def explain(
        self,
        model: AttackWeaverMatcher,
        query: GraphTensor,
        provenance: GraphTensor,
        *,
        edge_ids: Sequence[str],
        pair_id: str,
        pair_sha256: str,
    ) -> ExplanationArtifact:
        identifiers = _validate_request(
            model, query, provenance, edge_ids, pair_id, pair_sha256
        )
        generator = torch.Generator(device=provenance.node_features.device)
        generator.manual_seed(self.config.seed)
        initial_logits = torch.empty(
            provenance.num_edges,
            device=provenance.node_features.device,
            dtype=provenance.node_features.dtype,
        ).uniform_(-0.1, 0.1, generator=generator)
        mask_logits = nn.Parameter(initial_logits)
        optimizer = torch.optim.Adam([mask_logits], lr=self.config.learning_rate)
        with _frozen_matcher(model):
            target, base_weights, _, _, _ = _reference(model, query, provenance)
            for _step in range(self.config.steps):
                optimizer.zero_grad(set_to_none=True)
                mask = torch.sigmoid(mask_logits)
                logits = _masked_logits(
                    model, query, provenance, base_weights * mask
                )
                fidelity = F.binary_cross_entropy_with_logits(logits, target)
                loss = (
                    fidelity
                    + self.config.sparsity_weight * mask.mean()
                    + self.config.entropy_weight * _entropy(mask)
                )
                if not torch.isfinite(loss).item():
                    raise ExplanationError("GNNExplainer loss is NaN or infinity")
                loss.backward()
                optimizer.step()
            scores = torch.sigmoid(mask_logits.detach())
        state_hash = canonical_json_sha256(
            {
                "method": "gnnexplainer",
                "optimized_mask_logits_sha256": _tensor_sha256(
                    mask_logits.detach()
                ),
            }
        )
        return _make_artifact(
            method="gnnexplainer",
            model=model,
            config=self.config,
            explainer_state_sha256=state_hash,
            query=query,
            provenance=provenance,
            edge_ids=identifiers,
            scores=scores,
            pair_id=pair_id,
            pair_sha256=pair_sha256,
        )


class AttackWeaverExplainer:
    """Expose the trained cross-graph selector's measured edge probabilities."""

    def __init__(self, config: AttackWeaverExplainerConfig) -> None:
        if not isinstance(config, AttackWeaverExplainerConfig):
            raise TypeError("config must be an AttackWeaverExplainerConfig")
        self.config = config

    def explain(
        self,
        model: AttackWeaverMatcher,
        query: GraphTensor,
        provenance: GraphTensor,
        *,
        edge_ids: Sequence[str],
        pair_id: str,
        pair_sha256: str,
    ) -> ExplanationArtifact:
        identifiers = _validate_request(
            model, query, provenance, edge_ids, pair_id, pair_sha256
        )
        if model.training:
            raise ExplanationInputError(
                "AttackWeaver selector explanation requires matcher.eval() mode"
            )
        with torch.no_grad():
            output = model(query, provenance)
            scores = output.edge_probabilities.detach()
        state_hash = canonical_json_sha256(
            {
                "method": "attackweaver",
                "model_sha256": matcher_sha256(model),
                "score": "selector_edge_probability",
            }
        )
        return _make_artifact(
            method="attackweaver",
            model=model,
            config=self.config,
            explainer_state_sha256=state_hash,
            query=query,
            provenance=provenance,
            edge_ids=identifiers,
            scores=scores,
            pair_id=pair_id,
            pair_sha256=pair_sha256,
        )


def _endpoint_inputs(
    provenance_nodes: Tensor, provenance_edges: Tensor, provenance: GraphTensor
) -> Tensor:
    source, target = provenance.edge_index
    return torch.cat(
        (
            provenance_nodes[source],
            provenance_edges,
            provenance_nodes[target],
        ),
        dim=-1,
    )


def _concrete_probabilities(
    logits: Tensor, temperature: float, generator: torch.Generator
) -> Tensor:
    finfo = torch.finfo(logits.dtype)
    uniform = torch.rand(
        logits.shape,
        generator=generator,
        device=logits.device,
        dtype=logits.dtype,
    ).clamp(min=finfo.eps, max=1 - finfo.eps)
    logistic_noise = torch.log(uniform) - torch.log1p(-uniform)
    return torch.sigmoid((logits + logistic_noise) / temperature)


class _TrainableGate(nn.Module):
    method: str

    def __init__(self, model: AttackWeaverMatcher, config: object) -> None:
        super().__init__()
        if not isinstance(model, AttackWeaverMatcher):
            raise TypeError("model must be an AttackWeaverMatcher")
        self.bound_model_sha256 = matcher_sha256(model)
        self.config = config
        self.register_buffer("_fitted", torch.tensor(False, dtype=torch.bool))

    @property
    def is_fitted(self) -> bool:
        return bool(self._fitted.item())

    def _verify_model(self, model: AttackWeaverMatcher) -> None:
        if matcher_sha256(model) != self.bound_model_sha256:
            raise ExplanationInputError(
                "explainer is bound to a different matcher state"
            )

    def _gate_logits(
        self,
        query_nodes: Tensor,
        provenance_nodes: Tensor,
        provenance_edges: Tensor,
        query: GraphTensor,
        provenance: GraphTensor,
    ) -> Tensor:
        raise NotImplementedError

    def _training_penalty(self, probabilities: Tensor) -> Tensor:
        raise NotImplementedError

    def _temperature(self) -> float:
        raise NotImplementedError

    def fit(
        self,
        model: AttackWeaverMatcher,
        training_pairs: Sequence[Tuple[GraphTensor, GraphTensor]],
    ) -> "_TrainableGate":
        self._verify_model(model)
        if self.is_fitted:
            raise ExplanationError("explainer gate is already fitted")
        pairs = tuple(training_pairs)
        if not pairs:
            raise ExplanationInputError("at least one training graph pair is required")
        for index, pair in enumerate(pairs):
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ExplanationInputError(
                    "training_pairs must contain (query, provenance) tuples"
                )
            _validate_request(
                model,
                pair[0],
                pair[1],
                tuple(f"training-edge-{index}-{edge}" for edge in range(pair[1].num_edges)),
                f"training-pair-{index}",
                hashlib.sha256(f"training-pair-{index}".encode("utf-8")).hexdigest(),
            )
        first_parameter = next(model.parameters())
        self.to(device=first_parameter.device, dtype=first_parameter.dtype)
        optimizer = torch.optim.Adam(
            self.parameters(), lr=self.config.learning_rate  # type: ignore[attr-defined]
        )
        generator = torch.Generator(device=first_parameter.device)
        generator.manual_seed(self.config.seed)  # type: ignore[attr-defined]
        with _frozen_matcher(model):
            for _epoch in range(self.config.epochs):  # type: ignore[attr-defined]
                for query, provenance in pairs:
                    target, base_weights, query_nodes, provenance_nodes, provenance_edges = (
                        _reference(model, query, provenance)
                    )
                    optimizer.zero_grad(set_to_none=True)
                    gate_logits = self._gate_logits(
                        query_nodes,
                        provenance_nodes,
                        provenance_edges,
                        query,
                        provenance,
                    )
                    probabilities = _concrete_probabilities(
                        gate_logits, self._temperature(), generator
                    )
                    masked_logits = _masked_logits(
                        model, query, provenance, base_weights * probabilities
                    )
                    fidelity = F.binary_cross_entropy_with_logits(
                        masked_logits, target
                    )
                    loss = fidelity + self._training_penalty(probabilities)
                    if not torch.isfinite(loss).item():
                        raise ExplanationError(
                            f"{self.method} training loss is NaN or infinity"
                        )
                    loss.backward()
                    optimizer.step()
        self._fitted.fill_(True)
        return self

    def explain(
        self,
        model: AttackWeaverMatcher,
        query: GraphTensor,
        provenance: GraphTensor,
        *,
        edge_ids: Sequence[str],
        pair_id: str,
        pair_sha256: str,
    ) -> ExplanationArtifact:
        self._verify_model(model)
        if not self.is_fitted:
            raise ExplanationError("fit the explainer gate before inference")
        identifiers = _validate_request(
            model, query, provenance, edge_ids, pair_id, pair_sha256
        )
        with _frozen_matcher(model), torch.no_grad():
            _, _, query_nodes, provenance_nodes, provenance_edges = _reference(
                model, query, provenance
            )
            logits = self._gate_logits(
                query_nodes,
                provenance_nodes,
                provenance_edges,
                query,
                provenance,
            )
            scores = torch.sigmoid(logits / self._temperature())
        return _make_artifact(
            method=self.method,
            model=model,
            config=self.config,
            explainer_state_sha256=_module_state_sha256(self),
            query=query,
            provenance=provenance,
            edge_ids=identifiers,
            scores=scores,
            pair_id=pair_id,
            pair_sha256=pair_sha256,
        )


class PGExplainer(_TrainableGate):
    """Dataset-trained endpoint-state MLP with a Concrete edge gate."""

    method = "pgexplainer"

    def __init__(
        self, model: AttackWeaverMatcher, config: PGExplainerConfig
    ) -> None:
        if not isinstance(config, PGExplainerConfig):
            raise TypeError("config must be a PGExplainerConfig")
        super().__init__(model, config)
        input_dim = model.config.node_state_dim * 2 + model.config.edge_state_dim
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.gate = nn.Sequential(
                nn.Linear(input_dim, config.hidden_dim),
                nn.ReLU(),
                nn.Linear(config.hidden_dim, 1),
            )

    def _gate_logits(
        self,
        query_nodes: Tensor,
        provenance_nodes: Tensor,
        provenance_edges: Tensor,
        query: GraphTensor,
        provenance: GraphTensor,
    ) -> Tensor:
        del query_nodes, query
        return self.gate(
            _endpoint_inputs(provenance_nodes, provenance_edges, provenance)
        ).squeeze(-1)

    def _training_penalty(self, probabilities: Tensor) -> Tensor:
        return (
            self.config.sparsity_weight * probabilities.mean()
            + self.config.entropy_weight * _entropy(probabilities)
        )

    def _temperature(self) -> float:
        return self.config.temperature


class CGIBExplainer(_TrainableGate):
    """Conditional graph information-bottleneck edge gate."""

    method = "cgib"

    def __init__(
        self, model: AttackWeaverMatcher, config: CGIBExplainerConfig
    ) -> None:
        if not isinstance(config, CGIBExplainerConfig):
            raise TypeError("config must be a CGIBExplainerConfig")
        super().__init__(model, config)
        input_dim = (
            model.config.node_state_dim * 3 + model.config.edge_state_dim
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.gate = nn.Sequential(
                nn.Linear(input_dim, config.hidden_dim),
                nn.ReLU(),
                nn.Linear(config.hidden_dim, 1),
            )

    def _gate_logits(
        self,
        query_nodes: Tensor,
        provenance_nodes: Tensor,
        provenance_edges: Tensor,
        query: GraphTensor,
        provenance: GraphTensor,
    ) -> Tensor:
        endpoint = _endpoint_inputs(
            provenance_nodes, provenance_edges, provenance
        )
        condition = mean_pool(query_nodes, query.batch, query.num_graphs)
        edge_condition = condition[provenance.edge_batch]
        return self.gate(torch.cat((endpoint, edge_condition), dim=-1)).squeeze(-1)

    def _training_penalty(self, probabilities: Tensor) -> Tensor:
        eps = torch.finfo(probabilities.dtype).eps
        posterior = probabilities.clamp(min=eps, max=1 - eps)
        prior = posterior.new_tensor(self.config.prior_probability)
        kl = (
            posterior * torch.log(posterior / prior)
            + (1 - posterior) * torch.log((1 - posterior) / (1 - prior))
        ).mean()
        return self.config.compression_weight * kl

    def _temperature(self) -> float:
        return self.config.temperature


def verify_explanation_artifact(
    artifact: ExplanationArtifact,
    model: AttackWeaverMatcher,
    query: GraphTensor,
    provenance: GraphTensor,
    *,
    edge_ids: Sequence[str],
    pair_id: str,
    pair_sha256: str,
    config: object,
    explainer: Optional[nn.Module] = None,
) -> None:
    """Recompute all external artifact bindings and reject any mismatch."""

    if not isinstance(artifact, ExplanationArtifact):
        raise ExplanationIntegrityError("artifact must be an ExplanationArtifact")
    identifiers = _validate_request(
        model, query, provenance, edge_ids, pair_id, pair_sha256
    )
    if not isinstance(config, ExplainerConfig):
        raise ExplanationIntegrityError("config is not an explainer configuration")
    expected = {
        "pair_id": pair_id.strip(),
        "pair_sha256": pair_sha256,
        "model_sha256": matcher_sha256(model),
        "config_sha256": config.config_sha256,  # type: ignore[union-attr]
        "query_input_sha256": graph_tensor_sha256(query),
        "provenance_input_sha256": graph_tensor_sha256(provenance),
        "edge_ids": identifiers,
    }
    for name, value in expected.items():
        if getattr(artifact, name) != value:
            raise ExplanationIntegrityError(
                f"artifact {name} does not match the supplied verification input"
            )
    if dict(artifact.config) != config.to_dict():  # type: ignore[union-attr]
        raise ExplanationIntegrityError("artifact config payload differs")
    if explainer is not None:
        if artifact.explainer_state_sha256 != _module_state_sha256(explainer):
            raise ExplanationIntegrityError("artifact explainer state differs")


__all__ = [
    "AttackWeaverExplainer",
    "AttackWeaverExplainerConfig",
    "CGIBExplainer",
    "CGIBExplainerConfig",
    "ExplanationArtifact",
    "ExplanationError",
    "ExplanationInputError",
    "ExplanationIntegrityError",
    "GNNExplainer",
    "GNNExplainerConfig",
    "PGExplainer",
    "PGExplainerConfig",
    "graph_tensor_sha256",
    "matcher_sha256",
    "verify_explanation_artifact",
]
