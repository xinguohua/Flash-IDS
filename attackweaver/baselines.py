"""First-party executable implementations of five paper baselines.

Each model exposes the same fail-closed :class:`GraphTensor` interface and is
bound to an explicit paper algorithm contract, signed configuration, and
reproducible AttackWeaver training/evaluation path.
"""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .matching import GraphTensor, mean_pool
from .query import canonical_json_sha256, require_sha256


_CONFIG_VERSION = "attackweaver.baseline-config.v1"
_MANIFEST_VERSION = "attackweaver.baseline-output-manifest.v1"
_OUTPUT_VERSION = "attackweaver.baseline-output.v1"
_IMPLEMENTATION_ORIGIN = "independent_attackweaver_reimplementation"
_METHODS = (
    "Poirot",
    "DeepHunter",
    "ProvG-Searcher",
    "IsoNet++",
    "APT-CGLP",
)


def _plain_json(value: object, field_name: str) -> object:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        return json.loads(encoded)
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"{field_name} must contain strict JSON values") from error


def _nonempty_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text")
    return value.strip()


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
        raise ValueError(f"{field_name} must be a positive finite number")
    return float(value)


def _nonnegative_float(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0
    ):
        raise ValueError(f"{field_name} must be a non-negative finite number")
    return float(value)


@dataclass(frozen=True)
class BaselineConfig:
    """Signed runtime choices and provenance for one baseline implementation."""

    method: str
    seed: int
    node_feature_dim: int
    edge_feature_dim: int
    threshold: float
    algorithm_provenance: Mapping[str, Any]
    release_implementation_choices: Mapping[str, Any]
    hyperparameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.method not in _METHODS:
            raise ValueError(f"unsupported baseline method: {self.method!r}")
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed <= 2**63 - 1
        ):
            raise ValueError("seed must be a non-negative integer")
        _positive_int(self.node_feature_dim, "node_feature_dim")
        _positive_int(self.edge_feature_dim, "edge_feature_dim")
        if (
            isinstance(self.threshold, bool)
            or not isinstance(self.threshold, (int, float))
            or not math.isfinite(float(self.threshold))
            or not 0 < float(self.threshold) < 1
        ):
            raise ValueError("threshold must be finite and lie in (0, 1)")

        provenance = _plain_json(self.algorithm_provenance, "algorithm_provenance")
        choices = _plain_json(
            self.release_implementation_choices, "release_implementation_choices"
        )
        hyperparameters = _plain_json(self.hyperparameters, "hyperparameters")
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError("algorithm_provenance must be a non-empty object")
        if provenance.get("method_name") != self.method:
            raise ValueError("algorithm_provenance.method_name must match method")
        if provenance.get("implementation_origin") != _IMPLEMENTATION_ORIGIN:
            raise ValueError(
                "algorithm_provenance must identify an independent reimplementation"
            )
        if provenance.get("implementation_basis") != "paper_algorithm_contract":
            raise ValueError(
                "algorithm_provenance must bind the paper algorithm contract"
            )
        _nonempty_text(provenance.get("source_description"), "source_description")
        if not isinstance(choices, dict) or not choices:
            raise ValueError("release_implementation_choices must be non-empty")
        if not isinstance(hyperparameters, dict):
            raise ValueError("hyperparameters must be an object")
        object.__setattr__(self, "algorithm_provenance", provenance)
        object.__setattr__(self, "release_implementation_choices", choices)
        object.__setattr__(self, "hyperparameters", hyperparameters)
        self._validate_method_hyperparameters()

    def _validate_method_hyperparameters(self) -> None:
        values = self.hyperparameters
        if self.method == "Poirot":
            _positive_int(values.get("path_hops"), "hyperparameters.path_hops")
            index = values.get("ioc_feature_index")
            if (
                isinstance(index, bool)
                or not isinstance(index, int)
                or not 0 <= index < self.node_feature_dim
            ):
                raise ValueError(
                    "hyperparameters.ioc_feature_index must index node features"
                )
            weights = [
                _nonnegative_float(values.get(name), f"hyperparameters.{name}")
                for name in ("node_weight", "relation_weight", "path_weight")
            ]
            if sum(weights) <= 0:
                raise ValueError("Poirot heuristic weights must have positive sum")
            return

        _positive_int(values.get("hidden_dim"), "hyperparameters.hidden_dim")
        if self.method in {"DeepHunter", "ProvG-Searcher", "APT-CGLP"}:
            _positive_int(values.get("layers"), "hyperparameters.layers")
        if self.method == "ProvG-Searcher":
            _positive_float(values.get("temperature"), "hyperparameters.temperature")
            _nonnegative_float(
                values.get("coverage_weight"), "hyperparameters.coverage_weight"
            )
        elif self.method == "IsoNet++":
            _positive_int(
                values.get("alignment_rounds"), "hyperparameters.alignment_rounds"
            )
            _positive_int(
                values.get("sinkhorn_iterations"),
                "hyperparameters.sinkhorn_iterations",
            )
            _positive_float(values.get("temperature"), "hyperparameters.temperature")
        elif self.method == "APT-CGLP":
            _positive_int(
                values.get("report_embedding_dim"),
                "hyperparameters.report_embedding_dim",
            )
            _positive_float(values.get("temperature"), "hyperparameters.temperature")

    def _content_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": _CONFIG_VERSION,
            "method": self.method,
            "seed": self.seed,
            "node_feature_dim": self.node_feature_dim,
            "edge_feature_dim": self.edge_feature_dim,
            "threshold": float(self.threshold),
            "algorithm_provenance": dict(self.algorithm_provenance),
            "release_implementation_choices": dict(self.release_implementation_choices),
            "hyperparameters": dict(self.hyperparameters),
        }

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, Any]:
        payload = self._content_dict()
        payload["config_sha256"] = self.config_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BaselineConfig":
        if not isinstance(payload, Mapping):
            raise TypeError("baseline config must be an object")
        expected = {
            "schema_version",
            "method",
            "seed",
            "node_feature_dim",
            "edge_feature_dim",
            "threshold",
            "algorithm_provenance",
            "release_implementation_choices",
            "hyperparameters",
        }
        actual = set(payload)
        unexpected = actual - expected - {"config_sha256"}
        missing = expected - actual
        if missing or unexpected:
            raise ValueError(
                f"invalid baseline config keys; missing={sorted(missing)}, "
                f"extra={sorted(unexpected)}"
            )
        if payload["schema_version"] != _CONFIG_VERSION:
            raise ValueError("unsupported baseline config schema_version")
        config = cls(
            method=payload["method"],
            seed=payload["seed"],
            node_feature_dim=payload["node_feature_dim"],
            edge_feature_dim=payload["edge_feature_dim"],
            threshold=payload["threshold"],
            algorithm_provenance=payload["algorithm_provenance"],
            release_implementation_choices=payload["release_implementation_choices"],
            hyperparameters=payload["hyperparameters"],
        )
        supplied_hash = payload.get("config_sha256")
        if supplied_hash is not None and supplied_hash != config.config_sha256:
            raise ValueError("baseline config_sha256 mismatch")
        return config

    @classmethod
    def from_json(cls, text: str) -> "BaselineConfig":
        if not isinstance(text, str):
            raise TypeError("baseline config JSON must be text")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError("invalid baseline config JSON") from error
        return cls.from_dict(payload)


def load_baseline_config(path: Union[str, Path]) -> BaselineConfig:
    return BaselineConfig.from_json(Path(path).read_text(encoding="utf-8"))


def _tensor_payload(tensor: Tensor) -> Dict[str, Any]:
    if not isinstance(tensor, Tensor):
        raise TypeError("manifest tensor values must be torch.Tensor instances")
    if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
        raise ValueError("manifest tensors must be finite")
    return {
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "shape": list(tensor.shape),
        "values": tensor.detach().cpu().tolist(),
    }


_FLOAT_DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "bfloat16": torch.bfloat16,
}


def _tensor_from_payload(
    payload: Mapping[str, Any], *, boolean: bool = False
) -> Tensor:
    if not isinstance(payload, Mapping) or set(payload) != {"dtype", "shape", "values"}:
        raise ValueError("invalid serialized tensor payload")
    dtype_name = payload["dtype"]
    if boolean:
        if dtype_name != "bool":
            raise ValueError("matched tensor must use bool dtype")
        dtype = torch.bool
    else:
        if dtype_name not in _FLOAT_DTYPES:
            raise ValueError("baseline score tensors must use a floating dtype")
        dtype = _FLOAT_DTYPES[dtype_name]
    shape = payload["shape"]
    if not isinstance(shape, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 0
        for value in shape
    ):
        raise ValueError("serialized tensor shape is invalid")
    tensor = torch.tensor(payload["values"], dtype=dtype)
    if list(tensor.shape) != shape:
        raise ValueError("serialized tensor values do not match declared shape")
    return tensor


def _graph_payload(graph: GraphTensor) -> Dict[str, Any]:
    return {
        "node_features": _tensor_payload(graph.node_features),
        "edge_index": _tensor_payload(graph.edge_index),
        "edge_features": _tensor_payload(graph.edge_features),
        "node_types": _tensor_payload(graph.node_types),
        "batch": _tensor_payload(graph.batch),
    }


def _state_sha256(module: nn.Module) -> str:
    payload = {
        name: _tensor_payload(value)
        for name, value in sorted(module.state_dict().items())
    }
    return canonical_json_sha256(payload)


def _output_content(
    *,
    method: str,
    logits: Tensor,
    probabilities: Tensor,
    matched: Tensor,
    node_scores: Tensor,
    edge_scores: Tensor,
) -> Dict[str, Any]:
    return {
        "schema_version": _OUTPUT_VERSION,
        "method": method,
        "logits": _tensor_payload(logits),
        "probabilities": _tensor_payload(probabilities),
        "matched": _tensor_payload(matched),
        "node_scores": _tensor_payload(node_scores),
        "edge_scores": _tensor_payload(edge_scores),
    }


@dataclass(frozen=True)
class BaselineManifest:
    """Hashes binding method provenance, configuration, weights, input, and output."""

    method: str
    config: Mapping[str, Any]
    model_state_sha256: str
    input_sha256: str
    output_sha256: str

    def __post_init__(self) -> None:
        if self.method not in _METHODS:
            raise ValueError("manifest method is unsupported")
        config = BaselineConfig.from_dict(self.config)
        if config.method != self.method:
            raise ValueError("manifest method does not match its config")
        object.__setattr__(self, "config", config.to_dict())
        require_sha256(self.model_state_sha256, "model_state_sha256")
        require_sha256(self.input_sha256, "input_sha256")
        require_sha256(self.output_sha256, "output_sha256")

    def _content_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": _MANIFEST_VERSION,
            "method": self.method,
            "config": dict(self.config),
            "model_state_sha256": self.model_state_sha256,
            "input_sha256": self.input_sha256,
            "output_sha256": self.output_sha256,
        }

    @property
    def manifest_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, Any]:
        payload = self._content_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BaselineManifest":
        expected = {
            "schema_version",
            "method",
            "config",
            "model_state_sha256",
            "input_sha256",
            "output_sha256",
            "manifest_sha256",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ValueError("invalid baseline manifest keys")
        if payload["schema_version"] != _MANIFEST_VERSION:
            raise ValueError("unsupported baseline manifest schema_version")
        manifest = cls(
            method=payload["method"],
            config=payload["config"],
            model_state_sha256=payload["model_state_sha256"],
            input_sha256=payload["input_sha256"],
            output_sha256=payload["output_sha256"],
        )
        if payload["manifest_sha256"] != manifest.manifest_sha256:
            raise ValueError("baseline manifest_sha256 mismatch")
        return manifest


@dataclass(frozen=True)
class BaselineOutput:
    """Unified predictions and reconstruction evidence for every baseline."""

    logits: Tensor
    probabilities: Tensor
    matched: Tensor
    node_scores: Tensor
    edge_scores: Tensor
    method: str
    manifest: BaselineManifest

    def __post_init__(self) -> None:
        if self.method not in _METHODS or self.manifest.method != self.method:
            raise ValueError("output method must match a supported manifest method")
        tensors = {
            "logits": self.logits,
            "probabilities": self.probabilities,
            "matched": self.matched,
            "node_scores": self.node_scores,
            "edge_scores": self.edge_scores,
        }
        if any(not isinstance(value, Tensor) for value in tensors.values()):
            raise TypeError("all baseline outputs must be torch.Tensor values")
        if self.logits.ndim != 1 or self.logits.numel() == 0:
            raise ValueError("logits must have shape [B] with B > 0")
        if self.probabilities.shape != self.logits.shape:
            raise ValueError("probabilities must have the same shape as logits")
        if self.matched.shape != self.logits.shape or self.matched.dtype != torch.bool:
            raise ValueError("matched must be a bool tensor with shape [B]")
        if self.node_scores.ndim != 1 or self.node_scores.numel() == 0:
            raise ValueError("node_scores must have shape [N_p] with N_p > 0")
        if self.edge_scores.ndim != 1 or self.edge_scores.numel() == 0:
            raise ValueError("edge_scores must have shape [E_p] with E_p > 0")
        float_tensors = (
            self.logits,
            self.probabilities,
            self.node_scores,
            self.edge_scores,
        )
        if any(not value.is_floating_point() for value in float_tensors):
            raise TypeError("baseline logits and scores must use floating dtypes")
        devices = {value.device for value in tensors.values()}
        if len(devices) != 1:
            raise ValueError("all baseline outputs must be on the same device")
        if any(not torch.isfinite(value).all().item() for value in float_tensors):
            raise ValueError("baseline outputs must be finite")
        bounded = (self.probabilities, self.node_scores, self.edge_scores)
        if any(torch.any((value < 0) | (value > 1)).item() for value in bounded):
            raise ValueError(
                "probabilities and reconstruction scores must lie in [0, 1]"
            )
        config = BaselineConfig.from_dict(self.manifest.config)
        expected_matched = self.probabilities >= config.threshold
        if not torch.equal(self.matched, expected_matched):
            raise ValueError("matched decisions do not use the configured threshold")
        content = _output_content(
            method=self.method,
            logits=self.logits,
            probabilities=self.probabilities,
            matched=self.matched,
            node_scores=self.node_scores,
            edge_scores=self.edge_scores,
        )
        if canonical_json_sha256(content) != self.manifest.output_sha256:
            raise ValueError("baseline output_sha256 mismatch")

    def to_dict(self) -> Dict[str, Any]:
        payload = _output_content(
            method=self.method,
            logits=self.logits,
            probabilities=self.probabilities,
            matched=self.matched,
            node_scores=self.node_scores,
            edge_scores=self.edge_scores,
        )
        payload["manifest"] = self.manifest.to_dict()
        return payload

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BaselineOutput":
        expected = {
            "schema_version",
            "method",
            "logits",
            "probabilities",
            "matched",
            "node_scores",
            "edge_scores",
            "manifest",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ValueError("invalid baseline output keys")
        if payload["schema_version"] != _OUTPUT_VERSION:
            raise ValueError("unsupported baseline output schema_version")
        return cls(
            logits=_tensor_from_payload(payload["logits"]),
            probabilities=_tensor_from_payload(payload["probabilities"]),
            matched=_tensor_from_payload(payload["matched"], boolean=True),
            node_scores=_tensor_from_payload(payload["node_scores"]),
            edge_scores=_tensor_from_payload(payload["edge_scores"]),
            method=payload["method"],
            manifest=BaselineManifest.from_dict(payload["manifest"]),
        )

    @classmethod
    def from_json(cls, text: str) -> "BaselineOutput":
        if not isinstance(text, str):
            raise TypeError("baseline output JSON must be text")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError("invalid baseline output JSON") from error
        return cls.from_dict(payload)


def _edge_counts(graph: GraphTensor) -> Tensor:
    return torch.bincount(graph.edge_batch, minlength=graph.num_graphs)


def _validate_graph(
    graph: GraphTensor,
    config: BaselineConfig,
    field_name: str,
) -> None:
    if not isinstance(graph, GraphTensor):
        raise TypeError(f"{field_name} must be a GraphTensor")
    graph.validate()
    if graph.node_feature_dim != config.node_feature_dim:
        raise ValueError(f"{field_name} node feature dimension does not match config")
    if graph.edge_feature_dim != config.edge_feature_dim:
        raise ValueError(f"{field_name} edge feature dimension does not match config")
    if graph.num_edges == 0 or torch.any(_edge_counts(graph) == 0).item():
        raise ValueError(f"every graph in {field_name} must contain at least one edge")


def _validate_pair(
    query: GraphTensor,
    provenance: GraphTensor,
    config: BaselineConfig,
) -> None:
    _validate_graph(query, config, "query")
    _validate_graph(provenance, config, "provenance")
    if query.num_graphs != provenance.num_graphs:
        raise ValueError("query and provenance batches must contain equal graph counts")
    if query.node_features.device != provenance.node_features.device:
        raise ValueError("query and provenance must use the same device")
    if query.node_features.dtype != provenance.node_features.dtype:
        raise TypeError("query and provenance must use the same floating dtype")


def _batch_mean(values: Tensor, batch: Tensor, num_graphs: int) -> Tensor:
    if values.ndim != 1 or batch.ndim != 1 or values.shape != batch.shape:
        raise ValueError("values and batch must have matching shape [N]")
    totals = values.new_zeros(num_graphs)
    totals.index_add_(0, batch, values)
    counts = torch.bincount(batch, minlength=num_graphs).to(values.dtype)
    return totals / counts.clamp_min(1)


def _cosine_unit(left: Tensor, right: Tensor, eps: float = 1e-8) -> Tensor:
    left_unit = F.normalize(left, p=2, dim=-1, eps=eps)
    right_unit = F.normalize(right, p=2, dim=-1, eps=eps)
    return ((left_unit @ right_unit.transpose(0, 1)) + 1.0) / 2.0


def _typed_alignment(
    query_states: Tensor,
    provenance_states: Tensor,
    query: GraphTensor,
    provenance: GraphTensor,
) -> Tuple[Tensor, Tensor, Tuple[Tuple[Tensor, Tensor, Tensor], ...]]:
    provenance_scores = provenance_states.new_zeros(provenance.num_nodes)
    query_scores = query_states.new_zeros(query.num_nodes)
    matrices = []
    for graph_id in range(query.num_graphs):
        query_ids = torch.nonzero(query.batch == graph_id, as_tuple=False).flatten()
        provenance_ids = torch.nonzero(
            provenance.batch == graph_id, as_tuple=False
        ).flatten()
        similarities = _cosine_unit(
            query_states[query_ids], provenance_states[provenance_ids]
        )
        compatible = query.node_types[query_ids].unsqueeze(1) == provenance.node_types[
            provenance_ids
        ].unsqueeze(0)
        similarities = similarities * compatible.to(similarities.dtype)
        valid_query = compatible.any(dim=1)
        valid_provenance = compatible.any(dim=0)
        if valid_query.any().item():
            query_scores[query_ids[valid_query]] = (
                similarities[valid_query].max(dim=1).values
            )
        if valid_provenance.any().item():
            provenance_scores[provenance_ids[valid_provenance]] = (
                similarities[:, valid_provenance].max(dim=0).values
            )
        matrices.append((query_ids, provenance_ids, similarities))
    return provenance_scores, query_scores, tuple(matrices)


def _edge_alignment(
    query: GraphTensor,
    provenance: GraphTensor,
    query_edge_states: Tensor,
    provenance_edge_states: Tensor,
    provenance_node_scores: Tensor,
) -> Tensor:
    scores = provenance_edge_states.new_zeros(provenance.num_edges)
    query_source, query_target = query.edge_index
    provenance_source, provenance_target = provenance.edge_index
    for graph_id in range(query.num_graphs):
        query_edges = torch.nonzero(
            query.edge_batch == graph_id, as_tuple=False
        ).flatten()
        provenance_edges = torch.nonzero(
            provenance.edge_batch == graph_id, as_tuple=False
        ).flatten()
        relation_similarity = _cosine_unit(
            query_edge_states[query_edges], provenance_edge_states[provenance_edges]
        )
        query_head_types = query.node_types[query_source[query_edges]]
        query_tail_types = query.node_types[query_target[query_edges]]
        provenance_head_types = provenance.node_types[
            provenance_source[provenance_edges]
        ]
        provenance_tail_types = provenance.node_types[
            provenance_target[provenance_edges]
        ]
        compatible = (
            query_head_types.unsqueeze(1) == provenance_head_types.unsqueeze(0)
        ) & (query_tail_types.unsqueeze(1) == provenance_tail_types.unsqueeze(0))
        relation_similarity = relation_similarity * compatible.to(
            relation_similarity.dtype
        )
        valid = compatible.any(dim=0)
        aligned_relation = relation_similarity.new_zeros(provenance_edges.numel())
        if valid.any().item():
            aligned_relation[valid] = relation_similarity[:, valid].max(dim=0).values
        endpoint_scores = (
            provenance_node_scores[provenance_source[provenance_edges]]
            + provenance_node_scores[provenance_target[provenance_edges]]
        ) / 2.0
        scores[provenance_edges] = (aligned_relation + endpoint_scores) / 2.0
    return scores.clamp(0, 1)


class _DirectedMessageLayer(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.in_message = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.out_message = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.update = nn.GRUCell(hidden_dim * 3, hidden_dim)

    def forward(
        self, node_states: Tensor, edge_states: Tensor, edge_index: Tensor
    ) -> Tensor:
        source, target = edge_index
        incoming = node_states.new_zeros(node_states.shape)
        outgoing = node_states.new_zeros(node_states.shape)
        incoming_messages = self.in_message(
            torch.cat((node_states[source], edge_states), dim=-1)
        )
        outgoing_messages = self.out_message(
            torch.cat((node_states[target], edge_states), dim=-1)
        )
        incoming.index_add_(0, target, incoming_messages)
        outgoing.index_add_(0, source, outgoing_messages)
        indegree = torch.bincount(target, minlength=node_states.shape[0]).to(
            node_states.dtype
        )
        outdegree = torch.bincount(source, minlength=node_states.shape[0]).to(
            node_states.dtype
        )
        incoming = incoming / indegree.clamp_min(1).unsqueeze(-1)
        outgoing = outgoing / outdegree.clamp_min(1).unsqueeze(-1)
        return self.update(
            torch.cat((node_states, incoming, outgoing), dim=-1), node_states
        )


class _GraphEncoder(nn.Module):
    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        hidden_dim: int,
        layers: int,
    ) -> None:
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim), nn.ReLU()
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_feature_dim, hidden_dim), nn.ReLU()
        )
        self.layers = nn.ModuleList(
            [_DirectedMessageLayer(hidden_dim) for _ in range(layers)]
        )
        self.normalization = nn.LayerNorm(hidden_dim)

    def forward(self, graph: GraphTensor) -> Tuple[Tensor, Tensor, Tensor]:
        node_states = self.node_encoder(graph.node_features)
        edge_states = self.edge_encoder(graph.edge_features)
        for layer in self.layers:
            node_states = layer(node_states, edge_states, graph.edge_index)
        node_states = self.normalization(node_states)
        return (
            node_states,
            edge_states,
            mean_pool(node_states, graph.batch, graph.num_graphs),
        )


class _BaselineBase(nn.Module):
    method: str

    def __init__(self, config: BaselineConfig) -> None:
        super().__init__()
        if config.method != self.method:
            raise ValueError(f"{self.__class__.__name__} requires method={self.method}")
        self.config = config

    def _seeded(self):
        return torch.random.fork_rng(devices=[])

    def _validate_model_tensor(self, tensor: Tensor) -> None:
        parameter = next(self.parameters(), None)
        if parameter is None:
            return
        if parameter.device != tensor.device:
            raise ValueError("model parameters and graph tensors must share a device")
        if parameter.dtype != tensor.dtype:
            raise TypeError(
                "model parameters and graph tensors must share a floating dtype"
            )

    def _finish(
        self,
        *,
        logits: Tensor,
        node_scores: Tensor,
        edge_scores: Tensor,
        input_payload: Mapping[str, Any],
    ) -> BaselineOutput:
        probabilities = torch.sigmoid(logits)
        matched = probabilities >= self.config.threshold
        content = _output_content(
            method=self.method,
            logits=logits,
            probabilities=probabilities,
            matched=matched,
            node_scores=node_scores.clamp(0, 1),
            edge_scores=edge_scores.clamp(0, 1),
        )
        manifest = BaselineManifest(
            method=self.method,
            config=self.config.to_dict(),
            model_state_sha256=_state_sha256(self),
            input_sha256=canonical_json_sha256(input_payload),
            output_sha256=canonical_json_sha256(content),
        )
        return BaselineOutput(
            logits=logits,
            probabilities=probabilities,
            matched=matched,
            node_scores=node_scores.clamp(0, 1),
            edge_scores=edge_scores.clamp(0, 1),
            method=self.method,
            manifest=manifest,
        )

    @staticmethod
    def compute_loss(output: BaselineOutput, labels: Tensor) -> Tensor:
        if not isinstance(output, BaselineOutput):
            raise TypeError("output must be a BaselineOutput")
        if not isinstance(labels, Tensor):
            raise TypeError("labels must be a torch.Tensor")
        if labels.ndim != 1 or labels.shape != output.logits.shape:
            raise ValueError("labels must have shape [B]")
        if labels.device != output.logits.device:
            raise ValueError("labels and output must use the same device")
        if labels.is_floating_point() and not torch.isfinite(labels).all().item():
            raise ValueError("labels must be finite")
        if not torch.all((labels == 0) | (labels == 1)).item():
            raise ValueError("labels must contain only 0 and 1")
        return F.binary_cross_entropy_with_logits(
            output.logits, labels.to(dtype=output.logits.dtype)
        )


def _directed_type_path_pairs(
    graph: GraphTensor, graph_id: int, max_hops: int
) -> set[Tuple[int, int]]:
    node_ids = torch.nonzero(graph.batch == graph_id, as_tuple=False).flatten().tolist()
    adjacency: Dict[int, list[int]] = {node_id: [] for node_id in node_ids}
    edge_ids = torch.nonzero(graph.edge_batch == graph_id, as_tuple=False).flatten()
    for edge_id in edge_ids.tolist():
        source = int(graph.edge_index[0, edge_id].item())
        target = int(graph.edge_index[1, edge_id].item())
        adjacency[source].append(target)
    node_types = graph.node_types.detach().cpu().tolist()
    pairs: set[Tuple[int, int]] = set()
    for start in node_ids:
        frontier = {start}
        visited = {start}
        for _ in range(max_hops):
            next_frontier = {
                target
                for source in frontier
                for target in adjacency.get(source, ())
                if target not in visited
            }
            for target in next_frontier:
                pairs.add((int(node_types[start]), int(node_types[target])))
            visited.update(next_frontier)
            frontier = next_frontier
            if not frontier:
                break
    return pairs


class PoirotBaseline(_BaselineBase):
    """Typed IOC/node, relation, and directed-path alignment heuristic."""

    method = "Poirot"

    def forward(self, query: GraphTensor, provenance: GraphTensor) -> BaselineOutput:
        _validate_pair(query, provenance, self.config)
        index = int(self.config.hyperparameters["ioc_feature_index"])
        cosine_scores, query_cosine, matrices = _typed_alignment(
            query.node_features, provenance.node_features, query, provenance
        )
        node_scores = cosine_scores.new_zeros(cosine_scores.shape)
        query_scores = query_cosine.new_zeros(query_cosine.shape)
        for query_ids, provenance_ids, similarities in matrices:
            compatible = query.node_types[query_ids].unsqueeze(
                1
            ) == provenance.node_types[provenance_ids].unsqueeze(0)
            ioc_similarity = torch.exp(
                -torch.abs(
                    query.node_features[query_ids, index].unsqueeze(1)
                    - provenance.node_features[provenance_ids, index].unsqueeze(0)
                )
            )
            combined = (0.6 * similarities + 0.4 * ioc_similarity) * compatible.to(
                similarities.dtype
            )
            valid_query = compatible.any(dim=1)
            valid_provenance = compatible.any(dim=0)
            if valid_query.any().item():
                query_scores[query_ids[valid_query]] = (
                    combined[valid_query].max(dim=1).values
                )
            if valid_provenance.any().item():
                node_scores[provenance_ids[valid_provenance]] = (
                    combined[:, valid_provenance].max(dim=0).values
                )

        relation_scores = _edge_alignment(
            query,
            provenance,
            query.edge_features,
            provenance.edge_features,
            node_scores,
        )
        max_hops = int(self.config.hyperparameters["path_hops"])
        path_scores = relation_scores.new_zeros(provenance.num_edges)
        provenance_source, provenance_target = provenance.edge_index
        for graph_id in range(query.num_graphs):
            query_pairs = _directed_type_path_pairs(query, graph_id, max_hops)
            edge_ids = torch.nonzero(
                provenance.edge_batch == graph_id, as_tuple=False
            ).flatten()
            values = [
                float(
                    (
                        int(provenance.node_types[provenance_source[edge_id]].item()),
                        int(provenance.node_types[provenance_target[edge_id]].item()),
                    )
                    in query_pairs
                )
                for edge_id in edge_ids
            ]
            path_scores[edge_ids] = path_scores.new_tensor(values)

        node_weight = float(self.config.hyperparameters["node_weight"])
        relation_weight = float(self.config.hyperparameters["relation_weight"])
        path_weight = float(self.config.hyperparameters["path_weight"])
        weight_sum = node_weight + relation_weight + path_weight
        endpoint_scores = (
            node_scores[provenance_source] + node_scores[provenance_target]
        ) / 2.0
        edge_scores = (
            node_weight * endpoint_scores
            + relation_weight * relation_scores
            + path_weight * path_scores
        ) / weight_sum
        node_coverage = _batch_mean(query_scores, query.batch, query.num_graphs)
        edge_coverage = _batch_mean(
            edge_scores, provenance.edge_batch, provenance.num_graphs
        )
        probabilities = (0.6 * node_coverage + 0.4 * edge_coverage).clamp(
            1e-6, 1 - 1e-6
        )
        logits = torch.logit(probabilities)
        return self._finish(
            logits=logits,
            node_scores=node_scores,
            edge_scores=edge_scores,
            input_payload={
                "query": _graph_payload(query),
                "provenance": _graph_payload(provenance),
            },
        )


class DeepHunterBaseline(_BaselineBase):
    """Attribute encoder, directed structural GNN, and graph-pair classifier."""

    method = "DeepHunter"

    def __init__(self, config: BaselineConfig) -> None:
        super().__init__(config)
        hidden_dim = int(config.hyperparameters["hidden_dim"])
        layers = int(config.hyperparameters["layers"])
        with self._seeded():
            torch.manual_seed(config.seed)
            self.encoder = _GraphEncoder(
                config.node_feature_dim,
                config.edge_feature_dim,
                hidden_dim,
                layers,
            )
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, query: GraphTensor, provenance: GraphTensor) -> BaselineOutput:
        _validate_pair(query, provenance, self.config)
        self._validate_model_tensor(query.node_features)
        query_nodes, query_edges, query_graph = self.encoder(query)
        provenance_nodes, provenance_edges, provenance_graph = self.encoder(provenance)
        pair_state = torch.cat(
            (
                query_graph,
                provenance_graph,
                torch.abs(query_graph - provenance_graph),
                query_graph * provenance_graph,
            ),
            dim=-1,
        )
        logits = self.classifier(pair_state).squeeze(-1)
        node_scores, _, _ = _typed_alignment(
            query_nodes, provenance_nodes, query, provenance
        )
        edge_scores = _edge_alignment(
            query, provenance, query_edges, provenance_edges, node_scores
        )
        return self._finish(
            logits=logits,
            node_scores=node_scores,
            edge_scores=edge_scores,
            input_payload={
                "query": _graph_payload(query),
                "provenance": _graph_payload(provenance),
            },
        )


def _connected_components(graph: GraphTensor, graph_id: int) -> Tuple[Tensor, ...]:
    nodes = torch.nonzero(graph.batch == graph_id, as_tuple=False).flatten().tolist()
    adjacency: Dict[int, set[int]] = {node: set() for node in nodes}
    edge_ids = torch.nonzero(graph.edge_batch == graph_id, as_tuple=False).flatten()
    for edge_id in edge_ids.tolist():
        source = int(graph.edge_index[0, edge_id].item())
        target = int(graph.edge_index[1, edge_id].item())
        adjacency[source].add(target)
        adjacency[target].add(source)
    remaining = set(nodes)
    components = []
    while remaining:
        start = min(remaining)
        frontier = [start]
        component = set()
        while frontier:
            node = frontier.pop()
            if node in component:
                continue
            component.add(node)
            frontier.extend(sorted(adjacency[node] - component, reverse=True))
        remaining -= component
        components.append(
            torch.tensor(sorted(component), device=graph.batch.device, dtype=torch.long)
        )
    return tuple(components)


def _highest_component_reconstruction(
    query_states: Tensor,
    provenance_states: Tensor,
    query: GraphTensor,
    provenance: GraphTensor,
    components_by_graph: Optional[Sequence[Sequence[Tensor]]] = None,
) -> Tuple[Tensor, Tensor, Tuple[Tensor, ...]]:
    node_scores = provenance_states.new_zeros(provenance.num_nodes)
    coverages = []
    selected_components = []
    for graph_id in range(query.num_graphs):
        query_ids = torch.nonzero(query.batch == graph_id, as_tuple=False).flatten()
        candidates = []
        components = (
            _connected_components(provenance, graph_id)
            if components_by_graph is None
            else tuple(components_by_graph[graph_id])
        )
        if not components:
            raise ValueError("ProvG partition must contain at least one component")
        for component in components:
            similarities = _cosine_unit(
                query_states[query_ids], provenance_states[component]
            )
            compatible = query.node_types[query_ids].unsqueeze(
                1
            ) == provenance.node_types[component].unsqueeze(0)
            similarities = similarities * compatible.to(similarities.dtype)
            valid_query = compatible.any(dim=1)
            query_coverage = similarities.new_zeros(query_ids.numel())
            if valid_query.any().item():
                query_coverage[valid_query] = (
                    similarities[valid_query].max(dim=1).values
                )
            candidates.append(
                (query_coverage.mean(), component, similarities, compatible)
            )
        coverage_values = torch.stack([candidate[0] for candidate in candidates])
        selected_index = int(torch.argmax(coverage_values).item())
        coverage, component, similarities, compatible = candidates[selected_index]
        valid_provenance = compatible.any(dim=0)
        component_scores = similarities.new_zeros(component.numel())
        if valid_provenance.any().item():
            component_scores[valid_provenance] = (
                similarities[:, valid_provenance].max(dim=0).values
            )
        node_scores[component] = component_scores
        coverages.append(coverage)
        selected_components.append(component)
    return node_scores, torch.stack(coverages), tuple(selected_components)


class ProvGSearcherBaseline(_BaselineBase):
    """GNN contrastive graph search with highest-component reconstruction."""

    method = "ProvG-Searcher"

    def __init__(self, config: BaselineConfig) -> None:
        super().__init__(config)
        hidden_dim = int(config.hyperparameters["hidden_dim"])
        layers = int(config.hyperparameters["layers"])
        with self._seeded():
            torch.manual_seed(config.seed)
            self.encoder = _GraphEncoder(
                config.node_feature_dim,
                config.edge_feature_dim,
                hidden_dim,
                layers,
            )
            self.projection = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )

    def partition_phase(
        self, provenance: GraphTensor
    ) -> Tuple[Tuple[Tensor, ...], ...]:
        """Measure the paper baseline's connected-component partition."""

        _validate_graph(provenance, self.config, "provenance")
        return tuple(
            _connected_components(provenance, graph_id)
            for graph_id in range(provenance.num_graphs)
        )

    def search_phase(
        self, query: GraphTensor, provenance: GraphTensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Encode and contrastively match one bounded graph-pair batch."""

        _validate_pair(query, provenance, self.config)
        self._validate_model_tensor(query.node_features)
        query_nodes, query_edges, query_graph = self.encoder(query)
        provenance_nodes, provenance_edges, provenance_graph = self.encoder(provenance)
        query_projection = self.projection(query_graph)
        provenance_projection = self.projection(provenance_graph)
        temperature = float(self.config.hyperparameters["temperature"])
        contrastive_logits = (
            F.cosine_similarity(query_projection, provenance_projection, dim=-1)
            / temperature
        )
        return (
            query_nodes,
            query_edges,
            provenance_nodes,
            provenance_edges,
            contrastive_logits,
        )

    def reconstruction_phase(
        self,
        query: GraphTensor,
        provenance: GraphTensor,
        components_by_graph: Sequence[Sequence[Tensor]],
        search_state: Tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
    ) -> BaselineOutput:
        """Reconstruct the highest-scoring component from measured search state."""

        if not isinstance(search_state, tuple) or len(search_state) != 5:
            raise TypeError("ProvG search state must contain five tensors")
        (
            query_nodes,
            query_edges,
            provenance_nodes,
            provenance_edges,
            contrastive_logits,
        ) = search_state
        if not all(isinstance(value, Tensor) for value in search_state):
            raise TypeError("ProvG search state values must be tensors")
        node_scores, component_coverage, selected_components = (
            _highest_component_reconstruction(
                query_nodes,
                provenance_nodes,
                query,
                provenance,
                components_by_graph,
            )
        )
        edge_scores = _edge_alignment(
            query, provenance, query_edges, provenance_edges, node_scores
        )
        selected_mask = torch.zeros(
            provenance.num_nodes,
            dtype=torch.bool,
            device=provenance.node_features.device,
        )
        for component in selected_components:
            selected_mask[component] = True
        source, target = provenance.edge_index
        edge_scores = edge_scores * (
            selected_mask[source] & selected_mask[target]
        ).to(edge_scores.dtype)
        logits = contrastive_logits + float(
            self.config.hyperparameters["coverage_weight"]
        ) * (component_coverage - 0.5)
        return self._finish(
            logits=logits,
            node_scores=node_scores,
            edge_scores=edge_scores,
            input_payload={
                "query": _graph_payload(query),
                "provenance": _graph_payload(provenance),
            },
        )

    def forward_staged(
        self,
        query: GraphTensor,
        provenance: GraphTensor,
        measure: Callable[[str], ContextManager[None]],
    ) -> BaselineOutput:
        """Execute the three native ProvG phases under caller-owned monitors."""

        if not callable(measure):
            raise TypeError("measure must be a stage context factory")
        _validate_pair(query, provenance, self.config)
        self._validate_model_tensor(query.node_features)
        with measure("partition"):
            components_by_graph = self.partition_phase(provenance)
        with measure("search"):
            search_state = self.search_phase(query, provenance)
        with measure("reconstruction"):
            return self.reconstruction_phase(
                query,
                provenance,
                components_by_graph,
                search_state,
            )

    def forward(self, query: GraphTensor, provenance: GraphTensor) -> BaselineOutput:
        return self.forward_staged(query, provenance, lambda _name: nullcontext())


def _soft_injective_matrix(
    query_states: Tensor,
    provenance_states: Tensor,
    query_types: Tensor,
    provenance_types: Tensor,
    temperature: float,
    iterations: int,
) -> Tensor:
    similarities = F.cosine_similarity(
        query_states.unsqueeze(1), provenance_states.unsqueeze(0), dim=-1
    )
    compatible = query_types.unsqueeze(1) == provenance_types.unsqueeze(0)
    logits = similarities / temperature
    finite_floor = torch.finfo(logits.dtype).min
    weights = torch.exp(logits.masked_fill(~compatible, finite_floor)) * compatible.to(
        logits.dtype
    )
    for _ in range(iterations):
        row_sum = weights.sum(dim=1, keepdim=True)
        weights = torch.where(row_sum > 0, weights / row_sum.clamp_min(1e-8), weights)
        column_sum = weights.sum(dim=0, keepdim=True)
        weights = weights / column_sum.clamp_min(1.0)
    return weights


class _IsoInteractionRound(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.local = _DirectedMessageLayer(hidden_dim)
        self.cross_update = nn.GRUCell(hidden_dim * 2, hidden_dim)

    def forward(
        self,
        query_states: Tensor,
        provenance_states: Tensor,
        query_edges: Tensor,
        provenance_edges: Tensor,
        query: GraphTensor,
        provenance: GraphTensor,
        temperature: float,
        sinkhorn_iterations: int,
    ) -> Tuple[Tensor, Tensor]:
        query_local = self.local(query_states, query_edges, query.edge_index)
        provenance_local = self.local(
            provenance_states, provenance_edges, provenance.edge_index
        )
        query_cross = query_local.new_zeros(query_local.shape)
        provenance_cross = provenance_local.new_zeros(provenance_local.shape)
        for graph_id in range(query.num_graphs):
            query_ids = torch.nonzero(query.batch == graph_id, as_tuple=False).flatten()
            provenance_ids = torch.nonzero(
                provenance.batch == graph_id, as_tuple=False
            ).flatten()
            alignment = _soft_injective_matrix(
                query_local[query_ids],
                provenance_local[provenance_ids],
                query.node_types[query_ids],
                provenance.node_types[provenance_ids],
                temperature,
                sinkhorn_iterations,
            )
            query_cross[query_ids] = alignment @ provenance_local[provenance_ids]
            provenance_cross[provenance_ids] = (
                alignment.transpose(0, 1) @ query_local[query_ids]
            )
        return (
            self.cross_update(
                torch.cat((query_local, query_cross), dim=-1), query_local
            ),
            self.cross_update(
                torch.cat((provenance_local, provenance_cross), dim=-1),
                provenance_local,
            ),
        )


class IsoNetPlusPlusBaseline(_BaselineBase):
    """Multi-round type-aligned injective matching with early interaction."""

    method = "IsoNet++"

    def __init__(self, config: BaselineConfig) -> None:
        super().__init__(config)
        hidden_dim = int(config.hyperparameters["hidden_dim"])
        rounds = int(config.hyperparameters["alignment_rounds"])
        with self._seeded():
            torch.manual_seed(config.seed)
            self.node_encoder = nn.Sequential(
                nn.Linear(config.node_feature_dim, hidden_dim), nn.ReLU()
            )
            self.edge_encoder = nn.Sequential(
                nn.Linear(config.edge_feature_dim, hidden_dim), nn.ReLU()
            )
            self.rounds = nn.ModuleList(
                [_IsoInteractionRound(hidden_dim) for _ in range(rounds)]
            )
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim * 4 + 1, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

    def forward(self, query: GraphTensor, provenance: GraphTensor) -> BaselineOutput:
        _validate_pair(query, provenance, self.config)
        self._validate_model_tensor(query.node_features)
        query_states = self.node_encoder(query.node_features)
        provenance_states = self.node_encoder(provenance.node_features)
        query_edges = self.edge_encoder(query.edge_features)
        provenance_edges = self.edge_encoder(provenance.edge_features)
        temperature = float(self.config.hyperparameters["temperature"])
        iterations = int(self.config.hyperparameters["sinkhorn_iterations"])
        for layer in self.rounds:
            query_states, provenance_states = layer(
                query_states,
                provenance_states,
                query_edges,
                provenance_edges,
                query,
                provenance,
                temperature,
                iterations,
            )
        node_scores = provenance_states.new_zeros(provenance.num_nodes)
        query_scores = query_states.new_zeros(query.num_nodes)
        for graph_id in range(query.num_graphs):
            query_ids = torch.nonzero(query.batch == graph_id, as_tuple=False).flatten()
            provenance_ids = torch.nonzero(
                provenance.batch == graph_id, as_tuple=False
            ).flatten()
            alignment = _soft_injective_matrix(
                query_states[query_ids],
                provenance_states[provenance_ids],
                query.node_types[query_ids],
                provenance.node_types[provenance_ids],
                temperature,
                iterations,
            )
            node_scores[provenance_ids] = alignment.max(dim=0).values
            query_scores[query_ids] = alignment.max(dim=1).values
        edge_scores = _edge_alignment(
            query, provenance, query_edges, provenance_edges, node_scores
        )
        query_graph = mean_pool(query_states, query.batch, query.num_graphs)
        provenance_graph = mean_pool(
            provenance_states, provenance.batch, provenance.num_graphs
        )
        coverage = _batch_mean(query_scores, query.batch, query.num_graphs).unsqueeze(
            -1
        )
        pair_state = torch.cat(
            (
                query_graph,
                provenance_graph,
                torch.abs(query_graph - provenance_graph),
                query_graph * provenance_graph,
                coverage,
            ),
            dim=-1,
        )
        logits = self.classifier(pair_state).squeeze(-1)
        return self._finish(
            logits=logits,
            node_scores=node_scores,
            edge_scores=edge_scores,
            input_payload={
                "query": _graph_payload(query),
                "provenance": _graph_payload(provenance),
            },
        )


class APTCGLPBaseline(_BaselineBase):
    """Explicit report/provenance contrastive graph-language scorer."""

    method = "APT-CGLP"

    def __init__(self, config: BaselineConfig) -> None:
        super().__init__(config)
        hidden_dim = int(config.hyperparameters["hidden_dim"])
        layers = int(config.hyperparameters["layers"])
        report_dim = int(config.hyperparameters["report_embedding_dim"])
        with self._seeded():
            torch.manual_seed(config.seed)
            self.encoder = _GraphEncoder(
                config.node_feature_dim,
                config.edge_feature_dim,
                hidden_dim,
                layers,
            )
            self.report_encoder = nn.Sequential(
                nn.Linear(report_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.graph_projection = nn.Linear(hidden_dim, hidden_dim)
            self.edge_gate = nn.Linear(hidden_dim, 1)

    @property
    def report_embedding_dim(self) -> int:
        return int(self.config.hyperparameters["report_embedding_dim"])

    def forward(
        self, provenance: GraphTensor, report_embeddings: Tensor
    ) -> BaselineOutput:
        _validate_graph(provenance, self.config, "provenance")
        self._validate_model_tensor(provenance.node_features)
        if not isinstance(report_embeddings, Tensor):
            raise TypeError("report_embeddings must be a torch.Tensor")
        if report_embeddings.ndim != 2 or tuple(report_embeddings.shape) != (
            provenance.num_graphs,
            self.report_embedding_dim,
        ):
            raise ValueError(
                "report_embeddings must have shape [num_graphs, report_embedding_dim]"
            )
        if not report_embeddings.is_floating_point():
            raise TypeError("report_embeddings must use a floating dtype")
        if report_embeddings.device != provenance.node_features.device:
            raise ValueError("report_embeddings and provenance must share a device")
        if report_embeddings.dtype != provenance.node_features.dtype:
            raise TypeError("report_embeddings and provenance must share a dtype")
        if not torch.isfinite(report_embeddings).all().item():
            raise ValueError("report_embeddings must be finite")

        node_states, edge_states, graph_states = self.encoder(provenance)
        report_states = self.report_encoder(report_embeddings)
        graph_states = self.graph_projection(graph_states)
        temperature = float(self.config.hyperparameters["temperature"])
        logits = F.cosine_similarity(graph_states, report_states, dim=-1) / temperature
        node_report = report_states[provenance.batch]
        node_scores = (
            F.cosine_similarity(node_states, node_report, dim=-1) + 1.0
        ) / 2.0
        source, target = provenance.edge_index
        endpoint_scores = (node_scores[source] + node_scores[target]) / 2.0
        relation_gate = torch.sigmoid(self.edge_gate(edge_states).squeeze(-1))
        edge_scores = endpoint_scores * relation_gate
        return self._finish(
            logits=logits,
            node_scores=node_scores,
            edge_scores=edge_scores,
            input_payload={
                "provenance": _graph_payload(provenance),
                "report_embeddings": _tensor_payload(report_embeddings),
            },
        )


def build_baseline(config: BaselineConfig) -> _BaselineBase:
    if not isinstance(config, BaselineConfig):
        raise TypeError("config must be a BaselineConfig")
    builders = {
        "Poirot": PoirotBaseline,
        "DeepHunter": DeepHunterBaseline,
        "ProvG-Searcher": ProvGSearcherBaseline,
        "IsoNet++": IsoNetPlusPlusBaseline,
        "APT-CGLP": APTCGLPBaseline,
    }
    return builders[config.method](config)


Poirot = PoirotBaseline
DeepHunter = DeepHunterBaseline
ProvGSearcher = ProvGSearcherBaseline
IsoNetPlusPlus = IsoNetPlusPlusBaseline
APTCGLP = APTCGLPBaseline


__all__ = [
    "APTCGLP",
    "APTCGLPBaseline",
    "BaselineConfig",
    "BaselineManifest",
    "BaselineOutput",
    "DeepHunter",
    "DeepHunterBaseline",
    "IsoNetPlusPlus",
    "IsoNetPlusPlusBaseline",
    "Poirot",
    "PoirotBaseline",
    "ProvGSearcher",
    "ProvGSearcherBaseline",
    "build_baseline",
    "load_baseline_config",
]
