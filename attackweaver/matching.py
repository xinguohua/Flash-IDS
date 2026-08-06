"""Paper-aligned coarse graph matching for AttackWeaver.

This module is deliberately self contained and uses only native PyTorch.  It
implements the matching path described by the active TDSC manuscript:

* a five-layer, type-aligned cross-graph GMN;
* a query-conditioned provenance-edge selector;
* a differentiable Gumbel-Sigmoid mask while training and deterministic soft
  edge probabilities at inference time;
* a second, evidence-weighted encoding pass; and
* binary matching supervision plus the normalized Hoyer effective-support
  regularizer.

The matcher consumes already-vectorized query and provenance graphs.  Dataset
parsing and the construction of report-derived query graphs intentionally live
outside this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import MatchingConfig


@dataclass(frozen=True)
class GraphTensor:
    """A validated batch of homogeneous graph tensors.

    ``batch`` assigns every node to a graph in ``[0, num_graphs)``.  Every edge
    must stay within one graph.  Query and provenance batches supplied to the
    matcher must contain the same number of graphs; graph ``i`` in one batch is
    paired with graph ``i`` in the other.
    """

    node_features: Tensor
    edge_index: Tensor
    edge_features: Tensor
    node_types: Tensor
    batch: Tensor

    def __post_init__(self) -> None:
        self.validate()

    @property
    def num_nodes(self) -> int:
        return int(self.node_features.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    @property
    def num_graphs(self) -> int:
        # Validation guarantees at least one node and contiguous graph IDs.
        return int(self.batch.max().item()) + 1

    @property
    def node_feature_dim(self) -> int:
        return int(self.node_features.shape[1])

    @property
    def edge_feature_dim(self) -> int:
        return int(self.edge_features.shape[1])

    @property
    def edge_batch(self) -> Tensor:
        """Return the graph ID of each edge."""

        return self.batch[self.edge_index[0]]

    def validate(self) -> None:
        """Validate shapes, dtypes, devices, graph IDs, and edge locality."""

        fields = {
            "node_features": self.node_features,
            "edge_index": self.edge_index,
            "edge_features": self.edge_features,
            "node_types": self.node_types,
            "batch": self.batch,
        }
        for name, value in fields.items():
            if not isinstance(value, Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")

        if self.node_features.ndim != 2 or self.node_features.shape[0] == 0:
            raise ValueError("node_features must have shape [N, F] with N > 0")
        if self.node_features.shape[1] == 0:
            raise ValueError("node_features must contain at least one feature")
        if not self.node_features.is_floating_point():
            raise TypeError("node_features must use a floating dtype")

        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, E]")
        if self.edge_index.dtype != torch.long:
            raise TypeError("edge_index must have dtype torch.long")

        if self.edge_features.ndim != 2:
            raise ValueError("edge_features must have shape [E, R]")
        if self.edge_features.shape[0] != self.edge_index.shape[1]:
            raise ValueError("edge_features and edge_index must describe the same E edges")
        if self.edge_features.shape[1] == 0:
            raise ValueError("edge_features must contain at least one feature")
        if not self.edge_features.is_floating_point():
            raise TypeError("edge_features must use a floating dtype")
        if self.edge_features.dtype != self.node_features.dtype:
            raise TypeError("node_features and edge_features must use the same dtype")

        num_nodes = self.node_features.shape[0]
        if self.node_types.ndim != 1 or self.node_types.shape[0] != num_nodes:
            raise ValueError("node_types must have shape [N]")
        if self.node_types.dtype != torch.long:
            raise TypeError("node_types must have dtype torch.long")
        if torch.any(self.node_types < 0).item():
            raise ValueError("node_types must be non-negative integer IDs")

        if self.batch.ndim != 1 or self.batch.shape[0] != num_nodes:
            raise ValueError("batch must have shape [N]")
        if self.batch.dtype != torch.long:
            raise TypeError("batch must have dtype torch.long")
        if torch.any(self.batch < 0).item():
            raise ValueError("batch graph IDs must be non-negative")
        unique_graphs = torch.unique(self.batch)
        expected_graphs = torch.arange(
            unique_graphs.numel(), device=self.batch.device, dtype=torch.long
        )
        if not torch.equal(unique_graphs, expected_graphs):
            raise ValueError("batch graph IDs must be contiguous and start at zero")

        devices = {value.device for value in fields.values()}
        if len(devices) != 1:
            raise ValueError("all GraphTensor fields must be on the same device")
        if not torch.isfinite(self.node_features).all().item():
            raise ValueError("node_features must be finite")
        if not torch.isfinite(self.edge_features).all().item():
            raise ValueError("edge_features must be finite")

        if self.edge_index.shape[1] > 0:
            if torch.any(self.edge_index < 0).item():
                raise ValueError("edge_index cannot contain negative node IDs")
            if torch.any(self.edge_index >= num_nodes).item():
                raise ValueError("edge_index references a node outside [0, N)")
            source_batch = self.batch[self.edge_index[0]]
            target_batch = self.batch[self.edge_index[1]]
            if not torch.equal(source_batch, target_batch):
                raise ValueError("edges cannot connect nodes from different batched graphs")

    def to(self, device: Union[torch.device, str]) -> "GraphTensor":
        """Move every graph field to ``device`` while retaining integer dtypes."""

        return GraphTensor(
            node_features=self.node_features.to(device),
            edge_index=self.edge_index.to(device),
            edge_features=self.edge_features.to(device),
            node_types=self.node_types.to(device),
            batch=self.batch.to(device),
        )


@dataclass(frozen=True)
class EncodedGraphPair:
    query_nodes: Tensor
    provenance_nodes: Tensor
    query_edges: Tensor
    provenance_edges: Tensor


@dataclass(frozen=True)
class MatchingOutput:
    """Outputs needed for matching decisions and downstream reasoning."""

    logits: Tensor
    probabilities: Tensor
    matched: Tensor
    edge_logits: Tensor
    edge_probabilities: Tensor
    evidence_weights: Tensor
    node_anchor_scores: Tensor
    query_node_states: Tensor
    provenance_node_states: Tensor


@dataclass(frozen=True)
class MatchingLoss:
    total: Tensor
    binary_cross_entropy: Tensor
    selection: Tensor


def type_aligned_cross_graph_messages(
    query_states: Tensor,
    provenance_states: Tensor,
    query_types: Tensor,
    provenance_types: Tensor,
    query_batch: Tensor,
    provenance_batch: Tensor,
    num_graphs: int,
    eps: float = 1e-8,
) -> Tuple[Tensor, Tensor]:
    """Compute same-type, row-wise-cosine cross-graph discrepancy messages.

    For a node with compatible counterparts, this returns its state minus the
    attention-weighted counterpart state.  A node with no same-type counterpart
    receives an all-zero cross-graph message rather than a NaN-producing softmax
    over an empty candidate set.
    """

    if query_states.ndim != 2 or provenance_states.ndim != 2:
        raise ValueError("query_states and provenance_states must have shape [N, D]")
    if query_states.shape[1] != provenance_states.shape[1]:
        raise ValueError("query and provenance state dimensions must match")

    query_messages = torch.zeros_like(query_states)
    provenance_messages = torch.zeros_like(provenance_states)

    for graph_id in range(num_graphs):
        query_ids = torch.nonzero(query_batch == graph_id, as_tuple=False).flatten()
        provenance_ids = torch.nonzero(
            provenance_batch == graph_id, as_tuple=False
        ).flatten()
        if query_ids.numel() == 0 or provenance_ids.numel() == 0:
            continue

        query_group = query_states[query_ids]
        provenance_group = provenance_states[provenance_ids]
        query_unit = F.normalize(query_group, p=2, dim=-1, eps=eps)
        provenance_unit = F.normalize(provenance_group, p=2, dim=-1, eps=eps)
        similarities = query_unit @ provenance_unit.transpose(0, 1)

        compatible = (
            query_types[query_ids].unsqueeze(1)
            == provenance_types[provenance_ids].unsqueeze(0)
        )

        valid_query = compatible.any(dim=1)
        if valid_query.any().item():
            query_logits = similarities[valid_query].masked_fill(
                ~compatible[valid_query], -torch.inf
            )
            query_attention = torch.softmax(query_logits, dim=1)
            attended_provenance = query_attention @ provenance_group
            query_messages[query_ids[valid_query]] = (
                query_group[valid_query] - attended_provenance
            )

        valid_provenance = compatible.any(dim=0)
        if valid_provenance.any().item():
            provenance_logits = similarities[:, valid_provenance].transpose(0, 1)
            provenance_compatible = compatible[:, valid_provenance].transpose(0, 1)
            provenance_logits = provenance_logits.masked_fill(
                ~provenance_compatible, -torch.inf
            )
            provenance_attention = torch.softmax(provenance_logits, dim=1)
            attended_query = provenance_attention @ query_group
            provenance_messages[provenance_ids[valid_provenance]] = (
                provenance_group[valid_provenance] - attended_query
            )

    return query_messages, provenance_messages


class _TypeAlignedMatchingLayer(nn.Module):
    """One intra-graph plus type-aligned cross-graph GRU propagation step."""

    def __init__(self, node_state_dim: int, edge_state_dim: int) -> None:
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(node_state_dim + edge_state_dim, node_state_dim * 2),
            nn.ReLU(),
            nn.Linear(node_state_dim * 2, node_state_dim),
        )
        self.update = nn.GRUCell(node_state_dim * 2, node_state_dim)

    def _aggregate_intra(
        self,
        node_states: Tensor,
        edge_index: Tensor,
        edge_states: Tensor,
        edge_weights: Tensor,
    ) -> Tensor:
        aggregated = node_states.new_zeros(node_states.shape)
        if edge_index.shape[1] == 0:
            return aggregated

        source, target = edge_index
        forward = self.message_mlp(torch.cat((node_states[source], edge_states), dim=-1))
        weights = edge_weights.unsqueeze(-1)
        # Provenance triples encode causal source-to-target direction. The
        # active manuscript defines each intra-graph message from source
        # neighbor v_j to target v_i through e_ji, so no synthetic reverse
        # relation is introduced here.
        aggregated.index_add_(0, target, forward * weights)
        return aggregated

    def forward(
        self,
        query_states: Tensor,
        provenance_states: Tensor,
        query: GraphTensor,
        provenance: GraphTensor,
        query_edge_states: Tensor,
        provenance_edge_states: Tensor,
        provenance_edge_weights: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        query_weights = query_states.new_ones(query.num_edges)
        query_intra = self._aggregate_intra(
            query_states, query.edge_index, query_edge_states, query_weights
        )
        provenance_intra = self._aggregate_intra(
            provenance_states,
            provenance.edge_index,
            provenance_edge_states,
            provenance_edge_weights,
        )
        query_cross, provenance_cross = type_aligned_cross_graph_messages(
            query_states,
            provenance_states,
            query.node_types,
            provenance.node_types,
            query.batch,
            provenance.batch,
            query.num_graphs,
        )
        query_next = self.update(
            torch.cat((query_intra, query_cross), dim=-1), query_states
        )
        provenance_next = self.update(
            torch.cat((provenance_intra, provenance_cross), dim=-1),
            provenance_states,
        )
        return query_next, provenance_next


class TypeAlignedCrossGraphEncoder(nn.Module):
    """Shared five-layer graph encoder used before and after evidence selection."""

    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        config: MatchingConfig,
    ) -> None:
        super().__init__()
        self.config = config
        self.node_encoder = nn.Linear(node_feature_dim, config.node_state_dim)
        self.edge_encoder = nn.Linear(edge_feature_dim, config.edge_state_dim)
        self.layers = nn.ModuleList(
            [
                _TypeAlignedMatchingLayer(
                    config.node_state_dim, config.edge_state_dim
                )
                for _ in range(config.layers)
            ]
        )

    def forward(
        self,
        query: GraphTensor,
        provenance: GraphTensor,
        provenance_edge_weights: Optional[Tensor] = None,
    ) -> EncodedGraphPair:
        query_nodes = self.node_encoder(query.node_features)
        provenance_nodes = self.node_encoder(provenance.node_features)
        query_edges = self.edge_encoder(query.edge_features)
        provenance_edges = self.edge_encoder(provenance.edge_features)

        if provenance_edge_weights is None:
            provenance_edge_weights = provenance_nodes.new_ones(provenance.num_edges)
        if provenance_edge_weights.ndim != 1 or provenance_edge_weights.shape[0] != provenance.num_edges:
            raise ValueError("provenance_edge_weights must have shape [E_p]")
        if provenance_edge_weights.device != provenance_nodes.device:
            raise ValueError("provenance_edge_weights must be on the graph device")
        if not provenance_edge_weights.is_floating_point():
            raise TypeError("provenance_edge_weights must use a floating dtype")
        if not torch.isfinite(provenance_edge_weights).all().item():
            raise ValueError("provenance_edge_weights must be finite")

        for layer in self.layers:
            query_nodes, provenance_nodes = layer(
                query_nodes,
                provenance_nodes,
                query,
                provenance,
                query_edges,
                provenance_edges,
                provenance_edge_weights,
            )
        return EncodedGraphPair(
            query_nodes=query_nodes,
            provenance_nodes=provenance_nodes,
            query_edges=query_edges,
            provenance_edges=provenance_edges,
        )


class CandidateEdgeSelector(nn.Module):
    """Score provenance edges from endpoint states and relation embeddings."""

    def __init__(self, node_state_dim: int, edge_state_dim: int) -> None:
        super().__init__()
        hidden_dim = node_state_dim * 2
        self.mlp = nn.Sequential(
            nn.Linear(node_state_dim * 2 + edge_state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self, node_states: Tensor, edge_states: Tensor, edge_index: Tensor
    ) -> Tensor:
        if edge_index.shape[1] == 0:
            return node_states.new_empty((0,))
        source, target = edge_index
        selector_input = torch.cat(
            (node_states[source], edge_states, node_states[target]), dim=-1
        )
        return self.mlp(selector_input).squeeze(-1)


def relaxed_bernoulli_gumbel_sigmoid(logits: Tensor, temperature: float) -> Tensor:
    """Draw a differentiable two-class Gumbel-Softmax Bernoulli sample."""

    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating dtype")
    two_class_logits = torch.stack((torch.zeros_like(logits), logits), dim=-1)
    finfo = torch.finfo(logits.dtype)
    uniform = torch.rand_like(two_class_logits).clamp(min=finfo.eps, max=1 - finfo.eps)
    gumbel = -torch.log(-torch.log(uniform))
    relaxed = torch.softmax((two_class_logits + gumbel) / temperature, dim=-1)
    return relaxed[..., 1]


def mean_pool(node_states: Tensor, batch: Tensor, num_graphs: int) -> Tensor:
    """Mean-pool node states independently for each graph."""

    pooled = node_states.new_zeros((num_graphs, node_states.shape[1]))
    pooled.index_add_(0, batch, node_states)
    counts = torch.bincount(batch, minlength=num_graphs).to(node_states.dtype)
    return pooled / counts.clamp_min(1).unsqueeze(-1)


def incident_edge_mean(
    edge_scores: Tensor, edge_index: Tensor, num_nodes: int
) -> Tensor:
    """Average the scores of edges incident to each provenance node."""

    if edge_scores.ndim != 1 or edge_scores.shape[0] != edge_index.shape[1]:
        raise ValueError("edge_scores must have shape [E]")
    totals = edge_scores.new_zeros(num_nodes)
    counts = edge_scores.new_zeros(num_nodes)
    if edge_index.shape[1] == 0:
        return totals
    source, target = edge_index
    totals.index_add_(0, source, edge_scores)
    totals.index_add_(0, target, edge_scores)
    ones = torch.ones_like(edge_scores)
    counts.index_add_(0, source, ones)
    counts.index_add_(0, target, ones)
    return torch.where(counts > 0, totals / counts.clamp_min(1), totals)


def hoyer_effective_support(
    edge_probabilities: Tensor,
    edge_batch: Tensor,
    num_graphs: int,
    eps: float = 1e-8,
) -> Tensor:
    r"""Return the mean normalized Hoyer effective support across graphs.

    For graph :math:`g` this is

    .. math::

       \frac{1}{|E_g|}\frac{(\sum_e p_e)^2}{\sum_e p_e^2 + \epsilon}.
    """

    if edge_probabilities.ndim != 1:
        raise ValueError("edge_probabilities must have shape [E]")
    if edge_batch.ndim != 1 or edge_batch.shape != edge_probabilities.shape:
        raise ValueError("edge_batch must have the same shape as edge_probabilities")
    if edge_batch.dtype != torch.long:
        raise TypeError("edge_batch must have dtype torch.long")
    if num_graphs <= 0:
        raise ValueError("num_graphs must be positive")
    if eps <= 0:
        raise ValueError("eps must be positive")
    if not torch.isfinite(edge_probabilities).all().item():
        raise ValueError("edge_probabilities must be finite")

    counts = torch.bincount(edge_batch, minlength=num_graphs)
    if counts.shape[0] != num_graphs or torch.any(counts == 0).item():
        raise ValueError("every provenance graph must contain at least one edge")
    sums = edge_probabilities.new_zeros(num_graphs)
    squared_sums = edge_probabilities.new_zeros(num_graphs)
    sums.index_add_(0, edge_batch, edge_probabilities)
    squared_sums.index_add_(0, edge_batch, edge_probabilities.square())
    normalized_support = sums.square() / (squared_sums + eps)
    normalized_support = normalized_support / counts.to(edge_probabilities.dtype)
    return normalized_support.mean()


class AttackWeaverMatcher(nn.Module):
    """Two-pass, evidence-weighted graph matcher described in the manuscript."""

    def __init__(
        self,
        node_feature_dim: int,
        edge_feature_dim: int,
        config: MatchingConfig,
    ) -> None:
        super().__init__()
        if node_feature_dim <= 0 or edge_feature_dim <= 0:
            raise ValueError("input feature dimensions must be positive")
        self.node_feature_dim = node_feature_dim
        self.edge_feature_dim = edge_feature_dim
        self.config = config
        self.encoder = TypeAlignedCrossGraphEncoder(
            node_feature_dim, edge_feature_dim, config
        )
        self.selector = CandidateEdgeSelector(
            config.node_state_dim, config.edge_state_dim
        )
        self.matching_head = nn.Sequential(
            nn.Linear(config.node_state_dim * 2, config.node_state_dim * 2),
            nn.ReLU(),
            nn.Linear(config.node_state_dim * 2, 1),
        )

    def _validate_pair(self, query: GraphTensor, provenance: GraphTensor) -> None:
        # Revalidate here because tensors remain mutable after dataclass creation.
        query.validate()
        provenance.validate()
        if query.num_graphs != provenance.num_graphs:
            raise ValueError("query and provenance batches must have equal graph counts")
        if query.node_feature_dim != self.node_feature_dim:
            raise ValueError(
                f"query node feature dimension must be {self.node_feature_dim}"
            )
        if provenance.node_feature_dim != self.node_feature_dim:
            raise ValueError(
                f"provenance node feature dimension must be {self.node_feature_dim}"
            )
        if query.edge_feature_dim != self.edge_feature_dim:
            raise ValueError(
                f"query edge feature dimension must be {self.edge_feature_dim}"
            )
        if provenance.edge_feature_dim != self.edge_feature_dim:
            raise ValueError(
                f"provenance edge feature dimension must be {self.edge_feature_dim}"
            )
        if query.node_features.device != provenance.node_features.device:
            raise ValueError("query and provenance graphs must be on the same device")
        if query.node_features.dtype != provenance.node_features.dtype:
            raise TypeError("query and provenance features must use the same dtype")

    def forward(self, query: GraphTensor, provenance: GraphTensor) -> MatchingOutput:
        self._validate_pair(query, provenance)
        if provenance.num_edges == 0:
            raise ValueError("the evidence selector requires provenance edges")

        # Pass one creates query-aware endpoint representations for the selector.
        initial = self.encoder(query, provenance)
        edge_logits = self.selector(
            initial.provenance_nodes,
            initial.provenance_edges,
            provenance.edge_index,
        )
        edge_probabilities = torch.sigmoid(edge_logits)

        if self.training:
            temperature = self.config.require_training_temperature()
            evidence_weights = relaxed_bernoulli_gumbel_sigmoid(
                edge_logits, temperature
            )
        else:
            # No sampling and no edge-selection threshold at inference.
            evidence_weights = edge_probabilities

        # Pass two restarts from input features and weights provenance messages.
        evidence_encoded = self.encoder(query, provenance, evidence_weights)
        query_graphs = mean_pool(
            evidence_encoded.query_nodes, query.batch, query.num_graphs
        )
        provenance_graphs = mean_pool(
            evidence_encoded.provenance_nodes,
            provenance.batch,
            provenance.num_graphs,
        )
        logits = self.matching_head(
            torch.cat((query_graphs, provenance_graphs), dim=-1)
        ).squeeze(-1)
        probabilities = torch.sigmoid(logits)
        matched = probabilities >= self.config.match_threshold
        node_anchor_scores = incident_edge_mean(
            edge_probabilities, provenance.edge_index, provenance.num_nodes
        )
        return MatchingOutput(
            logits=logits,
            probabilities=probabilities,
            matched=matched,
            edge_logits=edge_logits,
            edge_probabilities=edge_probabilities,
            evidence_weights=evidence_weights,
            node_anchor_scores=node_anchor_scores,
            query_node_states=evidence_encoded.query_nodes,
            provenance_node_states=evidence_encoded.provenance_nodes,
        )

    def compute_loss(
        self,
        output: MatchingOutput,
        labels: Tensor,
        provenance: GraphTensor,
    ) -> MatchingLoss:
        """Compute BCE plus ``selection_weight`` times Hoyer support."""

        if not isinstance(labels, Tensor):
            raise TypeError("labels must be a torch.Tensor")
        if labels.ndim != 1 or labels.shape != output.logits.shape:
            raise ValueError("labels must have shape [num_graph_pairs]")
        labels = labels.to(device=output.logits.device, dtype=output.logits.dtype)
        if not torch.all((labels == 0) | (labels == 1)).item():
            raise ValueError("labels must contain only binary values 0 and 1")
        binary_cross_entropy = F.binary_cross_entropy_with_logits(
            output.logits, labels
        )
        selection = hoyer_effective_support(
            output.edge_probabilities,
            provenance.edge_batch,
            provenance.num_graphs,
            eps=self.config.eps,
        )
        total = binary_cross_entropy + self.config.selection_weight * selection
        return MatchingLoss(
            total=total,
            binary_cross_entropy=binary_cross_entropy,
            selection=selection,
        )


__all__ = [
    "AttackWeaverMatcher",
    "CandidateEdgeSelector",
    "EncodedGraphPair",
    "GraphTensor",
    "MatchingLoss",
    "MatchingOutput",
    "TypeAlignedCrossGraphEncoder",
    "hoyer_effective_support",
    "incident_edge_mean",
    "mean_pool",
    "relaxed_bernoulli_gumbel_sigmoid",
    "type_aligned_cross_graph_messages",
]
