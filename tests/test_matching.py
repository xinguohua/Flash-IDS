from __future__ import annotations

import math
from typing import Optional

import pytest
import torch
from torch.nn import functional as F

from attackweaver.config import MatchingConfig
from attackweaver.matching import (
    AttackWeaverMatcher,
    GraphTensor,
    _TypeAlignedMatchingLayer,
    hoyer_effective_support,
    incident_edge_mean,
    mean_pool,
    relaxed_bernoulli_gumbel_sigmoid,
    type_aligned_cross_graph_messages,
)


def _graph_pair() -> tuple[GraphTensor, GraphTensor]:
    query = GraphTensor(
        node_features=torch.tensor(
            [
                [1.0, 0.1, 0.0, 0.5],
                [0.2, 1.0, 0.3, 0.0],
                [0.8, 0.0, 0.7, 0.1],
            ]
        ),
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        edge_features=torch.tensor([[1.0, 0.0, 0.2], [0.1, 1.0, 0.3]]),
        node_types=torch.tensor([0, 1, 0], dtype=torch.long),
        batch=torch.zeros(3, dtype=torch.long),
    )
    provenance = GraphTensor(
        node_features=torch.tensor(
            [
                [0.9, 0.2, 0.0, 0.4],
                [0.1, 0.8, 0.4, 0.0],
                [0.7, 0.0, 0.6, 0.2],
                [0.0, 0.3, 0.2, 1.0],
            ]
        ),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        edge_features=torch.tensor(
            [[0.9, 0.0, 0.1], [0.2, 0.8, 0.2], [0.0, 0.3, 1.0]]
        ),
        node_types=torch.tensor([0, 1, 0, 2], dtype=torch.long),
        batch=torch.zeros(4, dtype=torch.long),
    )
    return query, provenance


def _duplicate_batch(graph: GraphTensor) -> GraphTensor:
    node_offset = graph.num_nodes
    return GraphTensor(
        node_features=torch.cat((graph.node_features, graph.node_features), dim=0),
        edge_index=torch.cat((graph.edge_index, graph.edge_index + node_offset), dim=1),
        edge_features=torch.cat((graph.edge_features, graph.edge_features), dim=0),
        node_types=torch.cat((graph.node_types, graph.node_types), dim=0),
        batch=torch.cat(
            (
                torch.zeros(graph.num_nodes, dtype=torch.long),
                torch.ones(graph.num_nodes, dtype=torch.long),
            )
        ),
    )


def _matcher(*, temperature: Optional[float] = 0.7) -> AttackWeaverMatcher:
    torch.manual_seed(11)
    return AttackWeaverMatcher(
        node_feature_dim=4,
        edge_feature_dim=3,
        config=MatchingConfig(gumbel_temperature=temperature),
    )


def test_graph_tensor_rejects_cross_graph_edges() -> None:
    with pytest.raises(ValueError, match="different batched graphs"):
        GraphTensor(
            node_features=torch.ones(2, 2),
            edge_index=torch.tensor([[0], [1]], dtype=torch.long),
            edge_features=torch.ones(1, 1),
            node_types=torch.tensor([0, 0], dtype=torch.long),
            batch=torch.tensor([0, 1], dtype=torch.long),
        )


def test_paper_architecture_and_dimensions_are_explicit() -> None:
    model = _matcher()
    assert len(model.encoder.layers) == 5
    assert model.encoder.node_encoder.out_features == 32
    assert model.encoder.edge_encoder.out_features == 16
    for layer in model.encoder.layers:
        assert isinstance(layer.update, torch.nn.GRUCell)
        assert layer.update.input_size == 64
        assert layer.update.hidden_size == 32
    assert model.config.selection_weight == pytest.approx(0.3)
    assert model.config.match_threshold == pytest.approx(0.4)


def test_type_aligned_attention_uses_rowwise_cosine_and_handles_missing_type() -> None:
    query_states = torch.tensor([[10.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    provenance_states = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    query_types = torch.tensor([0, 1, 2], dtype=torch.long)
    provenance_types = torch.tensor([0, 0], dtype=torch.long)
    batch_q = torch.zeros(3, dtype=torch.long)
    batch_p = torch.zeros(2, dtype=torch.long)

    query_messages, provenance_messages = type_aligned_cross_graph_messages(
        query_states,
        provenance_states,
        query_types,
        provenance_types,
        batch_q,
        batch_p,
        num_graphs=1,
    )

    # The first query row has cosine logits [1, 0], independent of vector norms.
    expected_weights = torch.softmax(torch.tensor([1.0, 0.0]), dim=0)
    expected_attended = expected_weights @ provenance_states
    torch.testing.assert_close(
        query_messages[0], query_states[0] - expected_attended
    )
    # Types 1 and 2 have no candidates and must receive finite zero messages.
    torch.testing.assert_close(query_messages[1:], torch.zeros(2, 2))
    assert torch.isfinite(provenance_messages).all()


def test_intra_graph_messages_preserve_causal_edge_direction() -> None:
    layer = _TypeAlignedMatchingLayer(node_state_dim=2, edge_state_dim=1)
    with torch.no_grad():
        for parameter in layer.message_mlp.parameters():
            parameter.fill_(1.0)
    aggregated = layer._aggregate_intra(
        node_states=torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        edge_states=torch.tensor([[0.5]]),
        edge_weights=torch.ones(1),
    )
    torch.testing.assert_close(aggregated[0], torch.zeros(2))
    assert torch.all(aggregated[1] > 0)


def test_gumbel_sigmoid_is_soft_stochastic_and_differentiable() -> None:
    logits = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)
    torch.manual_seed(3)
    first = relaxed_bernoulli_gumbel_sigmoid(logits, temperature=0.6)
    torch.manual_seed(4)
    second = relaxed_bernoulli_gumbel_sigmoid(logits, temperature=0.6)

    assert torch.all((first > 0) & (first < 1))
    assert not torch.allclose(first, second)
    first.sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.any(logits.grad != 0)


def test_training_requires_explicit_gumbel_temperature_but_eval_does_not() -> None:
    query, provenance = _graph_pair()
    model = _matcher(temperature=None)
    model.train()
    with pytest.raises(ValueError, match="set gumbel_temperature explicitly"):
        model(query, provenance)

    model.eval()
    output = model(query, provenance)
    torch.testing.assert_close(output.evidence_weights, output.edge_probabilities)


def test_eval_performs_two_passes_and_uses_soft_edge_probabilities() -> None:
    query, provenance = _graph_pair()
    model = _matcher()
    model.eval()
    calls: list[tuple[object, ...]] = []

    handle = model.encoder.register_forward_pre_hook(
        lambda _module, args: calls.append(args)
    )
    try:
        output = model(query, provenance)
    finally:
        handle.remove()

    assert len(calls) == 2
    assert len(calls[0]) == 2
    assert len(calls[1]) == 3
    torch.testing.assert_close(calls[1][2], output.edge_probabilities)
    torch.testing.assert_close(output.evidence_weights, output.edge_probabilities)
    assert output.edge_probabilities.shape == (provenance.num_edges,)
    assert output.logits.shape == (1,)
    assert output.query_node_states.shape == (query.num_nodes, 32)
    assert output.provenance_node_states.shape == (provenance.num_nodes, 32)


def test_bce_gradient_reaches_selector_through_weighted_second_pass() -> None:
    query, provenance = _graph_pair()
    model = _matcher()
    model.train()
    torch.manual_seed(17)
    output = model(query, provenance)
    bce = F.binary_cross_entropy_with_logits(output.logits, torch.ones(1))
    bce.backward()

    selector_gradients = [
        parameter.grad for parameter in model.selector.parameters() if parameter.grad is not None
    ]
    assert selector_gradients
    assert all(torch.isfinite(gradient).all() for gradient in selector_gradients)
    assert any(torch.any(gradient != 0) for gradient in selector_gradients)


def test_hoyer_effective_support_matches_uniform_and_one_hot_cases() -> None:
    uniform = torch.full((4,), 0.5)
    one_hot = torch.tensor([1.0, 0.0, 0.0, 0.0])
    edge_batch = torch.zeros(4, dtype=torch.long)

    assert hoyer_effective_support(
        uniform, edge_batch, num_graphs=1, eps=1e-12
    ).item() == pytest.approx(1.0)
    assert hoyer_effective_support(
        one_hot, edge_batch, num_graphs=1, eps=1e-12
    ).item() == pytest.approx(0.25)

    combined = torch.tensor([0.5, 0.5, 1.0, 0.0])
    combined_batch = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    assert hoyer_effective_support(
        combined, combined_batch, num_graphs=2, eps=1e-12
    ).item() == pytest.approx(0.75)


def test_total_loss_is_bce_plus_weighted_hoyer() -> None:
    query, provenance = _graph_pair()
    model = _matcher()
    model.eval()
    output = model(query, provenance)
    labels = torch.tensor([1.0])
    losses = model.compute_loss(output, labels, provenance)

    expected_bce = F.binary_cross_entropy_with_logits(output.logits, labels)
    expected_selection = hoyer_effective_support(
        output.edge_probabilities,
        provenance.edge_batch,
        provenance.num_graphs,
        eps=model.config.eps,
    )
    torch.testing.assert_close(losses.binary_cross_entropy, expected_bce)
    torch.testing.assert_close(losses.selection, expected_selection)
    torch.testing.assert_close(
        losses.total, expected_bce + 0.3 * expected_selection
    )


def test_node_anchors_are_incident_edge_means() -> None:
    scores = torch.tensor([0.2, 0.8])
    edge_index = torch.tensor([[0, 0], [1, 2]], dtype=torch.long)
    anchors = incident_edge_mean(scores, edge_index, num_nodes=4)
    torch.testing.assert_close(anchors, torch.tensor([0.5, 0.2, 0.8, 0.0]))


def test_mean_pool_and_threshold_are_batch_invariant_with_inclusive_boundary() -> None:
    states = torch.tensor([[1.0, 3.0], [3.0, 1.0], [8.0, 4.0]])
    batch = torch.tensor([0, 0, 1], dtype=torch.long)
    torch.testing.assert_close(
        mean_pool(states, batch, num_graphs=2),
        torch.tensor([[2.0, 2.0], [8.0, 4.0]]),
    )

    query, provenance = _graph_pair()
    model = _matcher()
    model.eval()
    with torch.no_grad():
        for parameter in model.matching_head.parameters():
            parameter.zero_()
        model.matching_head[-1].bias.fill_(math.log(0.4 / 0.6))

    single = model(query, provenance)
    duplicated = model(_duplicate_batch(query), _duplicate_batch(provenance))
    torch.testing.assert_close(
        duplicated.probabilities,
        single.probabilities.expand(2),
        rtol=1e-6,
        atol=1e-7,
    )
    assert single.probabilities.item() >= 0.4
    assert single.matched.item() is True
    assert duplicated.matched.tolist() == [True, True]

    with torch.no_grad():
        model.matching_head[-1].bias.fill_(math.log(0.399 / 0.601))
    below = model(query, provenance)
    assert below.probabilities.item() < 0.4
    assert below.matched.item() is False
