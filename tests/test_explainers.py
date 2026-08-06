from __future__ import annotations

import copy
import hashlib

import pytest
import torch

from attackweaver.config import MatchingConfig
from attackweaver.explainers import (
    CGIBExplainer,
    CGIBExplainerConfig,
    ExplanationArtifact,
    ExplanationError,
    ExplanationInputError,
    ExplanationIntegrityError,
    GNNExplainer,
    GNNExplainerConfig,
    PGExplainer,
    PGExplainerConfig,
    graph_tensor_sha256,
    matcher_sha256,
    verify_explanation_artifact,
)
from attackweaver.matching import AttackWeaverMatcher, GraphTensor


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _query() -> GraphTensor:
    return GraphTensor(
        node_features=torch.tensor(
            ((0.2, 0.5, 0.8), (0.7, 0.1, 0.4)), dtype=torch.float32
        ),
        edge_index=torch.tensor(((0,), (1,)), dtype=torch.long),
        edge_features=torch.tensor(((0.3, 0.9),), dtype=torch.float32),
        node_types=torch.tensor((0, 1), dtype=torch.long),
        batch=torch.zeros(2, dtype=torch.long),
    )


def _provenance() -> GraphTensor:
    return GraphTensor(
        node_features=torch.tensor(
            (
                (0.1, 0.6, 0.2),
                (0.8, 0.2, 0.5),
                (0.4, 0.7, 0.3),
            ),
            dtype=torch.float32,
        ),
        edge_index=torch.tensor(((0, 1), (1, 2)), dtype=torch.long),
        edge_features=torch.tensor(
            ((0.3, 0.9), (0.8, 0.1)), dtype=torch.float32
        ),
        node_types=torch.tensor((0, 1, 0), dtype=torch.long),
        batch=torch.zeros(3, dtype=torch.long),
    )


def _empty_provenance() -> GraphTensor:
    return GraphTensor(
        node_features=torch.tensor(((0.1, 0.2, 0.3),), dtype=torch.float32),
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_features=torch.empty((0, 2), dtype=torch.float32),
        node_types=torch.tensor((0,), dtype=torch.long),
        batch=torch.zeros(1, dtype=torch.long),
    )


def _model() -> AttackWeaverMatcher:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        return AttackWeaverMatcher(
            node_feature_dim=3,
            edge_feature_dim=2,
            config=MatchingConfig(gumbel_temperature=0.7),
        )


def _assert_model_unchanged(model, state, requires_grad, training) -> None:
    assert all(
        torch.equal(state[name], value)
        for name, value in model.state_dict().items()
    )
    assert tuple(parameter.requires_grad for parameter in model.parameters()) == requires_grad
    assert model.training is training


def test_gnnexplainer_is_deterministic_frozen_and_hash_bound() -> None:
    model = _model()
    model.train()
    state = copy.deepcopy(model.state_dict())
    required = tuple(parameter.requires_grad for parameter in model.parameters())
    query, provenance = _query(), _provenance()
    config = GNNExplainerConfig(
        seed=13,
        steps=5,
        learning_rate=0.03,
        sparsity_weight=0.02,
        entropy_weight=0.01,
        threshold=0.5,
    )
    kwargs = {
        "edge_ids": ("event-1", "event-2"),
        "pair_id": "pair-rq2",
        "pair_sha256": _sha("pair-rq2"),
    }
    first = GNNExplainer(config).explain(model, query, provenance, **kwargs)
    second = GNNExplainer(config).explain(model, query, provenance, **kwargs)

    assert first == second
    assert first.method == "gnnexplainer"
    assert first.edge_ids == ("event-1", "event-2")
    assert all(0 <= score <= 1 for score in first.edge_scores)
    assert first.model_sha256 == matcher_sha256(model)
    assert first.query_input_sha256 == graph_tensor_sha256(query)
    assert ExplanationArtifact.from_dict(first.to_dict()) == first
    verify_explanation_artifact(
        first, model, query, provenance, config=config, **kwargs
    )
    _assert_model_unchanged(model, state, required, True)


def test_pgexplainer_trains_and_replays_deterministically() -> None:
    model = _model().eval()
    state = copy.deepcopy(model.state_dict())
    required = tuple(parameter.requires_grad for parameter in model.parameters())
    query, provenance = _query(), _provenance()
    config = PGExplainerConfig(
        seed=23,
        epochs=2,
        learning_rate=0.01,
        hidden_dim=8,
        temperature=0.7,
        sparsity_weight=0.01,
        entropy_weight=0.01,
    )
    first = PGExplainer(model, config)
    with pytest.raises(ExplanationError, match="fit"):
        first.explain(
            model,
            query,
            provenance,
            edge_ids=("event-1", "event-2"),
            pair_id="pair-pg",
            pair_sha256=_sha("pair-pg"),
        )
    first.fit(model, ((query, provenance),))
    second = PGExplainer(model, config).fit(model, ((query, provenance),))
    kwargs = {
        "edge_ids": ("event-1", "event-2"),
        "pair_id": "pair-pg",
        "pair_sha256": _sha("pair-pg"),
    }
    first_artifact = first.explain(model, query, provenance, **kwargs)
    second_artifact = second.explain(model, query, provenance, **kwargs)
    assert first_artifact == second_artifact
    assert first_artifact.method == "pgexplainer"
    verify_explanation_artifact(
        first_artifact,
        model,
        query,
        provenance,
        config=config,
        explainer=first,
        **kwargs,
    )
    _assert_model_unchanged(model, state, required, False)


def test_cgib_gate_uses_temperature_and_kl_compression_deterministically() -> None:
    model = _model().eval()
    query, provenance = _query(), _provenance()
    config = CGIBExplainerConfig(
        seed=37,
        epochs=2,
        learning_rate=0.01,
        hidden_dim=8,
        temperature=0.6,
        compression_weight=0.03,
        prior_probability=0.2,
        threshold=0.4,
    )
    first = CGIBExplainer(model, config).fit(model, ((query, provenance),))
    second = CGIBExplainer(model, config).fit(model, ((query, provenance),))
    kwargs = {
        "edge_ids": ("event-1", "event-2"),
        "pair_id": "pair-cgib",
        "pair_sha256": _sha("pair-cgib"),
    }
    first_artifact = first.explain(model, query, provenance, **kwargs)
    second_artifact = second.explain(model, query, provenance, **kwargs)
    assert first_artifact == second_artifact
    assert first_artifact.method == "cgib"
    assert first_artifact.threshold == 0.4
    verify_explanation_artifact(
        first_artifact,
        model,
        query,
        provenance,
        config=config,
        explainer=first,
        **kwargs,
    )


def test_artifact_tampering_oov_alignment_and_empty_graph_fail_closed() -> None:
    model = _model().eval()
    query, provenance = _query(), _provenance()
    config = GNNExplainerConfig(seed=5, steps=2)
    kwargs = {
        "edge_ids": ("event-1", "event-2"),
        "pair_id": "pair-integrity",
        "pair_sha256": _sha("pair-integrity"),
    }
    artifact = GNNExplainer(config).explain(
        model, query, provenance, **kwargs
    )
    tampered = artifact.to_dict()
    tampered["edge_scores"][0] = 0.123  # type: ignore[index]
    with pytest.raises(ValueError, match="selected_mask|artifact_sha256"):
        ExplanationArtifact.from_dict(tampered)

    with pytest.raises(ExplanationIntegrityError, match="edge_ids"):
        verify_explanation_artifact(
            artifact,
            model,
            query,
            provenance,
            edge_ids=("event-1", "oov-event"),
            pair_id=kwargs["pair_id"],
            pair_sha256=kwargs["pair_sha256"],
            config=config,
        )
    with pytest.raises(ExplanationInputError, match="no edges"):
        GNNExplainer(config).explain(
            model,
            query,
            _empty_provenance(),
            edge_ids=(),
            pair_id="empty",
            pair_sha256=_sha("empty"),
        )
    with pytest.raises(ExplanationInputError, match="one-to-one"):
        GNNExplainer(config).explain(
            model,
            query,
            provenance,
            edge_ids=("event-1",),
            pair_id="bad-alignment",
            pair_sha256=_sha("bad-alignment"),
        )
