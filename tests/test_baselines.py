from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch

from attackweaver.baselines import (
    APTCGLPBaseline,
    BaselineConfig,
    BaselineOutput,
    DeepHunterBaseline,
    IsoNetPlusPlusBaseline,
    PoirotBaseline,
    ProvGSearcherBaseline,
    _soft_injective_matrix,
    build_baseline,
    load_baseline_config,
)
from attackweaver.matching import GraphTensor


METHODS = ("Poirot", "DeepHunter", "ProvG-Searcher", "IsoNet++", "APT-CGLP")
LEARNING_METHODS = ("DeepHunter", "ProvG-Searcher", "IsoNet++", "APT-CGLP")
CONFIG_DIRECTORY = Path(__file__).parents[1] / "configs" / "baselines"


def _provenance(method):
    return {
        "method_name": method,
        "implementation_origin": "independent_attackweaver_reimplementation",
        "implementation_basis": "paper_algorithm_contract",
        "source_description": f"Test release contract for {method}.",
    }


def _config(method, seed=17, **overrides):
    hyperparameters = {
        "Poirot": {
            "path_hops": 3,
            "ioc_feature_index": 0,
            "node_weight": 0.4,
            "relation_weight": 0.35,
            "path_weight": 0.25,
        },
        "DeepHunter": {"hidden_dim": 8, "layers": 2},
        "ProvG-Searcher": {
            "hidden_dim": 8,
            "layers": 2,
            "temperature": 0.5,
            "coverage_weight": 0.8,
        },
        "IsoNet++": {
            "hidden_dim": 8,
            "alignment_rounds": 2,
            "sinkhorn_iterations": 4,
            "temperature": 0.5,
        },
        "APT-CGLP": {
            "hidden_dim": 8,
            "layers": 2,
            "report_embedding_dim": 5,
            "temperature": 0.5,
        },
    }[method]
    values = {
        "method": method,
        "seed": seed,
        "node_feature_dim": 4,
        "edge_feature_dim": 3,
        "threshold": 0.5,
        "algorithm_provenance": _provenance(method),
        "release_implementation_choices": {
            "scope": "first-party executable paper-compatibility baseline",
            "implementation_ownership": "AttackWeaver first-party reimplementation",
        },
        "hyperparameters": hyperparameters,
    }
    values.update(overrides)
    return BaselineConfig(**values)


def _graph_pair():
    query = GraphTensor(
        node_features=torch.tensor(
            [
                [1.0, 0.1, 0.0, 0.2],
                [0.1, 1.0, 0.2, 0.0],
                [0.8, 0.0, 0.6, 0.1],
            ],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        edge_features=torch.tensor(
            [[1.0, 0.0, 0.1], [0.1, 1.0, 0.2]], dtype=torch.float32
        ),
        node_types=torch.tensor([0, 1, 0], dtype=torch.long),
        batch=torch.zeros(3, dtype=torch.long),
    )
    provenance = GraphTensor(
        node_features=torch.tensor(
            [
                [0.9, 0.2, 0.0, 0.2],
                [0.2, 0.9, 0.1, 0.0],
                [0.7, 0.0, 0.7, 0.1],
                [0.0, 0.2, 0.1, 1.0],
            ],
            dtype=torch.float32,
        ),
        edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        edge_features=torch.tensor(
            [[0.9, 0.0, 0.1], [0.2, 0.8, 0.2], [0.0, 0.2, 1.0]],
            dtype=torch.float32,
        ),
        node_types=torch.tensor([0, 1, 0, 2], dtype=torch.long),
        batch=torch.zeros(4, dtype=torch.long),
    )
    return query, provenance


def _duplicate_batch(graph):
    return GraphTensor(
        node_features=torch.cat((graph.node_features, graph.node_features)),
        edge_index=torch.cat(
            (graph.edge_index, graph.edge_index + graph.num_nodes), dim=1
        ),
        edge_features=torch.cat((graph.edge_features, graph.edge_features)),
        node_types=torch.cat((graph.node_types, graph.node_types)),
        batch=torch.cat(
            (
                torch.zeros(graph.num_nodes, dtype=torch.long),
                torch.ones(graph.num_nodes, dtype=torch.long),
            )
        ),
    )


def _forward(method, model, query, provenance):
    if method == "APT-CGLP":
        report = torch.tensor([[1.0, 0.2, 0.4, 0.1, 0.7]], dtype=torch.float32)
        if provenance.num_graphs == 2:
            report = torch.cat((report, report), dim=0)
        return model(provenance, report)
    return model(query, provenance)


def test_release_configs_load_and_bind_paper_algorithm_contract():
    paths = sorted(
        path for path in CONFIG_DIRECTORY.glob("*.json")
        if path.name != "training.json"
    )
    assert len(paths) == 5
    configs = [load_baseline_config(path) for path in paths]
    assert {config.method for config in configs} == set(METHODS)
    for config in configs:
        assert len(config.config_sha256) == 64
        assert (
            config.algorithm_provenance["implementation_origin"]
            == "independent_attackweaver_reimplementation"
        )
        assert config.algorithm_provenance["paper_citation_key"]
        assert config.algorithm_provenance["paper_title"]
        assert config.algorithm_provenance["publication_year"] >= 2019
        assert (
            config.algorithm_provenance["implementation_basis"]
            == "paper_algorithm_contract"
        )
        assert config.release_implementation_choices["scope"] == (
            "first-party executable paper-compatibility baseline"
        )
        assert config.release_implementation_choices["implementation_ownership"] == (
            "AttackWeaver first-party reimplementation"
        )
        assert build_baseline(config).method == config.method


@pytest.mark.parametrize("method", METHODS)
def test_all_baselines_emit_unified_hash_bound_outputs(method):
    query, provenance = _graph_pair()
    model = build_baseline(_config(method))
    model.eval()
    output = _forward(method, model, query, provenance)

    assert isinstance(output, BaselineOutput)
    assert output.method == method
    assert output.logits.shape == output.probabilities.shape == (1,)
    assert output.matched.shape == (1,)
    assert output.matched.dtype == torch.bool
    assert output.node_scores.shape == (provenance.num_nodes,)
    assert output.edge_scores.shape == (provenance.num_edges,)
    assert torch.isfinite(output.logits).all()
    assert torch.all((output.probabilities >= 0) & (output.probabilities <= 1))
    assert torch.all((output.node_scores >= 0) & (output.node_scores <= 1))
    assert torch.all((output.edge_scores >= 0) & (output.edge_scores <= 1))
    assert len(output.manifest.manifest_sha256) == 64
    assert len(output.manifest.model_state_sha256) == 64
    assert len(output.manifest.input_sha256) == 64
    assert BaselineOutput.from_json(output.to_json()).to_dict() == output.to_dict()


@pytest.mark.parametrize("method", METHODS)
def test_batched_forward_keeps_pair_and_reconstruction_shapes(method):
    query, provenance = _graph_pair()
    query_batch = _duplicate_batch(query)
    provenance_batch = _duplicate_batch(provenance)
    model = build_baseline(_config(method))
    model.eval()
    output = _forward(method, model, query_batch, provenance_batch)
    assert output.logits.shape == (2,)
    assert output.node_scores.shape == (provenance.num_nodes * 2,)
    assert output.edge_scores.shape == (provenance.num_edges * 2,)
    torch.testing.assert_close(output.logits[0], output.logits[1])


@pytest.mark.parametrize("method", LEARNING_METHODS)
def test_learning_baselines_are_seed_deterministic_and_trainable(method):
    query, provenance = _graph_pair()
    first = build_baseline(_config(method, seed=29))
    torch.manual_seed(999)
    _ = torch.randn(100)
    second = build_baseline(_config(method, seed=29))
    assert first.state_dict().keys() == second.state_dict().keys()
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name])

    first.train()
    second.train()
    first_output = _forward(method, first, query, provenance)
    second_output = _forward(method, second, query, provenance)
    torch.testing.assert_close(first_output.logits, second_output.logits)
    assert (
        first_output.manifest.model_state_sha256
        == second_output.manifest.model_state_sha256
    )
    loss = first.compute_loss(first_output, torch.ones(1))
    loss.backward()
    gradients = [
        parameter.grad for parameter in first.parameters() if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(torch.any(gradient != 0) for gradient in gradients)


def test_poirot_typed_ioc_relation_and_path_alignment_is_behavioral():
    query, provenance = _graph_pair()
    model = PoirotBaseline(_config("Poirot"))
    good = model(query, provenance)
    incompatible = GraphTensor(
        node_features=provenance.node_features,
        edge_index=provenance.edge_index,
        edge_features=-provenance.edge_features,
        node_types=torch.full_like(provenance.node_types, 9),
        batch=provenance.batch,
    )
    bad = model(query, incompatible)
    assert good.node_scores.mean() > bad.node_scores.mean()
    assert good.edge_scores.mean() > bad.edge_scores.mean()
    assert good.probabilities.item() > bad.probabilities.item()
    torch.testing.assert_close(bad.node_scores, torch.zeros_like(bad.node_scores))


def test_deephunter_uses_directed_structure_not_only_attributes():
    query, provenance = _graph_pair()
    model = DeepHunterBaseline(_config("DeepHunter"))
    model.eval()
    original = model(query, provenance)
    rewired = GraphTensor(
        node_features=provenance.node_features,
        edge_index=provenance.edge_index.flip(0),
        edge_features=provenance.edge_features,
        node_types=provenance.node_types,
        batch=provenance.batch,
    )
    changed = model(query, rewired)
    assert not torch.allclose(original.logits, changed.logits)
    assert original.manifest.input_sha256 != changed.manifest.input_sha256


def test_provg_searcher_scores_only_highest_coverage_component():
    query = GraphTensor(
        node_features=torch.tensor([[1.0, 0.0, 0.1, 0.0], [0.0, 1.0, 0.0, 0.1]]),
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        edge_features=torch.tensor([[1.0, 0.0, 0.0]]),
        node_types=torch.tensor([0, 1], dtype=torch.long),
        batch=torch.zeros(2, dtype=torch.long),
    )
    provenance = GraphTensor(
        node_features=torch.tensor(
            [
                [1.0, 0.0, 0.1, 0.0],
                [0.0, 1.0, 0.0, 0.1],
                [-1.0, 0.0, -0.1, 0.0],
                [0.0, -1.0, 0.0, -0.1],
            ]
        ),
        edge_index=torch.tensor([[0, 2], [1, 3]], dtype=torch.long),
        edge_features=torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]),
        node_types=torch.tensor([0, 1, 0, 1], dtype=torch.long),
        batch=torch.zeros(4, dtype=torch.long),
    )
    model = ProvGSearcherBaseline(_config("ProvG-Searcher"))
    output = model(query, provenance)
    first_component_zero = torch.count_nonzero(output.node_scores[:2]).item() == 0
    second_component_zero = torch.count_nonzero(output.node_scores[2:]).item() == 0
    assert first_component_zero ^ second_component_zero
    assert torch.count_nonzero(output.edge_scores).item() <= 1


def test_isonet_injective_alignment_is_type_masked_and_column_capped():
    matrix = _soft_injective_matrix(
        query_states=torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]]),
        provenance_states=torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        query_types=torch.tensor([0, 0, 1], dtype=torch.long),
        provenance_types=torch.tensor([0, 2], dtype=torch.long),
        temperature=0.5,
        iterations=5,
    )
    assert torch.all(matrix[:, 1] == 0)
    assert torch.all(matrix[2] == 0)
    assert torch.all(matrix.sum(dim=0) <= 1.0 + 1e-6)

    query, provenance = _graph_pair()
    model = IsoNetPlusPlusBaseline(_config("IsoNet++"))
    output = model(query, provenance)
    assert len(model.rounds) == 2
    assert output.node_scores[3].item() == pytest.approx(0.0)


def test_apt_cglp_requires_explicit_report_embedding_and_changes_with_language():
    _, provenance = _graph_pair()
    model = APTCGLPBaseline(_config("APT-CGLP"))
    first_report = torch.tensor([[1.0, 0.2, 0.3, 0.4, 0.5]])
    second_report = torch.tensor([[-0.4, 1.0, -0.2, 0.8, -0.7]])
    first = model(provenance, first_report)
    second = model(provenance, second_report)
    assert not torch.allclose(first.logits, second.logits)
    assert first.manifest.input_sha256 != second.manifest.input_sha256
    with pytest.raises(ValueError, match="report_embeddings must have shape"):
        model(provenance, torch.ones(1, 4))
    nonfinite = first_report.clone()
    nonfinite[0, 0] = torch.nan
    with pytest.raises(ValueError, match="must be finite"):
        model(provenance, nonfinite)


def test_baselines_reject_dimensions_batches_nonfinite_values_and_empty_edges():
    query, provenance = _graph_pair()
    model = DeepHunterBaseline(_config("DeepHunter"))
    wrong_dimension = GraphTensor(
        node_features=torch.ones(query.num_nodes, 5),
        edge_index=query.edge_index,
        edge_features=query.edge_features,
        node_types=query.node_types,
        batch=query.batch,
    )
    with pytest.raises(ValueError, match="node feature dimension"):
        model(wrong_dimension, provenance)

    with pytest.raises(ValueError, match="equal graph counts"):
        model(query, _duplicate_batch(provenance))

    nonfinite = GraphTensor(
        node_features=query.node_features.clone(),
        edge_index=query.edge_index,
        edge_features=query.edge_features,
        node_types=query.node_types,
        batch=query.batch,
    )
    nonfinite.node_features[0, 0] = torch.inf
    with pytest.raises(ValueError, match="node_features must be finite"):
        model(nonfinite, provenance)

    empty = GraphTensor(
        node_features=query.node_features,
        edge_index=torch.empty((2, 0), dtype=torch.long),
        edge_features=torch.empty((0, 3), dtype=torch.float32),
        node_types=query.node_types,
        batch=query.batch,
    )
    with pytest.raises(ValueError, match="at least one edge"):
        model(empty, provenance)


def test_output_and_manifest_hashes_reject_tampering():
    query, provenance = _graph_pair()
    output = DeepHunterBaseline(_config("DeepHunter"))(query, provenance)

    output_tamper = copy.deepcopy(output.to_dict())
    output_tamper["logits"]["values"][0] += 0.25
    with pytest.raises(ValueError, match="output_sha256 mismatch"):
        BaselineOutput.from_dict(output_tamper)

    config_tamper = copy.deepcopy(output.to_dict())
    config_tamper["manifest"]["config"]["threshold"] = 0.8
    with pytest.raises(ValueError, match="config_sha256 mismatch"):
        BaselineOutput.from_dict(config_tamper)

    manifest_tamper = copy.deepcopy(output.to_dict())
    manifest_tamper["manifest"]["input_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        BaselineOutput.from_dict(manifest_tamper)


def test_config_rejects_a_different_implementation_basis():
    values = _config("DeepHunter").to_dict()
    values.pop("config_sha256")
    values["algorithm_provenance"]["implementation_basis"] = "unbound"
    with pytest.raises(ValueError, match="paper algorithm contract"):
        BaselineConfig.from_dict(values)
