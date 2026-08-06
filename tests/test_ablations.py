from dataclasses import replace

import pytest
import torch

from attackweaver.ablations import (
    AblationConfig,
    AttackWeaverScoreAdapter,
    CallerSuppliedExplainerAdapter,
    EdgeAucRun,
    EdgeScoreExplainer,
    EdgeScoreResult,
    EmbeddingVariant,
    EvidenceCompressionVariant,
    ExplainerMethod,
    PartitionVariant,
    ReasoningVariant,
    edge_roc_auc,
    full_ablation_matrix,
    one_factor_ablation_matrix,
    summarize_five_run_edge_auc,
)
from attackweaver.matching import GraphTensor, MatchingOutput


def _graphs() -> tuple[GraphTensor, GraphTensor]:
    query = GraphTensor(
        node_features=torch.tensor([[1.0], [0.0]]),
        edge_index=torch.tensor([[0], [1]], dtype=torch.long),
        edge_features=torch.tensor([[1.0]]),
        node_types=torch.tensor([0, 1], dtype=torch.long),
        batch=torch.tensor([0, 0], dtype=torch.long),
    )
    provenance = GraphTensor(
        node_features=torch.tensor([[1.0], [0.0], [0.5]]),
        edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        edge_features=torch.tensor([[1.0], [0.5]]),
        node_types=torch.tensor([0, 1, 1], dtype=torch.long),
        batch=torch.tensor([0, 0, 0], dtype=torch.long),
    )
    return query, provenance


class _Matcher:
    training = False

    def __call__(self, query: GraphTensor, provenance: GraphTensor) -> MatchingOutput:
        del query
        return MatchingOutput(
            logits=torch.tensor([0.0]),
            probabilities=torch.tensor([0.5]),
            matched=torch.tensor([True]),
            edge_logits=torch.tensor([2.0, -2.0]),
            edge_probabilities=torch.tensor([0.9, 0.1]),
            evidence_weights=torch.tensor([0.9, 0.1]),
            node_anchor_scores=torch.zeros(provenance.num_nodes),
            query_node_states=torch.zeros((2, 2)),
            provenance_node_states=torch.zeros((provenance.num_nodes, 2)),
        )


def test_attackweaver_and_external_explainer_adapters_align_edges() -> None:
    query, provenance = _graphs()
    attackweaver = AttackWeaverScoreAdapter(_Matcher())
    assert isinstance(attackweaver, EdgeScoreExplainer)
    result = attackweaver.score_edges(query, provenance, ("e1", "e2"))
    assert result.method is ExplainerMethod.ATTACKWEAVER
    assert result.scores == pytest.approx((0.9, 0.1))
    assert result.metadata["score"] == "selector_edge_probability"

    external = CallerSuppliedExplainerAdapter(
        ExplainerMethod.PGEXPLAINER,
        lambda q, p: {"e2": 0.25, "e1": 0.75},
    )
    assert isinstance(external, EdgeScoreExplainer)
    baseline = external.score_edges(query, provenance, ("e1", "e2"))
    assert baseline.scores == (0.75, 0.25)


def test_explainer_adapters_reject_training_mode_and_misalignment() -> None:
    query, provenance = _graphs()
    matcher = _Matcher()
    matcher.training = True
    with pytest.raises(ValueError, match=r"eval\(\)"):
        AttackWeaverScoreAdapter(matcher).score_edges(
            query, provenance, ("e1", "e2")
        )
    with pytest.raises(ValueError, match="baseline"):
        CallerSuppliedExplainerAdapter(ExplainerMethod.ATTACKWEAVER, lambda q, p: [])
    adapter = CallerSuppliedExplainerAdapter(
        ExplainerMethod.CGIB, lambda q, p: {"e1": 0.5}
    )
    with pytest.raises(ValueError, match="mapping keys"):
        adapter.score_edges(query, provenance, ("e1", "e2"))


def test_edge_roc_auc_is_tie_aware_and_accepts_id_labels() -> None:
    perfect = EdgeScoreResult(
        ExplainerMethod.GNNEXPLAINER,
        ("p1", "p2", "n1", "n2"),
        (0.9, 0.8, 0.2, 0.1),
    )
    assert edge_roc_auc(perfect, {"n2": 0, "p2": 1, "n1": 0, "p1": 1}) == 1.0
    tied = EdgeScoreResult(
        ExplainerMethod.GNNEXPLAINER,
        ("p", "n"),
        (0.5, 0.5),
    )
    assert edge_roc_auc(tied, (1, 0)) == 0.5


def test_edge_roc_auc_requires_both_classes_and_exact_alignment() -> None:
    result = EdgeScoreResult(
        ExplainerMethod.CGIB,
        ("a", "b"),
        (0.2, 0.8),
    )
    with pytest.raises(ValueError, match="positive and one negative"):
        edge_roc_auc(result, (1, 1))
    with pytest.raises(ValueError, match="exactly equal"):
        edge_roc_auc(result, {"a": 1, "c": 0})
    with pytest.raises(ValueError, match="only integer"):
        edge_roc_auc(result, (1, 0.0))


def test_five_run_edge_auc_contract_uses_sample_standard_deviation() -> None:
    labels = (1, 1, 0, 0)
    scores = (0.9, 0.8, 0.2, 0.1)
    runs = tuple(
        EdgeAucRun(
            run_id=f"run-{seed}",
            seed=seed,
            result=EdgeScoreResult(
                ExplainerMethod.ATTACKWEAVER,
                ("a", "b", "c", "d"),
                scores,
            ),
            labels=labels,
        )
        for seed in range(5)
    )
    summary = summarize_five_run_edge_auc(runs)
    assert summary.mean_roc_auc == 1.0
    assert summary.sample_std_roc_auc == 0.0
    assert summary.seeds == (0, 1, 2, 3, 4)

    repeated = list(runs)
    repeated[-1] = replace(repeated[-1], seed=0)
    with pytest.raises(ValueError, match="seeds must be distinct"):
        summarize_five_run_edge_auc(repeated)
    with pytest.raises(ValueError, match="exactly five"):
        summarize_five_run_edge_auc(runs[:4])


def test_full_and_one_factor_ablation_matrices_cover_all_switches() -> None:
    full = full_ablation_matrix()
    assert len(full) == 2 * 4 * 3 * 5 == 120
    assert len({config.experiment_id for config in full}) == 120
    assert {config.embedding for config in full} == set(EmbeddingVariant)
    assert {config.partition for config in full} == set(PartitionVariant)
    assert {config.evidence_compression for config in full} == set(
        EvidenceCompressionVariant
    )
    assert {config.reasoning for config in full} == set(ReasoningVariant)

    baseline = AblationConfig()
    one_factor = one_factor_ablation_matrix(baseline)
    assert len(one_factor) == 11
    assert one_factor[0] == baseline
    assert len({config.experiment_id for config in one_factor}) == len(one_factor)
    for config in one_factor[1:]:
        differences = sum(
            left != right
            for left, right in zip(
                (
                    config.embedding,
                    config.partition,
                    config.evidence_compression,
                    config.reasoning,
                ),
                (
                    baseline.embedding,
                    baseline.partition,
                    baseline.evidence_compression,
                    baseline.reasoning,
                ),
            )
        )
        assert differences == 1


def test_ablation_config_coerces_values_and_serializes_stably() -> None:
    config = AblationConfig(
        "word2vec",
        "process_level",
        "no_evidence_compression",
        "zero_shot_qwen2.5_14b",
    )
    assert config.embedding is EmbeddingVariant.WORD2VEC
    assert config.partition is PartitionVariant.PROCESS_LEVEL
    assert config.evidence_compression is EvidenceCompressionVariant.NO_EVIDENCE_COMPRESSION
    assert config.reasoning is ReasoningVariant.ZERO_SHOT_QWEN
    assert config.to_dict()["experiment_id"] == config.experiment_id
