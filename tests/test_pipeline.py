from dataclasses import replace
from datetime import datetime, timezone

import pytest
import torch

from attackweaver.backends import DeterministicScoreBackend
from attackweaver.config import MatchingConfig, PartitionConfig
from attackweaver.embedding import TransEConfig, TransEEmbedder
from attackweaver.graph import CanonicalTriple, stable_entity_id
from attackweaver.matching import AttackWeaverMatcher, MatchingOutput
from attackweaver.partition import partition_graph
from attackweaver.pipeline import (
    IdentifiedAuditEvent,
    MatchRejectedError,
    OOVEmbeddingVectors,
    PipelineAlignmentError,
    PipelineMatchError,
    build_grounded_graph,
    execute_match,
    execute_reasoning,
    ground_reasoning_inputs,
    induced_community_subgraph,
    simplify_grounded_graph,
    tensorize_graph,
)
from attackweaver.simplification import SimplificationConfig


def _events():
    return (
        IdentifiedAuditEvent("evt-1", "p0", "PROCESS", "p1", "PROCESS", "fork", 1),
        IdentifiedAuditEvent("evt-2", "p1", "PROCESS", "payload", "FILE", "write", 2),
        IdentifiedAuditEvent("evt-3", "p1", "PROCESS", "c2", "FLOW", "send", 3),
        # The canonical graph merges this edge; reasoning must retain both IDs.
        IdentifiedAuditEvent("evt-4", "p1", "PROCESS", "c2", "FLOW", "send", 4),
        IdentifiedAuditEvent("evt-5", "background", "PROCESS", "cache", "FILE", "write", 5),
    )


def _transe_config() -> TransEConfig:
    return TransEConfig(
        embedding_dim=8,
        learning_rate=0.03,
        epochs=3,
        batch_size=2,
        margin=1.0,
        negatives_per_positive=1,
        p_norm=1,
        seed=31,
        weight_decay=0.0,
        normalize_entities=True,
        corrupt_head_probability=0.5,
        init_bound=0.2,
        device="cpu",
    )


def _run_end_to_end():
    evidence = build_grounded_graph(_events())
    partition = partition_graph(evidence.graph, PartitionConfig(gamma=1.0, seed=8))
    community_ids = max(partition.communities, key=len)
    community = induced_community_subgraph(evidence, community_ids)
    assert community.graph.edges

    embedder = TransEEmbedder(_transe_config())
    embedder.fit(evidence.graph)
    query = tensorize_graph(community.graph, embedder)
    provenance = tensorize_graph(community, embedder)

    torch.manual_seed(101)
    matcher = AttackWeaverMatcher(
        node_feature_dim=8,
        edge_feature_dim=8,
        config=MatchingConfig(match_threshold=1e-6),
    ).eval()
    match = execute_match(matcher, query, provenance)
    grounded = ground_reasoning_inputs(match, query, provenance)
    required_relation = community.graph.edges[0].relation
    reasoning = execute_reasoning(
        "Synthetic report grounded in one observed relation.",
        grounded,
        backend=DeterministicScoreBackend([required_relation]),
    )
    return evidence, partition, community, provenance, match, grounded, reasoning


def test_deterministic_synthetic_graph_to_leiden_to_match_to_reasoning() -> None:
    pytest.importorskip("igraph")
    first = _run_end_to_end()
    second = _run_end_to_end()
    evidence, partition, community, provenance, match, grounded, reasoning = first

    merged_key = CanonicalTriple(
        stable_entity_id("p1", "PROCESS"),
        "SEND",
        stable_entity_id("c2", "SOCKET"),
    )
    assert evidence.edge_to_event_ids[merged_key] == ("evt-3", "evt-4")
    assert set(evidence.event_to_edge_index) == {
        "evt-1",
        "evt-2",
        "evt-3",
        "evt-4",
        "evt-5",
    }
    assert provenance.node_ids == tuple(node.id for node in community.graph.nodes)
    assert provenance.edge_triples == community.graph.triples
    assert {triple.edge_id for triple in grounded.observed_triples} == {
        event_id for ids in community.edge_event_ids for event_id in ids
    }
    for triple in grounded.observed_triples:
        original = community.observed_by_id[triple.edge_id]
        assert (triple.source, triple.relation, triple.target, triple.timestamp) == (
            original.source,
            original.relation,
            original.target,
            original.timestamp,
        )
    assert bool(match.matched[0])
    assert reasoning.coverage.covered
    assert not reasoning.backend_rejections

    assert partition.communities == second[1].communities
    assert provenance.node_ids == second[3].node_ids
    assert provenance.edge_triples == second[3].edge_triples
    assert torch.equal(match.edge_probabilities, second[4].edge_probabilities)
    assert grounded.observed_triples == second[5].observed_triples
    assert reasoning == second[6]


def test_pipeline_fails_closed_on_identity_subset_and_match_alignment_errors() -> None:
    duplicate = replace(_events()[1], event_id="evt-1")
    with pytest.raises(ValueError, match="globally unique"):
        build_grounded_graph((_events()[0], duplicate))

    evidence = build_grounded_graph(_events())
    with pytest.raises(PipelineAlignmentError, match="unknown canonical node"):
        induced_community_subgraph(evidence, {"process:not-present"})

    embedder = TransEEmbedder(_transe_config())
    embedder.fit(evidence.graph)
    tensorized = tensorize_graph(evidence, embedder)
    torch.manual_seed(7)
    matcher = AttackWeaverMatcher(8, 8, MatchingConfig(match_threshold=1e-6)).eval()
    output = execute_match(matcher, tensorized, tensorized)

    misaligned = replace(
        output, edge_probabilities=output.edge_probabilities[:-1]
    )
    with pytest.raises(PipelineAlignmentError, match="do not align"):
        ground_reasoning_inputs(misaligned, tensorized, tensorized)

    rejected = replace(output, matched=torch.zeros_like(output.matched))
    with pytest.raises(MatchRejectedError, match="reasoning is blocked"):
        ground_reasoning_inputs(rejected, tensorized, tensorized)

    unfitted = TransEEmbedder(_transe_config())
    with pytest.raises(PipelineAlignmentError, match="fitted"):
        tensorize_graph(evidence, unfitted)


def test_oov_vectors_require_an_exact_explicit_caller_handoff() -> None:
    training = build_grounded_graph(
        (
            IdentifiedAuditEvent(
                "train-1", "known-p", "PROCESS", "known-f", "FILE", "write", 1
            ),
        )
    )
    target = build_grounded_graph(
        (
            IdentifiedAuditEvent(
                "report-1", "new-p", "PROCESS", "new-s", "FLOW", "connect", 2
            ),
        )
    )
    embedder = TransEEmbedder(_transe_config())
    embedder.fit(training.graph)

    with pytest.raises(PipelineAlignmentError, match="explicit OOV entity"):
        tensorize_graph(target, embedder)

    node_vectors = {
        node.id: torch.full((8,), float(index + 1))
        for index, node in enumerate(target.graph.nodes)
    }
    relation = target.graph.edges[0].relation
    handoff = OOVEmbeddingVectors(
        entity_vectors=node_vectors,
        relation_vectors={relation: torch.full((8,), 7.0)},
    )
    tensorized = tensorize_graph(target, embedder, oov_vectors=handoff)

    for index, node_id in enumerate(tensorized.node_ids):
        assert torch.equal(
            tensorized.tensor.node_features[index], node_vectors[node_id]
        )
    assert torch.equal(
        tensorized.tensor.edge_features[0], handoff.relation_vectors[relation]
    )

    incomplete = OOVEmbeddingVectors(
        entity_vectors={target.graph.nodes[0].id: torch.ones(8)},
        relation_vectors={relation: torch.ones(8)},
    )
    with pytest.raises(PipelineAlignmentError, match="must match exactly"):
        tensorize_graph(target, embedder, oov_vectors=incomplete)


def test_match_output_is_bound_to_both_same_shaped_input_graphs() -> None:
    first = build_grounded_graph(
        (
            IdentifiedAuditEvent(
                "first-1", "a-p", "PROCESS", "a-f", "FILE", "write", 1
            ),
        )
    )
    second = build_grounded_graph(
        (
            IdentifiedAuditEvent(
                "second-1", "b-p", "PROCESS", "b-f", "FILE", "write", 2
            ),
        )
    )
    embedder = TransEEmbedder(_transe_config())
    embedder.fit(first.graph.triples + second.graph.triples)
    first_tensor = tensorize_graph(first, embedder)
    second_tensor = tensorize_graph(second, embedder)
    assert first_tensor.tensor.num_nodes == second_tensor.tensor.num_nodes
    assert first_tensor.tensor.num_edges == second_tensor.tensor.num_edges

    torch.manual_seed(19)
    matcher = AttackWeaverMatcher(8, 8, MatchingConfig(match_threshold=1e-6)).eval()
    output = execute_match(matcher, first_tensor, second_tensor)
    grounded = ground_reasoning_inputs(
        output, first_tensor, second_tensor, require_match=False
    )
    assert {triple.edge_id for triple in grounded.observed_triples} == {"second-1"}
    grounded_triple = grounded.observed_triples[0]
    provenance_node_scores = {
        node_id: float(output.node_anchor_scores[index])
        for index, node_id in enumerate(second_tensor.node_ids)
    }
    assert grounded_triple.relation_importance_score == pytest.approx(
        float(output.edge_probabilities[0])
    )
    assert grounded_triple.source_entity_importance_score == pytest.approx(
        provenance_node_scores[grounded_triple.source]
    )
    assert grounded_triple.target_entity_importance_score == pytest.approx(
        provenance_node_scores[grounded_triple.target]
    )

    with pytest.raises(PipelineAlignmentError, match="fingerprint"):
        ground_reasoning_inputs(
            output, second_tensor, first_tensor, require_match=False
        )

    unbound = MatchingOutput(
        logits=output.logits,
        probabilities=output.probabilities,
        matched=output.matched,
        edge_logits=output.edge_logits,
        edge_probabilities=output.edge_probabilities,
        evidence_weights=output.evidence_weights,
        node_anchor_scores=output.node_anchor_scores,
        query_node_states=output.query_node_states,
        provenance_node_states=output.provenance_node_states,
    )
    with pytest.raises(PipelineMatchError, match="graph-bound"):
        ground_reasoning_inputs(
            unbound, first_tensor, second_tensor, require_match=False
        )


def test_numeric_and_iso_timestamps_are_normalized_without_changing_identity() -> None:
    evidence = build_grounded_graph(
        (
            IdentifiedAuditEvent(
                "iso", "p1", "PROCESS", "f1", "FILE", "write",
                "2026-01-02T03:04:05Z",
            ),
            IdentifiedAuditEvent(
                "numeric", "p2", "PROCESS", "f2", "FILE", "write", "42.5"
            ),
        )
    )
    observed = evidence.observed_by_id
    assert observed["numeric"].timestamp == 42.5
    assert observed["iso"].timestamp == datetime(
        2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc
    ).timestamp()
    assert observed["numeric"].edge_id == "numeric"
    assert observed["iso"].edge_id == "iso"

    with pytest.raises(PipelineAlignmentError, match="numeric or ISO-8601"):
        build_grounded_graph(
            (
                IdentifiedAuditEvent(
                    "bad-time", "p", "PROCESS", "f", "FILE", "write", "later"
                ),
            )
        )


def test_grounded_simplification_rewrites_merged_endpoints_and_keeps_event_ids() -> None:
    evidence = build_grounded_graph(
        (
            IdentifiedAuditEvent("one", "p1", "PROCESS", "f", "FILE", "write", 1),
            IdentifiedAuditEvent("two", "p2", "PROCESS", "f", "FILE", "write", 2),
        )
    )
    simplified, manifest = simplify_grounded_graph(
        evidence,
        SimplificationConfig(remove_read_only_initialization=False),
        node_attributes={
            stable_entity_id("p1", "PROCESS"): {"role": "worker"},
            stable_entity_id("p2", "PROCESS"): {"role": "worker"},
        },
    )
    assert len(simplified.graph.edges) == 1
    assert simplified.graph.edges[0].count == 2
    assert simplified.edge_event_ids == (("one", "two"),)
    assert {triple.edge_id for triple in simplified.observed_triples} == {"one", "two"}
    assert len({triple.source for triple in simplified.observed_triples}) == 1
    assert manifest.node_merges[0].members == (
        stable_entity_id("p1", "PROCESS"),
        stable_entity_id("p2", "PROCESS"),
    )
