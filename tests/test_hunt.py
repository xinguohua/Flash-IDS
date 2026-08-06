import pytest
import torch

from attackweaver.backends import DeterministicScoreBackend
from attackweaver.cli import _hunt_payload
from attackweaver.config import MatchingConfig, PartitionConfig
from attackweaver.embedding import TransEConfig, TransEEmbedder
from attackweaver.hunt import AttackWeaverPipeline
from attackweaver.matching import AttackWeaverMatcher
from attackweaver.partition import PartitionResult
from attackweaver.pipeline import IdentifiedAuditEvent, build_grounded_graph
from attackweaver.resource_monitor import ResourcePolicy, StageResourceBook


def _embedder(query, provenance):
    config = TransEConfig(
        embedding_dim=8,
        learning_rate=0.01,
        epochs=1,
        batch_size=2,
        margin=1.0,
        negatives_per_positive=1,
        p_norm=1,
        seed=7,
        weight_decay=0.0,
        normalize_entities=True,
        corrupt_head_probability=0.5,
        init_bound=0.1,
    )
    embedder = TransEEmbedder(config)
    embedder.fit(query.triples + provenance.triples)
    return embedder


def _one_community(graph, config):
    return PartitionResult(
        communities=(frozenset(node.id for node in graph.nodes),),
        gamma=config.gamma,
        seed=config.seed,
        weighted_edges=tuple(),
    )


def test_hunt_runs_partition_match_and_global_grounded_reasoning() -> None:
    events = (
        IdentifiedAuditEvent(
            "event-1", "browser", "PROCESS", "payload", "FILE", "write", 1
        ),
    )
    provenance = build_grounded_graph(events)
    query = provenance.graph
    embedder = _embedder(query, provenance.graph)
    torch.manual_seed(11)
    matcher = AttackWeaverMatcher(
        8, 8, MatchingConfig(match_threshold=1e-6)
    ).eval()
    pipeline = AttackWeaverPipeline(
        embedder=embedder,
        matcher=matcher,
        partition_config=PartitionConfig(seed=13),
        reasoning_backend=DeterministicScoreBackend(("WRITE",)),
        partitioner=_one_community,
        asset_sha256={"matcher": "a" * 64},
    )

    result = pipeline.hunt("The browser writes a payload.", query, events)

    assert result.matched_community_ids == (0,)
    assert result.reasoning is not None
    assert result.reasoning.termination == "covered"
    assert result.attack_event_ids == ("event-1",)
    assert result.observed_event_count == 1
    assert result.communities[0].raw_event_ids == ("event-1",)
    assert result.manifest.asset_sha256 == {"matcher": "a" * 64}
    assert len(result.manifest.query_fingerprint) == 64
    assert len(result.manifest.provenance_fingerprint) == 64
    payload = _hunt_payload(result)
    assert payload["attack_event_ids"] == ["event-1"]
    assert payload["reasoning"]["termination"] == "covered"
    assert payload["partition"]["communities"] == [
        ["file:payload", "process:browser"]
    ]


def test_hunt_validates_asset_hashes_and_requires_eval_mode() -> None:
    event = IdentifiedAuditEvent(
        "event-1", "p", "PROCESS", "f", "FILE", "write", 1
    )
    graph = build_grounded_graph((event,)).graph
    embedder = _embedder(graph, graph)
    matcher = AttackWeaverMatcher(8, 8, MatchingConfig())
    with pytest.raises(ValueError, match="evaluation mode"):
        AttackWeaverPipeline(
            embedder=embedder,
            matcher=matcher,
            partition_config=PartitionConfig(seed=1),
        )

    matcher.eval()
    with pytest.raises(ValueError, match="SHA-256"):
        AttackWeaverPipeline(
            embedder=embedder,
            matcher=matcher,
            partition_config=PartitionConfig(seed=1),
            asset_sha256={"matcher": "bad"},
        )


def test_hunt_records_resources_for_each_paper_stage() -> None:
    events = (
        IdentifiedAuditEvent(
            "event-1", "browser", "PROCESS", "payload", "FILE", "write", 1
        ),
    )
    graph = build_grounded_graph(events).graph
    embedder = _embedder(graph, graph)
    matcher = AttackWeaverMatcher(
        8, 8, MatchingConfig(match_threshold=1e-6)
    ).eval()
    pipeline = AttackWeaverPipeline(
        embedder=embedder,
        matcher=matcher,
        partition_config=PartitionConfig(seed=13),
        reasoning_backend=DeterministicScoreBackend(("WRITE",)),
        partitioner=_one_community,
    )
    resources = StageResourceBook(
        ResourcePolicy(host="disabled", gpu="disabled", nvidia_smi="disabled")
    )

    result = pipeline.hunt(
        "The browser writes a payload.",
        graph,
        events,
        stage_resource_book=resources,
    )

    assert tuple(result.stage_resources) == (
        "graph_preparation",
        "partition",
        "reconstruction",
        "search",
    )
    assert result.stage_resources == resources.to_dict()
    assert all(
        snapshot["elapsed_seconds"] >= 0
        for snapshot in result.stage_resources.values()
    )
