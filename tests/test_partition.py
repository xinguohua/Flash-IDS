from math import isclose

import pytest

from attackweaver.config import PartitionConfig
from attackweaver.graph import AuditEvent, build_canonical_graph
import attackweaver.partition as partition_module
from attackweaver.partition import (
    partition_graph,
    process_process_weight,
    process_resource_classes,
    process_resource_weight,
)


def test_process_process_weight_matches_four_thirds_paper_example() -> None:
    lineage = {
        "p0": {"p1"},
        "p1": {"p2"},
        "p2": {"p4"},
        "p4": set(),
    }
    accesses = {"p0": {"file"}, "p1": set(), "p2": set(), "p4": {"file"}}
    assert isclose(
        process_process_weight("p1", "p2", lineage, accesses),
        4.0 / 3.0,
    )


def test_process_resource_weight_matches_five_thirds_paper_example() -> None:
    # p1 and p2 share root ancestry; p0 and p1 share another resource. The
    # transitive behavioral type is therefore {p0, p1, p2}; p3 is separate.
    lineage = {"root": {"p1", "p2"}, "p0": set(), "p1": set(), "p2": set(), "p3": set()}
    accesses = {
        "p0": {"file", "other"},
        "p1": {"file", "other"},
        "p2": {"file"},
        "p3": {"file"},
    }
    classes = process_resource_classes("file", lineage, accesses)
    assert frozenset({"p0", "p1", "p2"}) in classes
    assert frozenset({"p3"}) in classes
    assert isclose(
        process_resource_weight("p1", "file", lineage, accesses),
        5.0 / 3.0,
    )
    assert isclose(process_resource_weight("p3", "file", lineage, accesses), 1.0)


def _partition_graph_fixture():
    return build_canonical_graph(
        [
            AuditEvent("p0", "PROCESS", "p1", "PROCESS", "fork", 1),
            AuditEvent("p0", "PROCESS", "f", "FILE", "write", 2),
            AuditEvent("p1", "PROCESS", "f", "FILE", "read", 3),
            # This pruned self-loop still contributes an explicit isolated node.
            AuditEvent("isolated", "PROCESS", "isolated", "PROCESS", "clone", 4),
        ]
    )


def test_partition_passes_gamma_and_preserves_complete_disjoint_coverage(monkeypatch) -> None:
    graph = _partition_graph_fixture()
    observed = {}

    def fake_leiden(node_ids, edges, gamma, seed):
        observed.update(node_ids=tuple(node_ids), gamma=gamma, seed=seed)
        # Keep the final stable ID as a singleton to assert it is not filtered.
        return tuple(0 if index < len(node_ids) - 1 else 1 for index in range(len(node_ids)))

    monkeypatch.setattr(partition_module, "_leiden_membership", fake_leiden)
    config = PartitionConfig(gamma=1.7, seed=23)
    result = partition_graph(graph, config)

    assert observed["gamma"] == 1.7
    assert observed["seed"] == 23
    flattened = [node for community in result.communities for node in community]
    assert set(flattened) == {node.id for node in graph.nodes}
    assert len(flattened) == len(set(flattened))
    assert any(len(community) == 1 for community in result.communities)
    assert result.gamma == config.gamma


def test_real_leiden_is_seed_deterministic_when_igraph_is_available() -> None:
    pytest.importorskip("igraph")
    graph = _partition_graph_fixture()
    config = PartitionConfig(gamma=1.0, seed=8)
    first = partition_graph(graph, config)
    second = partition_graph(graph, config)
    assert first.communities == second.communities
    assert set(first.membership) == {node.id for node in graph.nodes}
