from dataclasses import FrozenInstanceError

import pytest

from attackweaver.graph import CanonicalEdge, CanonicalGraph, CanonicalNode, EntityType
from attackweaver.simplification import (
    SimplificationConfig,
    simplify_graph,
    structural_hash_manifest,
)


def _node(node_id: str, kind: EntityType) -> CanonicalNode:
    return CanonicalNode(node_id, kind, node_id)


def _main_graph(*, reverse: bool = False) -> CanonicalGraph:
    nodes = [
        _node("p1", EntityType.PROCESS),
        _node("p2", EntityType.PROCESS),
        _node("f", EntityType.FILE),
        _node("cache", EntityType.FILE),
        _node("isolated", EntityType.SOCKET),
    ]
    edges = [
        CanonicalEdge("p1", "WRITE", "f", 1, 10, 10),
        CanonicalEdge("p2", "WRITE", "f", 1, 5, 5),
        CanonicalEdge("cache", "READ", "p1", 1, 1, 1),
        CanonicalEdge("p1", "HEARTBEAT", "f", 1, 2, 2),
        CanonicalEdge("p1", "CLONE", "p1", 1, 3, 3),
    ]
    if reverse:
        nodes.reverse()
        edges.reverse()
    return CanonicalGraph(tuple(nodes), tuple(edges))


def test_complete_simplification_is_deterministic_and_auditable() -> None:
    config = SimplificationConfig(maintenance_relations=frozenset({"heartbeat"}))
    attributes = {
        "p1": {"role": "worker", "pid": 10},
        "p2": {"pid": 5, "role": "worker"},
        "cache": {"initialization": True},
    }
    first = simplify_graph(_main_graph(), config, node_attributes=attributes)
    second = simplify_graph(
        _main_graph(reverse=True), config, node_attributes=attributes
    )

    assert first.graph == second.graph
    assert first.manifest.to_dict() == second.manifest.to_dict()
    assert {node.id for node in first.graph.nodes} == {"p2", "f"}
    assert first.graph.edges == (
        CanonicalEdge("p2", "WRITE", "f", 2, 5, 10),
    )

    manifest = first.manifest
    assert manifest.maintenance_edges_removed == 1
    assert manifest.self_loops_removed == 1
    assert manifest.incident_edges_removed == 1
    assert manifest.parallel_edges_collapsed == 1
    assert manifest.representative_by_node == {"f": "f", "p1": "p2", "p2": "p2"}
    assert manifest.node_merges[0].representative == "p2"
    assert manifest.node_merges[0].members == ("p1", "p2")
    assert {(item.node_id, item.reason) for item in manifest.removed_nodes} == {
        ("cache", "read_only_initialization"),
        ("isolated", "isolated"),
    }
    assert len(manifest.structural_hashes.graph_hash) == 64
    assert "true" in manifest.initialization_attribute_values["initialization"]
    assert (
        manifest.to_dict()["read_only_initialization_policy"]["lifecycle_phase"]
        == ["boot", "initialization", "startup"]
    )
    with pytest.raises(FrozenInstanceError):
        manifest.input_node_count = 0


def test_nonminor_attributes_and_neighbor_identity_block_functional_merge() -> None:
    nodes = (
        _node("p1", EntityType.PROCESS),
        _node("p2", EntityType.PROCESS),
        _node("f1", EntityType.FILE),
        _node("f2", EntityType.FILE),
    )
    graph = CanonicalGraph(
        nodes,
        (
            CanonicalEdge("p1", "WRITE", "f1"),
            CanonicalEdge("p2", "WRITE", "f2"),
        ),
    )
    result = simplify_graph(
        graph,
        SimplificationConfig(remove_read_only_initialization=False),
        node_attributes={"p1": {"role": "a"}, "p2": {"role": "b"}},
    )
    assert not result.manifest.node_merges
    assert set(result.manifest.representative_by_node) == {"p1", "p2", "f1", "f2"}


def test_protected_read_only_and_isolated_nodes_are_retained() -> None:
    graph = CanonicalGraph(
        (
            _node("cache", EntityType.FILE),
            _node("p", EntityType.PROCESS),
            _node("anchor", EntityType.SOCKET),
        ),
        (CanonicalEdge("cache", "READ", "p"),),
    )
    result = simplify_graph(
        graph,
        SimplificationConfig(protected_node_ids=frozenset({"cache", "anchor"})),
    )
    assert {node.id for node in result.graph.nodes} == {"cache", "p", "anchor"}
    assert not result.manifest.removed_nodes


def test_read_only_node_requires_explicit_initialization_attribute() -> None:
    graph = CanonicalGraph(
        (
            _node("ordinary", EntityType.FILE),
            _node("p", EntityType.PROCESS),
        ),
        (CanonicalEdge("ordinary", "READ", "p"),),
    )
    config = SimplificationConfig(protected_node_ids=frozenset({"p"}))
    ordinary = simplify_graph(graph, config)
    assert {node.id for node in ordinary.graph.nodes} == {"ordinary", "p"}

    initialization = simplify_graph(
        graph,
        config,
        node_attributes={"ordinary": {"lifecycle_phase": "startup"}},
    )
    assert {node.id for node in initialization.graph.nodes} == {"p"}
    assert initialization.manifest.removed_nodes[0].reason == "read_only_initialization"


def test_exact_isomorphic_weak_components_are_compressed_to_earliest() -> None:
    graph = CanonicalGraph(
        (
            _node("pa", EntityType.PROCESS),
            _node("fa", EntityType.FILE),
            _node("pb", EntityType.PROCESS),
            _node("fb", EntityType.FILE),
        ),
        (
            CanonicalEdge("pa", "WRITE", "fa", 1, 10, 10),
            CanonicalEdge("pb", "WRITE", "fb", 1, 1, 1),
        ),
    )
    result = simplify_graph(
        graph,
        SimplificationConfig(remove_read_only_initialization=False),
    )
    assert {node.id for node in result.graph.nodes} == {"pb", "fb"}
    assert result.graph.edges == (
        CanonicalEdge("pb", "WRITE", "fb", 2, 1, 10),
    )
    assert result.manifest.representative_by_node == {
        "fa": "fb",
        "fb": "fb",
        "pa": "pb",
        "pb": "pb",
    }
    merge = result.manifest.component_merges[0]
    assert merge.representative_nodes == ("fb", "pb")
    assert merge.merged_components == (("fa", "pa"),)
    assert merge.representative_by_node == {"fa": "fb", "pa": "pb"}
    assert not result.manifest.component_hash_checks[0].collision_detected


def test_component_attribute_difference_prevents_compression() -> None:
    graph = CanonicalGraph(
        (
            _node("pa", EntityType.PROCESS),
            _node("fa", EntityType.FILE),
            _node("pb", EntityType.PROCESS),
            _node("fb", EntityType.FILE),
        ),
        (
            CanonicalEdge("pa", "WRITE", "fa"),
            CanonicalEdge("pb", "WRITE", "fb"),
        ),
    )
    result = simplify_graph(
        graph,
        SimplificationConfig(remove_read_only_initialization=False),
        node_attributes={"fa": {"path": "/a"}, "fb": {"path": "/b"}},
    )
    assert len(result.graph.nodes) == 4
    assert not result.manifest.component_merges

    disabled = simplify_graph(
        CanonicalGraph(
            graph.nodes,
            (
                CanonicalEdge("pa", "WRITE", "fa"),
                CanonicalEdge("pb", "WRITE", "fb"),
            ),
        ),
        SimplificationConfig(
            remove_read_only_initialization=False,
            compress_isomorphic_components=False,
        ),
    )
    assert len(disabled.graph.nodes) == 4
    assert not disabled.manifest.component_merges


def test_component_hash_collision_never_bypasses_exact_isomorphism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import attackweaver.simplification as module

    graph = CanonicalGraph(
        (
            _node("pa", EntityType.PROCESS),
            _node("fa", EntityType.FILE),
            _node("pb", EntityType.PROCESS),
            _node("fb", EntityType.FILE),
        ),
        (
            CanonicalEdge("pa", "WRITE", "fa"),
            CanonicalEdge("pb", "DELETE", "fb"),
        ),
    )
    monkeypatch.setattr(module, "_digest", lambda payload: "0" * 64)
    result = simplify_graph(
        graph,
        SimplificationConfig(remove_read_only_initialization=False),
    )
    assert len(result.graph.nodes) == 4
    assert not result.manifest.component_merges
    assert len(result.manifest.component_hash_checks) == 1
    assert result.manifest.component_hash_checks[0].collision_detected


def test_structural_hashes_verify_true_equivalence() -> None:
    graph = CanonicalGraph(
        (
            _node("left", EntityType.FILE),
            _node("right", EntityType.FILE),
        ),
        tuple(),
    )
    manifest = structural_hash_manifest(graph, iterations=2)
    assert manifest.node_hashes["left"] == manifest.node_hashes["right"]
    assert len(manifest.collision_checks) == 1
    assert manifest.collision_checks[0].verified_equivalent
    assert manifest.rejected_collision_count == 0


def test_structural_hash_collision_is_detected_by_exact_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import attackweaver.simplification as module

    graph = CanonicalGraph(
        (
            _node("p", EntityType.PROCESS),
            _node("f", EntityType.FILE),
        ),
        (CanonicalEdge("p", "WRITE", "f"),),
    )
    monkeypatch.setattr(module, "_digest", lambda payload: "0" * 64)
    manifest = structural_hash_manifest(graph, iterations=1)
    assert manifest.rejected_collision_count == 1
    check = manifest.collision_checks[0]
    assert not check.verified_equivalent
    assert check.exact_signature_groups == (("f",), ("p",))


def test_invalid_policy_and_attribute_inputs_fail_closed() -> None:
    graph = CanonicalGraph((_node("p", EntityType.PROCESS),), tuple())
    with pytest.raises(ValueError, match="cannot be empty"):
        SimplificationConfig(read_only_initialization_relations=frozenset())
    with pytest.raises(ValueError, match="initialization_attribute_values"):
        SimplificationConfig(initialization_attribute_values={})
    with pytest.raises(ValueError, match="outside the graph"):
        simplify_graph(graph, node_attributes={"unknown": {}})
    with pytest.raises(ValueError, match="outside the graph"):
        simplify_graph(
            graph,
            SimplificationConfig(protected_node_ids=frozenset({"unknown"})),
        )
    with pytest.raises(ValueError, match="JSON-serializable"):
        structural_hash_manifest(graph, node_attributes={"p": {"bad": object()}})

    serialized = SimplificationConfig().to_dict()
    assert serialized["compress_isomorphic_components"] is True
    assert serialized["initialization_attribute_values"]["initialization"] == [
        "1",
        "true",
        "yes",
    ]
