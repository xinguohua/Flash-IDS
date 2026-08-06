from dataclasses import FrozenInstanceError

import pytest

from attackweaver.graph import (
    AuditEvent,
    CausalDirection,
    EntityType,
    GraphBuildConfig,
    build_canonical_graph,
    canonical_entity_type,
    stable_entity_id,
)


def test_type_direction_deduplication_and_scalar_relation_contract() -> None:
    events = [
        AuditEvent("p1", "SUBJECT_PROCESS", "f1", "FILE_OBJECT_FILE", "write", 20),
        AuditEvent("p1", "PROCESS", "f1", "FILE", "EVENT_WRITE", 10),
        AuditEvent("p1", "PROCESS", "f1", "FILE", "delete", 30),
        AuditEvent("p1", "PROCESS", "f1", "FILE", "read", 40),
        AuditEvent("p1", "PROCESS", "s1", "NETFLOW_OBJECT", "send", 50),
        AuditEvent("p1", "PROCESS", "s1", "FLOW", "recv", 60),
        AuditEvent("same", "PROCESS", "same", "PROCESS", "clone", 70),
        AuditEvent("p2", "PROCESS", "cache", "FILE", "log_cleanup", 80),
    ]
    config = GraphBuildConfig(
        namespace="scene-a",
        maintenance_relations=frozenset({"log_cleanup"}),
        relation_directions={
            **GraphBuildConfig().relation_directions,
            "LOG_CLEANUP": CausalDirection.ACTOR_TO_OBJECT,
        },
    )
    graph = build_canonical_graph(events, config)

    process = stable_entity_id("p1", EntityType.PROCESS, "scene-a")
    file_node = stable_entity_id("f1", EntityType.FILE, "scene-a")
    socket = stable_entity_id("s1", EntityType.SOCKET, "scene-a")
    edges = {(edge.head, edge.relation, edge.tail): edge for edge in graph.edges}

    write = edges[(process, "WRITE", file_node)]
    assert write.count == 2
    assert write.first_timestamp == 10
    assert write.last_timestamp == 20
    assert (process, "DELETE", file_node) in edges
    assert (file_node, "READ", process) in edges
    assert (process, "SEND", socket) in edges
    assert (socket, "RECV", process) in edges
    assert all(isinstance(edge.relation, str) for edge in graph.edges)
    assert all(edge.head != edge.tail for edge in graph.edges)
    assert all(edge.relation != "LOG_CLEANUP" for edge in graph.edges)

    # Construction is independent of input order, set/hash order, and duplicates.
    assert graph == build_canonical_graph(reversed(events), config)
    with pytest.raises(FrozenInstanceError):
        write.count = 3


def test_canonical_types_and_ids_are_dataset_independent_and_collision_safe() -> None:
    assert canonical_entity_type("SUBJECT_PROCESS") is EntityType.PROCESS
    assert canonical_entity_type("FILE_OBJECT_BLOCK") is EntityType.FILE
    assert canonical_entity_type("NetFlowObject") is EntityType.SOCKET
    assert canonical_entity_type("FILE_OBJECT_UNIX_SOCKET") is EntityType.SOCKET
    assert stable_entity_id("x:y", "PROCESS") != stable_entity_id("x:y", "FILE")
    assert "%3A" in stable_entity_id("x:y", "PROCESS")


def test_unknown_direction_requires_an_explicit_policy() -> None:
    event = AuditEvent("p", "PROCESS", "f", "FILE", "custom_action", 1)
    with pytest.raises(ValueError, match="no causal direction"):
        build_canonical_graph([event])

    graph = build_canonical_graph(
        [event],
        GraphBuildConfig(default_direction=CausalDirection.ACTOR_TO_OBJECT),
    )
    assert graph.edges[0].relation == "CUSTOM_ACTION"
