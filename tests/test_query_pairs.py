import hashlib
import json

import pytest

from attackweaver.graph import (
    CanonicalEdge,
    CanonicalGraph,
    CanonicalNode,
    CanonicalTriple,
    EntityType,
)
from attackweaver.pairs import (
    BFSSubgraphConfig,
    GraphPairArtifact,
    GraphPairManifest,
    ReportContainmentConfig,
    VF2LabelConfig,
    build_benign_graph_pair,
    build_report_graph_pair,
    sample_connected_bfs_subgraph,
    vf2_subgraph_label,
)
from attackweaver.query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_sha256,
    compute_review_consensus_sha256,
)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _node(node_id: str, kind: EntityType) -> CanonicalNode:
    return CanonicalNode(id=node_id, type=kind, raw_id=node_id)


def _graph(
    nodes: list[tuple[str, EntityType]], edges: list[tuple[str, str, str]]
) -> CanonicalGraph:
    return CanonicalGraph(
        nodes=tuple(sorted((_node(node_id, kind) for node_id, kind in nodes), key=lambda n: n.id)),
        edges=tuple(
            sorted(
                (
                    CanonicalEdge(head=head, relation=relation, tail=tail)
                    for head, relation, tail in edges
                ),
                key=lambda edge: (edge.head, edge.relation, edge.tail),
            )
        ),
    )


@pytest.fixture
def query_graph() -> CanonicalGraph:
    return _graph(
        [("q-process", EntityType.PROCESS), ("q-file", EntityType.FILE)],
        [("q-process", "WRITE", "q-file")],
    )


@pytest.fixture
def attack_graph() -> CanonicalGraph:
    return _graph(
        [
            ("a", EntityType.PROCESS),
            ("b", EntityType.FILE),
            ("c", EntityType.PROCESS),
            ("d", EntityType.SOCKET),
            ("x", EntityType.PROCESS),
            ("y", EntityType.FILE),
        ],
        [
            ("a", "WRITE", "b"),
            ("b", "READ", "c"),
            ("c", "CONNECT", "d"),
            ("x", "DELETE", "y"),
        ],
    )


def _query_artifact(
    query_graph: CanonicalGraph,
    *,
    attack_nodes: tuple[str, ...] = ("a", "b"),
    attack_edges: tuple[CanonicalTriple, ...] = (
        CanonicalTriple("a", "WRITE", "b"),
    ),
) -> QueryGraphArtifact:
    report_hash = _sha("report bytes")
    audit_hash = _sha("audit bytes")
    extracted_hash = _sha("unrefined extractor graph")
    verified_hash = canonical_graph_sha256(query_graph)
    consensus = compute_review_consensus_sha256(
        approved=True,
        report_source_id="report-trace-01",
        report_sha256=report_hash,
        audit_source_id="trace-attack-window-01",
        audit_sha256=audit_hash,
        extracted_query_sha256=extracted_hash,
        verified_query_sha256=verified_hash,
        attack_node_ids=attack_nodes,
        attack_edges=attack_edges,
    )
    reviews = []
    for reviewer_index in (3, 1, 2):
        reviews.append(
            ExpertReviewRecord(
                reviewer_id=f"reviewer-{reviewer_index}",
                reviewer_role="doctoral_researcher_in_system_security",
                independent_review_sha256=_sha(
                    f"independent signed review {reviewer_index}"
                ),
                report_source_id="report-trace-01",
                report_sha256=report_hash,
                audit_source_id="trace-attack-window-01",
                audit_sha256=audit_hash,
                extracted_query_sha256=extracted_hash,
                verified_query_sha256=verified_hash,
                attack_node_ids=attack_nodes,
                attack_edges=attack_edges,
                consensus_approved=True,
                consensus_sha256=consensus,
            )
        )
    return QueryGraphArtifact(
        artifact_id="query-trace-01",
        report_source_id="report-trace-01",
        report_sha256=report_hash,
        audit_source_id="trace-attack-window-01",
        audit_sha256=audit_hash,
        extractor_name="Extractor",
        extractor_version="immutable-release-id",
        extractor_config_sha256=_sha("extractor config"),
        extracted_query_sha256=extracted_hash,
        graph=query_graph,
        reviews=tuple(reviews),
    )


def _bfs(
    size: int,
    seed: int,
    start: str,
    traversal: str = "weak",
) -> BFSSubgraphConfig:
    return BFSSubgraphConfig(
        target_size=size,
        seed=seed,
        start_node_id=start,
        traversal=traversal,
        neighbor_order="seeded",
        edge_policy="induced",
    )


def _vf2(semantics: str = "induced") -> VF2LabelConfig:
    return VF2LabelConfig(
        subgraph_semantics=semantics,
        node_label="type",
        edge_label="relation",
        respect_direction=True,
    )


def test_query_artifact_requires_three_distinct_human_records_and_round_trips(
    query_graph: CanonicalGraph,
) -> None:
    artifact = _query_artifact(query_graph)
    assert [record.reviewer_id for record in artifact.reviews] == [
        "reviewer-1",
        "reviewer-2",
        "reviewer-3",
    ]
    encoded = artifact.to_json()
    assert QueryGraphArtifact.from_json(encoded) == artifact
    assert json.loads(encoded)["artifact_sha256"] == artifact.artifact_sha256

    payload = json.loads(encoded)
    payload["graph"]["edges"][0]["relation"] = "READ"
    with pytest.raises(ValueError):
        QueryGraphArtifact.from_dict(payload)

    with pytest.raises(ValueError, match="exactly three"):
        QueryGraphArtifact(
            artifact_id=artifact.artifact_id,
            report_source_id=artifact.report_source_id,
            report_sha256=artifact.report_sha256,
            audit_source_id=artifact.audit_source_id,
            audit_sha256=artifact.audit_sha256,
            extractor_name=artifact.extractor_name,
            extractor_version=artifact.extractor_version,
            extractor_config_sha256=artifact.extractor_config_sha256,
            extracted_query_sha256=artifact.extracted_query_sha256,
            graph=artifact.graph,
            reviews=artifact.reviews[:2],
        )


def test_review_consensus_hash_and_declared_reviewer_role_are_fail_closed(
    query_graph: CanonicalGraph,
) -> None:
    artifact = _query_artifact(query_graph)
    row = artifact.reviews[0]
    with pytest.raises(ValueError, match="consensus_sha256"):
        ExpertReviewRecord(
            reviewer_id="new-reviewer",
            reviewer_role=row.reviewer_role,
            independent_review_sha256=_sha("new independent review"),
            report_source_id=row.report_source_id,
            report_sha256=row.report_sha256,
            audit_source_id=row.audit_source_id,
            audit_sha256=row.audit_sha256,
            extracted_query_sha256=row.extracted_query_sha256,
            verified_query_sha256=row.verified_query_sha256,
            attack_node_ids=row.attack_node_ids,
            attack_edges=row.attack_edges,
            consensus_approved=row.consensus_approved,
            consensus_sha256=_sha("wrong consensus"),
        )
    with pytest.raises(ValueError, match="reviewer_role"):
        ExpertReviewRecord(
            reviewer_id="new-reviewer",
            reviewer_role="unspecified",
            independent_review_sha256=_sha("new independent review"),
            report_source_id=row.report_source_id,
            report_sha256=row.report_sha256,
            audit_source_id=row.audit_source_id,
            audit_sha256=row.audit_sha256,
            extracted_query_sha256=row.extracted_query_sha256,
            verified_query_sha256=row.verified_query_sha256,
            attack_node_ids=row.attack_node_ids,
            attack_edges=row.attack_edges,
            consensus_approved=row.consensus_approved,
            consensus_sha256=row.consensus_sha256,
        )


def test_bfs_sampling_is_exact_connected_deterministic_and_explicit(
    attack_graph: CanonicalGraph,
) -> None:
    config = BFSSubgraphConfig(
        target_size=4,
        seed=17,
        start_node_id=None,
        traversal="weak",
        neighbor_order="seeded",
        edge_policy="induced",
    )
    first = sample_connected_bfs_subgraph(attack_graph, config)
    second = sample_connected_bfs_subgraph(attack_graph, config)
    assert first == second
    assert len(first.nodes) == 4
    assert len({node.id for node in first.nodes}) == 4
    assert config.config_sha256 == BFSSubgraphConfig.from_dict(config.to_dict()).config_sha256

    with pytest.raises(ValueError, match="cannot reach"):
        sample_connected_bfs_subgraph(attack_graph, _bfs(2, 9, "d", "out"))
    with pytest.raises(ValueError, match="positive integer"):
        BFSSubgraphConfig(
            target_size=True,
            seed=0,
            start_node_id=None,
            traversal="weak",
            neighbor_order="lexicographic",
            edge_policy="induced",
        )


def test_vf2_uses_node_type_edge_type_direction_and_explicit_semantics() -> None:
    query = _graph(
        [("qp", EntityType.PROCESS), ("qf", EntityType.FILE)],
        [("qp", "WRITE", "qf")],
    )
    matching = _graph(
        [("p", EntityType.PROCESS), ("f", EntityType.FILE)],
        [("p", "WRITE", "f")],
    )
    wrong_direction = _graph(
        [("p", EntityType.PROCESS), ("f", EntityType.FILE)],
        [("f", "WRITE", "p")],
    )
    wrong_relation = _graph(
        [("p", EntityType.PROCESS), ("f", EntityType.FILE)],
        [("p", "READ", "f")],
    )
    wrong_type = _graph(
        [("p", EntityType.PROCESS), ("s", EntityType.SOCKET)],
        [("p", "WRITE", "s")],
    )
    assert vf2_subgraph_label(query, matching, _vf2()) is True
    assert vf2_subgraph_label(query, wrong_direction, _vf2()) is False
    assert vf2_subgraph_label(query, wrong_relation, _vf2()) is False
    assert vf2_subgraph_label(query, wrong_type, _vf2()) is False

    candidate_with_extra_edge = _graph(
        [("p", EntityType.PROCESS), ("f", EntityType.FILE)],
        [("p", "DELETE", "f"), ("p", "WRITE", "f")],
    )
    assert vf2_subgraph_label(query, candidate_with_extra_edge, _vf2("induced")) is False
    assert vf2_subgraph_label(query, candidate_with_extra_edge, _vf2("monomorphic")) is True


def test_benign_pairs_are_independently_sampled_vf2_labeled_and_manifested(
    attack_graph: CanonicalGraph,
) -> None:
    positive = build_benign_graph_pair(
        pair_id="benign-positive-01",
        query_source_graph=attack_graph,
        query_source_id="benign-window-query",
        query_source_sha256=_sha("query benign raw bytes"),
        candidate_source_graph=attack_graph,
        candidate_source_id="benign-window-candidate",
        candidate_source_sha256=_sha("candidate benign raw bytes"),
        query_sampling=_bfs(2, 1, "a"),
        candidate_sampling=_bfs(4, 2, "a"),
        labeling=_vf2(),
    )
    assert positive.manifest.label is True
    assert positive.manifest.query_config_sha256 == _bfs(2, 1, "a").config_sha256
    assert GraphPairArtifact.from_dict(positive.to_dict()) == positive
    assert GraphPairManifest.from_dict(positive.manifest.to_dict()) == positive.manifest

    negative = build_benign_graph_pair(
        pair_id="benign-negative-01",
        query_source_graph=attack_graph,
        query_source_id="benign-window-query",
        query_source_sha256=_sha("query benign raw bytes"),
        candidate_source_graph=attack_graph,
        candidate_source_id="benign-window-candidate",
        candidate_source_sha256=_sha("candidate benign raw bytes"),
        query_sampling=_bfs(2, 1, "a"),
        candidate_sampling=_bfs(2, 2, "x"),
        labeling=_vf2(),
    )
    assert negative.manifest.label is False
    assert negative.manifest.query_artifact_sha256 is None


def test_report_pairs_use_consensus_ground_truth_and_never_synthesize_reviews(
    query_graph: CanonicalGraph, attack_graph: CanonicalGraph
) -> None:
    artifact = _query_artifact(query_graph)
    label_config = ReportContainmentConfig(
        containment_rule="all_annotated_nodes_and_edges",
        require_review_source_match=True,
    )
    positive = build_report_graph_pair(
        pair_id="report-positive-01",
        query_artifact=artifact,
        attack_source_graph=attack_graph,
        attack_source_id=artifact.audit_source_id,
        attack_source_sha256=artifact.audit_sha256,
        candidate_sampling=_bfs(4, 7, "a"),
        labeling=label_config,
    )
    assert positive.manifest.label is True
    assert positive.manifest.review_consensus_sha256 == artifact.consensus_sha256
    assert positive.manifest.query_artifact_sha256 == artifact.artifact_sha256

    negative = build_report_graph_pair(
        pair_id="report-negative-01",
        query_artifact=artifact,
        attack_source_graph=attack_graph,
        attack_source_id=artifact.audit_source_id,
        attack_source_sha256=artifact.audit_sha256,
        candidate_sampling=_bfs(2, 8, "x"),
        labeling=label_config,
    )
    assert negative.manifest.label is False

    with pytest.raises(ValueError, match="three-reviewer"):
        build_report_graph_pair(
            pair_id="wrong-source",
            query_artifact=artifact,
            attack_source_graph=attack_graph,
            attack_source_id=artifact.audit_source_id,
            attack_source_sha256=_sha("different audit bytes"),
            candidate_sampling=_bfs(2, 8, "x"),
            labeling=label_config,
        )

    ungrounded_graph = _graph(
        [("a", EntityType.PROCESS), ("b", EntityType.FILE)],
        [("a", "DELETE", "b")],
    )
    with pytest.raises(ValueError, match="not grounded"):
        build_report_graph_pair(
            pair_id="ungrounded-annotation",
            query_artifact=artifact,
            attack_source_graph=ungrounded_graph,
            attack_source_id=artifact.audit_source_id,
            attack_source_sha256=artifact.audit_sha256,
            candidate_sampling=_bfs(2, 8, "a"),
            labeling=label_config,
        )
