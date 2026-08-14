import hashlib
import json

import pytest

from attackweaver.cli import _load_query_perturbation
from attackweaver.graph import (
    CanonicalEdge,
    CanonicalGraph,
    CanonicalNode,
    EntityType,
)
from attackweaver.perturbations import (
    GraphPerturbationResult,
    apply_benign_camouflage,
    apply_ioc_dilution,
    benign_camouflage_manifest,
    derive_attack_neighborhood_camouflage_pool,
    graph_edge_identifier_map,
    graph_edge_identifiers,
    ioc_dilution_manifest,
    standard_benign_camouflage_manifests,
    standard_ioc_dilution_manifests,
    verify_graph_perturbation,
    verify_manifest,
    write_manifest,
)
from attackweaver.query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_sha256,
    compute_review_consensus_sha256,
)


def _ids(prefix):
    return [f"{prefix}-{index}" for index in range(10)]


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _chain_graph(prefix, edge_count, relation="READ"):
    nodes = tuple(
        CanonicalNode(
            id=f"{prefix}-node-{index}",
            type=EntityType.PROCESS if index % 2 == 0 else EntityType.FILE,
            raw_id=f"{prefix}-raw-{index}",
            namespace=prefix,
        )
        for index in range(edge_count + 1)
    )
    edges = tuple(
        CanonicalEdge(
            head=nodes[index].id,
            relation=relation if index % 2 == 0 else "WRITE",
            tail=nodes[index + 1].id,
            count=index + 1,
            first_timestamp=1000 + index,
            last_timestamp=2000 + index,
        )
        for index in range(edge_count)
    )
    return CanonicalGraph(nodes=nodes, edges=edges)


def _query_artifact(graph):
    report_hash = _sha("perturbation report")
    audit_hash = _sha("perturbation audit")
    extracted_hash = _sha("perturbation extracted query")
    verified_hash = canonical_graph_sha256(graph)
    attack_node_ids = tuple(node.id for node in graph.nodes)
    attack_edges = tuple(edge.triple for edge in graph.edges)
    consensus_hash = compute_review_consensus_sha256(
        approved=True,
        report_source_id="perturbation-report",
        report_sha256=report_hash,
        audit_source_id="perturbation-audit",
        audit_sha256=audit_hash,
        extracted_query_sha256=extracted_hash,
        verified_query_sha256=verified_hash,
        attack_node_ids=attack_node_ids,
        attack_edges=attack_edges,
    )
    reviews = tuple(
        ExpertReviewRecord(
            reviewer_id=f"reviewer-{index}",
            reviewer_role="doctoral_researcher_in_system_security",
            independent_review_sha256=_sha(f"independent review {index}"),
            report_source_id="perturbation-report",
            report_sha256=report_hash,
            audit_source_id="perturbation-audit",
            audit_sha256=audit_hash,
            extracted_query_sha256=extracted_hash,
            verified_query_sha256=verified_hash,
            attack_node_ids=attack_node_ids,
            attack_edges=attack_edges,
            consensus_approved=True,
            consensus_sha256=consensus_hash,
        )
        for index in range(1, 4)
    )
    return QueryGraphArtifact(
        artifact_id="perturbation-query",
        report_source_id="perturbation-report",
        report_sha256=report_hash,
        audit_source_id="perturbation-audit",
        audit_sha256=audit_hash,
        extractor_name="test-extractor",
        extractor_version="immutable-v1",
        extractor_config_sha256=_sha("perturbation extractor config"),
        extracted_query_sha256=extracted_hash,
        graph=graph,
        reviews=reviews,
    )


@pytest.mark.parametrize(
    "builder,kind,action",
    [
        (benign_camouflage_manifest, "benign_camouflage", "inject"),
        (ioc_dilution_manifest, "ioc_dilution", "mask"),
    ],
)
@pytest.mark.parametrize("percentage,count", [(30, 3), (50, 5)])
def test_paper_aligned_manifest_counts(builder, kind, action, percentage, count):
    manifest = builder(_ids(kind), percentage=percentage, seed=7)
    assert manifest.kind == kind
    assert manifest.action == action
    assert manifest.percentage == percentage
    assert len(manifest.selected_ids) == count
    assert len(manifest.manifest_sha256) == 64
    assert verify_manifest(manifest, reversed(_ids(kind)))


def test_selection_is_input_order_independent_and_seeded():
    population = _ids("event")
    first = ioc_dilution_manifest(population, percentage=50, seed=1)
    reordered = ioc_dilution_manifest(reversed(population), percentage=50, seed=1)
    another_seed = ioc_dilution_manifest(population, percentage=50, seed=2)
    assert first.to_dict() == reordered.to_dict()
    assert first.selected_ids != another_seed.selected_ids
    assert first.population_sha256 == another_seed.population_sha256
    assert first.manifest_sha256 != another_seed.manifest_sha256


def test_standard_helpers_emit_30_and_50_percent_conditions():
    benign = standard_benign_camouflage_manifests(_ids("benign"), seed=3)
    ioc = standard_ioc_dilution_manifests(_ids("ioc"), seed=3)
    assert [manifest.percentage for manifest in benign] == [30, 50]
    assert [manifest.percentage for manifest in ioc] == [30, 50]
    assert [len(manifest.selected_ids) for manifest in benign] == [3, 5]
    assert set(benign[0].selected_ids) < set(benign[1].selected_ids)
    assert set(ioc[0].selected_ids) < set(ioc[1].selected_ids)


def test_manifest_validation_rejects_ambiguous_or_non_paper_inputs():
    with pytest.raises(ValueError, match="unique"):
        benign_camouflage_manifest(["same", "same"], percentage=30, seed=1)
    with pytest.raises(ValueError, match="30 or 50"):
        ioc_dilution_manifest(_ids("ioc"), percentage=40, seed=1)
    with pytest.raises(ValueError, match="non-negative integer"):
        ioc_dilution_manifest(_ids("ioc"), percentage=30, seed=True)
    with pytest.raises(ValueError, match="cannot be empty"):
        benign_camouflage_manifest([], percentage=30, seed=1)
    with pytest.raises(ValueError, match="too small.*nested"):
        standard_ioc_dilution_manifests(["only-one", "only-two"], seed=1)


def test_manifest_file_contains_selection_and_verifiable_hash(tmp_path):
    manifest = benign_camouflage_manifest(_ids("benign"), percentage=30, seed=11)
    path = write_manifest(manifest, tmp_path / "camouflage.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["selected_ids"] == list(manifest.selected_ids)
    assert payload["selected_count"] == 3
    assert payload["count_rounding"] == "decimal round-half-up"
    assert payload["manifest_sha256"] == manifest.manifest_sha256


@pytest.mark.parametrize("percentage,expected_count", [(30, 3), (50, 5)])
def test_benign_camouflage_merges_only_selected_real_edges(percentage, expected_count):
    provenance = _chain_graph("attack", 2)
    benign = _chain_graph("benign", 10)
    benign_edge_map = graph_edge_identifier_map(benign)
    manifest = benign_camouflage_manifest(
        benign_edge_map, percentage=percentage, seed=17
    )

    result = apply_benign_camouflage(provenance, benign, manifest)
    selected_edges = {benign_edge_map[value] for value in manifest.selected_ids}
    selected_node_ids = {
        endpoint for edge in selected_edges for endpoint in (edge.head, edge.tail)
    }

    assert result.actual_edges_added == expected_count
    assert result.actual_edges_removed == 0
    assert result.actual_nodes_added == len(selected_node_ids)
    assert result.actual_nodes_removed == 0
    assert set(result.result_graph.edges) == set(provenance.edges) | selected_edges
    assert {node.id for node in result.result_graph.nodes} == {
        node.id for node in provenance.nodes
    } | selected_node_ids
    assert not (set(benign.edges) - selected_edges) & set(result.result_graph.edges)
    assert result.parent_graph_sha256 == canonical_graph_sha256(provenance)
    assert result.source_graph_sha256 == canonical_graph_sha256(benign)
    assert result.result_graph_sha256 == canonical_graph_sha256(result.result_graph)
    assert result.parent_artifact_sha256 is None
    assert len(result.application_sha256) == 64
    assert verify_graph_perturbation(result, provenance, benign_graph=benign)

    # Every mapping and result edge is the exact caller-provided immutable edge,
    # including count and timestamps; the implementation creates no substitutes.
    result_edge_map = graph_edge_identifier_map(result.result_graph)
    for edge_id in manifest.selected_ids:
        assert result.edge_id_map[edge_id] is benign_edge_map[edge_id]
        assert result_edge_map[edge_id] is benign_edge_map[edge_id]
        assert result.to_dict()["selected_edge_id_mapping"][edge_id] == {
            "count": benign_edge_map[edge_id].count,
            "first_timestamp": benign_edge_map[edge_id].first_timestamp,
            "head": benign_edge_map[edge_id].head,
            "last_timestamp": benign_edge_map[edge_id].last_timestamp,
            "relation": benign_edge_map[edge_id].relation,
            "tail": benign_edge_map[edge_id].tail,
        }


def test_benign_camouflage_requires_disjoint_real_entities():
    provenance = _chain_graph("shared", 2)
    benign = CanonicalGraph(
        nodes=(
            provenance.nodes[0],
            CanonicalNode(
                id="benign-only",
                type=EntityType.FILE,
                raw_id="benign-only",
            ),
        ),
        edges=(
            CanonicalEdge(
                head=provenance.nodes[0].id,
                relation="READ",
                tail="benign-only",
            ),
        ),
    )
    manifest = benign_camouflage_manifest(
        graph_edge_identifiers(benign), percentage=50, seed=1
    )
    with pytest.raises(ValueError, match="entity IDs must be disjoint"):
        apply_benign_camouflage(provenance, benign, manifest)


@pytest.mark.parametrize("percentage,expected_count", [(30, 3), (50, 5)])
def test_paper_camouflage_uses_attack_edge_count_and_real_attack_neighbors(
    percentage, expected_count
):
    provenance = _chain_graph("attack-neighborhood", 10)
    shared = provenance.nodes[0]
    benign_nodes = provenance.nodes
    other_nodes = provenance.nodes[1:]
    benign = CanonicalGraph(
        nodes=benign_nodes,
        edges=tuple(
            CanonicalEdge(
                head=shared.id,
                relation=f"BENIGN_WRITE_{index}",
                tail=other_nodes[index % len(other_nodes)].id,
                count=1,
                first_timestamp=3000 + index,
                last_timestamp=3000 + index,
            )
            for index in range(12)
        ),
    )
    attack_nodes = tuple(node.id for node in provenance.nodes)
    reference_edges = graph_edge_identifiers(provenance)
    candidates, cohort = derive_attack_neighborhood_camouflage_pool(
        provenance,
        benign,
        attack_node_ids=attack_nodes,
        reference_attack_edge_ids=reference_edges,
        seed=2026,
    )
    assert len(candidates) == 12
    assert len(cohort) == len(reference_edges) == 10
    manifest = benign_camouflage_manifest(
        cohort, percentage=percentage, seed=2026
    )
    result = apply_benign_camouflage(
        provenance,
        benign,
        manifest,
        eligible_edge_ids=cohort,
        attack_node_ids=attack_nodes,
        reference_attack_edge_ids=reference_edges,
    )
    assert result.actual_edges_added == expected_count
    assert shared.id in {node.id for node in result.result_graph.nodes}
    assert all(
        shared.id in (edge.head, edge.tail)
        for edge in result.edge_id_map.values()
    )
    assert verify_graph_perturbation(
        result,
        provenance,
        benign_graph=benign,
        eligible_edge_ids=cohort,
        attack_node_ids=attack_nodes,
        reference_attack_edge_ids=reference_edges,
    )


def test_paper_camouflage_rejects_disconnected_or_undersized_benign_pool():
    provenance = _chain_graph("attack-neighborhood", 10)
    benign = _chain_graph("unrelated-benign", 10)
    with pytest.raises(ValueError, match="no novel.*edge incident"):
        derive_attack_neighborhood_camouflage_pool(
            provenance,
            benign,
            attack_node_ids=tuple(node.id for node in provenance.nodes),
            reference_attack_edge_ids=graph_edge_identifiers(provenance),
            seed=2026,
        )


@pytest.mark.parametrize("percentage,expected_count", [(30, 3), (50, 5)])
def test_ioc_dilution_removes_exact_selected_existing_edges(percentage, expected_count):
    query_graph = _chain_graph("query", 10)
    edge_map = graph_edge_identifier_map(query_graph)
    manifest = ioc_dilution_manifest(edge_map, percentage=percentage, seed=23)

    result = apply_ioc_dilution(query_graph, manifest)
    selected_edges = {edge_map[value] for value in manifest.selected_ids}

    assert result.actual_edges_removed == expected_count
    assert result.actual_edges_added == 0
    assert result.actual_nodes_added == 0
    remaining_edges = set(query_graph.edges) - selected_edges
    remaining_node_ids = {
        endpoint
        for edge in remaining_edges
        for endpoint in (edge.head, edge.tail)
    }
    expected_removed_node_ids = {
        node.id for node in query_graph.nodes if node.id not in remaining_node_ids
    }
    assert result.actual_nodes_removed == len(expected_removed_node_ids)
    assert set(result.removed_node_ids) == expected_removed_node_ids
    assert {node.id for node in result.result_graph.nodes} == remaining_node_ids
    assert set(result.result_graph.edges) == remaining_edges
    assert result.parent_graph_sha256 == canonical_graph_sha256(query_graph)
    assert result.source_graph_sha256 is None
    assert result.parent_artifact_sha256 is None
    assert verify_graph_perturbation(result, query_graph)
    for edge_id in manifest.selected_ids:
        assert result.edge_id_map[edge_id] is edge_map[edge_id]
        assert edge_id not in graph_edge_identifier_map(result.result_graph)


def test_ioc_dilution_links_query_artifact_without_mutating_its_reviews():
    query_graph = _chain_graph("artifact-query", 10)
    artifact = _query_artifact(query_graph)
    artifact_payload_before = artifact.to_dict()
    eligible_ids = graph_edge_identifiers(query_graph)[:6]
    manifest = ioc_dilution_manifest(eligible_ids, percentage=50, seed=31)

    result = apply_ioc_dilution(
        artifact, manifest, eligible_edge_ids=reversed(eligible_ids)
    )

    assert result.actual_edges_removed == 3
    assert result.actual_nodes_removed == len(result.removed_node_ids)
    assert result.parent_artifact_sha256 == artifact.artifact_sha256
    assert result.parent_graph_sha256 == artifact.graph_sha256
    assert artifact.to_dict() == artifact_payload_before
    assert verify_graph_perturbation(result, artifact, eligible_edge_ids=eligible_ids)


def test_signed_ioc_artifact_is_the_query_graph_consumed_by_hunt(tmp_path):
    query_graph = _chain_graph("typed-query", 10)
    artifact = _query_artifact(query_graph)
    manifest = ioc_dilution_manifest(
        graph_edge_identifiers(query_graph), percentage=30, seed=2026
    )
    result = apply_ioc_dilution(artifact, manifest)
    path = tmp_path / "dilution.json"
    path.write_text(
        json.dumps(result.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    consumed = _load_query_perturbation(path, artifact)
    assert canonical_graph_sha256(consumed) == result.result_graph_sha256

    tampered = result.to_dict()
    tampered["parent_artifact_sha256"] = _sha("other query")
    unsigned = dict(tampered)
    unsigned.pop("application_sha256")
    tampered["application_sha256"] = hashlib.sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="parent artifact"):
        _load_query_perturbation(path, artifact)


def test_graph_application_rejects_manifest_ids_not_grounded_in_graph():
    graph = _chain_graph("query", 10)
    ungrounded = ioc_dilution_manifest(_ids("invented"), percentage=30, seed=7)
    with pytest.raises(ValueError, match="does not verify"):
        apply_ioc_dilution(graph, ungrounded)


def test_graph_result_rejects_falsified_actual_counts():
    graph = _chain_graph("query", 10)
    manifest = ioc_dilution_manifest(
        graph_edge_identifiers(graph), percentage=30, seed=7
    )
    valid = apply_ioc_dilution(graph, manifest)
    with pytest.raises(ValueError, match="actual counts are inconsistent"):
        GraphPerturbationResult(
            manifest=valid.manifest,
            result_graph=valid.result_graph,
            parent_graph_sha256=valid.parent_graph_sha256,
            parent_artifact_sha256=valid.parent_artifact_sha256,
            source_graph_sha256=valid.source_graph_sha256,
            selected_edge_id_mapping=valid.selected_edge_id_mapping,
            actual_nodes_added=0,
            actual_nodes_removed=0,
            actual_edges_added=0,
            actual_edges_removed=2,
        )
