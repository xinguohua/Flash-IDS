import hashlib
import json
from pathlib import Path

from attackweaver.cli import main
from attackweaver.graph import (
    CanonicalEdge,
    CanonicalGraph,
    CanonicalNode,
    CanonicalTriple,
    EntityType,
)
from attackweaver.ground_truth import load_annotation_jsonl
from attackweaver.query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_dict,
    canonical_graph_sha256,
    compute_review_consensus_sha256,
)
from attackweaver.scenario_registry import load_scenario_registry


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "configs/paper_scenarios.json"


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def _reviewed_query(
    report_sha256: str,
    audit_sha256: str,
    raw_attack_a: str,
    raw_attack_b: str,
) -> QueryGraphArtifact:
    graph = CanonicalGraph(
        nodes=(
            CanonicalNode("audit-attack-a", EntityType.PROCESS, raw_attack_a),
            CanonicalNode("audit-attack-b", EntityType.FILE, raw_attack_b),
        ),
        edges=(CanonicalEdge("audit-attack-a", "WRITE", "audit-attack-b"),),
    )
    extracted_sha256 = _sha("reviewed extraction")
    consensus_sha256 = compute_review_consensus_sha256(
        approved=True,
        report_source_id="official-report",
        report_sha256=report_sha256,
        audit_source_id="pinned-window",
        audit_sha256=audit_sha256,
        extracted_query_sha256=extracted_sha256,
        verified_query_sha256=canonical_graph_sha256(graph),
        attack_node_ids=("audit-attack-a", "audit-attack-b"),
        attack_edges=(CanonicalTriple("audit-attack-a", "WRITE", "audit-attack-b"),),
    )
    reviews = tuple(
        ExpertReviewRecord(
            reviewer_id=f"reviewer-{index}",
            reviewer_role="doctoral_researcher_in_system_security",
            independent_review_sha256=_sha(f"independent-review-{index}"),
            report_source_id="official-report",
            report_sha256=report_sha256,
            audit_source_id="pinned-window",
            audit_sha256=audit_sha256,
            extracted_query_sha256=extracted_sha256,
            verified_query_sha256=canonical_graph_sha256(graph),
            attack_node_ids=("audit-attack-a", "audit-attack-b"),
            attack_edges=(
                CanonicalTriple("audit-attack-a", "WRITE", "audit-attack-b"),
            ),
            consensus_approved=True,
            consensus_sha256=consensus_sha256,
        )
        for index in range(1, 4)
    )
    return QueryGraphArtifact(
        artifact_id="paper-003-query",
        report_source_id="official-report",
        report_sha256=report_sha256,
        audit_source_id="pinned-window",
        audit_sha256=audit_sha256,
        extractor_name="reviewed-test-extractor",
        extractor_version="1",
        extractor_config_sha256=_sha("extractor-config"),
        extracted_query_sha256=extracted_sha256,
        graph=graph,
        reviews=reviews,
    )


def test_reviewed_projection_cli_builds_domain_and_materializes_ground_truth(
    tmp_path: Path,
) -> None:
    registry = load_scenario_registry(REGISTRY_PATH, repository_root=ROOT)
    scenario = registry.scenarios[2]
    projection = scenario.reviewed_subscenario_projection
    parent = projection.parent_source_csv
    annotations = load_annotation_jsonl(
        ROOT / "data/ground_truth/catalog/attack_node_annotations.jsonl"
    )
    annotation = next(
        row for row in annotations if row.relative_path == parent.relative_path
    )
    raw_attack_a, raw_attack_b = annotation.node_ids[:2]

    graph = CanonicalGraph(
        nodes=(
            CanonicalNode("audit-attack-a", EntityType.PROCESS, raw_attack_a),
            CanonicalNode("audit-attack-b", EntityType.FILE, raw_attack_b),
            *tuple(
                CanonicalNode(
                    f"parent-{index}",
                    EntityType.PROCESS,
                    raw_id,
                )
                for index, raw_id in enumerate(annotation.node_ids[2:], start=3)
            ),
            CanonicalNode("audit-benign", EntityType.PROCESS, "raw-benign"),
        ),
        edges=(CanonicalEdge("audit-attack-a", "WRITE", "audit-attack-b"),),
    )
    candidate = CanonicalGraph(
        nodes=tuple(
            node for node in graph.nodes if node.id.startswith("audit-attack-")
        ),
        edges=graph.edges,
    )
    graph_path = tmp_path / "graph.json"
    candidate_path = tmp_path / "candidate.json"
    _write_json(graph_path, canonical_graph_dict(graph))
    _write_json(candidate_path, canonical_graph_dict(candidate))
    dataset_sha256 = _sha("paper-003-dataset")
    domain_path = tmp_path / "candidate-domain.json"
    assert (
        main(
            [
                "build-reviewed-candidate-domain",
                "--registry",
                str(REGISTRY_PATH),
                "--repository-root",
                str(ROOT),
                "--scenario-id",
                scenario.scenario_id,
                "--graph",
                str(graph_path),
                "--candidate-graph",
                str(candidate_path),
                "--dataset-sha256",
                dataset_sha256,
                "--output",
                str(domain_path),
            ]
        )
        == 0
    )

    reviewed = _reviewed_query(
        projection.evidence.official_report.sha256,
        projection.evidence.raw_window_sources[0].sha256,
        raw_attack_a,
        raw_attack_b,
    )
    query_path = tmp_path / "query-artifact.json"
    query_path.write_text(reviewed.to_json() + "\n", encoding="utf-8")
    output_path = tmp_path / "ground-truth.json"
    assert (
        main(
            [
                "materialize-reviewed-ground-truth",
                "--registry",
                str(REGISTRY_PATH),
                "--repository-root",
                str(ROOT),
                "--scenario-id",
                scenario.scenario_id,
                "--candidate-domain",
                str(domain_path),
                "--query-artifact",
                str(query_path),
                "--graph",
                str(graph_path),
                "--dataset-sha256",
                dataset_sha256,
                "--output",
                str(output_path),
            ]
        )
        == 0
    )
    ground_truth = json.loads(output_path.read_text(encoding="utf-8"))
    assert ground_truth["scenario_id"] == scenario.scenario_id
    assert ground_truth["attack_node_ids"] == ["audit-attack-a", "audit-attack-b"]
    assert ground_truth["source_sha256"]["query_consensus"] == reviewed.consensus_sha256


def test_reviewed_projection_cli_rejects_direct_scenario(tmp_path: Path) -> None:
    graph = CanonicalGraph(
        nodes=(CanonicalNode("node", EntityType.PROCESS, "raw-node"),),
        edges=(),
    )
    graph_path = tmp_path / "graph.json"
    _write_json(graph_path, canonical_graph_dict(graph))
    try:
        main(
            [
                "build-reviewed-candidate-domain",
                "--registry",
                str(REGISTRY_PATH),
                "--repository-root",
                str(ROOT),
                "--scenario-id",
                "paper-001-e3-theia-firefox-backdoor-exploit",
                "--graph",
                str(graph_path),
                "--candidate-graph",
                str(graph_path),
                "--dataset-sha256",
                _sha("dataset"),
                "--output",
                str(tmp_path / "domain.json"),
            ]
        )
    except SystemExit as error:
        assert error.code == 2
    else:  # pragma: no cover - argparse must fail closed
        raise AssertionError("direct scenario unexpectedly accepted by reviewed CLI")
