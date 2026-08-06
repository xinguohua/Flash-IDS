from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

from attackweaver.cli import main
from attackweaver.graph import (
    CanonicalEdge,
    CanonicalGraph,
    CanonicalNode,
    CanonicalTriple,
    EntityType,
)
from attackweaver.query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_sha256,
    compute_review_consensus_sha256,
)
from attackweaver.query_bundle import (
    QueryBundleEntry,
    QueryBundleError,
    QueryReviewBundleManifest,
    verify_query_review_bundle,
)


ROOT = Path(__file__).resolve().parents[1]


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _artifact(scenario_id: str, index: int) -> QueryGraphArtifact:
    process_id = f"process:{index}"
    file_id = f"file:{index}"
    graph = CanonicalGraph(
        nodes=(
            CanonicalNode(file_id, EntityType.FILE, file_id),
            CanonicalNode(process_id, EntityType.PROCESS, process_id),
        ),
        edges=(CanonicalEdge(process_id, "WRITE", file_id),),
    )
    report_sha256 = _sha(f"report:{scenario_id}")
    audit_sha256 = _sha(f"audit:{scenario_id}")
    extracted_sha256 = _sha(f"extracted:{scenario_id}")
    verified_sha256 = canonical_graph_sha256(graph)
    attack_nodes = (f"attack-process:{index}", f"attack-file:{index}")
    attack_edges = (
        CanonicalTriple(attack_nodes[0], "WRITE", attack_nodes[1]),
    )
    consensus = compute_review_consensus_sha256(
        approved=True,
        report_source_id=f"report:{scenario_id}",
        report_sha256=report_sha256,
        audit_source_id=f"audit:{scenario_id}",
        audit_sha256=audit_sha256,
        extracted_query_sha256=extracted_sha256,
        verified_query_sha256=verified_sha256,
        attack_node_ids=attack_nodes,
        attack_edges=attack_edges,
    )
    reviews = tuple(
        ExpertReviewRecord(
            reviewer_id=f"reviewer-{reviewer}",
            reviewer_role="doctoral_researcher_in_system_security",
            independent_review_sha256=_sha(
                f"independent-review:{scenario_id}:{reviewer}"
            ),
            report_source_id=f"report:{scenario_id}",
            report_sha256=report_sha256,
            audit_source_id=f"audit:{scenario_id}",
            audit_sha256=audit_sha256,
            extracted_query_sha256=extracted_sha256,
            verified_query_sha256=verified_sha256,
            attack_node_ids=attack_nodes,
            attack_edges=attack_edges,
            consensus_approved=True,
            consensus_sha256=consensus,
        )
        for reviewer in range(1, 4)
    )
    return QueryGraphArtifact(
        artifact_id=f"query:{scenario_id}",
        report_source_id=f"report:{scenario_id}",
        report_sha256=report_sha256,
        audit_source_id=f"audit:{scenario_id}",
        audit_sha256=audit_sha256,
        extractor_name="AttackWeaverReportExtractor",
        extractor_version="test-release",
        extractor_config_sha256=_sha("extractor-config"),
        extracted_query_sha256=extracted_sha256,
        graph=graph,
        reviews=reviews,
    )


def _materialize_bundle(root: Path):
    config_directory = root / "configs"
    config_directory.mkdir(parents=True)
    registry_source = ROOT / "configs" / "paper_scenarios.json"
    registry_raw = registry_source.read_bytes()
    registry_path = config_directory / "paper_scenarios.json"
    registry_path.write_bytes(registry_raw)
    registry = json.loads(registry_raw)

    query_directory = root / "queries"
    query_directory.mkdir()
    entries = []
    for index, scenario in enumerate(registry["scenarios"], start=1):
        scenario_id = scenario["scenario_id"]
        artifact = _artifact(scenario_id, index)
        relative_path = f"queries/{scenario_id}.json"
        raw = (artifact.to_json() + "\n").encode("utf-8")
        (root / relative_path).write_bytes(raw)
        entries.append(
            QueryBundleEntry(
                scenario_id=scenario_id,
                query_artifact_path=relative_path,
                query_artifact_file_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    manifest = QueryReviewBundleManifest(
        scenario_registry_path="configs/paper_scenarios.json",
        scenario_registry_file_sha256=hashlib.sha256(registry_raw).hexdigest(),
        entries=tuple(entries),
    )
    manifest_path = root / "query-review-bundle.json"
    manifest_path.write_text(
        json.dumps(
            manifest.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    return manifest_path, manifest


def test_complete_query_bundle_verifies_all_26_scenarios_and_78_reviews(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    verification = verify_query_review_bundle(
        manifest_path, repository_root=tmp_path
    )
    payload = verification.to_dict()
    assert payload["scenario_count"] == 26
    assert payload["query_artifact_count"] == 26
    assert payload["review_record_count"] == 78
    assert payload["bundle_sha256"] == manifest.bundle_sha256
    assert [row["scenario_id"] for row in payload["entries"]] == [
        entry.scenario_id for entry in manifest.entries
    ]
    assert all(len(row["reviewer_ids"]) == 3 for row in payload["entries"])
    assert all(
        len(set(row["independent_review_sha256"])) == 3
        for row in payload["entries"]
    )


def test_bundle_rejects_wrong_scenario_set_and_query_byte_tampering(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    wrong_entries = list(manifest.entries)
    wrong_entries[-1] = QueryBundleEntry(
        scenario_id="paper-999-not-in-registry",
        query_artifact_path=wrong_entries[-1].query_artifact_path,
        query_artifact_file_sha256=wrong_entries[-1].query_artifact_file_sha256,
    )
    wrong = QueryReviewBundleManifest(
        scenario_registry_path=manifest.scenario_registry_path,
        scenario_registry_file_sha256=manifest.scenario_registry_file_sha256,
        entries=tuple(wrong_entries),
    )
    manifest_path.write_text(json.dumps(wrong.to_dict()), encoding="utf-8")
    with pytest.raises(QueryBundleError, match="scenario set differs"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)

    manifest_path.write_text(json.dumps(manifest.to_dict()), encoding="utf-8")
    query_path = tmp_path / manifest.entries[0].query_artifact_path
    query_path.write_bytes(query_path.read_bytes() + b" ")
    with pytest.raises(QueryBundleError, match="file SHA-256 mismatch"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


def test_bundle_rejects_review_tampering_and_cli_emits_canonical_receipt(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    query_path = tmp_path / manifest.entries[0].query_artifact_path
    query = json.loads(query_path.read_text(encoding="utf-8"))
    query["reviews"][0]["reviewer_id"] = "forged-reviewer"
    forged_raw = (json.dumps(query, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )
    query_path.write_bytes(forged_raw)
    entries = list(manifest.entries)
    entries[0] = QueryBundleEntry(
        scenario_id=entries[0].scenario_id,
        query_artifact_path=entries[0].query_artifact_path,
        query_artifact_file_sha256=hashlib.sha256(forged_raw).hexdigest(),
    )
    forged_manifest = QueryReviewBundleManifest(
        scenario_registry_path=manifest.scenario_registry_path,
        scenario_registry_file_sha256=manifest.scenario_registry_file_sha256,
        entries=tuple(entries),
    )
    manifest_path.write_text(json.dumps(forged_manifest.to_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="record_sha256"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)

    manifest_path, _manifest = _materialize_bundle(tmp_path / "clean")
    output = tmp_path / "verification.json"
    assert main(
        [
            "verify-query-bundle",
            "--manifest",
            str(manifest_path),
            "--repository-root",
            str(tmp_path / "clean"),
            "--output",
            str(output),
        ]
    ) == 0
    receipt = json.loads(output.read_text(encoding="utf-8"))
    assert receipt["scenario_count"] == 26
    assert receipt["review_record_count"] == 78
    assert len(receipt["verification_sha256"]) == 64


def test_query_bundle_schema_and_implementation_are_python39_compatible() -> None:
    schema = json.loads(
        (ROOT / "schemas" / "query_review_bundle.schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert schema["properties"]["entries"]["minItems"] == 26
    source = (ROOT / "attackweaver" / "query_bundle.py").read_text(
        encoding="utf-8"
    )
    ast.parse(source, filename="query_bundle.py", feature_version=(3, 9))


def test_bundle_supports_separate_repository_and_workspace_roots(
    tmp_path: Path,
) -> None:
    source_root = tmp_path / "source"
    manifest_path, _manifest = _materialize_bundle(source_root)
    repository_root = tmp_path / "repository"
    (repository_root / "configs").mkdir(parents=True)
    (repository_root / "configs" / "paper_scenarios.json").write_bytes(
        (source_root / "configs" / "paper_scenarios.json").read_bytes()
    )
    artifact_root = tmp_path / "workspace"
    (artifact_root / "queries").mkdir(parents=True)
    for query in (source_root / "queries").iterdir():
        (artifact_root / "queries" / query.name).write_bytes(query.read_bytes())
    (artifact_root / "query-review-bundle.json").write_bytes(
        manifest_path.read_bytes()
    )

    verified = verify_query_review_bundle(
        "query-review-bundle.json",
        repository_root=repository_root,
        artifact_root=artifact_root,
    )
    assert len(verified.entries) == 26
