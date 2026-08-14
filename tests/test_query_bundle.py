from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
from typing import Optional, Sequence, Tuple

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
    canonical_json_bytes,
    compute_review_consensus_sha256,
)
from attackweaver.query_bundle import (
    IndependentQueryReviewRecord,
    IndependentReviewFile,
    QueryBundleEntry,
    QueryBundleError,
    QueryReviewBundleManifest,
    verify_query_review_bundle,
)


ROOT = Path(__file__).resolve().parents[1]


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _artifact(
    scenario_id: str,
    index: int,
    *,
    report_source_id: Optional[str] = None,
    report_sha256: Optional[str] = None,
    audit_source_id: Optional[str] = None,
    audit_sha256: Optional[str] = None,
    review_sha256: Optional[Sequence[str]] = None,
) -> QueryGraphArtifact:
    process_id = f"process:{index}"
    file_id = f"file:{index}"
    graph = CanonicalGraph(
        nodes=(
            CanonicalNode(file_id, EntityType.FILE, file_id),
            CanonicalNode(process_id, EntityType.PROCESS, process_id),
        ),
        edges=(CanonicalEdge(process_id, "WRITE", file_id),),
    )
    report_source_id = report_source_id or f"report:{scenario_id}"
    report_sha256 = report_sha256 or _sha(f"report:{scenario_id}")
    audit_source_id = audit_source_id or f"audit:{scenario_id}"
    audit_sha256 = audit_sha256 or _sha(f"audit:{scenario_id}")
    extracted_sha256 = _sha(f"extracted:{scenario_id}")
    verified_sha256 = canonical_graph_sha256(graph)
    attack_nodes = (f"attack-process:{index}", f"attack-file:{index}")
    attack_edges = (CanonicalTriple(attack_nodes[0], "WRITE", attack_nodes[1]),)
    consensus = compute_review_consensus_sha256(
        approved=True,
        report_source_id=report_source_id,
        report_sha256=report_sha256,
        audit_source_id=audit_source_id,
        audit_sha256=audit_sha256,
        extracted_query_sha256=extracted_sha256,
        verified_query_sha256=verified_sha256,
        attack_node_ids=attack_nodes,
        attack_edges=attack_edges,
    )
    review_digests = tuple(review_sha256 or ())
    if not review_digests:
        review_digests = tuple(
            _sha(f"independent-review:{scenario_id}:{reviewer}")
            for reviewer in range(1, 4)
        )
    assert len(review_digests) == 3
    reviews = tuple(
        ExpertReviewRecord(
            reviewer_id=f"reviewer-{reviewer}",
            reviewer_role="doctoral_researcher_in_system_security",
            independent_review_sha256=review_digests[reviewer - 1],
            report_source_id=report_source_id,
            report_sha256=report_sha256,
            audit_source_id=audit_source_id,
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
        report_source_id=report_source_id,
        report_sha256=report_sha256,
        audit_source_id=audit_source_id,
        audit_sha256=audit_sha256,
        extractor_name="AttackWeaverReportExtractor",
        extractor_version="test-release",
        extractor_config_sha256=_sha("extractor-config"),
        extracted_query_sha256=extracted_sha256,
        graph=graph,
        reviews=reviews,
    )


def _materialize_review_files(
    root: Path,
    scenario_id: str,
    index: int,
    *,
    report_source_id: str,
    report_sha256: str,
    audit_source_id: str,
    audit_sha256: str,
) -> Tuple[Tuple[str, ...], Tuple[IndependentReviewFile, ...]]:
    review_digests = []
    bindings = []
    attack_nodes = (f"attack-process:{index}", f"attack-file:{index}")
    attack_edges = (CanonicalTriple(attack_nodes[0], "WRITE", attack_nodes[1]),)
    for reviewer in range(1, 4):
        reviewer_id = f"reviewer-{reviewer}"
        relative_path = f"reviews/{scenario_id}/{reviewer_id}.json"
        review_record = IndependentQueryReviewRecord(
            scenario_id=scenario_id,
            reviewer_id=reviewer_id,
            reviewer_role="doctoral_researcher_in_system_security",
            report_source_id=report_source_id,
            report_sha256=report_sha256,
            audit_source_id=audit_source_id,
            audit_sha256=audit_sha256,
            extracted_query_sha256=_sha(f"extracted:{scenario_id}"),
            attack_node_ids=attack_nodes,
            attack_edges=attack_edges,
            verdict="approve",
            rationale=(
                f"Reviewer {reviewer} independently checked the report and audit "
                "evidence and approved this attack subgraph."
            ),
        )
        raw = review_record.to_bytes()
        review_path = root / relative_path
        review_path.parent.mkdir(parents=True, exist_ok=True)
        review_path.write_bytes(raw)
        digest = hashlib.sha256(raw).hexdigest()
        review_digests.append(digest)
        bindings.append(
            IndependentReviewFile(
                reviewer_id=reviewer_id,
                review_path=relative_path,
                review_file_sha256=digest,
            )
        )
    return tuple(review_digests), tuple(bindings)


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
        projection = scenario["reviewed_subscenario_projection"]
        evidence = None if projection is None else projection["evidence"]
        official_report = None if evidence is None else evidence["official_report"]
        audit_source = None if evidence is None else evidence["raw_window_sources"][0]
        report_source_id = (
            f"report:{scenario_id}"
            if official_report is None
            else official_report["source_id"]
        )
        report_sha256 = (
            _sha(f"report:{scenario_id}")
            if official_report is None
            else official_report["sha256"]
        )
        audit_source_id = (
            f"audit:{scenario_id}"
            if audit_source is None
            else audit_source["source_id"]
        )
        audit_sha256 = (
            _sha(f"audit:{scenario_id}")
            if audit_source is None
            else audit_source["sha256"]
        )
        review_digests, review_files = _materialize_review_files(
            root,
            scenario_id,
            index,
            report_source_id=report_source_id,
            report_sha256=report_sha256,
            audit_source_id=audit_source_id,
            audit_sha256=audit_sha256,
        )
        artifact = _artifact(
            scenario_id,
            index,
            report_source_id=report_source_id,
            report_sha256=report_sha256,
            audit_source_id=audit_source_id,
            audit_sha256=audit_sha256,
            review_sha256=review_digests,
        )
        relative_path = f"queries/{scenario_id}.json"
        raw = (artifact.to_json() + "\n").encode("utf-8")
        (root / relative_path).write_bytes(raw)
        entries.append(
            QueryBundleEntry(
                scenario_id=scenario_id,
                query_artifact_path=relative_path,
                query_artifact_file_sha256=hashlib.sha256(raw).hexdigest(),
                independent_review_files=review_files,
            )
        )
    manifest = QueryReviewBundleManifest(
        scenario_registry_path="configs/paper_scenarios.json",
        scenario_registry_file_sha256=hashlib.sha256(registry_raw).hexdigest(),
        entries=tuple(entries),
    )
    manifest_path = root / "query-review-bundle.json"
    _write_manifest(manifest_path, manifest)
    return manifest_path, manifest


def _write_manifest(path: Path, manifest: QueryReviewBundleManifest) -> None:
    path.write_bytes(canonical_json_bytes(manifest.to_dict()) + b"\n")


def _independent_record(
    root: Path,
    binding: IndependentReviewFile,
) -> IndependentQueryReviewRecord:
    return IndependentQueryReviewRecord.from_json(
        (root / binding.review_path).read_text(encoding="utf-8")
    )


def _write_review_and_rebind(
    root: Path,
    manifest_path: Path,
    manifest: QueryReviewBundleManifest,
    raw: bytes,
    *,
    entry_index: int = 0,
    binding_index: int = 0,
    rebind_query_artifact: bool,
) -> QueryReviewBundleManifest:
    entries = list(manifest.entries)
    entry = entries[entry_index]
    bindings = list(entry.independent_review_files)
    binding = bindings[binding_index]
    (root / binding.review_path).write_bytes(raw)
    review_file_sha256 = hashlib.sha256(raw).hexdigest()
    bindings[binding_index] = replace(
        binding,
        review_file_sha256=review_file_sha256,
    )
    query_file_sha256 = entry.query_artifact_file_sha256
    if rebind_query_artifact:
        query_path = root / entry.query_artifact_path
        artifact = QueryGraphArtifact.from_json(query_path.read_text(encoding="utf-8"))
        reviews = tuple(
            (
                replace(review, independent_review_sha256=review_file_sha256)
                if review.reviewer_id == binding.reviewer_id
                else review
            )
            for review in artifact.reviews
        )
        artifact = replace(artifact, reviews=reviews)
        query_raw = (artifact.to_json() + "\n").encode("utf-8")
        query_path.write_bytes(query_raw)
        query_file_sha256 = hashlib.sha256(query_raw).hexdigest()
    entries[entry_index] = replace(
        entry,
        query_artifact_file_sha256=query_file_sha256,
        independent_review_files=tuple(bindings),
    )
    changed_manifest = replace(manifest, entries=tuple(entries))
    _write_manifest(manifest_path, changed_manifest)
    return changed_manifest


def test_complete_query_bundle_verifies_all_26_scenarios_and_78_reviews(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    verification = verify_query_review_bundle(manifest_path, repository_root=tmp_path)
    payload = verification.to_dict()
    assert payload["scenario_count"] == 26
    assert payload["query_artifact_count"] == 26
    assert payload["independent_review_file_count"] == 78
    assert payload["review_record_count"] == 78
    assert payload["bundle_sha256"] == manifest.bundle_sha256
    assert [row["scenario_id"] for row in payload["entries"]] == [
        entry.scenario_id for entry in manifest.entries
    ]
    assert all(len(row["reviewer_ids"]) == 3 for row in payload["entries"])
    assert all(len(row["independent_review_files"]) == 3 for row in payload["entries"])
    assert all(
        [binding["reviewer_id"] for binding in row["independent_review_files"]]
        == row["reviewer_ids"]
        for row in payload["entries"]
    )
    assert all(
        [binding["review_file_sha256"] for binding in row["independent_review_files"]]
        == row["independent_review_sha256"]
        for row in payload["entries"]
    )
    assert all(
        len(set(row["independent_review_sha256"])) == 3 for row in payload["entries"]
    )
    assert all(
        all(
            len(binding["independent_review_record_sha256"]) == 64
            for binding in row["independent_review_files"]
        )
        for row in payload["entries"]
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("missing", "existing regular file"),
        ("tampered", "file SHA-256 mismatch"),
    ),
)
def test_bundle_requires_every_review_file_and_exact_bytes(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    binding = manifest.entries[0].independent_review_files[0]
    review_path = tmp_path / binding.review_path
    if mutation == "missing":
        review_path.unlink()
    else:
        review_path.write_bytes(review_path.read_bytes() + b"tampered")

    with pytest.raises(QueryBundleError, match=message):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


def test_bundle_rejects_structurally_tampered_review_record(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    binding = manifest.entries[0].independent_review_files[0]
    payload = json.loads((tmp_path / binding.review_path).read_text(encoding="utf-8"))
    payload["rationale"] = "Tampered without updating the record hash."
    raw = canonical_json_bytes(payload) + b"\n"
    _write_review_and_rebind(
        tmp_path,
        manifest_path,
        manifest,
        raw,
        rebind_query_artifact=False,
    )

    with pytest.raises(QueryBundleError, match="record_sha256 does not match"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


def test_bundle_rejects_renamed_reviewer_even_with_recomputed_record_hash(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    binding = manifest.entries[0].independent_review_files[0]
    record = _independent_record(tmp_path, binding)
    renamed = replace(record, reviewer_id="renamed-reviewer")
    _write_review_and_rebind(
        tmp_path,
        manifest_path,
        manifest,
        renamed.to_bytes(),
        rebind_query_artifact=False,
    )

    with pytest.raises(
        QueryBundleError, match="reviewer_id does not match file binding"
    ):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


def test_bundle_rejects_self_hashed_source_forgery_after_full_digest_rebind(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    binding = manifest.entries[0].independent_review_files[0]
    record = _independent_record(tmp_path, binding)
    forged = replace(
        record,
        report_source_id="forged-report-source",
        report_sha256=_sha("forged-report-bytes"),
    )
    _write_review_and_rebind(
        tmp_path,
        manifest_path,
        manifest,
        forged.to_bytes(),
        rebind_query_artifact=True,
    )

    with pytest.raises(QueryBundleError, match="identity/source fields do not match"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


def test_bundle_rejects_noncanonical_independent_review_json(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    binding = manifest.entries[0].independent_review_files[0]
    record = _independent_record(tmp_path, binding)
    raw = (json.dumps(record.to_dict(), ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )
    _write_review_and_rebind(
        tmp_path,
        manifest_path,
        manifest,
        raw,
        rebind_query_artifact=False,
    )

    with pytest.raises(QueryBundleError, match="must be canonical JSON"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


def test_bundle_rejects_approved_review_graph_that_differs_from_final_graph(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    binding = manifest.entries[0].independent_review_files[0]
    record = _independent_record(tmp_path, binding)
    mismatched = replace(
        record,
        attack_node_ids=record.attack_node_ids + ("attack-extra-node",),
    )
    _write_review_and_rebind(
        tmp_path,
        manifest_path,
        manifest,
        mismatched.to_bytes(),
        rebind_query_artifact=True,
    )

    with pytest.raises(QueryBundleError, match="does not match final verified"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


def test_bundle_allows_revise_review_with_a_different_legal_graph(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    binding = manifest.entries[0].independent_review_files[0]
    record = _independent_record(tmp_path, binding)
    revised = replace(
        record,
        attack_node_ids=("revision-a", "revision-b"),
        attack_edges=(CanonicalTriple("revision-a", "WRITE", "revision-b"),),
        verdict="revise",
        rationale="The independent pass requested this graph revision.",
    )
    _write_review_and_rebind(
        tmp_path,
        manifest_path,
        manifest,
        revised.to_bytes(),
        rebind_query_artifact=True,
    )

    verification = verify_query_review_bundle(
        manifest_path,
        repository_root=tmp_path,
    )
    assert len(verification.entries) == 26


@pytest.mark.parametrize("symlink_kind", ("file", "parent"))
def test_bundle_rejects_review_file_symlinks(
    tmp_path: Path,
    symlink_kind: str,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    binding = manifest.entries[0].independent_review_files[0]
    review_path = tmp_path / binding.review_path
    if symlink_kind == "file":
        target = tmp_path / "unbound-review-target.review"
        target.write_bytes(review_path.read_bytes())
        review_path.unlink()
        review_path.symlink_to(target)
    else:
        target = tmp_path / "unbound-review-directory"
        review_path.parent.rename(target)
        review_path.parent.symlink_to(target, target_is_directory=True)

    with pytest.raises(QueryBundleError, match="must not use symlinks"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


@pytest.mark.parametrize("artifact_kind", ("manifest", "registry", "query"))
def test_bundle_rejects_symlinked_control_artifacts(
    tmp_path: Path,
    artifact_kind: str,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    if artifact_kind == "manifest":
        source = manifest_path
        target = tmp_path / "manifest-target.json"
    elif artifact_kind == "registry":
        source = tmp_path / manifest.scenario_registry_path
        target = tmp_path / "registry-target.json"
    else:
        source = tmp_path / manifest.entries[0].query_artifact_path
        target = tmp_path / "query-target.json"
    source.rename(target)
    source.symlink_to(target)

    with pytest.raises(QueryBundleError, match="must not use symlinks"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


def test_bundle_binds_review_file_to_matching_artifact_reviewer(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    entries = list(manifest.entries)
    entry = entries[0]
    first, second, third = entry.independent_review_files
    swapped_bindings = (
        IndependentReviewFile(
            reviewer_id=first.reviewer_id,
            review_path=second.review_path,
            review_file_sha256=second.review_file_sha256,
        ),
        IndependentReviewFile(
            reviewer_id=second.reviewer_id,
            review_path=first.review_path,
            review_file_sha256=first.review_file_sha256,
        ),
        third,
    )
    entries[0] = QueryBundleEntry(
        scenario_id=entry.scenario_id,
        query_artifact_path=entry.query_artifact_path,
        query_artifact_file_sha256=entry.query_artifact_file_sha256,
        independent_review_files=swapped_bindings,
    )
    changed_manifest = QueryReviewBundleManifest(
        scenario_registry_path=manifest.scenario_registry_path,
        scenario_registry_file_sha256=manifest.scenario_registry_file_sha256,
        entries=tuple(entries),
    )
    manifest_path.write_text(json.dumps(changed_manifest.to_dict()), encoding="utf-8")

    with pytest.raises(QueryBundleError, match="does not match file binding"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


@pytest.mark.parametrize(
    ("duplicate", "message"),
    (("path", "review paths"), ("hash", "review file hashes")),
)
def test_bundle_requires_globally_unique_review_files(
    tmp_path: Path,
    duplicate: str,
    message: str,
) -> None:
    _manifest_path, manifest = _materialize_bundle(tmp_path)
    entries = list(manifest.entries)
    source = entries[0].independent_review_files[0]
    target_entry = entries[1]
    target_bindings = list(target_entry.independent_review_files)
    target = target_bindings[0]
    target_bindings[0] = IndependentReviewFile(
        reviewer_id=target.reviewer_id,
        review_path=source.review_path if duplicate == "path" else target.review_path,
        review_file_sha256=(
            source.review_file_sha256
            if duplicate == "hash"
            else target.review_file_sha256
        ),
    )
    entries[1] = QueryBundleEntry(
        scenario_id=target_entry.scenario_id,
        query_artifact_path=target_entry.query_artifact_path,
        query_artifact_file_sha256=target_entry.query_artifact_file_sha256,
        independent_review_files=tuple(target_bindings),
    )

    with pytest.raises(ValueError, match=f"{message} must be globally unique"):
        QueryReviewBundleManifest(
            scenario_registry_path=manifest.scenario_registry_path,
            scenario_registry_file_sha256=manifest.scenario_registry_file_sha256,
            entries=tuple(entries),
        )


def test_review_file_binding_rejects_escape_path() -> None:
    with pytest.raises(ValueError, match="repository-relative path"):
        IndependentReviewFile(
            reviewer_id="reviewer-1",
            review_path="../outside.review",
            review_file_sha256=_sha("outside"),
        )


def test_independent_review_requires_rationale_and_legal_edge_endpoints(
    tmp_path: Path,
) -> None:
    _manifest_path, manifest = _materialize_bundle(tmp_path)
    record = _independent_record(
        tmp_path,
        manifest.entries[0].independent_review_files[0],
    )
    with pytest.raises(ValueError, match="rationale must be trimmed non-empty text"):
        replace(record, rationale=" ")
    with pytest.raises(ValueError, match="endpoint must be an attack node"):
        replace(record, attack_node_ids=(record.attack_node_ids[0],))


def test_bundle_rejects_wrong_scenario_set_and_query_byte_tampering(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    wrong_entries = list(manifest.entries)
    wrong_entries[-1] = QueryBundleEntry(
        scenario_id="paper-999-not-in-registry",
        query_artifact_path=wrong_entries[-1].query_artifact_path,
        query_artifact_file_sha256=wrong_entries[-1].query_artifact_file_sha256,
        independent_review_files=wrong_entries[-1].independent_review_files,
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


def test_bundle_rejects_query_artifacts_swapped_between_scenarios(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    entries = list(manifest.entries)
    first_path = tmp_path / entries[0].query_artifact_path
    second_path = tmp_path / entries[1].query_artifact_path
    first_raw = first_path.read_bytes()
    second_raw = second_path.read_bytes()
    first_path.write_bytes(second_raw)
    second_path.write_bytes(first_raw)
    entries[0] = QueryBundleEntry(
        entries[0].scenario_id,
        entries[0].query_artifact_path,
        hashlib.sha256(second_raw).hexdigest(),
        entries[0].independent_review_files,
    )
    entries[1] = QueryBundleEntry(
        entries[1].scenario_id,
        entries[1].query_artifact_path,
        hashlib.sha256(first_raw).hexdigest(),
        entries[1].independent_review_files,
    )
    swapped = QueryReviewBundleManifest(
        scenario_registry_path=manifest.scenario_registry_path,
        scenario_registry_file_sha256=manifest.scenario_registry_file_sha256,
        entries=tuple(entries),
    )
    manifest_path.write_text(json.dumps(swapped.to_dict()), encoding="utf-8")

    with pytest.raises(QueryBundleError, match="bind the bundle scenario_id"):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


def test_bundle_manifest_must_stay_inside_artifact_root(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    manifest_path, _manifest = _materialize_bundle(source_root)
    artifact_root = tmp_path / "workspace"
    artifact_root.mkdir()

    with pytest.raises(QueryBundleError, match="manifest escapes artifact root"):
        verify_query_review_bundle(
            manifest_path,
            repository_root=source_root,
            artifact_root=artifact_root,
        )


@pytest.mark.parametrize(
    ("field_name", "message"),
    (
        ("report_sha256", "registered official report"),
        ("audit_sha256", "registered raw-window audit source"),
    ),
)
def test_bundle_rejects_projection_query_outside_registered_evidence(
    tmp_path: Path,
    field_name: str,
    message: str,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    registry = json.loads(
        (tmp_path / "configs/paper_scenarios.json").read_text(encoding="utf-8")
    )
    projection_index = next(
        index
        for index, scenario in enumerate(registry["scenarios"])
        if scenario["reviewed_subscenario_projection"] is not None
    )
    scenario = registry["scenarios"][projection_index]
    evidence = scenario["reviewed_subscenario_projection"]["evidence"]
    official_report = evidence["official_report"]
    audit_source = evidence["raw_window_sources"][0]
    overrides = {
        "report_source_id": official_report["source_id"],
        "report_sha256": official_report["sha256"],
        "audit_source_id": audit_source["source_id"],
        "audit_sha256": audit_source["sha256"],
    }
    overrides[field_name] = _sha(f"wrong:{field_name}")
    artifact = _artifact(
        scenario["scenario_id"],
        projection_index + 1,
        review_sha256=tuple(
            binding.review_file_sha256
            for binding in manifest.entries[projection_index].independent_review_files
        ),
        **overrides,
    )
    raw = (artifact.to_json() + "\n").encode("utf-8")
    entry = manifest.entries[projection_index]
    artifact_path = tmp_path / entry.query_artifact_path
    artifact_path.write_bytes(raw)
    entries = list(manifest.entries)
    entries[projection_index] = QueryBundleEntry(
        scenario_id=entry.scenario_id,
        query_artifact_path=entry.query_artifact_path,
        query_artifact_file_sha256=hashlib.sha256(raw).hexdigest(),
        independent_review_files=entry.independent_review_files,
    )
    changed_manifest = QueryReviewBundleManifest(
        scenario_registry_path=manifest.scenario_registry_path,
        scenario_registry_file_sha256=manifest.scenario_registry_file_sha256,
        entries=tuple(entries),
    )
    manifest_path.write_text(
        json.dumps(changed_manifest.to_dict()),
        encoding="utf-8",
    )

    with pytest.raises(QueryBundleError, match=message):
        verify_query_review_bundle(manifest_path, repository_root=tmp_path)


def test_bundle_rejects_review_tampering_and_cli_emits_canonical_receipt(
    tmp_path: Path,
) -> None:
    manifest_path, manifest = _materialize_bundle(tmp_path)
    query_path = tmp_path / manifest.entries[0].query_artifact_path
    query = json.loads(query_path.read_text(encoding="utf-8"))
    query["reviews"][0]["reviewer_id"] = "forged-reviewer"
    forged_raw = (
        json.dumps(query, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    query_path.write_bytes(forged_raw)
    entries = list(manifest.entries)
    entries[0] = QueryBundleEntry(
        scenario_id=entries[0].scenario_id,
        query_artifact_path=entries[0].query_artifact_path,
        query_artifact_file_sha256=hashlib.sha256(forged_raw).hexdigest(),
        independent_review_files=entries[0].independent_review_files,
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
    assert (
        main(
            [
                "verify-query-bundle",
                "--manifest",
                str(manifest_path),
                "--repository-root",
                str(tmp_path / "clean"),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    receipt = json.loads(output.read_text(encoding="utf-8"))
    assert receipt["scenario_count"] == 26
    assert receipt["independent_review_file_count"] == 78
    assert receipt["review_record_count"] == 78
    assert len(receipt["verification_sha256"]) == 64


def test_query_bundle_schema_and_implementation_are_python39_compatible() -> None:
    schema = json.loads(
        (ROOT / "schemas" / "query_review_bundle.schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert schema["properties"]["entries"]["minItems"] == 26
    entry_schema = schema["properties"]["entries"]["items"]
    assert "independent_review_files" in entry_schema["required"]
    assert entry_schema["properties"]["independent_review_files"]["minItems"] == 3
    assert schema["properties"]["format_version"]["const"].endswith("-v3")
    review_schema = json.loads(
        (ROOT / "schemas" / "independent_query_review.schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        review_schema["properties"]["format_version"]["const"]
        == "attackweaver-independent-query-review.v1"
    )
    assert review_schema["properties"]["verdict"]["enum"] == ["approve", "revise"]
    source = (ROOT / "attackweaver" / "query_bundle.py").read_text(encoding="utf-8")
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
    shutil.copytree(source_root / "reviews", artifact_root / "reviews")
    (artifact_root / "query-review-bundle.json").write_bytes(manifest_path.read_bytes())

    verified = verify_query_review_bundle(
        "query-review-bundle.json",
        repository_root=repository_root,
        artifact_root=artifact_root,
    )
    assert len(verified.entries) == 26
