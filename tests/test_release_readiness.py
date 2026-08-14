from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from attackweaver.graph import CanonicalEdge, CanonicalGraph, CanonicalNode, EntityType
from attackweaver.pairs import (
    GraphPairArtifact,
    GraphPairManifest,
    ReportContainmentConfig,
    VF2LabelConfig,
)
from attackweaver.query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_sha256,
    compute_review_consensus_sha256,
)
from attackweaver.release_readiness import (
    ReleaseReadinessError,
    validate_release_readiness,
)
from attackweaver.scenario_evaluation import GroundTruthArtifact
from attackweaver.paper_suite_runner import (
    canonical_paper_suite_evaluator_sha256,
    validate_canonical_paper_suite_evaluator_command,
)


ROOT = Path(__file__).resolve().parents[1]


def _readiness_args(root: Path) -> dict:
    return {
        "repository_root": ROOT,
        "artifact_root": root,
        "graph_pairs_path": "graph-pairs.jsonl",
        "pair_split_path": "pair-split.json",
        "query_bundle_path": "query-review-bundle.json",
        "paper_suite_plan_path": "paper-suite-plan.json",
        "paper_suite_ledger_path": "paper-suite-ledger.json",
        "evidence_bundle_path": "evidence-bundle",
        "expected_bundle_sha256": "a" * 64,
    }


def test_release_readiness_lists_missing_evidence_without_fabricating_it(
    tmp_path: Path,
) -> None:
    with pytest.raises(ReleaseReadinessError) as raised:
        validate_release_readiness(**_readiness_args(tmp_path))
    message = str(raised.value)
    assert "release is incomplete" in message
    assert "graph-pair corpus" in message
    assert "pair split" in message
    assert "query-review bundle" in message
    assert "paper-suite plan" in message
    assert "paper-suite ledger" in message
    assert "evidence bundle" in message


def test_release_readiness_rejects_a_linked_release_artifact(tmp_path: Path) -> None:
    _touch_release_inputs(tmp_path)
    target = tmp_path / "real-graph-pairs.jsonl"
    target.write_text("{}\n", encoding="utf-8")
    linked = tmp_path / "graph-pairs.jsonl"
    linked.unlink()
    linked.symlink_to(target.name)

    with pytest.raises(ReleaseReadinessError, match="symbolic links"):
        validate_release_readiness(**_readiness_args(tmp_path))


def _touch_release_inputs(root: Path) -> None:
    for name in (
        "graph-pairs.jsonl",
        "pair-split.json",
        "query-review-bundle.json",
        "paper-suite-plan.json",
        "paper-suite-ledger.json",
    ):
        (root / name).write_text("{}\n", encoding="utf-8")
    (root / "evidence-bundle").mkdir(exist_ok=True)


def _mock_complete_release(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> SimpleNamespace:
    import attackweaver.release_readiness as readiness

    _touch_release_inputs(tmp_path)
    vf2 = VF2LabelConfig.from_dict(
        {
            "edge_label": "relation",
            "node_label": "type",
            "respect_direction": True,
            "subgraph_semantics": "monomorphic",
        }
    )
    report = ReportContainmentConfig.from_dict(
        {
            "containment_rule": "all_annotated_nodes_and_edges",
            "require_review_source_match": True,
        }
    )
    benign_pair = SimpleNamespace(
        manifest=SimpleNamespace(
            pair_id="benign-1",
            pair_kind="benign_derived",
            label=False,
            labeling_config_sha256=vf2.config_sha256,
            query_artifact_sha256=None,
            review_consensus_sha256=None,
        )
    )
    verified_entries = tuple(
        SimpleNamespace(
            scenario_id=f"paper-{index:03d}",
            query_artifact_sha256=f"{index:064x}",
            consensus_sha256=f"{100 + index:064x}",
            graph_sha256=f"{200 + index:064x}",
            review_record_sha256=(
                f"{300 + 3 * index:064x}",
                f"{301 + 3 * index:064x}",
                f"{302 + 3 * index:064x}",
            ),
        )
        for index in range(1, 27)
    )
    report_pairs = tuple(
        SimpleNamespace(
            manifest=SimpleNamespace(
                pair_id=f"report-{index:03d}",
                pair_kind="report_derived",
                label=True,
                labeling_config_sha256=report.config_sha256,
                query_artifact_sha256=entry.query_artifact_sha256,
                review_consensus_sha256=entry.consensus_sha256,
                query_graph_sha256=entry.graph_sha256,
            )
        )
        for index, entry in enumerate(verified_entries, start=1)
    )
    dataset = SimpleNamespace(
        pairs=(benign_pair, *report_pairs),
        manifest=SimpleNamespace(
            file_sha256="3" * 64,
            record_count=27,
            positive_count=26,
            negative_count=1,
        ),
    )
    split = SimpleNamespace(
        temporal_evidence=object(),
        manifest_sha256="4" * 64,
        train_pair_sha256=("5" * 64,),
        validation_pair_sha256=("6" * 64,),
        test_pair_sha256=("7" * 64,),
    )
    verification = SimpleNamespace(
        bundle_sha256="b" * 64,
        entries=verified_entries,
    )
    monkeypatch.setattr(
        readiness,
        "load_scenario_registry",
        lambda *_args, **_kwargs: SimpleNamespace(registry_sha256="c" * 64),
    )
    monkeypatch.setattr(readiness, "load_graph_pair_jsonl", lambda _path: dataset)
    monkeypatch.setattr(readiness, "load_pair_split_manifest", lambda _path: split)
    monkeypatch.setattr(readiness, "validate_pair_split", lambda *_args: (benign_pair,))
    monkeypatch.setattr(
        readiness,
        "verify_query_review_bundle",
        lambda *_args, **_kwargs: verification,
    )
    monkeypatch.setattr(
        readiness,
        "_validate_paper_suite_closure",
        lambda **_kwargs: {
            "completed_points": 5,
            "evaluator_id": "attackweaver-first-party-router",
            "evaluator_sha256": "d" * 64,
            "ledger_sha256": "9" * 64,
            "plan_sha256": "8" * 64,
            "source_tree_sha256": "e" * 64,
        },
    )
    monkeypatch.setattr(
        readiness,
        "_verify_anchored_bundle",
        lambda **_kwargs: {
            "bundle_sha256": "a" * 64,
            "measurement_files": 5,
            "verified_runs": 5,
        },
    )
    monkeypatch.setattr(
        readiness,
        "_validate_replayed_test_pair_labels",
        lambda **_kwargs: {"benign-1": False},
    )
    monkeypatch.setattr(
        readiness,
        "_validate_replayed_truth_closure",
        lambda **_kwargs: None,
    )
    return SimpleNamespace(
        benign_pair=benign_pair,
        dataset=dataset,
        report_pairs=report_pairs,
        verification=verification,
    )


def test_release_readiness_accepts_only_cross_bound_complete_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _mock_complete_release(monkeypatch, tmp_path)
    report = validate_release_readiness(**_readiness_args(tmp_path))
    payload = report.to_dict()
    assert payload["graph_pair_count"] == 27
    assert payload["benign_pair_count"] == 1
    assert payload["report_pair_count"] == 26
    assert payload["review_record_count"] == 78
    assert payload["paper_suite_completed_points"] == 5
    assert payload["paper_suite_evaluator_id"] == (
        "attackweaver-first-party-router"
    )
    assert payload["repository_source_tree_sha256"] == "e" * 64
    assert payload["evidence_bundle_verified_runs"] == 5
    assert len(payload["readiness_sha256"]) == 64


def test_release_readiness_rejects_bundle_that_omits_completed_rq_runs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _mock_complete_release(monkeypatch, tmp_path)
    import attackweaver.release_readiness as readiness

    monkeypatch.setattr(
        readiness,
        "_verify_anchored_bundle",
        lambda **_kwargs: {
            "bundle_sha256": "a" * 64,
            "measurement_files": 4,
            "verified_runs": 4,
        },
    )
    with pytest.raises(ReleaseReadinessError, match="different RQ run sets"):
        validate_release_readiness(**_readiness_args(tmp_path))


def test_release_bundle_receipt_requires_one_environment_snapshot_per_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import attackweaver.release_readiness as readiness

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "plan_sha256": "8" * 64,
                "source_ledger_sha256": "9" * 64,
            }
        ),
        encoding="utf-8",
    )
    receipt = {
        "aggregate_count": 1,
        "bundle_sha256": "a" * 64,
        "dependency_files": 1,
        "evidence_files": 5,
        "environment_snapshot_bindings": 4,
        "format_version": (
            "attackweaver.paper-reproduction-bundle-verification.v1"
        ),
        "measurement_files": 5,
        "plan_sha256": "8" * 64,
        "request_files": 5,
        "trust_anchor_sha256": "a" * 64,
        "verification_scope": "external_sha256_anchor",
        "verified_runs": 5,
    }
    monkeypatch.setattr(
        readiness.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=0,
            stdout=json.dumps(receipt),
            stderr="",
        ),
    )
    with pytest.raises(ReleaseReadinessError, match="environment snapshot"):
        readiness._verify_anchored_bundle(
            repository=ROOT,
            bundle_path=bundle,
            expected_bundle_sha256="a" * 64,
            expected_plan_sha256="8" * 64,
            expected_ledger_sha256="9" * 64,
        )


def test_release_readiness_rejects_external_or_self_signed_evaluator(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import attackweaver.release_readiness as readiness

    source_tree = SimpleNamespace(
        source_tree_sha256="1" * 64,
        to_dict=lambda: {"source_tree_sha256": "1" * 64},
    )
    monkeypatch.setattr(
        readiness,
        "build_repository_source_tree_binding",
        lambda _repository: source_tree,
    )
    monkeypatch.setattr(
        readiness,
        "canonical_paper_suite_evaluator_sha256",
        lambda _repository: "2" * 64,
    )
    external = SimpleNamespace(
        evaluator_id="external-evaluator",
        evaluator_sha256="3" * 64,
        artifacts=(),
    )
    with pytest.raises(ReleaseReadinessError, match="canonical first-party"):
        readiness._validate_first_party_execution_identity(
            repository=ROOT,
            artifacts=tmp_path,
            ledger=external,
        )

    self_signed = SimpleNamespace(
        evaluator_id="attackweaver-first-party-router",
        evaluator_sha256="3" * 64,
        artifacts=(),
    )
    with pytest.raises(ReleaseReadinessError, match="identity differs"):
        readiness._validate_first_party_execution_identity(
            repository=ROOT,
            artifacts=tmp_path,
            ledger=self_signed,
        )


def test_canonical_evaluator_identity_rejects_an_external_module(
    tmp_path: Path,
) -> None:
    routing = tmp_path / "routing.json"
    assets = tmp_path / "assets.json"
    routing.write_text("{}\n", encoding="utf-8")
    assets.write_text("{}\n", encoding="utf-8")
    command = [
        str(Path(sys.executable).resolve()),
        "-m",
        "attackweaver.paper_cell_evaluator",
        "--routing",
        str(routing.resolve()),
        "--assets",
        str(assets.resolve()),
        "--repository-root",
        str(ROOT),
        "--asset-root",
        str(tmp_path.resolve()),
    ]
    validate_canonical_paper_suite_evaluator_command(command, ROOT)
    assert len(canonical_paper_suite_evaluator_sha256(ROOT)) == 64

    command[2] = "external.evaluator"
    with pytest.raises(ValueError, match="first-party module"):
        validate_canonical_paper_suite_evaluator_command(command, ROOT)


def test_release_readiness_rejects_report_pair_outside_review_bundle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _mock_complete_release(monkeypatch, tmp_path)
    import attackweaver.release_readiness as readiness

    monkeypatch.setattr(
        readiness,
        "verify_query_review_bundle",
        lambda *_args, **_kwargs: SimpleNamespace(
            bundle_sha256="b" * 64,
            entries=(
                SimpleNamespace(
                    scenario_id="paper-outside",
                    query_artifact_sha256="d" * 64,
                    consensus_sha256="e" * 64,
                    graph_sha256="f" * 64,
                    review_record_sha256=("8" * 64, "9" * 64, "a" * 64),
                ),
            ),
        ),
    )
    with pytest.raises(ReleaseReadinessError, match="not bound"):
        validate_release_readiness(**_readiness_args(tmp_path))


def test_release_readiness_rejects_reviewed_query_without_report_pair(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state = _mock_complete_release(monkeypatch, tmp_path)
    import attackweaver.release_readiness as readiness

    incomplete_pairs = state.report_pairs[:-1]
    monkeypatch.setattr(
        readiness,
        "load_graph_pair_jsonl",
        lambda _path: SimpleNamespace(
            pairs=(state.benign_pair, *incomplete_pairs),
            manifest=SimpleNamespace(
                file_sha256="3" * 64,
                record_count=26,
                positive_count=25,
                negative_count=1,
            ),
        ),
    )
    with pytest.raises(ReleaseReadinessError, match="no report-derived graph pair"):
        validate_release_readiness(**_readiness_args(tmp_path))


def test_release_readiness_rejects_report_pair_query_graph_mismatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    state = _mock_complete_release(monkeypatch, tmp_path)
    state.report_pairs[0].manifest.query_graph_sha256 = "f" * 64

    with pytest.raises(ReleaseReadinessError, match="query graphs do not match"):
        validate_release_readiness(**_readiness_args(tmp_path))


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _replay_graph() -> CanonicalGraph:
    return CanonicalGraph(
        nodes=(
            CanonicalNode("file:replay-f", EntityType.FILE, "replay-f"),
            CanonicalNode("process:replay-p", EntityType.PROCESS, "replay-p"),
        ),
        edges=(CanonicalEdge("process:replay-p", "WRITE", "file:replay-f"),),
    )


def _query_artifact() -> QueryGraphArtifact:
    graph = _replay_graph()
    report_sha256 = _digest("reviewed-report")
    audit_sha256 = _digest("reviewed-audit")
    extracted_sha256 = _digest("extracted-query")
    verified_sha256 = canonical_graph_sha256(graph)
    attack_nodes = tuple(node.id for node in graph.nodes)
    attack_edges = tuple(edge.triple for edge in graph.edges)
    consensus_sha256 = compute_review_consensus_sha256(
        approved=True,
        report_source_id="reviewed-report",
        report_sha256=report_sha256,
        audit_source_id="reviewed-audit",
        audit_sha256=audit_sha256,
        extracted_query_sha256=extracted_sha256,
        verified_query_sha256=verified_sha256,
        attack_node_ids=attack_nodes,
        attack_edges=attack_edges,
    )
    reviews = tuple(
        ExpertReviewRecord(
            reviewer_id=f"reviewer-{index}",
            reviewer_role="doctoral_researcher_in_system_security",
            independent_review_sha256=_digest(f"independent-review-{index}"),
            report_source_id="reviewed-report",
            report_sha256=report_sha256,
            audit_source_id="reviewed-audit",
            audit_sha256=audit_sha256,
            extracted_query_sha256=extracted_sha256,
            verified_query_sha256=verified_sha256,
            attack_node_ids=attack_nodes,
            attack_edges=attack_edges,
            consensus_approved=True,
            consensus_sha256=consensus_sha256,
        )
        for index in range(3)
    )
    return QueryGraphArtifact(
        artifact_id="query:replay",
        report_source_id="reviewed-report",
        report_sha256=report_sha256,
        audit_source_id="reviewed-audit",
        audit_sha256=audit_sha256,
        extractor_name="fixture-extractor",
        extractor_version="1.0",
        extractor_config_sha256=_digest("extractor-config"),
        extracted_query_sha256=extracted_sha256,
        graph=graph,
        reviews=reviews,
    )


def test_test_pair_replay_rejects_self_resealed_benign_label(tmp_path: Path) -> None:
    import attackweaver.release_readiness as readiness

    graph = _replay_graph()
    vf2 = VF2LabelConfig(
        subgraph_semantics="monomorphic",
        node_label="type",
        edge_label="relation",
        respect_direction=True,
    )
    manifest = GraphPairManifest(
        pair_id="benign-replay",
        pair_kind="benign_derived",
        label=False,
        query_source_id="benign-query",
        query_source_sha256=_digest("benign-query"),
        candidate_source_id="benign-candidate",
        candidate_source_sha256=_digest("benign-candidate"),
        query_parent_graph_sha256=_digest("benign-query-parent"),
        candidate_parent_graph_sha256=_digest("benign-candidate-parent"),
        query_graph_sha256=canonical_graph_sha256(graph),
        candidate_graph_sha256=canonical_graph_sha256(graph),
        query_config_sha256=_digest("benign-query-config"),
        candidate_config_sha256=_digest("benign-candidate-config"),
        labeling_config_sha256=vf2.config_sha256,
        query_artifact_sha256=None,
        review_consensus_sha256=None,
        annotation_sha256=None,
    )
    pair = GraphPairArtifact(graph, graph, manifest)
    report = ReportContainmentConfig(
        containment_rule="all_annotated_nodes_and_edges",
        require_review_source_match=True,
    )
    with pytest.raises(ReleaseReadinessError, match="does not replay"):
        readiness._validate_replayed_test_pair_labels(
            dataset=SimpleNamespace(by_hash={pair.pair_sha256: pair}),
            split=SimpleNamespace(test_pair_sha256=(pair.pair_sha256,)),
            query_verification=SimpleNamespace(entries=()),
            artifacts=tmp_path,
            vf2_config=vf2,
            report_config=report,
        )


@pytest.mark.parametrize(
    ("label", "annotation_sha256", "message"),
    (
        (True, None, None),
        (False, None, "does not replay"),
        (True, "f" * 64, "reviewed lineage"),
    ),
)
def test_test_pair_replay_accepts_report_truth_and_rejects_tampering(
    tmp_path: Path,
    label: bool,
    annotation_sha256: str | None,
    message: str | None,
) -> None:
    import attackweaver.release_readiness as readiness

    query = _query_artifact()
    query_path = tmp_path / "query.json"
    query_path.write_text(query.to_json(), encoding="utf-8")
    report = ReportContainmentConfig(
        containment_rule="all_annotated_nodes_and_edges",
        require_review_source_match=True,
    )
    annotation = annotation_sha256 or readiness._reviewed_annotation_sha256(query)
    graph = query.graph
    manifest = GraphPairManifest(
        pair_id="report-replay",
        pair_kind="report_derived",
        label=label,
        query_source_id=query.report_source_id,
        query_source_sha256=query.report_sha256,
        candidate_source_id=query.audit_source_id,
        candidate_source_sha256=query.audit_sha256,
        query_parent_graph_sha256=query.graph_sha256,
        candidate_parent_graph_sha256=_digest("report-candidate-parent"),
        query_graph_sha256=query.graph_sha256,
        candidate_graph_sha256=canonical_graph_sha256(graph),
        query_config_sha256=query.extractor_config_sha256,
        candidate_config_sha256=_digest("report-candidate-config"),
        labeling_config_sha256=report.config_sha256,
        query_artifact_sha256=query.artifact_sha256,
        review_consensus_sha256=query.consensus_sha256,
        annotation_sha256=annotation,
    )
    pair = GraphPairArtifact(graph, graph, manifest)
    entry = SimpleNamespace(
        query_artifact_path=query_path.name,
        query_artifact_file_sha256=hashlib.sha256(query_path.read_bytes()).hexdigest(),
        query_artifact_sha256=query.artifact_sha256,
        consensus_sha256=query.consensus_sha256,
        graph_sha256=query.graph_sha256,
    )
    vf2 = VF2LabelConfig(
        subgraph_semantics="monomorphic",
        node_label="type",
        edge_label="relation",
        respect_direction=True,
    )
    arguments = {
        "dataset": SimpleNamespace(by_hash={pair.pair_sha256: pair}),
        "split": SimpleNamespace(test_pair_sha256=(pair.pair_sha256,)),
        "query_verification": SimpleNamespace(entries=(entry,)),
        "artifacts": tmp_path,
        "vf2_config": vf2,
        "report_config": report,
    }
    if message is None:
        assert readiness._validate_replayed_test_pair_labels(**arguments) == {
            "report-replay": True
        }
    else:
        with pytest.raises(ReleaseReadinessError, match=message):
            readiness._validate_replayed_test_pair_labels(**arguments)


def _truth_closure_bundle(
    root: Path,
    *,
    ground_truth_labels: dict[str, bool],
    domain_labels: dict[str, bool],
) -> Path:
    bundle = root / "bundle"
    dependency_directory = bundle / "dependencies" / "sha256"
    evidence_directory = bundle / "cells" / "evidence"
    dependency_directory.mkdir(parents=True)
    evidence_directory.mkdir(parents=True)
    scenario_sha256 = _digest("truth-closure-scenario")
    dataset_sha256 = _digest("truth-closure-dataset")
    truth = GroundTruthArtifact(
        scenario_id="truth-closure",
        dataset_id="truth-family",
        scenario_sha256=scenario_sha256,
        dataset_sha256=dataset_sha256,
        source_sha256={
            "scenario": scenario_sha256,
            "dataset": dataset_sha256,
        },
        all_node_ids=("attack-node", "benign-node"),
        attack_node_ids=("attack-node",),
        graph_pair_labels=ground_truth_labels,
        edge_labels=None,
    )
    truth_raw = json.dumps(
        truth.to_dict(), sort_keys=True, separators=(",", ":")
    ).encode("utf-8") + b"\n"
    truth_digest = hashlib.sha256(truth_raw).hexdigest()
    truth_path = dependency_directory / truth_digest
    truth_path.write_bytes(truth_raw)
    evidence = {
        "evaluation_domain": {
            "graph_labels": [
                {"example_id": pair_id, "label": label}
                for pair_id, label in sorted(domain_labels.items())
            ]
        },
        "producer_provenance": {
            "sources": [
                {
                    "file_sha256": truth_digest,
                    "role": "ground_truth:truth-closure",
                }
            ]
        },
    }
    evidence_path = evidence_directory / "000000.json"
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    evidence_digest = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    manifest = {
        "artifacts": [
            {
                "path": evidence_path.relative_to(bundle).as_posix(),
                "role": "evidence",
                "sha256": evidence_digest,
            },
            {
                "path": truth_path.relative_to(bundle).as_posix(),
                "role": "dependency",
                "sha256": truth_digest,
            },
        ]
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return bundle


@pytest.mark.parametrize("tampered_copy", ("ground_truth", "domain"))
def test_replayed_truth_closure_rejects_ground_truth_and_domain_drift(
    tmp_path: Path, tampered_copy: str
) -> None:
    import attackweaver.release_readiness as readiness

    expected = {"negative-pair": False, "positive-pair": True}
    ground_truth = dict(expected)
    domain = dict(expected)
    target = ground_truth if tampered_copy == "ground_truth" else domain
    target["negative-pair"] = True
    target["positive-pair"] = False
    bundle = _truth_closure_bundle(
        tmp_path,
        ground_truth_labels=ground_truth,
        domain_labels=domain,
    )
    with pytest.raises(ReleaseReadinessError, match="differs from replay"):
        readiness._validate_replayed_truth_closure(
            evidence_bundle=bundle,
            expected_labels=expected,
        )


def test_replayed_truth_closure_accepts_complete_independent_copies(
    tmp_path: Path,
) -> None:
    import attackweaver.release_readiness as readiness

    expected = {"negative-pair": False, "positive-pair": True}
    bundle = _truth_closure_bundle(
        tmp_path,
        ground_truth_labels=expected,
        domain_labels=expected,
    )
    readiness._validate_replayed_truth_closure(
        evidence_bundle=bundle,
        expected_labels=expected,
    )
