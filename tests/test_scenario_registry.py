import copy
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from attackweaver.graph import (
    CanonicalEdge,
    CanonicalGraph,
    CanonicalNode,
    CanonicalTriple,
    EntityType,
)
from attackweaver.ground_truth import AttackNodeAnnotation
from attackweaver.query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_sha256,
    compute_review_consensus_sha256,
)
from attackweaver.scenario_registry import (
    CandidateDomainArtifact,
    DATA_FAMILIES,
    DIRECT_CSV,
    PAPER_SCENARIO_SPECS,
    REVIEWED_SUBSCENARIO_PROJECTION,
    ScenarioRegistry,
    build_reviewed_candidate_domain,
    build_evaluation_plan,
    load_scenario_registry,
    materialize_reviewed_subscenario_ground_truth,
    select_scenarios,
)


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "configs" / "paper_scenarios.json"


def _payload():
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def _rehash(payload):
    content = copy.deepcopy(payload)
    content.pop("registry_sha256", None)
    canonical = json.dumps(
        content,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    payload["registry_sha256"] = hashlib.sha256(canonical).hexdigest()


def _write_payload(tmp_path, payload):
    path = tmp_path / "paper_scenarios.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _reviewed_query_artifact(*, report_sha256=None, audit_sha256=None):
    graph = CanonicalGraph(
        nodes=(
            CanonicalNode("audit-attack-a", EntityType.PROCESS, "raw-attack-a"),
            CanonicalNode("audit-attack-b", EntityType.FILE, "raw-attack-b"),
        ),
        edges=(CanonicalEdge("audit-attack-a", "WRITE", "audit-attack-b"),),
    )
    attack_nodes = ("audit-attack-a", "audit-attack-b")
    attack_edges = (CanonicalTriple("audit-attack-a", "WRITE", "audit-attack-b"),)
    report_sha256 = report_sha256 or _sha("reviewed report")
    audit_sha256 = audit_sha256 or _sha("reviewed audit window")
    extracted_sha256 = _sha("extractor output")
    verified_sha256 = canonical_graph_sha256(graph)
    consensus_sha256 = compute_review_consensus_sha256(
        approved=True,
        report_source_id="report-source",
        report_sha256=report_sha256,
        audit_source_id="audit-source",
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
            independent_review_sha256=_sha(f"independent-review-{index}"),
            report_source_id="report-source",
            report_sha256=report_sha256,
            audit_source_id="audit-source",
            audit_sha256=audit_sha256,
            extracted_query_sha256=extracted_sha256,
            verified_query_sha256=verified_sha256,
            attack_node_ids=attack_nodes,
            attack_edges=attack_edges,
            consensus_approved=True,
            consensus_sha256=consensus_sha256,
        )
        for index in (1, 2, 3)
    )
    return QueryGraphArtifact(
        artifact_id="reviewed-query",
        report_source_id="report-source",
        report_sha256=report_sha256,
        audit_source_id="audit-source",
        audit_sha256=audit_sha256,
        extractor_name="reviewed-extractor",
        extractor_version="immutable-v1",
        extractor_config_sha256=_sha("extractor-config"),
        extracted_query_sha256=extracted_sha256,
        graph=graph,
        reviews=reviews,
    )


def test_registry_closes_exact_paper_table_and_all_four_families():
    registry = load_scenario_registry(REGISTRY_PATH)

    assert len(registry.scenarios) == 26
    assert tuple(
        (
            row.order,
            row.scenario_id,
            row.scenario_name,
            row.data_source,
            row.data_family,
        )
        for row in registry.scenarios
    ) == PAPER_SCENARIO_SPECS
    assert tuple(row.order for row in registry.scenarios) == tuple(range(1, 27))
    assert {row.data_family for row in registry.scenarios} == set(DATA_FAMILIES)
    assert sum(row.materialization_mode == DIRECT_CSV for row in registry.scenarios) == 21
    assert (
        sum(
            row.materialization_mode == REVIEWED_SUBSCENARIO_PROJECTION
            for row in registry.scenarios
        )
        == 5
    )
    assert registry.to_dict() == _payload()


def test_direct_bindings_match_catalog_sources_and_historical_scenario_order():
    registry = load_scenario_registry(REGISTRY_PATH)
    manifest = json.loads(
        (ROOT / "data/ground_truth/catalog/annotation_manifest.json").read_text(
            encoding="utf-8"
        )
    )

    for scenario in registry.scenarios:
        if scenario.direct_csv is None:
            continue
        binding = scenario.direct_csv
        assert manifest["source_file_sha256"][binding.relative_path] == binding.source_sha256

    atlas_paths = [
        row.direct_csv.relative_path
        for row in registry.scenarios[10:20]
        if row.direct_csv is not None
    ]
    assert atlas_paths == [
        "atlasv2_h1/node_h1_s1.csv",
        "atlasv2_h1/node_h1_s2.csv",
        "atlasv2_h1/node_h1_s3.csv",
        "atlasv2_h1/node_h1_s4.csv",
        "atlasv2_h1/node_h1_m1.csv",
        "atlasv2_h1/node_h1_m2.csv",
        "atlasv2_h1/node_h1_m3.csv",
        "atlasv2_h1/node_h1_m4.csv",
        "atlasv2_h1/node_h1_m5.csv",
        "atlasv2_h1/node_h1_m6.csv",
    ]
    assert registry.scenarios[-1].direct_csv.relative_path == "h201/node_h201_0923.csv"


def test_projection_rows_expose_three_review_contract_without_instance_claims():
    registry = load_scenario_registry(REGISTRY_PATH)
    projected = [
        row
        for row in registry.scenarios
        if row.materialization_mode == REVIEWED_SUBSCENARIO_PROJECTION
    ]

    assert [row.order for row in projected] == [3, 5, 10, 21, 22]
    for row in projected:
        projection = row.reviewed_subscenario_projection
        assert projection is not None
        contract = projection.query_graph_artifact_contract
        assert contract.required_reviewer_count == 3
        assert contract.consensus_rule == "unanimous_approval_on_one_consensus_sha256"
        assert contract.reviewer_identity_rule == "three_distinct_caller_supplied_identities"
        assert len(projection.evidence.evidence_sha256) == 64
        assert len(projection.evidence.report_section_sha256) == 64
        assert len(projection.evidence.window_sha256) == 64
        assert len(projection.evidence.targets_sha256) == 64
        assert len(projection.evidence.iocs_sha256) == 64
        assert len(projection.evidence.candidate_slice_rule_sha256) == 64
        assert projection.materialize_ground_truth_inputs["annotation"] == (
            "parent_source_annotation_or_none"
        )
        assert projection.materialize_ground_truth_inputs["candidate_domain"] == (
            "evidence_bound_candidate_slice"
        )
        assert projection.materialize_ground_truth_inputs["query_graph_artifact"] == (
            "three_review_query_graph_artifact"
        )

        serialized = projection.to_dict()
        assert "reviewer_id" not in serialized
        assert "attack_node_ids" not in serialized
        assert "artifact_sha256" not in serialized

    assert projected[0].reviewed_subscenario_projection.parent_source_csv.relative_path == (
        "E3-THEIA/node_Phishing_E_mail_Link.csv"
    )
    assert projected[1].reviewed_subscenario_projection.parent_source_csv.relative_path == (
        "E3-TRACE/node_trace_e3_pine_0413.csv"
    )
    assert projected[2].reviewed_subscenario_projection.parent_source_csv is None
    assert projected[2].reviewed_subscenario_projection.evidence.report_section == (
        "TC Ground Truth Report E3 Update, Section 4.2, page 32"
    )
    assert "208.75.117.3" in projected[2].reviewed_subscenario_projection.evidence.iocs

    e5_parent_paths = {
        row.reviewed_subscenario_projection.parent_source_csv.relative_path
        for row in projected
        if row.order >= 21
    }
    assert e5_parent_paths == {
        "E5-THEIA/node_THEIA_1_Firefox_Drakon_APT_BinFmt_Elevate_Inject.csv"
    }


def test_reviewed_projection_materializes_hash_bound_ground_truth():
    registry = load_scenario_registry(REGISTRY_PATH)
    scenario = registry.scenarios[2]
    projection = scenario.reviewed_subscenario_projection
    parent = projection.parent_source_csv
    annotation = AttackNodeAnnotation(
        dataset_id="E3-THEIA",
        scenario_id=parent.annotation_scenario_id,
        relative_path=parent.relative_path,
        source_sha256=parent.source_sha256,
        source_bytes=2,
        source_row_count=2,
        duplicate_node_rows=0,
        node_ids=("raw-attack-a", "raw-attack-b"),
    )
    reviewed = _reviewed_query_artifact(
        report_sha256=projection.evidence.official_report.sha256,
        audit_sha256=projection.evidence.raw_window_sources[0].sha256,
    )
    graph = CanonicalGraph(
        nodes=(
            CanonicalNode("audit-attack-a", EntityType.PROCESS, "raw-attack-a"),
            CanonicalNode("audit-attack-b", EntityType.FILE, "raw-attack-b"),
            CanonicalNode("audit-benign", EntityType.PROCESS, "raw-benign"),
        ),
        edges=(CanonicalEdge("audit-attack-a", "WRITE", "audit-attack-b"),),
    )
    dataset_sha256 = _sha("scenario dataset")
    candidate_domain = build_reviewed_candidate_domain(
        registry,
        scenario.scenario_id,
        annotation=annotation,
        graph=graph,
        dataset_sha256=dataset_sha256,
        node_ids=("audit-attack-a", "audit-attack-b"),
        edges=(CanonicalTriple("audit-attack-a", "WRITE", "audit-attack-b"),),
    )

    ground_truth = materialize_reviewed_subscenario_ground_truth(
        registry,
        scenario.scenario_id,
        annotation=annotation,
        candidate_domain=candidate_domain,
        query_graph_artifact=reviewed,
        graph=graph,
        dataset_sha256=dataset_sha256,
        graph_pair_labels={"matched": True, "unmatched": False},
        edge_labels={"attack-edge": True},
    )

    assert ground_truth.scenario_id == scenario.scenario_id
    assert ground_truth.dataset_id == "E3-Theia"
    assert ground_truth.attack_node_ids == ("audit-attack-a", "audit-attack-b")
    assert ground_truth.source_sha256["parent_annotation"] == parent.source_sha256
    assert (
        ground_truth.source_sha256["query_graph_artifact"]
        == reviewed.artifact_sha256
    )
    assert ground_truth.source_sha256["query_consensus"] == reviewed.consensus_sha256
    assert ground_truth.source_sha256["scenario_registry"] == registry.registry_sha256
    assert (
        ground_truth.source_sha256["candidate_slice"]
        == candidate_domain.candidate_slice_sha256
    )
    assert ground_truth.source_sha256["evidence"] == projection.evidence.evidence_sha256


def test_reviewed_projection_materializer_rejects_unbound_inputs():
    registry = load_scenario_registry(REGISTRY_PATH)
    scenario = registry.scenarios[2]
    projection = scenario.reviewed_subscenario_projection
    parent = projection.parent_source_csv
    annotation = AttackNodeAnnotation(
        dataset_id="E3-THEIA",
        scenario_id=parent.annotation_scenario_id,
        relative_path=parent.relative_path,
        source_sha256="f" * 64,
        source_bytes=1,
        source_row_count=1,
        duplicate_node_rows=0,
        node_ids=("raw-attack-a",),
    )
    valid_annotation = AttackNodeAnnotation(
        dataset_id="E3-THEIA",
        scenario_id=parent.annotation_scenario_id,
        relative_path=parent.relative_path,
        source_sha256=parent.source_sha256,
        source_bytes=2,
        source_row_count=2,
        duplicate_node_rows=0,
        node_ids=("raw-attack-a", "raw-attack-b"),
    )
    reviewed = _reviewed_query_artifact(
        report_sha256=projection.evidence.official_report.sha256,
        audit_sha256=projection.evidence.raw_window_sources[0].sha256,
    )
    graph = CanonicalGraph(
        nodes=(
            CanonicalNode("audit-attack-a", EntityType.PROCESS, "raw-attack-a"),
            CanonicalNode("audit-attack-b", EntityType.FILE, "raw-attack-b"),
            CanonicalNode("audit-benign", EntityType.PROCESS, "raw-benign"),
        ),
        edges=(CanonicalEdge("audit-attack-a", "WRITE", "audit-attack-b"),),
    )
    dataset_sha256 = _sha("scenario dataset")
    candidate_domain = build_reviewed_candidate_domain(
        registry,
        scenario.scenario_id,
        annotation=valid_annotation,
        graph=graph,
        dataset_sha256=dataset_sha256,
        node_ids=("audit-attack-a", "audit-attack-b"),
        edges=(CanonicalTriple("audit-attack-a", "WRITE", "audit-attack-b"),),
    )

    with pytest.raises(ValueError, match="parent source binding"):
        materialize_reviewed_subscenario_ground_truth(
            registry,
            scenario.scenario_id,
            annotation=annotation,
            candidate_domain=candidate_domain,
            query_graph_artifact=reviewed,
            graph=graph,
            dataset_sha256=dataset_sha256,
        )
    with pytest.raises(ValueError, match="reviewed subscenario projection"):
        materialize_reviewed_subscenario_ground_truth(
            registry,
            registry.scenarios[0].scenario_id,
            annotation=annotation,
            candidate_domain=candidate_domain,
            query_graph_artifact=reviewed,
            graph=graph,
            dataset_sha256=dataset_sha256,
        )


def test_null_parent_projection_materializes_from_report_and_raw_window_evidence():
    registry = load_scenario_registry(REGISTRY_PATH)
    scenario = registry.scenarios[9]
    projection = scenario.reviewed_subscenario_projection
    assert projection.parent_source_csv is None
    reviewed = _reviewed_query_artifact(
        report_sha256=projection.evidence.official_report.sha256,
        audit_sha256=projection.evidence.raw_window_sources[0].sha256,
    )
    graph = CanonicalGraph(
        nodes=(
            CanonicalNode("audit-attack-a", EntityType.PROCESS, "raw-attack-a"),
            CanonicalNode("audit-attack-b", EntityType.FILE, "raw-attack-b"),
            CanonicalNode("audit-benign", EntityType.PROCESS, "raw-benign"),
        ),
        edges=(CanonicalEdge("audit-attack-a", "WRITE", "audit-attack-b"),),
    )
    dataset_sha256 = _sha("clearscope raw window")
    candidate_domain = build_reviewed_candidate_domain(
        registry,
        scenario.scenario_id,
        annotation=None,
        graph=graph,
        dataset_sha256=dataset_sha256,
        node_ids=("audit-attack-a", "audit-attack-b"),
        edges=(CanonicalTriple("audit-attack-a", "WRITE", "audit-attack-b"),),
    )

    result = materialize_reviewed_subscenario_ground_truth(
        registry,
        scenario.scenario_id,
        annotation=None,
        candidate_domain=candidate_domain,
        query_graph_artifact=reviewed,
        graph=graph,
        dataset_sha256=dataset_sha256,
    )

    assert result.attack_node_ids == ("audit-attack-a", "audit-attack-b")
    assert "parent_annotation" not in result.source_sha256
    assert result.source_sha256["official_report"] == (
        projection.evidence.official_report.sha256
    )


def test_materializer_enforces_reviewed_node_and_edge_candidate_containment():
    registry = load_scenario_registry(REGISTRY_PATH)
    scenario = registry.scenarios[2]
    projection = scenario.reviewed_subscenario_projection
    parent = projection.parent_source_csv
    annotation = AttackNodeAnnotation(
        dataset_id="E3-THEIA",
        scenario_id=parent.annotation_scenario_id,
        relative_path=parent.relative_path,
        source_sha256=parent.source_sha256,
        source_bytes=2,
        source_row_count=2,
        duplicate_node_rows=0,
        node_ids=("raw-attack-a", "raw-attack-b"),
    )
    reviewed = _reviewed_query_artifact(
        report_sha256=projection.evidence.official_report.sha256,
        audit_sha256=projection.evidence.raw_window_sources[0].sha256,
    )
    graph = CanonicalGraph(
        nodes=(
            CanonicalNode("audit-attack-a", EntityType.PROCESS, "raw-attack-a"),
            CanonicalNode("audit-attack-b", EntityType.FILE, "raw-attack-b"),
            CanonicalNode("audit-benign", EntityType.PROCESS, "raw-benign"),
        ),
        edges=(CanonicalEdge("audit-attack-a", "WRITE", "audit-attack-b"),),
    )
    dataset_sha256 = _sha("scenario dataset")
    node_restricted = build_reviewed_candidate_domain(
        registry,
        scenario.scenario_id,
        annotation=annotation,
        graph=graph,
        dataset_sha256=dataset_sha256,
        node_ids=("audit-attack-a", "audit-benign"),
        edges=(),
    )
    with pytest.raises(ValueError, match="attack nodes must be inside"):
        materialize_reviewed_subscenario_ground_truth(
            registry,
            scenario.scenario_id,
            annotation=annotation,
            candidate_domain=node_restricted,
            query_graph_artifact=reviewed,
            graph=graph,
            dataset_sha256=dataset_sha256,
        )

    edge_restricted = build_reviewed_candidate_domain(
        registry,
        scenario.scenario_id,
        annotation=annotation,
        graph=graph,
        dataset_sha256=dataset_sha256,
        node_ids=("audit-attack-a", "audit-attack-b"),
        edges=(),
    )
    with pytest.raises(ValueError, match="attack edges must be inside"):
        materialize_reviewed_subscenario_ground_truth(
            registry,
            scenario.scenario_id,
            annotation=annotation,
            candidate_domain=edge_restricted,
            query_graph_artifact=reviewed,
            graph=graph,
            dataset_sha256=dataset_sha256,
        )

    tampered = edge_restricted.to_dict()
    tampered["dataset_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="candidate_slice_sha256"):
        CandidateDomainArtifact.from_dict(tampered)


def test_materializer_rejects_review_artifacts_not_bound_to_registered_evidence():
    registry = load_scenario_registry(REGISTRY_PATH)
    scenario = registry.scenarios[9]
    graph = CanonicalGraph(
        nodes=(
            CanonicalNode("audit-attack-a", EntityType.PROCESS, "raw-attack-a"),
            CanonicalNode("audit-attack-b", EntityType.FILE, "raw-attack-b"),
            CanonicalNode("audit-benign", EntityType.PROCESS, "raw-benign"),
        ),
        edges=(CanonicalEdge("audit-attack-a", "WRITE", "audit-attack-b"),),
    )
    dataset_sha256 = _sha("clearscope raw window")
    candidate_domain = build_reviewed_candidate_domain(
        registry,
        scenario.scenario_id,
        annotation=None,
        graph=graph,
        dataset_sha256=dataset_sha256,
        node_ids=("audit-attack-a", "audit-attack-b"),
        edges=(CanonicalTriple("audit-attack-a", "WRITE", "audit-attack-b"),),
    )

    with pytest.raises(ValueError, match="official report"):
        materialize_reviewed_subscenario_ground_truth(
            registry,
            scenario.scenario_id,
            annotation=None,
            candidate_domain=candidate_domain,
            query_graph_artifact=_reviewed_query_artifact(),
            graph=graph,
            dataset_sha256=dataset_sha256,
        )


def test_selection_and_26_point_plan_preserve_canonical_order():
    registry = load_scenario_registry(REGISTRY_PATH)

    assert [
        len(select_scenarios(registry, data_families=(family,)))
        for family in DATA_FAMILIES
    ] == [10, 10, 5, 1]
    selected = select_scenarios(
        registry,
        scenario_ids=(registry.scenarios[25].scenario_id, registry.scenarios[0].scenario_id),
    )
    assert [row.order for row in selected] == [1, 26]

    plan = build_evaluation_plan(registry)
    assert len(plan) == 26
    assert [row.order for row in plan] == list(range(1, 27))
    assert len({row.scenario_entry_sha256 for row in plan}) == 26
    assert {row.registry_sha256 for row in plan} == {registry.registry_sha256}

    with pytest.raises(ValueError, match="unknown scenario_ids"):
        select_scenarios(registry, scenario_ids=("paper-999",))
    with pytest.raises(ValueError, match="duplicates"):
        select_scenarios(
            registry,
            scenario_ids=(registry.scenarios[0].scenario_id,) * 2,
        )


def test_registry_rejects_content_tampering_before_catalog_use(tmp_path):
    payload = _payload()
    payload["scenarios"][0]["direct_csv"]["source_sha256"] = "f" * 64

    with pytest.raises(ValueError, match="registry_sha256"):
        load_scenario_registry(_write_payload(tmp_path, payload), repository_root=ROOT)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (
            lambda payload: payload["scenarios"][0].update(
                scenario_id=payload["scenarios"][1]["scenario_id"]
            ),
            "paper table",
        ),
        (
            lambda payload: payload["scenarios"].reverse(),
            "paper table",
        ),
        (
            lambda payload: payload["scenarios"][0].update(data_family="atlas"),
            "paper table",
        ),
        (
            lambda payload: payload["scenarios"][0]["direct_csv"].update(
                annotation_scenario_id="E3-THEIA/node_Browser_Extension_Drakon_Dropper",
                relative_path="E3-THEIA/node_Browser_Extension_Drakon_Dropper.csv",
                source_sha256="3744eb81ee3b9c9daf913b98dd8a85335fbc1c29736ad345f7a13236ccb91250",
            ),
            "direct CSV",
        ),
        (
            lambda payload: payload["scenarios"][2][
                "reviewed_subscenario_projection"
            ]["query_graph_artifact_contract"].update(required_reviewer_count=2),
            "three-review protocol",
        ),
    ],
)
def test_registry_rejects_rehashed_semantic_tampering(payload_unused, mutation, match):
    # ``payload_unused`` is supplied by the fixture below so each parameter gets
    # an independent deep copy.
    payload = payload_unused
    mutation(payload)
    _rehash(payload)

    with pytest.raises(ValueError, match=match):
        ScenarioRegistry.from_dict(payload)


@pytest.fixture
def payload_unused():
    return _payload()


def test_loader_rejects_rehashed_source_digest_substitution(tmp_path):
    payload = _payload()
    payload["scenarios"][0]["direct_csv"]["source_sha256"] = "f" * 64
    _rehash(payload)

    with pytest.raises(ValueError, match="catalog annotation"):
        load_scenario_registry(
            _write_payload(tmp_path, payload),
            repository_root=ROOT,
        )


def test_loader_rejects_duplicate_json_keys(tmp_path):
    path = tmp_path / "duplicate.json"
    path.write_text(
        '{"format_version":"a","format_version":"b"}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_scenario_registry(path, repository_root=ROOT)


def test_registry_rejects_fully_rehashed_projection_evidence_substitution():
    payload = _payload()
    evidence = payload["scenarios"][9]["reviewed_subscenario_projection"]["evidence"]
    evidence["targets"] = sorted((*evidence["targets"], "unregistered-target"))
    evidence["targets_sha256"] = hashlib.sha256(
        json.dumps(
            evidence["targets"],
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    evidence_content = copy.deepcopy(evidence)
    evidence_content.pop("evidence_sha256")
    evidence["evidence_sha256"] = hashlib.sha256(
        json.dumps(
            evidence_content,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    _rehash(payload)

    with pytest.raises(ValueError, match="released evidence contract"):
        ScenarioRegistry.from_dict(payload)


def test_loader_verifies_byte_exact_local_projection_evidence(tmp_path):
    shutil.copytree(ROOT / "data", tmp_path / "data")
    configs = tmp_path / "configs"
    configs.mkdir()
    registry_path = configs / "paper_scenarios.json"
    registry_path.write_bytes(REGISTRY_PATH.read_bytes())
    event_path = (
        tmp_path
        / "data/ground_truth/evidence/PIDSMaker/E3-THEIA/event_Phishing_E_mail_Link.csv"
    )
    event_path.write_bytes(event_path.read_bytes() + b"tampered")

    with pytest.raises(ValueError, match="local evidence SHA-256"):
        load_scenario_registry(registry_path, repository_root=tmp_path)
