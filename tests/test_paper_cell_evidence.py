from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from attackweaver.observation_domain import (
    build_stage_only_observation_domain,
    validate_observation_domain,
)
from attackweaver.paper_cell_evidence import derive_paper_cell_metrics
from attackweaver.paper_suite import PaperRunPoint
from attackweaver.paper_suite_runner import PaperSuiteRunSpec
from evidence_fixture import ProducerCase, build_producer_case


REQUEST_SHA256 = "b" * 64


def _spec(*metrics: str, unit_id: str = "dataset") -> PaperSuiteRunSpec:
    return PaperSuiteRunSpec(
        point=PaperRunPoint(
            rq="RQ1",
            table="table",
            unit_id=unit_id,
            method="AttackWeaver",
            condition="condition",
            seed=2026,
            metrics=tuple(metrics),
            entrypoint="measured-worker",
        ),
        plan_sha256="a" * 64,
        input_sha256={"config.json": "c" * 64},
    )


def _case(tmp_path: Path, spec: PaperSuiteRunSpec) -> ProducerCase:
    return build_producer_case(
        tmp_path,
        output_kind="paper_cell",
        run_id=spec.point.run_id,
        seed=spec.point.seed,
        spec_sha256=spec.spec_sha256,
        unit_id=spec.point.unit_id,
        request_sha256=REQUEST_SHA256,
        include_edge=True,
        include_community=True,
        include_llm=True,
        required_stages=("search",),
    )


def _derive(
    spec: PaperSuiteRunSpec,
    evidence: dict[str, object],
    case: ProducerCase,
):
    return derive_paper_cell_metrics(
        spec,
        evidence,
        request_sha256=REQUEST_SHA256,
        available_asset_sha256=case.available_asset_sha256,
    )


def test_derives_all_metric_families_from_producer_sources(tmp_path: Path) -> None:
    names = (
        "graph.accuracy",
        "graph.precision",
        "graph.recall",
        "graph.f1",
        "graph.false_positive_rate",
        "node.coverage",
        "node.precision",
        "node.false_positive_rate",
        "node.workload_reduction",
        "edge.roc_auc",
        "community_f1",
        "stage_seconds.search",
        "stage_resources.search.host_peak_rss_bytes",
        "stage_resources.search.gpu_peak_nvidia_smi_bytes",
        "llm_calls",
        "total_tokens",
        "estimated_cost_usd",
    )
    spec = _spec(*names)
    case = _case(tmp_path, spec)
    metrics = _derive(spec, dict(case.evidence), case)
    assert tuple(metrics) == names
    assert metrics["graph.accuracy"] == pytest.approx(0.8)
    assert metrics["graph.precision"] == pytest.approx(0.9)
    assert metrics["graph.recall"] == pytest.approx(0.75)
    assert metrics["node.coverage"] == pytest.approx(0.8)
    assert metrics["node.workload_reduction"] == pytest.approx(0.55)
    assert metrics["edge.roc_auc"] == pytest.approx(1.0)
    assert metrics["community_f1"] == pytest.approx(16 / 19)
    assert metrics["total_tokens"] == 1500
    assert metrics["estimated_cost_usd"] == pytest.approx(0.004)


def test_label_free_stage_domain_derives_only_native_resource_metrics(
    tmp_path: Path,
) -> None:
    spec = _spec(
        "stage_seconds.search",
        "stage_resources.search.host_peak_rss_bytes",
        unit_id="OpTC-fixed-attack-scenario",
    )
    case = build_producer_case(
        tmp_path,
        output_kind="paper_cell",
        run_id=spec.point.run_id,
        seed=spec.point.seed,
        spec_sha256=spec.spec_sha256,
        unit_id=spec.point.unit_id,
        request_sha256=REQUEST_SHA256,
        required_stages=("search",),
        label_free_stage_only=True,
    )
    evidence = dict(case.evidence)
    assert evidence["evaluation_domain"]["source_assets"] == {}
    assert evidence["observations"]["graph_observations"] is None
    assert evidence["observations"]["node_observations"] is None
    assert not any(
        row["role"].startswith(("ground_truth:", "prediction:"))
        for row in evidence["producer_provenance"]["sources"]
    )
    metrics = _derive(spec, evidence, case)
    assert metrics["stage_seconds.search"] == pytest.approx(1.25)
    assert metrics["stage_resources.search.host_peak_rss_bytes"] == 4096


def test_stage_only_domain_builder_has_no_label_source_backdoor() -> None:
    domain = build_stage_only_observation_domain(
        unit_id="OpTC-fixed-attack-scenario",
        scenario_ids=("paper-026-optc-plain-powershell-empire",),
        required_stages=("search", "partition", "reconstruction"),
    )
    validated = validate_observation_domain(
        domain,
        available_asset_sha256={},
        expected_unit_id="OpTC-fixed-attack-scenario",
        expected_scenario_id=None,
    )
    assert validated["source_assets"] == {}
    assert all(
        validated[name] is None
        for name in ("graph_labels", "node_labels", "edge_labels", "community_truth")
    )


@pytest.mark.parametrize(
    "mutation",
    (
        "missing-edge",
        "aggregate-counts",
        "duplicate-graph-id",
        "duplicate-call-id",
        "changed-host-flag",
        "cherry-picked-row",
        "relabeled-row",
        "empty-llm",
        "changed-stage-time",
    ),
)
def test_handwritten_or_mutated_observations_are_never_accepted(
    tmp_path: Path, mutation: str
) -> None:
    spec = _spec(
        "graph.accuracy",
        "edge.roc_auc",
        "llm_calls",
        "stage_seconds.search",
    )
    case = _case(tmp_path, spec)
    evidence = deepcopy(case.evidence)
    observations = evidence["observations"]
    if mutation == "missing-edge":
        observations["edge_observations"] = None
    elif mutation == "aggregate-counts":
        observations["graph_confusion"] = {"tp": 9, "tn": 7, "fp": 1, "fn": 3}
    elif mutation == "duplicate-graph-id":
        rows = observations["graph_observations"]
        rows[1]["example_id"] = rows[0]["example_id"]
    elif mutation == "duplicate-call-id":
        calls = observations["llm_calls"]
        calls[1]["call_id"] = calls[0]["call_id"]
    elif mutation == "changed-host-flag":
        observations["stage_resources"]["search"]["host_available"] = 1
    elif mutation == "cherry-picked-row":
        observations["graph_observations"].pop()
    elif mutation == "relabeled-row":
        observations["graph_observations"][0]["label"] = False
    elif mutation == "empty-llm":
        observations["llm_calls"] = []
    elif mutation == "changed-stage-time":
        observations["stage_resources"]["search"]["elapsed_seconds"] = 9.0
    else:  # pragma: no cover - parametrization is exhaustive
        raise AssertionError(mutation)
    with pytest.raises(ValueError, match="rebuilt producer envelope"):
        _derive(spec, evidence, case)


def test_evidence_must_bind_exact_request_and_specification(tmp_path: Path) -> None:
    spec = _spec("graph.accuracy")
    case = _case(tmp_path, spec)
    evidence = deepcopy(case.evidence)
    evidence["request_sha256"] = "d" * 64
    with pytest.raises(ValueError, match="current request"):
        _derive(spec, evidence, case)

    evidence = deepcopy(case.evidence)
    evidence["spec_sha256"] = "e" * 64
    with pytest.raises(ValueError, match="spec_sha256 mismatch"):
        _derive(spec, evidence, case)


def test_all_scenario_partition_metric_still_requires_26_pairs(
    tmp_path: Path,
) -> None:
    spec = _spec("community_f1", unit_id="all-26-paper-scenarios")
    case = _case(tmp_path, spec)
    with pytest.raises(ValueError, match="exactly 26"):
        _derive(spec, dict(case.evidence), case)


def test_missing_or_forged_producer_provenance_is_rejected(tmp_path: Path) -> None:
    spec = _spec("graph.accuracy")
    case = _case(tmp_path, spec)
    missing = deepcopy(case.evidence)
    del missing["producer_provenance"]
    with pytest.raises(ValueError, match="paper-cell evidence keys"):
        _derive(spec, missing, case)

    forged = deepcopy(case.evidence)
    forged["producer_provenance"]["manifest_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="rebuilt producer envelope"):
        _derive(spec, forged, case)
