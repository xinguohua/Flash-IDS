from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Dict, Optional

import pytest

from attackweaver.baseline_inference import (
    BaselinePairPrediction,
    BaselinePredictionArtifact,
)
from attackweaver.baselines import BaselineManifest, load_baseline_config
from attackweaver.observation_domain import observation_domain_sha256
from attackweaver.paper_point_executor import (
    _ALLOWED_SUBCOMMANDS,
    _aggregate_native_stage_rows,
    _validate_baseline_method,
    _validate_community_pair_producers,
    _validate_rq2_matcher_explanation_lineage,
    EXECUTION_RECIPE_VERSION,
    execute_request,
)
from attackweaver.resource_monitor import ResourceSnapshot
from attackweaver.paper_point_routing import (
    RECIPE_INDEX_VERSION,
    build_first_party_routing,
)
from attackweaver.paper_suite import PaperRunPoint, build_paper_suite_plan
from attackweaver.paper_suite_runner import PaperSuiteRunSpec
from attackweaver.scenario_evaluation import GroundTruthArtifact, PredictionArtifact
from attackweaver.reproduction_workflow import build_repository_source_tree_binding


REPOSITORY = Path(__file__).resolve().parents[1]


def test_rq_routes_require_measured_matcher_and_explicit_volume_ingest():
    assert _ALLOWED_SUBCOMMANDS["RQ1"] == {
        "predict-baseline",
        "adapt-baseline-prediction",
        "predict-matcher",
        "adapt-matcher-prediction",
    }
    assert _ALLOWED_SUBCOMMANDS["RQ2"] == {
        "predict-matcher",
        "adapt-matcher-prediction",
        "explain-split",
    }
    assert "hunt" not in _ALLOWED_SUBCOMMANDS["RQ2"]
    assert "explain-pair" not in _ALLOWED_SUBCOMMANDS["RQ2"]
    assert "ingest-release" in _ALLOWED_SUBCOMMANDS["RQ5"]


def test_native_stage_aggregation_sums_intervals_and_preserves_missingness():
    first = ResourceSnapshot(
        elapsed_seconds=1.0,
        host_peak_rss_bytes=100,
        gpu_peak_allocated_bytes=200,
        gpu_peak_reserved_bytes=300,
        gpu_peak_nvidia_smi_bytes=400,
        host_available=True,
        gpu_available=True,
        nvidia_smi_available=True,
        notices=("first",),
    )
    second = ResourceSnapshot(
        elapsed_seconds=2.0,
        host_peak_rss_bytes=None,
        gpu_peak_allocated_bytes=250,
        gpu_peak_reserved_bytes=350,
        gpu_peak_nvidia_smi_bytes=None,
        host_available=False,
        gpu_available=True,
        nvidia_smi_available=False,
        notices=("second",),
    )
    result = _aggregate_native_stage_rows(
        source="hunt",
        rows={
            "search": (
                (
                    {
                        "started_monotonic_ns": 100,
                        "ended_monotonic_ns": 1_000_000_100,
                    },
                    first.to_dict(),
                ),
                (
                    {
                        "started_monotonic_ns": 500,
                        "ended_monotonic_ns": 2_000_000_500,
                    },
                    second.to_dict(),
                ),
            )
        },
    )["search"]
    assert result["ended_monotonic_ns"] - result["started_monotonic_ns"] == 3_000_000_000
    resources = result["resource_snapshot"]
    assert resources["elapsed_seconds"] == 3.0
    assert resources["host_available"] is False
    assert resources["host_peak_rss_bytes"] is None
    assert resources["gpu_available"] is True
    assert resources["gpu_peak_allocated_bytes"] == 250
    assert resources["gpu_peak_reserved_bytes"] == 350
    assert resources["nvidia_smi_available"] is False
    assert resources["gpu_peak_nvidia_smi_bytes"] is None


def test_rq2_matcher_and_explainer_must_share_exact_pair_files_and_test_membership():
    shared = {
        "pair_dataset_manifest_sha256": "1" * 64,
        "pair_dataset_file_sha256": "2" * 64,
        "pair_split_manifest_sha256": "3" * 64,
        "pair_split_file_sha256": "4" * 64,
        "transe_checkpoint_sha256": "5" * 64,
        "matcher_checkpoint_sha256": "6" * 64,
        "matcher_training_manifest_sha256": "7" * 64,
        "matcher_training_manifest_file_sha256": "8" * 64,
        "matcher_model_sha256": "9" * 64,
        "execution_seed": 2026,
        "matcher_training_seed": 2026,
    }
    matcher = SimpleNamespace(
        **shared,
        partition_pair_sha256=("a" * 64, "b" * 64),
    )
    batch = SimpleNamespace(
        **shared,
        test_pair_sha256=("a" * 64, "b" * 64),
    )
    _validate_rq2_matcher_explanation_lineage((matcher,), batch)

    mismatched_file = SimpleNamespace(
        **{**shared, "pair_dataset_file_sha256": "c" * 64},
        test_pair_sha256=batch.test_pair_sha256,
    )
    with pytest.raises(ValueError, match="different lineage"):
        _validate_rq2_matcher_explanation_lineage((matcher,), mismatched_file)

    mismatched_membership = SimpleNamespace(
        **shared,
        test_pair_sha256=("a" * 64, "d" * 64),
    )
    with pytest.raises(ValueError, match="different test pairs"):
        _validate_rq2_matcher_explanation_lineage(
            (matcher,), mismatched_membership
        )


def _canonical(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _write(path: Path, value: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(value))
    return path


def _h(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _baseline_prediction() -> dict[str, object]:
    config = load_baseline_config(REPOSITORY / "configs" / "baselines" / "poirot.json")
    manifest = BaselineManifest(
        method="Poirot",
        config=config.to_dict(),
        model_state_sha256=_h("model-state"),
        input_sha256=_h("baseline-input"),
        output_sha256=_h("baseline-output"),
    )
    edge = {
        "count": 1,
        "first_timestamp": None,
        "head": "n1",
        "last_timestamp": None,
        "relation": "WRITE",
        "tail": "n2",
    }
    records = tuple(
        BaselinePairPrediction(
            pair_id=pair_id,
            pair_sha256=_h(pair_id),
            label=label,
            logit=1.0 if label else -1.0,
            probability=0.8 if label else 0.2,
            matched=label,
            candidate_node_ids=("n1", "n2"),
            node_scores=(0.9, 0.1),
            candidate_edges=(edge,),
            edge_scores=(0.8,),
            forward_manifest_sha256=manifest.manifest_sha256,
        )
        for pair_id, label in (("p1", True), ("p2", False))
    )
    return BaselinePredictionArtifact(
        method="Poirot",
        partition="test",
        pair_dataset_manifest_sha256=_h("pair-manifest"),
        pair_dataset_file_sha256=_h("pair-file"),
        pair_split_manifest_sha256=_h("split"),
        transe_checkpoint_sha256=_h("transe"),
        baseline_checkpoint_sha256=_h("baseline-checkpoint"),
        baseline_checkpoint_manifest_sha256=_h("baseline-manifest"),
        baseline_model_state_sha256=_h("model-state"),
        report_embedding_artifact_sha256=None,
        report_embedding_file_sha256=None,
        require_paper_complete_checkpoint=True,
        forward_manifests={manifest.manifest_sha256: manifest.to_dict()},
        records=records,
        stage_seconds={},
        stage_resources={},
        stage_intervals={},
        execution_seed=2026,
    ).to_dict()


def _file_binding(path: Path) -> dict[str, object]:
    source = path.resolve()
    content = source.read_bytes()
    return {
        "bytes": len(content),
        "path": str(source),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def _point(rq: str = "RQ1", condition: str = "graph-pair-effectiveness"):
    return PaperRunPoint(
        rq=rq,
        table="fixture-table",
        unit_id="fixture-unit",
        method="Poirot",
        condition=condition,
        seed=2026,
        metrics=("graph.accuracy",),
        entrypoint="attackweaver execute-paper-point",
        scenario_id=None,
    )


def _spec(rq: str = "RQ1", condition: str = "graph-pair-effectiveness"):
    return PaperSuiteRunSpec(
        point=_point(rq, condition),
        plan_sha256=_h("plan"),
        input_sha256={"input": _h("input")},
    )


def _truth() -> GroundTruthArtifact:
    return GroundTruthArtifact(
        scenario_id="scenario-1",
        dataset_id="fixture-unit",
        scenario_sha256=_h("scenario"),
        dataset_sha256=_h("dataset"),
        source_sha256={
            "scenario": _h("scenario"),
            "dataset": _h("dataset"),
        },
        all_node_ids=("n1", "n2"),
        attack_node_ids=("n1",),
        graph_pair_labels={"p1": True, "p2": False},
        edge_labels=None,
    )


def _prediction(truth: GroundTruthArtifact) -> PredictionArtifact:
    return PredictionArtifact(
        scenario_id=truth.scenario_id,
        dataset_id=truth.dataset_id,
        ground_truth_sha256=truth.artifact_sha256,
        dataset_sha256=truth.dataset_sha256,
        source_sha256=truth.source_sha256,
        matched_pair_ids=("p1",),
        reconstructed_node_ids=("n1",),
        reconstructed_event_ids=tuple(),
        hunt_manifest_sha256=_h("measured-native-output"),
        checkpoint_sha256=_h("checkpoint"),
        config_sha256=_h("config"),
    )


def _domain(truth: GroundTruthArtifact, truth_file_sha: str):
    value = {
        "community_truth": None,
        "domain_sha256": "",
        "edge_labels": None,
        "format_version": "attackweaver.observation-domain.v1",
        "graph_labels": [
            {
                "example_id": "p1",
                "label": True,
                "scenario_id": "scenario-1",
                "source_asset_name": "truth",
            },
            {
                "example_id": "p2",
                "label": False,
                "scenario_id": "scenario-1",
                "source_asset_name": "truth",
            },
        ],
        "llm_policy": {
            "completion_cost_per_million_usd": None,
            "pricing_asset_name": None,
            "prompt_cost_per_million_usd": None,
            "required": False,
        },
        "node_labels": [
            {
                "label": True,
                "node_id": "n1",
                "scenario_id": "scenario-1",
                "source_asset_name": "truth",
            },
            {
                "label": False,
                "node_id": "n2",
                "scenario_id": "scenario-1",
                "source_asset_name": "truth",
            },
        ],
        "required_stages": ["search"],
        "scenario_ids": ["scenario-1"],
        "source_assets": {
            "truth": {
                "file_sha256": truth_file_sha,
                "kind": "ground_truth",
                "semantic_sha256": truth.artifact_sha256,
            }
        },
        "unit_id": "fixture-unit",
    }
    value["domain_sha256"] = observation_domain_sha256(value)
    return value


def _recipe(
    spec: PaperSuiteRunSpec, *, extra: Optional[Dict[str, object]] = None
):
    value = {
        "domain": {"asset_name": "domain", "request_asset": "domain"},
        "final": {
            "derive_community_from_hunts": False,
            "explanations": [],
            "hunt_results": [],
            "predictions": ["prediction"],
        },
        "format_version": EXECUTION_RECIPE_VERSION,
        "ground_truth": [{"asset_name": "truth", "request_asset": "truth"}],
        "operation": "graph_matching",
        "pricing": None,
        "pricing_source_document": None,
        "recipe_sha256": "",
        "request_assets": [
            "baseline_manifest",
            "domain",
            "policy",
            "source_tree",
            "truth",
        ],
        "source_tree": {"request_asset": "source_tree"},
        "spec_sha256": spec.spec_sha256,
        "stages": [
            {
                "commands": [
                    {
                        "arguments": [
                            {"literal": "--manifest"},
                            {"asset": "baseline_manifest"},
                            {"literal": "--seed"},
                            {"point": "seed"},
                            {"literal": "--device"},
                            {"literal": "cuda"},
                            {"literal": "--output"},
                            {"output": "baseline"},
                        ],
                        "command_id": "predict",
                        "outputs": {
                            "baseline": {
                                "path": "baseline.json",
                                "role": "baseline_prediction",
                                "scenario_id": None,
                            }
                        },
                        "source_asset": "source_tree",
                        "subcommand": "predict-baseline",
                        "timeout_seconds": 30,
                    },
                    {
                        "arguments": [
                            {"literal": "--baseline"},
                            {"output": "baseline"},
                            {"literal": "--ground-truth"},
                            {"asset": "truth"},
                            {"literal": "--policy"},
                            {"asset": "policy"},
                            {"literal": "--output"},
                            {"output": "prediction"},
                        ],
                        "command_id": "adapt",
                        "outputs": {
                            "prediction": {
                                "path": "prediction.json",
                                "role": "prediction",
                                "scenario_id": "scenario-1",
                            }
                        },
                        "source_asset": "source_tree",
                        "subcommand": "adapt-baseline-prediction",
                        "timeout_seconds": 30,
                    },
                ],
                "name": None,
            }
        ],
    }
    if extra:
        value.update(extra)
    semantic = dict(value)
    semantic.pop("recipe_sha256")
    value["recipe_sha256"] = hashlib.sha256(_canonical(semantic)[:-1]).hexdigest()
    return value


def _case(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    spec = _spec()
    truth = _truth()
    truth_path = _write(workspace / "inputs" / "truth.json", truth.to_dict())
    truth_sha = hashlib.sha256(truth_path.read_bytes()).hexdigest()
    domain_path = _write(workspace / "inputs" / "domain.json", _domain(truth, truth_sha))
    policy_path = _write(
        workspace / "inputs" / "policy.json",
        {
            "format_version": "test-policy",
            "node_score_threshold": 0.5,
        },
    )
    source_tree_path = _write(
        workspace / "inputs" / "source-tree.json",
        build_repository_source_tree_binding(REPOSITORY).to_dict(),
    )
    baseline_manifest_path = _write(
        workspace / "inputs" / "baseline-manifest.json", {"method": "Poirot"}
    )
    recipe_path = _write(workspace / "inputs" / "recipe.json", _recipe(spec))
    assets_manifest = _write(workspace / "assets.json", {"bound": True})
    routing_manifest = _write(workspace / "routing.json", {"bound": True})
    executable = Path(sys.executable).resolve()
    command = [
        str(executable),
        "-m",
        "attackweaver.cli",
        "execute-paper-point",
        "--recipe-asset",
        "recipe",
    ]
    request = {
        "assets": {
            "baseline_manifest": _file_binding(baseline_manifest_path),
            "domain": _file_binding(domain_path),
            "policy": _file_binding(policy_path),
            "recipe": _file_binding(recipe_path),
            "source_tree": _file_binding(source_tree_path),
            "truth": _file_binding(truth_path),
        },
        "assets_manifest": _file_binding(assets_manifest),
        "command": command,
        "command_files": {"0": _file_binding(executable)},
        "cwd": str(REPOSITORY),
        "environment_sha256": {
            name: hashlib.sha256(value.encode("utf-8")).hexdigest()
            for name, value in sorted(os.environ.items())
        },
        "protocol": "attackweaver.paper-cell-command.v3",
        "route_id": "fixture-route",
        "routing_manifest": _file_binding(routing_manifest),
        "specification": spec.to_dict(),
        "timeout_seconds": 60.0,
        "workspace_root": str(workspace.resolve()),
    }
    return request, truth, _prediction(truth), recipe_path


def test_first_party_executor_runs_typed_pipeline_and_raw_producer(
    tmp_path, monkeypatch
):
    request, _truth_artifact, prediction, _recipe_path = _case(tmp_path)

    def fake_run(argv, **kwargs):
        del kwargs
        output = Path(argv[argv.index("--output") + 1])
        if "predict-baseline" in argv:
            _write(output, _baseline_prediction())
        elif "adapt-baseline-prediction" in argv:
            _write(output, prediction.to_dict())
        else:  # pragma: no cover - protects the fixture itself
            raise AssertionError(argv)
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.chdir(REPOSITORY)
    monkeypatch.setattr(subprocess, "run", fake_run)
    result = execute_request(request, recipe_asset="recipe")

    workspace = Path(request["workspace_root"])
    evidence_path = workspace / result["evidence_path"]
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert evidence["observations"]["graph_observations"] == [
        {"example_id": "p1", "label": True, "predicted": True},
        {"example_id": "p2", "label": False, "predicted": False},
    ]
    roles = {row["role"] for row in evidence["producer_provenance"]["sources"]}
    assert "execution_record" in roles
    assert "execution_trace" in roles
    manifest = json.loads(
        (workspace / "producer-manifests" / f"{_point().run_id}.json").read_text(
            encoding="utf-8"
        )
    )
    record_binding = manifest["execution_record"]
    record_path = workspace / "producer-manifests" / record_binding["path"]
    assert hashlib.sha256(record_path.read_bytes()).hexdigest() == record_binding[
        "file_sha256"
    ]
    execution = json.loads(record_path.read_text(encoding="utf-8"))
    assert execution["request_sha256"] == evidence["request_sha256"]
    assert execution["format_version"] == "attackweaver.execution-record.v1"
    assert any(
        row["kind"] == "command_source"
        and row["path"].endswith("attackweaver/paper_point_executor.py")
        for row in execution["sources"]
    )
    assert [row["command_id"] for row in execution["commands"]] == [
        "predict",
        "adapt",
    ]


def test_executor_replay_is_rejected_before_command_execution(tmp_path, monkeypatch):
    request, _, prediction, _ = _case(tmp_path)

    def fake_run(argv, **kwargs):
        del kwargs
        output = Path(argv[argv.index("--output") + 1])
        _write(
            output,
            _baseline_prediction()
            if "predict-baseline" in argv
            else prediction.to_dict(),
        )
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.chdir(REPOSITORY)
    monkeypatch.setattr(subprocess, "run", fake_run)
    execute_request(request, recipe_asset="recipe")
    with pytest.raises(ValueError, match="already exists"):
        execute_request(request, recipe_asset="recipe")


def test_executor_rejects_recipe_metric_injection(tmp_path, monkeypatch):
    request, _, _, recipe_path = _case(tmp_path)
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    recipe["metrics"] = {"graph.accuracy": 0.997}
    semantic = dict(recipe)
    semantic.pop("recipe_sha256")
    recipe["recipe_sha256"] = hashlib.sha256(_canonical(semantic)[:-1]).hexdigest()
    recipe_path.write_bytes(_canonical(recipe))
    request["assets"]["recipe"] = _file_binding(recipe_path)
    monkeypatch.chdir(REPOSITORY)
    with pytest.raises(ValueError, match="extra=.*metrics"):
        execute_request(request, recipe_asset="recipe")


def test_executor_rejects_missing_or_extra_request_asset(tmp_path, monkeypatch):
    request, _, _, _ = _case(tmp_path)
    extra = _write(tmp_path / "extra.json", {"unused": True})
    request["assets"]["unused"] = _file_binding(extra)
    monkeypatch.chdir(REPOSITORY)
    with pytest.raises(ValueError, match="asset closure"):
        execute_request(request, recipe_asset="recipe")


def test_executor_rejects_output_path_escape(tmp_path, monkeypatch):
    request, _, _, recipe_path = _case(tmp_path)
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    recipe["stages"][0]["commands"][0]["outputs"]["baseline"]["path"] = (
        "../escape.json"
    )
    semantic = dict(recipe)
    semantic.pop("recipe_sha256")
    recipe["recipe_sha256"] = hashlib.sha256(_canonical(semantic)[:-1]).hexdigest()
    recipe_path.write_bytes(_canonical(recipe))
    request["assets"]["recipe"] = _file_binding(recipe_path)
    monkeypatch.chdir(REPOSITORY)
    with pytest.raises(ValueError, match="traversal-free"):
        execute_request(request, recipe_asset="recipe")


@pytest.mark.parametrize("rq", [f"RQ{index}" for index in range(1, 8)])
def test_every_rq_rejects_non_first_party_subcommand(tmp_path, monkeypatch, rq):
    request, _, _, recipe_path = _case(tmp_path)
    spec = _spec(rq)
    request["specification"] = spec.to_dict()
    recipe = _recipe(spec)
    recipe["operation"] = {
        "RQ1": "graph_matching",
        "RQ2": "edge_explanation",
        "RQ3": "component_ablation",
        "RQ4": "sensitivity",
        "RQ5": "runtime_scalability",
        "RQ6": "reconstruction_backend",
        "RQ7": "adversarial_robustness",
    }[rq]
    recipe["stages"][0]["commands"][0]["subcommand"] = "summarize-runs"
    semantic = dict(recipe)
    semantic.pop("recipe_sha256")
    recipe["recipe_sha256"] = hashlib.sha256(_canonical(semantic)[:-1]).hexdigest()
    recipe_path.write_bytes(_canonical(recipe))
    request["assets"]["recipe"] = _file_binding(recipe_path)
    monkeypatch.chdir(REPOSITORY)
    with pytest.raises(ValueError, match="not allowed"):
        execute_request(request, recipe_asset="recipe")


def test_complete_plan_uses_real_executor_and_routes_every_point():
    plan = build_paper_suite_plan(REPOSITORY)
    assert {point.entrypoint for point in plan.points} == {
        "attackweaver execute-paper-point"
    }
    index = {
        "format_version": RECIPE_INDEX_VERSION,
        "plan_sha256": plan.plan_sha256,
        "recipes": {
            point.run_id: {
                "asset_names": [f"recipe:{point.run_id}"],
                "recipe_asset": f"recipe:{point.run_id}",
                "timeout_seconds": 60,
            }
            for point in plan.points
        },
    }
    routing = build_first_party_routing(plan, index)
    assert len(routing["routes"]) == len(plan.points) == 2220
    assert all(
        route["command"][3] == "execute-paper-point"
        and route["command"][4] == "--recipe-asset"
        for route in routing["routes"]
    )


def test_complete_routing_rejects_one_missing_point():
    plan = build_paper_suite_plan(REPOSITORY)
    recipes = {
        point.run_id: {
            "asset_names": [f"recipe:{point.run_id}"],
            "recipe_asset": f"recipe:{point.run_id}",
            "timeout_seconds": 60,
        }
        for point in plan.points
    }
    recipes.pop(next(iter(recipes)))
    with pytest.raises(ValueError, match="every paper point"):
        build_first_party_routing(
            plan,
            {
                "format_version": RECIPE_INDEX_VERSION,
                "plan_sha256": plan.plan_sha256,
                "recipes": recipes,
            },
        )


def test_runtime_domain_executor_requires_one_benign_truth_across_all_consumers():
    def lit(value):
        return {"literal": value}

    def asset(value):
        return {"asset": value}

    def output(value):
        return {"output": value}

    producer_arguments = [
        lit("--events"), output("perturbed-events"),
        lit("--query-artifact"), asset("query"),
        lit("--node-ground-truth"), asset("truth"),
        lit("--source-pairs"), asset("pairs-source"),
        lit("--source-split"), asset("split-source"),
        lit("--domain-template"), asset("domain-template"),
        lit("--seed"), {"point": "seed"},
        lit("--event-perturbation"), output("perturbation"),
        lit("--perturbation-parent-events"), asset("parent-events"),
        lit("--perturbation-source-events"), asset("benign-events"),
        lit("--benign-ground-truth"), asset("benign-truth"),
        lit("--pairs-output"), output("pairs"),
        lit("--split-output"), output("split"),
        lit("--ground-truth-output"), output("derived-truth"),
        lit("--community-pair-map-output"), output("map"),
        lit("--domain-output"), output("fragment"),
    ]
    hunt_arguments = [
        lit("--events"), output("perturbed-events"),
        lit("--query-artifact"), asset("query"),
        lit("--ground-truth"), output("derived-truth"),
        lit("--graph-pairs"), output("pairs"),
        lit("--pair-split"), output("split"),
        lit("--community-pair-map"), output("map"),
        lit("--perturbation-manifest"), output("perturbation"),
        lit("--perturbation-parent-events"), asset("parent-events"),
        lit("--perturbation-source-events"), asset("benign-events"),
        lit("--perturbation-benign-ground-truth"), asset("benign-truth"),
    ]
    producer = (
        0,
        None,
        "domain",
        "materialize-community-domain",
        producer_arguments,
        ("pairs", "split", "derived-truth", "map", "fragment"),
        60.0,
        "source-tree",
    )
    hunt = (
        0,
        None,
        "hunt",
        "hunt",
        hunt_arguments,
        ("hunt-result",),
        60.0,
        "source-tree",
    )
    merger = (
        0,
        None,
        "merge",
        "merge-observation-domains",
        [lit("--domain"), output("fragment"), lit("--output"), output("domain")],
        ("domain",),
        60.0,
        "source-tree",
    )
    _validate_community_pair_producers((producer, hunt, merger))

    changed = list(hunt_arguments)
    index = changed.index(lit("--perturbation-benign-ground-truth"))
    changed[index + 1] = asset("different-benign-truth")
    changed_hunt = (*hunt[:4], changed, *hunt[5:])
    with pytest.raises(ValueError, match="benign-ground-truth"):
        _validate_community_pair_producers((producer, changed_hunt, merger))


def test_rq6_baseline_consumes_its_runtime_community_map() -> None:
    def lit(value: str) -> dict[str, str]:
        return {"literal": value}

    def asset(value: str) -> dict[str, str]:
        return {"asset": value}

    def output(value: str) -> dict[str, str]:
        return {"output": value}

    producer_arguments = [
        lit("--events"), asset("events"),
        lit("--query-artifact"), asset("query"),
        lit("--ground-truth"), asset("truth"),
        lit("--pairs"), asset("pairs"),
        lit("--split"), asset("split"),
        lit("--seed"), {"point": "seed"},
        lit("--output"), output("community-map"),
    ]
    prediction_arguments = [
        lit("--pairs"), asset("pairs"),
        lit("--split"), asset("split"),
        lit("--manifest"), asset("baseline-manifest"),
        lit("--seed"), {"point": "seed"},
        lit("--device"), lit("cuda"),
        lit("--scenario-ground-truth"), asset("truth"),
        lit("--scenario-report"), asset("report"),
        lit("--scenario-query-artifact"), asset("query"),
        lit("--scenario-events"), asset("events"),
        lit("--scenario-community-pair-map"), output("community-map"),
        lit("--output"), output("baseline-prediction"),
    ]
    adapter_arguments = [
        lit("--baseline"), output("baseline-prediction"),
        lit("--ground-truth"), asset("truth"),
        lit("--policy"), asset("policy"),
        lit("--output"), output("prediction"),
    ]
    producer = (
        0, None, "community", "materialize-community-pair-map",
        producer_arguments, ("community-map",), 60.0, "source-tree",
    )
    predict = (
        1, None, "predict", "predict-baseline",
        prediction_arguments, ("baseline-prediction",), 60.0, "source-tree",
    )
    adapt = (
        2, None, "adapt", "adapt-baseline-prediction",
        adapter_arguments, ("prediction",), 60.0, "source-tree",
    )

    _validate_community_pair_producers((producer, predict, adapt))
    manifest = _canonical({"method": "Poirot"})
    _validate_baseline_method(
        _spec("RQ6", "backend=baseline"),
        (predict, adapt),
        {
            "baseline-manifest": SimpleNamespace(
                cached_content=manifest,
                path=Path("baseline-manifest.json"),
                sha256=hashlib.sha256(manifest).hexdigest(),
                size=len(manifest),
            )
        },
    )

    changed = list(prediction_arguments)
    index = changed.index(lit("--scenario-events"))
    changed[index + 1] = asset("different-events")
    changed_prediction = (*predict[:4], changed, *predict[5:])
    with pytest.raises(ValueError, match="differ on --events/--scenario-events"):
        _validate_community_pair_producers((producer, changed_prediction, adapt))
