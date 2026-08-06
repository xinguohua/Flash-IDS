import hashlib

import pytest

from attackweaver.experiments import FiveRunPlan
from attackweaver.hunt import CommunityHuntResult, HuntManifest, HuntResult
from attackweaver.partition import PartitionResult
from attackweaver.reasoning import (
    CoverageDecision,
    PathStep,
    ReasoningPath,
    ReasoningResult,
)
from attackweaver.scenario_evaluation import (
    FiveRunScenarioInputs,
    GroundTruthArtifact,
    MeasuredRunRecord,
    PredictionArtifact,
    ScenarioEvaluationManifest,
    aggregate_26_scenarios,
    evaluate_scenario,
    export_scenario_jsonl,
    load_scenario_jsonl,
    prediction_from_hunt,
)


def _digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _ground_truth(index=0, *, with_graph=True, with_edges=True):
    scenario_id = f"scenario-{index:02d}"
    scenario_hash = _digest(scenario_id)
    dataset_hash = _digest("dataset")
    return GroundTruthArtifact(
        scenario_id=scenario_id,
        dataset_id="e3-trace",
        scenario_sha256=scenario_hash,
        dataset_sha256=dataset_hash,
        source_sha256={"scenario": scenario_hash, "dataset": dataset_hash},
        all_node_ids=(f"attack-{index}", f"benign-{index}"),
        attack_node_ids=(f"attack-{index}",),
        graph_pair_labels={f"positive-{index}": True, f"negative-{index}": False}
        if with_graph
        else None,
        edge_labels={f"event-{index}": True, f"noise-{index}": False}
        if with_edges
        else None,
    )


def _prediction(gt, *, run=0, node_ids=None, pair_ids=None, event_ids=None):
    index = int(gt.scenario_id.rsplit("-", 1)[1])
    return PredictionArtifact(
        scenario_id=gt.scenario_id,
        dataset_id=gt.dataset_id,
        ground_truth_sha256=gt.artifact_sha256,
        dataset_sha256=gt.dataset_sha256,
        source_sha256=gt.source_sha256,
        matched_pair_ids=(f"positive-{index}",) if pair_ids is None else pair_ids,
        reconstructed_node_ids=(f"attack-{index}",)
        if node_ids is None
        else node_ids,
        reconstructed_event_ids=(f"event-{index}",)
        if event_ids is None
        else event_ids,
        hunt_manifest_sha256=_digest(f"hunt-{run}-{index}"),
        checkpoint_sha256=_digest(f"checkpoint-{run}"),
        config_sha256=_digest("config"),
    )


def _manifest(index, run=0):
    truth = _ground_truth(index)
    return evaluate_scenario(truth, _prediction(truth, run=run))


def test_scenario_evaluation_computes_exact_graph_and_node_metrics():
    truth = _ground_truth()
    prediction = _prediction(
        truth,
        node_ids=("attack-0", "benign-0"),
        pair_ids=("positive-0", "negative-0"),
        event_ids=("event-0",),
    )
    result = evaluate_scenario(truth, prediction)

    assert result.graph_confusion.to_dict() == {"tp": 1, "tn": 0, "fp": 1, "fn": 0}
    assert result.node_confusion.to_dict() == {"tp": 1, "tn": 0, "fp": 1, "fn": 0}
    assert result.edge_confusion.to_dict() == {"tp": 1, "tn": 1, "fp": 0, "fn": 0}
    assert result.metrics["graph.accuracy"] == 0.5
    assert result.metrics["graph.f1"] == pytest.approx(2 / 3)
    assert result.metrics["node.coverage"] == 1.0
    assert result.metrics["node.precision"] == 0.5
    assert result.metrics["node.false_positive_rate"] == 1.0
    assert result.metrics["node.workload_reduction"] == 0.0

    decoded_truth = GroundTruthArtifact.from_dict(truth.to_dict())
    decoded_prediction = PredictionArtifact.from_dict(prediction.to_dict())
    decoded_result = ScenarioEvaluationManifest.from_dict(result.to_dict())
    assert decoded_truth.artifact_sha256 == truth.artifact_sha256
    assert decoded_prediction.artifact_sha256 == prediction.artifact_sha256
    assert decoded_result.manifest_sha256 == result.manifest_sha256
    assert GroundTruthArtifact.from_json(truth.to_json()) == decoded_truth
    assert PredictionArtifact.from_json(prediction.to_json()) == decoded_prediction
    assert (
        ScenarioEvaluationManifest.from_json(result.to_json()).manifest_sha256
        == result.manifest_sha256
    )

    tampered = result.to_dict()
    tampered["metrics"]["node.coverage"] = 0.25
    with pytest.raises(ValueError, match="does not match"):
        ScenarioEvaluationManifest.from_dict(tampered)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("reconstructed_node_ids", ("outside",), "out-of-domain"),
        ("matched_pair_ids", ("outside",), "out-of-domain"),
        ("reconstructed_event_ids", ("outside",), "out-of-domain"),
    ],
)
def test_scenario_evaluation_rejects_every_out_of_domain_prediction(field, value, match):
    truth = _ground_truth()
    kwargs = {
        "node_ids": ("attack-0",),
        "pair_ids": ("positive-0",),
        "event_ids": ("event-0",),
    }
    kwargs[
        {
            "reconstructed_node_ids": "node_ids",
            "matched_pair_ids": "pair_ids",
            "reconstructed_event_ids": "event_ids",
        }[field]
    ] = value
    with pytest.raises(ValueError, match=match):
        evaluate_scenario(truth, _prediction(truth, **kwargs))


def test_scenario_evaluation_rejects_source_mismatch_and_undeclared_domains():
    truth = _ground_truth()
    prediction = _prediction(truth)
    mismatched = PredictionArtifact(
        scenario_id=prediction.scenario_id,
        dataset_id=prediction.dataset_id,
        ground_truth_sha256=prediction.ground_truth_sha256,
        dataset_sha256=prediction.dataset_sha256,
        source_sha256={
            "scenario": truth.scenario_sha256,
            "dataset": "f" * 64,
        },
        matched_pair_ids=prediction.matched_pair_ids,
        reconstructed_node_ids=prediction.reconstructed_node_ids,
        reconstructed_event_ids=prediction.reconstructed_event_ids,
        hunt_manifest_sha256=prediction.hunt_manifest_sha256,
        checkpoint_sha256=prediction.checkpoint_sha256,
        config_sha256=prediction.config_sha256,
    )
    with pytest.raises(ValueError, match="dataset hash|source hashes"):
        evaluate_scenario(truth, mismatched)

    no_domains = _ground_truth(with_graph=False, with_edges=False)
    with pytest.raises(ValueError, match="graph-pair label domain"):
        evaluate_scenario(no_domains, _prediction(no_domains, event_ids=()))
    with pytest.raises(ValueError, match="edge-label domain"):
        evaluate_scenario(no_domains, _prediction(no_domains, pair_ids=()))


def test_prediction_from_hunt_binds_reasoning_ids_and_hashes():
    truth = _ground_truth()
    path = ReasoningPath(
        anchor_id="attack-0",
        steps=(PathStep("event-0", "attack-0", "benign-0"),),
    )
    reasoning = ReasoningResult(
        paths=(path,),
        coverage=CoverageDecision(True),
        termination="covered",
        rounds=1,
    )
    manifest = HuntManifest(
        query_fingerprint="1" * 64,
        provenance_fingerprint="2" * 64,
        partition_config={"gamma": 1.0},
        matching_config={"threshold": 0.5},
        reasoning_config={"top_k": 7},
        embedding_config={"dimension": 8},
        simplification={"enabled": True},
        asset_sha256={**truth.source_sha256, "matching_checkpoint": "4" * 64},
    )
    result = HuntResult(
        manifest=manifest,
        partition=PartitionResult(
            communities=(frozenset({"attack-0", "benign-0"}),),
            gamma=1.0,
            seed=7,
            weighted_edges=(),
        ),
        communities=(
            CommunityHuntResult(
                community_id=0,
                node_ids=("attack-0", "benign-0"),
                graph_fingerprint="3" * 64,
                match_probability=0.9,
                matched=True,
                raw_event_ids=("event-0", "noise-0"),
                relation_scores=(("event-0", 0.9),),
                entity_scores=(("attack-0", 0.9),),
            ),
        ),
        reasoning=reasoning,
        attack_event_ids=("event-0",),
        observed_event_count=2,
    )
    prediction = prediction_from_hunt(
        result,
        truth,
        checkpoint_sha256="4" * 64,
        pair_id_by_community={0: "positive-0"},
    )
    assert prediction.matched_pair_ids == ("positive-0",)
    assert prediction.reconstructed_event_ids == ("event-0",)
    assert prediction.reconstructed_node_ids == ("attack-0", "benign-0")
    assert len(prediction.hunt_manifest_sha256) == 64
    assert len(prediction.config_sha256) == 64

    bad_manifest = HuntManifest(
        query_fingerprint="1" * 64,
        provenance_fingerprint="2" * 64,
        partition_config={},
        matching_config={},
        reasoning_config={},
        embedding_config={},
        simplification={},
        asset_sha256={
            "scenario": truth.scenario_sha256,
            "dataset": "f" * 64,
            "matching_checkpoint": "4" * 64,
        },
    )
    bad_result = HuntResult(
        manifest=bad_manifest,
        partition=result.partition,
        communities=result.communities,
        reasoning=result.reasoning,
        attack_event_ids=result.attack_event_ids,
        observed_event_count=2,
    )
    with pytest.raises(ValueError, match="source hash"):
        prediction_from_hunt(
            bad_result,
            truth,
            checkpoint_sha256="4" * 64,
            pair_id_by_community={0: "positive-0"},
        )


def test_26_scenario_jsonl_macro_and_five_run_contract(tmp_path):
    manifests = tuple(_manifest(index) for index in range(26))
    summary = aggregate_26_scenarios(manifests)
    assert len(summary.scenario_ids) == 26
    assert summary.metrics["graph.accuracy"] == 1.0
    assert summary.metrics["node.coverage"] == 1.0

    path = tmp_path / "scenarios.jsonl"
    exported = export_scenario_jsonl(manifests, path)
    loaded, loaded_summary = load_scenario_jsonl(path)
    assert [row.scenario_id for row in loaded] == sorted(
        row.scenario_id for row in manifests
    )
    assert loaded_summary.summary_sha256 == exported.summary_sha256

    duplicate_json = path.read_text(encoding="utf-8").splitlines()[0]
    duplicate_path = tmp_path / "duplicate.jsonl"
    duplicate_path.write_text(
        duplicate_json[:-1] + ',"scenario_id":"duplicate"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_scenario_jsonl(duplicate_path)

    runs = []
    plan = FiveRunPlan.consecutive(40)
    for run_index, seed in enumerate(plan.seeds):
        run_manifests = tuple(_manifest(index, run=run_index) for index in range(26))
        runs.append(
            MeasuredRunRecord(
                run_id=f"run-{seed}",
                seed=seed,
                scenarios=run_manifests,
                stage_seconds={"end_to_end": 10.0 + run_index},
                host_peak_rss_bytes=1000 + run_index,
                gpu_peak_allocated_bytes=None,
                gpu_peak_reserved_bytes=None,
                gpu_peak_nvidia_smi_bytes=4_000 + run_index,
                llm_calls=26,
                prompt_tokens=2600,
                completion_tokens=1300,
                estimated_cost_usd=0.0,
                perturbation_manifest_sha256=_digest(f"perturbation-{run_index}"),
            )
        )
    decoded_run = MeasuredRunRecord.from_json(runs[0].to_json())
    assert decoded_run.artifact_sha256 == runs[0].artifact_sha256
    assert decoded_run.to_run_record().to_dict() == runs[0].to_run_record().to_dict()
    contract = FiveRunScenarioInputs(plan, tuple(reversed(runs)))
    records = contract.to_run_records()
    assert len(records) == 5
    assert tuple(record.seed for record in records) == plan.seeds
    assert records[0].numeric_metrics()["node.precision"] == 1.0
    assert records[0].numeric_metrics()["node.false_positive_rate"] == 0.0
    assert records[0].numeric_metrics()["node.workload_reduction"] == 0.5
    five_run = contract.aggregate()
    assert five_run.metrics["graph.accuracy"].mean == 1.0
    assert five_run.metrics["node.coverage"].sample_std == 0.0

    with pytest.raises(ValueError, match="exactly 26"):
        aggregate_26_scenarios(manifests[:-1])
