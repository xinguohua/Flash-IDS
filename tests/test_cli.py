import hashlib
import json

import pytest

from attackweaver.cli import main
from attackweaver.graph import CanonicalEdge, CanonicalGraph, CanonicalNode, EntityType
from attackweaver.query import canonical_graph_dict
from attackweaver.scenario_evaluation import (
    GroundTruthArtifact,
    MeasuredRunRecord,
    PredictionArtifact,
    evaluate_scenario,
    export_scenario_jsonl,
)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _scenario_artifacts(index: int, *, run: int = 0):
    scenario_id = f"scenario-{index:02d}"
    scenario_sha256 = _sha256(scenario_id)
    dataset_sha256 = _sha256("e3-trace")
    ground_truth = GroundTruthArtifact(
        scenario_id=scenario_id,
        dataset_id="e3-trace",
        scenario_sha256=scenario_sha256,
        dataset_sha256=dataset_sha256,
        source_sha256={
            "report": scenario_sha256,
            "audit_events": dataset_sha256,
        },
        all_node_ids=(f"attack-{index}", f"benign-{index}"),
        attack_node_ids=(f"attack-{index}",),
        graph_pair_labels={
            f"positive-{index}": True,
            f"negative-{index}": False,
        },
        edge_labels={f"event-{index}": True, f"noise-{index}": False},
    )
    prediction = PredictionArtifact(
        scenario_id=scenario_id,
        dataset_id="e3-trace",
        ground_truth_sha256=ground_truth.artifact_sha256,
        dataset_sha256=dataset_sha256,
        source_sha256=ground_truth.source_sha256,
        matched_pair_ids=(f"positive-{index}",),
        reconstructed_node_ids=(f"attack-{index}",),
        reconstructed_event_ids=(f"event-{index}",),
        hunt_manifest_sha256=_sha256(f"hunt-{run}-{index}"),
        checkpoint_sha256=_sha256("checkpoint"),
        config_sha256=_sha256("configuration"),
    )
    return ground_truth, prediction


def _canonical_chain(prefix: str, edge_count: int) -> CanonicalGraph:
    nodes = tuple(
        CanonicalNode(
            id=f"{prefix}-{index}",
            type=EntityType.PROCESS if index % 2 == 0 else EntityType.FILE,
            raw_id=f"{prefix}-raw-{index}",
            namespace=prefix,
        )
        for index in range(edge_count + 1)
    )
    edges = tuple(
        CanonicalEdge(
            head=nodes[index].id,
            relation="READ" if index % 2 == 0 else "WRITE",
            tail=nodes[index + 1].id,
            first_timestamp=index,
            last_timestamp=index,
        )
        for index in range(edge_count)
    )
    return CanonicalGraph(nodes=nodes, edges=edges)


def test_demo_is_grounded_and_offline(capsys) -> None:
    assert main(["demo"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["termination"] == "covered"
    observed_ids = {
        triple["edge_id"]
        for path in payload["paths"]
        for triple in path["observed_triples"]
    }
    returned_ids = {edge_id for path in payload["paths"] for edge_id in path["edge_ids"]}
    assert returned_ids <= observed_ids


def test_reason_reads_only_supplied_candidate_ids(tmp_path, capsys) -> None:
    triples = tmp_path / "triples.jsonl"
    triples.write_text(
        json.dumps(
            {
                "edge_id": "only-edge",
                "source": "a",
                "relation": "EXEC",
                "target": "b",
                "timestamp": 1,
                "score": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        main(
            [
                "reason",
                "--triples",
                str(triples),
                "--report",
                "execute",
                "--anchor",
                "a",
                "--required-relation",
                "EXEC",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["paths"][0]["edge_ids"] == ["only-edge"]


def test_validate_corpus_uses_explicit_evaluation_manifest(tmp_path, capsys) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        json.dumps(
            {
                "sample_id": "train-1",
                "task": "step_selection",
                "instruction": "Choose an observed candidate.",
                "input": "Report and candidates",
                "output": "A",
                "source_dataset": "training-source",
                "record_sha256": "a" * 64,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    evaluation_manifest = tmp_path / "evaluation.json"
    evaluation_manifest.write_text(
        json.dumps(
            {
                "source_ids": ["heldout-source"],
                "record_sha256": ["b" * 64],
            }
        ),
        encoding="utf-8",
    )

    assert (
        main(
            [
                "validate-corpus",
                str(corpus),
                "--allow-nonpaper-counts",
                "--evaluation-manifest",
                str(evaluation_manifest),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["evaluation_manifest"]["source_id_count"] == 1

    corpus.write_text(
        json.dumps(
            {
                "sample_id": "train-1",
                "task": "step_selection",
                "instruction": "Choose an observed candidate.",
                "input": "Report and candidates",
                "output": "A",
                "source_dataset": "training-source",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "validate-corpus",
                str(corpus),
                "--allow-nonpaper-counts",
                "--evaluation-manifest",
                str(evaluation_manifest),
            ]
        )
    assert exc_info.value.code == 2
    assert "lack record_sha256" in capsys.readouterr().err


def test_extract_query_command_emits_span_grounded_artifact(capsys) -> None:
    report = "Evidence: process:browser --[WRITE]-> file:payload"
    assert main(["extract-query", "--report", report]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["graph"]["edges"][0]["relation"] == "WRITE"
    assert payload["evidence_spans"][0]["text"] in report
    assert len(payload["artifact_sha256"]) == 64


def test_ingest_command_adapts_events_and_writes_manifest(tmp_path, capsys) -> None:
    source = tmp_path / "events.jsonl"
    source.write_text(
        json.dumps(
            {
                "event_id": "e1",
                "actor_id": "p1",
                "actor_type": "PROCESS",
                "object_id": "f1",
                "object_type": "FILE",
                "relation": "WRITE",
                "timestamp": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "normalized.jsonl"
    assert (
        main(
            [
                "ingest",
                "atlas",
                "--input",
                str(source),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["events"] == 1
    row = json.loads(output.read_text(encoding="utf-8"))
    assert row["event_id"] == "e1"
    assert row["relation"] == "WRITE"
    assert output.with_suffix(".jsonl.manifest.json").is_file()


def test_build_graph_and_train_transe_materialize_hashed_artifacts(
    tmp_path, capsys
) -> None:
    events = tmp_path / "events.jsonl"
    rows = [
        {
            "event_id": "e1",
            "actor_id": "p1",
            "actor_type": "PROCESS",
            "object_id": "f1",
            "object_type": "FILE",
            "relation": "WRITE",
            "timestamp": 1,
            "namespace": "scenario",
        },
        {
            "event_id": "e2",
            "actor_id": "p2",
            "actor_type": "PROCESS",
            "object_id": "f1",
            "object_type": "FILE",
            "relation": "READ",
            "timestamp": 2,
            "namespace": "scenario",
        },
    ]
    events.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    graph = tmp_path / "graph.json"
    assert (
        main(["build-graph", "--events", str(events), "--output", str(graph)])
        == 0
    )
    graph_summary = json.loads(capsys.readouterr().out)
    assert graph_summary["node_count"] == 3
    assert graph_summary["edge_count"] == 2
    assert len(graph_summary["graph_sha256"]) == 64

    config = tmp_path / "transe.json"
    config.write_text(
        json.dumps(
            {
                "embedding_dim": 4,
                "learning_rate": 0.01,
                "epochs": 1,
                "batch_size": 2,
                "margin": 1.0,
                "negatives_per_positive": 1,
                "p_norm": 1,
                "seed": 7,
                "weight_decay": 0.0,
                "normalize_entities": True,
                "corrupt_head_probability": 0.5,
                "init_bound": 1.0,
            }
        ),
        encoding="utf-8",
    )
    checkpoint = tmp_path / "transe.pt"
    assert (
        main(
            [
                "train-transe",
                "--graph",
                str(graph),
                "--config",
                str(config),
                "--output",
                str(checkpoint),
            ]
        )
        == 0
    )
    training_summary = json.loads(capsys.readouterr().out)
    assert training_summary["training_triple_count"] == 2
    assert len(training_summary["checkpoint_sha256"]) == 64
    assert checkpoint.is_file()
    assert checkpoint.with_suffix(".pt.manifest.json").is_file()


def test_evaluate_scenario_command_writes_verified_manifest(tmp_path, capsys) -> None:
    ground_truth, prediction = _scenario_artifacts(0)
    ground_truth_path = tmp_path / "ground-truth.json"
    prediction_path = tmp_path / "prediction.json"
    output = tmp_path / "evaluation.json"
    ground_truth_path.write_text(ground_truth.to_json(), encoding="utf-8")
    prediction_path.write_text(prediction.to_json(), encoding="utf-8")

    assert (
        main(
            [
                "evaluate-scenario",
                "--ground-truth",
                str(ground_truth_path),
                "--prediction",
                str(prediction_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == ""
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["graph_confusion"] == {"tp": 1, "tn": 1, "fp": 0, "fn": 0}
    assert payload["node_confusion"] == {"tp": 1, "tn": 1, "fp": 0, "fn": 0}
    assert payload["metrics"]["node.workload_reduction"] == 0.5


def test_aggregate_scenarios_command_materializes_measured_run(
    tmp_path, capsys, monkeypatch
) -> None:
    manifests = []
    artifacts = []
    for index in range(26):
        ground_truth, prediction = _scenario_artifacts(index)
        artifacts.append((ground_truth, prediction))
        manifests.append(evaluate_scenario(ground_truth, prediction))
    evaluations = tmp_path / "evaluations.jsonl"
    export_scenario_jsonl(manifests, evaluations)

    def write_source(name, payload):
        path = (tmp_path / name).resolve()
        content = (
            json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            + b"\n"
        )
        path.write_bytes(content)
        return path, hashlib.sha256(content).hexdigest()

    scenario_ids = [row.scenario_id for row in manifests]
    domain_payload = {
        "llm_policy": {
            "completion_cost_per_million_usd": 4.0,
            "pricing_asset_name": "pricing",
            "prompt_cost_per_million_usd": 2.0,
            "required": True,
        },
        "scenario_ids": scenario_ids,
    }
    domain_path, domain_hash = write_source("domain.json", domain_payload)
    record_path, record_hash = write_source(
        "execution-record.json",
        {
            "format_version": "attackweaver.execution-record.test-v1",
            "run_id": "run-2026",
            "spec_sha256": _sha256("specification"),
        },
    )
    trace_path, trace_hash = write_source(
        "execution-trace.json", {"artifact": "typed producer trace"}
    )
    provenance_sources = [
        {
            "file_sha256": domain_hash,
            "path": str(domain_path),
            "role": "domain",
        },
        {
            "file_sha256": record_hash,
            "path": str(record_path),
            "role": "execution_record",
        },
        {
            "file_sha256": trace_hash,
            "path": str(trace_path),
            "role": "execution_trace",
        },
    ]
    for index, (ground_truth, prediction) in enumerate(artifacts):
        truth_path, truth_hash = write_source(
            f"ground-truth-{index:02d}.json", ground_truth.to_dict()
        )
        prediction_path, prediction_hash = write_source(
            f"prediction-{index:02d}.json", prediction.to_dict()
        )
        provenance_sources.extend(
            (
                {
                    "file_sha256": truth_hash,
                    "path": str(truth_path),
                    "role": f"ground_truth:truth-{index:02d}",
                },
                {
                    "file_sha256": prediction_hash,
                    "path": str(prediction_path),
                    "role": f"prediction:{prediction.scenario_id}",
                },
            )
        )
    provenance = {
        "manifest_file_sha256": _sha256("producer-manifest-file"),
        "manifest_sha256": _sha256("producer-manifest"),
        "sources": tuple(
            sorted(
                provenance_sources,
                key=lambda row: (row["role"], row["path"], row["file_sha256"]),
            )
        ),
    }
    monkeypatch.setattr(
        "attackweaver.cli.verify_producer_provenance", lambda evidence: provenance
    )
    evidence_payload = {
        "evaluation_domain": domain_payload,
        "format_version": "attackweaver-experiment-evidence-v3",
        "observations": {
            "llm_calls": [
                {
                    "call_id": "call-1",
                    "completion_tokens": 800,
                    "prompt_tokens": 1600,
                    "usage_source_sha256": _sha256("usage-source-1"),
                },
                {
                    "call_id": "call-2",
                    "completion_tokens": 500,
                    "prompt_tokens": 1000,
                    "usage_source_sha256": _sha256("usage-source-2"),
                },
            ],
            "stage_resources": {
                "end_to_end": {
                    "elapsed_seconds": 12.5,
                    "gpu_available": False,
                    "gpu_peak_allocated_bytes": None,
                    "gpu_peak_nvidia_smi_bytes": None,
                    "gpu_peak_reserved_bytes": None,
                    "host_available": True,
                    "host_peak_rss_bytes": 4096,
                    "notices": [],
                    "nvidia_smi_available": False,
                }
            },
            "stage_seconds": {"end_to_end": 12.5},
        },
        "producer_provenance": {"test": True},
        "run_id": "run-2026",
        "seed": 2026,
        "spec_sha256": _sha256("specification"),
    }
    evidence_path, evidence_hash = write_source(
        "execution-evidence.json", evidence_payload
    )
    output = tmp_path / "measured-run.json"

    assert (
        main(
            [
                "aggregate-scenarios",
                "--evaluations",
                str(evaluations),
                "--execution-evidence",
                str(evidence_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert capsys.readouterr().out == ""
    payload = json.loads(output.read_text(encoding="utf-8"))
    decoded = MeasuredRunRecord.from_dict(payload)
    assert len(decoded.scenarios) == 26
    assert payload["run_record"]["graph_confusion"] == {
        "tp": 26,
        "tn": 26,
        "fp": 0,
        "fn": 0,
    }
    assert payload["run_record"]["derived_metrics"]["node.coverage"] == 1.0
    assert payload["llm_usage"] == {
        "calls": 2,
        "completion_tokens": 1300,
        "estimated_cost_usd": 0.0104,
        "prompt_tokens": 2600,
        "total_tokens": 3900,
    }
    assert payload["measurement_source_sha256"]["evaluation_file"] == hashlib.sha256(
        evaluations.read_bytes()
    ).hexdigest()
    assert (
        payload["measurement_source_sha256"]["execution_evidence_file"]
        == evidence_hash
    )
    assert payload["measurement_source_sha256"]["producer_manifest"] == provenance[
        "manifest_sha256"
    ]

    bad_ground_truth, bad_prediction = artifacts[0]
    bad_prediction = PredictionArtifact(
        scenario_id=bad_prediction.scenario_id,
        dataset_id=bad_prediction.dataset_id,
        ground_truth_sha256=bad_prediction.ground_truth_sha256,
        dataset_sha256=bad_prediction.dataset_sha256,
        source_sha256=bad_prediction.source_sha256,
        matched_pair_ids=(),
        reconstructed_node_ids=(),
        reconstructed_event_ids=(),
        hunt_manifest_sha256=bad_prediction.hunt_manifest_sha256,
        checkpoint_sha256=bad_prediction.checkpoint_sha256,
        config_sha256=bad_prediction.config_sha256,
    )
    bad_manifests = [
        evaluate_scenario(bad_ground_truth, bad_prediction), *manifests[1:]
    ]
    bad_evaluations = tmp_path / "bad-evaluations.jsonl"
    export_scenario_jsonl(bad_manifests, bad_evaluations)
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "aggregate-scenarios",
                "--evaluations",
                str(bad_evaluations),
                "--execution-evidence",
                str(evidence_path),
            ]
        )
    assert exc_info.value.code == 2
    assert "differs from its producer-bound" in capsys.readouterr().err


def test_graph_grounded_rq7_commands_write_applied_results(tmp_path, capsys) -> None:
    provenance = _canonical_chain("provenance", 2)
    benign = _canonical_chain("benign", 10)
    query = _canonical_chain("query", 10)
    provenance_path = tmp_path / "provenance.json"
    benign_path = tmp_path / "benign.json"
    query_path = tmp_path / "query.json"
    for path, graph in (
        (provenance_path, provenance),
        (benign_path, benign),
        (query_path, query),
    ):
        path.write_text(json.dumps(canonical_graph_dict(graph)), encoding="utf-8")

    camouflage_path = tmp_path / "camouflage.json"
    assert main(
        [
            "apply-benign-camouflage",
            "--provenance-graph",
            str(provenance_path),
            "--benign-graph",
            str(benign_path),
            "--percentage",
            "30",
            "--seed",
            "2026",
            "--output",
            str(camouflage_path),
        ]
    ) == 0
    camouflage = json.loads(camouflage_path.read_text(encoding="utf-8"))
    assert camouflage["actual_edges_added"] == 3
    assert camouflage["manifest"]["population_size"] == 10
    assert len(camouflage["application_sha256"]) == 64

    dilution_path = tmp_path / "dilution.json"
    assert main(
        [
            "apply-ioc-dilution",
            "--query-graph",
            str(query_path),
            "--percentage",
            "50",
            "--seed",
            "2026",
            "--output",
            str(dilution_path),
        ]
    ) == 0
    dilution = json.loads(dilution_path.read_text(encoding="utf-8"))
    assert dilution["actual_edges_removed"] == 5
    assert len(dilution["result_graph"]["edges"]) == 5
    assert capsys.readouterr().out == ""


def test_plan_paper_suite_command_atomically_writes_complete_matrix(
    tmp_path, capsys
) -> None:
    output = tmp_path / "paper-suite.json"
    assert main(["plan-paper-suite", "--output", str(output)]) == 0
    assert capsys.readouterr().out == ""
    raw = output.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert "\n " not in raw
    payload = json.loads(raw)
    assert payload["total_points"] == 2220
    assert payload["counts_by_rq"] == {
        "RQ1": 240,
        "RQ2": 80,
        "RQ3": 75,
        "RQ4": 1000,
        "RQ5": 150,
        "RQ6": 650,
        "RQ7": 25,
    }
    assert len(payload["plan_sha256"]) == 64
