from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import pytest

from attackweaver.cli import _load_event_perturbation, _load_events, main
from attackweaver.benign_truth import load_benign_ground_truth
from attackweaver.experiments import sha256_file
from attackweaver.graph import GraphBuildConfig
from attackweaver.partition import PartitionResult
from attackweaver.pipeline import build_grounded_graph
from attackweaver.scenario_evaluation import GroundTruthArtifact


def _write_events(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def _event(
    event_id: str,
    edge: int,
    *,
    namespace: str,
    benign_object: bool = False,
    new_object: bool = False,
) -> dict[str, object]:
    return {
        "actor_id": f"process-{edge}",
        "actor_type": "process",
        "event_id": event_id,
        "namespace": namespace,
        "object_id": (
            f"benign-file-{edge}" if new_object else f"file-{edge}"
        ),
        "object_type": "file",
        "relation": "READ" if benign_object else "WRITE",
        "timestamp": float(edge),
    }


def _benign_truth_fixture(tmp_path: Path):
    events_path = tmp_path / "benign-source.jsonl"
    truth_path = tmp_path / "benign-truth.json"
    rows = [
        _event(f"benign-{index}", index, namespace="benign", benign_object=True)
        for index in range(3)
    ]
    _write_events(events_path, rows)
    evidence = build_grounded_graph(
        _load_events(events_path),
        GraphBuildConfig(prune_self_loops=False, default_direction=None),
    )
    truth = GroundTruthArtifact(
        scenario_id="independent-benign-source",
        scenario_sha256="c" * 64,
        dataset_id="benign-source",
        dataset_sha256=sha256_file(events_path),
        source_sha256={
            "dataset": sha256_file(events_path),
            "scenario": "c" * 64,
        },
        all_node_ids=tuple(node.id for node in evidence.graph.nodes),
        attack_node_ids=(),
        graph_pair_labels=None,
        edge_labels={f"benign-{index}": False for index in range(3)},
    )
    truth_path.write_text(truth.to_json() + "\n", encoding="utf-8")
    return events_path, truth_path, truth


def test_event_camouflage_requires_independent_benign_ground_truth(
    tmp_path: Path, capsys: pytest.CaptureFixture,
) -> None:
    with pytest.raises(SystemExit):
        main(
            [
                "apply-benign-camouflage",
                "--provenance-events",
                str(tmp_path / "parent.jsonl"),
                "--benign-events",
                str(tmp_path / "benign.jsonl"),
                "--ground-truth",
                str(tmp_path / "truth.json"),
                "--percentage",
                "30",
                "--seed",
                "2026",
                "--events-output",
                str(tmp_path / "result.jsonl"),
                "--output",
                str(tmp_path / "artifact.json"),
            ]
        )
    assert "--benign-ground-truth" in capsys.readouterr().err


def test_benign_ground_truth_rejects_missing_positive_or_stale_evidence(
    tmp_path: Path,
) -> None:
    events_path, truth_path, truth = _benign_truth_fixture(tmp_path)
    config = GraphBuildConfig(prune_self_loops=False, default_direction=None)

    incomplete = replace(
        truth,
        edge_labels={"benign-0": False, "benign-1": False},
    )
    incomplete_path = tmp_path / "incomplete-benign-truth.json"
    incomplete_path.write_text(incomplete.to_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly cover every source event"):
        load_benign_ground_truth(
            incomplete_path,
            events_path=events_path,
            graph_build_config=config,
        )

    payload = truth.to_dict()
    payload["edge_labels"]["benign-0"] = True
    unsigned = dict(payload)
    unsigned.pop("artifact_sha256")
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(
            unsigned,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    positive_path = tmp_path / "positive-benign-truth.json"
    positive_path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="all-benign|all be false"):
        load_benign_ground_truth(
            positive_path,
            events_path=events_path,
            graph_build_config=config,
        )

    rows = events_path.read_text(encoding="utf-8")
    extra = _event("benign-extra", 99, namespace="benign", benign_object=True)
    events_path.write_text(
        rows + json.dumps(extra, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different event file"):
        load_benign_ground_truth(
            truth_path,
            events_path=events_path,
            graph_build_config=config,
        )


def test_event_camouflage_selects_edges_and_binds_exact_hunt_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "parent.jsonl"
    benign = tmp_path / "benign.jsonl"
    result = tmp_path / "result.jsonl"
    artifact = tmp_path / "perturbation.json"
    truth_path = tmp_path / "ground-truth.json"
    benign_truth_path = tmp_path / "benign-ground-truth.json"
    _write_events(
        parent,
        [_event(f"parent-{edge}", edge, namespace="scenario") for edge in range(10)],
    )
    # Two concrete events collapse into each of ten canonical benign edges.
    _write_events(
        benign,
        [
            _event(
                f"benign-{edge}-{copy}",
                edge,
                namespace="scenario",
                benign_object=True,
                new_object=True,
            )
            for edge in range(10)
            for copy in range(2)
        ],
    )
    parent_evidence = build_grounded_graph(
        _load_events(parent),
        GraphBuildConfig(prune_self_loops=False, default_direction=None),
    )
    def deterministic_partition(graph, config):
        adjacency = {node.id: set() for node in graph.nodes}
        for edge in graph.edges:
            adjacency[edge.head].add(edge.tail)
            adjacency[edge.tail].add(edge.head)
        remaining = set(adjacency)
        communities = []
        while remaining:
            frontier = {min(remaining)}
            component = set()
            while frontier:
                component.update(frontier)
                remaining.difference_update(frontier)
                frontier = {
                    neighbor
                    for node_id in frontier
                    for neighbor in adjacency[node_id]
                    if neighbor in remaining
                }
            communities.append(frozenset(component))
        return PartitionResult(
            communities=tuple(communities),
            gamma=config.gamma,
            seed=config.seed,
            weighted_edges=(),
        )

    monkeypatch.setattr(
        "attackweaver.cli.partition_graph", deterministic_partition
    )
    truth = GroundTruthArtifact(
        scenario_id="paper-rq7-scenario",
        scenario_sha256="b" * 64,
        dataset_id="E3-Trace",
        dataset_sha256="a" * 64,
        source_sha256={
            "dataset": "a" * 64,
            "events": sha256_file(parent),
            "scenario": "b" * 64,
        },
        all_node_ids=tuple(node.id for node in parent_evidence.graph.nodes),
        attack_node_ids=tuple(
            node.id
            for node in parent_evidence.graph.nodes
            if node.type.value == "process"
        ),
        graph_pair_labels=None,
        edge_labels={f"parent-{edge}": True for edge in range(10)},
    )
    truth_path.write_text(truth.to_json() + "\n", encoding="utf-8")
    benign_evidence = build_grounded_graph(
        _load_events(benign),
        GraphBuildConfig(prune_self_loops=False, default_direction=None),
    )
    benign_truth = GroundTruthArtifact(
        scenario_id="rq7-benign-source",
        scenario_sha256="c" * 64,
        dataset_id="E3-Trace-benign",
        dataset_sha256=sha256_file(benign),
        source_sha256={
            "dataset": sha256_file(benign),
            "scenario": "c" * 64,
        },
        all_node_ids=tuple(node.id for node in benign_evidence.graph.nodes),
        attack_node_ids=(),
        graph_pair_labels=None,
        edge_labels={
            f"benign-{edge}-{copy}": False
            for edge in range(10)
            for copy in range(2)
        },
    )
    benign_truth_path.write_text(benign_truth.to_json() + "\n", encoding="utf-8")

    assert main(
        [
            "apply-benign-camouflage",
            "--provenance-events",
            str(parent),
            "--benign-events",
            str(benign),
            "--ground-truth",
            str(truth_path),
            "--benign-ground-truth",
            str(benign_truth_path),
            "--percentage",
            "30",
            "--seed",
            "2026",
            "--disable-simplification",
            "--events-output",
            str(result),
            "--output",
            str(artifact),
        ]
    ) == 0

    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert len(payload["selected_edge_ids"]) == 3
    assert len(payload["selected_event_ids"]) == 6
    assert len(payload["reference_attack_edge_ids"]) == 10
    assert payload["result_event_count"] == 16
    assert payload["actual_edges_added"] == 3
    assert payload["actual_nodes_added"] == 3
    assert payload["parent_partition_sha256"] != payload[
        "result_partition_sha256"
    ]
    verified = _load_event_perturbation(
        artifact, result, parent, benign, benign_truth_path, truth
    )
    assert verified["application_sha256"] == payload["application_sha256"]

    rows = result.read_text(encoding="utf-8").splitlines()
    result.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hunt input|SHA-256|membership"):
        _load_event_perturbation(
            artifact, result, parent, benign, benign_truth_path, truth
        )
