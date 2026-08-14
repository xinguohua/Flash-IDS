from __future__ import annotations

import hashlib
import json

import pytest
import torch

from attackweaver.edge_observations import pair_scoped_edge_observation_id
from attackweaver.matcher_inference import (
    MatcherPredictionArtifact,
    MatcherPredictionPolicy,
    adapt_matcher_prediction,
    load_bound_matcher_runtime,
    load_matcher_predictions,
    predict_matcher_from_pairs,
    prediction_from_matcher,
    write_matcher_predictions,
)
from attackweaver.pair_training import tensorize_graph_pair
from attackweaver.perturbations import canonical_edge_identifier
from attackweaver.resource_monitor import ResourcePolicy
from attackweaver.scenario_evaluation import GroundTruthArtifact, evaluate_scenario
from attackweaver.training import MatchingCheckpointError


def _canonical_write(path, payload) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )


def _ground_truth(prepared) -> GroundTruthArtifact:
    test_hashes = set(prepared["split"].test_pair_sha256)
    test_pairs = tuple(
        pair for pair in prepared["pairs"] if pair.pair_sha256 in test_hashes
    )
    node_ids = tuple(
        sorted(
            {
                node.id
                for pair in test_pairs
                for node in pair.candidate_graph.nodes
            }
        )
    )
    edge_ids = tuple(
        sorted(
            {
                pair_scoped_edge_observation_id(
                    pair.manifest.pair_id,
                    pair.pair_sha256,
                    canonical_edge_identifier(edge),
                )
                for pair in test_pairs
                for edge in pair.candidate_graph.edges
            }
        )
    )
    scenario_sha256 = hashlib.sha256(b"fixture-scenario").hexdigest()
    dataset_sha256 = hashlib.sha256(b"fixture-dataset").hexdigest()
    return GroundTruthArtifact(
        scenario_id="fixture-scenario",
        dataset_id="fixture-family",
        scenario_sha256=scenario_sha256,
        dataset_sha256=dataset_sha256,
        source_sha256={
            "scenario": scenario_sha256,
            "dataset": dataset_sha256,
        },
        all_node_ids=node_ids,
        attack_node_ids=(node_ids[0],),
        graph_pair_labels={
            pair.manifest.pair_id: pair.manifest.label for pair in test_pairs
        },
        edge_labels={
            edge_id: bool(index % 2) for index, edge_id in enumerate(edge_ids)
        },
    )


def test_completed_matcher_runs_real_partition_forward_and_seals_evidence(
    bound_matcher_runtime_fixture, tmp_path
) -> None:
    prepared = bound_matcher_runtime_fixture
    artifact = predict_matcher_from_pairs(
        pair_jsonl_path=prepared["pair_path"],
        split_manifest_path=prepared["split_path"],
        transe_checkpoint_path=prepared["transe_path"],
        matcher_checkpoint_path=prepared["matcher_path"],
        matcher_training_manifest_path=prepared["matcher_manifest_path"],
        seed=47,
        partition="test",
        batch_size=1,
        resource_policy=ResourcePolicy(
            host="disabled", gpu="disabled", nvidia_smi="disabled"
        ),
    )

    assert artifact.partition_pair_sha256 == prepared["split"].test_pair_sha256
    assert len(artifact.records) == 2
    assert artifact.require_complete_checkpoint is True
    assert artifact.execution_seed == artifact.matcher_training_seed == 47
    assert (
        artifact.seed_semantics
        == "deterministic_inference_from_seeded_checkpoint"
    )
    assert artifact.measurement.ended_monotonic_ns > (
        artifact.measurement.started_monotonic_ns
    )
    assert artifact.measurement.resources.elapsed_seconds > 0
    for record, pair_sha256 in zip(
        artifact.records, prepared["split"].test_pair_sha256
    ):
        pair = prepared["dataset"].by_hash[pair_sha256]
        assert record.pair_id == pair.manifest.pair_id
        assert record.candidate_node_ids == tuple(
            node.id for node in pair.candidate_graph.nodes
        )
        assert record.candidate_edge_ids == tuple(
            canonical_edge_identifier(edge) for edge in pair.candidate_graph.edges
        )
        assert record.candidate_observation_edge_ids == tuple(
            pair_scoped_edge_observation_id(
                pair.manifest.pair_id,
                pair.pair_sha256,
                canonical_edge_identifier(edge),
            )
            for edge in pair.candidate_graph.edges
        )
        assert len(record.node_scores) == len(pair.candidate_graph.nodes)
        assert len(record.edge_scores) == len(pair.candidate_graph.edges)
        assert all(0 <= value <= 1 for value in record.node_scores)
        assert all(0 <= value <= 1 for value in record.edge_scores)

    # Compare against an independent direct call through the loaded real model;
    # no subprocess, prediction, or metric is mocked or injected.
    runtime = load_bound_matcher_runtime(
        pair_jsonl_path=prepared["pair_path"],
        split_manifest_path=prepared["split_path"],
        transe_checkpoint_path=prepared["transe_path"],
        matcher_checkpoint_path=prepared["matcher_path"],
        matcher_training_manifest_path=prepared["matcher_manifest_path"],
    )
    first_pair = prepared["dataset"].by_hash[prepared["split"].test_pair_sha256[0]]
    target = tensorize_graph_pair(first_pair, runtime.embedder, dtype=torch.float32)
    with torch.no_grad():
        direct = runtime.matcher(target.query, target.provenance)
    assert artifact.records[0].probability == pytest.approx(
        float(direct.probabilities[0])
    )
    assert artifact.records[0].node_scores == pytest.approx(
        direct.node_anchor_scores.tolist()
    )
    assert artifact.records[0].edge_scores == pytest.approx(
        direct.edge_probabilities.tolist()
    )

    prediction_path = tmp_path / "matcher-predictions.json"
    write_matcher_predictions(artifact, prediction_path)
    loaded = load_matcher_predictions(prediction_path)
    assert loaded == artifact
    assert MatcherPredictionArtifact.from_dict(artifact.to_dict()) == artifact

    with pytest.raises(MatchingCheckpointError, match="training seed"):
        predict_matcher_from_pairs(
            pair_jsonl_path=prepared["pair_path"],
            split_manifest_path=prepared["split_path"],
            transe_checkpoint_path=prepared["transe_path"],
            matcher_checkpoint_path=prepared["matcher_path"],
            matcher_training_manifest_path=prepared["matcher_manifest_path"],
            partition="test",
            batch_size=1,
            seed=48,
        )

    tampered = artifact.to_dict()
    tampered["records"][0]["edge_scores"][0] = 0.123  # type: ignore[index]
    with pytest.raises(
        ValueError,
        match="node score|record_sha256|artifact_sha256",
    ):
        MatcherPredictionArtifact.from_dict(tampered)


def test_matcher_prediction_adapts_only_complete_graph_pair_domain_and_binds_policy(
    bound_matcher_runtime_fixture, tmp_path
) -> None:
    prepared = bound_matcher_runtime_fixture
    artifact = predict_matcher_from_pairs(
        pair_jsonl_path=prepared["pair_path"],
        split_manifest_path=prepared["split_path"],
        transe_checkpoint_path=prepared["transe_path"],
        matcher_checkpoint_path=prepared["matcher_path"],
        matcher_training_manifest_path=prepared["matcher_manifest_path"],
        partition="test",
        batch_size=2,
        resource_policy=ResourcePolicy(
            host="disabled", gpu="disabled", nvidia_smi="disabled"
        ),
    )
    truth = _ground_truth(prepared)
    policy = MatcherPredictionPolicy(
        node_score_threshold=0.0,
        edge_score_threshold=0.0,
        emit_edge_ids=True,
    )
    prediction = prediction_from_matcher(artifact, truth, policy)
    evaluation = evaluate_scenario(truth, prediction)
    assert evaluation.prediction_sha256 == prediction.artifact_sha256
    assert prediction.checkpoint_sha256 == artifact.matcher_checkpoint_sha256
    assert set(prediction.matched_pair_ids).issubset(truth.graph_pair_labels)

    artifact_path = tmp_path / "artifact.json"
    truth_path = tmp_path / "truth.json"
    policy_path = tmp_path / "policy.json"
    write_matcher_predictions(artifact, artifact_path)
    _canonical_write(truth_path, truth.to_dict())
    _canonical_write(policy_path, policy.to_dict())
    assert adapt_matcher_prediction(artifact_path, truth_path, policy_path) == prediction

    incomplete = GroundTruthArtifact(
        scenario_id=truth.scenario_id,
        dataset_id=truth.dataset_id,
        scenario_sha256=truth.scenario_sha256,
        dataset_sha256=truth.dataset_sha256,
        source_sha256=truth.source_sha256,
        all_node_ids=truth.all_node_ids,
        attack_node_ids=truth.attack_node_ids,
        graph_pair_labels=None,
        edge_labels=truth.edge_labels,
    )
    with pytest.raises(ValueError, match="complete.*graph_pair_labels"):
        prediction_from_matcher(artifact, incomplete, policy)

    manifest_payload = json.loads(
        prepared["matcher_manifest_path"].read_text(encoding="utf-8")
    )
    manifest_payload["transe_checkpoint_sha256"] = "0" * 64
    _canonical_write(prepared["matcher_manifest_path"], manifest_payload)
    with pytest.raises(MatchingCheckpointError, match="TransE checkpoint"):
        predict_matcher_from_pairs(
            pair_jsonl_path=prepared["pair_path"],
            split_manifest_path=prepared["split_path"],
            transe_checkpoint_path=prepared["transe_path"],
            matcher_checkpoint_path=prepared["matcher_path"],
            matcher_training_manifest_path=prepared["matcher_manifest_path"],
            partition="test",
            batch_size=2,
        )
