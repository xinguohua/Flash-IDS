from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from attackweaver.baseline_training import (
    BaselineBatchFactory,
    BaselineCheckpointError,
    BaselineTrainer,
    BaselineTrainingConfig,
    ReportEmbeddingArtifact,
    ReportEmbeddingError,
    load_baseline_checkpoint,
    load_baseline_checkpoint_manifest,
    load_baseline_training_config,
    load_report_embeddings,
    train_baseline_from_pairs,
)
from attackweaver.baseline_inference import (
    BaselinePredictionArtifact,
    evaluate_baseline_predictions,
    predict_baseline_from_pairs,
)
from attackweaver.baselines import BaselineConfig, build_baseline
from attackweaver.cli import main
from attackweaver.embedding import TransEConfig, TransEEmbedder
from attackweaver.graph import CanonicalEdge, CanonicalGraph, CanonicalNode, EntityType
from attackweaver.pair_training import (
    PairSplitError,
    PairSplitManifest,
    build_pair_split_manifest,
    load_graph_pair_jsonl,
)
from attackweaver.pairs import GraphPairArtifact, GraphPairManifest
from attackweaver.query import canonical_graph_sha256
from attackweaver.resource_monitor import ResourcePolicy, StageResourceBook


LEARNING_METHODS = ("DeepHunter", "ProvG-Searcher", "IsoNet++", "APT-CGLP")


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _graph(index):
    process_id = f"process:p-{index}"
    file_id = f"file:f-{index}"
    return CanonicalGraph(
        nodes=(
            CanonicalNode(file_id, EntityType.FILE, f"f-{index}"),
            CanonicalNode(process_id, EntityType.PROCESS, f"p-{index}"),
        ),
        edges=(
            CanonicalEdge(
                process_id,
                "WRITE",
                file_id,
                first_timestamp=float(index * 10),
                last_timestamp=float(index * 10 + 1),
            ),
        ),
    )


def _pair(index, *, shared_graph=None):
    graph = shared_graph or _graph(index)
    graph_hash = canonical_graph_sha256(graph)
    manifest = GraphPairManifest(
        pair_id=f"pair-{index}",
        pair_kind="benign_derived",
        label=bool(index % 2),
        query_source_id=f"query-source-{index}",
        query_source_sha256=_sha(f"query-source-{index}"),
        candidate_source_id=f"candidate-source-{index}",
        candidate_source_sha256=_sha(f"candidate-source-{index}"),
        query_parent_graph_sha256=_sha(f"query-parent-{index}"),
        candidate_parent_graph_sha256=_sha(f"candidate-parent-{index}"),
        query_graph_sha256=graph_hash,
        candidate_graph_sha256=graph_hash,
        query_config_sha256=_sha(f"query-config-{index}"),
        candidate_config_sha256=_sha(f"candidate-config-{index}"),
        labeling_config_sha256=_sha(f"label-config-{index}"),
        query_artifact_sha256=None,
        review_consensus_sha256=None,
        annotation_sha256=None,
    )
    return GraphPairArtifact(graph, graph, manifest)


def _write_pairs(path, pairs):
    rows = [
        json.dumps(pair.to_dict(), sort_keys=True, separators=(",", ":"))
        for pair in pairs
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_json(path, payload):
    path.write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def _embedder(graphs):
    embedder = TransEEmbedder(
        TransEConfig(
            embedding_dim=4,
            learning_rate=0.02,
            epochs=1,
            batch_size=8,
            margin=1.0,
            negatives_per_positive=1,
            p_norm=1,
            seed=11,
            weight_decay=0.0,
            normalize_entities=True,
            corrupt_head_probability=0.5,
            init_bound=0.2,
            device="cpu",
        )
    )
    embedder.fit([triple for graph in graphs for triple in graph.triples])
    return embedder


def _baseline_config(method, seed=31):
    hyperparameters = {
        "Poirot": {
            "path_hops": 2,
            "ioc_feature_index": 0,
            "node_weight": 0.4,
            "relation_weight": 0.35,
            "path_weight": 0.25,
        },
        "DeepHunter": {"hidden_dim": 8, "layers": 1},
        "ProvG-Searcher": {
            "hidden_dim": 8,
            "layers": 1,
            "temperature": 0.5,
            "coverage_weight": 0.5,
        },
        "IsoNet++": {
            "hidden_dim": 8,
            "alignment_rounds": 1,
            "sinkhorn_iterations": 2,
            "temperature": 0.5,
        },
        "APT-CGLP": {
            "hidden_dim": 8,
            "layers": 1,
            "report_embedding_dim": 5,
            "temperature": 0.5,
        },
    }[method]
    return BaselineConfig(
        method=method,
        seed=seed,
        node_feature_dim=4,
        edge_feature_dim=4,
        threshold=0.5,
        algorithm_provenance={
            "method_name": method,
            "implementation_origin": "independent_attackweaver_reimplementation",
            "implementation_basis": "paper_algorithm_contract",
            "original_repository_code_used": False,
            "source_description": f"Training test contract for {method}.",
        },
        release_implementation_choices={"scope": "training test"},
        hyperparameters=hyperparameters,
    )


def _training_config(*, total_steps=4, seed=47):
    return BaselineTrainingConfig(
        seed=seed,
        total_steps=total_steps,
        device="cpu",
        dtype="float32",
    )


def _report_artifact(pair_ids, *, offset=0.0):
    return ReportEmbeddingArtifact(
        embedding_dim=5,
        embeddings={
            pair_id: tuple(offset + index * 0.01 + column * 0.1 for column in range(5))
            for index, pair_id in enumerate(pair_ids)
        },
    )


def _prepared(tmp_path, *, count=24, train_count=20, shared=False):
    shared_graph = _graph(0) if shared else None
    pairs = tuple(_pair(index, shared_graph=shared_graph) for index in range(count))
    pair_path = tmp_path / "pairs.jsonl"
    _write_pairs(pair_path, pairs)
    dataset = load_graph_pair_jsonl(pair_path)
    if train_count == count:
        split = build_pair_split_manifest(
            dataset, train_pair_sha256=dataset.manifest.pair_sha256
        )
    else:
        split = build_pair_split_manifest(
            dataset,
            train_pair_sha256=dataset.manifest.pair_sha256[:train_count],
            validation_pair_sha256=dataset.manifest.pair_sha256[
                train_count : train_count + 2
            ],
            test_pair_sha256=dataset.manifest.pair_sha256[train_count + 2 :],
        )
    split_path = tmp_path / "split.json"
    _write_json(split_path, split.to_dict())
    embedder = _embedder([pair.query_graph for pair in pairs])
    transe_path = tmp_path / "transe.pt"
    embedder.save(transe_path)
    train_ids = tuple(pair.manifest.pair_id for pair in pairs[:train_count])
    report = _report_artifact(train_ids)
    report_path = tmp_path / "reports.json"
    _write_json(report_path, report.to_dict())
    return {
        "pairs": pairs,
        "pair_path": pair_path,
        "dataset": dataset,
        "split": split,
        "split_path": split_path,
        "embedder": embedder,
        "transe_path": transe_path,
        "report": report,
        "report_path": report_path,
    }


def _factory(prepared, method, training_config=None, report=None):
    config = _baseline_config(method)
    training = training_config or _training_config()
    artifact = prepared["report"] if method == "APT-CGLP" else None
    if report is not None:
        artifact = report
    return BaselineBatchFactory(
        prepared["dataset"],
        prepared["split"],
        prepared["embedder"],
        config,
        training,
        transe_checkpoint_sha256=hashlib.sha256(
            prepared["transe_path"].read_bytes()
        ).hexdigest(),
        report_artifact=artifact,
        report_file_sha256=(
            hashlib.sha256(prepared["report_path"].read_bytes()).hexdigest()
            if artifact is not None
            else None
        ),
    )


def _run_kwargs(prepared, method, training_config, checkpoint=None):
    values = {
        "pair_jsonl_path": prepared["pair_path"],
        "split_manifest_path": prepared["split_path"],
        "transe_checkpoint_path": prepared["transe_path"],
        "baseline_config": _baseline_config(method),
        "training_config": training_config,
    }
    if method == "APT-CGLP":
        values["report_embeddings_path"] = prepared["report_path"]
    if checkpoint is not None:
        values["checkpoint_path"] = checkpoint
    return values


def _assert_nested_equal(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_nested_equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for first, second in zip(left, right):
            _assert_nested_equal(first, second)
    else:
        assert left == right


@pytest.mark.parametrize(
    "method", ("Poirot", "DeepHunter", "ProvG-Searcher", "IsoNet++", "APT-CGLP")
)
def test_verified_checkpoints_execute_unified_partition_inference(
    method, tmp_path
):
    prepared = _prepared(tmp_path, count=24, train_count=20)
    checkpoint = tmp_path / f"{method}.pt"
    training = _training_config(total_steps=1)
    train_baseline_from_pairs(
        **_run_kwargs(prepared, method, training, checkpoint=checkpoint)
    )

    inference_reports = None
    if method == "APT-CGLP":
        test_hashes = set(prepared["split"].test_pair_sha256)
        test_ids = tuple(
            pair.manifest.pair_id
            for pair in prepared["pairs"]
            if pair.pair_sha256 in test_hashes
        )
        inference_report_artifact = _report_artifact(test_ids, offset=0.3)
        inference_reports = tmp_path / "test-reports.json"
        _write_json(inference_reports, inference_report_artifact.to_dict())

    artifact = predict_baseline_from_pairs(
        pair_jsonl_path=prepared["pair_path"],
        split_manifest_path=prepared["split_path"],
        transe_checkpoint_path=prepared["transe_path"],
        baseline_checkpoint_path=checkpoint,
        report_embeddings_path=inference_reports,
        partition="test",
        batch_size=1,
        require_paper_complete_checkpoint=False,
    )
    assert artifact.method == method
    assert len(artifact.records) == 2
    assert tuple(record.pair_sha256 for record in artifact.records) == (
        prepared["split"].test_pair_sha256
    )
    assert all(record.node_scores for record in artifact.records)
    assert all(record.edge_scores for record in artifact.records)
    round_trip = BaselinePredictionArtifact.from_dict(artifact.to_dict())
    assert round_trip.artifact_sha256 == artifact.artifact_sha256

    metrics = evaluate_baseline_predictions(round_trip)
    assert metrics.record_count == 2
    assert metrics.tp + metrics.tn + metrics.fp + metrics.fn == 2
    assert metrics.prediction_artifact_sha256 == artifact.artifact_sha256


def test_baseline_inference_rejects_tampered_upstream_and_prediction(tmp_path):
    prepared = _prepared(tmp_path, count=24, train_count=20)
    checkpoint = tmp_path / "poirot.pt"
    train_baseline_from_pairs(
        **_run_kwargs(
            prepared,
            "Poirot",
            _training_config(total_steps=1),
            checkpoint=checkpoint,
        )
    )
    artifact = predict_baseline_from_pairs(
        pair_jsonl_path=prepared["pair_path"],
        split_manifest_path=prepared["split_path"],
        transe_checkpoint_path=prepared["transe_path"],
        baseline_checkpoint_path=checkpoint,
        partition="test",
    )
    tampered = artifact.to_dict()
    tampered["records"][0]["probability"] = 0.123
    with pytest.raises(ValueError, match="artifact_sha256 mismatch"):
        BaselinePredictionArtifact.from_dict(tampered)

    prepared["transe_path"].write_bytes(
        prepared["transe_path"].read_bytes() + b"tamper"
    )
    with pytest.raises(BaselineCheckpointError, match="inference inputs differ"):
        predict_baseline_from_pairs(
            pair_jsonl_path=prepared["pair_path"],
            split_manifest_path=prepared["split_path"],
            transe_checkpoint_path=prepared["transe_path"],
            baseline_checkpoint_path=checkpoint,
            partition="test",
        )


def test_provg_native_stages_preserve_multi_batch_predictions(tmp_path):
    prepared = _prepared(tmp_path, count=24, train_count=20)
    checkpoint = tmp_path / "provg.pt"
    train_baseline_from_pairs(
        **_run_kwargs(
            prepared,
            "ProvG-Searcher",
            _training_config(total_steps=1),
            checkpoint=checkpoint,
        )
    )
    common = {
        "pair_jsonl_path": prepared["pair_path"],
        "split_manifest_path": prepared["split_path"],
        "transe_checkpoint_path": prepared["transe_path"],
        "baseline_checkpoint_path": checkpoint,
        "partition": "test",
        "batch_size": 1,
        "require_paper_complete_checkpoint": False,
    }
    plain = predict_baseline_from_pairs(**common)
    book = StageResourceBook(
        ResourcePolicy(host="disabled", gpu="disabled", nvidia_smi="disabled")
    )
    measured = predict_baseline_from_pairs(**common, stage_resource_book=book)
    assert len(measured.records) == 2
    assert set(measured.stage_seconds) == {
        "partition",
        "search",
        "reconstruction",
    }
    assert set(measured.stage_intervals) == set(measured.stage_seconds)
    assert set(measured.stage_resources) == set(measured.stage_seconds)
    assert [record.to_dict() for record in measured.records] == [
        record.to_dict() for record in plain.records
    ]
    assert BaselinePredictionArtifact.from_dict(
        measured.to_dict()
    ).artifact_sha256 == measured.artifact_sha256


def test_predict_baseline_cli_writes_prediction_and_metric_artifacts(tmp_path):
    prepared = _prepared(tmp_path, count=24, train_count=20)
    checkpoint = tmp_path / "poirot.pt"
    train_baseline_from_pairs(
        **_run_kwargs(
            prepared,
            "Poirot",
            _training_config(total_steps=1),
            checkpoint=checkpoint,
        )
    )
    prediction_path = tmp_path / "predictions.json"
    metrics_path = tmp_path / "metrics.json"
    assert (
        main(
            [
                "predict-baseline",
                "--pairs",
                str(prepared["pair_path"]),
                "--split",
                str(prepared["split_path"]),
                "--transe",
                str(prepared["transe_path"]),
                "--checkpoint",
                str(checkpoint),
                "--partition",
                "test",
                "--output",
                str(prediction_path),
                "--metrics-output",
                str(metrics_path),
            ]
        )
        == 0
    )
    artifact = BaselinePredictionArtifact.from_json(
        prediction_path.read_text(encoding="utf-8")
    )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["prediction_artifact_sha256"] == artifact.artifact_sha256
    assert metrics["record_count"] == len(artifact.records) == 2


def test_paper_release_training_config_is_explicit_and_fixed():
    config = load_baseline_training_config(
        Path(__file__).parents[1] / "configs" / "baselines" / "training.json"
    )
    assert config.optimizer == "Adam"
    assert config.learning_rate == pytest.approx(1e-4)
    assert config.batch_size == 20
    assert config.total_steps == 500_000
    assert config.sampling == "without_replacement"
    assert len(config.config_sha256) == 64
    with pytest.raises(ValueError, match="learning rate is fixed"):
        BaselineTrainingConfig(seed=1, learning_rate=2e-4)
    with pytest.raises(ValueError, match="batch size is fixed"):
        BaselineTrainingConfig(seed=1, batch_size=19)


def test_factory_uses_only_train_membership_and_absolute_step_batches(tmp_path):
    prepared = _prepared(tmp_path)
    first = _factory(prepared, "DeepHunter")
    second = _factory(prepared, "DeepHunter")
    declared_train = tuple(pair.manifest.pair_id for pair in prepared["pairs"][:20])
    assert first.contract()["training_pair_ids"] == declared_train
    assert first.indices_for_step(0) == second.indices_for_step(0)
    assert len(set(first.indices_for_step(0))) == 20
    batch = first(0)
    assert batch.query.num_graphs == batch.provenance.num_graphs == 20
    assert batch.labels.shape == (20,)
    assert set(batch.pair_ids) == set(declared_train)
    state = first.state_dict()
    restored = _factory(prepared, "DeepHunter")
    restored.load_state_dict(state)
    assert restored.next_step == 1
    assert restored.indices_for_step(1) == first.indices_for_step(1)


@pytest.mark.parametrize("method", LEARNING_METHODS)
def test_learning_baselines_run_one_real_gradient_step(method, tmp_path):
    prepared = _prepared(tmp_path)
    training = _training_config(total_steps=2)
    factory = _factory(prepared, method, training)
    config = _baseline_config(method)
    model = build_baseline(config)
    trainer = BaselineTrainer(model, config, training)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result = trainer.train_one_step(factory(0))
    assert result.step == trainer.current_step == factory.next_step == 1
    assert result.loss > 0
    assert any(
        not torch.equal(before[name], value)
        for name, value in model.state_dict().items()
    )


@pytest.mark.parametrize("method", ["DeepHunter", "APT-CGLP"])
def test_interrupted_resume_matches_uninterrupted_model_optimizer_rng_and_sampler(
    method, tmp_path
):
    prepared = _prepared(tmp_path)
    training = _training_config(total_steps=4, seed=71)
    uninterrupted = train_baseline_from_pairs(
        **_run_kwargs(prepared, method, training), max_steps=2
    )

    checkpoint = tmp_path / f"{method}-partial.pt"
    first_part = train_baseline_from_pairs(
        **_run_kwargs(prepared, method, training, checkpoint), max_steps=1
    )
    assert first_part.summary.final_step == 1
    resumed = train_baseline_from_pairs(
        **_run_kwargs(prepared, method, training),
        resume_from=checkpoint,
        max_steps=1,
    )
    assert resumed.summary.start_step == 1
    assert resumed.summary.final_step == 2
    assert resumed.batch_factory.next_step == uninterrupted.batch_factory.next_step == 2
    _assert_nested_equal(
        uninterrupted.trainer.model.state_dict(), resumed.trainer.model.state_dict()
    )
    _assert_nested_equal(
        uninterrupted.trainer.optimizer.state_dict(),
        resumed.trainer.optimizer.state_dict(),
    )
    _assert_nested_equal(
        uninterrupted.trainer.state_dict()["rng_state"],
        resumed.trainer.state_dict()["rng_state"],
    )
    assert uninterrupted.batch_factory.indices_for_step(2) == (
        resumed.batch_factory.indices_for_step(2)
    )


def test_poirot_writes_complete_parameter_free_checkpoint_without_steps(tmp_path):
    prepared = _prepared(tmp_path, count=5, train_count=5)
    checkpoint = tmp_path / "poirot.pt"
    run = train_baseline_from_pairs(
        **_run_kwargs(prepared, "Poirot", _training_config(total_steps=3), checkpoint)
    )
    assert run.summary.start_step == run.summary.final_step == 0
    assert run.trainer.optimizer is None
    assert run.checkpoint_manifest.completion_status == "not_applicable_complete"
    assert run.checkpoint_manifest.is_paper_complete
    loaded = load_baseline_checkpoint(checkpoint)
    assert loaded.config.method == "Poirot"
    assert not tuple(loaded.parameters())


def test_partial_checkpoint_manifest_binds_every_artifact_and_loader_fails_closed(
    tmp_path,
):
    prepared = _prepared(tmp_path)
    checkpoint = tmp_path / "deep-partial.pt"
    run = train_baseline_from_pairs(
        **_run_kwargs(
            prepared, "DeepHunter", _training_config(total_steps=3), checkpoint
        ),
        max_steps=1,
    )
    manifest = run.checkpoint_manifest
    assert manifest.current_step == manifest.sampler_next_step == 1
    assert manifest.completion_status == "partial"
    assert manifest.pair_dataset_manifest_sha256 == (
        prepared["dataset"].manifest.manifest_sha256
    )
    assert manifest.pair_split_manifest_sha256 == prepared["split"].manifest_sha256
    assert (
        manifest.transe_checkpoint_sha256
        == hashlib.sha256(prepared["transe_path"].read_bytes()).hexdigest()
    )
    assert (
        load_baseline_checkpoint_manifest(str(checkpoint) + ".manifest.json")
        == manifest
    )
    with pytest.raises(BaselineCheckpointError, match="500,000-step"):
        load_baseline_checkpoint(checkpoint)
    loaded = load_baseline_checkpoint(checkpoint, require_complete=False)
    assert loaded.config.method == "DeepHunter"


def test_apt_report_embeddings_require_exact_train_ids_and_hash(tmp_path):
    prepared = _prepared(tmp_path)
    train_ids = tuple(pair.manifest.pair_id for pair in prepared["pairs"][:20])
    missing = _report_artifact(train_ids[:-1])
    with pytest.raises(ReportEmbeddingError, match="missing=.*pair-19"):
        _factory(prepared, "APT-CGLP", report=missing)
    oov = _report_artifact(train_ids + ("unknown-pair",))
    with pytest.raises(ReportEmbeddingError, match="OOV=.*unknown-pair"):
        _factory(prepared, "APT-CGLP", report=oov)

    tampered = copy.deepcopy(prepared["report"].to_dict())
    tampered["embeddings"][train_ids[0]][0] += 1.0
    tampered_path = tmp_path / "tampered-reports.json"
    _write_json(tampered_path, tampered)
    with pytest.raises(ReportEmbeddingError, match="artifact_sha256 mismatch"):
        load_report_embeddings(tampered_path)

    checkpoint = tmp_path / "apt.pt"
    run = train_baseline_from_pairs(
        **_run_kwargs(
            prepared, "APT-CGLP", _training_config(total_steps=2), checkpoint
        ),
        max_steps=1,
    )
    assert run.checkpoint_manifest.report_embedding_artifact_sha256 == (
        prepared["report"].artifact_sha256
    )
    assert run.batch_factory.batch_for_step(1).report_embeddings.shape == (20, 5)


def test_checkpoint_and_manifest_tampering_are_rejected_before_model_load(tmp_path):
    prepared = _prepared(tmp_path)
    checkpoint = tmp_path / "valid.pt"
    train_baseline_from_pairs(
        **_run_kwargs(
            prepared, "DeepHunter", _training_config(total_steps=2), checkpoint
        ),
        max_steps=1,
    )
    manifest_path = Path(str(checkpoint) + ".manifest.json")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["current_step"] = 0
    bad_manifest = tmp_path / "bad-manifest.json"
    _write_json(bad_manifest, payload)
    with pytest.raises(BaselineCheckpointError, match="manifest_sha256 mismatch"):
        load_baseline_checkpoint(
            checkpoint, manifest_path=bad_manifest, require_complete=False
        )

    changed_checkpoint = tmp_path / "changed.pt"
    changed_checkpoint.write_bytes(checkpoint.read_bytes() + b"tamper")
    with pytest.raises(BaselineCheckpointError, match="artifact SHA-256 mismatch"):
        load_baseline_checkpoint(
            changed_checkpoint,
            manifest_path=manifest_path,
            require_complete=False,
        )


def test_training_reuses_split_lineage_leakage_validation(tmp_path):
    shared_graph = _graph(0)
    pairs = tuple(_pair(index, shared_graph=shared_graph) for index in range(21))
    pair_path = tmp_path / "leaky.jsonl"
    _write_pairs(pair_path, pairs)
    dataset = load_graph_pair_jsonl(pair_path)
    split = PairSplitManifest(
        dataset_file_sha256=dataset.manifest.file_sha256,
        train_pair_sha256=dataset.manifest.pair_sha256[:20],
        validation_pair_sha256=dataset.manifest.pair_sha256[20:],
        test_pair_sha256=(),
    )
    split_path = tmp_path / "leaky-split.json"
    _write_json(split_path, split.to_dict())
    embedder = _embedder([shared_graph])
    transe_path = tmp_path / "leaky-transe.pt"
    embedder.save(transe_path)
    with pytest.raises(PairSplitError, match="lineage leakage"):
        train_baseline_from_pairs(
            pair_jsonl_path=pair_path,
            split_manifest_path=split_path,
            transe_checkpoint_path=transe_path,
            baseline_config=_baseline_config("DeepHunter"),
            training_config=_training_config(total_steps=1),
            max_steps=1,
        )
