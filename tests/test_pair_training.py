from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from typing import Optional

import pytest
import torch

from attackweaver.config import MatchingConfig
from attackweaver.embedding import TransEConfig, TransEEmbedder
from attackweaver.graph import (
    CanonicalEdge,
    CanonicalGraph,
    CanonicalNode,
    EntityType,
)
from attackweaver.pair_training import (
    PairDatasetError,
    PairSplitError,
    PairSplitManifest,
    PairTensorizationError,
    PaperPairBatchFactory,
    build_chronological_pair_split,
    build_pair_split_manifest,
    collate_graph_pairs,
    derive_pair_temporal_evidence,
    load_graph_pair_jsonl,
    load_pair_split_manifest,
    tensorize_graph_pair,
    train_matching_from_pairs,
    validate_pair_split,
)
from attackweaver.pairs import GraphPairArtifact, GraphPairManifest
from attackweaver.query import canonical_graph_sha256
from attackweaver.training import MatchingTrainer, MatchingTrainingConfig


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _graph(*, suffix: str = "") -> CanonicalGraph:
    process_id = f"process:p{suffix}"
    file_id = f"file:f{suffix}"
    return CanonicalGraph(
        nodes=(
            CanonicalNode(file_id, EntityType.FILE, f"f{suffix}"),
            CanonicalNode(process_id, EntityType.PROCESS, f"p{suffix}"),
        ),
        edges=(CanonicalEdge(process_id, "WRITE", file_id),),
    )


def _timed_graph(source_index: int) -> CanonicalGraph:
    graph = _graph(suffix=f"-{source_index}")
    start = float(source_index * 10)
    edge = graph.edges[0]
    return CanonicalGraph(
        nodes=graph.nodes,
        edges=(
            CanonicalEdge(
                edge.head,
                edge.relation,
                edge.tail,
                first_timestamp=start,
                last_timestamp=start + 1.0,
            ),
        ),
    )


def _temporal_pair(
    pair_index: int,
    query_source_index: int,
    candidate_source_index: int,
    *,
    report: bool = False,
    candidate_graph: Optional[CanonicalGraph] = None,
) -> GraphPairArtifact:
    query_graph = _graph(suffix=f"-report-{pair_index}") if report else _timed_graph(query_source_index)
    candidate_graph = candidate_graph or _timed_graph(candidate_source_index)
    query_graph_hash = canonical_graph_sha256(query_graph)
    candidate_graph_hash = canonical_graph_sha256(candidate_graph)
    query_source_id = (
        f"report-document-{pair_index}"
        if report
        else f"benign-window-{query_source_index}"
    )
    query_source_hash = (
        _sha(query_source_id)
        if report
        else _sha(f"benign-window-bytes-{query_source_index}")
    )
    candidate_source_id = (
        f"attack-window-{candidate_source_index}"
        if report
        else f"benign-window-{candidate_source_index}"
    )
    candidate_source_hash = (
        _sha(f"attack-window-bytes-{candidate_source_index}")
        if report
        else _sha(f"benign-window-bytes-{candidate_source_index}")
    )
    kind = "report_derived" if report else "benign_derived"
    manifest = GraphPairManifest(
        pair_id=f"temporal-pair-{pair_index}",
        pair_kind=kind,
        label=bool(pair_index % 2),
        query_source_id=query_source_id,
        query_source_sha256=query_source_hash,
        candidate_source_id=candidate_source_id,
        candidate_source_sha256=candidate_source_hash,
        query_parent_graph_sha256=_sha(f"query-parent-temporal-{pair_index}"),
        candidate_parent_graph_sha256=_sha(f"candidate-parent-temporal-{pair_index}"),
        query_graph_sha256=query_graph_hash,
        candidate_graph_sha256=candidate_graph_hash,
        query_config_sha256=_sha(f"query-config-temporal-{pair_index}"),
        candidate_config_sha256=_sha(f"candidate-config-temporal-{pair_index}"),
        labeling_config_sha256=_sha(f"label-config-temporal-{pair_index}"),
        query_artifact_sha256=_sha(f"artifact-temporal-{pair_index}") if report else None,
        review_consensus_sha256=_sha(f"review-temporal-{pair_index}") if report else None,
        annotation_sha256=_sha(f"annotation-temporal-{pair_index}") if report else None,
    )
    return GraphPairArtifact(query_graph, candidate_graph, manifest)


def _pair(
    index: int,
    *,
    graph: Optional[CanonicalGraph] = None,
    pair_kind: str = "benign_derived",
) -> GraphPairArtifact:
    graph = graph or _graph()
    report = pair_kind == "report_derived"
    graph_hash = canonical_graph_sha256(graph)
    manifest = GraphPairManifest(
        pair_id=f"pair-{index}",
        pair_kind=pair_kind,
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
        query_artifact_sha256=_sha(f"artifact-{index}") if report else None,
        review_consensus_sha256=_sha(f"review-{index}") if report else None,
        annotation_sha256=_sha(f"annotation-{index}") if report else None,
    )
    return GraphPairArtifact(graph, graph, manifest)


def _write_pairs(path, pairs) -> None:
    rows = [
        json.dumps(
            pair.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        for pair in pairs
    ]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def _write_split(path, split) -> None:
    path.write_text(
        json.dumps(split.to_dict(), sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )


def _embedder(graph: CanonicalGraph, *, embedding_dim: int = 4) -> TransEEmbedder:
    embedder = TransEEmbedder(
        TransEConfig(
            embedding_dim=embedding_dim,
            learning_rate=0.02,
            epochs=1,
            batch_size=1,
            margin=1.0,
            negatives_per_positive=1,
            p_norm=1,
            seed=7,
            weight_decay=0.0,
            normalize_entities=True,
            corrupt_head_probability=0.5,
            init_bound=0.2,
            device="cpu",
        )
    )
    embedder.fit(graph)
    return embedder


def _dataset_and_split(tmp_path, *, count: int = 24):
    pair_path = tmp_path / "pairs.jsonl"
    pairs = tuple(_pair(index) for index in range(count))
    _write_pairs(pair_path, pairs)
    dataset = load_graph_pair_jsonl(pair_path)
    split = build_pair_split_manifest(
        dataset, train_pair_sha256=dataset.manifest.pair_sha256
    )
    return pair_path, pairs, dataset, split


def test_strict_jsonl_loads_artifacts_and_hashes_manifest(tmp_path) -> None:
    pair_path, pairs, dataset, _split = _dataset_and_split(tmp_path, count=20)
    assert dataset.pairs == pairs
    assert dataset.manifest.file_sha256 == hashlib.sha256(pair_path.read_bytes()).hexdigest()
    assert dataset.manifest.record_count == 20
    assert dataset.manifest.label_distribution == {"0": 10, "1": 10}
    assert dataset.manifest.pair_sha256 == tuple(pair.pair_sha256 for pair in pairs)
    assert len(dataset.manifest.manifest_sha256) == 64

    bad = tmp_path / "bad.jsonl"
    bad.write_text(pair_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(PairDatasetError, match="blank"):
        load_graph_pair_jsonl(bad)


def test_tensorization_rejects_query_and_provenance_oov(tmp_path) -> None:
    known = _graph()
    embedder = _embedder(known)
    tensorized = tensorize_graph_pair(_pair(0, graph=known), embedder, dtype=torch.float64)
    assert tensorized.query.node_features.dtype == torch.float64
    assert tensorized.provenance.node_features.dtype == torch.float64

    unseen = _pair(1, graph=_graph(suffix="-unseen"))
    with pytest.raises(PairTensorizationError, match="query graph"):
        tensorize_graph_pair(unseen, embedder)


def test_collation_offsets_nodes_and_preserves_twenty_pairs(tmp_path) -> None:
    _path, pairs, _dataset, _split = _dataset_and_split(tmp_path, count=20)
    embedder = _embedder(_graph())
    values = [tensorize_graph_pair(pair, embedder) for pair in pairs]
    batch = collate_graph_pairs(values)

    assert batch.query.num_graphs == batch.provenance.num_graphs == 20
    assert batch.labels.shape == (20,)
    assert torch.equal(batch.query.batch, torch.arange(20).repeat_interleave(2))
    assert torch.equal(batch.provenance.edge_batch, torch.arange(20))
    assert torch.equal(
        batch.provenance.edge_index,
        torch.stack((torch.arange(1, 40, 2), torch.arange(0, 40, 2))),
    )
    assert batch.query.node_features.device == batch.labels.device
    assert batch.query.node_features.dtype == batch.labels.dtype == torch.float32


def test_factory_is_absolute_step_deterministic_and_resumable(tmp_path) -> None:
    _path, _pairs, dataset, split = _dataset_and_split(tmp_path, count=45)
    embedder = _embedder(_graph())
    first = PaperPairBatchFactory(dataset, split, embedder, seed=101)
    second = PaperPairBatchFactory(dataset, split, embedder, seed=101)
    assert first.indices_for_step(0) == second.indices_for_step(0)
    assert len(set(first.indices_for_step(0))) == 20
    assert set(first.indices_for_step(0)).isdisjoint(first.indices_for_step(1))

    first_batch = first(0)
    state = first.state_dict()
    resumed = PaperPairBatchFactory(dataset, split, embedder, seed=101)
    resumed.load_state_dict(state)
    uninterrupted_next = first(1)
    resumed_next = resumed(1)
    assert torch.equal(first_batch.labels, second.batch_for_step(0).labels)
    assert torch.equal(uninterrupted_next.query.node_features, resumed_next.query.node_features)
    assert torch.equal(uninterrupted_next.labels, resumed_next.labels)

    replacement = PaperPairBatchFactory(
        dataset, split, embedder, seed=101, sampling="with_replacement"
    )
    assert len(replacement.indices_for_step(8)) == 20
    assert replacement.indices_for_step(8) == replacement.indices_for_step(8)


def test_split_rejects_report_training_and_cross_split_lineage(tmp_path) -> None:
    pair_path = tmp_path / "report-pairs.jsonl"
    pairs = tuple(_pair(index) for index in range(20)) + (
        _pair(20, pair_kind="report_derived"),
    )
    _write_pairs(pair_path, pairs)
    dataset = load_graph_pair_jsonl(pair_path)
    with pytest.raises(PairSplitError, match="only benign-derived"):
        build_pair_split_manifest(
            dataset, train_pair_sha256=dataset.manifest.pair_sha256
        )

    benign_path = tmp_path / "leaky-pairs.jsonl"
    benign = tuple(_pair(index) for index in range(21))
    _write_pairs(benign_path, benign)
    benign_dataset = load_graph_pair_jsonl(benign_path)
    with pytest.raises(PairSplitError, match="lineage leakage"):
        build_pair_split_manifest(
            benign_dataset,
            train_pair_sha256=benign_dataset.manifest.pair_sha256[:20],
            validation_pair_sha256=benign_dataset.manifest.pair_sha256[20:],
        )


def test_factory_batch_runs_one_real_matching_step_and_function_resumes(tmp_path) -> None:
    pair_path, _pairs, dataset, split = _dataset_and_split(tmp_path, count=20)
    split_path = tmp_path / "split.json"
    _write_split(split_path, split)
    embedder = _embedder(_graph(), embedding_dim=2)
    transe_path = tmp_path / "transe.pt"
    embedder.save(transe_path)

    factory = PaperPairBatchFactory(dataset, split, embedder, seed=17)
    torch.manual_seed(3)
    from attackweaver.matching import AttackWeaverMatcher

    trainer = MatchingTrainer(
        AttackWeaverMatcher(2, 2, MatchingConfig(gumbel_temperature=0.7)),
        MatchingTrainingConfig(seed=17),
    )
    result = trainer._train_one_step(factory(0))
    assert result.step == trainer.current_step == factory.next_step == 1

    checkpoint = tmp_path / "pair-training.pt"
    partial = train_matching_from_pairs(
        pair_jsonl_path=pair_path,
        split_manifest_path=split_path,
        transe_checkpoint_path=transe_path,
        matching_config=MatchingConfig(gumbel_temperature=0.7),
        seed=19,
        max_steps=1,
        checkpoint_path=checkpoint,
    )
    assert partial.summary.start_step == 0
    assert partial.summary.final_step == 1
    resumed = train_matching_from_pairs(
        pair_jsonl_path=pair_path,
        split_manifest_path=split_path,
        transe_checkpoint_path=transe_path,
        matching_config=MatchingConfig(gumbel_temperature=0.7),
        seed=19,
        max_steps=1,
        resume_from=checkpoint,
    )
    assert resumed.summary.start_step == 1
    assert resumed.summary.final_step == 2


def test_temporal_evidence_builds_hash_bound_source_window_8_1_1(tmp_path) -> None:
    pair_path = tmp_path / "temporal-pairs.jsonl"
    benign = tuple(_temporal_pair(index, index, index) for index in range(10))
    report = _temporal_pair(10, 0, 10, report=True)
    _write_pairs(pair_path, benign + (report,))
    dataset = load_graph_pair_jsonl(pair_path)

    evidence = derive_pair_temporal_evidence(dataset)
    assert len(evidence.observations) == 21
    assert len(evidence.manifest_sha256) == 64
    split = build_chronological_pair_split(dataset)
    assert split.temporal_evidence == evidence
    assert split.to_dict()["format_version"] == "attackweaver-pair-split-v2"
    assert len(split.train_pair_sha256) == 8
    assert len(split.validation_pair_sha256) == 1
    assert len(split.test_pair_sha256) == 2
    assert report.pair_sha256 in split.test_pair_sha256
    assert len(validate_pair_split(dataset, split)) == 8

    split_path = tmp_path / "temporal-split.json"
    _write_split(split_path, split)
    loaded = load_pair_split_manifest(split_path)
    assert loaded == split
    assert PairSplitManifest.from_dict(split.to_dict()) == split

    changed_rows = list(evidence.observations)
    changed_rows[0] = replace(
        changed_rows[0], first_timestamp=changed_rows[0].first_timestamp + 0.25
    )
    changed_evidence = replace(evidence, observations=tuple(changed_rows))
    changed_split = replace(split, temporal_evidence=changed_evidence)
    assert changed_split.manifest_sha256 != split.manifest_sha256
    with pytest.raises(PairSplitError, match="does not match canonical"):
        validate_pair_split(dataset, changed_split)


def test_temporal_split_rejects_missing_time_and_early_attack(tmp_path) -> None:
    missing_path = tmp_path / "missing-time.jsonl"
    benign = tuple(_temporal_pair(index, index, index) for index in range(10))
    missing_attack = _temporal_pair(
        10,
        0,
        10,
        report=True,
        candidate_graph=_graph(suffix="-missing-attack-time"),
    )
    _write_pairs(missing_path, benign + (missing_attack,))
    with pytest.raises(PairSplitError, match="missing a verifiable timestamp"):
        build_chronological_pair_split(load_graph_pair_jsonl(missing_path))

    early_path = tmp_path / "early-attack.jsonl"
    early_attack = _temporal_pair(10, 0, 8, report=True)
    _write_pairs(early_path, benign + (early_attack,))
    with pytest.raises(PairSplitError, match="strictly after every benign"):
        build_chronological_pair_split(load_graph_pair_jsonl(early_path))


def test_temporal_split_rejects_pair_crossing_source_window_boundary(tmp_path) -> None:
    pair_path = tmp_path / "crossing-pairs.jsonl"
    benign = tuple(_temporal_pair(index, index, index) for index in range(10))
    crossing = _temporal_pair(11, 7, 8)
    report = _temporal_pair(10, 0, 10, report=True)
    _write_pairs(pair_path, benign + (crossing, report))
    dataset = load_graph_pair_jsonl(pair_path)
    with pytest.raises(PairSplitError, match="crosses chronological"):
        build_chronological_pair_split(dataset)
