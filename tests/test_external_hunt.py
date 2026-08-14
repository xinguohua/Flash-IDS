import hashlib
import json
from pathlib import Path

import pytest
import torch

from attackweaver.backends import DeterministicScoreBackend
from attackweaver.cli import _hunt_payload
from attackweaver.config import MatchingConfig, PartitionConfig, ReasoningConfig
from attackweaver.embedding import TransEConfig, TransEEmbedder
from attackweaver.external_events import StrictJsonlEventSource
from attackweaver.hunt import AttackWeaverPipeline
from attackweaver.matching import AttackWeaverMatcher
from attackweaver.partition import PartitionResult
from attackweaver.pipeline import (
    IdentifiedAuditEvent,
    build_external_grounded_graph,
    build_grounded_graph,
)
from attackweaver.release_ingest import (
    DatasetSlice,
    ingest_dataset_release,
    ingest_dataset_release_to_files,
    load_dataset_release_registry,
)
from attackweaver.resource_monitor import ResourcePolicy, StageResourceBook


def _write_events(path: Path, events) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        for event in events:
            handle.write(
                json.dumps(
                    {
                        "event_id": event.event_id,
                        "actor_id": event.actor_id,
                        "actor_type": event.actor_type,
                        "object_id": event.object_id,
                        "object_type": event.object_type,
                        "relation": event.relation,
                        "timestamp": event.timestamp,
                        "namespace": event.namespace,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )


def _embedder(graph):
    config = TransEConfig(
        embedding_dim=8,
        learning_rate=0.01,
        epochs=1,
        batch_size=2,
        margin=1.0,
        negatives_per_positive=1,
        p_norm=1,
        seed=7,
        weight_decay=0.0,
        normalize_entities=True,
        corrupt_head_probability=0.5,
        init_bound=0.1,
    )
    result = TransEEmbedder(config)
    result.fit(graph.triples)
    return result


def _one_community(graph, config):
    return PartitionResult(
        communities=(frozenset(node.id for node in graph.nodes),),
        gamma=config.gamma,
        seed=config.seed,
        weighted_edges=(),
    )


def _pipeline(graph, *, inline_limit=100_000):
    torch.manual_seed(19)
    matcher = AttackWeaverMatcher(
        8, 8, MatchingConfig(match_threshold=1e-6)
    ).eval()
    return AttackWeaverPipeline(
        embedder=_embedder(graph),
        matcher=matcher,
        partition_config=PartitionConfig(seed=13),
        reasoning_config=ReasoningConfig(top_k=1, max_depth=1),
        reasoning_backend=DeterministicScoreBackend(("WRITE",)),
        partitioner=_one_community,
        simplification_config=None,
        external_inline_event_limit=inline_limit,
        external_candidate_limit=32,
    )


def test_strict_reader_is_line_oriented_and_disk_checks_duplicate_ids(
    tmp_path, monkeypatch
):
    path = tmp_path / "events.jsonl"
    event = IdentifiedAuditEvent(
        "event-1", "p", "PROCESS", "f", "FILE", "WRITE", 1
    )
    _write_events(path, (event, event))

    def forbidden(*args, **kwargs):
        raise AssertionError("read_bytes/read_text is forbidden for scalable JSONL")

    monkeypatch.setattr(Path, "read_bytes", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    source = StrictJsonlEventSource(path)
    assert not isinstance(source, tuple)
    with pytest.raises(ValueError, match="duplicate event_id"):
        list(source)


def test_sqlite_aggregation_and_grounding_equal_in_memory_path(tmp_path):
    events = (
        IdentifiedAuditEvent(
            "event-2", "p", "PROCESS", "f", "FILE", "WRITE", 2
        ),
        IdentifiedAuditEvent(
            "event-1", "p", "PROCESS", "f", "FILE", "WRITE", 1
        ),
        IdentifiedAuditEvent(
            "event-3", "f", "FILE", "p2", "PROCESS", "READ", 3
        ),
    )
    path = tmp_path / "events.jsonl"
    _write_events(path, events)
    external = build_external_grounded_graph(StrictJsonlEventSource(path))
    memory = build_grounded_graph(events)
    try:
        assert external.is_external
        assert external.observed_triples == ()
        assert external.edge_event_ids == ()
        assert external.observed_event_count == 3
        materialized = external.materialize()
        assert materialized.graph == memory.graph
        assert materialized.observed_triples == memory.observed_triples
        assert materialized.edge_event_ids == memory.edge_event_ids
    finally:
        external.external_store.close()


def test_small_external_hunt_matches_legacy_in_memory_result(tmp_path):
    events = (
        IdentifiedAuditEvent(
            "event-1", "p", "PROCESS", "f", "FILE", "WRITE", 1
        ),
        IdentifiedAuditEvent(
            "event-2", "p2", "PROCESS", "f", "FILE", "READ", 2
        ),
    )
    graph = build_grounded_graph(events).graph
    path = tmp_path / "events.jsonl"
    _write_events(path, events)
    memory = _pipeline(graph).hunt("A process writes a file.", graph, events)
    external = _pipeline(graph).hunt(
        "A process writes a file.", graph, StrictJsonlEventSource(path)
    )

    assert external.manifest == memory.manifest
    assert external.partition == memory.partition
    assert external.communities == memory.communities
    assert external.reasoning == memory.reasoning
    assert external.attack_event_ids == memory.attack_event_ids
    assert external.observed_event_count == memory.observed_event_count


def test_external_store_is_closed_when_partition_fails(tmp_path, monkeypatch):
    event = IdentifiedAuditEvent(
        "event-1", "p", "PROCESS", "f", "FILE", "WRITE", 1
    )
    graph = build_grounded_graph((event,)).graph
    path = tmp_path / "events.jsonl"
    _write_events(path, (event,))
    pipeline = _pipeline(graph)

    def fail_partition(graph, config):
        raise RuntimeError("partition failed")

    pipeline.partitioner = fail_partition
    from attackweaver.external_events import ExternalGroundedEventStore

    original_close = ExternalGroundedEventStore.close
    closed_paths = []

    def record_close(self):
        closed_paths.append(self.path)
        original_close(self)

    monkeypatch.setattr(ExternalGroundedEventStore, "close", record_close)
    with pytest.raises(RuntimeError, match="partition failed"):
        pipeline.hunt(
            "A process writes a file.", graph, StrictJsonlEventSource(path)
        )
    assert closed_paths
    assert all(not item.exists() for item in closed_paths)


def test_compact_hunt_binds_full_lineage_but_inlines_only_reasoned_ids(tmp_path):
    events = tuple(
        IdentifiedAuditEvent(
            f"event-{index}",
            f"p-{index}",
            "PROCESS",
            "f",
            "FILE",
            "WRITE",
            index,
        )
        for index in range(1, 5)
    )
    graph = build_grounded_graph(events).graph
    path = tmp_path / "events.jsonl"
    _write_events(path, events)
    resources = StageResourceBook(
        ResourcePolicy(host="disabled", gpu="disabled", nvidia_smi="disabled")
    )
    result = _pipeline(graph, inline_limit=1).hunt(
        "A process writes a file.",
        graph,
        StrictJsonlEventSource(path),
        stage_resource_book=resources,
    )
    community = result.communities[0]

    assert community.compact_lineage is True
    assert community.raw_event_count == len(events)
    assert set(community.raw_event_ids) == set(result.attack_event_ids)
    assert len(community.raw_event_ids) < community.raw_event_count
    assert len(community.raw_event_ids_sha256) == 64
    assert len(community.relation_scores_sha256) == 64
    assert set(result.stage_intervals) == {
        "graph_preparation",
        "partition",
        "search",
        "reconstruction",
    }
    payload = _hunt_payload(result)
    row = payload["communities"][0]
    assert row["raw_event_count"] == len(events)
    assert row["compact_lineage"] is True
    assert hashlib.sha256(path.read_bytes()).hexdigest() != row[
        "raw_event_ids_sha256"
    ]


def test_optc_release_file_ingestion_streams_and_matches_ordinary_api(
    tmp_path, monkeypatch
):
    source = tmp_path / "events.csv"
    source.write_text(
        "hostname,id,actorID,actor_type,objectID,object,action,timestamp\n"
        + "".join(
            f"h-{index},n-{index},p-{index},PROCESS,f-{index},FILE,WRITE,{index}\n"
            for index in range(1, 101)
        ),
        encoding="utf-8",
    )
    registry = load_dataset_release_registry("configs/dataset_releases.json")
    selected = DatasetSlice(start=1, end=101)
    ordinary = ingest_dataset_release(
        registry,
        "optc",
        [source],
        source_root=tmp_path,
        dataset_slice=selected,
    )
    expected_events = tmp_path / "expected.jsonl"
    expected_manifest = tmp_path / "expected.manifest.json"
    ordinary.write(expected_events, expected_manifest)

    import attackweaver.release_ingest as release_ingest

    def forbidden(*args, **kwargs):
        raise AssertionError("in-memory release event accumulation is forbidden")

    monkeypatch.setattr(release_ingest, "_parse_optc", forbidden)
    monkeypatch.setattr(release_ingest, "_canonical_event_jsonl", forbidden)
    events = tmp_path / "streamed.jsonl"
    manifest_path = tmp_path / "streamed.manifest.json"
    manifest = ingest_dataset_release_to_files(
        registry,
        "optc",
        [source],
        events,
        manifest_path,
        source_root=tmp_path,
        dataset_slice=selected,
    )

    assert manifest == ordinary.manifest
    with events.open("rb") as actual, expected_events.open("rb") as expected:
        assert actual.read() == expected.read()
    assert json.loads(manifest_path.read_text(encoding="utf-8"))[
        "manifest_sha256"
    ] == manifest.manifest_sha256


def test_streaming_release_pair_is_fresh_atomic_and_nonempty(tmp_path, monkeypatch):
    source = tmp_path / "events.csv"
    source.write_text(
        "hostname,id,actorID,actor_type,objectID,object,action,timestamp\n"
        "h,n,p,PROCESS,f,FILE,WRITE,1\n",
        encoding="utf-8",
    )
    registry = load_dataset_release_registry("configs/dataset_releases.json")
    import attackweaver.release_ingest as release_ingest

    empty_events = tmp_path / "empty.jsonl"
    empty_manifest = tmp_path / "empty.manifest.json"
    with pytest.raises(ValueError, match="contains no audit events"):
        ingest_dataset_release_to_files(
            registry,
            "optc",
            [source],
            empty_events,
            empty_manifest,
            source_root=tmp_path,
            dataset_slice=DatasetSlice(start=2, end=3),
        )
    assert not empty_events.exists()
    assert not empty_manifest.exists()

    events = tmp_path / "atomic.jsonl"
    manifest = tmp_path / "atomic.manifest.json"
    real_link = release_ingest.os.link
    calls = 0

    def fail_second_link(source_path, target_path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("manifest publication failed")
        return real_link(source_path, target_path)

    monkeypatch.setattr(release_ingest.os, "link", fail_second_link)
    with pytest.raises(OSError, match="manifest publication failed"):
        ingest_dataset_release_to_files(
            registry,
            "optc",
            [source],
            events,
            manifest,
            source_root=tmp_path,
        )
    assert not events.exists()
    assert not manifest.exists()

    monkeypatch.setattr(release_ingest.os, "link", real_link)
    events.write_text("do-not-overwrite", encoding="utf-8")
    with pytest.raises(FileExistsError, match="fresh"):
        ingest_dataset_release_to_files(
            registry,
            "optc",
            [source],
            events,
            manifest,
            source_root=tmp_path,
        )
    assert events.read_text(encoding="utf-8") == "do-not-overwrite"
