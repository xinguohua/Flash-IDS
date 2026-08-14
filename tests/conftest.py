from __future__ import annotations

import hashlib
import json

import pytest

from attackweaver.corpus_v2 import (
    PROVENANCE_VERSION,
    canonical_edge_id,
)
from attackweaver.lora import AlpacaSample
from attackweaver.reasoning import GroundedReasoner, ObservedTriple, ReasoningPath
from attackweaver.training_protocol import (
    adapt_coverage_sample,
    adapt_step_selection_sample,
    load_runtime_protocol_jsonl,
)


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture
def verified_selection_protocol_factory(tmp_path):
    """Build one real corpus/provenance/runtime join for trainer tests."""

    def build(*, protocol_mutator=None, provenance_mutator=None):
        report = "Bound report text."
        sample_payload = {
            "sample_id": "selection-1",
            "task": "step_selection",
            "instruction": "Select the matching observed event.",
            "input": "Report plus A-D candidates.",
            "output": "A",
            "source_dataset": "otrf-training",
        }
        sample = AlpacaSample(
            **sample_payload,
            record_sha256=_canonical_sha256(sample_payload),
        )
        labels = ("A", "B", "C", "D")
        triples = tuple(
            ObservedTriple(
                f"event-{label.lower()}",
                "root",
                f"REL_{label}",
                f"entity-{label.lower()}",
                float(index + 1),
                0.9 - index * 0.1,
            )
            for index, label in enumerate(labels)
        )
        reasoner = GroundedReasoner(triples)
        path = ReasoningPath("root")
        candidates = reasoner.discover_path_extensions((path,))
        option_edge_ids = {
            label: f"event-{label.lower()}" for label in labels
        }
        example = adapt_step_selection_sample(
            sample,
            report=report,
            paths=(path,),
            candidates=candidates,
            option_edge_ids=option_edge_ids,
            limit=7,
        )

        graph_sha256 = _canonical_sha256("graph")
        graph_file_sha256 = _canonical_sha256("graph-file")
        candidate_rows = []
        selection_options = {}
        for label, triple in zip(labels, triples):
            edge_sha256 = canonical_edge_id(
                triple.source, triple.relation, triple.target
            )
            candidate_id = f"candidate-{label}"
            selection_options[label] = candidate_id
            binding = {
                "normalized_event_id": triple.edge_id,
                "raw_source_id": "raw-source",
                "raw_record_id": f"record-{label}",
                "byte_span": {"start": 0, "end": 1},
                "raw_record_sha256": _canonical_sha256(f"record-{label}"),
                "raw_file_sha256": _canonical_sha256("raw-file"),
                "raw_log_snapshot_sha256": _canonical_sha256("snapshot"),
                "raw_window_sha256": _canonical_sha256("window"),
                "canonical_graph_id": "graph-1",
                "canonical_graph_sha256": graph_sha256,
                "canonical_edge_id": edge_sha256,
            }
            candidate_rows.append(
                {
                    "candidate_id": candidate_id,
                    "canonical_edge_id": edge_sha256,
                    "head": triple.source,
                    "relation": triple.relation,
                    "tail": triple.target,
                    "evidence": [binding],
                }
            )

        def parent_path(
            *, path_id, event_id, anchor, endpoint, relation, record_id
        ):
            edge_sha256 = canonical_edge_id(anchor, relation, endpoint)
            binding = {
                "normalized_event_id": event_id,
                "raw_source_id": "raw-source",
                "raw_record_id": record_id,
                "byte_span": {"start": 0, "end": 1},
                "raw_record_sha256": _canonical_sha256(record_id),
                "raw_file_sha256": _canonical_sha256("raw-file"),
                "raw_log_snapshot_sha256": _canonical_sha256("snapshot"),
                "raw_window_sha256": _canonical_sha256("window"),
                "canonical_graph_id": "graph-1",
                "canonical_graph_sha256": graph_sha256,
                "canonical_edge_id": edge_sha256,
            }
            return {
                "candidate_path_id": path_id,
                "steps": [
                    {
                        "canonical_edge_id": edge_sha256,
                        "head": anchor,
                        "relation": relation,
                        "tail": endpoint,
                        "direction": "forward",
                        "traversal_entry": anchor,
                        "traversal_exit": endpoint,
                        "evidence": [binding],
                    }
                ],
                "binding_summary": {
                    "raw_log_snapshot_sha256": [
                        binding["raw_log_snapshot_sha256"]
                    ],
                    "raw_record_ids": [
                        f"{binding['raw_source_id']}:{binding['raw_record_id']}"
                    ],
                    "byte_spans": [
                        [
                            binding["raw_source_id"],
                            binding["byte_span"]["start"],
                            binding["byte_span"]["end"],
                        ]
                    ],
                    "normalized_event_ids": [event_id],
                    "canonical_edge_ids": [edge_sha256],
                },
            }

        parent_paths = [
            parent_path(
                path_id="selection-parent-forward",
                event_id="event-parent-forward",
                anchor="selection-anchor-forward",
                endpoint="root",
                relation="PARENT_FORWARD",
                record_id="selection-parent-forward-record",
            ),
            parent_path(
                path_id="selection-parent-reverse-a",
                event_id="event-parent-reverse-a",
                anchor="selection-anchor-reverse-a",
                endpoint="entity-a",
                relation="PARENT_REVERSE_A",
                record_id="selection-parent-reverse-a-record",
            ),
        ]
        provenance = {
            "format_version": PROVENANCE_VERSION,
            "sample_id": sample.sample_id,
            "record_sha256": sample.record_sha256,
            "source_dataset": sample.source_dataset,
            "technique_ids": ["T1001"],
            "report_evidence": {
                "report_id": "report-1",
                "report_file_sha256": _canonical_sha256("report-file"),
                "byte_span": {"start": 0, "end": len(report.encode("utf-8"))},
                "span_sha256": hashlib.sha256(report.encode("utf-8")).hexdigest(),
            },
            "canonical_graph": {
                "graph_id": "graph-1",
                "graph_file_sha256": graph_file_sha256,
                "graph_sha256": graph_sha256,
            },
            "candidate_triples": candidate_rows,
            "candidate_paths": parent_paths,
            "selection_options": selection_options,
        }
        provenance["evidence_sha256"] = _canonical_sha256(provenance)
        protocol_payload = dict(example.to_dict())
        if protocol_mutator is not None:
            protocol_mutator(protocol_payload)
        if provenance_mutator is not None:
            provenance_mutator(provenance)

        protocol_path = tmp_path / "runtime-protocol.jsonl"
        provenance_path = tmp_path / "corpus-v2-provenance.jsonl"
        protocol_path.write_text(
            json.dumps(protocol_payload, sort_keys=True) + "\n", encoding="utf-8"
        )
        provenance_path.write_text(
            json.dumps(provenance, sort_keys=True) + "\n", encoding="utf-8"
        )
        verified = load_runtime_protocol_jsonl(
            protocol_path,
            corpus_provenance_path=provenance_path,
            samples=(sample,),
        )
        return sample, verified[0], protocol_path, provenance_path

    return build


@pytest.fixture
def verified_coverage_protocol_factory(tmp_path):
    """Build one coverage protocol joined to a real provenance path."""

    def build(*, protocol_mutator=None):
        report = "A download is followed by execution."
        sample_payload = {
            "sample_id": "coverage-1",
            "task": "coverage_determination",
            "instruction": "Determine collective path coverage.",
            "input": "Report plus one candidate path.",
            "output": "True",
            "source_dataset": "otrf-training",
        }
        sample = AlpacaSample(
            **sample_payload,
            record_sha256=_canonical_sha256(sample_payload),
        )
        triples = (
            ObservedTriple("event-download", "root", "WRITE", "payload", 1.0, 0.9),
            ObservedTriple("event-exec", "payload", "EXEC", "shell", 2.0, 0.8),
        )
        reasoner = GroundedReasoner(triples)
        path = ReasoningPath("root")
        path = path.extend(reasoner.discover_candidates(path)[0])
        path = path.extend(reasoner.discover_candidates(path)[0])
        observed = {triple.edge_id: triple for triple in triples}
        example = adapt_coverage_sample(
            sample,
            report=report,
            paths=(path,),
            observed=observed,
            report_step_ids=("download", "execute"),
            support_edge_ids_by_step={
                "download": ("event-download",),
                "execute": ("event-exec",),
            },
        )

        graph_sha256 = _canonical_sha256("coverage-graph")
        graph_file_sha256 = _canonical_sha256("coverage-graph-file")
        path_steps = []
        bindings = []
        traversal = (("root", "payload"), ("payload", "shell"))
        for index, (triple, (entry, exit_node)) in enumerate(
            zip(triples, traversal), start=1
        ):
            edge_sha256 = canonical_edge_id(
                triple.source, triple.relation, triple.target
            )
            binding = {
                "normalized_event_id": triple.edge_id,
                "raw_source_id": "raw-source",
                "raw_record_id": f"coverage-record-{index}",
                "byte_span": {"start": index - 1, "end": index},
                "raw_record_sha256": _canonical_sha256(f"coverage-record-{index}"),
                "raw_file_sha256": _canonical_sha256("coverage-raw-file"),
                "raw_log_snapshot_sha256": _canonical_sha256("coverage-snapshot"),
                "raw_window_sha256": _canonical_sha256("coverage-window"),
                "canonical_graph_id": "coverage-graph-1",
                "canonical_graph_sha256": graph_sha256,
                "canonical_edge_id": edge_sha256,
            }
            bindings.append(binding)
            path_steps.append(
                {
                    "canonical_edge_id": edge_sha256,
                    "head": triple.source,
                    "relation": triple.relation,
                    "tail": triple.target,
                    "direction": "forward",
                    "traversal_entry": entry,
                    "traversal_exit": exit_node,
                    "evidence": [binding],
                }
            )
        provenance_path_row = {
            "candidate_path_id": "path-1",
            "steps": path_steps,
            "binding_summary": {
                "raw_log_snapshot_sha256": sorted(
                    {binding["raw_log_snapshot_sha256"] for binding in bindings}
                ),
                "raw_record_ids": sorted(
                    f"{binding['raw_source_id']}:{binding['raw_record_id']}"
                    for binding in bindings
                ),
                "byte_spans": sorted(
                    [
                        binding["raw_source_id"],
                        binding["byte_span"]["start"],
                        binding["byte_span"]["end"],
                    ]
                    for binding in bindings
                ),
                "normalized_event_ids": sorted(
                    binding["normalized_event_id"] for binding in bindings
                ),
                "canonical_edge_ids": [
                    step["canonical_edge_id"] for step in path_steps
                ],
            },
        }
        provenance = {
            "format_version": PROVENANCE_VERSION,
            "sample_id": sample.sample_id,
            "record_sha256": sample.record_sha256,
            "source_dataset": sample.source_dataset,
            "technique_ids": ["T1001", "T1059"],
            "report_evidence": {
                "report_id": "coverage-report-1",
                "report_file_sha256": _canonical_sha256("coverage-report-file"),
                "byte_span": {"start": 0, "end": len(report.encode("utf-8"))},
                "span_sha256": hashlib.sha256(report.encode("utf-8")).hexdigest(),
            },
            "canonical_graph": {
                "graph_id": "coverage-graph-1",
                "graph_file_sha256": graph_file_sha256,
                "graph_sha256": graph_sha256,
            },
            "candidate_triples": [],
            "candidate_paths": [provenance_path_row],
            "selection_options": None,
        }
        provenance["evidence_sha256"] = _canonical_sha256(provenance)
        protocol_payload = dict(example.to_dict())
        if protocol_mutator is not None:
            protocol_mutator(protocol_payload)

        protocol_path = tmp_path / "coverage-runtime-protocol.jsonl"
        provenance_path = tmp_path / "coverage-corpus-v2-provenance.jsonl"
        protocol_path.write_text(
            json.dumps(protocol_payload, sort_keys=True) + "\n", encoding="utf-8"
        )
        provenance_path.write_text(
            json.dumps(provenance, sort_keys=True) + "\n", encoding="utf-8"
        )
        verified = load_runtime_protocol_jsonl(
            protocol_path,
            corpus_provenance_path=provenance_path,
            samples=(sample,),
        )
        return sample, verified[0], protocol_path, provenance_path

    return build


@pytest.fixture
def bound_matcher_runtime_fixture(tmp_path):
    """Create real pair/TransE/completed-matcher artifacts for batch tests."""

    from dataclasses import asdict

    import torch

    from attackweaver.config import MatchingConfig
    from attackweaver.embedding import TransEConfig, TransEEmbedder
    from attackweaver.graph import CanonicalEdge, CanonicalGraph, CanonicalNode, EntityType
    from attackweaver.matching import AttackWeaverMatcher
    from attackweaver.pair_training import (
        build_pair_split_manifest,
        load_graph_pair_jsonl,
    )
    from attackweaver.pairs import GraphPairArtifact, GraphPairManifest
    from attackweaver.query import canonical_graph_sha256, canonical_json_sha256
    from attackweaver.training import (
        MatchingTrainer,
        MatchingTrainingConfig,
        PAPER_GNN_TRAINING_STEPS,
    )

    def digest(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    def graph(index: int, role: str, *, candidate: bool) -> CanonicalGraph:
        prefix = f"{role}-{index}"
        process = f"process:{prefix}-p"
        file_id = f"file:{prefix}-f"
        socket = f"socket:{prefix}-s"
        nodes = [
            CanonicalNode(process, EntityType.PROCESS, f"{prefix}-p"),
            CanonicalNode(file_id, EntityType.FILE, f"{prefix}-f"),
        ]
        edges = [CanonicalEdge(process, "WRITE", file_id)]
        if candidate:
            nodes.append(CanonicalNode(socket, EntityType.SOCKET, f"{prefix}-s"))
            edges.append(CanonicalEdge(file_id, "SEND", socket))
        return CanonicalGraph(nodes=tuple(nodes), edges=tuple(edges))

    pairs = []
    all_triples = []
    for index in range(4):
        query = graph(index, "query", candidate=False)
        candidate = graph(index, "candidate", candidate=True)
        all_triples.extend(query.triples)
        all_triples.extend(candidate.triples)
        manifest = GraphPairManifest(
            pair_id=f"runtime-pair-{index}",
            pair_kind="benign_derived",
            label=bool(index % 2),
            query_source_id=f"query-source-{index}",
            query_source_sha256=digest(f"query-source-{index}"),
            candidate_source_id=f"candidate-source-{index}",
            candidate_source_sha256=digest(f"candidate-source-{index}"),
            query_parent_graph_sha256=digest(f"query-parent-{index}"),
            candidate_parent_graph_sha256=digest(f"candidate-parent-{index}"),
            query_graph_sha256=canonical_graph_sha256(query),
            candidate_graph_sha256=canonical_graph_sha256(candidate),
            query_config_sha256=digest(f"query-config-{index}"),
            candidate_config_sha256=digest(f"candidate-config-{index}"),
            labeling_config_sha256=digest(f"label-config-{index}"),
            query_artifact_sha256=None,
            review_consensus_sha256=None,
            annotation_sha256=None,
        )
        pairs.append(GraphPairArtifact(query, candidate, manifest))

    pair_path = tmp_path / "pairs.jsonl"
    pair_path.write_text(
        "".join(
            json.dumps(
                pair.to_dict(),
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
            for pair in pairs
        ),
        encoding="utf-8",
    )
    dataset = load_graph_pair_jsonl(pair_path)
    split = build_pair_split_manifest(
        dataset,
        train_pair_sha256=dataset.manifest.pair_sha256[:2],
        test_pair_sha256=dataset.manifest.pair_sha256[2:],
    )
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps(split.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    embedder = TransEEmbedder(
        TransEConfig(
            embedding_dim=4,
            learning_rate=0.02,
            epochs=1,
            batch_size=4,
            margin=1.0,
            negatives_per_positive=1,
            p_norm=1,
            seed=41,
            weight_decay=0.0,
            normalize_entities=True,
            corrupt_head_probability=0.5,
            init_bound=0.2,
            device="cpu",
        )
    )
    embedder.fit(all_triples)
    transe_path = tmp_path / "transe.pt"
    embedder.save(transe_path)

    matching_config = MatchingConfig(gumbel_temperature=0.7)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(43)
        matcher = AttackWeaverMatcher(4, 4, matching_config)
    trainer = MatchingTrainer(matcher, MatchingTrainingConfig(seed=47))
    checkpoint_state = dict(trainer.state_dict())
    checkpoint_state["current_step"] = PAPER_GNN_TRAINING_STEPS
    matcher_path = tmp_path / "matcher.pt"
    torch.save(checkpoint_state, matcher_path)
    joint_path = tmp_path / "matcher.joint.pt"
    torch.save(
        {"factory_state": {}, "trainer_state": checkpoint_state, "version": 1},
        joint_path,
    )
    matcher_manifest = {
        "format_version": "attackweaver-matcher-training-manifest-v1",
        "pairs_path": str(pair_path),
        "pair_dataset": dataset.manifest.to_dict(),
        "pair_split": split.to_dict(),
        "transe_checkpoint_path": str(transe_path),
        "transe_checkpoint_sha256": hashlib.sha256(transe_path.read_bytes()).hexdigest(),
        "matching_configuration": asdict(matching_config),
        "matching_configuration_sha256": canonical_json_sha256(asdict(matching_config)),
        "training_seed": 47,
        "sampling": "without_replacement",
        "start_step": 0,
        "final_step": PAPER_GNN_TRAINING_STEPS,
        "paper_training_steps": PAPER_GNN_TRAINING_STEPS,
        "complete": True,
        "last_result": None,
        "joint_checkpoint_path": str(joint_path),
        "joint_checkpoint_sha256": hashlib.sha256(joint_path.read_bytes()).hexdigest(),
        "matcher_checkpoint_path": str(matcher_path),
        "matcher_checkpoint_sha256": hashlib.sha256(matcher_path.read_bytes()).hexdigest(),
    }
    matcher_manifest_path = tmp_path / "matcher.pt.manifest.json"
    matcher_manifest_path.write_text(
        json.dumps(matcher_manifest, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return {
        "pair_path": pair_path,
        "pairs": tuple(pairs),
        "dataset": dataset,
        "split": split,
        "split_path": split_path,
        "transe_path": transe_path,
        "matcher_path": matcher_path,
        "matcher_manifest_path": matcher_manifest_path,
        "matching_config": matching_config,
    }
