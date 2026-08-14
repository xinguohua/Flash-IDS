from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
from typing import Optional

import pytest

from attackweaver.community_pair_map import (
    CommunityPairMapArtifact,
    materialize_community_pair_map,
    reviewed_annotation_sha256,
    validate_community_pair_map_for_hunt,
)
from attackweaver.baseline_inference import (
    BaselineInferenceError,
    _rq6_scenario_lineage,
)
from attackweaver.cli import main
from attackweaver.paper_point_executor import _validate_community_pair_producers
from attackweaver.config import PartitionConfig
from attackweaver.graph import (
    CanonicalGraph,
    CanonicalNode,
    EntityType,
    GraphBuildConfig,
)
from attackweaver.hunt import CommunityHuntResult, HuntManifest, HuntResult
from attackweaver.pairs import (
    GraphPairArtifact,
    GraphPairManifest,
    ReportContainmentConfig,
)
from attackweaver.pair_training import PairSplitManifest, load_graph_pair_jsonl
from attackweaver.partition import PartitionResult
from attackweaver.pipeline import (
    IdentifiedAuditEvent,
    build_grounded_graph,
    canonical_graph_fingerprint,
    induced_community_subgraph,
)
from attackweaver.query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_sha256,
    compute_review_consensus_sha256,
)
from attackweaver.scenario_evaluation import GroundTruthArtifact
from attackweaver.simplification import SimplificationConfig


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _query(
    graph, *, report_sha: Optional[str] = None, audit_sha: Optional[str] = None
) -> QueryGraphArtifact:
    report_sha = _sha("report") if report_sha is None else report_sha
    audit_sha = _sha("audit") if audit_sha is None else audit_sha
    extracted_sha = _sha("extracted")
    attack_nodes = tuple(node.id for node in graph.nodes)
    attack_edges = graph.triples
    consensus = compute_review_consensus_sha256(
        approved=True,
        report_source_id="report",
        report_sha256=report_sha,
        audit_source_id="audit",
        audit_sha256=audit_sha,
        extracted_query_sha256=extracted_sha,
        verified_query_sha256=canonical_graph_sha256(graph),
        attack_node_ids=attack_nodes,
        attack_edges=attack_edges,
    )
    reviews = tuple(
        ExpertReviewRecord(
            reviewer_id=f"reviewer-{index}",
            reviewer_role="doctoral_researcher_in_system_security",
            independent_review_sha256=_sha(f"review-{index}"),
            report_source_id="report",
            report_sha256=report_sha,
            audit_source_id="audit",
            audit_sha256=audit_sha,
            extracted_query_sha256=extracted_sha,
            verified_query_sha256=canonical_graph_sha256(graph),
            attack_node_ids=attack_nodes,
            attack_edges=attack_edges,
            consensus_approved=True,
            consensus_sha256=consensus,
        )
        for index in range(3)
    )
    return QueryGraphArtifact(
        artifact_id="query",
        report_source_id="report",
        report_sha256=report_sha,
        audit_source_id="audit",
        audit_sha256=audit_sha,
        extractor_name="extractor",
        extractor_version="1",
        extractor_config_sha256=_sha("extractor-config"),
        extracted_query_sha256=extracted_sha,
        graph=graph,
        reviews=reviews,
    )


def _fixture(tmp_path):
    events = (
        IdentifiedAuditEvent(
            event_id="e0",
            actor_id="p0",
            actor_type="PROCESS",
            relation="WRITE",
            object_id="f0",
            object_type="FILE",
            timestamp=1,
            namespace="scenario",
        ),
        IdentifiedAuditEvent(
            event_id="e1",
            actor_id="p1",
            actor_type="PROCESS",
            relation="WRITE",
            object_id="f1",
            object_type="FILE",
            timestamp=2,
            namespace="scenario",
        ),
    )
    events_path = tmp_path / "events.jsonl"
    events_path.write_text(
        "".join(
            json.dumps(
                {
                    "actor_id": row.actor_id,
                    "actor_type": row.actor_type,
                    "event_id": row.event_id,
                    "namespace": row.namespace,
                    "object_id": row.object_id,
                    "object_type": row.object_type,
                    "relation": row.relation,
                    "timestamp": row.timestamp,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
            for row in events
        ),
        encoding="utf-8",
    )
    report_path = tmp_path / "report.txt"
    report_path.write_text("report", encoding="utf-8")
    evidence = build_grounded_graph(events, GraphBuildConfig(prune_self_loops=False))
    communities = tuple(
        frozenset({f"scenario:process:p{index}", f"scenario:file:f{index}"})
        for index in range(2)
    )
    partition = PartitionResult(
        communities=communities,
        gamma=1.0,
        seed=17,
        weighted_edges=(),
    )

    def partitioner(graph, config):
        assert graph == evidence.graph
        return replace(partition, gamma=config.gamma, seed=config.seed)

    query = _query(
        induced_community_subgraph(evidence, communities[0]).graph,
        report_sha=_file_sha(report_path),
        audit_sha=_file_sha(events_path),
    )
    query_path = tmp_path / "query.json"
    query_path.write_text(query.to_json() + "\n", encoding="utf-8")
    events_sha = _file_sha(events_path)
    pairs = []
    labels = {"pair-0": True, "pair-1": False}
    for index, nodes in enumerate(communities):
        candidate = induced_community_subgraph(evidence, nodes).graph
        manifest = GraphPairManifest(
            pair_id=f"pair-{index}",
            pair_kind="report_derived",
            label=labels[f"pair-{index}"],
            query_source_id=query.report_source_id,
            query_source_sha256=query.report_sha256,
            candidate_source_id="events",
            candidate_source_sha256=events_sha,
            query_parent_graph_sha256=query.graph_sha256,
            candidate_parent_graph_sha256=canonical_graph_sha256(evidence.graph),
            query_graph_sha256=query.graph_sha256,
            candidate_graph_sha256=canonical_graph_sha256(candidate),
            query_config_sha256=query.extractor_config_sha256,
            candidate_config_sha256=_sha(f"candidate-config-{index}"),
            labeling_config_sha256=ReportContainmentConfig(
                containment_rule="all_annotated_nodes_and_edges",
                require_review_source_match=True,
            ).config_sha256,
            query_artifact_sha256=query.artifact_sha256,
            review_consensus_sha256=query.consensus_sha256,
            annotation_sha256=reviewed_annotation_sha256(query),
        )
        pairs.append(GraphPairArtifact(query.graph, candidate, manifest))
    dummy_query = CanonicalGraph(
        nodes=(CanonicalNode("dummy-query", EntityType.PROCESS, "dummy-query"),),
        edges=(),
    )
    dummy_candidate = CanonicalGraph(
        nodes=(CanonicalNode("dummy-candidate", EntityType.FILE, "dummy-candidate"),),
        edges=(),
    )
    dummy_manifest = GraphPairManifest(
        pair_id="train-dummy",
        pair_kind="benign_derived",
        label=False,
        query_source_id="train-query",
        query_source_sha256=_sha("train-query-source"),
        candidate_source_id="train-candidate",
        candidate_source_sha256=_sha("train-candidate-source"),
        query_parent_graph_sha256=_sha("train-query-parent"),
        candidate_parent_graph_sha256=_sha("train-candidate-parent"),
        query_graph_sha256=canonical_graph_sha256(dummy_query),
        candidate_graph_sha256=canonical_graph_sha256(dummy_candidate),
        query_config_sha256=_sha("train-query-config"),
        candidate_config_sha256=_sha("train-candidate-config"),
        labeling_config_sha256=_sha("train-label-config"),
        query_artifact_sha256=None,
        review_consensus_sha256=None,
        annotation_sha256=None,
    )
    dummy_pair = GraphPairArtifact(dummy_query, dummy_candidate, dummy_manifest)
    all_pairs = [dummy_pair, *pairs]
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text(
        "".join(
            json.dumps(pair.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
            for pair in all_pairs
        ),
        encoding="utf-8",
    )
    split = PairSplitManifest(
        dataset_file_sha256=_file_sha(pairs_path),
        train_pair_sha256=(dummy_pair.pair_sha256,),
        validation_pair_sha256=(),
        test_pair_sha256=tuple(pair.pair_sha256 for pair in pairs),
    )
    split_path = tmp_path / "split.json"
    split_path.write_text(
        json.dumps(split.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    truth = GroundTruthArtifact(
        scenario_id="scenario",
        dataset_id="dataset",
        scenario_sha256=_sha("scenario-source"),
        dataset_sha256=events_sha,
        source_sha256={
            "dataset": events_sha,
            "query_graph_artifact": query.artifact_sha256,
            "scenario": _sha("scenario-source"),
        },
        all_node_ids=tuple(node.id for node in evidence.graph.nodes),
        attack_node_ids=tuple(sorted(communities[0])),
        graph_pair_labels=labels,
    )
    truth_path = tmp_path / "truth.json"
    truth_path.write_text(truth.to_json() + "\n", encoding="utf-8")
    config = PartitionConfig(seed=17)
    no_op_simplification = SimplificationConfig(
        prune_self_loops=False,
        merge_functionally_equivalent_nodes=False,
        remove_read_only_initialization=False,
        remove_isolated_nodes=False,
        compress_isomorphic_components=False,
    )
    artifact = materialize_community_pair_map(
        events_path=events_path,
        query_artifact_path=query_path,
        ground_truth_path=truth_path,
        graph_pairs_path=pairs_path,
        pair_split_path=split_path,
        partition_config=config,
        graph_build_config=GraphBuildConfig(prune_self_loops=False),
        simplification_config=no_op_simplification,
        partitioner=partitioner,
        partitioner_id="test-partitioner",
    )
    return artifact, truth, query, evidence, partition, config, events_path, query_path, truth_path


def _hunt_result(
    fixture,
    *,
    partition=None,
    query_fingerprint=None,
    provenance=None,
    perturbation_sha256=None,
):
    artifact, truth, query, evidence, original_partition, config, events_path, query_path, truth_path = fixture
    selected_partition = original_partition if partition is None else partition
    asset_sha256 = {
        "audit_events": _file_sha(events_path),
        "graph_pairs": artifact.graph_pair_file_sha256,
        "ground_truth": _file_sha(truth_path),
        "pair_split": _file_sha(events_path.parent / "split.json"),
        "matching_checkpoint": "f" * 64,
        "query_artifact": _file_sha(query_path),
    }
    if perturbation_sha256 is not None:
        asset_sha256["perturbation_artifact"] = perturbation_sha256
    manifest = HuntManifest(
        query_fingerprint=query_fingerprint or canonical_graph_fingerprint(query.graph),
        provenance_fingerprint=provenance or canonical_graph_fingerprint(evidence.graph),
        partition_config=asdict(config),
        matching_config={"threshold": 0.4},
        reasoning_config={"top_k": 7},
        embedding_config={"dimension": 32},
        simplification=dict(artifact.simplification),
        asset_sha256=asset_sha256,
    )
    rows = tuple(
        CommunityHuntResult(
            community_id=index,
            node_ids=tuple(sorted(nodes)),
            graph_fingerprint=artifact.bindings[index].community_fingerprint,
            match_probability=0.9 if index == 0 else 0.1,
            matched=index == 0,
            raw_event_ids=(f"e{index}",),
            relation_scores=((f"e{index}", 0.5),),
            entity_scores=(),
        )
        for index, nodes in enumerate(selected_partition.communities)
    )
    return HuntResult(
        manifest=manifest,
        partition=selected_partition,
        communities=rows,
        reasoning=None,
        attack_event_ids=(),
        observed_event_count=2,
    )


def test_materializer_binds_exact_graph_pairs_and_round_trips(tmp_path):
    fixture = _fixture(tmp_path)
    artifact = fixture[0]
    assert artifact.pair_id_by_community == {0: "pair-0", 1: "pair-1"}
    assert CommunityPairMapArtifact.from_json(artifact.to_json()) == artifact
    result = _hunt_result(fixture)
    assert validate_community_pair_map_for_hunt(
        artifact,
        result,
        fixture[1],
        graph_pairs_path=tmp_path / "pairs.jsonl",
        pair_split_path=tmp_path / "split.json",
    ) == {
        0: "pair-0",
        1: "pair-1",
    }


def test_materializer_supports_signed_query_dilution_but_rejects_unsigned_change(
    tmp_path,
):
    fixture = _fixture(tmp_path)
    (
        _artifact,
        truth,
        query,
        evidence,
        partition,
        config,
        events_path,
        query_path,
        truth_path,
    ) = fixture
    effective_query = induced_community_subgraph(
        evidence, partition.communities[1]
    ).graph
    perturbation_sha256 = _sha("signed-query-perturbation")

    def partitioner(graph, supplied):
        assert graph == evidence.graph
        return replace(partition, gamma=supplied.gamma, seed=supplied.seed)

    with pytest.raises(ValueError, match="signed query_perturbation"):
        materialize_community_pair_map(
            events_path=events_path,
            query_artifact_path=query_path,
            ground_truth_path=truth_path,
            graph_pairs_path=tmp_path / "pairs.jsonl",
            pair_split_path=tmp_path / "split.json",
            partition_config=config,
            effective_query_graph=effective_query,
            graph_build_config=GraphBuildConfig(prune_self_loops=False),
            simplification_config=None,
            partitioner=partitioner,
            partitioner_id="test-partitioner",
        )

    diluted = materialize_community_pair_map(
        events_path=events_path,
        query_artifact_path=query_path,
        ground_truth_path=truth_path,
        graph_pairs_path=tmp_path / "pairs.jsonl",
        pair_split_path=tmp_path / "split.json",
        partition_config=config,
        effective_query_graph=effective_query,
        graph_build_config=GraphBuildConfig(prune_self_loops=False),
        simplification_config=None,
        partitioner=partitioner,
        partitioner_id="test-partitioner",
        extra_source_sha256={"query_perturbation": perturbation_sha256},
    )
    assert diluted.reviewed_query_graph_sha256 == query.graph_sha256
    assert diluted.query_graph_sha256 == canonical_graph_sha256(effective_query)
    assert diluted.source_sha256["query_perturbation"] == perturbation_sha256
    diluted_fixture = (diluted, *fixture[1:])
    assert validate_community_pair_map_for_hunt(
        diluted,
        _hunt_result(
            diluted_fixture,
            query_fingerprint=diluted.query_fingerprint,
            perturbation_sha256=perturbation_sha256,
        ),
        truth,
        graph_pairs_path=tmp_path / "pairs.jsonl",
        pair_split_path=tmp_path / "split.json",
    ) == {0: "pair-0", 1: "pair-1"}


def test_rq6_lineage_rebuilds_simplified_parent_and_rejects_wrong_query(
    tmp_path,
):
    fixture = _fixture(tmp_path)
    artifact, truth, query, _evidence, _partition, _config, events, query_path, truth_path = (
        fixture
    )
    community_path = tmp_path / "community-map.json"
    community_path.write_text(artifact.to_json() + "\n", encoding="utf-8")
    dataset = load_graph_pair_jsonl(tmp_path / "pairs.jsonl")
    assert truth.graph_pair_labels is not None
    selected = tuple(
        pair
        for pair in dataset.pairs
        if pair.manifest.pair_id in truth.graph_pair_labels
    )
    scenario_id, dataset_id, lineage = _rq6_scenario_lineage(
        dataset=dataset,
        selected_pairs=selected,
        pair_split_path=tmp_path / "split.json",
        ground_truth_path=truth_path,
        report_path=tmp_path / "report.txt",
        query_artifact_path=query_path,
        events_path=events,
        community_pair_map_path=community_path,
    )
    assert (scenario_id, dataset_id) == (truth.scenario_id, truth.dataset_id)
    assert lineage["parent_graph"] == artifact.provenance_graph_sha256

    wrong_query = replace(query, artifact_id="wrong-query")
    wrong_query_path = tmp_path / "wrong-query.json"
    wrong_query_path.write_text(wrong_query.to_json() + "\n", encoding="utf-8")
    with pytest.raises(BaselineInferenceError, match="different query artifact"):
        _rq6_scenario_lineage(
            dataset=dataset,
            selected_pairs=selected,
            pair_split_path=tmp_path / "split.json",
            ground_truth_path=truth_path,
            report_path=tmp_path / "report.txt",
            query_artifact_path=wrong_query_path,
            events_path=events,
            community_pair_map_path=community_path,
        )


def test_rq6_lineage_rejects_pair_with_wrong_parent_graph(tmp_path):
    fixture = _fixture(tmp_path)
    artifact, truth, _query_artifact, _evidence, _partition, _config, events, query_path, truth_path = (
        fixture
    )
    original = load_graph_pair_jsonl(tmp_path / "pairs.jsonl")
    labels = truth.graph_pair_labels
    assert labels is not None
    changed_pairs = tuple(
        GraphPairArtifact(
            pair.query_graph,
            pair.candidate_graph,
            replace(
                pair.manifest,
                candidate_parent_graph_sha256=_sha("wrong-parent-graph"),
            ),
        )
        if pair.manifest.pair_id in labels
        else pair
        for pair in original.pairs
    )
    pairs_path = tmp_path / "wrong-parent-pairs.jsonl"
    pairs_path.write_text(
        "".join(
            json.dumps(pair.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
            for pair in changed_pairs
        ),
        encoding="utf-8",
    )
    changed_dataset = load_graph_pair_jsonl(pairs_path)
    changed_by_id = {pair.manifest.pair_id: pair for pair in changed_dataset.pairs}
    split = PairSplitManifest(
        dataset_file_sha256=changed_dataset.manifest.file_sha256,
        train_pair_sha256=(changed_by_id["train-dummy"].pair_sha256,),
        validation_pair_sha256=(),
        test_pair_sha256=tuple(
            changed_by_id[pair_id].pair_sha256 for pair_id in sorted(labels)
        ),
    )
    split_path = tmp_path / "wrong-parent-split.json"
    split_path.write_text(
        json.dumps(split.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    sources = dict(artifact.source_sha256)
    sources["graph_pairs"] = changed_dataset.manifest.file_sha256
    sources["pair_split"] = _file_sha(split_path)
    bindings = tuple(
        replace(binding, pair_sha256=changed_by_id[binding.pair_id].pair_sha256)
        for binding in artifact.bindings
    )
    plain_artifact = json.loads(artifact.to_json())
    changed_map = replace(
        artifact,
        source_sha256=sources,
        graph_pair_file_sha256=changed_dataset.manifest.file_sha256,
        graph_build_config=plain_artifact["graph_build_config"],
        simplification=plain_artifact["simplification"],
        partition_config=plain_artifact["partition_config"],
        bindings=bindings,
    )
    community_path = tmp_path / "wrong-parent-community-map.json"
    community_path.write_text(changed_map.to_json() + "\n", encoding="utf-8")
    selected = tuple(changed_by_id[pair_id] for pair_id in sorted(labels))
    with pytest.raises(BaselineInferenceError, match="different parent graph"):
        _rq6_scenario_lineage(
            dataset=changed_dataset,
            selected_pairs=selected,
            pair_split_path=split_path,
            ground_truth_path=truth_path,
            report_path=tmp_path / "report.txt",
            query_artifact_path=query_path,
            events_path=events,
            community_pair_map_path=community_path,
        )


def test_cli_materializes_the_real_partition_artifact(tmp_path, monkeypatch):
    fixture = _fixture(tmp_path)
    _artifact, _truth, _query, _evidence, _partition, _config, events, query, truth = fixture
    monkeypatch.setattr(
        "attackweaver.cli.partition_graph",
        lambda _graph, config: replace(_partition, gamma=config.gamma, seed=config.seed),
    )
    output = tmp_path / "cli-community-pairs.json"
    assert main(
        [
            "materialize-community-pair-map",
            "--events",
            str(events),
            "--query-artifact",
            str(query),
            "--ground-truth",
            str(truth),
            "--pairs",
            str(tmp_path / "pairs.jsonl"),
            "--seed",
            "17",
            "--split",
            str(tmp_path / "split.json"),
            "--disable-simplification",
            "--output",
            str(output),
        ]
    ) == 0
    artifact = CommunityPairMapArtifact.from_json(output.read_text(encoding="utf-8"))
    assert artifact.pair_id_by_community == {0: "pair-0", 1: "pair-1"}


def test_materializer_rejects_wrong_graph_or_ground_truth_label(tmp_path):
    fixture = _fixture(tmp_path)
    artifact, truth = fixture[:2]
    payload = artifact.to_dict()
    payload["bindings"][0]["node_ids"] = ["wrong"]
    payload["artifact_sha256"] = _sha("tampered")
    with pytest.raises(ValueError, match="artifact_sha256|node set"):
        CommunityPairMapArtifact.from_dict(payload)

    labels = dict(truth.graph_pair_labels)
    labels["pair-0"] = False
    labels["pair-1"] = True
    bad_truth = GroundTruthArtifact(
        scenario_id=truth.scenario_id,
        dataset_id=truth.dataset_id,
        scenario_sha256=truth.scenario_sha256,
        dataset_sha256=truth.dataset_sha256,
        source_sha256=truth.source_sha256,
        all_node_ids=truth.all_node_ids,
        attack_node_ids=truth.attack_node_ids,
        graph_pair_labels=labels,
    )
    with pytest.raises(ValueError, match="ground truth|labels"):
        validate_community_pair_map_for_hunt(
            artifact,
            _hunt_result(fixture),
            bad_truth,
            graph_pairs_path=tmp_path / "pairs.jsonl",
            pair_split_path=tmp_path / "split.json",
        )


def test_validator_rejects_wrong_seed_partition_and_graph(tmp_path):
    fixture = _fixture(tmp_path)
    artifact = fixture[0]
    result = _hunt_result(fixture)
    wrong_seed_manifest = replace(
        result.manifest,
        partition_config={"base_weight": 1.0, "gamma": 1.0, "seed": 18},
    )
    with pytest.raises(ValueError, match="partition configuration"):
        validate_community_pair_map_for_hunt(
            artifact,
            replace(result, manifest=wrong_seed_manifest),
            fixture[1],
            graph_pairs_path=tmp_path / "pairs.jsonl",
            pair_split_path=tmp_path / "split.json",
        )
    reversed_partition = replace(
        result.partition, communities=tuple(reversed(result.partition.communities))
    )
    with pytest.raises(ValueError, match="partition result"):
        validate_community_pair_map_for_hunt(
            artifact,
            replace(result, partition=reversed_partition),
            fixture[1],
            graph_pairs_path=tmp_path / "pairs.jsonl",
            pair_split_path=tmp_path / "split.json",
        )
    with pytest.raises(ValueError, match="provenance fingerprint"):
        validate_community_pair_map_for_hunt(
            artifact,
            _hunt_result(fixture, provenance="a" * 64),
            fixture[1],
            graph_pairs_path=tmp_path / "pairs.jsonl",
            pair_split_path=tmp_path / "split.json",
        )


def test_executor_requires_exact_producer_to_hunt_tokens():
    def flag(name, value):
        return ({"literal": name}, value)

    producer_arguments = [
        *flag("--events", {"asset": "events"}),
        *flag("--query-artifact", {"asset": "query"}),
        *flag("--ground-truth", {"asset": "truth"}),
        *flag("--pairs", {"asset": "pairs"}),
        *flag("--split", {"asset": "split"}),
        *flag("--seed", {"point": "seed"}),
        *flag("--output", {"output": "map"}),
    ]
    hunt_arguments = [
        *flag("--events", {"asset": "events"}),
        *flag("--query-artifact", {"asset": "query"}),
        *flag("--ground-truth", {"asset": "truth"}),
        *flag("--community-pair-map", {"output": "map"}),
        *flag("--graph-pairs", {"asset": "pairs"}),
        *flag("--pair-split", {"asset": "split"}),
        *flag("--seed", {"point": "seed"}),
    ]
    producer = (
        0,
        None,
        "produce-map",
        "materialize-community-pair-map",
        producer_arguments,
        ("map",),
        60,
        "source-tree",
    )
    hunt = (
        0,
        None,
        "hunt",
        "hunt",
        hunt_arguments,
        ("hunt",),
        60,
        "source-tree",
    )
    _validate_community_pair_producers((producer, hunt))
    tampered = list(producer_arguments)
    tampered[1] = {"asset": "other-events"}
    with pytest.raises(ValueError, match="differ on --events"):
        _validate_community_pair_producers(
            (replace_command_arguments(producer, tampered), hunt)
        )


def replace_command_arguments(command, arguments):
    return (*command[:4], arguments, *command[5:])
