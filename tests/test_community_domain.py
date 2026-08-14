from __future__ import annotations

from functools import partial
import hashlib
import json

from attackweaver.ablation_runtime import (
    PROCESS_ROOTED_CANDIDATE_CONFIG,
    PROCESS_ROOTED_PROTOCOL_ID,
    execute_partition_ablation,
)
from attackweaver.ablations import PartitionVariant
from attackweaver.cli import main
from attackweaver.community_domain import materialize_community_domain
from attackweaver.community_pair_map import CommunityPairMapArtifact
from attackweaver.config import PartitionConfig
from attackweaver.graph import CanonicalGraph, CanonicalNode, EntityType, GraphBuildConfig
from attackweaver.observation_domain import DOMAIN_VERSION, observation_domain_sha256
from attackweaver.pair_training import PairSplitManifest, load_graph_pair_jsonl
from attackweaver.pairs import GraphPairArtifact, GraphPairManifest
from attackweaver.partition import PartitionResult
from attackweaver.perturbations import (
    apply_ioc_dilution,
    graph_edge_identifiers,
    standard_ioc_dilution_manifests,
)
from attackweaver.pipeline import (
    IdentifiedAuditEvent,
    build_grounded_graph,
    induced_community_subgraph,
)
from attackweaver.query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_sha256,
    compute_review_consensus_sha256,
)
from attackweaver.scenario_evaluation import GroundTruthArtifact


def _digest(value: object) -> str:
    if isinstance(value, str):
        raw = value.encode("utf-8")
    else:
        raw = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _file_sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_events(path, events) -> None:
    path.write_text(
        "".join(
            json.dumps(
                {
                    "actor_id": event.actor_id,
                    "actor_type": event.actor_type,
                    "event_id": event.event_id,
                    "namespace": event.namespace,
                    "object_id": event.object_id,
                    "object_type": event.object_type,
                    "relation": event.relation,
                    "timestamp": event.timestamp,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
            for event in events
        ),
        encoding="utf-8",
    )


def _query_artifact(graph, *, audit_sha256: str) -> QueryGraphArtifact:
    report_sha256 = _digest("report")
    extracted_sha256 = _digest("extracted-query")
    consensus_sha256 = compute_review_consensus_sha256(
        approved=True,
        report_source_id="report",
        report_sha256=report_sha256,
        audit_source_id="audit",
        audit_sha256=audit_sha256,
        extracted_query_sha256=extracted_sha256,
        verified_query_sha256=canonical_graph_sha256(graph),
        attack_node_ids=tuple(node.id for node in graph.nodes),
        attack_edges=graph.triples,
    )
    reviews = tuple(
        ExpertReviewRecord(
            reviewer_id=f"reviewer-{index}",
            reviewer_role="doctoral_researcher_in_system_security",
            independent_review_sha256=_digest(f"review-{index}"),
            report_source_id="report",
            report_sha256=report_sha256,
            audit_source_id="audit",
            audit_sha256=audit_sha256,
            extracted_query_sha256=extracted_sha256,
            verified_query_sha256=canonical_graph_sha256(graph),
            attack_node_ids=tuple(node.id for node in graph.nodes),
            attack_edges=graph.triples,
            consensus_approved=True,
            consensus_sha256=consensus_sha256,
        )
        for index in range(3)
    )
    return QueryGraphArtifact(
        artifact_id="query",
        report_source_id="report",
        report_sha256=report_sha256,
        audit_source_id="audit",
        audit_sha256=audit_sha256,
        extractor_name="fixture-extractor",
        extractor_version="1",
        extractor_config_sha256=_digest("extractor-config"),
        extracted_query_sha256=extracted_sha256,
        graph=graph,
        reviews=reviews,
    )


def _write_source_training_pair(root) -> tuple:
    query_graph = CanonicalGraph(
        nodes=(CanonicalNode("train-query", EntityType.PROCESS, "train-query"),),
        edges=(),
    )
    candidate_graph = CanonicalGraph(
        nodes=(CanonicalNode("train-candidate", EntityType.FILE, "train-candidate"),),
        edges=(),
    )
    manifest = GraphPairManifest(
        pair_id="train-dummy",
        pair_kind="benign_derived",
        label=False,
        query_source_id="train-query-source",
        query_source_sha256=_digest("train-query-source"),
        candidate_source_id="train-candidate-source",
        candidate_source_sha256=_digest("train-candidate-source"),
        query_parent_graph_sha256=_digest("train-query-parent"),
        candidate_parent_graph_sha256=_digest("train-candidate-parent"),
        query_graph_sha256=canonical_graph_sha256(query_graph),
        candidate_graph_sha256=canonical_graph_sha256(candidate_graph),
        query_config_sha256=_digest("train-query-config"),
        candidate_config_sha256=_digest("train-candidate-config"),
        labeling_config_sha256=_digest("train-label-config"),
        query_artifact_sha256=None,
        review_consensus_sha256=None,
        annotation_sha256=None,
    )
    pair = GraphPairArtifact(query_graph, candidate_graph, manifest)
    pairs_path = root / "source-pairs.jsonl"
    pairs_path.write_text(
        json.dumps(pair.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    split = PairSplitManifest(
        dataset_file_sha256=_file_sha256(pairs_path),
        train_pair_sha256=(pair.pair_sha256,),
        validation_pair_sha256=(),
        test_pair_sha256=(),
    )
    split_path = root / "source-split.json"
    split_path.write_text(
        json.dumps(split.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    return pairs_path, split_path


def _write_domain_template(path) -> None:
    value = {
        "community_truth": None,
        "domain_sha256": "",
        "edge_labels": None,
        "format_version": DOMAIN_VERSION,
        "graph_labels": [],
        "llm_policy": {
            "completion_cost_per_million_usd": None,
            "pricing_asset_name": None,
            "prompt_cost_per_million_usd": None,
            "required": False,
        },
        "node_labels": [],
        "required_stages": ["matching"],
        "scenario_ids": ["scenario"],
        "source_assets": {},
        "unit_id": "rq3-process-root",
    }
    value["domain_sha256"] = observation_domain_sha256(value)
    path.write_text(
        json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def test_process_roots_with_identical_candidate_graphs_keep_distinct_identity(
    tmp_path,
) -> None:
    events = (
        IdentifiedAuditEvent(
            event_id="e0",
            actor_id="p0",
            actor_type="PROCESS",
            relation="WRITE",
            object_id="f",
            object_type="FILE",
            timestamp=1,
            namespace="scenario",
        ),
        IdentifiedAuditEvent(
            event_id="e1",
            actor_id="p1",
            actor_type="PROCESS",
            relation="READ",
            object_id="f",
            object_type="FILE",
            timestamp=2,
            namespace="scenario",
        ),
        IdentifiedAuditEvent(
            event_id="e2",
            actor_id="p2",
            actor_type="PROCESS",
            relation="WRITE",
            object_id="g",
            object_type="FILE",
            timestamp=3,
            namespace="scenario",
        ),
    )
    events_path = tmp_path / "events.jsonl"
    _write_events(events_path, events)
    evidence = build_grounded_graph(
        events, GraphBuildConfig(prune_self_loops=False)
    )
    query_nodes = frozenset({"scenario:process:p0", "scenario:file:f"})
    query_graph = induced_community_subgraph(evidence, query_nodes).graph
    query = _query_artifact(query_graph, audit_sha256=_file_sha256(events_path))
    query_path = tmp_path / "query.json"
    query_path.write_text(query.to_json() + "\n", encoding="utf-8")

    truth = GroundTruthArtifact(
        scenario_id="scenario",
        dataset_id="dataset",
        scenario_sha256=_digest("scenario-source"),
        dataset_sha256=_file_sha256(events_path),
        source_sha256={
            "dataset": _file_sha256(events_path),
            "query_graph_artifact": query.artifact_sha256,
            "scenario": _digest("scenario-source"),
        },
        all_node_ids=tuple(node.id for node in evidence.graph.nodes),
        attack_node_ids=tuple(node.id for node in query_graph.nodes),
        graph_pair_labels=None,
    )
    truth_path = tmp_path / "node-truth.json"
    truth_path.write_text(truth.to_json() + "\n", encoding="utf-8")
    source_pairs, source_split = _write_source_training_pair(tmp_path)
    domain_template = tmp_path / "domain-template.json"
    _write_domain_template(domain_template)

    output_paths = tuple(
        tmp_path / name
        for name in (
            "condition-pairs.jsonl",
            "condition-split.json",
            "condition-truth.json",
            "condition-map.json",
            "condition-domain.json",
        )
    )
    process_config_sha256 = _digest(dict(PROCESS_ROOTED_CANDIDATE_CONFIG))
    materialize_community_domain(
        events_path=events_path,
        query_artifact_path=query_path,
        node_ground_truth_path=truth_path,
        source_pairs_path=source_pairs,
        source_split_path=source_split,
        domain_template_path=domain_template,
        pairs_output_path=output_paths[0],
        split_output_path=output_paths[1],
        ground_truth_output_path=output_paths[2],
        community_pair_map_output_path=output_paths[3],
        domain_output_path=output_paths[4],
        partition_config=PartitionConfig(seed=17),
        graph_build_config=GraphBuildConfig(prune_self_loops=False),
        simplification_config=None,
        partitioner=partial(
            execute_partition_ablation,
            variant=PartitionVariant.PROCESS_LEVEL,
        ),
        partitioner_id=f"rq3:process_level:{PROCESS_ROOTED_PROTOCOL_ID}",
        extra_source_sha256={
            "rq3_process_rooted_candidate": process_config_sha256
        },
    )

    dataset = load_graph_pair_jsonl(output_paths[0])
    dynamic_pairs = tuple(
        pair for pair in dataset.pairs if pair.manifest.pair_kind == "report_derived"
    )
    assert len(dynamic_pairs) == 3
    by_root = {
        pair.manifest.pair_id.rsplit(":root:", 1)[1]: pair
        for pair in dynamic_pairs
    }
    first = by_root["scenario:process:p0"]
    second = by_root["scenario:process:p1"]
    assert first.manifest.candidate_graph_sha256 == (
        second.manifest.candidate_graph_sha256
    )
    assert first.manifest.pair_id != second.manifest.pair_id
    assert first.manifest.candidate_config_sha256 != (
        second.manifest.candidate_config_sha256
    )

    community_map = CommunityPairMapArtifact.from_json(
        output_paths[3].read_text(encoding="utf-8")
    )
    assert [binding.candidate_root_id for binding in community_map.bindings] == [
        "scenario:process:p0",
        "scenario:process:p1",
        "scenario:process:p2",
    ]
    assert len({binding.pair_id for binding in community_map.bindings}) == 3
    assert community_map.source_sha256[
        "rq3_process_rooted_candidate"
    ] == process_config_sha256


def test_camouflage_domain_accepts_independently_benign_new_nodes_and_repartitions(
    tmp_path, monkeypatch,
) -> None:
    parent_events = tuple(
        IdentifiedAuditEvent(
            event_id=f"attack-{index}",
            actor_id=f"p{index}",
            actor_type="PROCESS",
            relation="WRITE",
            object_id=f"f{index}",
            object_type="FILE",
            timestamp=index + 1,
            namespace="scenario",
        )
        for index in range(3)
    )
    benign_events = tuple(
        IdentifiedAuditEvent(
            event_id=f"benign-{index}",
            actor_id=f"p{index}",
            actor_type="PROCESS",
            relation="READ",
            object_id=f"benign-file-{index}",
            object_type="FILE",
            timestamp=100 + index,
            namespace="scenario",
        )
        for index in range(3)
    )
    parent_path = tmp_path / "parent-events.jsonl"
    benign_path = tmp_path / "benign-events.jsonl"
    result_path = tmp_path / "camouflaged-events.jsonl"
    perturbation_path = tmp_path / "camouflage.json"
    _write_events(parent_path, parent_events)
    _write_events(benign_path, benign_events)
    graph_config = GraphBuildConfig(prune_self_loops=False)
    parent_evidence = build_grounded_graph(parent_events, graph_config)
    benign_evidence = build_grounded_graph(benign_events, graph_config)

    query_nodes = frozenset({"scenario:process:p0", "scenario:file:f0"})
    query_graph = induced_community_subgraph(parent_evidence, query_nodes).graph
    query = _query_artifact(query_graph, audit_sha256=_file_sha256(parent_path))
    query_path = tmp_path / "camouflage-query.json"
    query_path.write_text(query.to_json() + "\n", encoding="utf-8")

    parent_truth = GroundTruthArtifact(
        scenario_id="scenario",
        dataset_id="dataset",
        scenario_sha256=_digest("camouflage-scenario"),
        dataset_sha256=_file_sha256(parent_path),
        source_sha256={
            "dataset": _file_sha256(parent_path),
            "query_graph_artifact": query.artifact_sha256,
            "scenario": _digest("camouflage-scenario"),
        },
        all_node_ids=tuple(node.id for node in parent_evidence.graph.nodes),
        attack_node_ids=tuple(
            node.id
            for node in parent_evidence.graph.nodes
            if node.type is EntityType.PROCESS or node.id == "scenario:file:f0"
        ),
        graph_pair_labels=None,
        edge_labels={f"attack-{index}": True for index in range(3)},
    )
    parent_truth_path = tmp_path / "parent-truth.json"
    parent_truth_path.write_text(parent_truth.to_json() + "\n", encoding="utf-8")
    benign_truth = GroundTruthArtifact(
        scenario_id="independent-benign-source",
        dataset_id="benign-dataset",
        scenario_sha256=_digest("benign-scenario"),
        dataset_sha256=_file_sha256(benign_path),
        source_sha256={
            "dataset": _file_sha256(benign_path),
            "scenario": _digest("benign-scenario"),
        },
        all_node_ids=tuple(node.id for node in benign_evidence.graph.nodes),
        attack_node_ids=(),
        graph_pair_labels=None,
        edge_labels={f"benign-{index}": False for index in range(3)},
    )
    benign_truth_path = tmp_path / "benign-truth.json"
    benign_truth_path.write_text(benign_truth.to_json() + "\n", encoding="utf-8")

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

    monkeypatch.setattr("attackweaver.cli.partition_graph", deterministic_partition)

    assert main(
        [
            "apply-benign-camouflage",
            "--provenance-events",
            str(parent_path),
            "--benign-events",
            str(benign_path),
            "--ground-truth",
            str(parent_truth_path),
            "--benign-ground-truth",
            str(benign_truth_path),
            "--percentage",
            "30",
            "--seed",
            "17",
            "--disable-simplification",
            "--events-output",
            str(result_path),
            "--output",
            str(perturbation_path),
        ]
    ) == 0
    perturbation = json.loads(perturbation_path.read_text(encoding="utf-8"))
    assert perturbation["actual_nodes_added"] == 1
    assert perturbation["parent_partition_sha256"] != perturbation[
        "result_partition_sha256"
    ]

    source_pairs, source_split = _write_source_training_pair(tmp_path)
    domain_template = tmp_path / "camouflage-domain-template.json"
    _write_domain_template(domain_template)
    outputs = tuple(
        tmp_path / name
        for name in (
            "camouflage-pairs.jsonl",
            "camouflage-split.json",
            "camouflage-truth.json",
            "camouflage-map.json",
            "camouflage-domain.json",
        )
    )
    _, _, derived_truth, community_map, _ = materialize_community_domain(
        events_path=result_path,
        query_artifact_path=query_path,
        node_ground_truth_path=parent_truth_path,
        source_pairs_path=source_pairs,
        source_split_path=source_split,
        domain_template_path=domain_template,
        pairs_output_path=outputs[0],
        split_output_path=outputs[1],
        ground_truth_output_path=outputs[2],
        community_pair_map_output_path=outputs[3],
        domain_output_path=outputs[4],
        partition_config=PartitionConfig(seed=17),
        graph_build_config=graph_config,
        simplification_config=None,
        partitioner=deterministic_partition,
        partitioner_id="test-connected-components",
        event_perturbation_path=perturbation_path,
        perturbation_parent_events_path=parent_path,
        perturbation_source_events_path=benign_path,
        benign_ground_truth_path=benign_truth_path,
    )
    selected_event_id = perturbation["selected_event_ids"][0]
    assert derived_truth.edge_labels[selected_event_id] is False
    new_node_ids = set(derived_truth.all_node_ids) - set(parent_truth.all_node_ids)
    assert len(new_node_ids) == 1
    assert new_node_ids.issubset(benign_truth.all_node_ids)
    assert community_map.binding_mode == "signed_benign_camouflage"
    selected_edges = set(perturbation["selected_edge_ids"])
    proved_in_candidates = {
        edge_id
        for binding in community_map.bindings
        for edge_id in binding.added_edge_ids
    }
    inter_community = set(
        community_map.perturbation["inter_community_edge_ids"]
    )
    assert selected_edges == proved_in_candidates | inter_community
    assert not proved_in_candidates.intersection(inter_community)


def test_ioc_30_and_50_materialize_distinct_effective_query_domains(
    tmp_path,
) -> None:
    attack_events = []
    event_index = 0
    for file_index in range(5):
        attack_events.append(
            IdentifiedAuditEvent(
                event_id=f"attack-{event_index}",
                actor_id=f"p{file_index}",
                actor_type="PROCESS",
                relation="WRITE",
                object_id=f"f{file_index}",
                object_type="FILE",
                timestamp=event_index + 1,
                namespace="scenario",
            )
        )
        event_index += 1
        attack_events.append(
            IdentifiedAuditEvent(
                event_id=f"attack-{event_index}",
                actor_id=f"p{file_index + 1}",
                actor_type="PROCESS",
                relation="READ",
                object_id=f"f{file_index}",
                object_type="FILE",
                timestamp=event_index + 1,
                namespace="scenario",
            )
        )
        event_index += 1
    negative_event = IdentifiedAuditEvent(
        event_id="negative-0",
        actor_id="benign-p",
        actor_type="PROCESS",
        relation="WRITE",
        object_id="benign-f",
        object_type="FILE",
        timestamp=100,
        namespace="scenario",
    )
    events = tuple((*attack_events, negative_event))
    events_path = tmp_path / "ioc-events.jsonl"
    _write_events(events_path, events)
    graph_config = GraphBuildConfig(prune_self_loops=False)
    evidence = build_grounded_graph(events, graph_config)
    positive_node_ids = frozenset(
        node.id
        for node in evidence.graph.nodes
        if "benign-" not in node.id
    )
    reviewed_query_graph = induced_community_subgraph(
        evidence, positive_node_ids
    ).graph
    query = _query_artifact(
        reviewed_query_graph,
        audit_sha256=_file_sha256(events_path),
    )
    query_path = tmp_path / "ioc-query.json"
    query_path.write_text(query.to_json() + "\n", encoding="utf-8")
    truth = GroundTruthArtifact(
        scenario_id="scenario",
        dataset_id="dataset",
        scenario_sha256=_digest("ioc-scenario"),
        dataset_sha256=_file_sha256(events_path),
        source_sha256={
            "dataset": _file_sha256(events_path),
            "query_graph_artifact": query.artifact_sha256,
            "scenario": _digest("ioc-scenario"),
        },
        all_node_ids=tuple(node.id for node in evidence.graph.nodes),
        attack_node_ids=tuple(node.id for node in reviewed_query_graph.nodes),
        graph_pair_labels=None,
    )
    truth_path = tmp_path / "ioc-truth.json"
    truth_path.write_text(truth.to_json() + "\n", encoding="utf-8")
    source_pairs, source_split = _write_source_training_pair(tmp_path)
    template = tmp_path / "ioc-domain-template.json"
    _write_domain_template(template)

    def connected_components(graph, config):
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

    manifests = standard_ioc_dilution_manifests(
        graph_edge_identifiers(reviewed_query_graph), seed=17
    )
    assert set(manifests[0].selected_ids) < set(manifests[1].selected_ids)
    conditions = []
    for manifest in manifests:
        result = apply_ioc_dilution(query, manifest)
        perturbation_path = tmp_path / f"ioc-{manifest.percentage}.json"
        perturbation_path.write_text(
            json.dumps(
                result.to_dict(), sort_keys=True, separators=(",", ":")
            )
            + "\n",
            encoding="utf-8",
        )
        output_root = tmp_path / f"condition-{manifest.percentage}"
        output_root.mkdir()
        outputs = tuple(
            output_root / name
            for name in (
                "pairs.jsonl",
                "split.json",
                "truth.json",
                "map.json",
                "domain.json",
            )
        )
        _, _, derived_truth, community_map, _ = materialize_community_domain(
            events_path=events_path,
            query_artifact_path=query_path,
            node_ground_truth_path=truth_path,
            source_pairs_path=source_pairs,
            source_split_path=source_split,
            domain_template_path=template,
            pairs_output_path=outputs[0],
            split_output_path=outputs[1],
            ground_truth_output_path=outputs[2],
            community_pair_map_output_path=outputs[3],
            domain_output_path=outputs[4],
            partition_config=PartitionConfig(seed=17),
            effective_query_graph=result.result_graph,
            graph_build_config=graph_config,
            simplification_config=None,
            partitioner=connected_components,
            partitioner_id="test-connected-components",
            extra_source_sha256={
                "query_perturbation": _file_sha256(perturbation_path)
            },
        )
        dynamic_pairs = tuple(
            pair
            for pair in load_graph_pair_jsonl(outputs[0]).pairs
            if pair.manifest.pair_kind == "report_derived"
        )
        assert dynamic_pairs
        assert all(
            pair.manifest.query_graph_sha256 == result.result_graph_sha256
            for pair in dynamic_pairs
        )
        assert community_map.query_graph_sha256 == result.result_graph_sha256
        assert community_map.reviewed_query_graph_sha256 == query.graph_sha256
        assert derived_truth.source_sha256["query_perturbation"] == (
            _file_sha256(perturbation_path)
        )
        conditions.append(
            (
                result,
                derived_truth.source_sha256["condition_contract"],
                {pair.manifest.pair_id for pair in dynamic_pairs},
            )
        )

    assert conditions[0][0].result_graph_sha256 != conditions[1][0].result_graph_sha256
    assert conditions[0][1] != conditions[1][1]
    assert conditions[0][2].isdisjoint(conditions[1][2])
