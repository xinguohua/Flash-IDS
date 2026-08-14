"""Condition-specific, first-party evaluation domains for community hunts.

The paper varies partition and query/event perturbation parameters.  A fixed
test-pair file cannot describe those runtime communities.  This module keeps
the reviewed node/event truth immutable, rebuilds the actual partition, and
materializes the graph-pair test domain that exists for that condition.  No
label is derived from a matcher prediction or from community position.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from .community_pair_map import (
    CommunityPairMapArtifact,
    community_candidate_config_sha256,
    community_condition_sha256,
    condition_pair_id,
    condition_query_config_sha256,
    materialize_community_pair_map,
    partition_result_sha256,
    partition_candidate_root_ids,
    reviewed_annotation_sha256,
    reviewed_labeling_config_sha256,
    write_community_pair_map,
)
from .benign_truth import load_benign_ground_truth
from .config import PartitionConfig
from .external_events import StrictJsonlEventSource
from .graph import CanonicalGraph, GraphBuildConfig
from .observation_domain import (
    DOMAIN_VERSION,
    observation_domain_sha256,
    validate_observation_domain,
)
from .pair_training import (
    PairSplitManifest,
    load_graph_pair_jsonl,
    load_pair_split_manifest,
    validate_pair_split,
)
from .pairs import GraphPairArtifact, GraphPairManifest
from .partition import PartitionResult, partition_graph
from .pipeline import (
    build_external_grounded_graph,
    simplify_grounded_graph,
)
from .query import QueryGraphArtifact, canonical_graph_sha256
from .release_ingest import (
    ReleaseIngestionManifest,
    SourceFileDigest,
    verify_canonical_event_jsonl,
)
from .scenario_evaluation import GroundTruthArtifact
from .simplification import SimplificationConfig


Partitioner = Callable[[CanonicalGraph, PartitionConfig], PartitionResult]


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    serializable = dict(value) if isinstance(value, Mapping) else value
    output.write_bytes(_canonical_bytes(serializable) + b"\n")


def _write_pairs(path: Path, rows: Sequence[GraphPairArtifact]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        for row in rows:
            handle.write(_canonical_bytes(row.to_dict()) + b"\n")


def _load_json_object(path: Path) -> Mapping[str, Any]:
    def reject_duplicates(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    value = json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicates,
    )
    if not isinstance(value, Mapping):
        raise TypeError(f"{path} must contain a JSON object")
    return value


def _load_volume_ingestion_manifest(
    path: Path,
    *,
    events_path: Path,
) -> ReleaseIngestionManifest:
    payload = _load_json_object(path)
    expected = {
        "candidate_event_count",
        "canonical_events_sha256",
        "dataset_config_sha256",
        "dataset_id",
        "entity_record_count",
        "event_count",
        "event_record_count",
        "filtered_event_count",
        "manifest_sha256",
        "namespace",
        "non_edge_event_count",
        "parser",
        "registry_sha256",
        "schema",
        "schema_version",
        "slice_sha256",
        "source_files",
        "source_record_count",
        "source_set_sha256",
    }
    if set(payload) != expected or payload.get("schema_version") != (
        ReleaseIngestionManifest.SCHEMA_VERSION
    ):
        raise ValueError("invalid RQ5 release-ingestion manifest")
    raw_sources = payload["source_files"]
    if not isinstance(raw_sources, list):
        raise TypeError("release-ingestion source_files must be an array")
    sources = []
    for row in raw_sources:
        if not isinstance(row, Mapping) or set(row) != {"bytes", "path", "sha256"}:
            raise ValueError("release-ingestion source file has an invalid schema")
        sources.append(
            SourceFileDigest(
                path=row["path"],
                bytes=row["bytes"],
                sha256=row["sha256"],
            )
        )
    manifest = ReleaseIngestionManifest(
        dataset_id=payload["dataset_id"],
        parser=payload["parser"],
        schema=payload["schema"],
        namespace=payload["namespace"],
        registry_sha256=payload["registry_sha256"],
        dataset_config_sha256=payload["dataset_config_sha256"],
        slice_sha256=payload["slice_sha256"],
        source_set_sha256=payload["source_set_sha256"],
        source_files=tuple(sources),
        source_record_count=payload["source_record_count"],
        entity_record_count=payload["entity_record_count"],
        event_record_count=payload["event_record_count"],
        non_edge_event_count=payload["non_edge_event_count"],
        candidate_event_count=payload["candidate_event_count"],
        filtered_event_count=payload["filtered_event_count"],
        event_count=payload["event_count"],
        canonical_events_sha256=payload["canonical_events_sha256"],
    )
    if payload["manifest_sha256"] != manifest.manifest_sha256:
        raise ValueError("release-ingestion manifest SHA-256 mismatch")
    verify_canonical_event_jsonl(events_path, manifest)
    return manifest


def _partition_graphs(
    *,
    events_path: Path,
    parent_events_path: Optional[Path],
    graph_config: GraphBuildConfig,
    simplification_config: Optional[SimplificationConfig],
    node_attributes: Optional[Mapping[str, Mapping[str, object]]],
    partition_config: PartitionConfig,
    partitioner: Partitioner,
) -> Tuple[
    CanonicalGraph,
    CanonicalGraph,
    PartitionResult,
    Mapping[str, object],
]:
    runtime = build_external_grounded_graph(
        StrictJsonlEventSource(Path(events_path)), graph_config
    )
    parent = runtime
    if parent_events_path is not None:
        parent = build_external_grounded_graph(
            StrictJsonlEventSource(Path(parent_events_path)), graph_config
        )
    try:
        if simplification_config is None:
            runtime_simplified = runtime
            parent_simplified = parent
            simplification_payload: Mapping[str, object] = {
                "config": None,
                "enabled": False,
                "manifest": None,
            }
        else:
            runtime_simplified, runtime_manifest = simplify_grounded_graph(
                runtime,
                simplification_config,
                node_attributes=node_attributes,
            )
            simplification_payload = {
                "config": simplification_config.to_dict(),
                "enabled": True,
                "manifest": runtime_manifest.to_dict(),
            }
            if parent is runtime:
                parent_simplified = runtime_simplified
            else:
                parent_simplified, _ = simplify_grounded_graph(
                    parent,
                    simplification_config,
                    node_attributes=node_attributes,
                )
        runtime_partition = partitioner(runtime_simplified.graph, partition_config)
        parent_partition = partitioner(parent_simplified.graph, partition_config)
        if not isinstance(runtime_partition, PartitionResult) or not isinstance(
            parent_partition, PartitionResult
        ):
            raise TypeError("partitioner returned an invalid PartitionResult")
        # Detach graph values before their external event stores are closed.
        return (
            runtime_simplified.graph,
            parent_simplified.graph,
            runtime_partition,
            simplification_payload,
        )
    finally:
        if runtime.external_store is not None:
            runtime.external_store.close()
        if parent is not runtime and parent.external_store is not None:
            parent.external_store.close()


def _derived_domain(
    *,
    template: Mapping[str, Any],
    truth: GroundTruthArtifact,
    truth_file_sha256: str,
) -> Mapping[str, object]:
    if "condition_contract" in truth.source_sha256:
        required_truth_sources = {
            "condition_contract",
            "condition_graph_pairs",
            "condition_pair_split",
            "domain_template",
            "query_artifact",
            "source_pairs",
            "source_split",
        }
        if not required_truth_sources.issubset(truth.source_sha256):
            raise ValueError(
                "condition-derived truth lacks complete domain producer lineage"
            )
    required = {
        "community_truth",
        "domain_sha256",
        "edge_labels",
        "format_version",
        "graph_labels",
        "llm_policy",
        "node_labels",
        "required_stages",
        "scenario_ids",
        "source_assets",
        "unit_id",
    }
    if set(template) != required or template.get("format_version") != DOMAIN_VERSION:
        raise ValueError("domain template has an invalid observation-domain schema")
    scenario_id = truth.scenario_id
    ground_name = f"ground_truth:{scenario_id}"
    edge_name = f"edge_ground_truth:{scenario_id}"
    community_name = f"community_ground_truth:{scenario_id}"
    source_assets: Dict[str, object] = {
        ground_name: {
            "file_sha256": truth_file_sha256,
            "kind": "ground_truth",
            "semantic_sha256": truth.artifact_sha256,
        }
    }
    graph_rows = [
        {
            "example_id": pair_id,
            "label": label,
            "scenario_id": scenario_id,
            "source_asset_name": ground_name,
        }
        for pair_id, label in sorted((truth.graph_pair_labels or {}).items())
    ]
    node_rows = [
        {
            "label": node_id in set(truth.attack_node_ids),
            "node_id": node_id,
            "scenario_id": scenario_id,
            "source_asset_name": ground_name,
        }
        for node_id in truth.all_node_ids
    ]
    edge_rows = None
    if template["edge_labels"] is not None:
        if truth.edge_labels is None:
            raise ValueError(
                "domain template requires event truth but the reviewed scenario "
                "does not provide it"
            )
        source_assets[edge_name] = {
            "file_sha256": truth_file_sha256,
            "kind": "edge_ground_truth",
            "semantic_sha256": truth.artifact_sha256,
        }
        edge_rows = [
            {
                "edge_id": edge_id,
                "label": label,
                "scenario_id": scenario_id,
                "source_asset_name": edge_name,
            }
            for edge_id, label in sorted(truth.edge_labels.items())
        ]
    community_rows = None
    if template["community_truth"] is not None:
        source_assets[community_name] = {
            "file_sha256": truth_file_sha256,
            "kind": "community_ground_truth",
            "semantic_sha256": truth.artifact_sha256,
        }
        community_rows = [
            {
                "scenario_id": scenario_id,
                "source_asset_name": community_name,
                "truth_nodes": list(truth.attack_node_ids),
            }
        ]
    raw_template_sources = template["source_assets"]
    if not isinstance(raw_template_sources, Mapping):
        raise TypeError("domain template source_assets must be an object")
    llm_policy = template["llm_policy"]
    if not isinstance(llm_policy, Mapping):
        raise TypeError("domain template llm_policy must be an object")
    pricing_name = llm_policy.get("pricing_asset_name")
    if llm_policy.get("required") is True:
        if not isinstance(pricing_name, str) or pricing_name not in raw_template_sources:
            raise ValueError("domain template lacks its pricing source")
        source_assets[pricing_name] = dict(raw_template_sources[pricing_name])
    value: Dict[str, object] = {
        "community_truth": community_rows,
        "domain_sha256": "",
        "edge_labels": edge_rows,
        "format_version": DOMAIN_VERSION,
        "graph_labels": graph_rows,
        "llm_policy": dict(llm_policy),
        "node_labels": node_rows,
        "required_stages": list(template["required_stages"]),
        "scenario_ids": [scenario_id],
        "source_assets": dict(sorted(source_assets.items())),
        "unit_id": template["unit_id"],
    }
    value["domain_sha256"] = observation_domain_sha256(value)
    return MappingProxyType(value)


def _materialize_community_domain_to_paths(
    *,
    events_path: Path,
    query_artifact_path: Path,
    node_ground_truth_path: Path,
    source_pairs_path: Path,
    source_split_path: Path,
    domain_template_path: Path,
    pairs_output_path: Path,
    split_output_path: Path,
    ground_truth_output_path: Path,
    community_pair_map_output_path: Path,
    domain_output_path: Path,
    partition_config: PartitionConfig,
    effective_query_graph: Optional[CanonicalGraph] = None,
    graph_build_config: Optional[GraphBuildConfig] = None,
    simplification_config: Optional[SimplificationConfig] = SimplificationConfig(),
    node_attributes: Optional[Mapping[str, Mapping[str, object]]] = None,
    node_attributes_path: Optional[Path] = None,
    partitioner: Partitioner = partition_graph,
    partitioner_id: str = "weighted-leiden",
    extra_source_sha256: Optional[Mapping[str, str]] = None,
    event_perturbation_path: Optional[Path] = None,
    perturbation_parent_events_path: Optional[Path] = None,
    perturbation_source_events_path: Optional[Path] = None,
    benign_ground_truth_path: Optional[Path] = None,
    volume_ingestion_manifest_path: Optional[Path] = None,
) -> Tuple[
    Tuple[GraphPairArtifact, ...],
    PairSplitManifest,
    GroundTruthArtifact,
    CommunityPairMapArtifact,
    Mapping[str, object],
]:
    """Materialize one condition's complete graph-label/evaluation closure."""

    if not isinstance(partition_config, PartitionConfig):
        raise TypeError("partition_config must be a PartitionConfig")
    query = QueryGraphArtifact.from_json(
        Path(query_artifact_path).read_text(encoding="utf-8")
    )
    effective_query = query.graph if effective_query_graph is None else effective_query_graph
    if not isinstance(effective_query, CanonicalGraph):
        raise TypeError("effective_query_graph must be a CanonicalGraph or None")
    effective_query_sha256 = canonical_graph_sha256(effective_query)
    reviewed_query_sha256 = query.graph_sha256
    query_perturbation_sha256 = (
        None
        if not extra_source_sha256
        else extra_source_sha256.get("query_perturbation")
    )
    if (
        effective_query_sha256 != reviewed_query_sha256
        and query_perturbation_sha256 is None
    ):
        raise ValueError(
            "an effective query different from the reviewed query requires a "
            "signed query_perturbation source"
        )
    node_truth = GroundTruthArtifact.from_json(
        Path(node_ground_truth_path).read_text(encoding="utf-8")
    )
    volume_manifest = None
    if volume_ingestion_manifest_path is not None:
        volume_manifest = _load_volume_ingestion_manifest(
            volume_ingestion_manifest_path,
            events_path=events_path,
        )
        if volume_manifest.dataset_id != node_truth.dataset_id:
            raise ValueError(
                "RQ5 volume ingestion belongs to a different reviewed dataset"
            )
    runtime_events_sha256 = _sha256_file(Path(events_path))
    parent_events_path = perturbation_parent_events_path
    graph_config = graph_build_config or GraphBuildConfig()
    runtime_graph, parent_graph, partition, simplification_payload = _partition_graphs(
        events_path=Path(events_path),
        parent_events_path=parent_events_path,
        graph_config=graph_config,
        simplification_config=simplification_config,
        node_attributes=node_attributes,
        partition_config=partition_config,
        partitioner=partitioner,
    )
    runtime_raw = build_external_grounded_graph(
        StrictJsonlEventSource(Path(events_path)), graph_config
    )
    try:
        raw_node_ids = tuple(node.id for node in runtime_raw.graph.nodes)
    finally:
        if runtime_raw.external_store is not None:
            runtime_raw.external_store.close()
    runtime_event_ids: Optional[Tuple[str, ...]] = None
    if volume_manifest is not None:
        if node_truth.dataset_sha256 != runtime_events_sha256:
            raise ValueError(
                "a generic volume-domain materialization requires ground truth "
                "bound to the exact volume event file"
            )
        if set(raw_node_ids) != set(node_truth.all_node_ids):
            raise ValueError(
                "volume ground truth must cover the exact runtime node domain"
            )
        derived_all_node_ids = node_truth.all_node_ids
        runtime_event_ids = tuple(
            sorted(event.event_id for event in StrictJsonlEventSource(events_path))
        )
        if len(runtime_event_ids) != volume_manifest.event_count:
            raise ValueError("RQ5 volume event IDs differ from its ingestion manifest")
    elif event_perturbation_path is None:
        if set(raw_node_ids) != set(node_truth.all_node_ids):
            raise ValueError("runtime event graph differs from reviewed all-node truth")
        derived_all_node_ids = node_truth.all_node_ids
    else:
        missing_reviewed_nodes = set(node_truth.all_node_ids) - set(raw_node_ids)
        if missing_reviewed_nodes:
            raise ValueError(
                "condition benign superset removed reviewed scenario nodes: "
                + ", ".join(sorted(missing_reviewed_nodes))
            )
        derived_all_node_ids = tuple(sorted(raw_node_ids))
    if not set(node_truth.attack_node_ids).issubset(
        node.id for node in runtime_graph.nodes
    ):
        raise ValueError("runtime simplification removed a reviewed attack node")
    review = query.reviews[0]
    if not set(review.attack_node_ids).issubset(node_truth.attack_node_ids):
        raise ValueError("reviewed query attack nodes differ from node ground truth")

    parent_graph_sha256 = canonical_graph_sha256(parent_graph)
    runtime_graph_sha256 = canonical_graph_sha256(runtime_graph)
    labeling_config_sha256 = reviewed_labeling_config_sha256(query)
    annotation_sha256 = reviewed_annotation_sha256(query)
    dynamic_pairs = []
    labels: Dict[str, bool] = {}
    condition_sources = dict(extra_source_sha256 or {})
    required_condition_sources = {
        "domain_template": _sha256_file(domain_template_path),
        "query_artifact": _sha256_file(query_artifact_path),
        "source_pairs": _sha256_file(source_pairs_path),
        "source_split": _sha256_file(source_split_path),
    }
    for name, value in required_condition_sources.items():
        if condition_sources.get(name) not in {None, value}:
            raise ValueError(f"conflicting condition source SHA-256 for {name!r}")
        condition_sources[name] = value
    if volume_ingestion_manifest_path is not None:
        volume_manifest_sha256 = _sha256_file(volume_ingestion_manifest_path)
        if condition_sources.get("volume_ingestion_manifest") not in {
            None,
            volume_manifest_sha256,
        }:
            raise ValueError("conflicting RQ5 volume-ingestion source hash")
        condition_sources["volume_ingestion_manifest"] = volume_manifest_sha256
    if node_attributes_path is not None:
        node_attributes_sha256 = _sha256_file(node_attributes_path)
        if condition_sources.get("node_attributes") not in {
            None,
            node_attributes_sha256,
        }:
            raise ValueError("conflicting node-attribute condition source hash")
        condition_sources["node_attributes"] = node_attributes_sha256
    if event_perturbation_path is not None:
        if (
            perturbation_parent_events_path is None
            or perturbation_source_events_path is None
            or benign_ground_truth_path is None
        ):
            raise ValueError(
                "event camouflage requires its signed artifact, parent/source "
                "events, and independent benign ground truth together"
            )
        condition_sources.update(
            {
                "event_perturbation": _sha256_file(event_perturbation_path),
                "benign_ground_truth": _sha256_file(benign_ground_truth_path),
                "perturbation_parent_events": _sha256_file(
                    perturbation_parent_events_path
                ),
                "perturbation_source_events": _sha256_file(
                    perturbation_source_events_path
                ),
            }
        )
    candidate_root_ids = partition_candidate_root_ids(
        graph=runtime_graph,
        partition=partition,
        partitioner_id=partitioner_id,
    )
    candidate_protocol_sha256 = condition_sources.get(
        "rq3_process_rooted_candidate"
    )
    if (
        any(root_id is not None for root_id in candidate_root_ids)
        and candidate_protocol_sha256 is None
    ):
        raise ValueError(
            "process-root candidates require the signed reviewer-facing "
            "candidate protocol config"
        )
    condition_sha256 = community_condition_sha256(
        events_sha256=runtime_events_sha256,
        reviewed_query_graph_sha256=reviewed_query_sha256,
        effective_query_graph_sha256=effective_query_sha256,
        query_artifact_sha256=query.artifact_sha256,
        graph_build_config={
            "default_direction": (
                None
                if graph_config.default_direction is None
                else graph_config.default_direction.value
            ),
            "maintenance_relations": sorted(graph_config.maintenance_relations),
            "namespace": graph_config.namespace,
            "prune_self_loops": graph_config.prune_self_loops,
            "relation_directions": {
                key: value.value
                for key, value in sorted(graph_config.relation_directions.items())
            },
        },
        simplification=simplification_payload,
        partitioner_id=partitioner_id,
        partition_config=asdict(partition_config),
        partition=partition,
        parent_provenance_graph_sha256=parent_graph_sha256,
        provenance_graph_sha256=runtime_graph_sha256,
        condition_source_sha256=condition_sources,
        node_attributes=node_attributes,
    )
    query_config_sha256 = condition_query_config_sha256(
        extractor_config_sha256=query.extractor_config_sha256,
        reviewed_query_graph_sha256=reviewed_query_sha256,
        effective_query_graph_sha256=effective_query_sha256,
        query_perturbation_sha256=query_perturbation_sha256,
    )
    attack_nodes = set(review.attack_node_ids)
    attack_edges = set(review.attack_edges)
    for community_id, node_ids in enumerate(partition.communities):
        candidate_root_id = candidate_root_ids[community_id]
        selected_nodes = frozenset(node_ids)
        candidate = CanonicalGraph(
            nodes=tuple(
                node for node in runtime_graph.nodes if node.id in selected_nodes
            ),
            edges=tuple(
                edge
                for edge in runtime_graph.edges
                if edge.head in selected_nodes and edge.tail in selected_nodes
            ),
        )
        candidate_nodes = {node.id for node in candidate.nodes}
        candidate_edges = set(candidate.triples)
        label = attack_nodes.issubset(candidate_nodes) and attack_edges.issubset(
            candidate_edges
        )
        pair_id = condition_pair_id(
            scenario_id=node_truth.scenario_id,
            condition_sha256=condition_sha256,
            community_id=community_id,
            candidate_root_id=candidate_root_id,
        )
        candidate_graph_sha256 = canonical_graph_sha256(candidate)
        manifest = GraphPairManifest(
            pair_id=pair_id,
            pair_kind="report_derived",
            label=label,
            query_source_id=query.report_source_id,
            query_source_sha256=query.report_sha256,
            candidate_source_id=query.audit_source_id,
            candidate_source_sha256=runtime_events_sha256,
            query_parent_graph_sha256=reviewed_query_sha256,
            candidate_parent_graph_sha256=runtime_graph_sha256,
            query_graph_sha256=effective_query_sha256,
            candidate_graph_sha256=candidate_graph_sha256,
            query_config_sha256=query_config_sha256,
            candidate_config_sha256=community_candidate_config_sha256(
                condition_sha256=condition_sha256,
                community_id=community_id,
                node_ids=tuple(node_ids),
                community_graph_sha256=candidate_graph_sha256,
                candidate_root_id=candidate_root_id,
                candidate_protocol_sha256=(
                    candidate_protocol_sha256
                    if candidate_root_id is not None
                    else None
                ),
            ),
            labeling_config_sha256=labeling_config_sha256,
            query_artifact_sha256=query.artifact_sha256,
            review_consensus_sha256=query.consensus_sha256,
            annotation_sha256=annotation_sha256,
        )
        pair = GraphPairArtifact(effective_query, candidate, manifest)
        dynamic_pairs.append(pair)
        labels[pair_id] = label
    if set(labels.values()) != {False, True}:
        raise ValueError(
            "condition-specific community labels must contain positive and negative "
            "examples derived from reviewed truth"
        )

    source_pairs = load_graph_pair_jsonl(source_pairs_path)
    source_split = load_pair_split_manifest(source_split_path)
    validate_pair_split(source_pairs, source_split)
    retained_hashes = set(source_split.train_pair_sha256).union(
        source_split.validation_pair_sha256
    )
    retained = tuple(
        pair for pair in source_pairs.pairs if pair.pair_sha256 in retained_hashes
    )
    if {pair.pair_sha256 for pair in retained} != retained_hashes:
        raise ValueError("source pair corpus lacks a train/validation record")
    all_pairs = tuple((*retained, *dynamic_pairs))
    if len({pair.manifest.pair_id for pair in all_pairs}) != len(all_pairs):
        raise ValueError("condition-specific graph-pair IDs collide with source pairs")
    _write_pairs(pairs_output_path, all_pairs)
    split = PairSplitManifest(
        dataset_file_sha256=_sha256_file(Path(pairs_output_path)),
        train_pair_sha256=source_split.train_pair_sha256,
        validation_pair_sha256=source_split.validation_pair_sha256,
        test_pair_sha256=tuple(pair.pair_sha256 for pair in dynamic_pairs),
    )
    _write_json(split_output_path, split.to_dict())
    validate_pair_split(load_graph_pair_jsonl(pairs_output_path), split)

    derived_sources = dict(node_truth.source_sha256)
    if node_truth.dataset_sha256 != runtime_events_sha256:
        derived_sources["parent_dataset"] = node_truth.dataset_sha256
    derived_sources["dataset"] = runtime_events_sha256
    derived_sources["node_ground_truth"] = _sha256_file(Path(node_ground_truth_path))
    derived_sources["node_ground_truth_artifact"] = node_truth.artifact_sha256
    derived_sources["condition_graph_pairs"] = _sha256_file(Path(pairs_output_path))
    derived_sources["condition_pair_split"] = _sha256_file(Path(split_output_path))
    derived_sources["condition_contract"] = condition_sha256
    for name, value in sorted(condition_sources.items()):
        if name in derived_sources and derived_sources[name] != value:
            raise ValueError(f"condition source {name!r} conflicts with reviewed truth")
        derived_sources[name] = value
    edge_labels = (
        None if node_truth.edge_labels is None else dict(node_truth.edge_labels)
    )
    if volume_manifest is not None:
        if edge_labels is not None:
            assert runtime_event_ids is not None
            if set(edge_labels) != set(runtime_event_ids):
                raise ValueError(
                    "volume event-level ground truth must explicitly cover the "
                    "complete runtime event domain"
                )
    if event_perturbation_path is not None:
        assert perturbation_source_events_path is not None
        assert benign_ground_truth_path is not None
        benign_ground_truth, benign_truth_event_ids = load_benign_ground_truth(
            benign_ground_truth_path,
            events_path=perturbation_source_events_path,
            graph_build_config=graph_config,
        )
        perturbation = _load_json_object(event_perturbation_path)
        if (
            perturbation.get("benign_ground_truth_sha256")
            != _sha256_file(benign_ground_truth_path)
            or perturbation.get("benign_ground_truth_artifact_sha256")
            != benign_ground_truth.artifact_sha256
        ):
            raise ValueError(
                "event camouflage binds a different benign-ground-truth artifact"
            )
        selected_edge_ids = perturbation.get("selected_edge_ids")
        selected_event_ids = perturbation.get("selected_event_ids")
        selected_edge_event_ids = perturbation.get("selected_edge_event_ids")
        if (
            not isinstance(selected_edge_ids, list)
            or any(not isinstance(value, str) for value in selected_edge_ids)
            or len(selected_edge_ids) != len(set(selected_edge_ids))
            or not isinstance(selected_event_ids, list)
            or any(not isinstance(value, str) for value in selected_event_ids)
            or len(selected_event_ids) != len(set(selected_event_ids))
            or not isinstance(selected_edge_event_ids, Mapping)
            or set(selected_edge_event_ids) != set(selected_edge_ids)
        ):
            raise ValueError("event camouflage lacks a canonical edge/event binding")
        flattened_event_ids = []
        for edge_id in selected_edge_ids:
            event_ids = selected_edge_event_ids[edge_id]
            if (
                not isinstance(event_ids, list)
                or not event_ids
                or any(not isinstance(value, str) for value in event_ids)
                or len(event_ids) != len(set(event_ids))
            ):
                raise ValueError(
                    "event camouflage contains an invalid selected-edge event list"
                )
            flattened_event_ids.extend(event_ids)
        if (
            len(flattened_event_ids) != len(set(flattened_event_ids))
            or sorted(flattened_event_ids) != sorted(selected_event_ids)
        ):
            raise ValueError(
                "event camouflage selected_event_ids do not exactly match its "
                "selected_edge_event_ids proof"
            )
        if any(
            benign_ground_truth.edge_labels.get(event_id) is not False
            for event_id in selected_event_ids
        ) or not set(selected_event_ids).issubset(benign_truth_event_ids):
            raise ValueError(
                "selected camouflage events lack independent benign labels"
            )
        new_node_ids = set(derived_all_node_ids) - set(node_truth.all_node_ids)
        if not new_node_ids.issubset(benign_ground_truth.all_node_ids):
            raise ValueError(
                "camouflage introduced nodes outside independent benign truth"
            )
        if edge_labels is None:
            raise ValueError("event camouflage requires reviewed event truth")
        if set(selected_event_ids).intersection(edge_labels):
            raise ValueError("camouflage event IDs overlap reviewed parent event IDs")
        edge_labels.update({event_id: False for event_id in selected_event_ids})
    derived_truth = GroundTruthArtifact(
        scenario_id=node_truth.scenario_id,
        dataset_id=node_truth.dataset_id,
        scenario_sha256=node_truth.scenario_sha256,
        dataset_sha256=runtime_events_sha256,
        source_sha256=derived_sources,
        all_node_ids=derived_all_node_ids,
        attack_node_ids=node_truth.attack_node_ids,
        graph_pair_labels=labels,
        edge_labels=edge_labels,
    )
    _write_json(ground_truth_output_path, derived_truth.to_dict())

    community_map = materialize_community_pair_map(
        events_path=events_path,
        query_artifact_path=query_artifact_path,
        ground_truth_path=ground_truth_output_path,
        graph_pairs_path=pairs_output_path,
        pair_split_path=split_output_path,
        partition_config=partition_config,
        effective_query_graph=effective_query_graph,
        graph_build_config=graph_config,
        simplification_config=simplification_config,
        node_attributes=node_attributes,
        node_attributes_path=node_attributes_path,
        partitioner=partitioner,
        partitioner_id=partitioner_id,
        extra_source_sha256=condition_sources,
        event_perturbation_path=event_perturbation_path,
        perturbation_parent_events_path=perturbation_parent_events_path,
        perturbation_source_events_path=perturbation_source_events_path,
        benign_ground_truth_path=benign_ground_truth_path,
    )
    write_community_pair_map(community_map, community_pair_map_output_path)
    domain = _derived_domain(
        template=_load_json_object(domain_template_path),
        truth=derived_truth,
        truth_file_sha256=_sha256_file(Path(ground_truth_output_path)),
    )
    _write_json(domain_output_path, domain)
    return all_pairs, split, derived_truth, community_map, domain


def materialize_community_domain(
    *,
    events_path: Path,
    query_artifact_path: Path,
    node_ground_truth_path: Path,
    source_pairs_path: Path,
    source_split_path: Path,
    domain_template_path: Path,
    pairs_output_path: Path,
    split_output_path: Path,
    ground_truth_output_path: Path,
    community_pair_map_output_path: Path,
    domain_output_path: Path,
    partition_config: PartitionConfig,
    effective_query_graph: Optional[CanonicalGraph] = None,
    graph_build_config: Optional[GraphBuildConfig] = None,
    simplification_config: Optional[SimplificationConfig] = SimplificationConfig(),
    node_attributes: Optional[Mapping[str, Mapping[str, object]]] = None,
    node_attributes_path: Optional[Path] = None,
    partitioner: Partitioner = partition_graph,
    partitioner_id: str = "weighted-leiden",
    extra_source_sha256: Optional[Mapping[str, str]] = None,
    event_perturbation_path: Optional[Path] = None,
    perturbation_parent_events_path: Optional[Path] = None,
    perturbation_source_events_path: Optional[Path] = None,
    benign_ground_truth_path: Optional[Path] = None,
    volume_ingestion_manifest_path: Optional[Path] = None,
) -> Tuple[
    Tuple[GraphPairArtifact, ...],
    PairSplitManifest,
    GroundTruthArtifact,
    CommunityPairMapArtifact,
    Mapping[str, object],
]:
    """Atomically publish all five validated outputs for one condition."""

    outputs = (
        Path(pairs_output_path),
        Path(split_output_path),
        Path(ground_truth_output_path),
        Path(community_pair_map_output_path),
        Path(domain_output_path),
    )
    resolved = tuple(path.resolve(strict=False) for path in outputs)
    if len(set(resolved)) != len(resolved):
        raise ValueError("community-domain output paths must be distinct")
    parents = {path.parent for path in resolved}
    if len(parents) != 1:
        raise ValueError("community-domain outputs must share one parent directory")
    parent = next(iter(parents))
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".community-domain-staging-", dir=str(parent)
    ) as temporary:
        stage_root = Path(temporary)
        staged = tuple(
            stage_root / f"{index:02d}-{path.name}"
            for index, path in enumerate(outputs)
        )
        result = _materialize_community_domain_to_paths(
            events_path=events_path,
            query_artifact_path=query_artifact_path,
            node_ground_truth_path=node_ground_truth_path,
            source_pairs_path=source_pairs_path,
            source_split_path=source_split_path,
            domain_template_path=domain_template_path,
            pairs_output_path=staged[0],
            split_output_path=staged[1],
            ground_truth_output_path=staged[2],
            community_pair_map_output_path=staged[3],
            domain_output_path=staged[4],
            partition_config=partition_config,
            effective_query_graph=effective_query_graph,
            graph_build_config=graph_build_config,
            simplification_config=simplification_config,
            node_attributes=node_attributes,
            node_attributes_path=node_attributes_path,
            partitioner=partitioner,
            partitioner_id=partitioner_id,
            extra_source_sha256=extra_source_sha256,
            event_perturbation_path=event_perturbation_path,
            perturbation_parent_events_path=perturbation_parent_events_path,
            perturbation_source_events_path=perturbation_source_events_path,
            benign_ground_truth_path=benign_ground_truth_path,
            volume_ingestion_manifest_path=volume_ingestion_manifest_path,
        )

        reloaded_pairs = load_graph_pair_jsonl(staged[0])
        reloaded_split = load_pair_split_manifest(staged[1])
        validate_pair_split(reloaded_pairs, reloaded_split)
        reloaded_truth = GroundTruthArtifact.from_json(
            staged[2].read_text(encoding="utf-8")
        )
        reloaded_map = CommunityPairMapArtifact.from_json(
            staged[3].read_text(encoding="utf-8")
        )
        reloaded_domain = _load_json_object(staged[4])
        raw_sources = reloaded_domain.get("source_assets")
        if not isinstance(raw_sources, Mapping):
            raise TypeError("derived observation domain lacks source_assets")
        available = {
            name: binding["file_sha256"]
            for name, binding in raw_sources.items()
            if isinstance(name, str) and isinstance(binding, Mapping)
        }
        validate_observation_domain(
            reloaded_domain,
            available_asset_sha256=available,
            expected_unit_id=str(reloaded_domain.get("unit_id")),
            expected_scenario_id=reloaded_truth.scenario_id,
        )
        expected_pairs, expected_split, expected_truth, expected_map, _ = result
        if (
            tuple(pair.pair_sha256 for pair in reloaded_pairs.pairs)
            != tuple(pair.pair_sha256 for pair in expected_pairs)
            or reloaded_split != expected_split
            or reloaded_truth != expected_truth
            or reloaded_map != expected_map
            or reloaded_map.ground_truth_sha256 != reloaded_truth.artifact_sha256
        ):
            raise RuntimeError("staged community-domain outputs failed round-trip")

        for final, source in zip(outputs, staged):
            if final.is_symlink():
                raise FileExistsError(f"refusing to overwrite symlink output: {final}")
            if final.exists():
                if not final.is_file() or final.read_bytes() != source.read_bytes():
                    raise FileExistsError(
                        f"refusing to overwrite differing community-domain output: {final}"
                    )
        published = []
        try:
            for final, source in zip(outputs, staged):
                if final.exists():
                    continue
                os.link(source, final)
                published.append(final)
        except BaseException:
            for path in reversed(published):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            raise
        return result


def merge_observation_domains(
    domains: Sequence[Mapping[str, Any]],
) -> Mapping[str, object]:
    """Merge disjoint single-scenario fragments into one canonical point domain."""

    if not domains:
        raise ValueError("at least one observation-domain fragment is required")
    validated_domains = []
    for index, domain in enumerate(domains):
        if not isinstance(domain, Mapping):
            raise TypeError(f"observation-domain fragment {index} must be an object")
        raw_sources = domain.get("source_assets")
        if not isinstance(raw_sources, Mapping):
            raise ValueError(
                f"observation-domain fragment {index} lacks source_assets"
            )
        available = {
            name: binding.get("file_sha256")
            for name, binding in raw_sources.items()
            if isinstance(name, str) and isinstance(binding, Mapping)
        }
        raw_scenarios = domain.get("scenario_ids")
        expected_scenario = (
            raw_scenarios[0]
            if isinstance(raw_scenarios, list) and len(raw_scenarios) == 1
            else None
        )
        validate_observation_domain(
            domain,
            available_asset_sha256=available,
            expected_unit_id=str(domain.get("unit_id")),
            expected_scenario_id=expected_scenario,
        )
        if expected_scenario is None:
            raise ValueError(
                "each domain fragment must contain exactly one scenario"
            )
        validated_domains.append(domain)
    first = validated_domains[0]
    invariant_fields = ("format_version", "llm_policy", "required_stages", "unit_id")
    if any(
        any(row.get(name) != first.get(name) for name in invariant_fields)
        for row in validated_domains
    ):
        raise ValueError("observation-domain fragments have incompatible policies")
    scenario_ids = []
    source_assets: Dict[str, object] = {}
    merged: Dict[str, list] = {
        "community_truth": [],
        "edge_labels": [],
        "graph_labels": [],
        "node_labels": [],
    }
    null_fields = set()
    for domain in validated_domains:
        raw_scenarios = domain.get("scenario_ids")
        if not isinstance(raw_scenarios, list) or len(raw_scenarios) != 1:
            raise ValueError("each domain fragment must contain exactly one scenario")
        scenario_id = raw_scenarios[0]
        if scenario_id in scenario_ids:
            raise ValueError("domain fragments contain a duplicate scenario")
        scenario_ids.append(scenario_id)
        raw_sources = domain.get("source_assets")
        if not isinstance(raw_sources, Mapping):
            raise TypeError("domain fragment source_assets must be an object")
        for name, binding in raw_sources.items():
            if name in source_assets and source_assets[name] != binding:
                raise ValueError("domain fragments disagree on a source asset")
            source_assets[name] = binding
        for field in merged:
            rows = domain.get(field)
            if rows is None:
                null_fields.add(field)
            elif not isinstance(rows, list):
                raise TypeError(f"domain fragment {field} must be an array or null")
            else:
                merged[field].extend(rows)
    for field in merged:
        if field in null_fields and merged[field]:
            raise ValueError(f"domain fragments disagree on whether {field} exists")
    value: Dict[str, object] = {
        "community_truth": None if "community_truth" in null_fields else merged["community_truth"],
        "domain_sha256": "",
        "edge_labels": None if "edge_labels" in null_fields else merged["edge_labels"],
        "format_version": first["format_version"],
        "graph_labels": merged["graph_labels"],
        "llm_policy": first["llm_policy"],
        "node_labels": merged["node_labels"],
        "required_stages": first["required_stages"],
        "scenario_ids": list(scenario_ids),
        "source_assets": dict(sorted(source_assets.items())),
        "unit_id": first["unit_id"],
    }
    scenario_order = {scenario_id: index for index, scenario_id in enumerate(scenario_ids)}
    for field, key in (
        ("graph_labels", "example_id"),
        ("node_labels", "node_id"),
        ("edge_labels", "edge_id"),
    ):
        rows = value[field]
        if isinstance(rows, list):
            rows.sort(
                key=lambda row: (scenario_order[row["scenario_id"]], row[key])
            )
    rows = value["community_truth"]
    if isinstance(rows, list):
        rows.sort(key=lambda row: scenario_order[row["scenario_id"]])
    value["domain_sha256"] = observation_domain_sha256(value)
    return MappingProxyType(value)


def load_observation_domain_fragment(path: Path) -> Mapping[str, object]:
    """Load one canonical, hash-valid fragment for the merge CLI."""

    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("observation-domain fragment must be a regular file")
    payload = _load_json_object(source)
    if source.read_bytes() != _canonical_bytes(payload) + b"\n":
        raise ValueError(
            "observation-domain fragment must use canonical JSON plus newline"
        )
    # merge_observation_domains performs the complete structural/source check.
    merge_observation_domains((payload,))
    return MappingProxyType(dict(payload))


__all__ = [
    "materialize_community_domain",
    "merge_observation_domains",
    "load_observation_domain_fragment",
]
