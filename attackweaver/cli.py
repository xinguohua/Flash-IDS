"""Command line interface for construction, training, hunting, and evaluation."""

from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
import tempfile
from typing import Mapping, Optional, Sequence

from .backends import DeterministicScoreBackend, OpenAICompatibleBackend
from .ablation_runtime import (
    DeterministicWord2Vec,
    PROCESS_ROOTED_PROTOCOL_ID,
    Word2VecConfig,
    execute_matching_ablation,
    execute_partition_ablation,
    graph_skipgram_corpus,
    remove_reasoning_importance_scores,
    validate_process_rooted_candidate_config,
)
from .ablations import AblationConfig, EmbeddingVariant, EvidenceCompressionVariant, PartitionVariant, ReasoningVariant
from .baseline_inference import (
    evaluate_baseline_predictions,
    predict_baseline_from_pairs,
)
from .baselines import load_baseline_config
from .baseline_training import (
    load_baseline_training_config,
    train_baseline_from_pairs,
)
from .benign_truth import load_benign_ground_truth
from .config import MatchingConfig, PartitionConfig, ReasoningConfig
from .community_pair_map import (
    CommunityPairMapArtifact,
    materialize_community_pair_map,
    write_community_pair_map,
)
from .community_domain import (
    load_observation_domain_fragment,
    materialize_community_domain,
    merge_observation_domains,
)
from .corpus import build_instruction_corpus
from .corpus_v2 import (
    materialize_raw_log_grounded_corpus_v2,
    validate_raw_log_grounded_corpus_v2,
)
from .datasets import fetch_public_dataset_source, load_public_dataset_registry
from .embedding import TransEConfig, TransEEmbedder
from .experiments import (
    FiveRunPlan,
    RunRecord,
    aggregate_five_runs,
    export_csv,
    export_json,
    export_latex,
    export_website_json,
    sha256_file,
    sha256_json,
)
from .external_events import StrictJsonlEventSource
from .experiment_runner import (
    RQ4_DATASETS,
    SubprocessExperimentEvaluator,
    run_rq3,
    run_rq4,
)
from .explainers import (
    AttackWeaverExplainer,
    AttackWeaverExplainerConfig,
    CGIBExplainer,
    CGIBExplainerConfig,
    GNNExplainer,
    GNNExplainerConfig,
    PGExplainer,
    PGExplainerConfig,
)
from .explainer_batch import run_explainer_batch, write_explanation_batch
from .graph import CausalDirection, GraphBuildConfig, build_canonical_graph
from .ground_truth import (
    build_annotation_catalog,
    load_annotation_jsonl,
    materialize_ground_truth,
    write_annotation_catalog,
)
from .hunt import AttackWeaverPipeline
from .ingest import DatasetEventSchema, ingest_audit_file
from .json_protocol import parse_strict_json_object
from .local_backend import (
    PAPER_BASE_MODEL_ID,
    PAPER_BASE_MODEL_REVISION,
    TransformersBaseBackend,
    TransformersLoraBackend,
    load_verified_adapter_manifest,
)
from .matching import AttackWeaverMatcher
from .matcher_inference import (
    predict_matcher_from_pairs,
    verify_matcher_checkpoint_seed,
    write_matcher_prediction_adapter,
    write_matcher_predictions,
)
from .lora import load_evaluation_manifest
from .lora import load_jsonl as load_lora_jsonl
from .lora import LoraTrainingConfig
from .lora import validate_paper_corpus
from .lora_training import train_lora_adapter
from .perturbations import (
    GraphPerturbationResult,
    PerturbationManifest,
    apply_benign_camouflage,
    apply_ioc_dilution,
    benign_camouflage_manifest,
    canonical_edge_identifier,
    derive_attack_neighborhood_camouflage_pool,
    graph_edge_identifiers,
    ioc_dilution_manifest,
)
from .pairs import (
    BFSSubgraphConfig,
    ReportContainmentConfig,
    VF2LabelConfig,
    build_benign_graph_pair,
    build_report_graph_pair,
)
from .paper_suite import PAPER_SUITE_POINT_COUNT, build_paper_suite_plan
from .paper_suite_runner import (
    CANONICAL_EVALUATOR_ID,
    SubprocessPaperSuiteEvaluator,
    canonical_paper_suite_evaluator_sha256,
    load_verified_paper_suite_plan,
    run_paper_suite,
    validate_canonical_paper_suite_evaluator_command,
)
from .paper_point_artifacts import write_baseline_prediction_adapter
from .paper_point_executor import _request_from_stdin, execute_request
from .paper_point_recipe_factory import (
    describe_asset_requirements,
    materialize_recipe_bundle,
    seal_asset_catalog,
)
from .paper_point_routing import write_first_party_routing
from .paper_seed_training import train_paper_seed_bundle
from .pair_training import (
    build_chronological_pair_split,
    build_pair_split_manifest,
    load_graph_pair_jsonl,
    load_pair_split_manifest,
    tensorize_graph_pair,
    train_matching_from_pairs,
)
from .partition import partition_graph
from .pipeline import (
    GroundedCanonicalGraph,
    IdentifiedAuditEvent,
    TensorizedGraph,
    build_grounded_graph,
    simplify_grounded_graph,
)
from .query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_dict,
    canonical_graph_from_dict,
    canonical_graph_sha256,
)
from .query_bundle import verify_query_review_bundle
from .raw_evidence_producer import verify_producer_provenance, write_raw_evidence
from .release_readiness import validate_release_readiness
from .report_extractor import (
    DeterministicReportExtractor,
    ExtractionArtifact,
    ReportExtractionConfig,
)
from .release_ingest import (
    PAPER_DATASET_IDS,
    DatasetSlice,
    ingest_dataset_release,
    ingest_dataset_release_to_files,
    load_dataset_release_registry,
)
from .reproduction_workflow import (
    ReproductionWorkflowRunner,
    bind_workflow_file,
    load_workflow_spec,
)
from .reasoning import AnchorEntity, GroundedReasoner, ObservedTriple
from .resource_monitor import ResourcePolicy, ResourceSnapshot, StageResourceBook
from .scenario_evaluation import (
    GroundTruthArtifact,
    MeasuredRunRecord,
    PredictionArtifact,
    evaluate_scenario,
    load_scenario_jsonl_bound,
    prediction_from_hunt,
)
from .scenario_registry import (
    CandidateDomainArtifact,
    build_evaluation_plan,
    build_reviewed_candidate_domain,
    load_scenario_registry,
    materialize_reviewed_subscenario_ground_truth,
)
from .simplification import SimplificationConfig
from .training import load_matcher_checkpoint
from .training_protocol import (
    load_runtime_protocol_jsonl,
    materialize_runtime_protocol,
)
from .usage_tracing import aggregate_usage_trace_records


def _load_triples(path: Path) -> tuple[ObservedTriple, ...]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                if "score" in payload and "relation_importance_score" not in payload:
                    payload["relation_importance_score"] = payload.pop("score")
                rows.append(ObservedTriple(**payload))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid triple at line {line_number}: {exc}") from exc
    return tuple(rows)


def _result_payload(result, observed) -> dict[str, object]:
    return {
        "termination": result.termination,
        "rounds": result.rounds,
        "coverage": asdict(result.coverage),
        "backend_rejections": list(result.backend_rejections),
        "paths": [
            {
                "anchor_id": path.anchor_id,
                "edge_ids": list(path.edge_ids),
                "observed_triples": [asdict(observed[edge_id]) for edge_id in path.edge_ids],
            }
            for path in result.paths
        ],
    }


def _read_json_object(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain one JSON object")
    return payload


def _read_stable_strict_json_object(
    path: Path,
    *,
    name: str,
    expected_sha256: Optional[str] = None,
) -> tuple[dict[str, object], str]:
    """Read one immutable, duplicate-free JSON object and bind its file bytes."""

    source = path.expanduser()
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"{name} must be a regular file")
    source = source.resolve()
    before = source.stat()
    content = source.read_bytes()
    after = source.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError(f"{name} changed while it was read")
    digest = hashlib.sha256(content).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"{name} SHA-256 differs from producer provenance")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"{name} must be UTF-8") from error
    try:
        payload = parse_strict_json_object(text)
    except ValueError as error:
        raise ValueError(f"invalid strict JSON in {name}: {error}") from error
    return dict(payload), digest


def _write_or_print(payload: object, output: Optional[Path]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if output is None:
        print(text, end="")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


def _write_canonical_json_atomic(payload: object, output: Optional[Path]) -> None:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8") + b"\n"
    if output is None:
        print(encoded.decode("utf-8"), end="")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=str(output.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _load_events(path: Path) -> tuple[IdentifiedAuditEvent, ...]:
    rows = []
    seen = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError("event row must be a JSON object")
                event = IdentifiedAuditEvent(**payload)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid event at line {line_number}: {exc}") from exc
            if event.event_id in seen:
                raise ValueError(f"duplicate event_id at line {line_number}: {event.event_id}")
            seen.add(event.event_id)
            rows.append(event)
    if not rows:
        raise ValueError("audit-event JSONL must contain at least one event")
    return tuple(rows)


def _load_canonical_graph(path: Path):
    return canonical_graph_from_dict(_read_json_object(path))


def _load_query_perturbation(
    path: Path, parent: QueryGraphArtifact
):
    result = GraphPerturbationResult.from_dict(_read_json_object(path))
    if result.manifest.kind != "ioc_dilution":
        raise ValueError("query perturbation must be an IOC-dilution artifact")
    if result.parent_artifact_sha256 != parent.artifact_sha256:
        raise ValueError("query perturbation parent artifact differs from reviewed query")
    if result.parent_graph_sha256 != canonical_graph_sha256(parent.graph):
        raise ValueError("query perturbation parent graph differs from reviewed query")
    return result.result_graph


_EVENT_PERTURBATION_VERSION = "attackweaver.event-perturbation.v3"


def _partition_membership_sha256(result) -> str:
    return sha256_json(
        [sorted(community) for community in result.communities]
    )


def _event_dict(event: IdentifiedAuditEvent) -> Mapping[str, object]:
    return {
        "actor_id": event.actor_id,
        "actor_type": event.actor_type,
        "event_id": event.event_id,
        "namespace": event.namespace,
        "object_id": event.object_id,
        "object_type": event.object_type,
        "relation": event.relation,
        "timestamp": event.timestamp,
    }


def _write_event_jsonl_atomic(
    events: Sequence[IdentifiedAuditEvent], output: Path
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=str(output.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            for event in events:
                handle.write(
                    json.dumps(
                        _event_dict(event),
                        ensure_ascii=False,
                        allow_nan=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                    + b"\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _reviewed_attack_edge_ids(
    evidence: GroundedCanonicalGraph,
    ground_truth: GroundTruthArtifact,
) -> tuple[str, ...]:
    """Map reviewed positive event IDs to their exact canonical parent edges."""

    if ground_truth.edge_labels is None:
        raise ValueError(
            "paper camouflage requires reviewed event-level ground-truth labels"
        )
    positive_event_ids = {
        event_id
        for event_id, label in ground_truth.edge_labels.items()
        if label
    }
    if not positive_event_ids:
        raise ValueError("paper camouflage requires positive reviewed attack events")
    event_to_edge: dict[str, str] = {}
    for edge, event_ids in zip(evidence.graph.edges, evidence.edge_event_ids):
        edge_id = canonical_edge_identifier(edge)
        for event_id in event_ids:
            if event_id in event_to_edge:
                raise ValueError("one parent event maps to multiple canonical edges")
            event_to_edge[event_id] = edge_id
    unknown = sorted(positive_event_ids - set(event_to_edge))
    if unknown:
        raise ValueError(
            "reviewed positive attack events are absent from provenance events: "
            + ", ".join(unknown)
        )
    result = tuple(sorted({event_to_edge[event_id] for event_id in positive_event_ids}))
    if not result:
        raise ValueError("reviewed positive attack events produced no canonical edge")
    return result


def _load_event_perturbation(
    path: Path,
    events_path: Path,
    parent_events_path: Path,
    source_events_path: Path,
    benign_ground_truth_path: Path,
    ground_truth: GroundTruthArtifact,
    node_attributes_path: Optional[Path] = None,
) -> Mapping[str, object]:
    payload = _read_json_object(path)
    expected = {
        "application_sha256",
        "actual_edges_added",
        "actual_edges_removed",
        "actual_nodes_added",
        "actual_nodes_removed",
        "attack_node_ids",
        "benign_events_sha256",
        "benign_ground_truth_artifact_sha256",
        "benign_ground_truth_sha256",
        "candidate_edge_ids",
        "eligible_edge_ids",
        "format_version",
        "graph_build_config",
        "ground_truth_sha256",
        "manifest",
        "node_attributes_sha256",
        "parent_event_count",
        "parent_graph_sha256",
        "parent_partition_sha256",
        "parent_runtime_graph_sha256",
        "partition_config",
        "provenance_events_sha256",
        "reference_attack_edge_ids",
        "result_event_count",
        "result_events_sha256",
        "result_graph_sha256",
        "result_partition_sha256",
        "result_runtime_graph_sha256",
        "selected_edge_event_ids",
        "selected_edge_ids",
        "selected_event_ids",
        "source_event_count",
        "source_graph_sha256",
        "simplification",
    }
    if set(payload) != expected or payload.get("format_version") != _EVENT_PERTURBATION_VERSION:
        raise ValueError("invalid event-perturbation artifact")
    supplied = payload["application_sha256"]
    unsigned = dict(payload)
    unsigned.pop("application_sha256")
    if supplied != sha256_json(unsigned):
        raise ValueError("event perturbation application_sha256 mismatch")
    manifest_payload = payload["manifest"]
    if not isinstance(manifest_payload, Mapping):
        raise TypeError("event perturbation manifest must be an object")
    manifest = PerturbationManifest.from_dict(manifest_payload)
    if manifest.kind != "benign_camouflage":
        raise ValueError("event perturbation must be benign camouflage")
    if not isinstance(ground_truth, GroundTruthArtifact):
        raise TypeError("event perturbation requires typed ground truth")
    accepted_ground_truth_sha256 = {ground_truth.artifact_sha256}
    reviewed_ground_truth_sha256 = ground_truth.source_sha256.get(
        "node_ground_truth_artifact"
    )
    if reviewed_ground_truth_sha256 is not None:
        accepted_ground_truth_sha256.add(reviewed_ground_truth_sha256)
    if payload["ground_truth_sha256"] not in accepted_ground_truth_sha256:
        raise ValueError("event perturbation ground truth binding mismatch")
    selected_edges = payload["selected_edge_ids"]
    selected_events = payload["selected_event_ids"]
    edge_event_ids = payload["selected_edge_event_ids"]
    eligible_edges = payload["eligible_edge_ids"]
    candidate_edges = payload["candidate_edge_ids"]
    attack_nodes = payload["attack_node_ids"]
    reference_edges = payload["reference_attack_edge_ids"]
    if (
        not isinstance(selected_edges, list)
        or tuple(selected_edges) != manifest.selected_ids
        or not isinstance(eligible_edges, list)
        or len(eligible_edges) != len(set(eligible_edges))
        or not isinstance(candidate_edges, list)
        or len(candidate_edges) != len(set(candidate_edges))
        or not isinstance(attack_nodes, list)
        or len(attack_nodes) != len(set(attack_nodes))
        or not isinstance(reference_edges, list)
        or len(reference_edges) != len(set(reference_edges))
        or not isinstance(selected_events, list)
        or not isinstance(edge_event_ids, Mapping)
        or set(edge_event_ids) != set(selected_edges)
    ):
        raise ValueError("event perturbation edge/event selection is inconsistent")
    if attack_nodes != sorted(ground_truth.attack_node_ids):
        raise ValueError("event perturbation attack-node binding mismatch")

    parent_events = _load_events(parent_events_path)
    source_events = _load_events(source_events_path)
    events = _load_events(events_path)
    if payload["provenance_events_sha256"] != sha256_file(parent_events_path):
        raise ValueError("event perturbation parent file SHA-256 mismatch")
    if payload["benign_events_sha256"] != sha256_file(source_events_path):
        raise ValueError("event perturbation source file SHA-256 mismatch")
    expected_node_attributes_sha256 = (
        None
        if node_attributes_path is None
        else sha256_file(node_attributes_path)
    )
    if payload["node_attributes_sha256"] != expected_node_attributes_sha256:
        raise ValueError("event perturbation node-attribute binding mismatch")
    node_attributes = None
    if node_attributes_path is not None:
        raw_attributes = _read_json_object(node_attributes_path)
        if not all(isinstance(value, Mapping) for value in raw_attributes.values()):
            raise ValueError("node-attributes JSON values must be objects")
        node_attributes = raw_attributes
    raw_graph_config = payload["graph_build_config"]
    if not isinstance(raw_graph_config, Mapping) or set(raw_graph_config) != {
        "default_direction",
        "maintenance_relations",
        "namespace",
        "prune_self_loops",
        "relation_directions",
    }:
        raise ValueError("event perturbation graph_build_config is invalid")
    graph_config = GraphBuildConfig(
        namespace=raw_graph_config["namespace"],
        prune_self_loops=raw_graph_config["prune_self_loops"],
        maintenance_relations=frozenset(raw_graph_config["maintenance_relations"]),
        relation_directions=raw_graph_config["relation_directions"],
        default_direction=raw_graph_config["default_direction"],
    )
    benign_ground_truth, benign_truth_event_ids = load_benign_ground_truth(
        benign_ground_truth_path,
        events_path=source_events_path,
        graph_build_config=graph_config,
    )
    if (
        payload["benign_ground_truth_sha256"]
        != sha256_file(benign_ground_truth_path)
        or payload["benign_ground_truth_artifact_sha256"]
        != benign_ground_truth.artifact_sha256
    ):
        raise ValueError("event perturbation benign-ground-truth binding mismatch")
    parent_evidence = build_grounded_graph(parent_events, graph_config)
    source_evidence = build_grounded_graph(source_events, graph_config)
    result_evidence = build_grounded_graph(events, graph_config)
    raw_partition_config = payload["partition_config"]
    if not isinstance(raw_partition_config, Mapping) or set(raw_partition_config) != {
        "base_weight",
        "gamma",
        "seed",
    }:
        raise ValueError("event perturbation partition_config is invalid")
    partition_config = PartitionConfig(**raw_partition_config)
    if partition_config.seed != manifest.seed:
        raise ValueError("event perturbation partition seed differs from selection seed")
    raw_simplification = payload["simplification"]
    if not isinstance(raw_simplification, Mapping) or set(raw_simplification) != {
        "config",
        "enabled",
    }:
        raise ValueError("event perturbation simplification proof is invalid")
    if raw_simplification["enabled"] is False:
        if raw_simplification["config"] is not None:
            raise ValueError("disabled event simplification must have null config")
        parent_partition_evidence = parent_evidence
        result_partition_evidence = result_evidence
    elif raw_simplification["enabled"] is True:
        if not isinstance(raw_simplification["config"], Mapping):
            raise ValueError("enabled event simplification requires a config")
        simplification_config = SimplificationConfig(
            **raw_simplification["config"]
        )
        parent_partition_evidence, _ = simplify_grounded_graph(
            parent_evidence,
            simplification_config,
            node_attributes=node_attributes,
        )
        result_partition_evidence, _ = simplify_grounded_graph(
            result_evidence,
            simplification_config,
            node_attributes=node_attributes,
        )
    else:
        raise ValueError("event perturbation simplification enabled must be boolean")
    parent_partition = partition_graph(
        parent_partition_evidence.graph,
        partition_config,
    )
    parent_community_by_node = {
        node_id: community_id
        for community_id, nodes in enumerate(parent_partition.communities)
        for node_id in nodes
    }
    expected_reference = _reviewed_attack_edge_ids(parent_evidence, ground_truth)
    if reference_edges != list(expected_reference):
        raise ValueError("event perturbation reviewed attack-edge binding mismatch")
    expected_candidates, expected_cohort = derive_attack_neighborhood_camouflage_pool(
        parent_evidence.graph,
        source_evidence.graph,
        attack_node_ids=ground_truth.attack_node_ids,
        reference_attack_edge_ids=expected_reference,
        seed=manifest.seed,
        community_by_node=parent_community_by_node,
    )
    if candidate_edges != list(expected_candidates):
        raise ValueError("event perturbation benign candidate population mismatch")
    if eligible_edges != list(expected_cohort):
        raise ValueError("event perturbation reference-sized cohort mismatch")
    expected_manifest = benign_camouflage_manifest(
        expected_cohort,
        percentage=manifest.percentage,
        seed=manifest.seed,
    )
    if manifest.to_dict() != expected_manifest.to_dict():
        raise ValueError("event perturbation selection manifest is not reproducible")
    reapplied = apply_benign_camouflage(
        parent_evidence.graph,
        source_evidence.graph,
        manifest,
        eligible_edge_ids=eligible_edges,
        attack_node_ids=ground_truth.attack_node_ids,
        reference_attack_edge_ids=expected_reference,
    )
    if canonical_graph_sha256(result_evidence.graph) != reapplied.result_graph_sha256:
        raise ValueError("event perturbation hunt input is not the reapplied graph")
    if canonical_graph_dict(result_evidence.graph) != canonical_graph_dict(
        reapplied.result_graph
    ):
        raise ValueError("event perturbation hunt graph differs from the signed result")
    if (
        payload["parent_runtime_graph_sha256"]
        != canonical_graph_sha256(parent_partition_evidence.graph)
        or payload["result_runtime_graph_sha256"]
        != canonical_graph_sha256(result_partition_evidence.graph)
    ):
        raise ValueError("event perturbation runtime graph proof mismatch")
    result_partition = partition_graph(
        result_partition_evidence.graph,
        partition_config,
    )
    if (
        payload["parent_partition_sha256"]
        != _partition_membership_sha256(parent_partition)
        or payload["result_partition_sha256"]
        != _partition_membership_sha256(result_partition)
    ):
        raise ValueError("event perturbation partition proof mismatch")
    source_by_edge = {
        canonical_edge_identifier(edge): event_ids
        for edge, event_ids in zip(
            source_evidence.graph.edges, source_evidence.edge_event_ids
        )
    }
    expected_edge_events = {
        edge_id: list(source_by_edge[edge_id]) for edge_id in manifest.selected_ids
    }
    expected_selected_events = sorted(
        event_id for values in expected_edge_events.values() for event_id in values
    )
    if dict(edge_event_ids) != expected_edge_events or selected_events != expected_selected_events:
        raise ValueError("event perturbation event IDs do not map to selected benign edges")
    if any(
        benign_ground_truth.edge_labels.get(event_id) is not False
        for event_id in expected_selected_events
    ) or not set(expected_selected_events).issubset(benign_truth_event_ids):
        raise ValueError(
            "event perturbation selected events lack independent benign labels"
        )
    if reviewed_ground_truth_sha256 is not None and (
        ground_truth.edge_labels is None
        or any(
            ground_truth.edge_labels.get(event_id) is not False
            for event_id in expected_selected_events
        )
    ):
        raise ValueError(
            "derived ground truth must label every signed camouflage event benign"
        )
    result_ids = {event.event_id for event in events}
    expected_result_ids = {event.event_id for event in parent_events}.union(
        expected_selected_events
    )
    if result_ids != expected_result_ids:
        raise ValueError("event perturbation result membership mismatch")
    if payload["result_events_sha256"] != sha256_file(events_path):
        raise ValueError("event perturbation result file SHA-256 mismatch")
    if payload["result_event_count"] != len(events):
        raise ValueError("event perturbation result event count mismatch")
    expected_scalars = {
        "actual_edges_added": reapplied.actual_edges_added,
        "actual_edges_removed": reapplied.actual_edges_removed,
        "actual_nodes_added": reapplied.actual_nodes_added,
        "actual_nodes_removed": reapplied.actual_nodes_removed,
        "parent_event_count": len(parent_events),
        "parent_graph_sha256": reapplied.parent_graph_sha256,
        "result_graph_sha256": reapplied.result_graph_sha256,
        "source_event_count": len(source_events),
        "source_graph_sha256": reapplied.source_graph_sha256,
    }
    if any(payload[name] != value for name, value in expected_scalars.items()):
        raise ValueError("event perturbation graph/count provenance mismatch")
    return payload


def _run_fetch_public_data(args: argparse.Namespace) -> int:
    registry = load_public_dataset_registry(args.registry)
    checkout, manifest_path, manifest = fetch_public_dataset_source(
        registry,
        args.source,
        args.output_root,
    )
    payload = {
        "source": args.source,
        "checkout": str(checkout),
        "manifest": str(manifest_path),
        "snapshot_sha256": manifest["snapshot_sha256"],
        "file_count": manifest["file_count"],
        "total_bytes": manifest["total_bytes"],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _write_jsonl_record(
    payload: Mapping[str, object], output: Optional[Path], *, append: bool
) -> None:
    text = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n"
    if output is None:
        print(text, end="")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with output.open(mode, encoding="utf-8") as handle:
        handle.write(text)


def _report_text(args: argparse.Namespace) -> tuple[str, Optional[Path]]:
    if (args.report is None) == (args.report_file is None):
        raise ValueError("supply exactly one of --report or --report-file")
    if args.report_file is not None:
        return args.report_file.read_text(encoding="utf-8"), args.report_file
    return str(args.report), None


def _run_reason(args: argparse.Namespace) -> int:
    triples = _load_triples(args.triples)
    backend = DeterministicScoreBackend(args.required_relation)
    reasoner = GroundedReasoner(triples, backend=backend)
    anchors = tuple(AnchorEntity(anchor_id) for anchor_id in args.anchor)
    result = reasoner.reason(args.report, anchors)
    print(json.dumps(_result_payload(result, reasoner.observed), indent=2, sort_keys=True))
    return 0


def _run_demo(_: argparse.Namespace) -> int:
    triples = (
        ObservedTriple("e1", "browser", "WRITE", "payload", 1.0, 0.96),
        ObservedTriple("e2", "payload", "EXEC", "shell", 2.0, 0.93),
        ObservedTriple("e3", "shell", "CONNECT", "c2", 3.0, 0.91),
        ObservedTriple("e4", "shell", "READ", "user-cache", 4.0, 0.08),
    )
    backend = DeterministicScoreBackend(("WRITE", "EXEC", "CONNECT"))
    reasoner = GroundedReasoner(triples, backend=backend)
    result = reasoner.reason(
        "A downloaded payload executes a shell and connects to command and control.",
        (AnchorEntity("browser", 1.0),),
    )
    print(json.dumps(_result_payload(result, reasoner.observed), indent=2, sort_keys=True))
    return 0


def _run_validate_corpus(args: argparse.Namespace) -> int:
    samples = load_lora_jsonl(args.corpus)
    evaluation_manifest = (
        load_evaluation_manifest(args.evaluation_manifest)
        if args.evaluation_manifest is not None
        else None
    )
    manifest = validate_paper_corpus(
        samples,
        require_paper_counts=not args.allow_nonpaper_counts,
        evaluation_manifest=evaluation_manifest,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def _run_train_lora(args: argparse.Namespace) -> int:
    config_payload = _read_json_object(args.config)
    try:
        config = LoraTrainingConfig(**config_payload)
    except TypeError as exc:
        raise ValueError(f"invalid LoRA configuration: {exc}") from exc
    if args.seed is not None:
        config = replace(config, seed=args.seed)
    samples = load_lora_jsonl(args.corpus)
    runtime_protocol_examples = load_runtime_protocol_jsonl(
        args.runtime_protocol,
        corpus_provenance_path=args.corpus_provenance,
        samples=samples,
    )
    evaluation_manifest = (
        load_evaluation_manifest(args.evaluation_manifest)
        if args.evaluation_manifest is not None
        else None
    )
    manifest = train_lora_adapter(
        config,
        samples,
        args.output_dir,
        runtime_protocol_examples=runtime_protocol_examples,
        evaluation_manifest=evaluation_manifest,
        require_paper_counts=not args.allow_nonpaper_counts,
        resume_from_checkpoint=args.resume_from_checkpoint,
        require_cuda=args.device == "cuda",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_train_paper_seed_bundle(args: argparse.Namespace) -> int:
    manifest = train_paper_seed_bundle(
        graphs=args.graph,
        query_bundle_manifest=args.query_bundle_manifest,
        query_bundle_verification=args.query_bundle_verification,
        query_artifact_root=args.query_artifact_root,
        repository_root=args.repository_root,
        pairs=args.pairs,
        split=args.split,
        transe_config=args.transe_config,
        baseline_configs=args.baseline_config,
        baseline_training_config=args.baseline_training_config,
        report_embeddings=args.report_embeddings,
        corpus=args.corpus,
        runtime_protocol=args.runtime_protocol,
        corpus_provenance=args.corpus_provenance,
        lora_config=args.lora_config,
        evaluation_manifest=args.evaluation_manifest,
        output_root=args.output_root,
        device=args.device,
    )
    _print_canonical_object(manifest)
    return 0


def _run_materialize_runtime_protocol(args: argparse.Namespace) -> int:
    manifest = materialize_runtime_protocol(
        args.corpus,
        args.corpus_provenance,
        args.review_annotations,
        args.output,
        reasoning_config_path=args.reasoning_config,
        runtime_observations_path=args.runtime_observations,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_build_corpus(args: argparse.Namespace) -> int:
    evaluation_manifest = (
        load_evaluation_manifest(args.evaluation_manifest)
        if args.evaluation_manifest is not None
        else None
    )
    result = build_instruction_corpus(
        args.source_dir,
        args.output_dir,
        seed=args.seed,
        evaluation_manifest=evaluation_manifest,
    )
    print(json.dumps(result.manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_materialize_corpus_v2(args: argparse.Namespace) -> int:
    result = materialize_raw_log_grounded_corpus_v2(
        args.build_spec,
        args.evaluation_manifest,
        args.output_dir,
        require_paper_counts=not args.allow_nonpaper_counts,
    )
    print(json.dumps(result.manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_validate_corpus_v2(args: argparse.Namespace) -> int:
    result = validate_raw_log_grounded_corpus_v2(
        args.corpus,
        args.provenance,
        args.manifest,
        args.manifest_sha256,
        args.evaluation_manifest,
        require_paper_counts=not args.allow_nonpaper_counts,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_ingest(args: argparse.Namespace) -> int:
    overrides = (
        {} if args.schema is None else _read_json_object(args.schema)
    )
    try:
        schema = DatasetEventSchema.preset(args.preset, **overrides)
    except TypeError as exc:
        raise ValueError(f"invalid dataset adapter configuration: {exc}") from exc
    artifact = ingest_audit_file(args.input, schema, args.source_format)
    rows = []
    for row in artifact.events:
        event = row.event
        rows.append(
            {
                "event_id": row.event_id,
                "actor_id": event.actor_id,
                "actor_type": event.actor_type.value,
                "object_id": event.object_id,
                "object_type": event.object_type.value,
                "relation": event.relation,
                "timestamp": event.timestamp,
                "namespace": event.namespace,
            }
        )
    output_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
        for row in rows
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output_text, encoding="utf-8")
    manifest_path = args.manifest or args.output.with_suffix(
        args.output.suffix + ".manifest.json"
    )
    _write_or_print(artifact.manifest.to_dict(), manifest_path)
    print(
        json.dumps(
            {
                "events": len(rows),
                "events_path": str(args.output),
                "events_sha256": sha256_file(args.output),
                "manifest_path": str(manifest_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _load_release_slice(path: Optional[Path]) -> DatasetSlice:
    if path is None:
        return DatasetSlice()
    payload = _read_json_object(path)
    supported = {"start", "end", "include", "exclude"}
    unexpected = set(payload).difference(supported)
    if unexpected:
        raise ValueError(
            f"release slice has unsupported fields: {sorted(unexpected)}"
        )
    return DatasetSlice(
        start=payload.get("start"),
        end=payload.get("end"),
        include=payload.get("include", {}),
        exclude=payload.get("exclude", {}),
    )


def _run_ingest_release(args: argparse.Namespace) -> int:
    registry = load_dataset_release_registry(args.registry)
    selected_slice = _load_release_slice(args.slice_path)
    manifest_path = args.manifest or args.output.with_suffix(
        args.output.suffix + ".manifest.json"
    )
    manifest = ingest_dataset_release_to_files(
        registry,
        args.dataset_id,
        args.source_files,
        args.output,
        manifest_path,
        dataset_slice=selected_slice,
        source_root=args.source_root,
    )
    print(
        json.dumps(
            {
                "dataset_id": manifest.dataset_id,
                "parser": manifest.parser,
                "schema": manifest.schema,
                "namespace": manifest.namespace,
                "source_record_count": manifest.source_record_count,
                "candidate_event_count": manifest.candidate_event_count,
                "filtered_event_count": manifest.filtered_event_count,
                "non_edge_event_count": manifest.non_edge_event_count,
                "event_count": manifest.event_count,
                "events_path": str(args.output),
                "canonical_events_sha256": manifest.canonical_events_sha256,
                "manifest_path": str(manifest_path),
                "manifest_sha256": manifest.manifest_sha256,
                "source_set_sha256": manifest.source_set_sha256,
                "dataset_config_sha256": manifest.dataset_config_sha256,
                "slice_sha256": manifest.slice_sha256,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _run_build_graph(args: argparse.Namespace) -> int:
    events = _load_events(args.events)
    default_direction = (
        None
        if args.default_direction is None
        else CausalDirection(args.default_direction)
    )
    config = GraphBuildConfig(
        namespace=args.namespace,
        prune_self_loops=not args.keep_self_loops,
        maintenance_relations=frozenset(args.maintenance_relation),
        default_direction=default_direction,
    )
    graph = build_canonical_graph(
        (event.as_audit_event() for event in events), config=config
    )
    _write_or_print(canonical_graph_dict(graph), args.output)
    manifest_path = args.manifest or args.output.with_suffix(
        args.output.suffix + ".manifest.json"
    )
    manifest = {
        "format_version": "attackweaver-canonical-graph-manifest-v1",
        "source_events_path": str(args.events),
        "source_events_sha256": sha256_file(args.events),
        "graph_path": str(args.output),
        "graph_sha256": canonical_graph_sha256(graph),
        "graph_file_sha256": sha256_file(args.output),
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
        "configuration": {
            "namespace": args.namespace,
            "prune_self_loops": not args.keep_self_loops,
            "maintenance_relations": sorted(args.maintenance_relation),
            "default_direction": (
                None if default_direction is None else default_direction.value
            ),
        },
    }
    _write_or_print(manifest, manifest_path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_train_transe(args: argparse.Namespace) -> int:
    graph_paths = tuple(args.graph)
    provenance_graphs = tuple(_load_canonical_graph(path) for path in graph_paths)
    query_artifact_paths = tuple(args.query_artifact)
    query_artifacts = tuple(
        QueryGraphArtifact.from_json(path.read_text(encoding="utf-8"))
        for path in query_artifact_paths
    )
    if args.require_complete_paper_fit_scope and (
        tuple(path.name for path in graph_paths)
        != (
            "e3-trace.graph.json",
            "e3-theia.graph.json",
            "e3-cadets.graph.json",
            "e3-clearscope.graph.json",
            "e5-theia.graph.json",
            "e5-cadets.graph.json",
            "optc.graph.json",
            "atlas.graph.json",
        )
        or len(query_artifacts) != 26
        or len({artifact.artifact_id for artifact in query_artifacts}) != 26
    ):
        raise ValueError(
            "complete paper TransE fit scope requires eight canonical provenance "
            "graphs and 26 unique verified query artifacts"
        )
    graphs = provenance_graphs + tuple(
        artifact.graph for artifact in query_artifacts
    )
    triples = tuple(
        triple for graph in graphs for triple in graph.triples
    )
    root_payload = _read_json_object(args.config)
    embedding_payload = root_payload.get("embedding", root_payload)
    if not isinstance(embedding_payload, Mapping):
        raise ValueError("TransE configuration must be a JSON object")
    field_names = (
        "embedding_dim",
        "learning_rate",
        "epochs",
        "batch_size",
        "margin",
        "negatives_per_positive",
        "p_norm",
        "seed",
        "weight_decay",
        "normalize_entities",
        "corrupt_head_probability",
        "init_bound",
    )
    missing = [name for name in field_names if name not in embedding_payload]
    if missing:
        raise ValueError(f"TransE configuration lacks fields: {missing}")
    config_values = {name: embedding_payload[name] for name in field_names}
    if args.seed is not None:
        config_values["seed"] = args.seed
    config_values["device"] = args.device
    try:
        config = TransEConfig(**config_values)
    except TypeError as exc:
        raise ValueError(f"invalid TransE configuration: {exc}") from exc
    embedder = TransEEmbedder(config)
    history = embedder.fit(triples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    embedder.save(args.output)
    manifest_path = args.manifest or args.output.with_suffix(
        args.output.suffix + ".manifest.json"
    )
    manifest = {
        "format_version": "attackweaver-transe-training-manifest-v1",
        "fit_scope": (
            "all-unlabeled-provenance-and-query-graphs"
            if args.require_complete_paper_fit_scope
            else "caller-supplied-provenance-and-query-graphs"
        ),
        "graphs": [
            {
                "source_kind": "provenance_graph",
                "path": str(path),
                "file_sha256": sha256_file(path),
                "graph_sha256": canonical_graph_sha256(graph),
                "node_count": len(graph.nodes),
                "edge_count": len(graph.edges),
            }
            for path, graph in zip(graph_paths, provenance_graphs)
        ]
        + [
            {
                "source_kind": "verified_query_artifact",
                "path": str(path),
                "file_sha256": sha256_file(path),
                "query_artifact_id": artifact.artifact_id,
                "query_artifact_sha256": artifact.artifact_sha256,
                "graph_sha256": artifact.graph_sha256,
                "node_count": len(artifact.graph.nodes),
                "edge_count": len(artifact.graph.edges),
            }
            for path, artifact in zip(query_artifact_paths, query_artifacts)
        ],
        "graph_bundle_sha256": sha256_json(
            [canonical_graph_sha256(graph) for graph in graphs]
        ),
        "configuration": asdict(config),
        "configuration_sha256": sha256_json(asdict(config)),
        "checkpoint_path": str(args.output),
        "checkpoint_sha256": sha256_file(args.output),
        "entity_count": len(embedder.entity_ids),
        "relation_count": len(embedder.relation_ids),
        "training_triple_count": len(embedder.training_triples),
        "loss_history": list(history),
        "final_loss": history[-1],
    }
    _write_or_print(manifest, manifest_path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_build_benign_pair(args: argparse.Namespace) -> int:
    query_graph = _load_canonical_graph(args.query_graph)
    candidate_graph = _load_canonical_graph(args.candidate_graph)
    query_sampling = BFSSubgraphConfig.from_dict(
        _read_json_object(args.query_bfs_config)
    )
    candidate_sampling = BFSSubgraphConfig.from_dict(
        _read_json_object(args.candidate_bfs_config)
    )
    labeling = VF2LabelConfig.from_dict(_read_json_object(args.vf2_config))
    pair = build_benign_graph_pair(
        pair_id=args.pair_id,
        query_source_graph=query_graph,
        query_source_id=args.query_source_id,
        query_source_sha256=sha256_file(args.query_graph),
        candidate_source_graph=candidate_graph,
        candidate_source_id=args.candidate_source_id,
        candidate_source_sha256=sha256_file(args.candidate_graph),
        query_sampling=query_sampling,
        candidate_sampling=candidate_sampling,
        labeling=labeling,
    )
    _write_jsonl_record(pair.to_dict(), args.output, append=args.append)
    return 0


def _run_build_report_pair(args: argparse.Namespace) -> int:
    artifact = QueryGraphArtifact.from_json(
        args.query_artifact.read_text(encoding="utf-8")
    )
    source_graph = _load_canonical_graph(args.attack_graph)
    candidate_sampling = BFSSubgraphConfig.from_dict(
        _read_json_object(args.candidate_bfs_config)
    )
    labeling = ReportContainmentConfig.from_dict(
        _read_json_object(args.label_config)
    )
    pair = build_report_graph_pair(
        pair_id=args.pair_id,
        query_artifact=artifact,
        attack_source_graph=source_graph,
        attack_source_id=args.attack_source_id,
        attack_source_sha256=args.attack_source_sha256,
        candidate_sampling=candidate_sampling,
        labeling=labeling,
    )
    _write_jsonl_record(pair.to_dict(), args.output, append=args.append)
    return 0


def _run_make_pair_split(args: argparse.Namespace) -> int:
    dataset = load_graph_pair_jsonl(args.pairs)
    membership = _read_json_object(args.membership)
    expected = {
        "train_pair_sha256",
        "validation_pair_sha256",
        "test_pair_sha256",
    }
    if set(membership) != expected:
        raise ValueError(
            "pair membership requires exactly train_pair_sha256, "
            "validation_pair_sha256, and test_pair_sha256"
        )
    for name in sorted(expected):
        if not isinstance(membership[name], list) or not all(
            isinstance(value, str) for value in membership[name]
        ):
            raise ValueError(f"{name} must be a JSON string array")
    split = build_pair_split_manifest(
        dataset,
        train_pair_sha256=membership["train_pair_sha256"],
        validation_pair_sha256=membership["validation_pair_sha256"],
        test_pair_sha256=membership["test_pair_sha256"],
    )
    _write_or_print(split.to_dict(), args.output)
    return 0


def _run_make_chronological_pair_split(args: argparse.Namespace) -> int:
    dataset = load_graph_pair_jsonl(args.pairs)
    split = build_chronological_pair_split(dataset)
    _write_or_print(split.to_dict(), args.output)
    return 0


def _matching_config_from_json(path: Path) -> MatchingConfig:
    root_payload = _read_json_object(path)
    payload = root_payload.get("matching", root_payload)
    if not isinstance(payload, Mapping):
        raise ValueError("matching configuration must be a JSON object")
    aliases = {
        "layers": "layers",
        "node_state_dim": "node_state_dim",
        "edge_state_dim": "edge_state_dim",
        "selection_weight_lambda": "selection_weight",
        "selection_weight": "selection_weight",
        "match_threshold": "match_threshold",
        "relaxed_bernoulli_temperature": "gumbel_temperature",
        "gumbel_temperature": "gumbel_temperature",
        "eps": "eps",
    }
    values = {
        target: payload[source]
        for source, target in aliases.items()
        if source in payload
    }
    try:
        return MatchingConfig(**values)
    except TypeError as exc:
        raise ValueError(f"invalid matching configuration: {exc}") from exc


def _remote_backend_settings(path: Path) -> tuple[str, float, float]:
    payload = _read_json_object(path)
    expected = {
        "schema_version",
        "backend",
        "model",
        "decoding",
        "pricing_usd_per_million_tokens",
        "credential_environment",
        "response_contract",
    }
    if set(payload) != expected:
        raise ValueError("remote-backend configuration has an invalid schema")
    if payload["schema_version"] != "attackweaver.remote-backend.v1":
        raise ValueError("unsupported remote-backend configuration schema")
    if payload["backend"] != "openai":
        raise ValueError("remote-backend configuration must select openai")
    model = payload["model"]
    decoding = payload["decoding"]
    pricing = payload["pricing_usd_per_million_tokens"]
    if not isinstance(model, str) or not model:
        raise ValueError("remote-backend model must be non-empty text")
    if not isinstance(decoding, Mapping) or decoding != {
        "temperature": 0.0,
        "top_p": 1.0,
        "max_output_tokens": 1024,
    }:
        raise ValueError("remote-backend decoding must match the paper contract")
    if not isinstance(pricing, Mapping) or set(pricing) != {
        "input",
        "output",
        "source",
        "verified_on",
    }:
        raise ValueError("remote-backend pricing has an invalid schema")
    input_price = pricing["input"]
    output_price = pricing["output"]
    for name, value in (("input", input_price), ("output", output_price)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"remote-backend {name} price must be non-negative")
    return model, float(input_price), float(output_price)


def _explainer_config(path: Path, method: str):
    payload = _read_json_object(path)
    configured_method = payload.pop("method", None)
    if configured_method != method:
        raise ValueError("explainer config method differs from --method")
    config_type = {
        "attackweaver": AttackWeaverExplainerConfig,
        "gnnexplainer": GNNExplainerConfig,
        "pgexplainer": PGExplainerConfig,
        "cgib": CGIBExplainerConfig,
    }[method]
    try:
        return config_type(**payload)
    except TypeError as exc:
        raise ValueError(f"invalid {method} configuration: {exc}") from exc


def _run_explain_pair(args: argparse.Namespace) -> int:
    dataset = load_graph_pair_jsonl(args.pairs)
    matches = [
        pair for pair in dataset.pairs if pair.manifest.pair_id == args.pair_id
    ]
    if len(matches) != 1:
        raise ValueError("--pair-id must select exactly one graph-pair artifact")
    pair = matches[0]
    embedder = TransEEmbedder.load(args.transe, device=args.device)
    matcher = load_matcher_checkpoint(args.matcher, device=args.device)
    target = tensorize_graph_pair(pair, embedder, device=args.device)
    edge_ids = tuple(
        canonical_edge_identifier(edge) for edge in pair.candidate_graph.edges
    )
    config = _explainer_config(args.config, args.method)
    if args.method == "attackweaver":
        explainer = AttackWeaverExplainer(config)
    elif args.method == "gnnexplainer":
        explainer = GNNExplainer(config)
    else:
        if args.split is None:
            raise ValueError("--split is required for PGExplainer and CGIB")
        split = load_pair_split_manifest(args.split)
        train_hashes = set(split.train_pair_sha256)
        training_pairs = tuple(
            tensorize_graph_pair(item, embedder, device=args.device)
            for item in dataset.pairs
            if item.pair_sha256 in train_hashes
        )
        if len(training_pairs) != len(train_hashes):
            raise ValueError("split training membership differs from the pair dataset")
        if args.method == "pgexplainer":
            explainer = PGExplainer(matcher, config)
        else:
            explainer = CGIBExplainer(matcher, config)
        explainer.fit(
            matcher,
            tuple((item.query, item.provenance) for item in training_pairs),
        )
    artifact = explainer.explain(
        matcher,
        target.query,
        target.provenance,
        edge_ids=edge_ids,
        pair_id=target.pair_id,
        pair_sha256=target.pair_sha256,
    )
    _write_or_print(artifact.to_dict(), args.output)
    return 0


def _run_predict_matcher(args: argparse.Namespace) -> int:
    artifact = predict_matcher_from_pairs(
        pair_jsonl_path=args.pairs,
        split_manifest_path=args.split,
        transe_checkpoint_path=args.transe,
        matcher_checkpoint_path=args.matcher,
        matcher_training_manifest_path=args.matcher_manifest,
        partition=args.partition,
        batch_size=args.batch_size,
        device=args.device,
        require_complete_checkpoint=args.require_complete_matcher,
        seed=args.seed,
    )
    write_matcher_predictions(artifact, args.output)
    return 0


def _run_adapt_matcher_prediction(args: argparse.Namespace) -> int:
    write_matcher_prediction_adapter(
        args.matcher_prediction,
        args.ground_truth,
        args.policy,
        args.output,
    )
    return 0


def _run_explain_split(args: argparse.Namespace) -> int:
    configuration = _explainer_config(args.config, args.method)
    if args.seed is not None and hasattr(configuration, "seed"):
        configuration = replace(configuration, seed=args.seed)
    result = run_explainer_batch(
        pair_jsonl_path=args.pairs,
        split_manifest_path=args.split,
        transe_checkpoint_path=args.transe,
        matcher_checkpoint_path=args.matcher,
        matcher_training_manifest_path=args.matcher_manifest,
        edge_labels_path=args.edge_labels,
        configurations={args.method: configuration},
        methods=(args.method,),
        device=args.device,
        require_complete_checkpoint=args.require_complete_matcher,
        seed=args.seed,
    )
    write_explanation_batch(result, args.output_dir)
    return 0


def _simplification_config_from_json(
    path: Path, maintenance_relations: Sequence[str]
) -> SimplificationConfig:
    payload = _read_json_object(path)
    values = dict(payload)
    set_fields = (
        "maintenance_relations",
        "minor_attribute_keys",
        "read_only_initialization_relations",
        "protected_node_ids",
    )
    for name in set_fields:
        if name in values:
            raw = values[name]
            if not isinstance(raw, list) or not all(
                isinstance(value, str) for value in raw
            ):
                raise ValueError(f"{name} must be a JSON string array")
            values[name] = frozenset(raw)
    raw_initialization = values.get("initialization_attribute_values")
    if raw_initialization is not None:
        if not isinstance(raw_initialization, Mapping):
            raise ValueError("initialization_attribute_values must be an object")
        converted = {}
        for name, raw_values in raw_initialization.items():
            if not isinstance(raw_values, list):
                raise ValueError(
                    "initialization_attribute_values entries must be arrays"
                )
            converted[str(name)] = frozenset(raw_values)
        values["initialization_attribute_values"] = converted
    values["maintenance_relations"] = frozenset(
        set(values.get("maintenance_relations", frozenset())).union(
            maintenance_relations
        )
    )
    try:
        return SimplificationConfig(**values)
    except TypeError as exc:
        raise ValueError(f"invalid simplification configuration: {exc}") from exc


def _run_train_matcher(args: argparse.Namespace) -> int:
    config = _matching_config_from_json(args.config)
    args.matcher_output.parent.mkdir(parents=True, exist_ok=True)
    joint_checkpoint = args.joint_checkpoint or args.matcher_output.with_suffix(
        ".joint.pt"
    )
    joint_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    run = train_matching_from_pairs(
        pair_jsonl_path=args.pairs,
        split_manifest_path=args.split,
        transe_checkpoint_path=args.transe,
        matching_config=config,
        seed=args.seed,
        sampling=args.sampling,
        device=args.device,
        resume_from=args.resume_from,
        checkpoint_path=joint_checkpoint,
        max_steps=args.max_steps,
    )
    run.trainer.save_checkpoint(args.matcher_output)
    summary = run.summary
    manifest = {
        "format_version": "attackweaver-matcher-training-manifest-v1",
        "pairs_path": str(args.pairs),
        "pair_dataset": run.dataset_manifest.to_dict(),
        "pair_split": run.split_manifest.to_dict(),
        "transe_checkpoint_path": str(args.transe),
        "transe_checkpoint_sha256": sha256_file(args.transe),
        "matching_configuration": asdict(config),
        "matching_configuration_sha256": sha256_json(asdict(config)),
        "training_seed": args.seed,
        "sampling": args.sampling,
        "start_step": summary.start_step,
        "final_step": summary.final_step,
        "paper_training_steps": run.trainer.config.total_steps,
        "complete": run.trainer.is_complete,
        "last_result": (
            None if summary.last_result is None else asdict(summary.last_result)
        ),
        "joint_checkpoint_path": str(joint_checkpoint),
        "joint_checkpoint_sha256": sha256_file(joint_checkpoint),
        "matcher_checkpoint_path": str(args.matcher_output),
        "matcher_checkpoint_sha256": sha256_file(args.matcher_output),
    }
    manifest_path = args.manifest or args.matcher_output.with_suffix(
        args.matcher_output.suffix + ".manifest.json"
    )
    _write_or_print(manifest, manifest_path)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_extract_query(args: argparse.Namespace) -> int:
    report, _ = _report_text(args)
    config_payload = {} if args.config is None else _read_json_object(args.config)
    try:
        config = ReportExtractionConfig(**config_payload)
    except TypeError as exc:
        raise ValueError(f"invalid query-extractor configuration: {exc}") from exc
    artifact = DeterministicReportExtractor(config=config).extract(report)
    if args.output is None:
        print(artifact.to_json())
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(artifact.to_json() + "\n", encoding="utf-8")
    return 0


def _run_finalize_query(args: argparse.Namespace) -> int:
    extraction = ExtractionArtifact.from_json(
        args.extraction.read_text(encoding="utf-8")
    )
    graph_payload = _read_json_object(args.graph)
    graph = canonical_graph_from_dict(graph_payload)
    try:
        reviews_payload = json.loads(args.reviews.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid expert-review JSON: {exc}") from exc
    if not isinstance(reviews_payload, list):
        raise ValueError("expert-review JSON must contain an array")
    reviews = tuple(ExpertReviewRecord.from_dict(row) for row in reviews_payload)
    artifact = extraction.to_query_graph_artifact(
        artifact_id=args.artifact_id,
        report_source_id=args.report_source_id,
        audit_source_id=args.audit_source_id,
        audit_sha256=args.audit_sha256,
        graph=graph,
        reviews=reviews,
    )
    if args.output is None:
        print(artifact.to_json())
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(artifact.to_json() + "\n", encoding="utf-8")
    return 0


def _hunt_payload(result) -> dict[str, object]:
    partition = {
        "gamma": result.partition.gamma,
        "seed": result.partition.seed,
        "communities": [sorted(nodes) for nodes in result.partition.communities],
        "weighted_edges": [asdict(edge) for edge in result.partition.weighted_edges],
    }
    reasoning = None
    if result.reasoning is not None:
        reasoning = {
            "termination": result.reasoning.termination,
            "rounds": result.reasoning.rounds,
            "coverage": asdict(result.reasoning.coverage),
            "backend_rejections": list(result.reasoning.backend_rejections),
            "paths": [
                {"anchor_id": path.anchor_id, "edge_ids": list(path.edge_ids)}
                for path in result.reasoning.paths
            ],
        }
    return {
        "manifest": result.manifest.as_dict(),
        "observed_event_count": result.observed_event_count,
        "stage_seconds": dict(result.stage_seconds),
        "stage_resources": {
            name: dict(snapshot)
            for name, snapshot in result.stage_resources.items()
        },
        "stage_intervals": {
            name: {
                "ended_monotonic_ns": interval[1],
                "started_monotonic_ns": interval[0],
            }
            for name, interval in result.stage_intervals.items()
        },
        "attack_event_ids": list(result.attack_event_ids),
        "matched_community_ids": list(result.matched_community_ids),
        "partition": partition,
        "communities": [
            {
                "community_id": community.community_id,
                "node_ids": list(community.node_ids),
                "graph_fingerprint": community.graph_fingerprint,
                "match_probability": community.match_probability,
                "matched": community.matched,
                "compact_lineage": community.compact_lineage,
                "raw_event_count": community.raw_event_count,
                "raw_event_ids_sha256": community.raw_event_ids_sha256,
                "raw_event_ids": list(community.raw_event_ids),
                "relation_scores": [list(item) for item in community.relation_scores],
                "relation_scores_sha256": community.relation_scores_sha256,
                "entity_scores": [list(item) for item in community.entity_scores],
            }
            for community in result.communities
        ],
        "reasoning": reasoning,
    }


def _load_community_pair_map(path: Path) -> CommunityPairMapArtifact:
    return CommunityPairMapArtifact.from_json(path.read_text(encoding="utf-8"))


def _load_rq3_ablation(
    path: Path, experiment_id: str
) -> tuple[AblationConfig, Mapping[str, object]]:
    payload = _read_json_object(path)
    if set(payload) != {"baseline", "runtime", "schema_version", "variants"}:
        raise ValueError("RQ3 ablation registry has an invalid schema")
    if payload["schema_version"] != "attackweaver.rq3-ablations.v1":
        raise ValueError("unsupported RQ3 ablation registry")
    rows = payload["variants"]
    if not isinstance(rows, list):
        raise TypeError("RQ3 ablation variants must be an array")
    selected = [
        row
        for row in rows
        if isinstance(row, Mapping) and row.get("experiment_id") == experiment_id
    ]
    if len(selected) != 1:
        raise ValueError("RQ3 ablation ID must select one registered variant")
    row = selected[0]
    if set(row) != {
        "changed_axis",
        "embedding",
        "evidence_compression",
        "experiment_id",
        "partition",
        "reasoning",
    }:
        raise ValueError("RQ3 ablation variant has invalid fields")
    config = AblationConfig(
        embedding=row["embedding"],
        partition=row["partition"],
        evidence_compression=row["evidence_compression"],
        reasoning=row["reasoning"],
    )
    if config.experiment_id != experiment_id:
        raise ValueError("RQ3 ablation ID differs from its configuration")
    baseline = AblationConfig()
    differences = [
        name
        for name in ("embedding", "partition", "evidence_compression", "reasoning")
        if getattr(config, name) != getattr(baseline, name)
    ]
    if differences != [row["changed_axis"]]:
        raise ValueError("RQ3 ablation must change exactly its declared axis")
    runtime = payload["runtime"]
    if not isinstance(runtime, Mapping):
        raise TypeError("RQ3 ablation runtime must be an object")
    validate_process_rooted_candidate_config(
        runtime.get("process_rooted_candidate")
    )
    return config, runtime


def _run_materialize_community_pair_map(args: argparse.Namespace) -> int:
    """Produce a typed map from the same graph/partition policy used by hunt."""

    query_artifact = QueryGraphArtifact.from_json(
        args.query_artifact.read_text(encoding="utf-8")
    )
    effective_query = (
        query_artifact.graph
        if args.query_perturbation is None
        else _load_query_perturbation(args.query_perturbation, query_artifact)
    )
    camouflage_inputs = (
        args.event_perturbation,
        args.perturbation_parent_events,
        args.perturbation_source_events,
        args.benign_ground_truth,
    )
    if any(value is None for value in camouflage_inputs) and not all(
        value is None for value in camouflage_inputs
    ):
        raise ValueError(
            "--event-perturbation, --perturbation-parent-events, "
            "--perturbation-source-events, and --benign-ground-truth must be "
            "supplied together"
        )
    if args.event_perturbation is not None:
        if args.query_perturbation is not None:
            raise ValueError("event camouflage cannot also perturb the reviewed query")
        camouflage_truth = GroundTruthArtifact.from_json(
            args.ground_truth.read_text(encoding="utf-8")
        )
        _load_event_perturbation(
            args.event_perturbation,
            args.events,
            args.perturbation_parent_events,
            args.perturbation_source_events,
            args.benign_ground_truth,
            camouflage_truth,
            args.node_attributes,
        )
    default_direction = (
        None
        if args.default_direction is None
        else CausalDirection(args.default_direction)
    )
    graph_config = GraphBuildConfig(
        prune_self_loops=False, default_direction=default_direction
    )
    node_attributes = None
    if args.node_attributes is not None:
        raw_attributes = _read_json_object(args.node_attributes)
        if not all(isinstance(value, Mapping) for value in raw_attributes.values()):
            raise ValueError("node-attributes JSON values must be objects")
        node_attributes = raw_attributes
    if args.disable_simplification:
        simplification_config = None
    elif args.simplification_config is None:
        simplification_config = SimplificationConfig(
            maintenance_relations=frozenset(args.maintenance_relation)
        )
    else:
        simplification_config = _simplification_config_from_json(
            args.simplification_config, args.maintenance_relation
        )

    partitioner = partition_graph
    partitioner_id = "weighted-leiden"
    extra_sources = {}
    if (args.ablation_config is None) != (args.ablation_id is None):
        raise ValueError("--ablation-config and --ablation-id must be supplied together")
    if args.ablation_config is not None:
        ablation, ablation_runtime = _load_rq3_ablation(
            args.ablation_config, args.ablation_id
        )
        if ablation.partition is not PartitionVariant.ENHANCED_WEIGHTED:
            partitioner = partial(
                execute_partition_ablation, variant=ablation.partition
            )
        partitioner_id = f"rq3:{args.ablation_id}:{ablation.partition.value}"
        if ablation.partition is PartitionVariant.PROCESS_LEVEL:
            partitioner_id += f":{PROCESS_ROOTED_PROTOCOL_ID}"
            extra_sources["rq3_process_rooted_candidate"] = sha256_json(
                dict(
                    validate_process_rooted_candidate_config(
                        ablation_runtime["process_rooted_candidate"]
                    )
                )
            )
        extra_sources["rq3_ablation_registry"] = sha256_file(args.ablation_config)
    if args.query_perturbation is not None:
        extra_sources["query_perturbation"] = sha256_file(args.query_perturbation)

    artifact = materialize_community_pair_map(
        events_path=args.events,
        query_artifact_path=args.query_artifact,
        ground_truth_path=args.ground_truth,
        graph_pairs_path=args.pairs,
        pair_split_path=args.split,
        partition_config=PartitionConfig(
            seed=args.seed, gamma=args.gamma, base_weight=args.base_weight
        ),
        effective_query_graph=effective_query,
        graph_build_config=graph_config,
        simplification_config=simplification_config,
        node_attributes=node_attributes,
        node_attributes_path=args.node_attributes,
        partitioner=partitioner,
        partitioner_id=partitioner_id,
        extra_source_sha256=extra_sources,
        event_perturbation_path=args.event_perturbation,
        perturbation_parent_events_path=args.perturbation_parent_events,
        perturbation_source_events_path=args.perturbation_source_events,
        benign_ground_truth_path=args.benign_ground_truth,
    )
    write_community_pair_map(artifact, args.output)
    return 0


def _run_materialize_community_domain(args: argparse.Namespace) -> int:
    """Derive the condition-specific pair/split/truth/map/domain closure."""

    query_artifact = QueryGraphArtifact.from_json(
        args.query_artifact.read_text(encoding="utf-8")
    )
    effective_query = (
        query_artifact.graph
        if args.query_perturbation is None
        else _load_query_perturbation(args.query_perturbation, query_artifact)
    )
    camouflage_inputs = (
        args.event_perturbation,
        args.perturbation_parent_events,
        args.perturbation_source_events,
        args.benign_ground_truth,
    )
    if any(value is None for value in camouflage_inputs) and not all(
        value is None for value in camouflage_inputs
    ):
        raise ValueError(
            "--event-perturbation, --perturbation-parent-events, "
            "--perturbation-source-events, and --benign-ground-truth must be "
            "supplied together"
        )
    if args.event_perturbation is not None:
        if args.query_perturbation is not None:
            raise ValueError("event camouflage cannot also perturb the reviewed query")
        camouflage_truth = GroundTruthArtifact.from_json(
            args.node_ground_truth.read_text(encoding="utf-8")
        )
        _load_event_perturbation(
            args.event_perturbation,
            args.events,
            args.perturbation_parent_events,
            args.perturbation_source_events,
            args.benign_ground_truth,
            camouflage_truth,
            args.node_attributes,
        )
    default_direction = (
        None
        if args.default_direction is None
        else CausalDirection(args.default_direction)
    )
    graph_config = GraphBuildConfig(
        prune_self_loops=False,
        default_direction=default_direction,
    )
    node_attributes = None
    if args.node_attributes is not None:
        raw_attributes = _read_json_object(args.node_attributes)
        if not all(isinstance(value, Mapping) for value in raw_attributes.values()):
            raise ValueError("node-attributes JSON values must be objects")
        node_attributes = raw_attributes
    if args.disable_simplification:
        simplification_config = None
    elif args.simplification_config is None:
        simplification_config = SimplificationConfig(
            maintenance_relations=frozenset(args.maintenance_relation)
        )
    else:
        simplification_config = _simplification_config_from_json(
            args.simplification_config,
            args.maintenance_relation,
        )
    partitioner = partition_graph
    partitioner_id = "weighted-leiden"
    extra_sources = {}
    if (args.ablation_config is None) != (args.ablation_id is None):
        raise ValueError("--ablation-config and --ablation-id must be supplied together")
    if args.ablation_config is not None:
        ablation, ablation_runtime = _load_rq3_ablation(
            args.ablation_config, args.ablation_id
        )
        if ablation.partition is not PartitionVariant.ENHANCED_WEIGHTED:
            partitioner = partial(
                execute_partition_ablation,
                variant=ablation.partition,
            )
        partitioner_id = f"rq3:{args.ablation_id}:{ablation.partition.value}"
        if ablation.partition is PartitionVariant.PROCESS_LEVEL:
            partitioner_id += f":{PROCESS_ROOTED_PROTOCOL_ID}"
            extra_sources["rq3_process_rooted_candidate"] = sha256_json(
                dict(
                    validate_process_rooted_candidate_config(
                        ablation_runtime["process_rooted_candidate"]
                    )
                )
            )
        extra_sources["rq3_ablation_registry"] = sha256_file(args.ablation_config)
    if args.query_perturbation is not None:
        extra_sources["query_perturbation"] = sha256_file(args.query_perturbation)
    materialize_community_domain(
        events_path=args.events,
        query_artifact_path=args.query_artifact,
        node_ground_truth_path=args.node_ground_truth,
        source_pairs_path=args.source_pairs,
        source_split_path=args.source_split,
        domain_template_path=args.domain_template,
        pairs_output_path=args.pairs_output,
        split_output_path=args.split_output,
        ground_truth_output_path=args.ground_truth_output,
        community_pair_map_output_path=args.community_pair_map_output,
        domain_output_path=args.domain_output,
        partition_config=PartitionConfig(
            seed=args.seed,
            gamma=args.gamma,
            base_weight=args.base_weight,
        ),
        effective_query_graph=effective_query,
        graph_build_config=graph_config,
        simplification_config=simplification_config,
        node_attributes=node_attributes,
        node_attributes_path=args.node_attributes,
        partitioner=partitioner,
        partitioner_id=partitioner_id,
        extra_source_sha256=extra_sources,
        event_perturbation_path=args.event_perturbation,
        perturbation_parent_events_path=args.perturbation_parent_events,
        perturbation_source_events_path=args.perturbation_source_events,
        benign_ground_truth_path=args.benign_ground_truth,
        volume_ingestion_manifest_path=args.volume_ingestion_manifest,
    )
    return 0


def _run_merge_observation_domains(args: argparse.Namespace) -> int:
    domains = tuple(load_observation_domain_fragment(path) for path in args.domain)
    merged = merge_observation_domains(domains)
    _write_canonical_json_atomic(dict(merged), args.output)
    return 0


def _word2vec_tensorizer_factory(config: Word2VecConfig):
    def factory(query_graph, provenance_graph):
        model = DeterministicWord2Vec(config).fit(
            graph_skipgram_corpus((query_graph, provenance_graph))
        )

        def tensorize(value):
            if isinstance(value, GroundedCanonicalGraph):
                evidence = value
                graph = value.graph
            else:
                evidence = None
                graph = value
            tensor = model.tensorize_graph(graph)
            return TensorizedGraph(
                tensor=tensor,
                graph=graph,
                node_ids=tuple(node.id for node in graph.nodes),
                edge_triples=graph.triples,
                evidence=evidence,
            )

        return tensorize

    return factory


def _run_hunt(args: argparse.Namespace) -> int:
    report, report_path = _report_text(args)
    query_artifact = QueryGraphArtifact.from_json(
        args.query_artifact.read_text(encoding="utf-8")
    )
    query_perturbation = getattr(args, "query_perturbation", None)
    perturbation_manifest = getattr(args, "perturbation_manifest", None)
    query_graph = (
        query_artifact.graph
        if query_perturbation is None
        else _load_query_perturbation(query_perturbation, query_artifact)
    )
    require_reviewed_query_containment = bool(
        getattr(args, "require_reviewed_query_containment", False)
    )
    if require_reviewed_query_containment and query_perturbation is not None:
        raise ValueError(
            "--require-reviewed-query-containment requires the unperturbed "
            "three-review query artifact"
        )
    if query_perturbation is not None and perturbation_manifest is None:
        raise ValueError("--query-perturbation requires --perturbation-manifest")
    if perturbation_manifest is None and (
        args.perturbation_parent_events is not None
        or args.perturbation_source_events is not None
        or args.perturbation_benign_ground_truth is not None
    ):
        raise ValueError("perturbation event sources require --perturbation-manifest")
    if query_perturbation is not None and (
        query_perturbation.resolve() != perturbation_manifest.resolve()
    ):
        raise ValueError(
            "IOC dilution requires the same signed artifact for query and manifest"
        )
    prediction_inputs = (
        args.ground_truth,
        args.community_pair_map,
        args.graph_pairs,
        args.pair_split,
    )
    if any(value is None for value in prediction_inputs) and not all(
        value is None for value in prediction_inputs
    ):
        raise ValueError(
            "--ground-truth, --community-pair-map, --graph-pairs, and --pair-split must be supplied together"
        )
    if args.prediction_output is not None and args.ground_truth is None:
        raise ValueError("--prediction-output requires --ground-truth")
    ground_truth = (
        None
        if args.ground_truth is None
        else GroundTruthArtifact.from_json(
            args.ground_truth.read_text(encoding="utf-8")
        )
    )
    community_pair_map = (
        None
        if args.community_pair_map is None
        else _load_community_pair_map(args.community_pair_map)
    )
    events = StrictJsonlEventSource(args.events)
    if perturbation_manifest is not None:
        perturbation_payload = _read_json_object(perturbation_manifest)
        if perturbation_payload.get("format_version") == _EVENT_PERTURBATION_VERSION:
            if query_perturbation is not None:
                raise ValueError("event camouflage cannot also perturb the reviewed query")
            if ground_truth is None:
                raise ValueError("event camouflage requires reviewed ground truth")
            if (
                args.perturbation_parent_events is None
                or args.perturbation_source_events is None
                or args.perturbation_benign_ground_truth is None
            ):
                raise ValueError(
                    "event camouflage requires parent/source events and independent "
                    "benign-ground-truth bindings"
                )
            _load_event_perturbation(
                perturbation_manifest,
                args.events,
                args.perturbation_parent_events,
                args.perturbation_source_events,
                args.perturbation_benign_ground_truth,
                ground_truth,
                args.node_attributes,
            )
        elif perturbation_payload.get("schema_version") == "attackweaver.graph-perturbation.v2":
            if query_perturbation is None:
                raise ValueError("IOC-dilution manifest requires --query-perturbation")
            if (
                args.perturbation_parent_events is not None
                or args.perturbation_source_events is not None
                or args.perturbation_benign_ground_truth is not None
            ):
                raise ValueError("IOC dilution cannot bind camouflage event sources")
            GraphPerturbationResult.from_dict(perturbation_payload)
        else:
            raise ValueError("unsupported hunt perturbation artifact")
    embedder = TransEEmbedder.load(args.transe, device=args.device)
    matcher = load_matcher_checkpoint(
        args.matcher, device=args.device, require_complete=not args.allow_partial_matcher
    )
    matcher_seed_binding = (
        None
        if args.matcher_manifest is None
        else verify_matcher_checkpoint_seed(
            manifest_path=args.matcher_manifest,
            checkpoint_path=args.matcher,
            transe_checkpoint_path=args.transe,
            expected_training_seed=args.seed,
            require_complete=not args.allow_partial_matcher,
        )
    )
    if args.selection_weight is not None or args.match_threshold is not None:
        overridden_config = replace(
            matcher.config,
            selection_weight=(
                matcher.config.selection_weight
                if args.selection_weight is None
                else args.selection_weight
            ),
            match_threshold=(
                matcher.config.match_threshold
                if args.match_threshold is None
                else args.match_threshold
            ),
        )
        overridden = AttackWeaverMatcher(
            node_feature_dim=matcher.node_feature_dim,
            edge_feature_dim=matcher.edge_feature_dim,
            config=overridden_config,
        )
        overridden.load_state_dict(matcher.state_dict(), strict=True)
        overridden.eval()
        matcher = overridden
    if embedder.config.embedding_dim != matcher.node_feature_dim:
        raise ValueError(
            "TransE entity dimension and matcher node feature dimension differ"
        )
    if embedder.config.embedding_dim != matcher.edge_feature_dim:
        raise ValueError(
            "TransE relation dimension and matcher edge feature dimension differ"
        )

    partitioner = None
    match_executor = None
    reasoning_input_transform = None
    reasoning_enabled = True
    tensorizer_factory = None
    embedding_config_override = None
    ablation_config = None
    ablation_runtime = None
    if (args.ablation_config is None) != (args.ablation_id is None):
        raise ValueError("--ablation-config and --ablation-id must be supplied together")
    if args.ablation_config is not None:
        ablation_config, ablation_runtime = _load_rq3_ablation(
            args.ablation_config, args.ablation_id
        )
        if ablation_config.embedding is EmbeddingVariant.WORD2VEC:
            raw_word2vec = ablation_runtime.get("word2vec")
            if not isinstance(raw_word2vec, Mapping):
                raise ValueError("RQ3 word2vec runtime configuration is absent")
            word2vec_values = dict(raw_word2vec)
            word2vec_values["seed"] = args.seed
            word2vec_config = Word2VecConfig(**word2vec_values)
            if word2vec_config.embedding_dim != matcher.node_feature_dim:
                raise ValueError("RQ3 Word2Vec dimension differs from the common matcher")
            tensorizer_factory = _word2vec_tensorizer_factory(word2vec_config)
            embedding_config_override = {
                "runtime": "deterministic_word2vec",
                **word2vec_config.to_dict(),
            }
        elif ablation_config.partition is not PartitionVariant.ENHANCED_WEIGHTED:
            partitioner = partial(
                execute_partition_ablation, variant=ablation_config.partition
            )
        elif (
            ablation_config.evidence_compression
            is not EvidenceCompressionVariant.CROSS_GRAPH_SELECTOR
        ):
            match_executor = partial(
                execute_matching_ablation,
                variant=ablation_config.evidence_compression,
            )
        elif ablation_config.reasoning is ReasoningVariant.NO_REASONING:
            reasoning_enabled = False
        elif ablation_config.reasoning is ReasoningVariant.NO_IMPORTANCE_SCORES:
            reasoning_input_transform = remove_reasoning_importance_scores

        expected_backend = "local"
        if ablation_config.reasoning is ReasoningVariant.ZERO_SHOT_QWEN:
            expected_backend = "local-base"
        elif ablation_config.reasoning is ReasoningVariant.ZERO_SHOT_GPT4O:
            expected_backend = "openai"
        if args.backend != expected_backend:
            raise ValueError(
                f"RQ3 ablation {args.ablation_id!r} requires backend {expected_backend!r}"
            )

    reasoner_training_seed = None
    if args.backend == "local":
        adapter_manifest_arg = getattr(args, "adapter_manifest", None)
        if (args.adapter is None) == (adapter_manifest_arg is None):
            raise ValueError(
                "local backend requires exactly one of --adapter-manifest or --adapter"
            )
        if adapter_manifest_arg is not None:
            adapter_root, adapter_payload = load_verified_adapter_manifest(
                adapter_manifest_arg
            )
        else:
            adapter_root = args.adapter
            assert adapter_root is not None
            adapter_root, adapter_payload = load_verified_adapter_manifest(
                adapter_root / "attackweaver_training_manifest.json"
            )
        raw_adapter_config = adapter_payload.get("config")
        if (
            not isinstance(raw_adapter_config, Mapping)
            or not isinstance(raw_adapter_config.get("values"), Mapping)
        ):
            raise ValueError("LoRA training manifest lacks its seeded configuration")
        adapter_values = raw_adapter_config["values"]
        assert isinstance(adapter_values, Mapping)
        reasoner_training_seed = adapter_values.get("seed")
        if (
            isinstance(reasoner_training_seed, bool)
            or not isinstance(reasoner_training_seed, int)
            or reasoner_training_seed != args.seed
        ):
            raise ValueError(
                "LoRA training seed differs from the requested execution seed"
            )
        backend = TransformersLoraBackend(
            adapter_root,
            base_model_id=PAPER_BASE_MODEL_ID,
            base_model_revision=PAPER_BASE_MODEL_REVISION,
            device=args.device,
            usage_trace_dir=args.llm_usage_trace_dir,
        )
    elif args.backend == "local-base":
        if args.base_model_config is None:
            raise ValueError("--base-model-config is required for local-base")
        base_payload = _read_json_object(args.base_model_config)
        model_id = base_payload.get("base_model_id")
        revision = base_payload.get("base_model_revision")
        if not isinstance(model_id, str) or not isinstance(revision, str):
            raise ValueError("base-model config lacks pinned model coordinates")
        if model_id != PAPER_BASE_MODEL_ID or revision != PAPER_BASE_MODEL_REVISION:
            raise ValueError("local-base requires the paper-pinned Qwen2.5-14B revision")
        backend = TransformersBaseBackend(
            model_id,
            revision,
            device=args.device,
            usage_trace_dir=args.llm_usage_trace_dir,
        )
    elif args.backend == "openai":
        if args.remote_config is not None:
            model, input_price, output_price = _remote_backend_settings(
                args.remote_config
            )
        else:
            if args.remote_model is None:
                raise ValueError(
                    "--remote-config or --remote-model is required for the OpenAI paper baseline"
                )
            model = args.remote_model
            input_price = args.input_cost_per_million_usd
            output_price = args.output_cost_per_million_usd
        backend = OpenAICompatibleBackend(
            model=model,
            seed=args.seed,
            input_cost_per_million_usd=input_price,
            output_cost_per_million_usd=output_price,
            usage_trace_dir=args.llm_usage_trace_dir,
        )
    else:
        if args.llm_usage_trace_dir is not None:
            raise ValueError(
                "--llm-usage-trace-dir is valid only for local/openai backends"
            )
        backend = DeterministicScoreBackend(tuple(args.required_relation))
    default_direction = (
        None
        if args.default_direction is None
        else CausalDirection(args.default_direction)
    )
    graph_config = GraphBuildConfig(
        prune_self_loops=False, default_direction=default_direction
    )
    node_attributes = None
    if args.node_attributes is not None:
        raw_attributes = _read_json_object(args.node_attributes)
        if not all(isinstance(value, Mapping) for value in raw_attributes.values()):
            raise ValueError("node-attributes JSON values must be objects")
        node_attributes = raw_attributes
    if args.disable_simplification:
        simplification_config = None
    elif args.simplification_config is None:
        simplification_config = SimplificationConfig(
            maintenance_relations=frozenset(args.maintenance_relation)
        )
    else:
        simplification_config = _simplification_config_from_json(
            args.simplification_config, args.maintenance_relation
        )
    asset_sha256 = {
        "audit_events": sha256_file(args.events),
        "query_artifact": sha256_file(args.query_artifact),
        "transe_checkpoint": sha256_file(args.transe),
        "matching_checkpoint": sha256_file(args.matcher),
    }
    if args.matcher_manifest is not None:
        asset_sha256["matcher_training_manifest"] = sha256_file(
            args.matcher_manifest
        )
    if perturbation_manifest is not None:
        asset_sha256["perturbation_artifact"] = sha256_file(
            perturbation_manifest
        )
    if args.perturbation_parent_events is not None:
        asset_sha256["perturbation_parent_events"] = sha256_file(
            args.perturbation_parent_events
        )
    if args.perturbation_source_events is not None:
        asset_sha256["perturbation_source_events"] = sha256_file(
            args.perturbation_source_events
        )
    if args.perturbation_benign_ground_truth is not None:
        asset_sha256["perturbation_benign_ground_truth"] = sha256_file(
            args.perturbation_benign_ground_truth
        )
    if query_perturbation is not None:
        asset_sha256["perturbed_query_graph"] = canonical_graph_sha256(query_graph)
    if args.ablation_config is not None:
        asset_sha256["rq3_ablation_registry"] = sha256_file(args.ablation_config)
    if ground_truth is not None:
        for name, digest in ground_truth.source_sha256.items():
            existing = asset_sha256.get(name)
            if existing is not None and existing != digest:
                raise ValueError(
                    f"ground-truth source hash {name!r} conflicts with hunt assets"
                )
            asset_sha256[name] = digest
        assert args.ground_truth is not None
        asset_sha256["ground_truth"] = sha256_file(args.ground_truth)
        assert community_pair_map is not None
        asset_sha256["community_pair_map"] = sha256_file(args.community_pair_map)
        assert args.graph_pairs is not None
        graph_pairs_sha256 = sha256_file(args.graph_pairs)
        if graph_pairs_sha256 != community_pair_map.graph_pair_file_sha256:
            raise ValueError("--graph-pairs differs from the typed community-pair map")
        asset_sha256["graph_pairs"] = graph_pairs_sha256
        assert args.pair_split is not None
        pair_split_sha256 = sha256_file(args.pair_split)
        if pair_split_sha256 != community_pair_map.source_sha256["pair_split"]:
            raise ValueError("--pair-split differs from the typed community-pair map")
        asset_sha256["pair_split"] = pair_split_sha256
    if report_path is not None:
        asset_sha256["report"] = sha256_file(report_path)
    else:
        asset_sha256["report"] = hashlib.sha256(report.encode("utf-8")).hexdigest()
    if args.backend == "local":
        adapter_manifest = getattr(args, "adapter_manifest", None)
        if adapter_manifest is None:
            assert args.adapter is not None
            adapter_manifest = args.adapter / "attackweaver_training_manifest.json"
        asset_sha256["lora_training_manifest"] = sha256_file(adapter_manifest)
    elif args.backend == "local-base":
        assert args.base_model_config is not None
        asset_sha256["base_model_config"] = sha256_file(args.base_model_config)
    elif args.backend == "openai":
        model = backend.model
        asset_sha256["reasoning_model_coordinate"] = hashlib.sha256(
            model.encode("utf-8")
        ).hexdigest()
        if args.remote_config is not None:
            asset_sha256["remote_backend_config"] = sha256_file(args.remote_config)
    if args.node_attributes is not None:
        asset_sha256["node_attributes"] = sha256_file(args.node_attributes)
    pipeline = AttackWeaverPipeline(
        embedder=embedder,
        matcher=matcher,
        partition_config=PartitionConfig(seed=args.seed, gamma=args.gamma),
        reasoning_config=ReasoningConfig(
            top_k=args.top_k, max_depth=args.max_depth
        ),
        reasoning_backend=backend,
        graph_build_config=graph_config,
        simplification_config=simplification_config,
        **({} if partitioner is None else {"partitioner": partitioner}),
        **({} if match_executor is None else {"match_executor": match_executor}),
        reasoning_input_transform=reasoning_input_transform,
        reasoning_enabled=reasoning_enabled,
        tensorizer_factory=tensorizer_factory,
        embedding_config_override=embedding_config_override,
        asset_sha256=asset_sha256,
        external_inline_event_limit=args.external_inline_event_limit,
        external_candidate_limit=args.external_candidate_limit,
    )
    policy = ResourcePolicy(
        host=args.host_memory_policy,
        gpu=args.gpu_memory_policy,
        nvidia_smi=args.nvidia_smi_policy,
        poll_interval_seconds=args.memory_poll_interval,
        cuda_device=args.cuda_device,
        nvidia_smi_binary=args.nvidia_smi_binary,
    )
    stage_resources = StageResourceBook(policy)
    result = pipeline.hunt(
        report,
        query_graph,
        events,
        node_attributes=node_attributes,
        stage_resource_book=stage_resources,
        required_reviewed_query=(
            query_artifact if require_reviewed_query_containment else None
        ),
    )
    payload = _hunt_payload(result)
    payload["seed_provenance"] = {
        "execution_seed": args.seed,
        "matcher_training_seed": (
            None
            if matcher_seed_binding is None
            else matcher_seed_binding.training_seed
        ),
        "reasoner_training_seed": reasoner_training_seed,
        "semantics": {
            "matcher": (
                "legacy_unverified_checkpoint"
                if matcher_seed_binding is None
                else "deterministic_inference_from_seeded_checkpoint"
            ),
            "partition": "execution_seeded",
            "reasoner": (
                "seeded_adapter"
                if reasoner_training_seed is not None
                else (
                    "remote_provider_best_effort_seed_hint_not_determinism_guarantee"
                    if args.backend == "openai"
                    else "fixed_untrained_backend"
                )
            ),
        },
    }
    payload["resources"] = stage_resources.aggregate_snapshot(
        result.stage_seconds["total"]
    ).to_dict()
    usage = getattr(backend, "usage", None)
    if usage is not None:
        payload["llm_usage"] = asdict(usage)
        payload["llm_usage"].setdefault("estimated_cost_usd", 0.0)
    else:
        payload["llm_usage"] = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "latency_seconds": 0.0,
            "estimated_cost_usd": 0.0,
        }
    usage_trace_records = tuple(
        getattr(backend, "usage_trace_records", tuple())
    )
    payload["llm_usage_sources"] = [
        dict(record.to_dict()) for record in usage_trace_records
    ]
    if (
        args.backend == "openai"
        and payload["llm_usage"]["calls"]
        and not usage_trace_records
    ):
        raise ValueError(
            "OpenAI paper execution requires --llm-usage-trace-dir for "
            "request/response provenance"
        )
    if usage_trace_records:
        aggregate = aggregate_usage_trace_records(
            usage_trace_records,
            expected_provider_seed=(
                args.seed if args.backend == "openai" else None
            ),
        )
        if (
            aggregate.calls != payload["llm_usage"]["calls"]
            or aggregate.prompt_tokens != payload["llm_usage"]["prompt_tokens"]
            or aggregate.completion_tokens
            != payload["llm_usage"]["completion_tokens"]
            or aggregate.total_tokens != payload["llm_usage"]["total_tokens"]
        ):
            raise ValueError(
                "LLM usage counters differ from replayed per-call trace sources"
            )
        payload["llm_usage_trace_aggregate"] = dict(aggregate.to_dict())
    else:
        payload["llm_usage_trace_aggregate"] = None
    if ground_truth is not None:
        assert community_pair_map is not None
        prediction = prediction_from_hunt(
            result,
            ground_truth,
            checkpoint_sha256=asset_sha256["matching_checkpoint"],
            community_pair_map=community_pair_map,
            graph_pairs_path=args.graph_pairs,
            pair_split_path=args.pair_split,
        )
        payload["prediction"] = prediction.to_dict()
        if args.prediction_output is not None:
            args.prediction_output.parent.mkdir(parents=True, exist_ok=True)
            args.prediction_output.write_text(
                prediction.to_json() + "\n",
                encoding="utf-8",
            )
    _write_or_print(payload, args.output)
    return 0


def _run_verify_query(args: argparse.Namespace) -> int:
    artifact = QueryGraphArtifact.from_json(args.artifact.read_text(encoding="utf-8"))
    payload = {
        "artifact_id": artifact.artifact_id,
        "artifact_sha256": artifact.artifact_sha256,
        "graph_sha256": artifact.graph_sha256,
        "consensus_sha256": artifact.consensus_sha256,
        "reviewers": [review.reviewer_id for review in artifact.reviews],
        "node_count": len(artifact.graph.nodes),
        "edge_count": len(artifact.graph.edges),
    }
    _write_or_print(payload, args.output)
    return 0


def _run_verify_query_bundle(args: argparse.Namespace) -> int:
    verification = verify_query_review_bundle(
        args.manifest,
        repository_root=args.repository_root,
        artifact_root=args.artifact_root,
    )
    _write_canonical_json_atomic(verification.to_dict(), args.output)
    return 0


def _load_run_records(path: Path) -> tuple[RunRecord, ...]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid run-record JSON: {exc}") from exc
    if isinstance(payload, Mapping):
        payload = payload.get("records", payload.get("runs"))
    if not isinstance(payload, list):
        raise ValueError(
            "run-record JSON must be a list or contain a records/runs list"
        )
    try:
        return tuple(
            RunRecord.from_dict(row)
            if isinstance(row, Mapping) and "schema_version" in row
            else RunRecord(**row)
            for row in payload
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid run record: {exc}") from exc


def _run_summarize(args: argparse.Namespace) -> int:
    records = _load_run_records(args.runs)
    plan = FiveRunPlan(tuple(record.seed for record in records))  # type: ignore[arg-type]
    summary = aggregate_five_runs(plan, records)
    if args.output_dir is not None:
        export_json(summary, args.output_dir / "five-run-summary.json")
        export_csv(summary, args.output_dir / "five-run-summary.csv")
        export_latex(summary, args.output_dir / "five-run-summary.tex")
        export_website_json(summary, args.output_dir / "five-run-summary.website.json")
    print(json.dumps(summary.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_evaluate_scenario(args: argparse.Namespace) -> int:
    ground_truth = GroundTruthArtifact.from_json(
        args.ground_truth.read_text(encoding="utf-8")
    )
    prediction = PredictionArtifact.from_json(
        args.prediction.read_text(encoding="utf-8")
    )
    manifest = evaluate_scenario(ground_truth, prediction)
    _write_or_print(manifest.to_dict(), args.output)
    return 0


def _run_catalog_ground_truth(args: argparse.Namespace) -> int:
    catalog = build_annotation_catalog(args.source_root)
    jsonl_path, manifest_path = write_annotation_catalog(catalog, args.output_dir)
    payload = catalog.to_dict()
    payload["annotations_path"] = str(jsonl_path)
    payload["manifest_path"] = str(manifest_path)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _optional_bool_mapping(path: Optional[Path], name: str):
    if path is None:
        return None
    payload = _read_json_object(path)
    if not all(isinstance(key, str) and isinstance(value, bool) for key, value in payload.items()):
        raise ValueError(f"{name} must map string IDs to JSON booleans")
    return payload


def _run_materialize_ground_truth(args: argparse.Namespace) -> int:
    annotations = load_annotation_jsonl(args.annotations)
    selected = [row for row in annotations if row.scenario_id == args.scenario_id]
    if len(selected) != 1:
        raise ValueError(
            f"scenario_id must select exactly one annotation; matches={len(selected)}"
        )
    graph = _load_canonical_graph(args.graph)
    artifact = materialize_ground_truth(
        selected[0],
        graph,
        dataset_sha256=args.dataset_sha256,
        graph_pair_labels=_optional_bool_mapping(
            args.graph_pair_labels, "graph-pair labels"
        ),
        edge_labels=_optional_bool_mapping(args.edge_labels, "edge labels"),
    )
    if args.output is None:
        print(artifact.to_json())
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(artifact.to_json() + "\n", encoding="utf-8")
    return 0


def _reviewed_projection_annotation(
    registry,
    scenario_id: str,
    path: Optional[Path],
    repository_root: Path,
):
    matches = [row for row in registry.scenarios if row.scenario_id == scenario_id]
    if len(matches) != 1:
        raise ValueError(
            f"scenario_id must select one paper scenario; matches={len(matches)}"
        )
    projection = matches[0].reviewed_subscenario_projection
    if projection is None:
        raise ValueError("scenario_id does not use reviewed-subscenario materialization")
    parent = projection.parent_source_csv
    if parent is None:
        return None
    canonical_path = (
        Path(repository_root).resolve()
        / Path(registry.annotation_catalog.manifest_path).parent
        / "attack_node_annotations.jsonl"
    )
    canonical = [
        row
        for row in load_annotation_jsonl(canonical_path)
        if row.relative_path == parent.relative_path
    ]
    if len(canonical) != 1:
        raise ValueError(
            "released annotation catalog must contain exactly one projection parent; "
            f"relative_path={parent.relative_path!r}, matches={len(canonical)}"
        )
    if path is None:
        return canonical[0]
    supplied = [
        row
        for row in load_annotation_jsonl(path)
        if row.relative_path == parent.relative_path
    ]
    if len(supplied) != 1:
        raise ValueError(
            "--annotations must contain exactly one projection parent record; "
            f"relative_path={parent.relative_path!r}, matches={len(supplied)}"
        )
    if supplied[0].to_dict() != canonical[0].to_dict():
        raise ValueError(
            "--annotations projection parent differs from the released catalog"
        )
    return canonical[0]


def _run_build_reviewed_candidate_domain(args: argparse.Namespace) -> int:
    registry = load_scenario_registry(
        args.registry,
        repository_root=args.repository_root,
    )
    annotation = _reviewed_projection_annotation(
        registry, args.scenario_id, args.annotations, args.repository_root
    )
    graph = _load_canonical_graph(args.graph)
    candidate_graph = _load_canonical_graph(args.candidate_graph)
    artifact = build_reviewed_candidate_domain(
        registry,
        args.scenario_id,
        annotation=annotation,
        graph=graph,
        dataset_sha256=args.dataset_sha256,
        node_ids=(node.id for node in candidate_graph.nodes),
        edges=candidate_graph.triples,
    )
    _write_canonical_json_atomic(artifact.to_dict(), args.output)
    return 0


def _run_materialize_reviewed_ground_truth(args: argparse.Namespace) -> int:
    registry = load_scenario_registry(
        args.registry,
        repository_root=args.repository_root,
    )
    annotation = _reviewed_projection_annotation(
        registry, args.scenario_id, args.annotations, args.repository_root
    )
    candidate_domain = CandidateDomainArtifact.from_dict(
        _read_json_object(args.candidate_domain)
    )
    query_artifact = QueryGraphArtifact.from_json(
        args.query_artifact.read_text(encoding="utf-8")
    )
    graph = _load_canonical_graph(args.graph)
    artifact = materialize_reviewed_subscenario_ground_truth(
        registry,
        args.scenario_id,
        annotation=annotation,
        candidate_domain=candidate_domain,
        query_graph_artifact=query_artifact,
        graph=graph,
        dataset_sha256=args.dataset_sha256,
        graph_pair_labels=_optional_bool_mapping(
            args.graph_pair_labels, "graph-pair labels"
        ),
        edge_labels=_optional_bool_mapping(args.edge_labels, "edge labels"),
    )
    _write_canonical_json_atomic(artifact.to_dict(), args.output)
    return 0


def _run_validate_release_readiness(args: argparse.Namespace) -> int:
    report = validate_release_readiness(
        repository_root=args.repository_root,
        artifact_root=args.artifact_root,
        graph_pairs_path=args.graph_pairs,
        pair_split_path=args.pair_split,
        query_bundle_path=args.query_bundle,
        paper_suite_plan_path=args.paper_suite_plan,
        paper_suite_ledger_path=args.paper_suite_ledger,
        evidence_bundle_path=args.evidence_bundle,
        expected_bundle_sha256=args.expected_bundle_sha256,
    )
    _write_canonical_json_atomic(report.to_dict(), args.output)
    return 0


def _run_aggregate_scenarios(args: argparse.Namespace) -> int:
    scenarios, _, evaluation_file_sha256 = load_scenario_jsonl_bound(
        args.evaluations
    )
    evidence, evidence_file_sha256 = _read_stable_strict_json_object(
        args.execution_evidence,
        name="execution evidence",
    )
    provenance = verify_producer_provenance(evidence)
    evidence_after, evidence_file_sha256_after = _read_stable_strict_json_object(
        args.execution_evidence,
        name="execution evidence",
    )
    if (
        evidence_file_sha256_after != evidence_file_sha256
        or evidence_after != evidence
    ):
        raise ValueError("execution evidence changed during provenance verification")

    raw_sources = provenance["sources"]
    if not isinstance(raw_sources, tuple):
        raise TypeError("verified producer provenance sources are invalid")
    ground_truth_by_scenario: dict[str, GroundTruthArtifact] = {}
    prediction_by_scenario: dict[str, PredictionArtifact] = {}
    infrastructure_hashes: dict[str, str] = {}
    execution_record: Optional[dict[str, object]] = None
    for raw_source in raw_sources:
        if not isinstance(raw_source, Mapping):
            raise TypeError("verified producer provenance source is invalid")
        role = raw_source["role"]
        path = Path(str(raw_source["path"]))
        expected_digest = str(raw_source["file_sha256"])
        payload, digest = _read_stable_strict_json_object(
            path,
            name=f"producer source {role!r}",
            expected_sha256=expected_digest,
        )
        if role == "domain":
            infrastructure_hashes["observation_domain_file"] = digest
        elif role == "execution_record":
            infrastructure_hashes["execution_record_file"] = digest
            execution_record = payload
        elif role == "execution_trace":
            infrastructure_hashes["execution_trace_file"] = digest
        elif isinstance(role, str) and role.startswith("ground_truth:"):
            artifact = GroundTruthArtifact.from_dict(payload)
            previous = ground_truth_by_scenario.get(artifact.scenario_id)
            if previous is not None and previous != artifact:
                raise ValueError(
                    "producer sources bind distinct ground truths to one scenario"
                )
            ground_truth_by_scenario[artifact.scenario_id] = artifact
        elif isinstance(role, str) and role.startswith("prediction:"):
            artifact = PredictionArtifact.from_dict(payload)
            if artifact.scenario_id in prediction_by_scenario:
                raise ValueError(
                    "producer sources bind multiple predictions to one scenario"
                )
            prediction_by_scenario[artifact.scenario_id] = artifact

    required_infrastructure = {
        "execution_record_file",
        "execution_trace_file",
        "observation_domain_file",
    }
    if set(infrastructure_hashes) != required_infrastructure:
        raise ValueError("producer provenance lacks required execution sources")
    if execution_record is None:  # pragma: no cover - guarded by the source set
        raise ValueError("producer provenance lacks its execution record")

    scenario_ids = {row.scenario_id for row in scenarios}
    domain = evidence.get("evaluation_domain")
    if not isinstance(domain, Mapping):
        raise TypeError("execution evidence evaluation_domain must be an object")
    domain_scenarios = domain.get("scenario_ids")
    if (
        not isinstance(domain_scenarios, list)
        or any(not isinstance(value, str) for value in domain_scenarios)
        or len(domain_scenarios) != len(set(domain_scenarios))
        or set(domain_scenarios) != scenario_ids
    ):
        raise ValueError(
            "execution evidence domain must cover the 26 evaluations exactly"
        )
    if set(ground_truth_by_scenario) != scenario_ids:
        raise ValueError(
            "producer ground-truth sources must cover the evaluations exactly"
        )
    if set(prediction_by_scenario) != scenario_ids:
        raise ValueError(
            "producer prediction sources must cover the evaluations exactly"
        )
    for supplied in scenarios:
        derived = evaluate_scenario(
            ground_truth_by_scenario[supplied.scenario_id],
            prediction_by_scenario[supplied.scenario_id],
        )
        if supplied.to_dict() != derived.to_dict():
            raise ValueError(
                f"scenario evaluation {supplied.scenario_id!r} differs from "
                "its producer-bound ground truth and prediction"
            )

    observations = evidence.get("observations")
    if not isinstance(observations, Mapping):
        raise TypeError("execution evidence observations must be an object")
    stage_seconds_value = observations.get("stage_seconds")
    stage_resources_value = observations.get("stage_resources")
    if (
        not isinstance(stage_seconds_value, Mapping)
        or not stage_seconds_value
        or not isinstance(stage_resources_value, Mapping)
        or set(stage_seconds_value) != set(stage_resources_value)
    ):
        raise ValueError(
            "producer stage time/resource observations must cover the same stages"
        )
    stage_seconds: dict[str, float] = {}
    resource_values: dict[str, list[int]] = {
        "host_peak_rss_bytes": [],
        "gpu_peak_allocated_bytes": [],
        "gpu_peak_reserved_bytes": [],
        "gpu_peak_nvidia_smi_bytes": [],
    }
    resource_keys = {
        "elapsed_seconds",
        "gpu_available",
        "gpu_peak_allocated_bytes",
        "gpu_peak_nvidia_smi_bytes",
        "gpu_peak_reserved_bytes",
        "host_available",
        "host_peak_rss_bytes",
        "notices",
        "nvidia_smi_available",
    }
    for stage, raw_seconds in stage_seconds_value.items():
        if not isinstance(stage, str) or not stage.strip() or stage != stage.strip():
            raise ValueError("producer stage names must be non-empty normalized text")
        if isinstance(raw_seconds, bool) or not isinstance(raw_seconds, (int, float)):
            raise ValueError(f"producer stage_seconds.{stage} must be numeric")
        raw_snapshot = stage_resources_value[stage]
        if not isinstance(raw_snapshot, Mapping) or set(raw_snapshot) != resource_keys:
            raise ValueError(f"producer stage_resources.{stage} has invalid fields")
        notices = raw_snapshot["notices"]
        if not isinstance(notices, list) or any(
            not isinstance(notice, str) for notice in notices
        ):
            raise ValueError(f"producer stage_resources.{stage}.notices is invalid")
        snapshot = ResourceSnapshot(
            elapsed_seconds=raw_snapshot["elapsed_seconds"],
            host_peak_rss_bytes=raw_snapshot["host_peak_rss_bytes"],
            gpu_peak_allocated_bytes=raw_snapshot["gpu_peak_allocated_bytes"],
            gpu_peak_reserved_bytes=raw_snapshot["gpu_peak_reserved_bytes"],
            gpu_peak_nvidia_smi_bytes=raw_snapshot[
                "gpu_peak_nvidia_smi_bytes"
            ],
            host_available=raw_snapshot["host_available"],
            gpu_available=raw_snapshot["gpu_available"],
            nvidia_smi_available=raw_snapshot["nvidia_smi_available"],
            notices=tuple(notices),
        )
        seconds = float(raw_seconds)
        tolerance = max(1e-9, 1e-6 * max(seconds, snapshot.elapsed_seconds))
        if abs(seconds - snapshot.elapsed_seconds) > tolerance:
            raise ValueError(
                f"producer stage_resources.{stage}.elapsed_seconds differs "
                "from stage_seconds"
            )
        stage_seconds[stage] = seconds
        for resource_name in resource_values:
            measured = getattr(snapshot, resource_name)
            if measured is not None:
                resource_values[resource_name].append(measured)

    llm_policy = domain.get("llm_policy")
    if not isinstance(llm_policy, Mapping):
        raise TypeError("execution evidence llm_policy must be an object")
    llm_calls_value = observations.get("llm_calls")
    llm_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    estimated_cost_usd = 0.0
    if llm_calls_value is None:
        if llm_policy.get("required") is not False:
            raise ValueError("required LLM evidence cannot use null llm_calls")
    else:
        if llm_policy.get("required") is not True:
            raise ValueError("non-LLM evidence cannot contain llm_calls")
        if not isinstance(llm_calls_value, list) or not llm_calls_value:
            raise ValueError("producer llm_calls must be a non-empty array")
        prompt_rate = llm_policy.get("prompt_cost_per_million_usd")
        completion_rate = llm_policy.get("completion_cost_per_million_usd")
        if (
            isinstance(prompt_rate, bool)
            or not isinstance(prompt_rate, (int, float))
            or isinstance(completion_rate, bool)
            or not isinstance(completion_rate, (int, float))
        ):
            raise ValueError("producer LLM pricing rates must be numeric")
        call_ids = set()
        for index, call in enumerate(llm_calls_value):
            if not isinstance(call, Mapping) or set(call) != {
                "call_id",
                "completion_tokens",
                "prompt_tokens",
                "usage_source_sha256",
            }:
                raise ValueError(f"producer llm_calls[{index}] has invalid fields")
            call_id = call["call_id"]
            if not isinstance(call_id, str) or not call_id or call_id in call_ids:
                raise ValueError("producer llm_calls call IDs must be unique text")
            call_ids.add(call_id)
            for token_name in ("prompt_tokens", "completion_tokens"):
                token_value = call[token_name]
                if (
                    isinstance(token_value, bool)
                    or not isinstance(token_value, int)
                    or token_value < 0
                ):
                    raise ValueError(
                        f"producer llm_calls[{index}].{token_name} is invalid"
                    )
            prompt_tokens += call["prompt_tokens"]
            completion_tokens += call["completion_tokens"]
        llm_calls = len(llm_calls_value)
        estimated_cost_usd = (
            prompt_tokens * float(prompt_rate)
            + completion_tokens * float(completion_rate)
        ) / 1_000_000.0

    perturbation_manifest_sha256 = execution_record.get(
        "perturbation_manifest_sha256"
    )
    if perturbation_manifest_sha256 is not None and (
        not isinstance(perturbation_manifest_sha256, str)
        or len(perturbation_manifest_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in perturbation_manifest_sha256
        )
    ):
        raise ValueError(
            "execution-record perturbation_manifest_sha256 must be null or SHA-256"
        )

    run_id = evidence.get("run_id")
    seed = evidence.get("seed")
    spec_sha256 = evidence.get("spec_sha256")
    if not isinstance(spec_sha256, str):
        raise ValueError("execution evidence spec_sha256 is invalid")
    record = MeasuredRunRecord(
        run_id=run_id,
        seed=seed,
        scenarios=scenarios,
        measurement_source_sha256={
            "evaluation_file": evaluation_file_sha256,
            "execution_evidence_file": evidence_file_sha256,
            "execution_record_file": infrastructure_hashes[
                "execution_record_file"
            ],
            "execution_spec": spec_sha256,
            "execution_trace_file": infrastructure_hashes[
                "execution_trace_file"
            ],
            "observation_domain_file": infrastructure_hashes[
                "observation_domain_file"
            ],
            "producer_manifest": str(provenance["manifest_sha256"]),
            "producer_manifest_file": str(
                provenance["manifest_file_sha256"]
            ),
        },
        stage_seconds=stage_seconds,
        host_peak_rss_bytes=max(resource_values["host_peak_rss_bytes"], default=None),
        gpu_peak_allocated_bytes=max(
            resource_values["gpu_peak_allocated_bytes"], default=None
        ),
        gpu_peak_reserved_bytes=max(
            resource_values["gpu_peak_reserved_bytes"], default=None
        ),
        gpu_peak_nvidia_smi_bytes=max(
            resource_values["gpu_peak_nvidia_smi_bytes"], default=None
        ),
        llm_calls=llm_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        estimated_cost_usd=estimated_cost_usd,
        perturbation_manifest_sha256=perturbation_manifest_sha256,
    )
    _write_canonical_json_atomic(record.to_dict(), args.output)
    return 0


def _experiment_inputs(args: argparse.Namespace):
    assets = _read_json_object(args.assets)
    budget = _read_json_object(args.backend_budget)
    evaluator = SubprocessExperimentEvaluator(
        (str(args.evaluator), *tuple(args.evaluator_arg)),
        timeout_seconds=args.evaluator_timeout,
    )
    evaluator_id = args.evaluator_id or args.evaluator.name
    return assets, budget, evaluator, evaluator_id


def _emit_experiment_ledger(ledger, args: argparse.Namespace) -> int:
    ledger.save_atomic(args.checkpoint)
    if args.long_output is not None and ledger.completed:
        _write_or_print(list(ledger.long_form_records()), args.long_output)
    payload = {
        "experiment": ledger.experiment,
        "completed": ledger.completed,
        "completed_points": len(ledger.artifacts),
        "total_points": len(ledger.specifications),
        "pending_run_ids": [spec.run_id for spec in ledger.pending_specs],
        "plan_sha256": ledger.plan_sha256,
        "ledger_sha256": ledger.ledger_sha256,
        "checkpoint": str(args.checkpoint),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_rq3_experiment(args: argparse.Namespace) -> int:
    assets, budget, evaluator, evaluator_id = _experiment_inputs(args)
    ledger = run_rq3(
        evaluator,
        dataset_id=args.dataset_id,
        asset_sha256=assets,
        seed=args.seed,
        backend_budget=budget,
        evaluator_id=evaluator_id,
        evaluator_sha256=evaluator.identity_sha256,
        checkpoint_path=args.checkpoint,
        max_runs=args.max_runs,
    )
    return _emit_experiment_ledger(ledger, args)


def _run_rq4_experiment(args: argparse.Namespace) -> int:
    assets, budget, evaluator, evaluator_id = _experiment_inputs(args)
    ledger = run_rq4(
        evaluator,
        args.paper_config,
        asset_sha256=assets,
        backend_budget=budget,
        evaluator_id=evaluator_id,
        evaluator_sha256=evaluator.identity_sha256,
        dataset_id=args.dataset_id,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
        max_runs=args.max_runs,
    )
    return _emit_experiment_ledger(ledger, args)


def _run_train_baseline(args: argparse.Namespace) -> int:
    baseline_config = load_baseline_config(args.baseline_config)
    training_config = load_baseline_training_config(args.training_config)
    if args.seed is not None:
        baseline_config = replace(baseline_config, seed=args.seed)
        training_config = replace(training_config, seed=args.seed)
    if args.device is not None:
        training_config = replace(training_config, device=args.device)
    run = train_baseline_from_pairs(
        pair_jsonl_path=args.pairs,
        split_manifest_path=args.split,
        transe_checkpoint_path=args.transe,
        baseline_config=baseline_config,
        training_config=training_config,
        report_embeddings_path=args.report_embeddings,
        resume_from=args.resume_from,
        resume_manifest_path=args.resume_manifest,
        checkpoint_path=args.checkpoint,
        checkpoint_manifest_path=args.manifest,
        max_steps=args.max_steps,
    )
    manifest = run.checkpoint_manifest
    payload = {
        "method": baseline_config.method,
        "start_step": run.summary.start_step,
        "final_step": run.summary.final_step,
        "last_loss": (
            None
            if run.summary.last_result is None
            else run.summary.last_result.loss
        ),
        "checkpoint": str(args.checkpoint),
        "manifest": (
            str(args.manifest)
            if args.manifest is not None
            else str(args.checkpoint) + ".manifest.json"
        ),
        "checkpoint_manifest_sha256": (
            None if manifest is None else manifest.manifest_sha256
        ),
        "completion_status": (
            None if manifest is None else manifest.completion_status
        ),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_predict_baseline(args: argparse.Namespace) -> int:
    stage_resources = None
    if args.measure_stages:
        stage_resources = StageResourceBook(
            ResourcePolicy(
                host=args.host_memory_policy,
                gpu=args.gpu_memory_policy,
                nvidia_smi=args.nvidia_smi_policy,
                poll_interval_seconds=args.memory_poll_interval,
                cuda_device=args.cuda_device,
                nvidia_smi_binary=args.nvidia_smi_binary,
            )
        )
    artifact = predict_baseline_from_pairs(
        pair_jsonl_path=args.pairs,
        split_manifest_path=args.split,
        transe_checkpoint_path=args.transe,
        baseline_checkpoint_path=args.checkpoint,
        baseline_checkpoint_manifest_path=args.manifest,
        report_embeddings_path=args.report_embeddings,
        partition=args.partition,
        batch_size=args.batch_size,
        device=args.device,
        require_paper_complete_checkpoint=args.require_paper_complete_checkpoint,
        stage_resource_book=stage_resources,
        execution_seed=args.seed,
        scenario_ground_truth_path=args.scenario_ground_truth,
        scenario_report_path=args.scenario_report,
        scenario_query_artifact_path=args.scenario_query_artifact,
        scenario_events_path=args.scenario_events,
        scenario_community_pair_map_path=args.scenario_community_pair_map,
    )
    _write_canonical_json_atomic(artifact.to_dict(), args.output)
    if args.metrics_output is not None:
        metrics = evaluate_baseline_predictions(artifact)
        _write_canonical_json_atomic(metrics.to_dict(), args.metrics_output)
    return 0


def _run_validate_scenarios(args: argparse.Namespace) -> int:
    registry = load_scenario_registry(
        args.registry,
        repository_root=args.repository_root,
    )
    plan = build_evaluation_plan(registry)
    payload = {
        "format_version": "attackweaver-scenario-evaluation-plan-v1",
        "paper_table": registry.paper_table,
        "scenario_count": len(plan),
        "direct_csv_count": sum(
            point.materialization_mode == "direct_csv" for point in plan
        ),
        "reviewed_subscenario_projection_count": sum(
            point.materialization_mode == "reviewed_subscenario_projection"
            for point in plan
        ),
        "registry_sha256": registry.registry_sha256,
        "scenarios": [point.to_dict() for point in plan],
    }
    _write_or_print(payload, args.output)
    return 0


def _run_plan_paper_suite(args: argparse.Namespace) -> int:
    plan = build_paper_suite_plan(args.repository_root)
    _write_canonical_json_atomic(plan.to_dict(), args.output)
    return 0


def _run_describe_paper_point_assets(args: argparse.Namespace) -> int:
    requirements = describe_asset_requirements(args.plan)
    _write_canonical_json_atomic(requirements, args.output)
    return 0


def _run_seal_paper_point_asset_catalog(args: argparse.Namespace) -> int:
    catalog = seal_asset_catalog(
        args.plan,
        args.layout,
        asset_root=args.asset_root,
        output_path=args.output,
        model_seed_bundle_manifest=args.model_seed_bundle_manifest,
    )
    _print_canonical_object(
        {
            "asset_count": len(catalog["assets"]),
            "format_version": catalog["format_version"],
            "output": str(args.output.resolve()),
            "plan_sha256": catalog["plan_sha256"],
            "point_count": len(catalog["points"]),
        }
    )
    return 0


def _run_materialize_paper_point_recipes(args: argparse.Namespace) -> int:
    bundle = materialize_recipe_bundle(
        args.plan,
        args.catalog,
        repository_root=args.repository_root,
        asset_root=args.asset_root,
        output_dir=args.output_dir,
    )
    _print_canonical_object(
        {
            "bundle_sha256": bundle["bundle_sha256"],
            "format_version": bundle["format_version"],
            "output_dir": str(args.output_dir.resolve()),
            "plan_sha256": bundle["plan_sha256"],
            "recipe_count": bundle["recipe_count"],
        }
    )
    return 0


def _print_canonical_object(payload: Mapping[str, object]) -> None:
    print(
        json.dumps(
            dict(payload),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def _run_produce_raw_evidence(args: argparse.Namespace) -> int:
    result = write_raw_evidence(args.manifest, args.output)
    _print_canonical_object(result)
    return 0


def _run_adapt_baseline_prediction(args: argparse.Namespace) -> int:
    write_baseline_prediction_adapter(
        args.baseline,
        args.ground_truth,
        args.policy,
        args.output,
    )
    return 0


def _run_execute_paper_point(args: argparse.Namespace) -> int:
    result = execute_request(
        _request_from_stdin(), recipe_asset=args.recipe_asset
    )
    _print_canonical_object(result)
    return 0


def _run_build_first_party_routing(args: argparse.Namespace) -> int:
    routing = write_first_party_routing(args.plan, args.recipe_index, args.output)
    _print_canonical_object(
        {
            "output": str(args.output.resolve()),
            "plan_sha256": routing["plan_sha256"],
            "route_count": len(routing["routes"]),
        }
    )
    return 0


def _run_reproduce_paper(args: argparse.Namespace) -> int:
    if args.resume and (args.plan or args.dry_run):
        raise ValueError("--resume is available only for workflow execution")
    spec_path = (
        args.workspace_root / "reproduction-workflow.bound.json"
        if args.spec is None
        else args.spec
    )
    spec = load_workflow_spec(spec_path)
    runner = ReproductionWorkflowRunner(
        spec,
        repository_root=args.repository_root,
        workspace_root=args.workspace_root,
        state_path=args.state,
    )
    if args.plan:
        payload = runner.plan(check_files=False)
    elif args.dry_run:
        payload = runner.plan(check_files=True)
    else:
        payload = runner.run(resume=args.resume)
    _write_canonical_json_atomic(payload, args.output)
    return 0


def _run_bind_reproduction_workflow(args: argparse.Namespace) -> int:
    output = (
        args.workspace_root / "reproduction-workflow.bound.json"
        if args.output is None
        else args.output
    )
    binding = bind_workflow_file(
        args.template,
        repository_root=args.repository_root,
        workspace_root=args.workspace_root,
        output_path=output,
    )
    _write_canonical_json_atomic(binding.to_dict(output), None)
    return 0


def _run_paper_suite(args: argparse.Namespace) -> int:
    plan = load_verified_paper_suite_plan(args.plan, args.repository_root)
    evaluator = SubprocessPaperSuiteEvaluator(
        (str(args.evaluator), *tuple(args.evaluator_arg)),
        timeout_seconds=args.evaluator_timeout,
    )
    evaluator_id = args.evaluator_id or args.evaluator.name
    evaluator_sha256 = evaluator.identity_sha256
    if evaluator_id == CANONICAL_EVALUATOR_ID:
        validate_canonical_paper_suite_evaluator_command(
            evaluator.command, args.repository_root
        )
        evaluator_sha256 = canonical_paper_suite_evaluator_sha256(
            args.repository_root
        )
    ledger = run_paper_suite(
        plan,
        evaluator,
        evaluator_id=evaluator_id,
        evaluator_sha256=evaluator_sha256,
        checkpoint_path=args.checkpoint,
        max_runs=args.max_runs,
    )
    if args.long_output is not None:
        _write_canonical_json_atomic(list(ledger.long_form_records()), args.long_output)
    payload = {
        "checkpoint": str(args.checkpoint),
        "completed": ledger.completed,
        "completed_points": len(ledger.artifacts),
        "evaluator_id": ledger.evaluator_id,
        "evaluator_sha256": ledger.evaluator_sha256,
        "ledger_sha256": ledger.ledger_sha256,
        "long_output": None if args.long_output is None else str(args.long_output),
        "next_run_id": (
            None if not ledger.pending_specs else ledger.pending_specs[0].point.run_id
        ),
        "plan_sha256": ledger.plan_sha256,
        "total_points": len(ledger.specifications),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _optional_identifier_list(path: Optional[Path]) -> Optional[tuple[str, ...]]:
    if path is None:
        return None
    try:
        identifiers = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid identifier JSON: {exc}") from exc
    if not isinstance(identifiers, list) or not all(
        isinstance(identifier, str) and identifier for identifier in identifiers
    ):
        raise ValueError("identifier file must be a JSON string array")
    return tuple(identifiers)


def _run_apply_benign_camouflage(args: argparse.Namespace) -> int:
    eligible = _optional_identifier_list(args.eligible_edge_ids)
    if args.provenance_graph is not None:
        if (
            args.benign_graph is None
            or args.benign_events is not None
            or args.events_output is not None
            or args.ground_truth is not None
            or args.benign_ground_truth is not None
        ):
            raise ValueError(
                "graph camouflage requires --benign-graph and forbids event/ground-truth options"
            )
        provenance = _load_canonical_graph(args.provenance_graph)
        benign = _load_canonical_graph(args.benign_graph)
        population = graph_edge_identifiers(benign) if eligible is None else eligible
        manifest = benign_camouflage_manifest(
            population, percentage=args.percentage, seed=args.seed
        )
        result = apply_benign_camouflage(
            provenance,
            benign,
            manifest,
            eligible_edge_ids=eligible,
        )
        _write_or_print(result.to_dict(), args.output)
        return 0

    if (
        args.provenance_events is None
        or args.benign_events is None
        or args.events_output is None
        or args.output is None
        or args.benign_graph is not None
        or args.ground_truth is None
        or args.benign_ground_truth is None
    ):
        raise ValueError(
            "event camouflage requires --provenance-events, --benign-events, "
            "--ground-truth, --benign-ground-truth, --events-output, and --output"
        )
    if eligible is not None:
        raise ValueError(
            "paper event camouflage derives the complete benign candidate pool; "
            "--eligible-edge-ids is available only for generic graph mode"
        )
    if args.events_output.resolve() == args.output.resolve():
        raise ValueError("event JSONL and perturbation artifact outputs must differ")
    provenance_events = _load_events(args.provenance_events)
    benign_events = _load_events(args.benign_events)
    provenance_ids = {event.event_id for event in provenance_events}
    benign_by_id = {event.event_id: event for event in benign_events}
    overlap = provenance_ids.intersection(benign_by_id)
    if overlap:
        raise ValueError("benign event IDs must be disjoint from provenance event IDs")
    default_direction = (
        None
        if args.default_direction is None
        else CausalDirection(args.default_direction)
    )
    graph_config = GraphBuildConfig(
        prune_self_loops=False,
        default_direction=default_direction,
    )
    benign_ground_truth, benign_truth_event_ids = load_benign_ground_truth(
        args.benign_ground_truth,
        events_path=args.benign_events,
        graph_build_config=graph_config,
    )
    node_attributes = None
    if args.node_attributes is not None:
        raw_attributes = _read_json_object(args.node_attributes)
        if not all(isinstance(value, Mapping) for value in raw_attributes.values()):
            raise ValueError("node-attributes JSON values must be objects")
        node_attributes = raw_attributes
    if args.disable_simplification:
        simplification_config = None
    elif args.simplification_config is None:
        simplification_config = SimplificationConfig(
            maintenance_relations=frozenset(args.maintenance_relation)
        )
    else:
        simplification_config = _simplification_config_from_json(
            args.simplification_config,
            args.maintenance_relation,
        )
    provenance_evidence = build_grounded_graph(provenance_events, graph_config)
    benign_evidence = build_grounded_graph(benign_events, graph_config)
    ground_truth = GroundTruthArtifact.from_json(
        args.ground_truth.read_text(encoding="utf-8")
    )
    reference_attack_edges = _reviewed_attack_edge_ids(
        provenance_evidence, ground_truth
    )
    partition_config = PartitionConfig(
        seed=args.seed,
        gamma=args.gamma,
        base_weight=args.base_weight,
    )
    if simplification_config is None:
        parent_partition_evidence = provenance_evidence
        simplification_payload = {"config": None, "enabled": False}
    else:
        parent_partition_evidence, _parent_simplification = simplify_grounded_graph(
            provenance_evidence,
            simplification_config,
            node_attributes=node_attributes,
        )
        simplification_payload = {
            "config": simplification_config.to_dict(),
            "enabled": True,
        }
    parent_partition = partition_graph(
        parent_partition_evidence.graph,
        partition_config,
    )
    parent_community_by_node = {
        node_id: community_id
        for community_id, nodes in enumerate(parent_partition.communities)
        for node_id in nodes
    }
    candidate_edges, population = derive_attack_neighborhood_camouflage_pool(
        provenance_evidence.graph,
        benign_evidence.graph,
        attack_node_ids=ground_truth.attack_node_ids,
        reference_attack_edge_ids=reference_attack_edges,
        seed=args.seed,
        community_by_node=parent_community_by_node,
    )
    benign_edge_events = {
        canonical_edge_identifier(edge): event_ids
        for edge, event_ids in zip(
            benign_evidence.graph.edges, benign_evidence.edge_event_ids
        )
    }
    manifest = benign_camouflage_manifest(
        population, percentage=args.percentage, seed=args.seed
    )
    graph_result = apply_benign_camouflage(
        provenance_evidence.graph,
        benign_evidence.graph,
        manifest,
        eligible_edge_ids=population,
        attack_node_ids=ground_truth.attack_node_ids,
        reference_attack_edge_ids=reference_attack_edges,
    )
    selected_edge_events = {
        edge_id: list(benign_edge_events[edge_id])
        for edge_id in manifest.selected_ids
    }
    selected_event_ids = tuple(
        sorted(
            event_id
            for event_ids in selected_edge_events.values()
            for event_id in event_ids
        )
    )
    if any(
        benign_ground_truth.edge_labels.get(event_id) is not False
        for event_id in selected_event_ids
    ) or not set(selected_event_ids).issubset(benign_truth_event_ids):
        raise ValueError(
            "selected camouflage events lack independent all-benign labels"
        )
    selected = tuple(benign_by_id[event_id] for event_id in selected_event_ids)
    result_events = tuple(provenance_events) + selected
    _write_event_jsonl_atomic(result_events, args.events_output)
    rebuilt_result = build_grounded_graph(result_events, graph_config)
    if canonical_graph_dict(rebuilt_result.graph) != canonical_graph_dict(
        graph_result.result_graph
    ):
        raise ValueError("selected benign events do not reproduce the graph application")
    if simplification_config is None:
        result_partition_evidence = rebuilt_result
    else:
        result_partition_evidence, _result_simplification = simplify_grounded_graph(
            rebuilt_result,
            simplification_config,
            node_attributes=node_attributes,
        )
    if (
        canonical_graph_sha256(parent_partition_evidence.graph)
        == canonical_graph_sha256(result_partition_evidence.graph)
    ):
        raise ValueError("camouflage did not survive the runtime simplification policy")
    result_partition = partition_graph(
        result_partition_evidence.graph,
        partition_config,
    )
    unsigned = {
        "actual_edges_added": graph_result.actual_edges_added,
        "actual_edges_removed": graph_result.actual_edges_removed,
        "actual_nodes_added": graph_result.actual_nodes_added,
        "actual_nodes_removed": graph_result.actual_nodes_removed,
        "attack_node_ids": sorted(ground_truth.attack_node_ids),
        "benign_events_sha256": sha256_file(args.benign_events),
        "benign_ground_truth_artifact_sha256": (
            benign_ground_truth.artifact_sha256
        ),
        "benign_ground_truth_sha256": sha256_file(args.benign_ground_truth),
        "candidate_edge_ids": list(candidate_edges),
        "eligible_edge_ids": sorted(population),
        "format_version": _EVENT_PERTURBATION_VERSION,
        "graph_build_config": {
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
        "ground_truth_sha256": ground_truth.artifact_sha256,
        "manifest": manifest.to_dict(),
        "node_attributes_sha256": (
            None
            if args.node_attributes is None
            else sha256_file(args.node_attributes)
        ),
        "parent_event_count": len(provenance_events),
        "parent_graph_sha256": graph_result.parent_graph_sha256,
        "parent_runtime_graph_sha256": canonical_graph_sha256(
            parent_partition_evidence.graph
        ),
        "parent_partition_sha256": _partition_membership_sha256(parent_partition),
        "partition_config": asdict(partition_config),
        "provenance_events_sha256": sha256_file(args.provenance_events),
        "reference_attack_edge_ids": list(reference_attack_edges),
        "result_event_count": len(result_events),
        "result_events_sha256": sha256_file(args.events_output),
        "result_graph_sha256": graph_result.result_graph_sha256,
        "result_runtime_graph_sha256": canonical_graph_sha256(
            result_partition_evidence.graph
        ),
        "result_partition_sha256": _partition_membership_sha256(result_partition),
        "selected_edge_event_ids": selected_edge_events,
        "selected_edge_ids": list(manifest.selected_ids),
        "selected_event_ids": list(selected_event_ids),
        "source_event_count": len(benign_events),
        "source_graph_sha256": graph_result.source_graph_sha256,
        "simplification": simplification_payload,
    }
    artifact = dict(unsigned)
    artifact["application_sha256"] = sha256_json(unsigned)
    _write_canonical_json_atomic(artifact, args.output)
    return 0


def _run_apply_ioc_dilution(args: argparse.Namespace) -> int:
    if args.query_artifact is not None:
        source = QueryGraphArtifact.from_json(
            args.query_artifact.read_text(encoding="utf-8")
        )
        graph = source.graph
    else:
        source = _load_canonical_graph(args.query_graph)
        graph = source
    eligible = _optional_identifier_list(args.eligible_edge_ids)
    population = graph_edge_identifiers(graph) if eligible is None else eligible
    manifest = ioc_dilution_manifest(
        population, percentage=args.percentage, seed=args.seed
    )
    result = apply_ioc_dilution(
        source,
        manifest,
        eligible_edge_ids=eligible,
    )
    _write_or_print(result.to_dict(), args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="attackweaver",
        description="Validate and run the AttackWeaver implementation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="run a no-network grounded toy example")
    demo.set_defaults(handler=_run_demo)

    reason = subparsers.add_parser("reason", help="reason over observed JSONL triples")
    reason.add_argument("--triples", type=Path, required=True)
    reason.add_argument("--report", required=True)
    reason.add_argument("--anchor", action="append", required=True)
    reason.add_argument("--required-relation", action="append", default=[])
    reason.set_defaults(handler=_run_reason)

    corpus = subparsers.add_parser(
        "validate-corpus", help="validate Alpaca JSONL and emit a SHA-256 manifest"
    )
    corpus.add_argument("corpus", type=Path)
    corpus.add_argument(
        "--allow-nonpaper-counts",
        action="store_true",
        help="validate an explicitly sized caller-selected corpus",
    )
    corpus.add_argument(
        "--evaluation-manifest",
        type=Path,
        help=(
            "JSON manifest of held-out source IDs and record SHA-256 values; "
            "non-empty hash lists require hashes on every corpus row"
        ),
    )
    corpus.set_defaults(handler=_run_validate_corpus)

    fetch_data = subparsers.add_parser(
        "fetch-public-data",
        help="fetch a commit-pinned evaluation source and emit its SHA-256 snapshot",
    )
    fetch_data.add_argument(
        "--registry",
        type=Path,
        default=Path("configs/public_datasets.json"),
    )
    fetch_data.add_argument(
        "--source",
        choices=("darpa-transparent-computing", "optc", "atlas"),
        required=True,
    )
    fetch_data.add_argument("--output-root", type=Path, required=True)
    fetch_data.set_defaults(handler=_run_fetch_public_data)

    build_corpus = subparsers.add_parser(
        "build-corpus", help="construct the complete 3,915-sample instruction corpus"
    )
    build_corpus.add_argument("--source-dir", type=Path, required=True)
    build_corpus.add_argument("--output-dir", type=Path, required=True)
    build_corpus.add_argument("--seed", type=int, default=2025)
    build_corpus.add_argument("--evaluation-manifest", type=Path)
    build_corpus.set_defaults(handler=_run_build_corpus)

    materialize_corpus_v2 = subparsers.add_parser(
        "materialize-corpus-v2",
        help=(
            "materialize a raw-log-grounded corpus with byte-, event-, edge-, "
            "path-, and evaluation-exclusion hashes"
        ),
    )
    materialize_corpus_v2.add_argument("--build-spec", type=Path, required=True)
    materialize_corpus_v2.add_argument(
        "--evaluation-manifest", type=Path, required=True
    )
    materialize_corpus_v2.add_argument("--output-dir", type=Path, required=True)
    materialize_corpus_v2.add_argument(
        "--allow-nonpaper-counts",
        action="store_true",
        help="materialize an explicitly sized caller-selected corpus",
    )
    materialize_corpus_v2.set_defaults(handler=_run_materialize_corpus_v2)

    validate_corpus_v2 = subparsers.add_parser(
        "validate-corpus-v2",
        help="revalidate a materialized raw-log-grounded corpus and hash sidecar",
    )
    validate_corpus_v2.add_argument("--corpus", type=Path, required=True)
    validate_corpus_v2.add_argument("--provenance", type=Path, required=True)
    validate_corpus_v2.add_argument("--manifest", type=Path, required=True)
    validate_corpus_v2.add_argument(
        "--manifest-sha256", type=Path, required=True
    )
    validate_corpus_v2.add_argument(
        "--evaluation-manifest", type=Path, required=True
    )
    validate_corpus_v2.add_argument(
        "--allow-nonpaper-counts",
        action="store_true",
        help="validate an explicitly sized caller-selected corpus",
    )
    validate_corpus_v2.set_defaults(handler=_run_validate_corpus_v2)

    ingest = subparsers.add_parser(
        "ingest", help="adapt DARPA CDM, ATLAS, or OpTC audit data to event JSONL"
    )
    ingest.add_argument("preset", choices=DatasetEventSchema.PRESET_NAMES)
    ingest.add_argument("--input", type=Path, required=True)
    ingest.add_argument("--output", type=Path, required=True)
    ingest.add_argument("--schema", type=Path)
    ingest.add_argument("--source-format", choices=("jsonl", "csv"))
    ingest.add_argument("--manifest", type=Path)
    ingest.set_defaults(handler=_run_ingest)

    release_ingest = subparsers.add_parser(
        "ingest-release",
        help="parse a paper dataset release into hash-bound pipeline event JSONL",
    )
    release_ingest.add_argument("dataset_id", choices=PAPER_DATASET_IDS)
    release_ingest.add_argument(
        "--registry",
        type=Path,
        default=Path("configs/dataset_releases.json"),
    )
    release_ingest.add_argument(
        "--input",
        dest="source_files",
        type=Path,
        action="append",
        required=True,
        help="exact raw source file; repeat for every file in the release slice",
    )
    release_ingest.add_argument("--source-root", type=Path)
    release_ingest.add_argument(
        "--slice",
        dest="slice_path",
        type=Path,
        help="JSON object with caller-supplied start/end/include/exclude fields",
    )
    release_ingest.add_argument("--output", type=Path, required=True)
    release_ingest.add_argument("--manifest", type=Path)
    release_ingest.set_defaults(handler=_run_ingest_release)

    build_graph = subparsers.add_parser(
        "build-graph", help="construct a canonical typed provenance graph"
    )
    build_graph.add_argument("--events", type=Path, required=True)
    build_graph.add_argument("--output", type=Path, required=True)
    build_graph.add_argument("--manifest", type=Path)
    build_graph.add_argument("--namespace", default="")
    build_graph.add_argument("--maintenance-relation", action="append", default=[])
    build_graph.add_argument("--keep-self-loops", action="store_true")
    build_graph.add_argument(
        "--default-direction",
        choices=[direction.value for direction in CausalDirection],
    )
    build_graph.set_defaults(handler=_run_build_graph)

    train_transe = subparsers.add_parser(
        "train-transe", help="fit and hash the paper-aligned TransE representation"
    )
    train_transe.add_argument(
        "--graph",
        type=Path,
        action="append",
        required=True,
        help="repeat for every unlabeled provenance/query graph in the run vocabulary",
    )
    train_transe.add_argument(
        "--query-artifact",
        type=Path,
        action="append",
        default=[],
        help="verified report query artifact; repeat for every paper scenario",
    )
    train_transe.add_argument(
        "--require-complete-paper-fit-scope",
        action="store_true",
        help="require the fixed eight provenance and 26 verified query inputs",
    )
    train_transe.add_argument("--config", type=Path, required=True)
    train_transe.add_argument("--output", type=Path, required=True)
    train_transe.add_argument("--manifest", type=Path)
    train_transe.add_argument("--seed", type=int)
    train_transe.add_argument("--device", default="cpu")
    train_transe.set_defaults(handler=_run_train_transe)

    benign_pair = subparsers.add_parser(
        "build-benign-pair",
        help="sample and typed-directed-VF2-label one benign graph pair",
    )
    benign_pair.add_argument("--pair-id", required=True)
    benign_pair.add_argument("--query-graph", type=Path, required=True)
    benign_pair.add_argument("--candidate-graph", type=Path, required=True)
    benign_pair.add_argument("--query-source-id", required=True)
    benign_pair.add_argument("--candidate-source-id", required=True)
    benign_pair.add_argument("--query-bfs-config", type=Path, required=True)
    benign_pair.add_argument("--candidate-bfs-config", type=Path, required=True)
    benign_pair.add_argument("--vf2-config", type=Path, required=True)
    benign_pair.add_argument("--output", type=Path)
    benign_pair.add_argument("--append", action="store_true")
    benign_pair.set_defaults(handler=_run_build_benign_pair)

    report_pair = subparsers.add_parser(
        "build-report-pair",
        help="construct one three-reviewer-grounded report graph pair",
    )
    report_pair.add_argument("--pair-id", required=True)
    report_pair.add_argument("--query-artifact", type=Path, required=True)
    report_pair.add_argument("--attack-graph", type=Path, required=True)
    report_pair.add_argument("--attack-source-id", required=True)
    report_pair.add_argument("--attack-source-sha256", required=True)
    report_pair.add_argument("--candidate-bfs-config", type=Path, required=True)
    report_pair.add_argument("--label-config", type=Path, required=True)
    report_pair.add_argument("--output", type=Path)
    report_pair.add_argument("--append", action="store_true")
    report_pair.set_defaults(handler=_run_build_report_pair)

    pair_split = subparsers.add_parser(
        "make-pair-split",
        help="bind explicit chronological train/validation/test pair membership",
    )
    pair_split.add_argument("--pairs", type=Path, required=True)
    pair_split.add_argument("--membership", type=Path, required=True)
    pair_split.add_argument("--output", type=Path, required=True)
    pair_split.set_defaults(handler=_run_make_pair_split)

    chronological_pair_split = subparsers.add_parser(
        "make-chronological-pair-split",
        help="derive and hash-bind the chronological 8:1:1 paper split",
    )
    chronological_pair_split.add_argument("--pairs", type=Path, required=True)
    chronological_pair_split.add_argument("--output", type=Path, required=True)
    chronological_pair_split.set_defaults(
        handler=_run_make_chronological_pair_split
    )

    train_matcher = subparsers.add_parser(
        "train-matcher",
        help="train the five-layer evidence-graph matcher for 500,000 steps",
    )
    train_matcher.add_argument("--pairs", type=Path, required=True)
    train_matcher.add_argument("--split", type=Path, required=True)
    train_matcher.add_argument("--transe", type=Path, required=True)
    train_matcher.add_argument("--config", type=Path, required=True)
    train_matcher.add_argument("--matcher-output", type=Path, required=True)
    train_matcher.add_argument("--joint-checkpoint", type=Path)
    train_matcher.add_argument("--manifest", type=Path)
    train_matcher.add_argument("--resume-from", type=Path)
    train_matcher.add_argument("--seed", type=int, default=2026)
    train_matcher.add_argument(
        "--sampling",
        choices=("without_replacement", "with_replacement"),
        default="without_replacement",
    )
    train_matcher.add_argument("--device", default="cpu")
    train_matcher.add_argument(
        "--max-steps",
        type=int,
        help="run one resumable scheduled segment; omit to complete 500,000 steps",
    )
    train_matcher.set_defaults(handler=_run_train_matcher)

    train_baseline = subparsers.add_parser(
        "train-baseline",
        help="train and checkpoint one paper comparison baseline",
    )
    train_baseline.add_argument("--pairs", type=Path, required=True)
    train_baseline.add_argument("--split", type=Path, required=True)
    train_baseline.add_argument("--transe", type=Path, required=True)
    train_baseline.add_argument("--baseline-config", type=Path, required=True)
    train_baseline.add_argument(
        "--training-config",
        type=Path,
        default=Path("configs/baselines/training.json"),
    )
    train_baseline.add_argument("--report-embeddings", type=Path)
    train_baseline.add_argument("--checkpoint", type=Path, required=True)
    train_baseline.add_argument("--manifest", type=Path)
    train_baseline.add_argument("--resume-from", type=Path)
    train_baseline.add_argument("--resume-manifest", type=Path)
    train_baseline.add_argument("--seed", type=int)
    train_baseline.add_argument("--device", choices=("cpu", "cuda"))
    train_baseline.add_argument(
        "--max-steps",
        type=int,
        help="run one resumable scheduled segment; omit to complete 500,000 steps",
    )
    train_baseline.set_defaults(handler=_run_train_baseline)

    predict_baseline = subparsers.add_parser(
        "predict-baseline",
        help="run and evaluate one verified paper baseline checkpoint",
    )
    predict_baseline.add_argument("--pairs", type=Path, required=True)
    predict_baseline.add_argument("--split", type=Path, required=True)
    predict_baseline.add_argument("--transe", type=Path, required=True)
    predict_baseline.add_argument("--checkpoint", type=Path, required=True)
    predict_baseline.add_argument("--manifest", type=Path)
    predict_baseline.add_argument("--report-embeddings", type=Path)
    predict_baseline.add_argument(
        "--seed",
        type=int,
        help="inference seed; must equal the hash-bound checkpoint training seed",
    )
    predict_baseline.add_argument("--scenario-ground-truth", type=Path)
    predict_baseline.add_argument("--scenario-report", type=Path)
    predict_baseline.add_argument("--scenario-query-artifact", type=Path)
    predict_baseline.add_argument("--scenario-events", type=Path)
    predict_baseline.add_argument("--scenario-community-pair-map", type=Path)
    predict_baseline.add_argument(
        "--partition",
        choices=("train", "validation", "test"),
        default="test",
    )
    predict_baseline.add_argument("--batch-size", type=int, default=20)
    predict_baseline.add_argument("--device", default="cpu")
    predict_baseline.add_argument(
        "--measure-stages",
        action="store_true",
        help="emit method-native RQ5 stage intervals and resource snapshots",
    )
    predict_baseline.add_argument(
        "--host-memory-policy",
        choices=("required", "optional", "disabled"),
        default="optional",
    )
    predict_baseline.add_argument(
        "--gpu-memory-policy",
        choices=("required", "optional", "disabled"),
        default="optional",
    )
    predict_baseline.add_argument(
        "--nvidia-smi-policy",
        choices=("required", "optional", "disabled"),
        default="optional",
    )
    predict_baseline.add_argument("--memory-poll-interval", type=float, default=0.05)
    predict_baseline.add_argument("--cuda-device")
    predict_baseline.add_argument("--nvidia-smi-binary", default="nvidia-smi")
    predict_baseline.add_argument("--output", type=Path, required=True)
    predict_baseline.add_argument("--metrics-output", type=Path)
    predict_baseline.add_argument(
        "--allow-configured-checkpoint",
        action="store_false",
        dest="require_paper_complete_checkpoint",
        help="accept a configured-complete checkpoint for bounded verification runs",
    )
    predict_baseline.set_defaults(
        handler=_run_predict_baseline,
        require_paper_complete_checkpoint=True,
    )

    predict_matcher = subparsers.add_parser(
        "predict-matcher",
        help="run the completed AttackWeaver matcher over one bound pair split",
    )
    predict_matcher.add_argument("--pairs", type=Path, required=True)
    predict_matcher.add_argument("--split", type=Path, required=True)
    predict_matcher.add_argument("--transe", type=Path, required=True)
    predict_matcher.add_argument("--matcher", type=Path, required=True)
    predict_matcher.add_argument("--matcher-manifest", type=Path)
    predict_matcher.add_argument(
        "--partition",
        choices=("train", "validation", "test"),
        default="test",
    )
    predict_matcher.add_argument("--batch-size", type=int, default=20)
    predict_matcher.add_argument("--device", default="cpu")
    predict_matcher.add_argument("--seed", type=int)
    predict_matcher.add_argument("--output", type=Path, required=True)
    predict_matcher.add_argument(
        "--allow-partial-matcher",
        action="store_false",
        dest="require_complete_matcher",
        help="accept a resumable matcher checkpoint before 500,000 steps",
    )
    predict_matcher.set_defaults(
        handler=_run_predict_matcher,
        require_complete_matcher=True,
    )

    adapt_matcher = subparsers.add_parser(
        "adapt-matcher-prediction",
        help="adapt measured matcher records to one reviewed family domain",
    )
    adapt_matcher.add_argument(
        "--matcher-prediction", type=Path, required=True
    )
    adapt_matcher.add_argument("--ground-truth", type=Path, required=True)
    adapt_matcher.add_argument("--policy", type=Path, required=True)
    adapt_matcher.add_argument("--output", type=Path, required=True)
    adapt_matcher.set_defaults(handler=_run_adapt_matcher_prediction)

    explain_split = subparsers.add_parser(
        "explain-split",
        help="explain every graph pair in a hash-bound RQ2 test split",
    )
    explain_split.add_argument(
        "--method",
        choices=("attackweaver", "gnnexplainer", "pgexplainer", "cgib"),
        required=True,
    )
    explain_split.add_argument("--pairs", type=Path, required=True)
    explain_split.add_argument("--split", type=Path, required=True)
    explain_split.add_argument("--transe", type=Path, required=True)
    explain_split.add_argument("--matcher", type=Path, required=True)
    explain_split.add_argument("--matcher-manifest", type=Path)
    explain_split.add_argument("--edge-labels", type=Path, required=True)
    explain_split.add_argument("--config", type=Path, required=True)
    explain_split.add_argument("--device", default="cpu")
    explain_split.add_argument("--seed", type=int)
    explain_split.add_argument("--output-dir", type=Path, required=True)
    explain_split.add_argument(
        "--allow-partial-matcher",
        action="store_false",
        dest="require_complete_matcher",
        help="accept a resumable matcher checkpoint before 500,000 steps",
    )
    explain_split.set_defaults(
        handler=_run_explain_split,
        require_complete_matcher=True,
    )

    explain_pair = subparsers.add_parser(
        "explain-pair",
        help="run a hash-bound RQ2 edge explainer on one graph pair",
    )
    explain_pair.add_argument(
        "--method",
        choices=("attackweaver", "gnnexplainer", "pgexplainer", "cgib"),
        required=True,
    )
    explain_pair.add_argument("--pairs", type=Path, required=True)
    explain_pair.add_argument("--split", type=Path)
    explain_pair.add_argument("--pair-id", required=True)
    explain_pair.add_argument("--transe", type=Path, required=True)
    explain_pair.add_argument("--matcher", type=Path, required=True)
    explain_pair.add_argument("--config", type=Path, required=True)
    explain_pair.add_argument("--device", default="cpu")
    explain_pair.add_argument("--output", type=Path)
    explain_pair.set_defaults(handler=_run_explain_pair)

    extract_query = subparsers.add_parser(
        "extract-query", help="extract a span-grounded query graph from a report"
    )
    extract_report = extract_query.add_mutually_exclusive_group(required=True)
    extract_report.add_argument("--report")
    extract_report.add_argument("--report-file", type=Path)
    extract_query.add_argument("--config", type=Path)
    extract_query.add_argument("--output", type=Path)
    extract_query.set_defaults(handler=_run_extract_query)

    finalize_query = subparsers.add_parser(
        "finalize-query",
        help="bind a refined query graph to three independent expert reviews",
    )
    finalize_query.add_argument("--extraction", type=Path, required=True)
    finalize_query.add_argument("--graph", type=Path, required=True)
    finalize_query.add_argument("--reviews", type=Path, required=True)
    finalize_query.add_argument("--artifact-id", required=True)
    finalize_query.add_argument("--report-source-id", required=True)
    finalize_query.add_argument("--audit-source-id", required=True)
    finalize_query.add_argument("--audit-sha256", required=True)
    finalize_query.add_argument("--output", type=Path)
    finalize_query.set_defaults(handler=_run_finalize_query)

    materialize_protocol = subparsers.add_parser(
        "materialize-runtime-protocol",
        help=(
            "build provenance-joined chat/JSON training records from corpus-v2 "
            "and hash-bound review annotations"
        ),
    )
    materialize_protocol.add_argument("--corpus", type=Path, required=True)
    materialize_protocol.add_argument(
        "--corpus-provenance", type=Path, required=True
    )
    materialize_protocol.add_argument(
        "--review-annotations",
        type=Path,
        required=True,
        help=(
            "strict JSONL binding report text, candidate events, and reviewed "
            "coverage-step support to corpus/provenance hashes"
        ),
    )
    materialize_protocol.add_argument(
        "--reasoning-config",
        type=Path,
        required=True,
        help=(
            "strict JSON configuration whose reasoning.top_k and complete "
            "file SHA-256 are bound by every review row"
        ),
    )
    materialize_protocol.add_argument(
        "--runtime-observations",
        type=Path,
        required=True,
        help=(
            "hash-bound JSONL observations supplying source-bound timestamps "
            "and measured importance scores for every used event/context"
        ),
    )
    materialize_protocol.add_argument("--output", type=Path, required=True)
    materialize_protocol.set_defaults(handler=_run_materialize_runtime_protocol)

    train_lora = subparsers.add_parser(
        "train-lora", help="train the paper-aligned Qwen2.5-14B LoRA adapter"
    )
    train_lora.add_argument("--corpus", type=Path, required=True)
    train_lora.add_argument(
        "--runtime-protocol",
        type=Path,
        required=True,
        help=(
            "complete one-to-one chat/JSON records with explicit observed-edge "
            "and report-step evidence bindings"
        ),
    )
    train_lora.add_argument(
        "--corpus-provenance",
        type=Path,
        required=True,
        help=(
            "corpus-v2 provenance JSONL used to verify every runtime report, "
            "graph, candidate, event, and corpus-record identity"
        ),
    )
    train_lora.add_argument("--config", type=Path, required=True)
    train_lora.add_argument("--output-dir", type=Path, required=True)
    train_lora.add_argument("--seed", type=int)
    train_lora.add_argument(
        "--device",
        choices=("cuda",),
        help="require and record CUDA placement for formal paper training",
    )
    train_lora.add_argument("--evaluation-manifest", type=Path)
    train_lora.add_argument("--resume-from-checkpoint", type=Path)
    train_lora.add_argument("--allow-nonpaper-counts", action="store_true")
    train_lora.set_defaults(handler=_run_train_lora)

    train_seed_bundle = subparsers.add_parser(
        "train-paper-seed-bundle",
        help=(
            "train and verify independent TransE, matcher, and Qwen LoRA "
            "checkpoints for paper seeds 2026--2030"
        ),
    )
    train_seed_bundle.add_argument(
        "--graph", type=Path, action="append", required=True
    )
    train_seed_bundle.add_argument(
        "--query-bundle-manifest", type=Path, required=True
    )
    train_seed_bundle.add_argument(
        "--query-bundle-verification", type=Path, required=True
    )
    train_seed_bundle.add_argument(
        "--query-artifact-root", type=Path, required=True
    )
    train_seed_bundle.add_argument(
        "--repository-root", type=Path, required=True
    )
    train_seed_bundle.add_argument("--pairs", type=Path, required=True)
    train_seed_bundle.add_argument("--split", type=Path, required=True)
    train_seed_bundle.add_argument("--transe-config", type=Path, required=True)
    train_seed_bundle.add_argument(
        "--baseline-config", type=Path, action="append", required=True
    )
    train_seed_bundle.add_argument(
        "--baseline-training-config", type=Path, required=True
    )
    train_seed_bundle.add_argument(
        "--report-embeddings", type=Path, required=True
    )
    train_seed_bundle.add_argument("--corpus", type=Path, required=True)
    train_seed_bundle.add_argument("--runtime-protocol", type=Path, required=True)
    train_seed_bundle.add_argument(
        "--corpus-provenance", type=Path, required=True
    )
    train_seed_bundle.add_argument("--lora-config", type=Path, required=True)
    train_seed_bundle.add_argument(
        "--evaluation-manifest", type=Path, required=True
    )
    train_seed_bundle.add_argument("--output-root", type=Path, required=True)
    train_seed_bundle.add_argument("--device", choices=("cuda",), default="cuda")
    train_seed_bundle.set_defaults(handler=_run_train_paper_seed_bundle)

    verify_query = subparsers.add_parser(
        "verify-query", help="verify a three-reviewer query-graph artifact"
    )
    verify_query.add_argument("artifact", type=Path)
    verify_query.add_argument("--output", type=Path)
    verify_query.set_defaults(handler=_run_verify_query)

    verify_query_bundle = subparsers.add_parser(
        "verify-query-bundle",
        help="verify the complete 26-scenario, 78-review paper query bundle",
    )
    verify_query_bundle.add_argument("--manifest", type=Path, required=True)
    verify_query_bundle.add_argument(
        "--repository-root", type=Path, default=Path(".")
    )
    verify_query_bundle.add_argument(
        "--artifact-root",
        type=Path,
        help="root for manifest query_artifact_path entries; defaults to repository root",
    )
    verify_query_bundle.add_argument("--output", type=Path)
    verify_query_bundle.set_defaults(handler=_run_verify_query_bundle)

    community_pair_map = subparsers.add_parser(
        "materialize-community-pair-map",
        help=(
            "partition one real event stream and hash-bind every community to "
            "its exact reviewed graph-pair record"
        ),
    )
    community_pair_map.add_argument("--events", type=Path, required=True)
    community_pair_map.add_argument("--query-artifact", type=Path, required=True)
    community_pair_map.add_argument("--query-perturbation", type=Path)
    community_pair_map.add_argument("--event-perturbation", type=Path)
    community_pair_map.add_argument("--perturbation-parent-events", type=Path)
    community_pair_map.add_argument("--perturbation-source-events", type=Path)
    community_pair_map.add_argument("--benign-ground-truth", type=Path)
    community_pair_map.add_argument("--ground-truth", type=Path, required=True)
    community_pair_map.add_argument("--pairs", type=Path, required=True)
    community_pair_map.add_argument("--split", type=Path, required=True)
    community_pair_map.add_argument("--seed", type=int, required=True)
    community_pair_map.add_argument("--gamma", type=float, default=1.0)
    community_pair_map.add_argument("--base-weight", type=float, default=1.0)
    community_pair_map.add_argument(
        "--default-direction",
        choices=tuple(direction.value for direction in CausalDirection),
    )
    community_pair_map.add_argument(
        "--maintenance-relation",
        action="append",
        default=["LOG_CLEANUP", "MAINTENANCE"],
    )
    community_pair_map.add_argument("--simplification-config", type=Path)
    community_pair_map.add_argument("--disable-simplification", action="store_true")
    community_pair_map.add_argument("--node-attributes", type=Path)
    community_pair_map.add_argument("--ablation-config", type=Path)
    community_pair_map.add_argument("--ablation-id")
    community_pair_map.add_argument("--output", type=Path, required=True)
    community_pair_map.set_defaults(handler=_run_materialize_community_pair_map)

    community_domain = subparsers.add_parser(
        "materialize-community-domain",
        help=(
            "derive condition-specific graph pairs, split, ground truth, "
            "community map, and observation-domain fragment"
        ),
    )
    community_domain.add_argument("--events", type=Path, required=True)
    community_domain.add_argument("--query-artifact", type=Path, required=True)
    community_domain.add_argument("--query-perturbation", type=Path)
    community_domain.add_argument("--event-perturbation", type=Path)
    community_domain.add_argument("--perturbation-parent-events", type=Path)
    community_domain.add_argument("--perturbation-source-events", type=Path)
    community_domain.add_argument("--benign-ground-truth", type=Path)
    community_domain.add_argument("--node-ground-truth", type=Path, required=True)
    community_domain.add_argument("--source-pairs", type=Path, required=True)
    community_domain.add_argument("--source-split", type=Path, required=True)
    community_domain.add_argument("--domain-template", type=Path, required=True)
    community_domain.add_argument("--seed", type=int, required=True)
    community_domain.add_argument("--gamma", type=float, default=1.0)
    community_domain.add_argument("--base-weight", type=float, default=1.0)
    community_domain.add_argument(
        "--default-direction",
        choices=tuple(direction.value for direction in CausalDirection),
    )
    community_domain.add_argument(
        "--maintenance-relation",
        action="append",
        default=["LOG_CLEANUP", "MAINTENANCE"],
    )
    community_domain.add_argument("--simplification-config", type=Path)
    community_domain.add_argument("--disable-simplification", action="store_true")
    community_domain.add_argument("--node-attributes", type=Path)
    community_domain.add_argument(
        "--volume-ingestion-manifest",
        type=Path,
        help=(
            "signed release-ingestion manifest for an RQ5 benign-superset slice"
        ),
    )
    community_domain.add_argument("--ablation-config", type=Path)
    community_domain.add_argument("--ablation-id")
    community_domain.add_argument("--pairs-output", type=Path, required=True)
    community_domain.add_argument("--split-output", type=Path, required=True)
    community_domain.add_argument(
        "--ground-truth-output", type=Path, required=True
    )
    community_domain.add_argument(
        "--community-pair-map-output", type=Path, required=True
    )
    community_domain.add_argument("--domain-output", type=Path, required=True)
    community_domain.set_defaults(handler=_run_materialize_community_domain)

    merge_domains = subparsers.add_parser(
        "merge-observation-domains",
        help="merge disjoint condition-specific scenario domain fragments",
    )
    merge_domains.add_argument("--domain", type=Path, action="append", required=True)
    merge_domains.add_argument("--output", type=Path, required=True)
    merge_domains.set_defaults(handler=_run_merge_observation_domains)

    hunt = subparsers.add_parser(
        "hunt", help="run partition, graph matching, and grounded reconstruction"
    )
    report_group = hunt.add_mutually_exclusive_group(required=True)
    report_group.add_argument("--report")
    report_group.add_argument("--report-file", type=Path)
    hunt.add_argument("--query-artifact", type=Path, required=True)
    hunt.add_argument(
        "--require-reviewed-query-containment",
        action="store_true",
        help=(
            "fail before partitioning unless every three-review attack node and "
            "edge exists in the already-built full provenance graph"
        ),
    )
    hunt.add_argument(
        "--query-perturbation",
        type=Path,
        help="signed IOC-dilution artifact applied to the reviewed query",
    )
    hunt.add_argument("--events", type=Path, required=True)
    hunt.add_argument(
        "--external-inline-event-limit",
        type=int,
        default=100_000,
        help="inline complete event lineage only at or below this event count",
    )
    hunt.add_argument(
        "--external-candidate-limit",
        type=int,
        default=4096,
        help="maximum disk-streamed reasoning candidates retained per frontier path",
    )
    hunt.add_argument(
        "--perturbation-manifest",
        type=Path,
        help="signed RQ7 artifact cryptographically bound into the hunt manifest",
    )
    hunt.add_argument("--perturbation-parent-events", type=Path)
    hunt.add_argument("--perturbation-source-events", type=Path)
    hunt.add_argument("--perturbation-benign-ground-truth", type=Path)
    hunt.add_argument("--transe", type=Path, required=True)
    hunt.add_argument("--matcher", type=Path, required=True)
    hunt.add_argument(
        "--matcher-manifest",
        type=Path,
        help="matcher training manifest used to verify the requested execution seed",
    )
    hunt.add_argument(
        "--ground-truth",
        type=Path,
        help="scenario GroundTruthArtifact used to emit an evaluation-ready prediction",
    )
    hunt.add_argument(
        "--community-pair-map",
        type=Path,
        help=(
            "typed first-party artifact binding the current event/query/partition "
            "to exact reviewed graph-pair records"
        ),
    )
    hunt.add_argument(
        "--graph-pairs",
        type=Path,
        help="exact graph-pair JSONL corpus bound by --community-pair-map",
    )
    hunt.add_argument(
        "--pair-split",
        type=Path,
        help="hash-bound split whose test membership equals the scenario pair domain",
    )
    hunt.add_argument(
        "--prediction-output",
        type=Path,
        help="write the verified PredictionArtifact to this path",
    )
    hunt.add_argument(
        "--backend",
        choices=("local", "local-base", "openai", "deterministic"),
        default="local",
        help="reasoning backend; local is the paper-default Qwen2.5-14B LoRA path",
    )
    hunt.add_argument("--adapter", type=Path)
    hunt.add_argument(
        "--adapter-manifest",
        type=Path,
        help=(
            "request-bound attackweaver_training_manifest.json; its signed file "
            "list closes the local adapter/tokenizer directory"
        ),
    )
    hunt.add_argument(
        "--base-model-config",
        type=Path,
        help="pinned Qwen base-model coordinates for the RQ3 zero-shot ablation",
    )
    hunt.add_argument("--remote-config", type=Path)
    hunt.add_argument("--remote-model")
    hunt.add_argument(
        "--ablation-config",
        type=Path,
        help="canonical configs/ablations.json registry for one RQ3 variant",
    )
    hunt.add_argument(
        "--ablation-id",
        help="exact RQ3 experiment_id selected from --ablation-config",
    )
    hunt.add_argument(
        "--llm-usage-trace-dir",
        type=Path,
        help=(
            "fresh directory for non-sensitive per-call provider usage or "
            "local tokenizer-ID evidence"
        ),
    )
    hunt.add_argument("--input-cost-per-million-usd", type=float, default=0.0)
    hunt.add_argument("--output-cost-per-million-usd", type=float, default=0.0)
    hunt.add_argument("--node-attributes", type=Path)
    hunt.add_argument("--simplification-config", type=Path)
    hunt.add_argument("--required-relation", action="append", default=[])
    hunt.add_argument(
        "--maintenance-relation",
        action="append",
        default=["LOG_CLEANUP", "MAINTENANCE"],
    )
    hunt.add_argument("--seed", type=int, default=2026)
    hunt.add_argument("--gamma", type=float, default=1.0)
    hunt.add_argument(
        "--selection-weight",
        type=float,
        help="explicit RQ4 selector-weight override applied to bound matcher weights",
    )
    hunt.add_argument(
        "--match-threshold",
        type=float,
        help="explicit RQ4 decision-threshold override applied to bound matcher weights",
    )
    hunt.add_argument("--top-k", type=int, default=7)
    hunt.add_argument("--max-depth", type=int, default=6)
    hunt.add_argument("--device", default="cpu")
    hunt.add_argument(
        "--host-memory-policy",
        choices=("required", "optional", "disabled"),
        default="optional",
    )
    hunt.add_argument(
        "--gpu-memory-policy",
        choices=("required", "optional", "disabled"),
        default="optional",
    )
    hunt.add_argument(
        "--nvidia-smi-policy",
        choices=("required", "optional", "disabled"),
        default="optional",
    )
    hunt.add_argument("--nvidia-smi-binary", default="nvidia-smi")
    hunt.add_argument("--memory-poll-interval", type=float, default=0.05)
    hunt.add_argument("--cuda-device", type=int, default=0)
    hunt.add_argument(
        "--default-direction",
        choices=[direction.value for direction in CausalDirection],
    )
    hunt.add_argument(
        "--allow-partial-matcher",
        action="store_true",
        help="accept a resumable matcher checkpoint before step 500,000",
    )
    hunt.add_argument("--disable-simplification", action="store_true")
    hunt.add_argument("--output", type=Path)
    hunt.set_defaults(handler=_run_hunt)

    summarize = subparsers.add_parser(
        "summarize-runs", help="aggregate exactly five measured run records"
    )
    summarize.add_argument("runs", type=Path)
    summarize.add_argument("--output-dir", type=Path)
    summarize.set_defaults(handler=_run_summarize)

    evaluate = subparsers.add_parser(
        "evaluate-scenario",
        help="validate and score one source-bound scenario prediction",
    )
    evaluate.add_argument("--ground-truth", type=Path, required=True)
    evaluate.add_argument("--prediction", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)
    evaluate.set_defaults(handler=_run_evaluate_scenario)

    aggregate_scenarios = subparsers.add_parser(
        "aggregate-scenarios",
        help=(
            "derive one measured run from 26 evaluations and verified "
            "producer execution evidence"
        ),
    )
    aggregate_scenarios.add_argument("--evaluations", type=Path, required=True)
    aggregate_scenarios.add_argument(
        "--execution-evidence", type=Path, required=True
    )
    aggregate_scenarios.add_argument("--output", type=Path)
    aggregate_scenarios.set_defaults(handler=_run_aggregate_scenarios)

    validate_scenarios = subparsers.add_parser(
        "validate-scenarios",
        help="verify and emit the canonical 26-scenario paper evaluation plan",
    )
    validate_scenarios.add_argument(
        "--registry",
        type=Path,
        default=Path("configs/paper_scenarios.json"),
    )
    validate_scenarios.add_argument("--repository-root", type=Path)
    validate_scenarios.add_argument("--output", type=Path)
    validate_scenarios.set_defaults(handler=_run_validate_scenarios)

    plan_paper_suite = subparsers.add_parser(
        "plan-paper-suite",
        help=(
            "materialize the hash-bound "
            f"{PAPER_SUITE_POINT_COUNT:,}-point RQ1-RQ7 execution matrix"
        ),
    )
    plan_paper_suite.add_argument(
        "--repository-root", type=Path, default=Path(".")
    )
    plan_paper_suite.add_argument("--output", type=Path)
    plan_paper_suite.set_defaults(handler=_run_plan_paper_suite)

    describe_assets = subparsers.add_parser(
        "describe-paper-point-assets",
        help=(
            "emit the exact per-point and per-scenario asset roles for a "
            "paper-suite plan without inventing paths or digests"
        ),
    )
    describe_assets.add_argument("--plan", type=Path, required=True)
    describe_assets.add_argument("--output", type=Path)
    describe_assets.set_defaults(handler=_run_describe_paper_point_assets)

    seal_assets = subparsers.add_parser(
        "seal-paper-point-asset-catalog",
        help=(
            "stream-measure every file in an unhashed v1 layout and atomically "
            "seal a strict v2 paper-point asset catalog"
        ),
    )
    seal_assets.add_argument("--plan", type=Path, required=True)
    seal_assets.add_argument("--layout", type=Path, required=True)
    seal_assets.add_argument("--asset-root", type=Path, required=True)
    seal_assets.add_argument("--model-seed-bundle-manifest", type=Path)
    seal_assets.add_argument("--output", type=Path, required=True)
    seal_assets.set_defaults(handler=_run_seal_paper_point_asset_catalog)

    materialize_recipes = subparsers.add_parser(
        "materialize-paper-point-recipes",
        help=(
            "preflight the complete catalog and atomically generate recipes, "
            "recipe index, canonical routing, and paper-cell assets"
        ),
    )
    materialize_recipes.add_argument("--plan", type=Path, required=True)
    materialize_recipes.add_argument("--catalog", type=Path, required=True)
    materialize_recipes.add_argument(
        "--repository-root", type=Path, default=Path(".")
    )
    materialize_recipes.add_argument("--asset-root", type=Path, required=True)
    materialize_recipes.add_argument("--output-dir", type=Path, required=True)
    materialize_recipes.set_defaults(handler=_run_materialize_paper_point_recipes)

    run_paper_suite_parser = subparsers.add_parser(
        "run-paper-suite",
        help=(
            "execute and atomically checkpoint the hash-bound "
            f"{PAPER_SUITE_POINT_COUNT:,}-point plan"
        ),
    )
    run_paper_suite_parser.add_argument("--plan", type=Path, required=True)
    run_paper_suite_parser.add_argument(
        "--repository-root", type=Path, default=Path(".")
    )
    run_paper_suite_parser.add_argument("--evaluator", type=Path, required=True)
    run_paper_suite_parser.add_argument(
        "--evaluator-arg", action="append", default=[]
    )
    run_paper_suite_parser.add_argument("--evaluator-id")
    run_paper_suite_parser.add_argument(
        "--evaluator-timeout", type=float, default=86400.0
    )
    run_paper_suite_parser.add_argument("--checkpoint", type=Path, required=True)
    run_paper_suite_parser.add_argument("--max-runs", type=int)
    run_paper_suite_parser.add_argument("--long-output", type=Path)
    run_paper_suite_parser.set_defaults(handler=_run_paper_suite)

    execute_paper_point = subparsers.add_parser(
        "execute-paper-point",
        help=(
            "execute one RQ1-RQ7 point through first-party typed-artifact and "
            "raw-evidence contracts"
        ),
    )
    execute_paper_point.add_argument("--recipe-asset", required=True)
    execute_paper_point.set_defaults(handler=_run_execute_paper_point)

    produce_evidence = subparsers.add_parser(
        "produce-raw-evidence",
        help="produce item-level evidence from a bound typed-artifact manifest",
    )
    produce_evidence.add_argument("--manifest", type=Path, required=True)
    produce_evidence.add_argument("--output", type=Path, required=True)
    produce_evidence.set_defaults(handler=_run_produce_raw_evidence)

    adapt_baseline = subparsers.add_parser(
        "adapt-baseline-prediction",
        help=(
            "derive a scenario PredictionArtifact from measured baseline records "
            "and a bound reconstruction policy"
        ),
    )
    adapt_baseline.add_argument("--baseline", type=Path, required=True)
    adapt_baseline.add_argument("--ground-truth", type=Path, required=True)
    adapt_baseline.add_argument("--policy", type=Path, required=True)
    adapt_baseline.add_argument("--output", type=Path, required=True)
    adapt_baseline.set_defaults(handler=_run_adapt_baseline_prediction)

    build_routing = subparsers.add_parser(
        "build-first-party-routing",
        help="materialize one strict execute-paper-point route for every plan cell",
    )
    build_routing.add_argument("--plan", type=Path, required=True)
    build_routing.add_argument("--recipe-index", type=Path, required=True)
    build_routing.add_argument("--output", type=Path, required=True)
    build_routing.set_defaults(handler=_run_build_first_party_routing)

    bind_reproduction = subparsers.add_parser(
        "bind-reproduction-workflow",
        help=(
            "measure external workspace inputs, verify repository hashes, "
            "and atomically emit an executable workflow"
        ),
    )
    bind_reproduction.add_argument(
        "--template",
        type=Path,
        default=Path("configs/reproduction_workflow.template.json"),
    )
    bind_reproduction.add_argument(
        "--repository-root", type=Path, default=Path(".")
    )
    bind_reproduction.add_argument("--workspace-root", type=Path, required=True)
    bind_reproduction.add_argument(
        "--output",
        type=Path,
        help=(
            "bound workflow path; defaults to "
            "WORKSPACE_ROOT/reproduction-workflow.bound.json"
        ),
    )
    bind_reproduction.set_defaults(handler=_run_bind_reproduction_workflow)

    reproduce_paper = subparsers.add_parser(
        "reproduce-paper",
        help=(
            "execute or inspect the hash-bound acquire-to-export paper "
            "reproduction DAG"
        ),
    )
    reproduce_paper.add_argument(
        "--spec",
        type=Path,
        help=(
            "bound workflow; defaults to "
            "WORKSPACE_ROOT/reproduction-workflow.bound.json"
        ),
    )
    reproduce_paper.add_argument(
        "--repository-root", type=Path, default=Path(".")
    )
    reproduce_paper.add_argument("--workspace-root", type=Path, required=True)
    reproduce_paper.add_argument(
        "--state",
        type=Path,
        help=(
            "atomic state path; defaults inside the workspace at "
            ".attackweaver/reproduction_state.json"
        ),
    )
    reproduce_mode = reproduce_paper.add_mutually_exclusive_group()
    reproduce_mode.add_argument(
        "--plan", action="store_true", help="emit the resolved DAG without file checks"
    )
    reproduce_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="check current gates, inputs, state, and resumability without mutation",
    )
    reproduce_paper.add_argument(
        "--resume",
        action="store_true",
        help="verify completed outputs and continue the atomic workflow state",
    )
    reproduce_paper.add_argument("--output", type=Path)
    reproduce_paper.set_defaults(handler=_run_reproduce_paper)

    run_rq3_parser = subparsers.add_parser(
        "run-rq3",
        help="execute and checkpoint all 11 paper-aligned ablation points",
    )
    run_rq3_parser.add_argument("--dataset-id", required=True)
    run_rq3_parser.add_argument("--seed", type=int, default=2026)
    run_rq3_parser.add_argument("--assets", type=Path, required=True)
    run_rq3_parser.add_argument("--backend-budget", type=Path, required=True)
    run_rq3_parser.add_argument("--evaluator", type=Path, required=True)
    run_rq3_parser.add_argument("--evaluator-arg", action="append", default=[])
    run_rq3_parser.add_argument("--evaluator-id")
    run_rq3_parser.add_argument("--evaluator-timeout", type=float, default=86400.0)
    run_rq3_parser.add_argument("--checkpoint", type=Path, required=True)
    run_rq3_parser.add_argument("--max-runs", type=int)
    run_rq3_parser.add_argument("--long-output", type=Path)
    run_rq3_parser.set_defaults(handler=_run_rq3_experiment)

    run_rq4_parser = subparsers.add_parser(
        "run-rq4",
        help="execute and checkpoint all 25 paper sensitivity points",
    )
    run_rq4_parser.add_argument(
        "--paper-config", type=Path, default=Path("configs/paper.json")
    )
    run_rq4_parser.add_argument(
        "--dataset-id",
        choices=RQ4_DATASETS,
        help="RQ4 dataset; defaults to evaluation.sensitivity_dataset",
    )
    run_rq4_parser.add_argument(
        "--seed",
        type=int,
        help="replicate seed listed in evaluation.seeds; defaults to paper seed",
    )
    run_rq4_parser.add_argument("--assets", type=Path, required=True)
    run_rq4_parser.add_argument("--backend-budget", type=Path, required=True)
    run_rq4_parser.add_argument("--evaluator", type=Path, required=True)
    run_rq4_parser.add_argument("--evaluator-arg", action="append", default=[])
    run_rq4_parser.add_argument("--evaluator-id")
    run_rq4_parser.add_argument("--evaluator-timeout", type=float, default=86400.0)
    run_rq4_parser.add_argument("--checkpoint", type=Path, required=True)
    run_rq4_parser.add_argument("--max-runs", type=int)
    run_rq4_parser.add_argument("--long-output", type=Path)
    run_rq4_parser.set_defaults(handler=_run_rq4_experiment)

    catalog_gt = subparsers.add_parser(
        "catalog-ground-truth",
        help="hash and catalog the release attack-node annotation corpus",
    )
    catalog_gt.add_argument("--source-root", type=Path, required=True)
    catalog_gt.add_argument("--output-dir", type=Path, required=True)
    catalog_gt.set_defaults(handler=_run_catalog_ground_truth)

    materialize_gt = subparsers.add_parser(
        "materialize-ground-truth",
        help="bind one attack-node annotation to a complete scenario graph domain",
    )
    materialize_gt.add_argument("--annotations", type=Path, required=True)
    materialize_gt.add_argument("--scenario-id", required=True)
    materialize_gt.add_argument("--graph", type=Path, required=True)
    materialize_gt.add_argument("--dataset-sha256", required=True)
    materialize_gt.add_argument("--graph-pair-labels", type=Path)
    materialize_gt.add_argument("--edge-labels", type=Path)
    materialize_gt.add_argument("--output", type=Path)
    materialize_gt.set_defaults(handler=_run_materialize_ground_truth)

    candidate_domain = subparsers.add_parser(
        "build-reviewed-candidate-domain",
        help="bind an evidence-reviewed candidate slice to one projection scenario",
    )
    candidate_domain.add_argument(
        "--registry",
        type=Path,
        default=Path("configs/paper_scenarios.json"),
    )
    candidate_domain.add_argument(
        "--repository-root", type=Path, default=Path(".")
    )
    candidate_domain.add_argument("--scenario-id", required=True)
    candidate_domain.add_argument("--annotations", type=Path)
    candidate_domain.add_argument("--graph", type=Path, required=True)
    candidate_domain.add_argument("--candidate-graph", type=Path, required=True)
    candidate_domain.add_argument("--dataset-sha256", required=True)
    candidate_domain.add_argument("--output", type=Path, required=True)
    candidate_domain.set_defaults(handler=_run_build_reviewed_candidate_domain)

    reviewed_gt = subparsers.add_parser(
        "materialize-reviewed-ground-truth",
        help="materialize one evidence- and three-review-bound projection scenario",
    )
    reviewed_gt.add_argument(
        "--registry",
        type=Path,
        default=Path("configs/paper_scenarios.json"),
    )
    reviewed_gt.add_argument("--repository-root", type=Path, default=Path("."))
    reviewed_gt.add_argument("--scenario-id", required=True)
    reviewed_gt.add_argument("--annotations", type=Path)
    reviewed_gt.add_argument("--candidate-domain", type=Path, required=True)
    reviewed_gt.add_argument("--query-artifact", type=Path, required=True)
    reviewed_gt.add_argument("--graph", type=Path, required=True)
    reviewed_gt.add_argument("--dataset-sha256", required=True)
    reviewed_gt.add_argument("--graph-pair-labels", type=Path)
    reviewed_gt.add_argument("--edge-labels", type=Path)
    reviewed_gt.add_argument("--output", type=Path, required=True)
    reviewed_gt.set_defaults(handler=_run_materialize_reviewed_ground_truth)

    release_readiness = subparsers.add_parser(
        "validate-release-readiness",
        help="fail closed unless graph pairs, split, and review bundle are complete",
    )
    release_readiness.add_argument(
        "--repository-root", type=Path, default=Path(".")
    )
    release_readiness.add_argument(
        "--artifact-root", type=Path, default=Path(".")
    )
    release_readiness.add_argument(
        "--graph-pairs",
        type=Path,
        default=Path("release/graph-pairs.jsonl"),
    )
    release_readiness.add_argument(
        "--pair-split",
        type=Path,
        default=Path("release/pair-split.json"),
    )
    release_readiness.add_argument(
        "--query-bundle",
        type=Path,
        default=Path("release/query-review/query-review-bundle.json"),
    )
    release_readiness.add_argument(
        "--paper-suite-plan",
        type=Path,
        default=Path("suite/paper-suite-plan.json"),
    )
    release_readiness.add_argument(
        "--paper-suite-ledger",
        type=Path,
        default=Path("suite/paper-suite-ledger.json"),
    )
    release_readiness.add_argument(
        "--evidence-bundle",
        type=Path,
        default=Path("export/paper-reproduction-bundle"),
    )
    release_readiness.add_argument("--expected-bundle-sha256", required=True)
    release_readiness.add_argument("--output", type=Path)
    release_readiness.set_defaults(handler=_run_validate_release_readiness)

    camouflage = subparsers.add_parser(
        "apply-benign-camouflage",
        help="apply a 30-or-50-percent RQ7 camouflage condition using real benign edges",
    )
    camouflage_mode = camouflage.add_mutually_exclusive_group(required=True)
    camouflage_mode.add_argument("--provenance-graph", type=Path)
    camouflage_mode.add_argument("--provenance-events", type=Path)
    camouflage.add_argument("--benign-graph", type=Path)
    camouflage.add_argument("--benign-events", type=Path)
    camouflage.add_argument(
        "--benign-ground-truth",
        type=Path,
        help="independent attack-free labels exactly covering --benign-events",
    )
    camouflage.add_argument(
        "--ground-truth",
        type=Path,
        help=(
            "reviewed event/node labels that define the attack-neighborhood "
            "and reference attack-edge count in paper event mode"
        ),
    )
    camouflage.add_argument("--events-output", type=Path)
    camouflage.add_argument("--eligible-edge-ids", type=Path)
    camouflage.add_argument(
        "--percentage", type=int, choices=(30, 50), required=True
    )
    camouflage.add_argument("--seed", type=int, default=2026)
    camouflage.add_argument("--gamma", type=float, default=1.0)
    camouflage.add_argument("--base-weight", type=float, default=1.0)
    camouflage.add_argument(
        "--default-direction",
        choices=tuple(direction.value for direction in CausalDirection),
    )
    camouflage.add_argument(
        "--maintenance-relation",
        action="append",
        default=["LOG_CLEANUP", "MAINTENANCE"],
    )
    camouflage.add_argument("--simplification-config", type=Path)
    camouflage.add_argument("--disable-simplification", action="store_true")
    camouflage.add_argument("--node-attributes", type=Path)
    camouflage.add_argument("--output", type=Path)
    camouflage.set_defaults(handler=_run_apply_benign_camouflage)

    dilution = subparsers.add_parser(
        "apply-ioc-dilution",
        help="apply a 30-or-50-percent RQ7 dilution condition to real query edges",
    )
    dilution_source = dilution.add_mutually_exclusive_group(required=True)
    dilution_source.add_argument("--query-graph", type=Path)
    dilution_source.add_argument("--query-artifact", type=Path)
    dilution.add_argument("--eligible-edge-ids", type=Path)
    dilution.add_argument(
        "--percentage", type=int, choices=(30, 50), required=True
    )
    dilution.add_argument("--seed", type=int, default=2026)
    dilution.add_argument("--output", type=Path)
    dilution.set_defaults(handler=_run_apply_ioc_dilution)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
