"""Command line interface for construction, training, hunting, and evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
import tempfile
from typing import Mapping, Optional, Sequence

from .backends import DeterministicScoreBackend, OpenAICompatibleBackend
from .baseline_inference import (
    evaluate_baseline_predictions,
    predict_baseline_from_pairs,
)
from .baselines import load_baseline_config
from .baseline_training import (
    load_baseline_training_config,
    train_baseline_from_pairs,
)
from .config import MatchingConfig, PartitionConfig, ReasoningConfig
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
from .experiment_runner import (
    SubprocessExperimentEvaluator,
    run_rq3,
    run_rq4,
)
from .explainers import (
    CGIBExplainer,
    CGIBExplainerConfig,
    GNNExplainer,
    GNNExplainerConfig,
    PGExplainer,
    PGExplainerConfig,
)
from .graph import CausalDirection, GraphBuildConfig, build_canonical_graph
from .ground_truth import (
    build_annotation_catalog,
    load_annotation_jsonl,
    materialize_ground_truth,
    write_annotation_catalog,
)
from .hunt import AttackWeaverPipeline
from .ingest import DatasetEventSchema, ingest_audit_file
from .local_backend import TransformersLoraBackend
from .lora import load_evaluation_manifest
from .lora import load_jsonl as load_lora_jsonl
from .lora import LoraTrainingConfig
from .lora import validate_paper_corpus
from .lora_training import train_lora_adapter
from .perturbations import (
    apply_benign_camouflage,
    apply_ioc_dilution,
    benign_camouflage_manifest,
    canonical_edge_identifier,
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
from .paper_suite import build_paper_suite_plan
from .paper_suite_runner import (
    SubprocessPaperSuiteEvaluator,
    load_verified_paper_suite_plan,
    run_paper_suite,
)
from .pair_training import (
    build_chronological_pair_split,
    build_pair_split_manifest,
    load_graph_pair_jsonl,
    load_pair_split_manifest,
    tensorize_graph_pair,
    train_matching_from_pairs,
)
from .pipeline import IdentifiedAuditEvent
from .query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_dict,
    canonical_graph_from_dict,
    canonical_graph_sha256,
)
from .query_bundle import verify_query_review_bundle
from .report_extractor import (
    DeterministicReportExtractor,
    ExtractionArtifact,
    ReportExtractionConfig,
)
from .release_ingest import (
    PAPER_DATASET_IDS,
    DatasetSlice,
    ingest_dataset_release,
    load_dataset_release_registry,
)
from .reproduction_workflow import (
    ReproductionWorkflowRunner,
    bind_workflow_file,
    load_workflow_spec,
)
from .reasoning import AnchorEntity, GroundedReasoner, ObservedTriple
from .resource_monitor import ResourcePolicy, StageResourceBook
from .scenario_evaluation import (
    GroundTruthArtifact,
    MeasuredRunRecord,
    PredictionArtifact,
    evaluate_scenario,
    load_scenario_jsonl,
    prediction_from_hunt,
)
from .scenario_registry import build_evaluation_plan, load_scenario_registry
from .simplification import SimplificationConfig
from .training import load_matcher_checkpoint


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
    samples = load_lora_jsonl(args.corpus)
    evaluation_manifest = (
        load_evaluation_manifest(args.evaluation_manifest)
        if args.evaluation_manifest is not None
        else None
    )
    manifest = train_lora_adapter(
        config,
        samples,
        args.output_dir,
        evaluation_manifest=evaluation_manifest,
        require_paper_counts=not args.allow_nonpaper_counts,
        resume_from_checkpoint=args.resume_from_checkpoint,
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
    artifact = ingest_dataset_release(
        registry,
        args.dataset_id,
        args.source_files,
        dataset_slice=selected_slice,
        source_root=args.source_root,
    )
    manifest_path = args.manifest or args.output.with_suffix(
        args.output.suffix + ".manifest.json"
    )
    artifact.write(args.output, manifest_path)
    manifest = artifact.manifest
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
    graphs = tuple(_load_canonical_graph(path) for path in graph_paths)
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
        "fit_scope": "all-unlabeled-provenance-and-query-graphs",
        "graphs": [
            {
                "path": str(path),
                "file_sha256": sha256_file(path),
                "graph_sha256": canonical_graph_sha256(graph),
                "node_count": len(graph.nodes),
                "edge_count": len(graph.edges),
            }
            for path, graph in zip(graph_paths, graphs)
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
    if args.method == "gnnexplainer":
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
                "raw_event_ids": list(community.raw_event_ids),
                "relation_scores": [list(item) for item in community.relation_scores],
                "entity_scores": [list(item) for item in community.entity_scores],
            }
            for community in result.communities
        ],
        "reasoning": reasoning,
    }


def _load_community_pair_map(path: Path) -> dict[int, str]:
    payload = _read_json_object(path)
    result: dict[int, str] = {}
    for raw_community_id, raw_pair_id in payload.items():
        try:
            community_id = int(raw_community_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("community-pair-map keys must be integer IDs") from exc
        if community_id < 0 or str(community_id) != str(raw_community_id):
            raise ValueError(
                "community-pair-map keys must be canonical non-negative IDs"
            )
        if not isinstance(raw_pair_id, str) or not raw_pair_id.strip():
            raise ValueError("community-pair-map values must be graph-pair IDs")
        result[community_id] = raw_pair_id.strip()
    if not result:
        raise ValueError("community-pair-map must contain at least one binding")
    return result


def _run_hunt(args: argparse.Namespace) -> int:
    report, report_path = _report_text(args)
    query_artifact = QueryGraphArtifact.from_json(
        args.query_artifact.read_text(encoding="utf-8")
    )
    if (args.ground_truth is None) != (args.community_pair_map is None):
        raise ValueError(
            "--ground-truth and --community-pair-map must be supplied together"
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
    events = _load_events(args.events)
    embedder = TransEEmbedder.load(args.transe, device=args.device)
    matcher = load_matcher_checkpoint(
        args.matcher, device=args.device, require_complete=not args.allow_partial_matcher
    )
    if embedder.config.embedding_dim != matcher.node_feature_dim:
        raise ValueError(
            "TransE entity dimension and matcher node feature dimension differ"
        )
    if embedder.config.embedding_dim != matcher.edge_feature_dim:
        raise ValueError(
            "TransE relation dimension and matcher edge feature dimension differ"
        )

    if args.backend == "local":
        if args.adapter is None:
            raise ValueError("--adapter is required for the local paper backend")
        backend = TransformersLoraBackend(
            args.adapter,
            device=args.device,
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
            input_cost_per_million_usd=input_price,
            output_cost_per_million_usd=output_price,
        )
    else:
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
    if report_path is not None:
        asset_sha256["report"] = sha256_file(report_path)
    else:
        asset_sha256["report"] = hashlib.sha256(report.encode("utf-8")).hexdigest()
    if args.backend == "local":
        assert args.adapter is not None
        adapter_manifest = args.adapter / "attackweaver_training_manifest.json"
        asset_sha256["lora_training_manifest"] = sha256_file(adapter_manifest)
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
        asset_sha256=asset_sha256,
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
        query_artifact.graph,
        events,
        node_attributes=node_attributes,
        stage_resource_book=stage_resources,
    )
    payload = _hunt_payload(result)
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
    if ground_truth is not None:
        assert community_pair_map is not None
        prediction = prediction_from_hunt(
            result,
            ground_truth,
            checkpoint_sha256=asset_sha256["matching_checkpoint"],
            pair_id_by_community=community_pair_map,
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


def _run_aggregate_scenarios(args: argparse.Namespace) -> int:
    scenarios, _ = load_scenario_jsonl(args.evaluations)
    measurements = _read_json_object(args.measurements)
    expected = {
        "llm_usage",
        "perturbation_manifest_sha256",
        "resources",
        "run_id",
        "seed",
        "stage_seconds",
    }
    if set(measurements) != expected:
        raise ValueError(
            "measurement JSON requires exactly llm_usage, "
            "perturbation_manifest_sha256, resources, run_id, seed, "
            "and stage_seconds"
        )
    resources = measurements["resources"]
    usage = measurements["llm_usage"]
    if not isinstance(resources, Mapping) or set(resources) != {
        "gpu_peak_allocated_bytes",
        "gpu_peak_nvidia_smi_bytes",
        "gpu_peak_reserved_bytes",
        "host_peak_rss_bytes",
    }:
        raise ValueError(
            "measurement resources require exactly host_peak_rss_bytes, "
            "gpu_peak_allocated_bytes, gpu_peak_reserved_bytes, and "
            "gpu_peak_nvidia_smi_bytes"
        )
    if not isinstance(usage, Mapping) or set(usage) != {
        "calls",
        "completion_tokens",
        "estimated_cost_usd",
        "prompt_tokens",
        "total_tokens",
    }:
        raise ValueError(
            "measurement llm_usage requires exactly calls, prompt_tokens, "
            "completion_tokens, total_tokens, and estimated_cost_usd"
        )
    record = MeasuredRunRecord(
        run_id=measurements["run_id"],
        seed=measurements["seed"],
        scenarios=scenarios,
        stage_seconds=measurements["stage_seconds"],
        host_peak_rss_bytes=resources["host_peak_rss_bytes"],
        gpu_peak_allocated_bytes=resources["gpu_peak_allocated_bytes"],
        gpu_peak_reserved_bytes=resources["gpu_peak_reserved_bytes"],
        gpu_peak_nvidia_smi_bytes=resources["gpu_peak_nvidia_smi_bytes"],
        llm_calls=usage["calls"],
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
        estimated_cost_usd=usage["estimated_cost_usd"],
        perturbation_manifest_sha256=measurements[
            "perturbation_manifest_sha256"
        ],
    )
    if usage["total_tokens"] != record.prompt_tokens + record.completion_tokens:
        raise ValueError("measurement total_tokens does not match token counts")
    _write_or_print(record.to_dict(), args.output)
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
        checkpoint_path=args.checkpoint,
        max_runs=args.max_runs,
    )
    return _emit_experiment_ledger(ledger, args)


def _run_train_baseline(args: argparse.Namespace) -> int:
    baseline_config = load_baseline_config(args.baseline_config)
    training_config = load_baseline_training_config(args.training_config)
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
    ledger = run_paper_suite(
        plan,
        evaluator,
        evaluator_id=evaluator_id,
        evaluator_sha256=evaluator.identity_sha256,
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
    provenance = _load_canonical_graph(args.provenance_graph)
    benign = _load_canonical_graph(args.benign_graph)
    eligible = _optional_identifier_list(args.eligible_edge_ids)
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
    train_transe.add_argument("--config", type=Path, required=True)
    train_transe.add_argument("--output", type=Path, required=True)
    train_transe.add_argument("--manifest", type=Path)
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
        "--partition",
        choices=("train", "validation", "test"),
        default="test",
    )
    predict_baseline.add_argument("--batch-size", type=int, default=20)
    predict_baseline.add_argument("--device", default="cpu")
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

    explain_pair = subparsers.add_parser(
        "explain-pair",
        help="run a hash-bound RQ2 edge explainer on one graph pair",
    )
    explain_pair.add_argument(
        "--method",
        choices=("gnnexplainer", "pgexplainer", "cgib"),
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

    train_lora = subparsers.add_parser(
        "train-lora", help="train the paper-aligned Qwen2.5-14B LoRA adapter"
    )
    train_lora.add_argument("--corpus", type=Path, required=True)
    train_lora.add_argument("--config", type=Path, required=True)
    train_lora.add_argument("--output-dir", type=Path, required=True)
    train_lora.add_argument("--evaluation-manifest", type=Path)
    train_lora.add_argument("--resume-from-checkpoint", type=Path)
    train_lora.add_argument("--allow-nonpaper-counts", action="store_true")
    train_lora.set_defaults(handler=_run_train_lora)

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

    hunt = subparsers.add_parser(
        "hunt", help="run partition, graph matching, and grounded reconstruction"
    )
    report_group = hunt.add_mutually_exclusive_group(required=True)
    report_group.add_argument("--report")
    report_group.add_argument("--report-file", type=Path)
    hunt.add_argument("--query-artifact", type=Path, required=True)
    hunt.add_argument("--events", type=Path, required=True)
    hunt.add_argument("--transe", type=Path, required=True)
    hunt.add_argument("--matcher", type=Path, required=True)
    hunt.add_argument(
        "--ground-truth",
        type=Path,
        help="scenario GroundTruthArtifact used to emit an evaluation-ready prediction",
    )
    hunt.add_argument(
        "--community-pair-map",
        type=Path,
        help="JSON object mapping matched community IDs to graph-pair IDs",
    )
    hunt.add_argument(
        "--prediction-output",
        type=Path,
        help="write the verified PredictionArtifact to this path",
    )
    hunt.add_argument(
        "--backend",
        choices=("local", "openai", "deterministic"),
        default="local",
        help="reasoning backend; local is the paper-default Qwen2.5-14B LoRA path",
    )
    hunt.add_argument("--adapter", type=Path)
    hunt.add_argument("--remote-config", type=Path)
    hunt.add_argument("--remote-model")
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
        help="bind 26 scenario evaluations to one measured run record",
    )
    aggregate_scenarios.add_argument("--evaluations", type=Path, required=True)
    aggregate_scenarios.add_argument("--measurements", type=Path, required=True)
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
        help="materialize the hash-bound 1,720-point RQ1-RQ7 execution matrix",
    )
    plan_paper_suite.add_argument(
        "--repository-root", type=Path, default=Path(".")
    )
    plan_paper_suite.add_argument("--output", type=Path)
    plan_paper_suite.set_defaults(handler=_run_plan_paper_suite)

    run_paper_suite_parser = subparsers.add_parser(
        "run-paper-suite",
        help="execute and atomically checkpoint the hash-bound 1,720-point plan",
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

    camouflage = subparsers.add_parser(
        "apply-benign-camouflage",
        help="apply a 30-or-50-percent RQ7 camouflage condition using real benign edges",
    )
    camouflage.add_argument("--provenance-graph", type=Path, required=True)
    camouflage.add_argument("--benign-graph", type=Path, required=True)
    camouflage.add_argument("--eligible-edge-ids", type=Path)
    camouflage.add_argument(
        "--percentage", type=int, choices=(30, 50), required=True
    )
    camouflage.add_argument("--seed", type=int, default=2026)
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
