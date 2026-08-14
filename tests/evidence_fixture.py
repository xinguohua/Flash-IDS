"""Real typed-source fixtures for evidence acceptance tests.

The helpers deliberately go through ``produce_raw_evidence_from_manifest``.
They never construct an accepted evidence envelope or observation array by
hand, so acceptance tests exercise the same provenance rebuild as a real run.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Dict, Mapping, Optional, Sequence, Tuple

from attackweaver.explainers import ExplanationArtifact, GNNExplainerConfig
from attackweaver.environment_snapshot import ENVIRONMENT_SNAPSHOT_ENV_NAMES
from attackweaver.observation_domain import DOMAIN_VERSION, observation_domain_sha256
from attackweaver.query import canonical_json_sha256
from attackweaver.raw_evidence_producer import (
    CommunityPredictionArtifact,
    ExecutionRecordArtifact,
    ExecutionTraceArtifact,
    LLMUsageSourceArtifact,
    PRODUCER_MANIFEST_VERSION,
    PricingArtifact,
    produce_raw_evidence_from_manifest,
)
from attackweaver.scenario_evaluation import GroundTruthArtifact, PredictionArtifact
from attackweaver.usage_tracing import (
    PROVIDER_SEED_SEMANTICS,
    PROVIDER_USAGE_FORMAT,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical(value: object) -> bytes:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _provider_usage_payload(
    call_id: str, prompt_tokens: int, completion_tokens: int, seed: int
) -> Mapping[str, object]:
    return {
        "call_id": call_id,
        "created": 1_800_000_000,
        "format_version": PROVIDER_USAGE_FORMAT,
        "messages_sha256": _digest(f"{call_id}:messages"),
        "model": "gpt-4o-2024-11-20",
        "parsed_response_content_sha256": _digest(f"{call_id}:parsed"),
        "raw_response_content_sha256": _digest(f"{call_id}:raw"),
        "request_sha256": _digest(f"{call_id}:request"),
        "response_id": f"response-{call_id}",
        "response_model": "gpt-4o-2024-11-20",
        "seed": seed,
        "seed_semantics": PROVIDER_SEED_SEMANTICS,
        "system_fingerprint": "fp_fixture",
        "usage": {
            "completion_tokens": completion_tokens,
            "prompt_tokens": prompt_tokens,
        },
    }


def _write(path: Path, value: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = _canonical(value)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _binding(
    root: Path,
    path: Path,
    value: Mapping[str, object],
    artifact_sha256: str,
    **extra: str,
) -> Dict[str, object]:
    return {
        "artifact_sha256": artifact_sha256,
        "file_sha256": _write(path, value),
        "path": _relative(root, path),
        **extra,
    }


def _graph_rows() -> Tuple[Tuple[str, bool, bool], ...]:
    return tuple(
        (f"graph-{kind}-{index}", label, predicted)
        for kind, count, label, predicted in (
            ("tp", 9, True, True),
            ("tn", 7, False, False),
            ("fp", 1, False, True),
            ("fn", 3, True, False),
        )
        for index in range(count)
    )


def _node_rows() -> Tuple[Tuple[str, bool, bool], ...]:
    return tuple(
        (f"node-{kind}-{index}", label, predicted)
        for kind, count, label, predicted in (
            ("tp", 8, True, True),
            ("tn", 9, False, False),
            ("fp", 1, False, True),
            ("fn", 2, True, False),
        )
        for index in range(count)
    )


_EDGE_ROWS = (
    ("e1", False, 0.1),
    ("e2", True, 0.9),
    ("e3", False, 0.5),
    ("e4", True, 0.8),
)


def _snapshot(seconds: float) -> Dict[str, object]:
    return {
        "elapsed_seconds": seconds,
        "gpu_available": True,
        "gpu_peak_allocated_bytes": 2048,
        "gpu_peak_nvidia_smi_bytes": 8192,
        "gpu_peak_reserved_bytes": 3072,
        "host_available": True,
        "host_peak_rss_bytes": 4096,
        "notices": [],
        "nvidia_smi_available": True,
    }


@dataclass(frozen=True)
class ProducerCase:
    evidence: Mapping[str, object]
    evidence_path: Path
    manifest_path: Path
    available_asset_sha256: Mapping[str, str]
    asset_paths: Mapping[str, Path]


def build_producer_case(
    root: Path,
    *,
    output_kind: str,
    run_id: str,
    seed: int,
    spec_sha256: str,
    unit_id: str,
    scenario_id: str = "fixture-scenario",
    request_sha256: Optional[str] = None,
    domain_asset_name: str = "observation_domain",
    ground_truth_asset_name: str = "dataset",
    include_edge: bool = False,
    include_community: bool = False,
    include_llm: bool = False,
    label_free_stage_only: bool = False,
    required_stages: Sequence[str] = ("reconstruction", "search"),
    evidence_path: Optional[Path] = None,
) -> ProducerCase:
    """Create typed sources, a canonical manifest, and producer-built evidence."""

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if output_kind not in {"experiment", "paper_cell"}:
        raise ValueError("output_kind must be experiment or paper_cell")
    if output_kind == "paper_cell" and request_sha256 is None:
        raise ValueError("paper_cell fixtures require request_sha256")
    if output_kind == "experiment" and request_sha256 is not None:
        raise ValueError("experiment fixtures require null request_sha256")
    if label_free_stage_only and (include_edge or include_community or include_llm):
        raise ValueError("label-free stage fixtures cannot bind label/LLM sources")

    scenario_sha256 = _digest("fixture-scenario-source")
    dataset_sha256 = _digest("fixture-dataset-source")
    graph_rows = _graph_rows()
    node_rows = _node_rows()
    edge_rows = _EDGE_ROWS if include_edge else ()
    ground_truth = GroundTruthArtifact(
        scenario_id=scenario_id,
        dataset_id="fixture-dataset",
        scenario_sha256=scenario_sha256,
        dataset_sha256=dataset_sha256,
        source_sha256={"dataset": dataset_sha256, "scenario": scenario_sha256},
        all_node_ids=tuple(row[0] for row in node_rows),
        attack_node_ids=tuple(row[0] for row in node_rows if row[1]),
        graph_pair_labels={row[0]: row[1] for row in graph_rows},
        edge_labels=None if not include_edge else {row[0]: row[1] for row in edge_rows},
    )
    truth_path = root / "ground-truth.json"
    truth_bindings = []
    asset_paths: Dict[str, Path] = {}
    source_assets: Dict[str, Dict[str, str]] = {}
    if not label_free_stage_only:
        truth_binding = _binding(
            root,
            truth_path,
            ground_truth.to_dict(),
            ground_truth.artifact_sha256,
            asset_name=ground_truth_asset_name,
        )
        truth_bindings.append(truth_binding)
        asset_paths[ground_truth_asset_name] = truth_path
        source_assets[ground_truth_asset_name] = {
            "file_sha256": str(truth_binding["file_sha256"]),
            "kind": "ground_truth",
            "semantic_sha256": ground_truth.artifact_sha256,
        }

    edge_asset_name = "edge_ground_truth"
    if include_edge:
        edge_binding = {**truth_binding, "asset_name": edge_asset_name}
        truth_bindings.append(edge_binding)
        asset_paths[edge_asset_name] = truth_path
        source_assets[edge_asset_name] = {
            "file_sha256": str(truth_binding["file_sha256"]),
            "kind": "edge_ground_truth",
            "semantic_sha256": ground_truth.artifact_sha256,
        }

    community_asset_name = "community_ground_truth"
    if include_community:
        community_truth_binding = {
            **truth_binding,
            "asset_name": community_asset_name,
        }
        truth_bindings.append(community_truth_binding)
        asset_paths[community_asset_name] = truth_path
        source_assets[community_asset_name] = {
            "file_sha256": str(truth_binding["file_sha256"]),
            "kind": "community_ground_truth",
            "semantic_sha256": ground_truth.artifact_sha256,
        }

    pricing_binding = None
    pricing_document_binding = None
    pricing_asset_name = "pricing"
    if include_llm:
        pricing_document = root / "pricing-source.html"
        pricing_document.write_bytes(b"<html>fixture provider pricing</html>\n")
        pricing_document_sha256 = hashlib.sha256(
            pricing_document.read_bytes()
        ).hexdigest()
        pricing = PricingArtifact(
            provider="Fixture Provider",
            model="fixture-model",
            currency="USD",
            effective_at="2026-08-14T00:00:00+08:00",
            source_url="https://provider.invalid/pricing",
            source_document_sha256=pricing_document_sha256,
            prompt_cost_per_million_usd=2.0,
            completion_cost_per_million_usd=4.0,
        )
        pricing_path = root / "pricing.json"
        pricing_binding = _binding(
            root,
            pricing_path,
            pricing.to_dict(),
            pricing.artifact_sha256,
            asset_name=pricing_asset_name,
        )
        pricing_document_binding = {
            "file_sha256": pricing_document_sha256,
            "path": _relative(root, pricing_document),
        }
        asset_paths[pricing_asset_name] = pricing_path
        source_assets[pricing_asset_name] = {
            "file_sha256": str(pricing_binding["file_sha256"]),
            "kind": "pricing",
            "semantic_sha256": pricing.artifact_sha256,
        }

    domain = {
        "community_truth": None
        if not include_community
        else [
            {
                "scenario_id": scenario_id,
                "source_asset_name": community_asset_name,
                "truth_nodes": list(ground_truth.attack_node_ids),
            }
        ],
        "domain_sha256": "",
        "edge_labels": None
        if not include_edge
        else [
            {
                "edge_id": edge_id,
                "label": label,
                "scenario_id": scenario_id,
                "source_asset_name": edge_asset_name,
            }
            for edge_id, label, _ in edge_rows
        ],
        "format_version": DOMAIN_VERSION,
        "graph_labels": None if label_free_stage_only else [
            {
                "example_id": example_id,
                "label": label,
                "scenario_id": scenario_id,
                "source_asset_name": ground_truth_asset_name,
            }
            for example_id, label, _ in graph_rows
        ],
        "llm_policy": {
            "completion_cost_per_million_usd": 4.0 if include_llm else None,
            "pricing_asset_name": pricing_asset_name if include_llm else None,
            "prompt_cost_per_million_usd": 2.0 if include_llm else None,
            "required": include_llm,
        },
        "node_labels": None if label_free_stage_only else [
            {
                "label": label,
                "node_id": node_id,
                "scenario_id": scenario_id,
                "source_asset_name": ground_truth_asset_name,
            }
            for node_id, label, _ in node_rows
        ],
        "required_stages": sorted(required_stages),
        "scenario_ids": [scenario_id],
        "source_assets": source_assets,
        "unit_id": unit_id,
    }
    domain["domain_sha256"] = observation_domain_sha256(domain)
    domain_path = root / "observation-domain.json"
    domain_file_sha256 = _write(domain_path, domain)
    asset_paths[domain_asset_name] = domain_path

    prediction = PredictionArtifact(
        scenario_id=scenario_id,
        dataset_id=ground_truth.dataset_id,
        ground_truth_sha256=ground_truth.artifact_sha256,
        dataset_sha256=ground_truth.dataset_sha256,
        source_sha256=dict(ground_truth.source_sha256),
        matched_pair_ids=tuple(row[0] for row in graph_rows if row[2]),
        reconstructed_node_ids=tuple(row[0] for row in node_rows if row[2]),
        reconstructed_event_ids=tuple(row[0] for row in edge_rows if row[2] >= 0.5),
        hunt_manifest_sha256=_digest("fixture-hunt-manifest"),
        checkpoint_sha256=_digest("fixture-checkpoint"),
        config_sha256=_digest("fixture-config"),
    )
    prediction_path = root / "prediction.json"
    prediction_bindings = []
    if not label_free_stage_only:
        prediction_bindings.append(
            _binding(
                root,
                prediction_path,
                prediction.to_dict(),
                prediction.artifact_sha256,
            )
        )

    explanation_bindings = []
    if include_edge:
        config = GNNExplainerConfig(seed=seed, steps=2)
        edge_ids = tuple(row[0] for row in edge_rows)
        explanation = ExplanationArtifact(
            method="gnnexplainer",
            pair_id=graph_rows[0][0],
            pair_sha256=_digest("fixture-pair"),
            model_sha256=_digest("fixture-model"),
            explainer_state_sha256=_digest("fixture-explainer-state"),
            config=config.to_dict(),
            config_sha256=config.config_sha256,
            query_input_sha256=scenario_sha256,
            provenance_input_sha256=dataset_sha256,
            edge_id_alignment_sha256=canonical_json_sha256(
                {
                    "edge_ids": list(edge_ids),
                    "format_version": "attackweaver-edge-alignment-v1",
                    "provenance_input_sha256": dataset_sha256,
                }
            ),
            edge_ids=edge_ids,
            edge_scores=tuple(row[2] for row in edge_rows),
            threshold=0.5,
            selected_mask=tuple(row[2] >= 0.5 for row in edge_rows),
        )
        explanation_path = root / "explanation.json"
        explanation_bindings.append(
            _binding(
                root,
                explanation_path,
                explanation.to_dict(),
                explanation.artifact_sha256,
                scenario_id=scenario_id,
            )
        )

    community_binding = None
    if include_community:
        community = CommunityPredictionArtifact(
            unit_id=unit_id,
            domain_sha256=str(domain["domain_sha256"]),
            scenario_candidates=(
                {
                    "candidate_nodes": sorted(
                        row[0] for row in node_rows if row[2]
                    ),
                    "scenario_id": scenario_id,
                },
            ),
            ground_truth_sha256={scenario_id: ground_truth.artifact_sha256},
            prediction_sha256={scenario_id: prediction.artifact_sha256},
            config_sha256=_digest("fixture-community-config"),
        )
        community_path = root / "community.json"
        community_binding = _binding(
            root,
            community_path,
            community.to_dict(),
            community.artifact_sha256,
        )

    usage_bindings = []
    trace_calls = None
    if include_llm:
        trace_call_rows = []
        for call_id, prompt_tokens, completion_tokens in (
            ("call-1", 600, 300),
            ("call-2", 400, 200),
        ):
            payload_path = root / f"{call_id}-provider-response.json"
            payload_bytes = _canonical(
                _provider_usage_payload(
                    call_id, prompt_tokens, completion_tokens, seed
                )
            )
            payload_path.write_bytes(payload_bytes)
            payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()
            usage = LLMUsageSourceArtifact(
                call_id=call_id,
                source_kind="provider_response",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                source_payload_sha256=payload_sha256,
            )
            usage_path = root / f"{call_id}-usage.json"
            usage_binding = _binding(
                root,
                usage_path,
                usage.to_dict(),
                usage.artifact_sha256,
                source_payload_file_sha256=payload_sha256,
                source_payload_path=_relative(root, payload_path),
            )
            usage_bindings.append(usage_binding)
            trace_call_rows.append(
                {
                    "call_id": call_id,
                    "completion_tokens": completion_tokens,
                    "prompt_tokens": prompt_tokens,
                    "usage_source_sha256": usage_binding["file_sha256"],
                }
            )
        trace_calls = tuple(trace_call_rows)

    seconds_by_stage = {"reconstruction": 2.0, "search": 1.25}
    stages = {}
    cursor = 1_000_000_000
    for stage in sorted(required_stages):
        seconds = seconds_by_stage.get(stage, 1.0)
        elapsed_ns = int(seconds * 1_000_000_000)
        stages[stage] = {
            "ended_monotonic_ns": cursor + elapsed_ns,
            "resource_snapshot": _snapshot(seconds),
            "started_monotonic_ns": cursor,
        }
        cursor += elapsed_ns + 1_000_000
    trace = ExecutionTraceArtifact(
        run_id=run_id,
        seed=seed,
        spec_sha256=spec_sha256,
        unit_id=unit_id,
        scenario_ids=(scenario_id,),
        domain_sha256=str(domain["domain_sha256"]),
        prediction_sha256=(
            {} if label_free_stage_only else {scenario_id: prediction.artifact_sha256}
        ),
        stages=stages,
        llm_calls=trace_calls,
    )
    trace_path = root / "execution-trace.json"
    trace_binding = _binding(
        root,
        trace_path,
        trace.to_dict(),
        trace.artifact_sha256,
    )
    stdout_path = root / "fixture-command.stdout"
    stderr_path = root / "fixture-command.stderr"
    stdout_path.write_bytes(b"")
    stderr_path.write_bytes(b"")
    executable_path = Path(sys.executable).resolve()
    helper_path = root / "fixture-command.py"
    helper_path.write_bytes(b"print('typed fixture command')\n")

    def execution_source(role: str, kind: str, path: Path) -> Dict[str, str]:
        return {
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "kind": kind,
            "path": str(path.resolve()),
            "role": role,
        }

    execution_input_path = domain_path if label_free_stage_only else truth_path
    execution_output_path = trace_path if label_free_stage_only else prediction_path
    execution_input_role = (
        "input:domain" if label_free_stage_only else "input:ground-truth"
    )
    execution_output_role = (
        "output:execution-trace"
        if label_free_stage_only
        else "output:prediction"
    )
    execution_sources = sorted(
        (
            execution_source(
                "command-source:fixture-helper", "command_source", helper_path
            ),
            execution_source(
                "command-source:python", "command_source", executable_path
            ),
            execution_source(execution_input_role, "input", execution_input_path),
            execution_source(execution_output_role, "output", execution_output_path),
            execution_source("log:stderr", "stderr", stderr_path),
            execution_source("log:stdout", "stdout", stdout_path),
        ),
        key=lambda row: (
            row["kind"], row["role"], row["path"], row["file_sha256"]
        ),
    )
    environment_sha256 = {"PYTHONHASHSEED": _digest("0")}
    environment_sha256.update(
        {
            name: hashlib.sha256(os.environ[name].encode("utf-8")).hexdigest()
            for name in ENVIRONMENT_SNAPSHOT_ENV_NAMES
            if name in os.environ
        }
    )
    execution_record = ExecutionRecordArtifact(
        run_id=run_id,
        seed=seed,
        spec_sha256=spec_sha256,
        output_kind=output_kind,
        request_sha256=request_sha256,
        cwd=str(root),
        environment_sha256=environment_sha256,
        sources=tuple(execution_sources),
        commands=(
            {
                "argv": [
                    str(executable_path),
                    str(helper_path),
                    "--fixture-run",
                    run_id,
                ],
                "command_id": "typed-fixture-producer",
                "command_source_roles": [
                    "command-source:fixture-helper",
                    "command-source:python",
                ],
                "input_roles": [execution_input_role],
                "output_roles": [execution_output_role],
                "returncode": 0,
                "stderr_role": "log:stderr",
                "stdout_role": "log:stdout",
            },
        ),
    )
    execution_record_path = root / "execution-record.json"
    execution_record_sha256 = _write(
        execution_record_path, execution_record.to_dict()
    )

    manifest = {
        "community_prediction": community_binding,
        "domain": {
            "asset_name": domain_asset_name,
            "domain_sha256": domain["domain_sha256"],
            "file_sha256": domain_file_sha256,
            "output_id": None,
            "path": _relative(root, domain_path),
            "template_file_sha256": domain_file_sha256,
        },
        "execution_record": {
            "file_sha256": execution_record_sha256,
            "path": _relative(root, execution_record_path),
        },
        "execution_llm_required": bool(domain["llm_policy"]["required"]),
        "execution_required_stages": list(domain["required_stages"]),
        "execution_trace": trace_binding,
        "explanations": explanation_bindings,
        "format_version": PRODUCER_MANIFEST_VERSION,
        "ground_truth": truth_bindings,
        "manifest_sha256": "",
        "output_kind": output_kind,
        "predictions": prediction_bindings,
        "pricing": pricing_binding,
        "pricing_source_document": pricing_document_binding,
        "request_sha256": request_sha256,
        "run_id": run_id,
        "seed": seed,
        "spec_sha256": spec_sha256,
        "unit_id": unit_id,
        "usage_sources": usage_bindings,
    }
    manifest["manifest_sha256"] = canonical_json_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    manifest_path = root / "producer-manifest.json"
    _write(manifest_path, manifest)
    evidence = dict(produce_raw_evidence_from_manifest(manifest_path))
    if evidence_path is None:
        evidence_path = root / "evidence.json"
    evidence_path = evidence_path.resolve()
    _write(evidence_path, evidence)
    available = {
        name: str(binding["file_sha256"])
        for name, binding in source_assets.items()
    }
    available[domain_asset_name] = domain_file_sha256
    return ProducerCase(
        evidence=evidence,
        evidence_path=evidence_path,
        manifest_path=manifest_path,
        available_asset_sha256=available,
        asset_paths=asset_paths,
    )


def experiment_asset_sha256(unit_id: str) -> Mapping[str, str]:
    """Return hashes matching the non-LLM graph/node experiment fixture."""

    import tempfile

    with tempfile.TemporaryDirectory(prefix="attackweaver-assets-") as directory:
        case = build_producer_case(
            Path(directory),
            output_kind="experiment",
            run_id="asset-hash-fixture",
            seed=0,
            spec_sha256="0" * 64,
            unit_id=unit_id,
        )
        return {
            "checkpoint": _digest("fixture-checkpoint-asset"),
            "dataset": case.available_asset_sha256["dataset"],
            "observation_domain": case.available_asset_sha256[
                "observation_domain"
            ],
        }
