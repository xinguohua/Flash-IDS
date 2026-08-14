from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sys

import pytest

from attackweaver.explainers import ExplanationArtifact, GNNExplainerConfig
from attackweaver.observation_domain import DOMAIN_VERSION, observation_domain_sha256
from attackweaver.paper_cell_evidence import derive_observation_metrics
from attackweaver.query import canonical_json_sha256
from attackweaver.raw_evidence_producer import (
    CommunityPredictionArtifact,
    ExecutionRecordArtifact,
    ExecutionTraceRecorder,
    ExecutionTraceArtifact,
    LLMUsageSourceArtifact,
    PRODUCER_MANIFEST_VERSION,
    PricingArtifact,
    produce_raw_evidence_from_manifest,
    verify_producer_provenance,
    write_raw_evidence,
)
from attackweaver.resource_monitor import ResourcePolicy
from attackweaver.scenario_evaluation import GroundTruthArtifact, PredictionArtifact
from attackweaver.usage_tracing import (
    PROVIDER_SEED_SEMANTICS,
    PROVIDER_USAGE_FORMAT,
)


def _h(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8") + b"\n"


def _provider_usage_payload(
    call_id: str, prompt_tokens: int, completion_tokens: int, seed: int
) -> dict:
    return {
        "call_id": call_id,
        "created": 1_800_000_000,
        "format_version": PROVIDER_USAGE_FORMAT,
        "messages_sha256": _h(f"{call_id}:messages"),
        "model": "gpt-4o-2024-11-20",
        "parsed_response_content_sha256": _h(f"{call_id}:parsed"),
        "raw_response_content_sha256": _h(f"{call_id}:raw"),
        "request_sha256": _h(f"{call_id}:request"),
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


def _write(path: Path, value: object) -> tuple[str, str]:
    content = _canonical(value)
    path.write_bytes(content)
    return path.name, hashlib.sha256(content).hexdigest()


def _binding(path: Path, value: object, artifact_sha256: str, **extra: str) -> dict:
    _, file_hash = _write(path, value)
    return {
        "artifact_sha256": artifact_sha256,
        "file_sha256": file_hash,
        "path": path.name,
        **extra,
    }


def _build_case(
    root: Path,
    *,
    extra_prediction_id: bool = False,
    explanation_edges: tuple[str, ...] = ("e1", "e2"),
    prediction_scenario: str = "s1",
    empty_llm: bool = False,
    missing_stage: bool = False,
    drop_domain_node: bool = False,
    wrong_domain_semantic: bool = False,
    omit_usage_source: bool = False,
    extra_usage_source: bool = False,
) -> Path:
    scenario_sha = _h("scenario")
    dataset_sha = _h("dataset")
    gt = GroundTruthArtifact(
        scenario_id="s1",
        dataset_id="d1",
        scenario_sha256=scenario_sha,
        dataset_sha256=dataset_sha,
        source_sha256={"dataset": dataset_sha, "scenario": scenario_sha},
        all_node_ids=("n1", "n2"),
        attack_node_ids=("n1",),
        graph_pair_labels={"g1": True, "g2": False},
        edge_labels={"e1": True, "e2": False},
    )
    gt_binding = _binding(
        root / "ground_truth.json",
        gt.to_dict(),
        gt.artifact_sha256,
        asset_name="ground_truth",
    )
    edge_gt_binding = {**gt_binding, "asset_name": "edge_ground_truth"}
    community_gt_binding = {**gt_binding, "asset_name": "community_ground_truth"}

    pricing_document_path = root / "provider-pricing.html"
    pricing_document_path.write_bytes(b"<html>fixture provider price table</html>\n")
    pricing_document_sha256 = hashlib.sha256(
        pricing_document_path.read_bytes()
    ).hexdigest()
    pricing = PricingArtifact(
        provider="Fixture Provider",
        model="test-model",
        currency="USD",
        effective_at="2026-08-14T00:00:00+08:00",
        source_url="https://provider.invalid/pricing",
        source_document_sha256=pricing_document_sha256,
        prompt_cost_per_million_usd=2.0,
        completion_cost_per_million_usd=4.0,
    )
    pricing_binding = _binding(
        root / "pricing.json",
        pricing.to_dict(),
        pricing.artifact_sha256,
        asset_name="pricing",
    )

    source_semantic = _h("wrong-semantic") if wrong_domain_semantic else gt.artifact_sha256
    domain = {
        "community_truth": [
            {
                "scenario_id": "s1",
                "source_asset_name": "community_ground_truth",
                "truth_nodes": ["n1"],
            }
        ],
        "domain_sha256": "",
        "edge_labels": [
            {
                "edge_id": "e1",
                "label": True,
                "scenario_id": "s1",
                "source_asset_name": "edge_ground_truth",
            },
            {
                "edge_id": "e2",
                "label": False,
                "scenario_id": "s1",
                "source_asset_name": "edge_ground_truth",
            },
        ],
        "format_version": DOMAIN_VERSION,
        "graph_labels": [
            {
                "example_id": "g1",
                "label": True,
                "scenario_id": "s1",
                "source_asset_name": "ground_truth",
            },
            {
                "example_id": "g2",
                "label": False,
                "scenario_id": "s1",
                "source_asset_name": "ground_truth",
            },
        ],
        "llm_policy": {
            "completion_cost_per_million_usd": 4.0,
            "pricing_asset_name": "pricing",
            "prompt_cost_per_million_usd": 2.0,
            "required": True,
        },
        "node_labels": [
            {
                "label": True,
                "node_id": "n1",
                "scenario_id": "s1",
                "source_asset_name": "ground_truth",
            },
            {
                "label": False,
                "node_id": "n2",
                "scenario_id": "s1",
                "source_asset_name": "ground_truth",
            },
        ],
        "required_stages": ["match"],
        "scenario_ids": ["s1"],
        "source_assets": {
            "community_ground_truth": {
                "file_sha256": gt_binding["file_sha256"],
                "kind": "community_ground_truth",
                "semantic_sha256": gt.artifact_sha256,
            },
            "edge_ground_truth": {
                "file_sha256": gt_binding["file_sha256"],
                "kind": "edge_ground_truth",
                "semantic_sha256": gt.artifact_sha256,
            },
            "ground_truth": {
                "file_sha256": gt_binding["file_sha256"],
                "kind": "ground_truth",
                "semantic_sha256": source_semantic,
            },
            "pricing": {
                "file_sha256": pricing_binding["file_sha256"],
                "kind": "pricing",
                "semantic_sha256": pricing.artifact_sha256,
            },
        },
        "unit_id": "d1",
    }
    if drop_domain_node:
        domain["node_labels"] = domain["node_labels"][:1]
    domain["domain_sha256"] = observation_domain_sha256(domain)
    domain_path, domain_file_sha = _write(root / "domain.json", domain)

    selected_nodes = ("n1", "outside") if extra_prediction_id else ("n1",)
    prediction = PredictionArtifact(
        scenario_id=prediction_scenario,
        dataset_id="d1",
        ground_truth_sha256=gt.artifact_sha256,
        dataset_sha256=dataset_sha,
        source_sha256=dict(gt.source_sha256),
        matched_pair_ids=("g1",),
        reconstructed_node_ids=selected_nodes,
        reconstructed_event_ids=("e1",),
        hunt_manifest_sha256=_h("hunt"),
        checkpoint_sha256=_h("checkpoint"),
        config_sha256=_h("config"),
    )
    prediction_binding = _binding(
        root / "prediction.json", prediction.to_dict(), prediction.artifact_sha256
    )

    config = GNNExplainerConfig(seed=7, steps=2)
    explanation = ExplanationArtifact(
        method="gnnexplainer",
        pair_id="g1",
        pair_sha256=_h("pair"),
        model_sha256=_h("model"),
        explainer_state_sha256=_h("explainer-state"),
        config=config.to_dict(),
        config_sha256=config.config_sha256,
        query_input_sha256=scenario_sha,
        provenance_input_sha256=dataset_sha,
        edge_id_alignment_sha256=canonical_json_sha256(
            {
                "edge_ids": list(explanation_edges),
                "format_version": "attackweaver-edge-alignment-v1",
                "provenance_input_sha256": dataset_sha,
            }
        ),
        edge_ids=explanation_edges,
        edge_scores=tuple(0.9 if edge == "e1" else 0.1 for edge in explanation_edges),
        threshold=0.5,
        selected_mask=tuple(edge == "e1" for edge in explanation_edges),
    )
    explanation_binding = _binding(
        root / "explanation.json",
        explanation.to_dict(),
        explanation.artifact_sha256,
        scenario_id="s1",
    )

    community = CommunityPredictionArtifact(
        unit_id="d1",
        domain_sha256=domain["domain_sha256"],
        scenario_candidates=(
            {"candidate_nodes": ["n1", "n2"], "scenario_id": "s1"},
        ),
        ground_truth_sha256={"s1": gt.artifact_sha256},
        prediction_sha256={"s1": prediction.artifact_sha256},
        config_sha256=_h("partition-config"),
    )
    community_binding = _binding(
        root / "community.json", community.to_dict(), community.artifact_sha256
    )

    stages = {}
    if not missing_stage:
        stages = {
            "match": {
                "ended_monotonic_ns": 2_000_000_000,
                "resource_snapshot": {
                    "elapsed_seconds": 1.0,
                    "gpu_available": False,
                    "gpu_peak_allocated_bytes": None,
                    "gpu_peak_nvidia_smi_bytes": None,
                    "gpu_peak_reserved_bytes": None,
                    "host_available": True,
                    "host_peak_rss_bytes": 1234,
                    "notices": ["GPU measurement disabled by policy"],
                    "nvidia_smi_available": False,
                },
                "started_monotonic_ns": 1_000_000_000,
            }
        }
    provider_payload = _canonical(
        _provider_usage_payload("call-1", 10, 5, 11)
    )
    provider_path = root / "provider-response.json"
    provider_path.write_bytes(provider_payload)
    provider_hash = hashlib.sha256(provider_payload).hexdigest()
    usage = LLMUsageSourceArtifact(
        call_id="call-1",
        source_kind="provider_response",
        prompt_tokens=10,
        completion_tokens=5,
        source_payload_sha256=provider_hash,
    )
    usage_binding = _binding(
        root / "usage-source.json",
        usage.to_dict(),
        usage.artifact_sha256,
        source_payload_file_sha256=provider_hash,
        source_payload_path=provider_path.name,
    )
    usage_bindings = [] if empty_llm or omit_usage_source else [usage_binding]
    if extra_usage_source:
        extra_payload = root / "tokenizer-trace.json"
        extra_payload.write_bytes(
            _canonical(
                {"completion_token_ids": [1], "prompt_token_ids": [2]}
            )
        )
        extra_payload_hash = hashlib.sha256(extra_payload.read_bytes()).hexdigest()
        extra_usage = LLMUsageSourceArtifact(
            call_id="call-extra",
            source_kind="tokenizer",
            prompt_tokens=1,
            completion_tokens=1,
            source_payload_sha256=extra_payload_hash,
        )
        usage_bindings.append(
            _binding(
                root / "usage-source-extra.json",
                extra_usage.to_dict(),
                extra_usage.artifact_sha256,
                source_payload_file_sha256=extra_payload_hash,
                source_payload_path=extra_payload.name,
            )
        )

    trace = ExecutionTraceArtifact(
        run_id="run-1",
        seed=11,
        spec_sha256=_h("spec"),
        unit_id="d1",
        scenario_ids=("s1",),
        domain_sha256=domain["domain_sha256"],
        prediction_sha256={"s1": prediction.artifact_sha256},
        stages=stages,
        llm_calls=()
        if empty_llm
        else (
            {
                "call_id": "call-1",
                "completion_tokens": 5,
                "prompt_tokens": 10,
                "usage_source_sha256": usage_binding["file_sha256"],
            },
        ),
    )
    trace_binding = _binding(
        root / "trace.json", trace.to_dict(), trace.artifact_sha256
    )
    stdout_path = root / "fixture.stdout"
    stderr_path = root / "fixture.stderr"
    stdout_path.write_bytes(b"")
    stderr_path.write_bytes(b"")
    executable_path = Path(sys.executable).resolve()
    helper_path = root / "fixture-command.py"
    helper_path.write_bytes(b"print('typed fixture command')\n")

    def execution_source(role: str, kind: str, path: Path) -> dict:
        return {
            "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "kind": kind,
            "path": str(path.resolve()),
            "role": role,
        }

    execution_sources = sorted(
        (
            execution_source("command-source:python", "command_source", executable_path),
            execution_source("command-source:test", "command_source", helper_path),
            execution_source("input:ground-truth", "input", root / "ground_truth.json"),
            execution_source("output:prediction", "output", root / "prediction.json"),
            execution_source("log:stderr", "stderr", stderr_path),
            execution_source("log:stdout", "stdout", stdout_path),
        ),
        key=lambda row: (row["kind"], row["role"], row["path"], row["file_sha256"]),
    )
    execution_record = ExecutionRecordArtifact(
        run_id="run-1",
        seed=11,
        spec_sha256=_h("spec"),
        output_kind="paper_cell",
        request_sha256=_h("request"),
        cwd=str(root.resolve()),
        environment_sha256={"PYTHONHASHSEED": _h("0")},
        sources=tuple(execution_sources),
        commands=(
            {
                "argv": [str(executable_path), str(helper_path), "--fixture"],
                "command_id": "fixture-command",
                "command_source_roles": [
                    "command-source:python",
                    "command-source:test",
                ],
                "input_roles": ["input:ground-truth"],
                "output_roles": ["output:prediction"],
                "returncode": 0,
                "stderr_role": "log:stderr",
                "stdout_role": "log:stdout",
            },
        ),
    )
    execution_record_path, execution_record_sha = _write(
        root / "execution-record.json", execution_record.to_dict()
    )

    manifest = {
        "community_prediction": community_binding,
        "domain": {
            "asset_name": "domain",
            "domain_sha256": domain["domain_sha256"],
            "file_sha256": domain_file_sha,
            "output_id": None,
            "path": domain_path,
            "template_file_sha256": domain_file_sha,
        },
        "execution_record": {
            "file_sha256": execution_record_sha,
            "path": execution_record_path,
        },
        "execution_llm_required": bool(domain["llm_policy"]["required"]),
        "execution_required_stages": list(domain["required_stages"]),
        "execution_trace": trace_binding,
        "explanations": [explanation_binding],
        "format_version": PRODUCER_MANIFEST_VERSION,
        "ground_truth": [gt_binding, edge_gt_binding, community_gt_binding],
        "manifest_sha256": "",
        "output_kind": "paper_cell",
        "predictions": [prediction_binding],
        "pricing": pricing_binding,
        "pricing_source_document": {
            "file_sha256": pricing_document_sha256,
            "path": pricing_document_path.name,
        },
        "request_sha256": _h("request"),
        "run_id": "run-1",
        "seed": 11,
        "spec_sha256": _h("spec"),
        "unit_id": "d1",
        "usage_sources": usage_bindings,
    }
    manifest["manifest_sha256"] = canonical_json_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    path = root / "producer-manifest.json"
    _write(path, manifest)
    return path


def _rewrite_execution_record(manifest_path: Path, mutate) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record_path = manifest_path.parent / manifest["execution_record"]["path"]
    record = json.loads(record_path.read_text(encoding="utf-8"))
    mutate(record)
    record["record_sha256"] = canonical_json_sha256(
        {key: value for key, value in record.items() if key != "record_sha256"}
    )
    record_path.write_bytes(_canonical(record))
    manifest["execution_record"]["file_sha256"] = hashlib.sha256(
        record_path.read_bytes()
    ).hexdigest()
    manifest["manifest_sha256"] = canonical_json_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    manifest_path.write_bytes(_canonical(manifest))


def test_producer_derives_complete_observations_from_typed_sources(tmp_path: Path) -> None:
    manifest_path = _build_case(tmp_path)
    evidence = produce_raw_evidence_from_manifest(manifest_path)

    assert evidence["format_version"] == "attackweaver.paper-cell-evidence.v4"
    observations = evidence["observations"]
    assert observations["graph_observations"] == [
        {"example_id": "g1", "label": True, "predicted": True},
        {"example_id": "g2", "label": False, "predicted": False},
    ]
    assert observations["node_observations"] == [
        {"label": True, "node_id": "n1", "predicted": True},
        {"label": False, "node_id": "n2", "predicted": False},
    ]
    assert observations["edge_observations"] == [
        {"edge_id": "e1", "label": 1, "score": 0.9},
        {"edge_id": "e2", "label": 0, "score": 0.1},
    ]
    assert observations["stage_seconds"] == {"match": 1.0}
    assert observations["llm_calls"][0]["prompt_tokens"] == 10
    assert "metrics" not in evidence and "labels" not in evidence
    provenance = evidence["producer_provenance"]
    assert provenance["manifest_path"] == str(manifest_path.resolve())
    assert provenance["manifest_file_sha256"] == hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert provenance["manifest_sha256"] == manifest_payload["manifest_sha256"]
    roles = [row["role"] for row in provenance["sources"]]
    assert roles == sorted(roles)
    assert len(roles) == len(set(roles)) == 19
    assert set(roles) == {
        "community_prediction",
        "domain",
        "execution_record",
        "execution_record_source:command-source:python",
        "execution_record_source:command-source:test",
        "execution_record_source:input:ground-truth",
        "execution_record_source:log:stderr",
        "execution_record_source:log:stdout",
        "execution_record_source:output:prediction",
        "execution_trace",
        f"explanation:s1:{manifest_payload['explanations'][0]['artifact_sha256']}",
        "ground_truth:community_ground_truth",
        "ground_truth:edge_ground_truth",
        "ground_truth:ground_truth",
        "llm_usage:call-1",
        "llm_usage_payload:call-1",
        "prediction:s1",
        "pricing:pricing",
        "pricing_source_document",
    }
    for row in provenance["sources"]:
        source_path = Path(row["path"])
        assert source_path.is_absolute()
        assert str(source_path.resolve()) == row["path"]
        assert hashlib.sha256(source_path.read_bytes()).hexdigest() == row[
            "file_sha256"
        ]
    assert verify_producer_provenance(evidence)["manifest_sha256"] == provenance[
        "manifest_sha256"
    ]

    available = {
        name: binding["file_sha256"]
        for name, binding in evidence["evaluation_domain"]["source_assets"].items()
    }
    available[evidence["domain_asset_name"]] = evidence["domain_file_sha256"]
    metrics = derive_observation_metrics(
        observations,
        planned_metrics=(
            "graph.accuracy",
            "node.coverage",
            "edge.roc_auc",
            "community_f1",
            "stage_seconds.match",
            "prompt_tokens",
            "estimated_cost_usd",
        ),
        unit_id="d1",
        scenario_id=None,
        evaluation_domain=evidence["evaluation_domain"],
        available_asset_sha256=available,
    )
    assert metrics == {
        "graph.accuracy": 1.0,
        "node.coverage": 1.0,
        "edge.roc_auc": 1.0,
        "community_f1": pytest.approx(2 / 3),
        "stage_seconds.match": 1.0,
        "prompt_tokens": 10.0,
        "estimated_cost_usd": 0.00004,
    }


def test_provenance_verifier_rejects_omitted_or_rewritten_rows(
    tmp_path: Path,
) -> None:
    evidence = dict(produce_raw_evidence_from_manifest(_build_case(tmp_path)))

    omitted = json.loads(json.dumps(evidence))
    omitted["producer_provenance"]["sources"].pop()
    with pytest.raises(ValueError, match="rebuilt producer envelope"):
        verify_producer_provenance(omitted)

    rewritten = json.loads(json.dumps(evidence))
    rewritten["producer_provenance"]["sources"][0]["file_sha256"] = _h(
        "rewritten-provenance"
    )
    with pytest.raises(ValueError, match="rebuilt producer envelope"):
        verify_producer_provenance(rewritten)

    missing = json.loads(json.dumps(evidence))
    del missing["producer_provenance"]
    with pytest.raises(TypeError, match="producer_provenance"):
        verify_producer_provenance(missing)


def test_provenance_verifier_supports_digest_relocation(tmp_path: Path) -> None:
    original = tmp_path / "original"
    original.mkdir()
    manifest_path = _build_case(original)
    evidence = dict(produce_raw_evidence_from_manifest(manifest_path))
    provenance = evidence["producer_provenance"]

    relocated = tmp_path / "relocated"
    relocated.mkdir()
    relocation = {}
    manifest_digest = provenance["manifest_file_sha256"]
    relocated_manifest = relocated / f"{manifest_digest}.json"
    shutil.copy2(manifest_path, relocated_manifest)
    relocation[manifest_digest] = relocated_manifest
    for row in provenance["sources"]:
        digest = row["file_sha256"]
        if digest in relocation:
            continue
        suffix = Path(row["path"]).suffix or ".bin"
        target = relocated / f"{digest}{suffix}"
        shutil.copy2(row["path"], target)
        relocation[digest] = target
    original.rename(tmp_path / "original-unavailable")

    verified = verify_producer_provenance(
        evidence, relocated_sources=relocation
    )
    assert verified["manifest_path"] == provenance["manifest_path"]


def test_producer_emits_focused_experiment_v3_without_request_field(
    tmp_path: Path,
) -> None:
    manifest_path = _build_case(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["output_kind"] = "experiment"
    manifest["request_sha256"] = None
    execution_path = tmp_path / manifest["execution_record"]["path"]
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    execution["output_kind"] = "experiment"
    execution["request_sha256"] = None
    execution["record_sha256"] = canonical_json_sha256(
        {key: value for key, value in execution.items() if key != "record_sha256"}
    )
    execution_path.write_bytes(_canonical(execution))
    manifest["execution_record"]["file_sha256"] = hashlib.sha256(
        execution_path.read_bytes()
    ).hexdigest()
    manifest["manifest_sha256"] = canonical_json_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    manifest_path.write_bytes(_canonical(manifest))

    evidence = produce_raw_evidence_from_manifest(manifest_path)
    assert evidence["format_version"] == "attackweaver-experiment-evidence-v3"
    assert "request_sha256" not in evidence


@pytest.mark.parametrize(
    ("option", "message"),
    [
        ({"extra_prediction_id": True}, "out-of-domain reconstructed node"),
        ({"explanation_edges": ("e1",)}, "cover the edge domain exactly"),
        ({"prediction_scenario": "wrong"}, "outside the ground-truth domain"),
        ({"drop_domain_node": True}, "domain node IDs/labels differ"),
        ({"wrong_domain_semantic": True}, "semantic hash differs"),
        ({"empty_llm": True}, "at least one traced LLM call"),
        ({"missing_stage": True}, "stages differ"),
        ({"omit_usage_source": True}, "cover traced LLM calls exactly"),
        ({"extra_usage_source": True}, "cover traced LLM calls exactly"),
    ],
)
def test_producer_fails_closed_on_incomplete_or_misbound_sources(
    tmp_path: Path, option: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        produce_raw_evidence_from_manifest(_build_case(tmp_path, **option))


def test_producer_rejects_file_hash_substitution(tmp_path: Path) -> None:
    manifest_path = _build_case(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["ground_truth"][0]["file_sha256"] = _h("substitution")
    manifest["manifest_sha256"] = canonical_json_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    manifest_path.write_bytes(_canonical(manifest))

    with pytest.raises(ValueError, match="file SHA-256 mismatch"):
        produce_raw_evidence_from_manifest(manifest_path)


def test_execution_record_rejects_tampered_non_cli_command_source(
    tmp_path: Path,
) -> None:
    manifest_path = _build_case(tmp_path)
    (tmp_path / "fixture-command.py").write_bytes(b"print('tampered')\n")
    with pytest.raises(ValueError, match="execution record source.*file SHA-256"):
        produce_raw_evidence_from_manifest(manifest_path)


@pytest.mark.parametrize("source_kind", ("input", "output"))
def test_execution_record_rejects_wrong_input_or_output_hash(
    tmp_path: Path, source_kind: str
) -> None:
    manifest_path = _build_case(tmp_path)

    def mutate(record):
        row = next(source for source in record["sources"] if source["kind"] == source_kind)
        row["file_sha256"] = _h(f"wrong-{source_kind}")

    _rewrite_execution_record(manifest_path, mutate)
    with pytest.raises(ValueError, match="execution record source.*file SHA-256"):
        produce_raw_evidence_from_manifest(manifest_path)


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("run_id", "wrong-run"),
        ("spec_sha256", "f" * 64),
        ("request_sha256", "e" * 64),
    ),
)
def test_execution_record_rejects_wrong_run_spec_or_request_binding(
    tmp_path: Path, field: str, value: object
) -> None:
    manifest_path = _build_case(tmp_path)
    _rewrite_execution_record(
        manifest_path, lambda record: record.__setitem__(field, value)
    )
    with pytest.raises(ValueError, match="run/spec/request binding"):
        produce_raw_evidence_from_manifest(manifest_path)


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("empty-commands", "commands must not be empty"),
        ("empty-sources", "sources must not be empty"),
        ("nonzero-returncode", "integer returncode 0"),
    ),
)
def test_execution_record_rejects_empty_self_signed_or_failed_commands(
    tmp_path: Path, mutation: str, message: str
) -> None:
    manifest_path = _build_case(tmp_path)

    def mutate(record):
        if mutation == "empty-commands":
            record["commands"] = []
        elif mutation == "empty-sources":
            record["sources"] = []
        else:
            record["commands"][0]["returncode"] = 1

    _rewrite_execution_record(manifest_path, mutate)
    with pytest.raises(ValueError, match=message):
        produce_raw_evidence_from_manifest(manifest_path)


def test_producer_rejects_pricing_source_document_substitution(
    tmp_path: Path,
) -> None:
    manifest_path = _build_case(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    document = tmp_path / manifest["pricing_source_document"]["path"]
    document.write_bytes(b"substituted pricing document\n")

    with pytest.raises(ValueError, match="pricing_source_document file SHA-256"):
        produce_raw_evidence_from_manifest(manifest_path)


def test_producer_rejects_stage_clock_and_resource_disagreement(
    tmp_path: Path,
) -> None:
    manifest_path = _build_case(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    trace_path = tmp_path / manifest["execution_trace"]["path"]
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    trace["stages"]["match"]["resource_snapshot"]["elapsed_seconds"] = 2.0
    trace["artifact_sha256"] = canonical_json_sha256(
        {key: value for key, value in trace.items() if key != "artifact_sha256"}
    )
    trace_path.write_bytes(_canonical(trace))
    manifest["execution_trace"]["artifact_sha256"] = trace["artifact_sha256"]
    manifest["execution_trace"]["file_sha256"] = hashlib.sha256(
        trace_path.read_bytes()
    ).hexdigest()
    manifest["manifest_sha256"] = canonical_json_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    manifest_path.write_bytes(_canonical(manifest))

    with pytest.raises(ValueError, match="monotonic interval differs"):
        produce_raw_evidence_from_manifest(manifest_path)


def test_producer_reopens_usage_source_and_checks_per_call_counts(
    tmp_path: Path,
) -> None:
    manifest_path = _build_case(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    binding = manifest["usage_sources"][0]
    usage_path = tmp_path / binding["path"]
    usage = json.loads(usage_path.read_text(encoding="utf-8"))
    usage["prompt_tokens"] = 999
    usage["artifact_sha256"] = canonical_json_sha256(
        {key: value for key, value in usage.items() if key != "artifact_sha256"}
    )
    usage_path.write_bytes(_canonical(usage))
    binding["artifact_sha256"] = usage["artifact_sha256"]
    binding["file_sha256"] = hashlib.sha256(usage_path.read_bytes()).hexdigest()
    trace_path = tmp_path / manifest["execution_trace"]["path"]
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    trace["llm_calls"][0]["usage_source_sha256"] = binding["file_sha256"]
    trace["artifact_sha256"] = canonical_json_sha256(
        {key: value for key, value in trace.items() if key != "artifact_sha256"}
    )
    trace_path.write_bytes(_canonical(trace))
    manifest["execution_trace"]["artifact_sha256"] = trace["artifact_sha256"]
    manifest["execution_trace"]["file_sha256"] = hashlib.sha256(
        trace_path.read_bytes()
    ).hexdigest()
    manifest["manifest_sha256"] = canonical_json_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    manifest_path.write_bytes(_canonical(manifest))

    with pytest.raises(ValueError, match="token counts differ from its raw source"):
        produce_raw_evidence_from_manifest(manifest_path)


def test_execution_trace_recorder_measures_stage_and_binds_raw_usage_source(
    tmp_path: Path,
) -> None:
    payload = tmp_path / "provider.json"
    payload.write_bytes(
        _canonical(_provider_usage_payload("call-live", 3, 2, 5))
    )
    recorder = ExecutionTraceRecorder(
        run_id="run-live",
        seed=5,
        spec_sha256=_h("live-spec"),
        unit_id="d1",
        scenario_ids=("s1",),
        domain_sha256=_h("live-domain"),
        prediction_sha256={"s1": _h("live-prediction")},
        llm_enabled=True,
        resource_policy=ResourcePolicy(
            host="disabled", gpu="disabled", nvidia_smi="disabled"
        ),
    )
    with recorder.stage("match"):
        sum(range(10))
    usage = recorder.record_llm_call_from_source(
        call_id="call-live",
        source_kind="provider_response",
        source_payload_path=payload,
        usage_artifact_path=tmp_path / "usage-live.json",
    )
    trace = recorder.build()
    bindings = recorder.usage_source_bindings(relative_to=tmp_path)
    trace_binding = recorder.write_trace(
        tmp_path / "trace-live.json", relative_to=tmp_path
    )

    assert tuple(trace.stages) == ("match",)
    assert trace.stages["match"]["ended_monotonic_ns"] > trace.stages["match"][
        "started_monotonic_ns"
    ]
    assert trace.llm_calls[0]["prompt_tokens"] == 3
    assert usage.source_payload_sha256 == hashlib.sha256(payload.read_bytes()).hexdigest()
    assert bindings[0]["source_payload_path"] == "provider.json"
    assert bindings[0]["file_sha256"] == trace.llm_calls[0][
        "usage_source_sha256"
    ]
    assert trace_binding["path"] == "trace-live.json"
    assert trace_binding["artifact_sha256"] == trace.artifact_sha256

    payload.write_bytes(_canonical({"tampered": True}))
    with pytest.raises(ValueError, match="changed after recording"):
        recorder.usage_source_bindings(relative_to=tmp_path)


def test_producer_rejects_trace_counts_that_differ_from_usage_artifact(
    tmp_path: Path,
) -> None:
    manifest_path = _build_case(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    trace_path = tmp_path / manifest["execution_trace"]["path"]
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    trace["llm_calls"][0]["prompt_tokens"] = 11
    trace["artifact_sha256"] = canonical_json_sha256(
        {key: value for key, value in trace.items() if key != "artifact_sha256"}
    )
    trace_path.write_bytes(_canonical(trace))
    manifest["execution_trace"]["artifact_sha256"] = trace["artifact_sha256"]
    manifest["execution_trace"]["file_sha256"] = hashlib.sha256(
        trace_path.read_bytes()
    ).hexdigest()
    manifest["manifest_sha256"] = canonical_json_sha256(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    )
    manifest_path.write_bytes(_canonical(manifest))

    with pytest.raises(ValueError, match="traced LLM call differs"):
        produce_raw_evidence_from_manifest(manifest_path)


def test_cli_writer_is_canonical_and_does_not_overwrite(tmp_path: Path) -> None:
    manifest = _build_case(tmp_path)
    output = tmp_path / "evidence.json"

    result = write_raw_evidence(manifest, output)
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert result["evidence_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert output.read_bytes() == _canonical(payload)
    with pytest.raises(FileExistsError):
        write_raw_evidence(manifest, output)


def test_execution_lineage_sources_are_verified_without_read_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _build_case(tmp_path)
    executable = Path(sys.executable).resolve()
    original = Path.read_bytes

    def guarded_read_bytes(path: Path) -> bytes:
        if path.resolve() == executable:
            raise AssertionError("execution lineage source was buffered in memory")
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
    evidence = produce_raw_evidence_from_manifest(manifest)
    assert evidence["run_id"] == "run-1"


def test_new_schemas_are_valid_json() -> None:
    root = Path(__file__).resolve().parents[1] / "schemas"
    for name in (
        "community_prediction.schema.json",
        "execution_trace.schema.json",
        "execution_record.schema.json",
        "pricing_artifact.schema.json",
        "raw_evidence_producer_manifest.schema.json",
        "llm_usage_source.schema.json",
        "provider_usage_payload.schema.json",
        "producer_provenance.schema.json",
        "experiment_evidence.schema.json",
    ):
        payload = json.loads((root / name).read_text(encoding="utf-8"))
        assert payload["$schema"].endswith("2020-12/schema")
