from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from attackweaver.baseline_training import (
    BaselineCheckpointManifest,
    PAPER_BASELINE_TRAINING_STEPS,
    load_baseline_training_config,
)
from attackweaver.baselines import load_baseline_config
from attackweaver.cli import main
from attackweaver.local_backend import (
    PAPER_BASE_MODEL_ID,
    PAPER_BASE_MODEL_REVISION,
)
from attackweaver.lora_training import (
    RUNTIME_PROMPT_FORMAT,
    TRAINING_MANIFEST_NAME,
    TRAINING_MANIFEST_SCHEMA_VERSION,
)
from attackweaver.graph import CanonicalEdge, CanonicalGraph, CanonicalNode, EntityType
from attackweaver.query import (
    canonical_graph_dict,
    canonical_graph_from_dict,
    canonical_graph_sha256,
)
from attackweaver.training import PAPER_GNN_TRAINING_STEPS
from attackweaver.paper_seed_training import (
    PAPER_BASELINE_METHODS,
    PAPER_GRAPH_IDS,
    PAPER_TRAINING_SEEDS,
    PaperSeedTrainingError,
    train_paper_seed_bundle,
    validate_paper_seed_bundle,
)
import attackweaver.paper_seed_training as paper_seed_training


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )


def _option(command: tuple[str, ...], name: str) -> str:
    return command[command.index(name) + 1]


def _prepared_inputs(tmp_path: Path):
    graphs = []
    for index, dataset_id in enumerate(PAPER_GRAPH_IDS):
        path = tmp_path / f"{dataset_id}.graph.json"
        graph = CanonicalGraph(
            nodes=(
                CanonicalNode(f"process:{index}", EntityType.PROCESS, f"p{index}"),
                CanonicalNode(f"file:{index}", EntityType.FILE, f"f{index}"),
            ),
            edges=(
                CanonicalEdge(
                    f"process:{index}",
                    "WRITE",
                    f"file:{index}",
                    first_timestamp=float(index),
                    last_timestamp=float(index + 1),
                ),
            ),
        )
        _write_json(path, canonical_graph_dict(graph))
        graphs.append(path)
    simple = {}
    for name in (
        "pairs",
        "split",
        "report_embeddings",
        "corpus",
        "runtime_protocol",
        "corpus_provenance",
        "evaluation_manifest",
    ):
        path = tmp_path / f"{name}.json"
        path.write_text(name + "\n", encoding="utf-8")
        simple[name] = path

    query_root = tmp_path / "query-review"
    query_root.mkdir()
    query_entries = []
    for index in range(26):
        scenario_id = f"scenario-{index:02d}"
        path = query_root / f"query-{index:02d}.json"
        payload = {
            "artifact_id": f"query:{scenario_id}",
            "artifact_sha256": _sha_bytes(f"artifact-{index}".encode()),
            "edge_count": 1,
            "graph_sha256": _sha_bytes(f"query-graph-{index}".encode()),
            "node_count": 2,
        }
        _write_json(path, payload)
        query_entries.append(
            SimpleNamespace(
                scenario_id=scenario_id,
                query_artifact_path=path.name,
                query_artifact_file_sha256=_sha_file(path),
                query_artifact_id=payload["artifact_id"],
                query_artifact_sha256=payload["artifact_sha256"],
                graph_sha256=payload["graph_sha256"],
                node_count=payload["node_count"],
                edge_count=payload["edge_count"],
            )
        )
    query_manifest = query_root / "query-review-bundle.json"
    query_manifest.write_text("query bundle\n", encoding="utf-8")
    verification_payload = {
        "format_version": "test-query-bundle-verification",
        "entries": [entry.scenario_id for entry in query_entries],
    }
    query_verification = tmp_path / "query-bundle-verification.json"
    _write_json(query_verification, verification_payload)
    verification = SimpleNamespace(
        entries=tuple(query_entries),
        bundle_sha256="b" * 64,
        scenario_registry_file_sha256="c" * 64,
        scenario_registry_sha256="d" * 64,
        verification_sha256="e" * 64,
        to_dict=lambda: verification_payload,
    )
    inputs = {
        "graphs": tuple(graphs),
        "query_bundle_manifest": query_manifest,
        "query_bundle_verification": query_verification,
        "query_artifact_root": query_root,
        "repository_root": Path.cwd(),
        "transe_config": Path("configs/paper.json").resolve(),
        "baseline_configs": tuple(
            Path(path).resolve()
            for path in (
                "configs/baselines/apt_cglp.json",
                "configs/baselines/deephunter.json",
                "configs/baselines/isonet_plus_plus.json",
                "configs/baselines/poirot.json",
                "configs/baselines/provg_searcher.json",
            )
        ),
        "baseline_training_config": Path(
            "configs/baselines/training.json"
        ).resolve(),
        "lora_config": Path("configs/lora_qwen2.5-14b.json").resolve(),
        **simple,
    }
    return inputs, verification


def _fake_training_runner(calls: list[tuple[str, ...]]):
    def run(command, *, check, shell):
        command = tuple(str(value) for value in command)
        assert check is False
        assert shell is False
        calls.append(command)
        action = command[3]
        seed = int(_option(command, "--seed"))

        if action == "train-transe":
            checkpoint = Path(_option(command, "--output"))
            manifest = Path(_option(command, "--manifest"))
            checkpoint.write_bytes(f"transe-{seed}".encode())
            graph_paths = tuple(
                Path(command[index + 1])
                for index, value in enumerate(command)
                if value == "--graph"
            )
            graph_rows = [
                {
                    "source_kind": "provenance_graph",
                    "path": str(path),
                    "file_sha256": _sha_file(path),
                    "graph_sha256": canonical_graph_sha256(
                        canonical_graph_from_dict(
                            json.loads(path.read_text(encoding="utf-8"))
                        )
                    ),
                    "node_count": 2,
                    "edge_count": 1,
                }
                for path in graph_paths
            ]
            query_paths = tuple(
                Path(command[index + 1])
                for index, value in enumerate(command)
                if value == "--query-artifact"
            )
            graph_rows.extend(
                {
                    "source_kind": "verified_query_artifact",
                    "path": str(path),
                    "file_sha256": _sha_file(path),
                    "query_artifact_id": payload["artifact_id"],
                    "query_artifact_sha256": payload["artifact_sha256"],
                    "graph_sha256": payload["graph_sha256"],
                    "node_count": payload["node_count"],
                    "edge_count": payload["edge_count"],
                }
                for path in query_paths
                for payload in [json.loads(path.read_text(encoding="utf-8"))]
            )
            _write_json(
                manifest,
                {
                    "format_version": "attackweaver-transe-training-manifest-v1",
                    "fit_scope": "all-unlabeled-provenance-and-query-graphs",
                    "graphs": graph_rows,
                    "graph_bundle_sha256": _sha_bytes(
                        json.dumps(
                            [row["graph_sha256"] for row in graph_rows],
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode()
                    ),
                    "configuration": {
                        "seed": seed,
                        "device": "cuda",
                        "embedding_dim": 32,
                    },
                    "configuration_sha256": "1" * 64,
                    "checkpoint_path": str(checkpoint),
                    "checkpoint_sha256": _sha_file(checkpoint),
                    "entity_count": 8,
                    "relation_count": 4,
                    "training_triple_count": 8,
                    "loss_history": [1.0],
                },
            )
        elif action == "train-matcher":
            matcher = Path(_option(command, "--matcher-output"))
            joint = Path(_option(command, "--joint-checkpoint"))
            manifest = Path(_option(command, "--manifest"))
            transe = Path(_option(command, "--transe"))
            matcher.write_bytes(f"matcher-{seed}".encode())
            joint.write_bytes(f"joint-{seed}".encode())
            _write_json(
                manifest,
                {
                    "format_version": "attackweaver-matcher-training-manifest-v1",
                    "pairs_path": _option(command, "--pairs"),
                    "pair_dataset": {"sha256": "2" * 64},
                    "pair_split": {"sha256": "3" * 64},
                    "transe_checkpoint_path": str(transe),
                    "transe_checkpoint_sha256": _sha_file(transe),
                    "matching_configuration": {"layers": 5},
                    "matching_configuration_sha256": "4" * 64,
                    "training_seed": seed,
                    "sampling": "without_replacement",
                    "start_step": 0,
                    "final_step": PAPER_GNN_TRAINING_STEPS,
                    "paper_training_steps": PAPER_GNN_TRAINING_STEPS,
                    "complete": True,
                    "last_result": None,
                    "joint_checkpoint_path": str(joint),
                    "joint_checkpoint_sha256": _sha_file(joint),
                    "matcher_checkpoint_path": str(matcher),
                    "matcher_checkpoint_sha256": _sha_file(matcher),
                },
            )
        elif action == "train-baseline":
            checkpoint = Path(_option(command, "--checkpoint"))
            manifest = Path(_option(command, "--manifest"))
            checkpoint.write_bytes(
                f"baseline-{Path(_option(command, '--baseline-config')).stem}-{seed}".encode()
            )
            baseline = replace(
                load_baseline_config(_option(command, "--baseline-config")), seed=seed
            )
            training = replace(
                load_baseline_training_config(_option(command, "--training-config")),
                seed=seed,
                device="cuda",
            )
            is_poirot = baseline.method == "Poirot"
            report_hash = "8" * 64 if baseline.method == "APT-CGLP" else None
            sidecar = BaselineCheckpointManifest(
                method=baseline.method,
                baseline_config=baseline.to_dict(),
                training_config=training.to_dict(),
                pair_dataset_manifest_sha256="5" * 64,
                pair_dataset_file_sha256="6" * 64,
                pair_split_manifest_sha256="7" * 64,
                transe_checkpoint_sha256=_sha_file(Path(_option(command, "--transe"))),
                report_embedding_artifact_sha256=report_hash,
                report_embedding_file_sha256=report_hash,
                current_step=0 if is_poirot else PAPER_BASELINE_TRAINING_STEPS,
                sampler_next_step=0 if is_poirot else PAPER_BASELINE_TRAINING_STEPS,
                completion_status=(
                    "not_applicable_complete" if is_poirot else "paper_release_complete"
                ),
                checkpoint_artifact_sha256=_sha_file(checkpoint),
                model_state_sha256="9" * 64,
            )
            _write_json(manifest, sidecar.to_dict())
        elif action == "train-lora":
            output = Path(_option(command, "--output-dir"))
            output.mkdir()
            artifact = output / "adapter_model.safetensors"
            artifact.write_bytes(f"adapter-{seed}".encode())
            _write_json(
                output / TRAINING_MANIFEST_NAME,
                {
                    "schema_version": TRAINING_MANIFEST_SCHEMA_VERSION,
                    "status": "complete",
                    "base_model": {
                        "id": PAPER_BASE_MODEL_ID,
                        "revision": PAPER_BASE_MODEL_REVISION,
                        "revision_sha256": _sha_bytes(
                            PAPER_BASE_MODEL_REVISION.encode()
                        ),
                        "coordinate_sha256": _sha_bytes(
                            (PAPER_BASE_MODEL_ID + "\0" + PAPER_BASE_MODEL_REVISION).encode()
                        ),
                    },
                    "config": {
                        "values": {"seed": seed, "max_length": 2048},
                        "sha256": _sha_bytes(str(seed).encode()),
                    },
                    "corpus": {
                        "sha256": "a" * 64,
                        "evaluation_manifest": {"sha256": "b" * 64},
                        "runtime_protocol": {
                            "format": RUNTIME_PROMPT_FORMAT,
                            "records": 3915,
                            "sha256": "c" * 64,
                        },
                    },
                    "execution_contract": {"required_device": "cuda"},
                    "execution_runtime": {
                        "cuda_device_index": 0,
                        "cuda_device_name": "Synthetic A100 80GB",
                        "cuda_runtime_version": "12.1",
                        "model_devices": ["cuda:0"],
                        "torch_version": "2.5.0",
                        "trainer_device": "cuda:0",
                    },
                    "training_contract": {
                        "prompt_format": RUNTIME_PROMPT_FORMAT,
                        "supervision": "output_tokens_only",
                    },
                    "artifacts": [
                        {
                            "path": artifact.name,
                            "bytes": artifact.stat().st_size,
                            "sha256": _sha_file(artifact),
                        }
                    ],
                },
            )
        else:  # pragma: no cover - command inventory is closed above
            raise AssertionError(action)
        return SimpleNamespace(returncode=0)

    return run


def test_five_seed_training_bundle_executes_and_verifies_closed_cuda_dag(
    tmp_path, monkeypatch
):
    prepared, verification = _prepared_inputs(tmp_path)
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(
        paper_seed_training,
        "verify_query_review_bundle",
        lambda *args, **kwargs: verification,
    )
    monkeypatch.setattr(
        paper_seed_training.subprocess, "run", _fake_training_runner(calls)
    )
    output = tmp_path / "models" / "seeds"
    manifest = train_paper_seed_bundle(
        **prepared,
        output_root=output,
        device="cuda",
    )

    assert len(calls) == len(PAPER_TRAINING_SEEDS) * 8
    assert {int(_option(command, "--seed")) for command in calls} == set(
        PAPER_TRAINING_SEEDS
    )
    assert all(
        _option(command, "--device") == "cuda"
        for command in calls
        if command[3] in {
            "train-transe",
            "train-matcher",
            "train-baseline",
            "train-lora",
        }
    )
    assert tuple(
        row["dataset_id"] for row in manifest["training_inputs"]["graphs"]
    ) == PAPER_GRAPH_IDS
    transe_calls = [command for command in calls if command[3] == "train-transe"]
    assert all(command.count("--query-artifact") == 26 for command in transe_calls)
    assert all("--require-complete-paper-fit-scope" in command for command in transe_calls)
    assert len(manifest["training_inputs"]["query_bundle"]["query_artifacts"]) == 26
    assert validate_paper_seed_bundle(output) == manifest


def test_complete_paper_transe_scope_rejects_only_eight_provenance_graphs(
    tmp_path, capsys
):
    prepared, _verification = _prepared_inputs(tmp_path)
    arguments = ["train-transe"]
    for graph in prepared["graphs"]:
        arguments.extend(("--graph", str(graph)))
    arguments.extend(
        (
            "--require-complete-paper-fit-scope",
            "--config",
            str(prepared["transe_config"]),
            "--output",
            str(tmp_path / "transe.pt"),
        )
    )
    with pytest.raises(SystemExit) as exc:
        main(arguments)
    assert exc.value.code == 2
    assert "26 unique verified query artifacts" in capsys.readouterr().err


def test_bundle_validation_rejects_cross_seed_corpus_drift(tmp_path, monkeypatch):
    prepared, verification = _prepared_inputs(tmp_path)
    monkeypatch.setattr(
        paper_seed_training,
        "verify_query_review_bundle",
        lambda *args, **kwargs: verification,
    )
    monkeypatch.setattr(
        paper_seed_training.subprocess, "run", _fake_training_runner([])
    )
    output = tmp_path / "seeds"
    train_paper_seed_bundle(**prepared, output_root=output, device="cuda")
    manifest_path = output / "2027" / "qwen-lora" / TRAINING_MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["corpus"]["sha256"] = "d" * 64
    _write_json(manifest_path, manifest)

    with pytest.raises(PaperSeedTrainingError, match="differ beyond the seed"):
        validate_paper_seed_bundle(output)
