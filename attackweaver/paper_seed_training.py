"""First-party five-seed model training bundle for paper reproduction.

The paper plan evaluates seeds 2026--2030.  This module makes the corresponding
TransE, matcher, and LoRA checkpoints explicit outputs of the reproduction DAG
instead of assuming that seed-specific models were placed in the workspace by
an external caller.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Mapping, Sequence, Tuple, Union

from .baseline_training import load_baseline_checkpoint_manifest
from .json_protocol import parse_strict_json_object
from .local_backend import load_verified_adapter_manifest
from .lora_training import TRAINING_MANIFEST_NAME
from .matcher_inference import verify_matcher_checkpoint_seed
from .query import canonical_graph_from_dict, canonical_graph_sha256
from .query_bundle import verify_query_review_bundle


PAPER_TRAINING_SEEDS: Tuple[int, ...] = (2026, 2027, 2028, 2029, 2030)
PAPER_SEED_BUNDLE_VERSION = "attackweaver.paper-seed-training-bundle.v1"
PAPER_BASELINE_METHODS: Tuple[str, ...] = (
    "APT-CGLP",
    "DeepHunter",
    "IsoNet++",
    "Poirot",
    "ProvG-Searcher",
)
PAPER_GRAPH_IDS: Tuple[str, ...] = (
    "e3-trace",
    "e3-theia",
    "e3-cadets",
    "e3-clearscope",
    "e5-theia",
    "e5-cadets",
    "optc",
    "atlas",
)
_BASELINE_SLUGS = {
    "APT-CGLP": "apt-cglp",
    "DeepHunter": "deephunter",
    "IsoNet++": "isonet-plus-plus",
    "Poirot": "poirot",
    "ProvG-Searcher": "provg-searcher",
}


class PaperSeedTrainingError(RuntimeError):
    """Raised when a seed-specific training command or artifact is invalid."""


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
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _strict_object(path: Path, name: str) -> Mapping[str, object]:
    try:
        return parse_strict_json_object(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise PaperSeedTrainingError(f"cannot load strict {name}: {exc}") from exc


def _write_canonical(path: Path, payload: Mapping[str, object]) -> None:
    encoded = _canonical_bytes(payload) + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def _identity(path: Path, relative_to: Path) -> Mapping[str, object]:
    if path.is_symlink() or not path.is_file():
        raise PaperSeedTrainingError(f"training output is missing or unsafe: {path}")
    return {
        "bytes": path.stat().st_size,
        "path": path.relative_to(relative_to).as_posix(),
        "sha256": _sha256_file(path),
    }


def _input_identity(path: Path) -> Mapping[str, object]:
    if path.is_symlink() or not path.is_file():
        raise PaperSeedTrainingError(f"training input is missing or unsafe: {path}")
    return {"bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def _graph_input_identity(path: Path) -> Mapping[str, object]:
    identity = dict(_input_identity(path))
    try:
        graph = canonical_graph_from_dict(_strict_object(path, "provenance graph"))
    except (TypeError, ValueError) as exc:
        raise PaperSeedTrainingError(f"invalid provenance graph {path}: {exc}") from exc
    identity["graph_sha256"] = canonical_graph_sha256(graph)
    return identity


def _validate_input_identity(value: object, *, fields: set[str]) -> None:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise PaperSeedTrainingError("training-input identity has invalid fields")
    size = value["bytes"]
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise PaperSeedTrainingError("training-input byte count is invalid")
    for name in fields - {"bytes"}:
        digest = value[name]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise PaperSeedTrainingError(f"training-input {name} is invalid")


def _validate_training_inputs(value: object) -> Mapping[str, object]:
    expected = {
        "baseline_configs",
        "baseline_training_config",
        "corpus",
        "corpus_provenance",
        "evaluation_manifest",
        "graphs",
        "lora_config",
        "pairs",
        "query_bundle",
        "report_embeddings",
        "runtime_protocol",
        "split",
        "transe_config",
    }
    if not isinstance(value, Mapping) or set(value) != expected:
        raise PaperSeedTrainingError("paper seed training-input lineage is invalid")
    graphs = value["graphs"]
    if (
        not isinstance(graphs, list)
        or len(graphs) != len(PAPER_GRAPH_IDS)
        or any(not isinstance(graph, Mapping) for graph in graphs)
        or tuple(graph.get("dataset_id") for graph in graphs) != PAPER_GRAPH_IDS
        or not isinstance(value["baseline_configs"], Mapping)
        or set(value["baseline_configs"]) != set(PAPER_BASELINE_METHODS)
    ):
        raise PaperSeedTrainingError("paper seed training-input coverage is invalid")
    for graph in graphs:
        if set(graph) != {"dataset_id", "bytes", "sha256", "graph_sha256"}:
            raise PaperSeedTrainingError("graph training-input identity is invalid")
        _validate_input_identity(
            {name: graph[name] for name in ("bytes", "sha256", "graph_sha256")},
            fields={"bytes", "sha256", "graph_sha256"},
        )
    for identity in value["baseline_configs"].values():
        _validate_input_identity(identity, fields={"bytes", "sha256"})
    for name in expected - {"graphs", "baseline_configs", "query_bundle"}:
        _validate_input_identity(value[name], fields={"bytes", "sha256"})

    query_bundle = value["query_bundle"]
    query_fields = {
        "bundle_manifest",
        "bundle_sha256",
        "query_artifacts",
        "scenario_registry_file_sha256",
        "scenario_registry_sha256",
        "verification_receipt",
        "verification_sha256",
    }
    if not isinstance(query_bundle, Mapping) or set(query_bundle) != query_fields:
        raise PaperSeedTrainingError("query-bundle training lineage is invalid")
    _validate_input_identity(
        query_bundle["bundle_manifest"], fields={"bytes", "sha256"}
    )
    _validate_input_identity(
        query_bundle["verification_receipt"], fields={"bytes", "sha256"}
    )
    for name in (
        "bundle_sha256",
        "scenario_registry_file_sha256",
        "scenario_registry_sha256",
        "verification_sha256",
    ):
        _validate_input_identity(
            {"bytes": 0, "sha256": query_bundle[name]},
            fields={"bytes", "sha256"},
        )
    query_artifacts = query_bundle["query_artifacts"]
    expected_query_fields = {
        "artifact_id",
        "artifact_sha256",
        "bytes",
        "edge_count",
        "file_sha256",
        "graph_sha256",
        "node_count",
        "scenario_id",
    }
    if (
        not isinstance(query_artifacts, list)
        or len(query_artifacts) != 26
        or any(
            not isinstance(row, Mapping) or set(row) != expected_query_fields
            for row in query_artifacts
        )
    ):
        raise PaperSeedTrainingError(
            "query-bundle lineage must cover 26 unique query artifacts"
        )
    scenario_ids = [row["scenario_id"] for row in query_artifacts]
    artifact_ids = [row["artifact_id"] for row in query_artifacts]
    if (
        not all(isinstance(value, str) for value in scenario_ids + artifact_ids)
        or len(set(scenario_ids)) != 26
        or len(set(artifact_ids)) != 26
    ):
        raise PaperSeedTrainingError(
            "query-bundle lineage must cover 26 unique query artifacts"
        )
    for row in query_artifacts:
        if (
            not isinstance(row["scenario_id"], str)
            or not row["scenario_id"]
            or row["artifact_id"] != f"query:{row['scenario_id']}"
        ):
            raise PaperSeedTrainingError("query artifact scenario binding is invalid")
        for count_name in ("node_count", "edge_count"):
            count = row[count_name]
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise PaperSeedTrainingError("query artifact graph count is invalid")
        _validate_input_identity(
            {
                "bytes": row["bytes"],
                "file_sha256": row["file_sha256"],
                "artifact_sha256": row["artifact_sha256"],
                "graph_sha256": row["graph_sha256"],
            },
            fields={
                "bytes",
                "file_sha256",
                "artifact_sha256",
                "graph_sha256",
            },
        )
    return value


def _verified_query_training_inputs(
    *,
    manifest_path: Path,
    verification_path: Path,
    artifact_root: Path,
    repository_root: Path,
) -> tuple[Tuple[Path, ...], Mapping[str, object]]:
    """Reverify and enumerate the exact 26 query graphs used by TransE."""

    try:
        verification = verify_query_review_bundle(
            manifest_path,
            repository_root=repository_root,
            artifact_root=artifact_root,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise PaperSeedTrainingError("query-review bundle verification failed") from exc
    receipt = _strict_object(verification_path, "query-bundle verification receipt")
    if receipt != verification.to_dict():
        raise PaperSeedTrainingError(
            "query-bundle verification receipt differs from live verification"
        )
    root = artifact_root.resolve(strict=True)
    paths = []
    artifacts = []
    for entry in verification.entries:
        path = root / entry.query_artifact_path
        try:
            resolved = path.resolve(strict=True)
            resolved.relative_to(root)
        except (OSError, ValueError) as exc:
            raise PaperSeedTrainingError(
                "query artifact escapes or is absent from its verified root"
            ) from exc
        identity = _input_identity(path)
        if identity["sha256"] != entry.query_artifact_file_sha256:
            raise PaperSeedTrainingError(
                "query artifact changed after query-bundle verification"
            )
        paths.append(path)
        artifacts.append(
            {
                "artifact_id": entry.query_artifact_id,
                "artifact_sha256": entry.query_artifact_sha256,
                "bytes": identity["bytes"],
                "edge_count": entry.edge_count,
                "file_sha256": identity["sha256"],
                "graph_sha256": entry.graph_sha256,
                "node_count": entry.node_count,
                "scenario_id": entry.scenario_id,
            }
        )
    return tuple(paths), {
        "bundle_manifest": _input_identity(manifest_path),
        "bundle_sha256": verification.bundle_sha256,
        "query_artifacts": artifacts,
        "scenario_registry_file_sha256": (
            verification.scenario_registry_file_sha256
        ),
        "scenario_registry_sha256": verification.scenario_registry_sha256,
        "verification_receipt": _input_identity(verification_path),
        "verification_sha256": verification.verification_sha256,
    }


def _replace_training_paths(
    *,
    transe_manifest_path: Path,
    matcher_manifest_path: Path,
    final_seed_root: Path,
) -> None:
    """Replace staging-only paths with their final bundle coordinates."""

    transe = dict(_strict_object(transe_manifest_path, "TransE manifest"))
    transe["checkpoint_path"] = str(final_seed_root / "transe.pt")
    _write_canonical(transe_manifest_path, transe)

    matcher = dict(_strict_object(matcher_manifest_path, "matcher manifest"))
    matcher["transe_checkpoint_path"] = str(final_seed_root / "transe.pt")
    matcher["joint_checkpoint_path"] = str(final_seed_root / "matcher.joint.pt")
    matcher["matcher_checkpoint_path"] = str(final_seed_root / "matcher.pt")
    _write_canonical(matcher_manifest_path, matcher)


def _validate_seed_outputs(
    *,
    seed: int,
    seed_root: Path,
    bundle_root: Path,
    training_inputs: Mapping[str, object],
) -> Mapping[str, object]:
    training_inputs_sha256 = _sha256_json(training_inputs)
    transe_path = seed_root / "transe.pt"
    transe_manifest_path = seed_root / "transe.manifest.json"
    matcher_path = seed_root / "matcher.pt"
    matcher_joint_path = seed_root / "matcher.joint.pt"
    matcher_manifest_path = seed_root / "matcher.manifest.json"
    lora_manifest_path = seed_root / "qwen-lora" / TRAINING_MANIFEST_NAME

    transe = _strict_object(transe_manifest_path, "TransE manifest")
    configuration = transe.get("configuration")
    if (
        not isinstance(configuration, Mapping)
        or configuration.get("seed") != seed
        or configuration.get("device") != "cuda"
    ):
        raise PaperSeedTrainingError(
            "TransE manifest must bind its bundle seed and CUDA training"
        )
    if transe.get("checkpoint_sha256") != _sha256_file(transe_path):
        raise PaperSeedTrainingError("TransE checkpoint differs from its training manifest")
    graph_rows = transe.get("graphs")
    provenance_inputs = training_inputs["graphs"]
    query_bundle = training_inputs["query_bundle"]
    assert isinstance(provenance_inputs, list)
    assert isinstance(query_bundle, Mapping)
    query_inputs = query_bundle["query_artifacts"]
    assert isinstance(query_inputs, list)
    if (
        transe.get("fit_scope") != "all-unlabeled-provenance-and-query-graphs"
        or not isinstance(graph_rows, list)
        or len(graph_rows) != len(PAPER_GRAPH_IDS) + 26
    ):
        raise PaperSeedTrainingError(
            "TransE manifest lacks the complete provenance/query fit scope"
        )
    for observed, expected in zip(graph_rows[: len(PAPER_GRAPH_IDS)], provenance_inputs):
        if (
            not isinstance(observed, Mapping)
            or observed.get("source_kind") != "provenance_graph"
            or observed.get("file_sha256") != expected["sha256"]
            or observed.get("graph_sha256") != expected["graph_sha256"]
        ):
            raise PaperSeedTrainingError(
                "TransE provenance-graph lineage differs from bundle inputs"
            )
    for observed, expected in zip(graph_rows[len(PAPER_GRAPH_IDS) :], query_inputs):
        if (
            not isinstance(observed, Mapping)
            or observed.get("source_kind") != "verified_query_artifact"
            or observed.get("file_sha256") != expected["file_sha256"]
            or observed.get("query_artifact_id") != expected["artifact_id"]
            or observed.get("query_artifact_sha256")
            != expected["artifact_sha256"]
            or observed.get("graph_sha256") != expected["graph_sha256"]
        ):
            raise PaperSeedTrainingError(
                "TransE query-graph lineage differs from verified query bundle"
            )
    graph_hashes = [row["graph_sha256"] for row in graph_rows]
    if transe.get("graph_bundle_sha256") != _sha256_json(graph_hashes):
        raise PaperSeedTrainingError("TransE graph-bundle digest is invalid")

    try:
        verify_matcher_checkpoint_seed(
            manifest_path=matcher_manifest_path,
            checkpoint_path=matcher_path,
            transe_checkpoint_path=transe_path,
            expected_training_seed=seed,
            require_complete=True,
        )
    except RuntimeError as exc:
        raise PaperSeedTrainingError(
            "matcher checkpoint/manifest closure is invalid"
        ) from exc
    matcher = _strict_object(matcher_manifest_path, "matcher manifest")
    if matcher.get("joint_checkpoint_sha256") != _sha256_file(matcher_joint_path):
        raise PaperSeedTrainingError("joint matcher checkpoint digest is invalid")

    try:
        _adapter_root, lora = load_verified_adapter_manifest(lora_manifest_path)
    except RuntimeError as exc:
        raise PaperSeedTrainingError("LoRA adapter manifest is invalid") from exc
    lora_config = lora.get("config")
    values = None if not isinstance(lora_config, Mapping) else lora_config.get("values")
    if not isinstance(values, Mapping) or values.get("seed") != seed:
        raise PaperSeedTrainingError("LoRA manifest seed differs from its bundle seed")
    execution_contract = lora.get("execution_contract")
    execution_runtime = lora.get("execution_runtime")
    runtime_fields = {
        "cuda_device_index",
        "cuda_device_name",
        "cuda_runtime_version",
        "model_devices",
        "torch_version",
        "trainer_device",
    }
    if (
        execution_contract != {"required_device": "cuda"}
        or not isinstance(execution_runtime, Mapping)
        or set(execution_runtime) != runtime_fields
    ):
        raise PaperSeedTrainingError(
            "LoRA manifest lacks its required observed CUDA runtime"
        )
    cuda_index = execution_runtime["cuda_device_index"]
    model_devices = execution_runtime["model_devices"]
    if (
        isinstance(cuda_index, bool)
        or not isinstance(cuda_index, int)
        or cuda_index < 0
        or not isinstance(model_devices, list)
        or not model_devices
        or any(
            not isinstance(value, str) or not value.startswith("cuda")
            for value in model_devices
        )
        or not isinstance(execution_runtime["trainer_device"], str)
        or not execution_runtime["trainer_device"].startswith("cuda")
        or any(
            not isinstance(execution_runtime[name], str)
            or not execution_runtime[name]
            for name in (
                "cuda_device_name",
                "cuda_runtime_version",
                "torch_version",
            )
        )
    ):
        raise PaperSeedTrainingError("LoRA observed CUDA runtime is invalid")

    baseline_records = {}
    for method in PAPER_BASELINE_METHODS:
        slug = _BASELINE_SLUGS[method]
        checkpoint_path = seed_root / "baselines" / f"{slug}.pt"
        manifest_path = seed_root / "baselines" / f"{slug}.manifest.json"
        try:
            baseline = load_baseline_checkpoint_manifest(manifest_path)
        except RuntimeError as exc:
            raise PaperSeedTrainingError(
                f"{method} checkpoint manifest is invalid"
            ) from exc
        if (
            baseline.method != method
            or baseline.baseline_config.get("seed") != seed
            or baseline.training_config.get("seed") != seed
            or baseline.training_config.get("device") != "cuda"
            or not baseline.is_paper_complete
            or baseline.transe_checkpoint_sha256 != _sha256_file(transe_path)
            or baseline.checkpoint_artifact_sha256 != _sha256_file(checkpoint_path)
        ):
            raise PaperSeedTrainingError(
                f"{method} checkpoint/manifest/seed closure is invalid"
            )
        baseline_records[method] = {
            "checkpoint": _identity(checkpoint_path, bundle_root),
            "manifest": _identity(manifest_path, bundle_root),
        }

    lora_artifacts = lora.get("artifacts")
    assert isinstance(lora_artifacts, list)  # verified by the loader
    record = {
        "baselines": baseline_records,
        "lora_artifacts": [
            _identity(seed_root / "qwen-lora" / str(item["path"]), bundle_root)
            for item in lora_artifacts
        ],
        "lora_manifest": _identity(lora_manifest_path, bundle_root),
        "matcher_checkpoint": _identity(matcher_path, bundle_root),
        "matcher_joint_checkpoint": _identity(matcher_joint_path, bundle_root),
        "matcher_manifest": _identity(matcher_manifest_path, bundle_root),
        "seed": seed,
        "transe_checkpoint": _identity(transe_path, bundle_root),
        "transe_manifest": _identity(transe_manifest_path, bundle_root),
        "training_inputs_sha256": training_inputs_sha256,
    }
    record["record_sha256"] = _sha256_json(record)
    return record


def _validate_cross_seed_training_lineage(bundle_root: Path) -> None:
    """Allow only the declared seed to vary across the five training runs."""

    lineages = []
    for seed in PAPER_TRAINING_SEEDS:
        seed_root = bundle_root / str(seed)
        transe = _strict_object(
            seed_root / "transe.manifest.json", "TransE manifest"
        )
        transe_config = transe.get("configuration")
        if not isinstance(transe_config, Mapping):
            raise PaperSeedTrainingError("TransE manifest lacks configuration")
        transe_values = dict(transe_config)
        if transe_values.pop("seed", None) != seed:
            raise PaperSeedTrainingError("TransE manifest seed lineage is invalid")

        matcher = _strict_object(
            seed_root / "matcher.manifest.json", "matcher manifest"
        )
        if matcher.get("training_seed") != seed:
            raise PaperSeedTrainingError("matcher manifest seed lineage is invalid")

        _adapter_root, lora = load_verified_adapter_manifest(
            seed_root / "qwen-lora" / TRAINING_MANIFEST_NAME
        )
        raw_lora_config = lora.get("config")
        raw_lora_values = (
            None
            if not isinstance(raw_lora_config, Mapping)
            else raw_lora_config.get("values")
        )
        if not isinstance(raw_lora_values, Mapping):
            raise PaperSeedTrainingError("LoRA manifest lacks configuration values")
        lora_values = dict(raw_lora_values)
        if lora_values.pop("seed", None) != seed:
            raise PaperSeedTrainingError("LoRA manifest seed lineage is invalid")

        baseline_lineage = {}
        for method in PAPER_BASELINE_METHODS:
            slug = _BASELINE_SLUGS[method]
            baseline = load_baseline_checkpoint_manifest(
                seed_root / "baselines" / f"{slug}.manifest.json"
            )
            baseline_config = dict(baseline.baseline_config)
            training_config = dict(baseline.training_config)
            if (
                baseline_config.pop("seed", None) != seed
                or training_config.pop("seed", None) != seed
            ):
                raise PaperSeedTrainingError(
                    f"{method} checkpoint seed lineage is invalid"
                )
            baseline_config.pop("config_sha256", None)
            training_config.pop("config_sha256", None)
            baseline_lineage[method] = {
                "baseline_configuration_except_seed": baseline_config,
                "pair_dataset_file_sha256": baseline.pair_dataset_file_sha256,
                "pair_dataset_manifest_sha256": (
                    baseline.pair_dataset_manifest_sha256
                ),
                "pair_split_manifest_sha256": baseline.pair_split_manifest_sha256,
                "report_embedding_artifact_sha256": (
                    baseline.report_embedding_artifact_sha256
                ),
                "report_embedding_file_sha256": baseline.report_embedding_file_sha256,
                "training_configuration_except_seed": training_config,
            }

        lineages.append(
            {
                "baselines": baseline_lineage,
                "lora": {
                    "base_model": lora.get("base_model"),
                    "configuration_except_seed": lora_values,
                    "corpus": lora.get("corpus"),
                    "execution_contract": lora.get("execution_contract"),
                    "execution_runtime": lora.get("execution_runtime"),
                    "training_contract": lora.get("training_contract"),
                },
                "matcher": {
                    "matching_configuration": matcher.get(
                        "matching_configuration"
                    ),
                    "pair_dataset": matcher.get("pair_dataset"),
                    "pair_split": matcher.get("pair_split"),
                    "pairs_path": matcher.get("pairs_path"),
                    "paper_training_steps": matcher.get("paper_training_steps"),
                    "sampling": matcher.get("sampling"),
                },
                "transe": {
                    "configuration_except_seed": transe_values,
                    "entity_count": transe.get("entity_count"),
                    "fit_scope": transe.get("fit_scope"),
                    "graph_bundle_sha256": transe.get("graph_bundle_sha256"),
                    "graphs": transe.get("graphs"),
                    "relation_count": transe.get("relation_count"),
                    "training_triple_count": transe.get("training_triple_count"),
                },
            }
        )
    if any(lineage != lineages[0] for lineage in lineages[1:]):
        raise PaperSeedTrainingError(
            "five-seed training inputs/configuration differ beyond the seed"
        )


def validate_paper_seed_bundle(
    bundle_root: Union[str, Path],
) -> Mapping[str, object]:
    """Verify a completed five-seed bundle and its signed model closure."""

    root = Path(bundle_root).expanduser().resolve(strict=True)
    manifest_path = root / "bundle-manifest.json"
    supplied = _strict_object(manifest_path, "paper seed bundle manifest")
    if set(supplied) != {
        "bundle_sha256",
        "format_version",
        "records",
        "seeds",
        "training_device",
        "training_inputs",
    }:
        raise PaperSeedTrainingError("paper seed bundle manifest has invalid fields")
    if supplied["format_version"] != PAPER_SEED_BUNDLE_VERSION:
        raise PaperSeedTrainingError("unsupported paper seed bundle manifest")
    if supplied["seeds"] != list(PAPER_TRAINING_SEEDS):
        raise PaperSeedTrainingError("paper seed bundle must cover seeds 2026--2030")
    if supplied["training_device"] != "cuda":
        raise PaperSeedTrainingError("paper seed bundle must use CUDA training")
    training_inputs = _validate_training_inputs(supplied["training_inputs"])
    records = [
        _validate_seed_outputs(
            seed=seed,
            seed_root=root / str(seed),
            bundle_root=root,
            training_inputs=training_inputs,
        )
        for seed in PAPER_TRAINING_SEEDS
    ]
    _validate_cross_seed_training_lineage(root)
    content = {
        "format_version": PAPER_SEED_BUNDLE_VERSION,
        "records": records,
        "seeds": list(PAPER_TRAINING_SEEDS),
        "training_device": "cuda",
        "training_inputs": training_inputs,
    }
    if supplied["records"] != records or supplied["bundle_sha256"] != _sha256_json(content):
        raise PaperSeedTrainingError("paper seed bundle manifest digest mismatch")
    return supplied


def train_paper_seed_bundle(
    *,
    graphs: Sequence[Union[str, Path]],
    query_bundle_manifest: Union[str, Path],
    query_bundle_verification: Union[str, Path],
    query_artifact_root: Union[str, Path],
    repository_root: Union[str, Path],
    pairs: Union[str, Path],
    split: Union[str, Path],
    transe_config: Union[str, Path],
    baseline_configs: Sequence[Union[str, Path]],
    baseline_training_config: Union[str, Path],
    report_embeddings: Union[str, Path],
    corpus: Union[str, Path],
    runtime_protocol: Union[str, Path],
    corpus_provenance: Union[str, Path],
    lora_config: Union[str, Path],
    evaluation_manifest: Union[str, Path],
    output_root: Union[str, Path],
    device: str = "cuda",
    python_executable: Union[str, Path] = sys.executable,
) -> Mapping[str, object]:
    """Train and atomically publish all seed-specific paper checkpoints."""

    if device != "cuda":
        raise PaperSeedTrainingError("formal paper seed training requires CUDA")
    graph_paths = tuple(Path(path).resolve(strict=True) for path in graphs)
    if tuple(path.name for path in graph_paths) != tuple(
        f"{dataset_id}.graph.json" for dataset_id in PAPER_GRAPH_IDS
    ):
        raise PaperSeedTrainingError(
            "paper seed training requires the eight canonical graphs in fixed order"
        )
    source_paths = {
        "query_bundle_manifest": Path(query_bundle_manifest).resolve(strict=True),
        "query_bundle_verification": Path(query_bundle_verification).resolve(
            strict=True
        ),
        "query_artifact_root": Path(query_artifact_root).resolve(strict=True),
        "repository_root": Path(repository_root).resolve(strict=True),
        "pairs": Path(pairs).resolve(strict=True),
        "split": Path(split).resolve(strict=True),
        "transe_config": Path(transe_config).resolve(strict=True),
        "baseline_training_config": Path(baseline_training_config).resolve(
            strict=True
        ),
        "report_embeddings": Path(report_embeddings).resolve(strict=True),
        "corpus": Path(corpus).resolve(strict=True),
        "runtime_protocol": Path(runtime_protocol).resolve(strict=True),
        "corpus_provenance": Path(corpus_provenance).resolve(strict=True),
        "lora_config": Path(lora_config).resolve(strict=True),
        "evaluation_manifest": Path(evaluation_manifest).resolve(strict=True),
    }
    if not source_paths["query_artifact_root"].is_dir():
        raise PaperSeedTrainingError("query artifact root must be a directory")
    if not source_paths["repository_root"].is_dir():
        raise PaperSeedTrainingError("repository root must be a directory")
    query_artifact_paths, query_bundle_inputs = _verified_query_training_inputs(
        manifest_path=source_paths["query_bundle_manifest"],
        verification_path=source_paths["query_bundle_verification"],
        artifact_root=source_paths["query_artifact_root"],
        repository_root=source_paths["repository_root"],
    )
    baseline_config_paths = {}
    for raw_path in baseline_configs:
        path = Path(raw_path).resolve(strict=True)
        payload = _strict_object(path, "baseline configuration")
        method = payload.get("method")
        if not isinstance(method, str) or method in baseline_config_paths:
            raise PaperSeedTrainingError(
                "baseline configurations must have unique method names"
            )
        baseline_config_paths[method] = path
    if set(baseline_config_paths) != set(PAPER_BASELINE_METHODS):
        raise PaperSeedTrainingError(
            "paper seed training requires all five baseline configurations"
        )
    training_inputs = {
        "baseline_configs": {
            method: _input_identity(baseline_config_paths[method])
            for method in PAPER_BASELINE_METHODS
        },
        "baseline_training_config": _input_identity(
            source_paths["baseline_training_config"]
        ),
        "corpus": _input_identity(source_paths["corpus"]),
        "corpus_provenance": _input_identity(source_paths["corpus_provenance"]),
        "evaluation_manifest": _input_identity(source_paths["evaluation_manifest"]),
        "graphs": [
            {"dataset_id": dataset_id, **_graph_input_identity(path)}
            for dataset_id, path in zip(PAPER_GRAPH_IDS, graph_paths)
        ],
        "lora_config": _input_identity(source_paths["lora_config"]),
        "pairs": _input_identity(source_paths["pairs"]),
        "query_bundle": query_bundle_inputs,
        "report_embeddings": _input_identity(source_paths["report_embeddings"]),
        "runtime_protocol": _input_identity(source_paths["runtime_protocol"]),
        "split": _input_identity(source_paths["split"]),
        "transe_config": _input_identity(source_paths["transe_config"]),
    }
    _validate_training_inputs(training_inputs)
    target = Path(output_root).expanduser()
    if not target.is_absolute():
        target = target.absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    parent = target.parent.resolve(strict=True)
    target = parent / target.name
    if target.exists() or target.is_symlink():
        raise PaperSeedTrainingError("paper seed bundle output already exists")
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=str(parent)))
    published = False
    try:
        for seed in PAPER_TRAINING_SEEDS:
            seed_root = staging / str(seed)
            seed_root.mkdir()
            commands = [
                (
                    str(Path(python_executable).resolve()),
                    "-m",
                    "attackweaver.cli",
                    "train-transe",
                    *(value for graph in graph_paths for value in ("--graph", str(graph))),
                    *(
                        value
                        for query_artifact in query_artifact_paths
                        for value in ("--query-artifact", str(query_artifact))
                    ),
                    "--require-complete-paper-fit-scope",
                    "--config",
                    str(source_paths["transe_config"]),
                    "--seed",
                    str(seed),
                    "--output",
                    str(seed_root / "transe.pt"),
                    "--manifest",
                    str(seed_root / "transe.manifest.json"),
                    "--device",
                    device,
                ),
                (
                    str(Path(python_executable).resolve()),
                    "-m",
                    "attackweaver.cli",
                    "train-matcher",
                    "--pairs",
                    str(source_paths["pairs"]),
                    "--split",
                    str(source_paths["split"]),
                    "--transe",
                    str(seed_root / "transe.pt"),
                    "--config",
                    str(source_paths["transe_config"]),
                    "--seed",
                    str(seed),
                    "--matcher-output",
                    str(seed_root / "matcher.pt"),
                    "--joint-checkpoint",
                    str(seed_root / "matcher.joint.pt"),
                    "--manifest",
                    str(seed_root / "matcher.manifest.json"),
                    "--device",
                    device,
                ),
            ]
            baseline_root = seed_root / "baselines"
            baseline_root.mkdir()
            for method in PAPER_BASELINE_METHODS:
                slug = _BASELINE_SLUGS[method]
                command = [
                    str(Path(python_executable).resolve()),
                    "-m",
                    "attackweaver.cli",
                    "train-baseline",
                    "--pairs",
                    str(source_paths["pairs"]),
                    "--split",
                    str(source_paths["split"]),
                    "--transe",
                    str(seed_root / "transe.pt"),
                    "--baseline-config",
                    str(baseline_config_paths[method]),
                    "--training-config",
                    str(source_paths["baseline_training_config"]),
                    "--seed",
                    str(seed),
                    "--device",
                    device,
                    "--checkpoint",
                    str(baseline_root / f"{slug}.pt"),
                    "--manifest",
                    str(baseline_root / f"{slug}.manifest.json"),
                ]
                if method == "APT-CGLP":
                    command.extend(
                        (
                            "--report-embeddings",
                            str(source_paths["report_embeddings"]),
                        )
                    )
                commands.append(tuple(command))
            commands.append(
                (
                    str(Path(python_executable).resolve()),
                    "-m",
                    "attackweaver.cli",
                    "train-lora",
                    "--corpus",
                    str(source_paths["corpus"]),
                    "--runtime-protocol",
                    str(source_paths["runtime_protocol"]),
                    "--corpus-provenance",
                    str(source_paths["corpus_provenance"]),
                    "--config",
                    str(source_paths["lora_config"]),
                    "--evaluation-manifest",
                    str(source_paths["evaluation_manifest"]),
                    "--seed",
                    str(seed),
                    "--device",
                    device,
                    "--output-dir",
                    str(seed_root / "qwen-lora"),
                )
            )
            for command in commands:
                completed = subprocess.run(command, check=False, shell=False)
                if completed.returncode != 0:
                    raise PaperSeedTrainingError(
                        f"seed {seed} training command failed with status "
                        f"{completed.returncode}: {command[3]}"
                    )
            _replace_training_paths(
                transe_manifest_path=seed_root / "transe.manifest.json",
                matcher_manifest_path=seed_root / "matcher.manifest.json",
                final_seed_root=target / str(seed),
            )

        _validate_cross_seed_training_lineage(staging)
        records = [
            _validate_seed_outputs(
                seed=seed,
                seed_root=staging / str(seed),
                bundle_root=staging,
                training_inputs=training_inputs,
            )
            for seed in PAPER_TRAINING_SEEDS
        ]
        content = {
            "format_version": PAPER_SEED_BUNDLE_VERSION,
            "records": records,
            "seeds": list(PAPER_TRAINING_SEEDS),
            "training_device": device,
            "training_inputs": training_inputs,
        }
        manifest = dict(content)
        manifest["bundle_sha256"] = _sha256_json(content)
        _write_canonical(staging / "bundle-manifest.json", manifest)
        # Verify the complete signed closure before the atomic publish.  A
        # failed verifier therefore cannot leave a seemingly finished bundle
        # at the caller's requested destination.
        validate_paper_seed_bundle(staging)
        os.replace(staging, target)
        published = True
        return manifest
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging)


__all__ = [
    "PAPER_SEED_BUNDLE_VERSION",
    "PAPER_TRAINING_SEEDS",
    "PaperSeedTrainingError",
    "train_paper_seed_bundle",
    "validate_paper_seed_bundle",
]
