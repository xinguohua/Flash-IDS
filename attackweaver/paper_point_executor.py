"""Strict first-party dispatcher for every RQ1--RQ7 paper-suite point.

The dispatcher accepts only repository CLI subcommands, executes them without
a shell, verifies typed per-item artifacts, measures real stages/resources,
builds the raw-producer manifest at runtime, and finally invokes the
repository-owned raw evidence reducer.  It has no interface for aggregate
metrics or manuscript numbers.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import shutil
import subprocess
import sys
from time import monotonic_ns
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

from .ablation_runtime import validate_process_rooted_candidate_config
from .explainers import ExplanationArtifact
from .explainer_batch import (
    ExplanationBatchManifest,
    ExplanationEdgeLabelArtifact,
    load_explanation_batch,
    load_explanation_edge_labels,
)
from .baseline_inference import BaselinePredictionArtifact
from .community_pair_map import CommunityPairMapArtifact
from .json_protocol import parse_strict_json_object
from .observation_domain import load_observation_domain
from .paper_suite import (
    PAPER_SWEEP_VALUES,
    RQ1_METHODS,
    RQ5_METHODS,
    RQ6_METHODS,
)
from .paper_suite_runner import PaperSuiteRunSpec
from .raw_evidence_producer import (
    CommunityPredictionArtifact,
    ExecutionRecordArtifact,
    ExecutionTraceArtifact,
    ExecutionTraceRecorder,
    PRODUCER_MANIFEST_VERSION,
    PricingArtifact,
    write_raw_evidence,
)
from .resource_monitor import ResourceMonitor, ResourcePolicy, ResourceSnapshot
from .reproduction_workflow import (
    SourceTreeBinding,
    verify_repository_source_tree,
)
from .scenario_evaluation import GroundTruthArtifact, PredictionArtifact
from .matcher_inference import (
    MatcherPredictionArtifact,
    verify_matcher_checkpoint_seed,
)
from .pair_training import (
    GraphPairDataset,
    PairSplitManifest,
    load_graph_pair_jsonl,
    load_pair_split_manifest,
    validate_pair_split,
)
from .perturbations import graph_edge_identifier_map
from .query import QueryGraphArtifact
from .usage_tracing import UsageTraceRecord, aggregate_usage_trace_records


EXECUTION_RECIPE_VERSION = "attackweaver.paper-point-execution.v1"
EXECUTION_RECORD_VERSION = "attackweaver.execution-record.v1"
REQUEST_PROTOCOL = "attackweaver.paper-cell-command.v3"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_BOUND_FILE_CACHE_LIMIT = 8 * 1024 * 1024
_BOUND_JSON_LIMIT = 64 * 1024 * 1024
_OPERATIONS = {
    "RQ1": "graph_matching",
    "RQ2": "edge_explanation",
    "RQ3": "component_ablation",
    "RQ4": "sensitivity",
    "RQ5": "runtime_scalability",
    "RQ6": "reconstruction_backend",
    "RQ7": "adversarial_robustness",
}
_ALLOWED_SUBCOMMANDS = {
    "RQ1": frozenset(
        {
            "predict-baseline",
            "adapt-baseline-prediction",
            "predict-matcher",
            "adapt-matcher-prediction",
        }
    ),
    "RQ2": frozenset(
        {"predict-matcher", "adapt-matcher-prediction", "explain-split"}
    ),
    "RQ3": frozenset(
        {"hunt", "materialize-community-domain", "merge-observation-domains"}
    ),
    "RQ4": frozenset(
        {"hunt", "materialize-community-domain", "merge-observation-domains"}
    ),
    "RQ5": frozenset(
        {
            "predict-baseline",
            "adapt-baseline-prediction",
            "hunt",
            "ingest-release",
            "materialize-community-pair-map",
        }
    ),
    "RQ6": frozenset(
        {
            "predict-baseline",
            "adapt-baseline-prediction",
            "hunt",
            "materialize-community-pair-map",
        }
    ),
    "RQ7": frozenset(
        {
            "apply-benign-camouflage",
            "apply-ioc-dilution",
            "hunt",
            "materialize-community-domain",
            "merge-observation-domains",
        }
    ),
}
_BASELINE_METHODS = frozenset(set(RQ1_METHODS) - {"AttackWeaver"})
_EXPLAINER_METHODS = {
    "AttackWeaver": "attackweaver",
    "CGIB": "cgib",
    "GNNExplainer": "gnnexplainer",
    "PGExplainer": "pgexplainer",
}
_RQ4_FLAGS = {
    "gamma": "--gamma",
    "lambda": "--selection-weight",
    "threshold": "--match-threshold",
    "max_depth": "--max-depth",
    "top_k": "--top-k",
}
_PAPER_QWEN_ID = "Qwen/Qwen2.5-14B"
_PAPER_QWEN_REVISION = "97e1e76335b7017d8f67c08a19d103c0504298c9"
_OUTPUT_ROLES = frozenset(
    {
        "auxiliary",
        "baseline_prediction",
        "community_pair_map",
        "explanation",
        "explanation_batch",
        "graph_pairs",
        "ground_truth",
        "hunt_result",
        "matcher_prediction",
        "observation_domain",
        "observation_domain_fragment",
        "pair_split",
        "prediction",
        "usage_trace_directory",
    }
)
_DIRECTORY_OUTPUT_ROLES = frozenset(
    {"explanation_batch", "usage_trace_directory"}
)


def _is_stage_only_volume_point(spec: PaperSuiteRunSpec) -> bool:
    return spec.point.rq == "RQ5" and spec.point.condition.startswith(
        "audit-log-volume-gb="
    )


@dataclass(frozen=True)
class _BoundFile:
    """One request file verified without requiring its bytes in memory."""

    path: Path
    size: int
    sha256: str
    cached_content: Optional[bytes] = None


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


def _exact_keys(value: Mapping[str, Any], expected: Iterable[str], name: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    actual = set(value)
    required = set(expected)
    if actual != required:
        raise ValueError(
            f"invalid {name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be non-empty trimmed text")
    return value


def _sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _relative_path(name: str, value: object) -> Path:
    raw = _text(name, value)
    path = Path(raw)
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.as_posix() != raw
        or raw in {".", ""}
    ):
        raise ValueError(f"{name} must be a normalized traversal-free relative path")
    return path


def _strict_object_bytes(content: bytes, name: str) -> Mapping[str, object]:
    try:
        payload = parse_strict_json_object(content.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"{name} must contain duplicate-free UTF-8 JSON") from exc
    return payload


def _stream_file_identity(
    path: Path,
    name: str,
    *,
    capture_limit: Optional[int] = None,
) -> Tuple[int, str, Optional[bytes]]:
    """Stream a regular file and reject replacement or mutation while hashing."""

    before_path = path.stat()
    capture = capture_limit is not None and before_path.st_size <= capture_limit
    chunks = [] if capture else None
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        before_fd = os.fstat(handle.fileno())
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            total += len(block)
            digest.update(block)
            if chunks is not None:
                chunks.append(block)
        after_fd = os.fstat(handle.fileno())
    after_path = path.stat()
    identity = lambda value: (
        value.st_dev,
        value.st_ino,
        value.st_size,
        value.st_mtime_ns,
    )
    expected_identity = identity(before_path)
    if any(
        identity(value) != expected_identity
        for value in (before_fd, after_fd, after_path)
    ):
        raise ValueError(f"{name} changed while streamed")
    if total != before_path.st_size:
        raise ValueError(f"{name} byte count changed while streamed")
    return total, digest.hexdigest(), None if chunks is None else b"".join(chunks)


def _read_bound_file(raw: Mapping[str, Any], name: str) -> _BoundFile:
    _exact_keys(raw, ("bytes", "path", "sha256"), name)
    source = Path(_text(f"{name}.path", raw["path"]))
    if not source.is_absolute():
        raise ValueError(f"{name} must bind an absolute regular file")
    current = Path(source.anchor)
    for part in source.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{name} cannot traverse a symbolic link")
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"{name} must bind an absolute regular file")
    resolved = source.resolve()
    size = raw["bytes"]
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError(f"{name}.bytes must be a non-negative integer")
    measured_size, measured_sha256, cached = _stream_file_identity(
        resolved,
        name,
        capture_limit=_BOUND_FILE_CACHE_LIMIT,
    )
    if size != measured_size:
        raise ValueError(f"{name}.bytes mismatch")
    digest = _sha256(f"{name}.sha256", raw["sha256"])
    if digest != measured_sha256:
        raise ValueError(f"{name} SHA-256 mismatch")
    return _BoundFile(
        path=resolved,
        size=measured_size,
        sha256=measured_sha256,
        cached_content=cached,
    )


def _bound_content(binding: _BoundFile, name: str) -> bytes:
    """Read a request-bound JSON-sized file without permitting large parses."""

    if binding.cached_content is not None:
        return binding.cached_content
    if binding.size > _BOUND_JSON_LIMIT:
        raise ValueError(
            f"{name} is too large for an in-memory structured artifact"
        )
    size, digest, content = _stream_file_identity(
        binding.path,
        name,
        capture_limit=_BOUND_JSON_LIMIT,
    )
    if size != binding.size or digest != binding.sha256 or content is None:
        raise ValueError(f"{name} differs from its request binding")
    return content


def _small_structured_file_content(path: Path, name: str) -> bytes:
    """Read a generated JSON artifact through the same bounded stable path."""

    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{name} must be a regular file")
    if path.stat().st_size > _BOUND_JSON_LIMIT:
        raise ValueError(f"{name} exceeds the structured-artifact size limit")
    _, _, content = _stream_file_identity(
        path.resolve(), name, capture_limit=_BOUND_JSON_LIMIT
    )
    if content is None:
        raise ValueError(f"{name} could not be captured safely")
    return content


def _safe_directory(path: Path, name: str, *, create: bool = False) -> Path:
    requested = path.expanduser()
    if not requested.is_absolute():
        requested = requested.absolute()
    current = Path(requested.anchor)
    for part in requested.parts[1:]:
        current = current / part
        if current.exists() and current.is_symlink():
            raise ValueError(f"{name} cannot traverse a symbolic link")
    if create:
        requested.mkdir(parents=True, exist_ok=True)
    if requested.is_symlink() or not requested.is_dir():
        raise ValueError(f"{name} must be a real directory")
    return requested.resolve()


def _create_canonical(path: Path, value: Mapping[str, object]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    _safe_directory(path.parent, "artifact parent")
    if path.is_symlink():
        raise ValueError("artifact path cannot be a symbolic link")
    content = _canonical_bytes(value) + b"\n"
    if path.exists():
        if path.is_file() and _small_structured_file_content(
            path, "existing canonical artifact"
        ) == content:
            return hashlib.sha256(content).hexdigest()
        raise ValueError(f"artifact already exists with different bytes: {path}")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    return hashlib.sha256(content).hexdigest()


def _create_bytes(path: Path, content: bytes, name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _safe_directory(path.parent, f"{name} parent")
    if path.exists() or path.is_symlink():
        raise ValueError(f"{name} already exists")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _copy_bound(source: Path, destination: Path, expected_sha256: str) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.is_symlink() or not destination.is_file():
            raise ValueError("producer source destination must be a regular file")
        if _sha256_file(destination) != expected_sha256:
            raise ValueError("producer source destination contains different bytes")
        return expected_sha256
    with source.open("rb") as reader:
        descriptor = os.open(
            destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
        )
        try:
            with os.fdopen(descriptor, "wb") as writer:
                shutil.copyfileobj(reader, writer)
                writer.flush()
                os.fsync(writer.fileno())
        except BaseException:
            try:
                destination.unlink()
            except OSError:
                pass
            raise
    if _sha256_file(destination) != expected_sha256:
        destination.unlink()
        raise ValueError("producer source copy SHA-256 mismatch")
    return expected_sha256


def _request_from_stdin() -> Mapping[str, object]:
    raw = sys.stdin.buffer.read()
    request = _strict_object_bytes(raw, "paper-point request")
    if raw != _canonical_bytes(request) + b"\n":
        raise ValueError("paper-point request must be canonical JSON plus newline")
    _exact_keys(
        request,
        (
            "assets",
            "assets_manifest",
            "command",
            "command_files",
            "cwd",
            "environment_sha256",
            "protocol",
            "route_id",
            "routing_manifest",
            "specification",
            "timeout_seconds",
            "workspace_root",
        ),
        "paper-point request",
    )
    if request["protocol"] != REQUEST_PROTOCOL:
        raise ValueError("unsupported paper-point request protocol")
    return request


def _environment_hashes() -> Mapping[str, str]:
    return {
        name: hashlib.sha256(value.encode("utf-8")).hexdigest()
        for name, value in sorted(os.environ.items())
    }


def _recipe(content: bytes, spec: PaperSuiteRunSpec) -> Mapping[str, object]:
    value = _strict_object_bytes(content, "paper-point execution recipe")
    if content != _canonical_bytes(value) + b"\n":
        raise ValueError("paper-point execution recipe must be canonical JSON plus newline")
    _exact_keys(
        value,
        (
            "domain",
            "final",
            "format_version",
            "ground_truth",
            "operation",
            "pricing",
            "pricing_source_document",
            "recipe_sha256",
            "request_assets",
            "source_tree",
            "spec_sha256",
            "stages",
        ),
        "paper-point execution recipe",
    )
    if value["format_version"] != EXECUTION_RECIPE_VERSION:
        raise ValueError("unsupported paper-point execution recipe format_version")
    declared = _sha256("recipe_sha256", value["recipe_sha256"])
    semantic = dict(value)
    semantic.pop("recipe_sha256")
    if _sha256_json(semantic) != declared:
        raise ValueError("paper-point execution recipe SHA-256 mismatch")
    if value["spec_sha256"] != spec.spec_sha256:
        raise ValueError("paper-point execution recipe uses a different specification")
    expected_operation = _OPERATIONS[spec.point.rq]
    if value["operation"] != expected_operation:
        raise ValueError("paper-point operation does not match its RQ")
    return value


def _logical_binding(value: object, name: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    if set(value) not in (
        {"asset_name", "request_asset"},
        {"asset_name", "output"},
    ):
        raise ValueError(
            f"{name} must bind exactly one request asset or typed output"
        )
    result = {"asset_name": _text(f"{name}.asset_name", value["asset_name"])}
    source = "request_asset" if "request_asset" in value else "output"
    result[source] = _text(f"{name}.{source}", value[source])
    return MappingProxyType(result)


def _resolve_logical_binding(
    binding: Mapping[str, str],
    *,
    assets: Mapping[str, _BoundFile],
    outputs: Mapping[str, Mapping[str, object]],
    name: str,
    expected_output_role: str,
) -> _BoundFile:
    """Resolve either immutable input or a completed typed command output."""

    if "request_asset" in binding:
        asset_name = binding["request_asset"]
        if asset_name not in assets:
            raise ValueError(f"{name} refers to an unbound request asset")
        return assets[asset_name]
    output_id = binding["output"]
    definition = outputs.get(output_id)
    if definition is None or definition["role"] != expected_output_role:
        raise ValueError(f"{name} refers to an invalid typed output")
    path = definition["path"]
    assert isinstance(path, Path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{name} output is absent or not a regular file")
    size, digest, content = _stream_file_identity(
        path.resolve(), name, capture_limit=_BOUND_FILE_CACHE_LIMIT
    )
    return _BoundFile(
        path=path.resolve(), size=size, sha256=digest, cached_content=content
    )


def _request_asset_binding(value: object, name: str) -> str:
    _exact_keys(value, ("request_asset",), name)  # type: ignore[arg-type]
    assert isinstance(value, Mapping)
    return _text(f"{name}.request_asset", value["request_asset"])


def _load_source_tree(
    value: object,
    *,
    assets: Mapping[str, _BoundFile],
    repository_root: Path,
) -> Tuple[str, SourceTreeBinding]:
    """Load and verify the recipe-bound complete first-party source closure."""

    asset_name = _request_asset_binding(value, "source_tree")
    if asset_name not in assets:
        raise ValueError("source_tree refers to an unbound request asset")
    payload = _strict_object_bytes(
        _bound_content(assets[asset_name], "repository source-tree binding"),
        "repository source-tree binding",
    )
    binding = SourceTreeBinding.from_dict(payload)
    verify_repository_source_tree(binding, repository_root)
    return asset_name, binding


def _point_value(spec: PaperSuiteRunSpec, name: str) -> str:
    point = spec.point
    values: Mapping[str, object] = {
        "condition": point.condition,
        "method": point.method,
        "rq": point.rq,
        "run_id": point.run_id,
        "scenario_id": point.scenario_id,
        "seed": point.seed,
        "table": point.table,
        "unit_id": point.unit_id,
    }
    if name not in values or values[name] is None:
        raise ValueError(f"point field {name!r} is unavailable")
    return str(values[name])


def _output_definition(
    output_id: str, value: object, output_root: Path
) -> Mapping[str, object]:
    _exact_keys(value, ("path", "role", "scenario_id"), f"output {output_id!r}")  # type: ignore[arg-type]
    assert isinstance(value, Mapping)
    role = _text(f"output {output_id!r}.role", value["role"])
    if role not in _OUTPUT_ROLES:
        raise ValueError(f"output {output_id!r} has an unsupported role")
    scenario = value["scenario_id"]
    if scenario is not None:
        scenario = _text(f"output {output_id!r}.scenario_id", scenario)
    path = output_root / _relative_path(
        f"output {output_id!r}.path", value["path"]
    )
    try:
        path.parent.resolve().relative_to(output_root.resolve())
    except ValueError as exc:
        raise ValueError("paper-point output escapes its fixed output root") from exc
    return MappingProxyType(
        {"path": path, "role": role, "scenario_id": scenario}
    )


def _argument(
    value: object,
    *,
    assets: Mapping[str, _BoundFile],
    outputs: Mapping[str, Mapping[str, object]],
    spec: PaperSuiteRunSpec,
) -> str:
    if not isinstance(value, Mapping) or len(value) != 1:
        raise ValueError("command argument must contain exactly one token source")
    kind, raw = next(iter(value.items()))
    if kind == "asset":
        name = _text("command asset token", raw)
        if name not in assets:
            raise ValueError(f"command refers to an unbound asset: {name}")
        return str(assets[name].path)
    if kind == "output":
        name = _text("command output token", raw)
        if name not in outputs:
            raise ValueError(f"command refers to an undeclared output: {name}")
        return str(outputs[name]["path"])
    if kind == "point":
        return _point_value(spec, _text("command point token", raw))
    if kind == "literal":
        literal = _text("command literal", raw)
        if "\x00" in literal or "/" in literal or "\\" in literal or literal.startswith("~"):
            raise ValueError("command literals cannot carry filesystem paths")
        return literal
    raise ValueError(f"unsupported command token source: {kind}")


def _token(kind: str, value: object) -> Mapping[str, object]:
    return {kind: value}


def _command_flags(command: Sequence[object]) -> Mapping[str, object]:
    """Return exact option bindings from a recipe command token sequence."""

    result: Dict[str, object] = {}
    repeatable = {"--domain", "--maintenance-relation"}
    index = 0
    while index < len(command):
        raw = command[index]
        if not isinstance(raw, Mapping) or set(raw) != {"literal"}:
            index += 1
            continue
        literal = raw["literal"]
        if not isinstance(literal, str) or not literal.startswith("--"):
            index += 1
            continue
        if literal in result and literal not in repeatable:
            raise ValueError(f"paper-point command repeats option {literal}")
        if index + 1 >= len(command):
            value: object = None
            if literal in repeatable:
                result[literal] = (*result.get(literal, ()), value)  # type: ignore[arg-type]
            else:
                result[literal] = value
            index += 1
            continue
        following = command[index + 1]
        if (
            isinstance(following, Mapping)
            and set(following) == {"literal"}
            and isinstance(following["literal"], str)
            and following["literal"].startswith("--")
        ):
            value = None
            if literal in repeatable:
                result[literal] = (*result.get(literal, ()), value)  # type: ignore[arg-type]
            else:
                result[literal] = value
            index += 1
            continue
        if literal in repeatable:
            result[literal] = (*result.get(literal, ()), following)  # type: ignore[arg-type]
        else:
            result[literal] = following
        index += 2
    return MappingProxyType(result)


def _commands_for(
    commands: Sequence[Tuple[object, ...]], subcommand: str
) -> Tuple[Tuple[object, ...], ...]:
    return tuple(row for row in commands if row[3] == subcommand)


def _repeated_option_values(
    command: Sequence[object], option: str
) -> Tuple[object, ...]:
    """Read one deliberately repeatable option without weakening flag checks."""

    result = []
    index = 0
    while index < len(command):
        token = command[index]
        if (
            isinstance(token, Mapping)
            and token == {"literal": option}
            and index + 1 < len(command)
        ):
            result.append(command[index + 1])
            index += 2
        else:
            index += 1
    return tuple(result)


def _one_command(
    commands: Sequence[Tuple[object, ...]], subcommand: str
) -> Tuple[object, ...]:
    matches = _commands_for(commands, subcommand)
    if len(matches) != 1:
        raise ValueError(
            f"paper point requires exactly one {subcommand!r} command; "
            f"found={len(matches)}"
        )
    return matches[0]


def _paired_commands(
    commands: Sequence[Tuple[object, ...]],
    *,
    producer_subcommand: str,
    producer_output_option: str,
    adapter_subcommand: str,
    adapter_input_option: str,
) -> Tuple[Tuple[Tuple[object, ...], Tuple[object, ...]], ...]:
    """Pair any number of measured producers with their exact typed adapters."""

    producers = _commands_for(commands, producer_subcommand)
    adapters = _commands_for(commands, adapter_subcommand)
    if not producers or len(producers) != len(adapters):
        raise ValueError(
            f"paper point requires equally many {producer_subcommand!r} and "
            f"{adapter_subcommand!r} commands"
        )
    by_output: Dict[str, Tuple[object, ...]] = {}
    for producer in producers:
        output_id = _output_for_option(producer, producer_output_option)
        if output_id not in producer[5] or output_id in by_output:
            raise ValueError("measured producer outputs must be declared and unique")
        by_output[output_id] = producer
    paired = []
    seen_outputs = set()
    for adapter in adapters:
        raw_arguments = adapter[4]
        if not isinstance(raw_arguments, list):
            raise TypeError("adapter arguments must be an array")
        value = _command_flags(raw_arguments).get(adapter_input_option)
        if not isinstance(value, Mapping) or set(value) != {"output"}:
            raise ValueError("typed adapter must consume a measured output token")
        output_id = _text("typed adapter producer output", value["output"])
        if output_id not in by_output or output_id in seen_outputs:
            raise ValueError("typed adapter dataflow is incomplete or duplicated")
        seen_outputs.add(output_id)
        paired.append((by_output[output_id], adapter))
    if seen_outputs != set(by_output):
        raise ValueError("every measured producer output requires one typed adapter")
    return tuple(paired)


def _required_option(
    row: Tuple[object, ...], option: str, expected: Mapping[str, object]
) -> None:
    raw_arguments = row[4]
    if not isinstance(raw_arguments, list):
        raise TypeError("command arguments must be an array")
    actual = _command_flags(raw_arguments).get(option, object())
    if actual != expected:
        raise ValueError(
            f"{row[3]} must bind {option} to {dict(expected)!r}; got={actual!r}"
        )


def _validate_cuda_device(row: Tuple[object, ...]) -> None:
    """Paper measurements never inherit the CLI's CPU development default."""

    _required_option(row, "--device", _token("literal", "cuda"))


def _validate_required_resource_probes(row: Tuple[object, ...]) -> None:
    """RQ5 cannot turn unavailable memory telemetry into a publishable value."""

    for option in (
        "--host-memory-policy",
        "--gpu-memory-policy",
        "--nvidia-smi-policy",
    ):
        _required_option(row, option, _token("literal", "required"))


def _require_bare_flag(row: Tuple[object, ...], option: str) -> None:
    raw_arguments = row[4]
    if not isinstance(raw_arguments, list):
        raise TypeError("command arguments must be an array")
    flags = _command_flags(raw_arguments)
    if option not in flags or flags[option] is not None:
        raise ValueError(f"{row[3]} must supply bare flag {option}")


def _validate_stage_only_query_containment(
    spec: PaperSuiteRunSpec,
    commands: Sequence[Tuple[object, ...]],
    assets: Mapping[str, _BoundFile],
    hunt_payloads: Sequence[Tuple[Mapping[str, object], Path, Optional[str]]],
) -> None:
    """Verify the signed RQ5 result binds the exact reviewed query annotation."""

    if not _is_stage_only_volume_point(spec):
        return
    hunt = _one_command(commands, "hunt")
    _require_bare_flag(hunt, "--require-reviewed-query-containment")
    if len(hunt_payloads) != 1:
        raise ValueError("RQ5 volume point requires one containment-verified hunt")
    query_name = _asset_for_option(hunt, "--query-artifact")
    query_binding = assets[query_name]
    query_artifact = QueryGraphArtifact.from_json(
        _bound_content(query_binding, "RQ5 reviewed query artifact").decode(
            "utf-8"
        )
    )
    payload = hunt_payloads[0][0]
    manifest = payload.get("manifest")
    if not isinstance(manifest, Mapping):
        raise ValueError("RQ5 hunt result lacks its signed hunt manifest")
    asset_hashes = manifest.get("asset_sha256")
    if (
        not isinstance(asset_hashes, Mapping)
        or asset_hashes.get("query_artifact") != query_binding.sha256
    ):
        raise ValueError(
            "RQ5 containment manifest is not bound to the request query artifact"
        )
    containment = manifest.get("reviewed_query_containment")
    if not isinstance(containment, Mapping):
        raise ValueError("RQ5 hunt manifest lacks reviewed-query containment")
    _exact_keys(
        containment,
        (
            "attack_edge_count",
            "attack_node_count",
            "contained",
            "format_version",
            "full_graph_sha256",
            "query_artifact_sha256",
            "review_consensus_sha256",
            "reviewed_attack_annotation_sha256",
            "reviewed_query_graph_sha256",
            "verification_scope",
        ),
        "RQ5 reviewed-query containment",
    )
    review = query_artifact.reviews[0]
    annotation = {
        "attack_edges": [
            {"head": edge.head, "relation": edge.relation, "tail": edge.tail}
            for edge in review.attack_edges
        ],
        "attack_node_ids": list(review.attack_node_ids),
    }
    expected = {
        "attack_edge_count": len(review.attack_edges),
        "attack_node_count": len(review.attack_node_ids),
        "contained": True,
        "format_version": "attackweaver.reviewed-query-containment.v1",
        "query_artifact_sha256": query_artifact.artifact_sha256,
        "review_consensus_sha256": query_artifact.consensus_sha256,
        "reviewed_attack_annotation_sha256": _sha256_json(annotation),
        "reviewed_query_graph_sha256": query_artifact.graph_sha256,
        "verification_scope": "full_grounded_graph_before_simplification",
    }
    for name, value in expected.items():
        if containment.get(name) != value:
            raise ValueError(
                f"RQ5 reviewed-query containment differs on {name}"
            )
    _sha256("RQ5 containment full_graph_sha256", containment["full_graph_sha256"])


def _asset_for_option(row: Tuple[object, ...], option: str) -> str:
    raw_arguments = row[4]
    if not isinstance(raw_arguments, list):
        raise TypeError("command arguments must be an array")
    value = _command_flags(raw_arguments).get(option)
    if not isinstance(value, Mapping) or set(value) != {"asset"}:
        raise ValueError(f"{row[3]} option {option} must bind a request asset")
    return _text(f"{row[3]} {option} asset", value["asset"])


def _output_for_option(row: Tuple[object, ...], option: str) -> str:
    raw_arguments = row[4]
    if not isinstance(raw_arguments, list):
        raise TypeError("command arguments must be an array")
    value = _command_flags(raw_arguments).get(option)
    if not isinstance(value, Mapping) or set(value) != {"output"}:
        raise ValueError(f"{row[3]} option {option} must bind a declared output")
    return _text(f"{row[3]} {option} output", value["output"])


def _validate_baseline_method(
    spec: PaperSuiteRunSpec,
    commands: Sequence[Tuple[object, ...]],
    assets: Mapping[str, _BoundFile],
) -> None:
    pairs = _paired_commands(
        commands,
        producer_subcommand="predict-baseline",
        producer_output_option="--output",
        adapter_subcommand="adapt-baseline-prediction",
        adapter_input_option="--baseline",
    )
    if _commands_for(commands, "hunt"):
        raise ValueError("baseline paper methods cannot route through hunt")
    for predict, adapt in pairs:
        _required_option(predict, "--seed", _token("point", "seed"))
        _validate_cuda_device(predict)
        manifest_asset = _asset_for_option(predict, "--manifest")
        try:
            manifest_payload = _strict_object_bytes(
                _bound_content(
                    assets[manifest_asset], "baseline checkpoint manifest"
                ),
                "baseline checkpoint manifest",
            )
            manifest_method = manifest_payload["method"]
        except (KeyError, TypeError) as exc:
            raise ValueError("baseline checkpoint manifest lacks its method") from exc
        if manifest_method != spec.point.method:
            raise ValueError(
                "baseline checkpoint method differs from the paper point method"
            )
        adapter_truth = _asset_for_option(adapt, "--ground-truth")
        _asset_for_option(adapt, "--policy")
        _output_for_option(adapt, "--output")
        scenario_options = (
            "--scenario-ground-truth",
            "--scenario-report",
            "--scenario-query-artifact",
            "--scenario-events",
            "--scenario-community-pair-map",
        )
        flags = _command_flags(predict[4])  # type: ignore[arg-type]
        if spec.point.rq == "RQ6":
            bound = {
                option: _asset_for_option(predict, option)
                for option in scenario_options
                if option != "--scenario-community-pair-map"
            }
            _output_for_option(predict, "--scenario-community-pair-map")
            if bound["--scenario-ground-truth"] != adapter_truth:
                raise ValueError(
                    "RQ6 baseline prediction and adapter must share ground truth"
                )
        elif set(scenario_options).intersection(flags):
            raise ValueError("RQ6 scenario provenance options are invalid outside RQ6")


def _validate_baseline_stage_mode(
    commands: Sequence[Tuple[object, ...]], *, required: bool
) -> None:
    predicts = _commands_for(commands, "predict-baseline")
    if not predicts:
        raise ValueError("baseline paper point requires prediction commands")
    for predict in predicts:
        raw_arguments = predict[4]
        if not isinstance(raw_arguments, list):
            raise TypeError("predict-baseline arguments must be an array")
        present = "--measure-stages" in _command_flags(raw_arguments)
        if present != required:
            expectation = "requires" if required else "forbids"
            raise ValueError(f"this paper point {expectation} --measure-stages")
        if required:
            _validate_required_resource_probes(predict)


def _validate_matcher_route(
    spec: PaperSuiteRunSpec,
    commands: Sequence[Tuple[object, ...]],
    assets: Mapping[str, _BoundFile],
    *,
    with_explanations: bool,
) -> None:
    """Require the common completed matcher over the complete test split."""

    pairs = _paired_commands(
        commands,
        producer_subcommand="predict-matcher",
        producer_output_option="--output",
        adapter_subcommand="adapt-matcher-prediction",
        adapter_input_option="--matcher-prediction",
    )
    forbidden = {
        "hunt",
        "predict-baseline",
        "adapt-baseline-prediction",
        "explain-pair",
    }
    if any(_commands_for(commands, name) for name in forbidden):
        raise ValueError("matcher paper points cannot route through hunt or a baseline")
    common_assets = (
        "--pairs",
        "--split",
        "--transe",
        "--matcher",
        "--matcher-manifest",
    )
    for predict, adapt in pairs:
        _required_option(predict, "--partition", _token("literal", "test"))
        _required_option(predict, "--batch-size", _token("literal", "20"))
        _validate_cuda_device(predict)
        _validate_matcher_seed_binding(spec, predict, assets)
        predict_arguments = predict[4]
        assert isinstance(predict_arguments, list)
        predict_flags = _command_flags(predict_arguments)
        if "--allow-partial-matcher" in predict_flags:
            raise ValueError(
                "paper matcher inference requires the completed checkpoint"
            )
        for option in common_assets:
            _asset_for_option(predict, option)
        _asset_for_option(adapt, "--ground-truth")
        _asset_for_option(adapt, "--policy")
        _output_for_option(adapt, "--output")

    explain_rows = _commands_for(commands, "explain-split")
    if with_explanations:
        if len(explain_rows) != 1:
            raise ValueError("RQ2 requires exactly one full-split explanation command")
        explain = explain_rows[0]
        _required_option(
            explain,
            "--method",
            _token("literal", _EXPLAINER_METHODS[spec.point.method]),
        )
        explain_arguments = explain[4]
        assert isinstance(explain_arguments, list)
        explain_flags = _command_flags(explain_arguments)
        if "--allow-partial-matcher" in explain_flags:
            raise ValueError("paper explanations require the completed matcher checkpoint")
        for option in common_assets:
            _asset_for_option(explain, option)
        _asset_for_option(explain, "--edge-labels")
        _asset_for_option(explain, "--config")
        _output_for_option(explain, "--output-dir")
        _validate_cuda_device(explain)
        _validate_matcher_seed_binding(spec, explain, assets)
    elif explain_rows:
        raise ValueError("RQ1 graph matching cannot execute an explanation method")


def _validate_paper_adapter_manifest(
    row: Tuple[object, ...], assets: Mapping[str, _BoundFile], *, expected_seed: int
) -> None:
    name = _asset_for_option(row, "--adapter-manifest")
    manifest_path = assets[name].path
    manifest_bytes = _bound_content(assets[name], "LoRA training manifest")
    payload = _strict_object_bytes(manifest_bytes, "LoRA training manifest")
    if payload.get("schema_version") != 2 or payload.get("status") != "complete":
        raise ValueError("paper LoRA training manifest must be schema 2 and complete")
    base = payload.get("base_model")
    if not isinstance(base, Mapping):
        raise ValueError("paper LoRA manifest lacks base_model")
    if base.get("id") != _PAPER_QWEN_ID or base.get("revision") != _PAPER_QWEN_REVISION:
        raise ValueError("paper LoRA manifest does not pin Qwen2.5-14B revision")
    expected_revision_sha = hashlib.sha256(
        _PAPER_QWEN_REVISION.encode("utf-8")
    ).hexdigest()
    expected_coordinate_sha = hashlib.sha256(
        (_PAPER_QWEN_ID + "\0" + _PAPER_QWEN_REVISION).encode("utf-8")
    ).hexdigest()
    if (
        base.get("revision_sha256") != expected_revision_sha
        or base.get("coordinate_sha256") != expected_coordinate_sha
    ):
        raise ValueError("paper LoRA base-model coordinate digests are invalid")
    config = payload.get("config")
    contract = payload.get("training_contract")
    artifacts = payload.get("artifacts")
    if (
        not isinstance(config, Mapping)
        or not isinstance(config.get("values"), Mapping)
        or not isinstance(contract, Mapping)
        or not isinstance(artifacts, list)
        or not artifacts
    ):
        raise ValueError("paper LoRA manifest lacks config, contract, or artifacts")
    values = config["values"]
    assert isinstance(values, Mapping)
    if config.get("sha256") != _sha256_json(values):
        raise ValueError("paper LoRA config digest mismatch")
    expected_values = {
        "base_model_id": _PAPER_QWEN_ID,
        "base_model_revision": _PAPER_QWEN_REVISION,
        "rank": 8,
        "epochs": 5,
        "learning_rate": 0.0001,
        "seed": expected_seed,
        "max_length": 2048,
    }
    if any(values.get(key) != value for key, value in expected_values.items()):
        raise ValueError("paper LoRA config differs from the fixed training contract")
    if (
        contract.get("prompt_format") != "attackweaver-chat-json-v1"
        or contract.get("supervision") != "output_tokens_only"
        or contract.get("lora_rank") != 8
        or contract.get("learning_rate") != 0.0001
        or contract.get("epochs") != 5
    ):
        raise ValueError("paper LoRA runtime/training contract is invalid")
    _verified_adapter_artifact_paths(manifest_path, payload)


def _verified_adapter_artifact_paths(
    manifest_path: Path, payload: Mapping[str, object]
) -> Tuple[Path, ...]:
    """Resolve and verify every file signed by one adapter manifest.

    The request binds the training manifest itself.  This closes the remaining
    input boundary by requiring every adapter/tokenizer file named by that
    manifest to be a root-level regular file with the exact signed size and
    digest.  The returned paths are suitable for inclusion in the execution
    record and raw-evidence provenance bundle.
    """

    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("paper LoRA manifest must be a regular file")
    raw_artifacts = payload.get("artifacts")
    if not isinstance(raw_artifacts, list) or not raw_artifacts:
        raise ValueError("paper LoRA manifest lacks signed artifacts")
    root = manifest_path.parent.resolve()
    result = []
    seen_names = set()
    for index, raw in enumerate(raw_artifacts):
        _exact_keys(
            raw,
            ("bytes", "path", "sha256"),
            f"paper LoRA artifact[{index}]",
        )  # type: ignore[arg-type]
        assert isinstance(raw, Mapping)
        relative = _text(f"paper LoRA artifact[{index}].path", raw["path"])
        if Path(relative).name != relative or relative in {".", ".."}:
            raise ValueError("paper LoRA artifact paths must be root-level filenames")
        if relative in seen_names:
            raise ValueError("paper LoRA artifact paths must be unique")
        seen_names.add(relative)
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"paper LoRA artifact is missing or unsafe: {relative}")
        measured_size, measured_digest, _ = _stream_file_identity(
            path, f"paper LoRA artifact {relative!r}"
        )
        size = raw["bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"paper LoRA artifact bytes are invalid: {relative}")
        if measured_size != size:
            raise ValueError(f"paper LoRA artifact size mismatch: {relative}")
        digest = _sha256(f"paper LoRA artifact[{index}].sha256", raw["sha256"])
        if measured_digest != digest:
            raise ValueError(f"paper LoRA artifact SHA-256 mismatch: {relative}")
        result.append(path.resolve())
    return tuple(sorted(result, key=str))


def _input_file_snapshot(paths: Sequence[Path]) -> Mapping[str, Tuple[int, str]]:
    """Hash a stable regular-file input closure immediately around execution."""

    result: Dict[str, Tuple[int, str]] = {}
    for raw_path in paths:
        if raw_path.is_symlink() or not raw_path.is_file():
            raise ValueError("paper-point command input closure contains an unsafe file")
        path = raw_path.resolve()
        size, digest, _ = _stream_file_identity(
            path, "paper-point command input closure"
        )
        key = str(path)
        if key in result:
            raise ValueError("paper-point command input closure contains duplicates")
        result[key] = (size, digest)
    return MappingProxyType(result)


def _validate_default_hunt_backend(
    row: Tuple[object, ...], assets: Mapping[str, _BoundFile], *, expected_seed: int
) -> None:
    _required_option(row, "--backend", _token("literal", "local"))
    _validate_paper_adapter_manifest(row, assets, expected_seed=expected_seed)


def _validate_paper_base_model_config(
    row: Tuple[object, ...], assets: Mapping[str, _BoundFile]
) -> None:
    name = _asset_for_option(row, "--base-model-config")
    payload = _strict_object_bytes(
        _bound_content(assets[name], "base-model config"), "base-model config"
    )
    if (
        payload.get("base_model_id") != _PAPER_QWEN_ID
        or payload.get("base_model_revision") != _PAPER_QWEN_REVISION
    ):
        raise ValueError("RQ3 base model does not pin the paper Qwen revision")


def _validate_paper_remote_config(
    row: Tuple[object, ...], assets: Mapping[str, _BoundFile]
) -> None:
    name = _asset_for_option(row, "--remote-config")
    payload = _strict_object_bytes(
        _bound_content(assets[name], "remote-backend config"),
        "remote-backend config",
    )
    expected = {
        "backend",
        "credential_environment",
        "decoding",
        "model",
        "pricing_usd_per_million_tokens",
        "response_contract",
        "schema_version",
    }
    if set(payload) != expected:
        raise ValueError("remote-backend config has an invalid schema")
    if (
        payload.get("schema_version") != "attackweaver.remote-backend.v1"
        or payload.get("backend") != "openai"
        or payload.get("model") != "gpt-4o-2024-11-20"
        or payload.get("decoding")
        != {"max_output_tokens": 1024, "temperature": 0.0, "top_p": 1.0}
    ):
        raise ValueError("remote-backend config differs from the paper contract")
    pricing = payload.get("pricing_usd_per_million_tokens")
    if not isinstance(pricing, Mapping) or set(pricing) != {
        "input",
        "output",
        "source",
        "verified_on",
    }:
        raise ValueError("remote-backend pricing provenance is incomplete")
    for field in ("input", "output"):
        value = pricing[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError("remote-backend pricing must be non-negative numeric")


def _validate_matcher_seed_binding(
    spec: PaperSuiteRunSpec,
    row: Tuple[object, ...],
    assets: Mapping[str, _BoundFile],
) -> None:
    """Bind inference to the point seed and its signed matcher/TransE closure."""

    _required_option(row, "--seed", _token("point", "seed"))
    matcher_name = _asset_for_option(row, "--matcher")
    manifest_name = _asset_for_option(row, "--matcher-manifest")
    transe_name = _asset_for_option(row, "--transe")
    try:
        verify_matcher_checkpoint_seed(
            manifest_path=assets[manifest_name].path,
            checkpoint_path=assets[matcher_name].path,
            transe_checkpoint_path=assets[transe_name].path,
            expected_training_seed=spec.point.seed,
            require_complete=True,
        )
    except RuntimeError as exc:
        raise ValueError(
            "paper point matcher checkpoint/manifest seed binding is invalid"
        ) from exc


def _validate_hunt_seed(
    spec: PaperSuiteRunSpec,
    row: Tuple[object, ...],
    assets: Mapping[str, _BoundFile],
) -> None:
    _validate_matcher_seed_binding(spec, row, assets)
    _validate_cuda_device(row)


def _validate_producer_hunt_graph_semantics(
    producer_flags: Mapping[str, object],
    hunt_flags: Mapping[str, object],
) -> None:
    """Prove both commands build and simplify the same provenance graph."""

    for option in (
        "--default-direction",
        "--node-attributes",
        "--simplification-config",
    ):
        if producer_flags.get(option) != hunt_flags.get(option):
            raise ValueError(
                f"community producer and hunt differ on graph option {option}"
            )
    if ("--disable-simplification" in producer_flags) != (
        "--disable-simplification" in hunt_flags
    ):
        raise ValueError(
            "community producer and hunt differ on --disable-simplification"
        )
    if producer_flags.get("--maintenance-relation", ()) != hunt_flags.get(
        "--maintenance-relation", ()
    ):
        raise ValueError(
            "community producer and hunt differ on repeated maintenance relations"
        )
    # Hunt fixes PartitionConfig.base_weight at its first-party default.  A
    # producer may state that default explicitly but cannot silently vary it.
    if "--base-weight" in producer_flags:
        base_weight = producer_flags["--base-weight"]
        if (
            not isinstance(base_weight, Mapping)
            or set(base_weight) != {"literal"}
        ):
            raise ValueError("community producer --base-weight must be literal 1.0")
        try:
            normalized = float(str(base_weight["literal"]))
        except ValueError as exc:
            raise ValueError(
                "community producer --base-weight must be literal 1.0"
            ) from exc
        if not math.isclose(normalized, 1.0, rel_tol=0.0, abs_tol=0.0):
            raise ValueError("community producer cannot override hunt base_weight")


def _validate_community_pair_producers(
    commands: Sequence[Tuple[object, ...]],
    *,
    allow_unlabeled_hunts: bool = False,
) -> None:
    """Require one exact-input typed community-map producer per hunt."""

    hunts = _commands_for(commands, "hunt")
    producers = _commands_for(commands, "materialize-community-pair-map")
    domain_producers = _commands_for(commands, "materialize-community-domain")
    mergers = _commands_for(commands, "merge-observation-domains")
    if not hunts:
        if domain_producers or mergers:
            raise ValueError(
                "runtime community-domain producers are valid only for hunt routes"
            )
        if not producers:
            return
        consumers = _commands_for(commands, "predict-baseline")
        if not consumers or len(producers) != len(consumers):
            raise ValueError(
                "baseline scenario routes require one community-pair producer "
                "per prediction"
            )
        producer_by_output = {}
        for producer in producers:
            _required_option(producer, "--seed", _token("point", "seed"))
            for option in (
                "--events",
                "--query-artifact",
                "--ground-truth",
                "--pairs",
                "--split",
            ):
                _asset_for_option(producer, option)
            output_id = _output_for_option(producer, "--output")
            if set(producer[5]) != {output_id} or output_id in producer_by_output:
                raise ValueError(
                    "baseline community-pair producers must own unique outputs"
                )
            producer_by_output[output_id] = producer
        consumed = set()
        for consumer in consumers:
            output_id = _output_for_option(
                consumer, "--scenario-community-pair-map"
            )
            producer = producer_by_output.get(output_id)
            if producer is None or output_id in consumed:
                raise ValueError(
                    "baseline prediction must consume one exact community-pair "
                    "producer output"
                )
            consumed.add(output_id)
            producer_flags = _command_flags(producer[4])  # type: ignore[arg-type]
            consumer_flags = _command_flags(consumer[4])  # type: ignore[arg-type]
            for producer_option, consumer_option in (
                ("--events", "--scenario-events"),
                ("--query-artifact", "--scenario-query-artifact"),
                ("--ground-truth", "--scenario-ground-truth"),
                ("--pairs", "--pairs"),
                ("--split", "--split"),
                ("--seed", "--seed"),
            ):
                if producer_flags.get(producer_option) != consumer_flags.get(
                    consumer_option
                ):
                    raise ValueError(
                        "baseline community-pair producer and prediction differ "
                        f"on {producer_option}/{consumer_option}"
                    )
        if consumed != set(producer_by_output):
            raise ValueError(
                "every baseline community-pair producer output must be consumed"
            )
        return
    if domain_producers:
        if producers or len(domain_producers) != len(hunts) or len(mergers) != 1:
            raise ValueError(
                "runtime community domains require one atomic producer per hunt "
                "and one domain merger"
            )
        producer_by_map = {}
        domain_outputs = []
        for producer in domain_producers:
            _required_option(producer, "--seed", _token("point", "seed"))
            producer_arguments = producer[4]
            if not isinstance(producer_arguments, list):
                raise TypeError("community-domain producer arguments must be an array")
            producer_flags = _command_flags(producer_arguments)
            events_value = producer_flags.get("--events")
            if (
                not isinstance(events_value, Mapping)
                or set(events_value) not in ({"asset"}, {"output"})
            ):
                raise ValueError(
                    "materialize-community-domain --events must bind a request "
                    "asset or an upstream typed output"
                )
            for option in (
                "--query-artifact",
                "--node-ground-truth",
                "--source-pairs",
                "--source-split",
                "--domain-template",
            ):
                _asset_for_option(producer, option)
            map_id = _output_for_option(producer, "--community-pair-map-output")
            if map_id in producer_by_map:
                raise ValueError("runtime community-map outputs must be unique")
            producer_by_map[map_id] = producer
            domain_id = _output_for_option(producer, "--domain-output")
            domain_outputs.append(domain_id)
            owned_outputs = {map_id, domain_id}
            for option in (
                "--pairs-output",
                "--split-output",
                "--ground-truth-output",
            ):
                owned_outputs.add(_output_for_option(producer, option))
            if owned_outputs != set(producer[5]):
                raise ValueError(
                    "atomic community-domain producer must own exactly its five "
                    "typed outputs"
                )

        for hunt in hunts:
            map_id = _output_for_option(hunt, "--community-pair-map")
            producer = producer_by_map.get(map_id)
            if producer is None:
                raise ValueError("hunt must consume its atomic community-domain output")
            hunt_flags = _command_flags(hunt[4])  # type: ignore[arg-type]
            producer_flags = _command_flags(producer[4])  # type: ignore[arg-type]
            _validate_producer_hunt_graph_semantics(producer_flags, hunt_flags)
            if producer_flags.get("--events") != hunt_flags.get("--events"):
                raise ValueError("community-domain producer and hunt differ on --events")
            if producer_flags.get("--query-artifact") != hunt_flags.get(
                "--query-artifact"
            ):
                raise ValueError(
                    "community-domain producer and hunt differ on --query-artifact"
                )
            for producer_option, hunt_option in (
                ("--pairs-output", "--graph-pairs"),
                ("--split-output", "--pair-split"),
                ("--ground-truth-output", "--ground-truth"),
            ):
                if producer_flags.get(producer_option) != hunt_flags.get(hunt_option):
                    raise ValueError(
                        "hunt must consume every atomic community-domain output"
                    )
            for option in ("--query-perturbation", "--gamma"):
                if producer_flags.get(option) != hunt_flags.get(option):
                    raise ValueError(
                        f"community-domain producer and hunt differ on {option}"
                    )
            if "--event-perturbation" in producer_flags:
                event_perturbation = producer_flags["--event-perturbation"]
                if event_perturbation != hunt_flags.get("--perturbation-manifest"):
                    raise ValueError(
                        "community-domain producer and hunt bind different event "
                        "perturbation manifests"
                    )
                for producer_option, hunt_option in (
                    (
                        "--perturbation-parent-events",
                        "--perturbation-parent-events",
                    ),
                    (
                        "--perturbation-source-events",
                        "--perturbation-source-events",
                    ),
                    (
                        "--benign-ground-truth",
                        "--perturbation-benign-ground-truth",
                    ),
                ):
                    if producer_flags.get(producer_option) != hunt_flags.get(
                        hunt_option
                    ):
                        raise ValueError(
                            "community-domain producer and hunt differ on "
                            f"{producer_option}/{hunt_option}"
                        )
            elif any(
                option in producer_flags or option in hunt_flags
                for option in (
                    "--perturbation-parent-events",
                    "--perturbation-source-events",
                    "--benign-ground-truth",
                    "--perturbation-benign-ground-truth",
                )
            ):
                raise ValueError(
                    "community-domain producer event perturbation inputs are incomplete"
                )
            if (
                producer_flags.get("--ablation-config"),
                producer_flags.get("--ablation-id"),
            ) != (
                hunt_flags.get("--ablation-config"),
                hunt_flags.get("--ablation-id"),
            ):
                raise ValueError(
                    "community-domain producer and hunt use different ablation"
                )

        merger = mergers[0]
        merge_domains = _repeated_option_values(merger[4], "--domain")  # type: ignore[arg-type]
        if merge_domains != tuple(_token("output", value) for value in domain_outputs):
            raise ValueError(
                "domain merger must consume every scenario fragment in command order"
            )
        merge_outputs = _repeated_option_values(merger[4], "--output")  # type: ignore[arg-type]
        if len(merge_outputs) != 1:
            raise ValueError("domain merger requires exactly one typed --output")
        merge_output = merge_outputs[0]
        if not isinstance(merge_output, Mapping) or set(merge_output) != {"output"}:
            raise ValueError("domain merger --output must bind a declared output")
        merge_output_id = _text("domain merger --output", merge_output["output"])
        if set(merger[5]) != {merge_output_id}:
            raise ValueError("domain merger must own exactly its merged output")
        return
    if mergers:
        raise ValueError("domain merger requires atomic runtime-domain producers")
    if allow_unlabeled_hunts and not producers:
        forbidden = {
            "--community-pair-map",
            "--graph-pairs",
            "--ground-truth",
            "--pair-split",
            "--prediction-output",
        }
        for hunt in hunts:
            raw_arguments = hunt[4]
            if not isinstance(raw_arguments, list):
                raise TypeError("stage-only hunt arguments must be an array")
            present = forbidden.intersection(_command_flags(raw_arguments))
            if present:
                raise ValueError(
                    "stage-only hunts cannot bind evaluation artifacts: "
                    f"{sorted(present)}"
                )
        return
    if len(producers) != len(hunts):
        raise ValueError("every hunt requires exactly one community-pair producer")
    producer_by_output = {}
    for producer in producers:
        _required_option(producer, "--seed", _token("point", "seed"))
        _asset_for_option(producer, "--pairs")
        output_id = _output_for_option(producer, "--output")
        if output_id not in producer[5] or set(producer[5]) != {output_id}:
            raise ValueError("community-pair producer must own exactly its output")
        if output_id in producer_by_output:
            raise ValueError("community-pair producer outputs must be unique")
        producer_by_output[output_id] = producer

    for hunt in hunts:
        output_id = _output_for_option(hunt, "--community-pair-map")
        producer = producer_by_output.get(output_id)
        if producer is None:
            raise ValueError(
                "hunt must consume the exact typed community-pair producer output"
            )
        hunt_flags = _command_flags(hunt[4])  # type: ignore[arg-type]
        producer_flags = _command_flags(producer[4])  # type: ignore[arg-type]
        _validate_producer_hunt_graph_semantics(producer_flags, hunt_flags)
        for option in ("--events", "--ground-truth", "--query-artifact"):
            if producer_flags.get(option) != hunt_flags.get(option):
                raise ValueError(
                    f"community-pair producer and hunt differ on {option}"
                )
        if producer_flags.get("--pairs") != hunt_flags.get("--graph-pairs"):
            raise ValueError(
                "community-pair producer and hunt differ on graph-pair corpus"
            )
        if producer_flags.get("--split") != hunt_flags.get("--pair-split"):
            raise ValueError(
                "community-pair producer and hunt differ on graph-pair split"
            )
        for option in ("--query-perturbation", "--gamma"):
            if producer_flags.get(option) != hunt_flags.get(option):
                raise ValueError(
                    f"community-pair producer and hunt differ on {option}"
                )
        hunt_ablation = (
            hunt_flags.get("--ablation-config"),
            hunt_flags.get("--ablation-id"),
        )
        producer_ablation = (
            producer_flags.get("--ablation-config"),
            producer_flags.get("--ablation-id"),
        )
        if producer_ablation != hunt_ablation:
            raise ValueError(
                "community-pair producer and hunt use different partition ablations"
            )


def _validate_recipe_semantics(
    spec: PaperSuiteRunSpec,
    commands: Sequence[Tuple[object, ...]],
    assets: Mapping[str, _BoundFile],
) -> None:
    """Reject syntactically valid recipes that execute a different paper point."""

    rq = spec.point.rq
    method = spec.point.method
    stage_only_volume = _is_stage_only_volume_point(spec)
    _validate_community_pair_producers(
        commands, allow_unlabeled_hunts=stage_only_volume
    )
    for hunt in _commands_for(commands, "hunt"):
        raw_arguments = hunt[4]
        if not isinstance(raw_arguments, list):
            raise TypeError("hunt arguments must be an array")
        containment_flag = "--require-reviewed-query-containment"
        has_containment_flag = containment_flag in _command_flags(raw_arguments)
        if has_containment_flag != stage_only_volume:
            raise ValueError(
                "reviewed-query containment is required exactly for RQ5 "
                "audit-log-volume hunts"
            )
        if has_containment_flag:
            _require_bare_flag(hunt, containment_flag)
    if rq == "RQ5" and any(row[1] is not None for row in commands):
        raise ValueError(
            "RQ5 stage measurements must come from native hunt/baseline instrumentation"
        )
    if rq in {"RQ1", "RQ5"}:
        allowed_methods = RQ1_METHODS if rq == "RQ1" else RQ5_METHODS
        if method not in allowed_methods:
            raise ValueError(f"unsupported {rq} method")
        if method in _BASELINE_METHODS:
            _validate_baseline_method(spec, commands, assets)
            _validate_baseline_stage_mode(commands, required=rq == "RQ5")
        else:
            if rq == "RQ1":
                _validate_matcher_route(
                    spec, commands, assets, with_explanations=False
                )
                return
            hunts = _commands_for(commands, "hunt")
            if not hunts:
                raise ValueError("RQ5 AttackWeaver point requires hunt commands")
            if _commands_for(commands, "predict-baseline"):
                raise ValueError("AttackWeaver points cannot route through a baseline")
            for hunt in hunts:
                _validate_hunt_seed(spec, hunt, assets)
                _validate_required_resource_probes(hunt)
                _validate_default_hunt_backend(
                    hunt, assets, expected_seed=spec.point.seed
                )
            if spec.point.condition.startswith(
                "audit-log-volume-gb="
            ):
                if len(hunts) != 1:
                    raise ValueError("RQ5 scalability binds one fixed OpTC scenario")
                hunt = hunts[0]
                ingest = _one_command(commands, "ingest-release")
                raw_volume = spec.point.condition.split("=", 1)[1]
                try:
                    volume_gb = int(raw_volume)
                except ValueError as exc:
                    raise ValueError("RQ5 volume must be an integer GB value") from exc
                input_asset = _asset_for_option(ingest, "--input")
                _asset_for_option(ingest, "--slice")
                ingest_arguments = ingest[4]
                if (
                    not isinstance(ingest_arguments, list)
                    or not ingest_arguments
                    or ingest_arguments[0] != _token("literal", "optc")
                ):
                    raise ValueError("RQ5 volume ingest must select the OpTC parser")
                measured_bytes = assets[input_asset].size
                if measured_bytes != volume_gb * 1_000_000_000:
                    raise ValueError(
                        "RQ5 scalability input bytes do not equal the selected "
                        "decimal-GB point"
                    )
                hunt_arguments = hunt[4]
                assert isinstance(ingest_arguments, list)
                assert isinstance(hunt_arguments, list)
                produced = _command_flags(ingest_arguments).get("--output")
                manifest_output = _command_flags(ingest_arguments).get("--manifest")
                consumed = _command_flags(hunt_arguments).get("--events")
                if (
                    not isinstance(produced, Mapping)
                    or set(produced) != {"output"}
                    or not isinstance(manifest_output, Mapping)
                    or set(manifest_output) != {"output"}
                    or consumed != produced
                ):
                    raise ValueError(
                        "RQ5 ingest must declare its signed manifest and the hunt "
                        "must consume the exact first-party event output"
                    )
                if set(ingest[5]) != {
                    _text("RQ5 ingest event output", produced["output"]),
                    _text("RQ5 ingest manifest output", manifest_output["output"]),
                }:
                    raise ValueError(
                        "RQ5 ingest must own exactly its event and manifest outputs"
                    )
                if any(
                    _commands_for(commands, subcommand)
                    for subcommand in (
                        "materialize-community-pair-map",
                        "materialize-community-domain",
                        "merge-observation-domains",
                    )
                ):
                    raise ValueError(
                        "RQ5 volume points cannot synthesize an evaluation domain"
                    )
                if "--source-root" in _command_flags(ingest_arguments):
                    raise ValueError(
                        "RQ5 single-file volume input must use its inferred bound source root"
                    )
            elif _commands_for(commands, "ingest-release"):
                raise ValueError(
                    "RQ5 stage-wise points cannot silently change their input volume"
                )
    elif rq == "RQ2":
        if method not in _EXPLAINER_METHODS:
            raise ValueError("unsupported RQ2 explainer")
        _validate_matcher_route(spec, commands, assets, with_explanations=True)
    elif rq == "RQ3":
        hunts = _commands_for(commands, "hunt")
        if not hunts:
            raise ValueError("RQ3 requires one hunt per bound scenario")
        for hunt in hunts:
            _validate_hunt_seed(spec, hunt, assets)
        if method == "full":
            for hunt in hunts:
                raw_arguments = hunt[4]
                assert isinstance(raw_arguments, list)
                flags = _command_flags(raw_arguments)
                if "--ablation-config" in flags or "--ablation-id" in flags:
                    raise ValueError("RQ3 full point cannot select an ablation runtime")
                _validate_default_hunt_backend(
                    hunt, assets, expected_seed=spec.point.seed
                )
        else:
            registry_assets = {
                _asset_for_option(hunt, "--ablation-config") for hunt in hunts
            }
            if len(registry_assets) != 1:
                raise ValueError("RQ3 scenarios must share one ablation registry")
            for hunt in hunts:
                _required_option(hunt, "--ablation-id", _token("point", "method"))
            registry_asset = next(iter(registry_assets))
            registry = _strict_object_bytes(
                _bound_content(assets[registry_asset], "RQ3 ablation registry"),
                "RQ3 ablation registry",
            )
            variants = registry.get("variants")
            selected = (
                []
                if not isinstance(variants, list)
                else [
                    row
                    for row in variants
                    if isinstance(row, Mapping)
                    and row.get("experiment_id") == method
                ]
            )
            if len(selected) != 1:
                raise ValueError("RQ3 method is absent from its bound ablation registry")
            row = selected[0]
            baseline = {
                "embedding": "transe",
                "partition": "enhanced_weighted",
                "evidence_compression": "cross_graph_selector",
                "reasoning": "score_conditioned_lora",
            }
            changed = [
                name
                for name, expected in baseline.items()
                if row.get(name) != expected
            ]
            if changed != [row.get("changed_axis")]:
                raise ValueError("RQ3 method must be an exact single-axis ablation")
            if row.get("partition") == "process_level":
                runtime = registry.get("runtime")
                if not isinstance(runtime, Mapping):
                    raise ValueError(
                        "RQ3 process-level ablation lacks its runtime protocol"
                    )
                try:
                    validate_process_rooted_candidate_config(
                        runtime.get("process_rooted_candidate")
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "RQ3 process-level runtime protocol differs from the "
                        "independent process-root candidate provider"
                    ) from exc
            if "zero_shot_qwen2.5_14b" in method:
                for hunt in hunts:
                    _required_option(
                        hunt, "--backend", _token("literal", "local-base")
                    )
                    _validate_paper_base_model_config(hunt, assets)
            elif "zero_shot_gpt4o_2024_11_20" in method:
                for hunt in hunts:
                    _required_option(
                        hunt, "--backend", _token("literal", "openai")
                    )
                    _validate_paper_remote_config(hunt, assets)
            else:
                for hunt in hunts:
                    _validate_default_hunt_backend(
                        hunt, assets, expected_seed=spec.point.seed
                    )
    elif rq == "RQ4":
        hunts = _commands_for(commands, "hunt")
        if not hunts:
            raise ValueError("RQ4 requires one hunt per bound scenario")
        try:
            parameter, raw_value = spec.point.condition.split("=", 1)
        except ValueError as exc:
            raise ValueError("RQ4 condition must be parameter=value") from exc
        if parameter not in _RQ4_FLAGS:
            raise ValueError("RQ4 condition uses an unsupported parameter")
        values = PAPER_SWEEP_VALUES[parameter]
        expected_value: object
        if parameter in {"max_depth", "top_k"}:
            expected_value = int(raw_value)
        else:
            expected_value = float(raw_value)
        if expected_value not in values:
            raise ValueError("RQ4 value is outside the paper-fixed sweep")
        expected_flag = _RQ4_FLAGS[parameter]
        expected_literal = str(expected_value)
        for hunt in hunts:
            _validate_hunt_seed(spec, hunt, assets)
            _validate_default_hunt_backend(
                hunt, assets, expected_seed=spec.point.seed
            )
            raw_arguments = hunt[4]
            assert isinstance(raw_arguments, list)
            flags = _command_flags(raw_arguments)
            present = set(flags).intersection(_RQ4_FLAGS.values())
            if present != {expected_flag}:
                raise ValueError(
                    "RQ4 recipe must override exactly its selected parameter"
                )
            _required_option(
                hunt, expected_flag, _token("literal", expected_literal)
            )
    elif rq == "RQ6":
        if method not in RQ6_METHODS:
            raise ValueError("unsupported RQ6 method")
        if method in {"Poirot", "IsoNet++", "ProvG-Searcher"}:
            _validate_baseline_method(spec, commands, assets)
            _validate_baseline_stage_mode(commands, required=False)
        else:
            hunt = _one_command(commands, "hunt")
            _validate_hunt_seed(spec, hunt, assets)
            if method == "AttackWeaver-GPT-4o-2024-11-20":
                _required_option(hunt, "--backend", _token("literal", "openai"))
                _validate_paper_remote_config(hunt, assets)
            else:
                _required_option(hunt, "--backend", _token("literal", "local"))
                _validate_paper_adapter_manifest(
                    hunt, assets, expected_seed=spec.point.seed
                )
    elif rq == "RQ7":
        hunts = _commands_for(commands, "hunt")
        if not hunts:
            raise ValueError("RQ7 requires one hunt per canonical scenario")
        for hunt in hunts:
            _validate_hunt_seed(spec, hunt, assets)
            _validate_default_hunt_backend(
                hunt, assets, expected_seed=spec.point.seed
            )
        condition = spec.point.condition
        if condition == "none":
            if _commands_for(commands, "apply-benign-camouflage") or _commands_for(
                commands, "apply-ioc-dilution"
            ):
                raise ValueError("RQ7 none condition cannot execute a perturbation")
            for hunt in hunts:
                hunt_flags = _command_flags(hunt[4])  # type: ignore[arg-type]
                if (
                    "--query-perturbation" in hunt_flags
                    or "--perturbation-manifest" in hunt_flags
                ):
                    raise ValueError("RQ7 none condition cannot bind perturbation inputs")
            return
        try:
            percentage = int(condition.rsplit("-", 1)[1])
        except (IndexError, ValueError) as exc:
            raise ValueError("RQ7 condition lacks its perturbation percentage") from exc
        subcommand = (
            "apply-benign-camouflage"
            if "camouflage" in condition
            else "apply-ioc-dilution"
        )
        perturbs = _commands_for(commands, subcommand)
        if len(perturbs) != len(hunts):
            raise ValueError("RQ7 requires one perturbation per canonical scenario")
        by_output: Dict[str, Tuple[object, ...]] = {}
        for perturb in perturbs:
            _required_option(
                perturb, "--percentage", _token("literal", str(percentage))
            )
            _required_option(perturb, "--seed", _token("point", "seed"))
            perturb_flags = _command_flags(perturb[4])  # type: ignore[arg-type]
            token = perturb_flags.get("--output")
            if not isinstance(token, Mapping) or set(token) != {"output"}:
                raise ValueError("RQ7 perturbation must emit a typed output token")
            output_id = _text("RQ7 perturbation output", token["output"])
            if output_id in by_output:
                raise ValueError("RQ7 perturbation outputs must be unique")
            by_output[output_id] = perturb

        consumed = set()
        for hunt in hunts:
            hunt_flags = _command_flags(hunt[4])  # type: ignore[arg-type]
            manifest_token = hunt_flags.get("--perturbation-manifest")
            if not isinstance(manifest_token, Mapping) or set(manifest_token) != {
                "output"
            }:
                raise ValueError("RQ7 hunt must consume a perturbation artifact")
            output_id = _text("RQ7 hunt perturbation output", manifest_token["output"])
            perturb = by_output.get(output_id)
            if perturb is None or output_id in consumed:
                raise ValueError(
                    "RQ7 hunt must consume one unique matching perturbation artifact"
                )
            consumed.add(output_id)
            perturb_flags = _command_flags(perturb[4])  # type: ignore[arg-type]
            if subcommand == "apply-benign-camouflage":
                events_output = perturb_flags.get("--events-output")
                if not isinstance(events_output, Mapping) or set(events_output) != {
                    "output"
                }:
                    raise ValueError("RQ7 camouflage must emit perturbed event JSONL")
                if hunt_flags.get("--events") != events_output:
                    raise ValueError("RQ7 camouflage hunt must consume perturbed events")
                if "--query-perturbation" in hunt_flags:
                    raise ValueError("RQ7 camouflage cannot alter the reviewed query")
                parent_events = _asset_for_option(perturb, "--provenance-events")
                source_events = _asset_for_option(perturb, "--benign-events")
                benign_truth = _asset_for_option(
                    perturb, "--benign-ground-truth"
                )
                community_map_token = hunt_flags.get("--community-pair-map")
                producer_matches = [
                    producer
                    for producer in _commands_for(
                        commands, "materialize-community-domain"
                    )
                    if _command_flags(producer[4]).get(  # type: ignore[arg-type]
                        "--community-pair-map-output"
                    )
                    == community_map_token
                ]
                if len(producer_matches) != 1:
                    raise ValueError(
                        "RQ7 camouflage hunt lacks its runtime-domain producer"
                    )
                producer_flags = _command_flags(  # type: ignore[arg-type]
                    producer_matches[0][4]
                )
                _validate_producer_hunt_graph_semantics(
                    perturb_flags, hunt_flags
                )
                _validate_producer_hunt_graph_semantics(
                    producer_flags, hunt_flags
                )
                if perturb_flags.get("--gamma") != hunt_flags.get("--gamma"):
                    raise ValueError(
                        "RQ7 camouflage operator and hunt differ on --gamma"
                    )
                if _asset_for_option(
                    perturb, "--ground-truth"
                ) != _asset_for_option(
                    producer_matches[0], "--node-ground-truth"
                ):
                    raise ValueError(
                        "RQ7 camouflage and runtime-domain producer must share the "
                        "reviewed node/event ground truth"
                    )
                if hunt_flags.get("--perturbation-parent-events") != _token(
                    "asset", parent_events
                ):
                    raise ValueError("RQ7 hunt must rebind camouflage parent events")
                if hunt_flags.get("--perturbation-source-events") != _token(
                    "asset", source_events
                ):
                    raise ValueError("RQ7 hunt must rebind camouflage benign events")
                if producer_flags.get("--benign-ground-truth") != _token(
                    "asset", benign_truth
                ) or hunt_flags.get(
                    "--perturbation-benign-ground-truth"
                ) != _token(
                    "asset", benign_truth
                ):
                    raise ValueError(
                        "RQ7 camouflage operator, runtime domain, and hunt must "
                        "share the independent benign ground truth"
                    )
            else:
                output_token = _token("output", output_id)
                if hunt_flags.get("--query-perturbation") != output_token:
                    raise ValueError("RQ7 dilution hunt must consume the perturbed query")
                if _asset_for_option(perturb, "--query-artifact") != _asset_for_option(
                    hunt, "--query-artifact"
                ):
                    raise ValueError(
                        "RQ7 dilution must derive from the corresponding hunt query"
                    )
                if (
                    "--perturbation-parent-events" in hunt_flags
                    or "--perturbation-source-events" in hunt_flags
                    or "--perturbation-benign-ground-truth" in hunt_flags
                ):
                    raise ValueError("RQ7 dilution cannot bind camouflage event sources")
                if "--eligible-edge-ids" in perturb_flags:
                    raise ValueError(
                        "RQ7 dilution must use the complete reviewed query-edge "
                        "population"
                    )
        if consumed != set(by_output):
            raise ValueError("RQ7 contains an unconsumed perturbation artifact")


def _snapshot_stage(started: int, ended: int, snapshot: object) -> Mapping[str, object]:
    if not hasattr(snapshot, "to_dict"):
        raise TypeError("resource monitor returned an invalid snapshot")
    return {
        "ended_monotonic_ns": ended,
        "resource_snapshot": snapshot.to_dict(),
        "started_monotonic_ns": started,
    }


def _validated_native_stage(
    *,
    source: str,
    stage: str,
    interval: object,
    resource: object,
) -> Tuple[int, int, ResourceSnapshot]:
    """Parse one process-measured stage without trusting producer summaries."""

    _exact_keys(
        interval,  # type: ignore[arg-type]
        ("ended_monotonic_ns", "started_monotonic_ns"),
        f"{source} stage interval {stage!r}",
    )
    if not isinstance(interval, Mapping):
        raise ValueError(f"{source} stage {stage!r} interval is invalid")
    started = interval["started_monotonic_ns"]
    ended = interval["ended_monotonic_ns"]
    if (
        isinstance(started, bool)
        or not isinstance(started, int)
        or started < 0
        or isinstance(ended, bool)
        or not isinstance(ended, int)
        or ended <= started
    ):
        raise ValueError(f"{source} stage {stage!r} interval is invalid")
    _exact_keys(
        resource,  # type: ignore[arg-type]
        (
            "elapsed_seconds",
            "gpu_available",
            "gpu_peak_allocated_bytes",
            "gpu_peak_nvidia_smi_bytes",
            "gpu_peak_reserved_bytes",
            "host_available",
            "host_peak_rss_bytes",
            "notices",
            "nvidia_smi_available",
        ),
        f"{source} stage resource {stage!r}",
    )
    if not isinstance(resource, Mapping):
        raise ValueError(f"{source} stage {stage!r} resource snapshot is invalid")
    for flag in ("host_available", "gpu_available", "nvidia_smi_available"):
        if not isinstance(resource[flag], bool):
            raise ValueError(
                f"{source} stage {stage!r} resource {flag} must be boolean"
            )
    notices = resource["notices"]
    if not isinstance(notices, (list, tuple)) or any(
        not isinstance(value, str) for value in notices
    ):
        raise ValueError(
            f"{source} stage {stage!r} resource notices must be text"
        )
    snapshot = ResourceSnapshot(
        elapsed_seconds=resource["elapsed_seconds"],  # type: ignore[arg-type]
        host_peak_rss_bytes=resource["host_peak_rss_bytes"],  # type: ignore[arg-type]
        gpu_peak_allocated_bytes=resource["gpu_peak_allocated_bytes"],  # type: ignore[arg-type]
        gpu_peak_reserved_bytes=resource["gpu_peak_reserved_bytes"],  # type: ignore[arg-type]
        gpu_peak_nvidia_smi_bytes=resource["gpu_peak_nvidia_smi_bytes"],  # type: ignore[arg-type]
        host_available=resource["host_available"],  # type: ignore[arg-type]
        gpu_available=resource["gpu_available"],  # type: ignore[arg-type]
        nvidia_smi_available=resource["nvidia_smi_available"],  # type: ignore[arg-type]
        notices=tuple(notices),
    )
    measured = (ended - started) / 1_000_000_000.0
    tolerance = max(0.005, 1e-3 * max(measured, snapshot.elapsed_seconds))
    if abs(measured - snapshot.elapsed_seconds) > tolerance:
        raise ValueError(
            f"{source} stage {stage!r} interval differs from resource elapsed"
        )
    return started, ended, snapshot


def _aggregate_native_stage_rows(
    *,
    source: str,
    rows: Mapping[str, Sequence[Tuple[object, object]]],
) -> Mapping[str, Mapping[str, object]]:
    """Build cumulative stage measurements from independently measured runs.

    Elapsed time is the sum of the native monotonic intervals.  A memory peak is
    retained only when every constituent run measured that source; its value is
    then the maximum constituent peak.  This prevents missing telemetry from
    being silently treated as zero.
    """

    result: Dict[str, Mapping[str, object]] = {}
    for stage, raw_rows in rows.items():
        measured = tuple(
            _validated_native_stage(
                source=source,
                stage=stage,
                interval=interval,
                resource=resource,
            )
            for interval, resource in raw_rows
        )
        if not measured:
            continue
        if len(measured) == 1:
            started, ended, snapshot = measured[0]
            result[stage] = _snapshot_stage(started, ended, snapshot)
            continue

        total_ns = sum(ended - started for started, ended, _ in measured)
        aggregate_started = min(started for started, _, _ in measured)
        aggregate_ended = aggregate_started + total_ns
        snapshots = tuple(snapshot for _, _, snapshot in measured)

        host_available = all(snapshot.host_available for snapshot in snapshots)
        gpu_available = all(snapshot.gpu_available for snapshot in snapshots)
        nvidia_smi_available = all(
            snapshot.nvidia_smi_available for snapshot in snapshots
        )
        notices = sorted(
            {
                notice
                for snapshot in snapshots
                for notice in snapshot.notices
            }
        )
        notices.append(
            f"cumulative aggregate of {len(measured)} independently measured "
            f"{source} stage intervals; elapsed is their sum and available "
            "memory peaks are their maxima"
        )
        aggregate = ResourceSnapshot(
            elapsed_seconds=total_ns / 1_000_000_000.0,
            host_peak_rss_bytes=(
                max(
                    snapshot.host_peak_rss_bytes  # type: ignore[arg-type]
                    for snapshot in snapshots
                )
                if host_available
                else None
            ),
            gpu_peak_allocated_bytes=(
                max(
                    snapshot.gpu_peak_allocated_bytes  # type: ignore[arg-type]
                    for snapshot in snapshots
                )
                if gpu_available
                else None
            ),
            gpu_peak_reserved_bytes=(
                max(
                    snapshot.gpu_peak_reserved_bytes  # type: ignore[arg-type]
                    for snapshot in snapshots
                )
                if gpu_available
                else None
            ),
            gpu_peak_nvidia_smi_bytes=(
                max(
                    snapshot.gpu_peak_nvidia_smi_bytes  # type: ignore[arg-type]
                    for snapshot in snapshots
                )
                if nvidia_smi_available
                else None
            ),
            host_available=host_available,
            gpu_available=gpu_available,
            nvidia_smi_available=nvidia_smi_available,
            notices=tuple(notices),
        )
        result[stage] = _snapshot_stage(
            aggregate_started, aggregate_ended, aggregate
        )
    return result


def _native_hunt_stages(
    hunt_payloads: Sequence[Tuple[Mapping[str, object], Path]],
    required_stages: Sequence[str],
) -> Mapping[str, Mapping[str, object]]:
    if not required_stages:
        return {}
    rows: Dict[str, list[Tuple[object, object]]] = {}
    for payload, _ in hunt_payloads:
        intervals = payload.get("stage_intervals")
        resources = payload.get("stage_resources")
        if not isinstance(intervals, Mapping) or not isinstance(resources, Mapping):
            raise ValueError("hunt result lacks measured stage intervals/resources")
        for name in required_stages:
            if name not in intervals and name not in resources:
                continue
            if name not in intervals or name not in resources:
                raise ValueError(f"hunt stage {name!r} interval/resource mismatch")
            rows.setdefault(name, []).append((intervals[name], resources[name]))
    return _aggregate_native_stage_rows(source="hunt", rows=rows)


def _native_baseline_stages(
    baseline_payloads: Sequence[Mapping[str, object]],
    required_stages: Sequence[str],
) -> Mapping[str, Mapping[str, object]]:
    if not required_stages or not baseline_payloads:
        return {}
    rows: Dict[str, list[Tuple[object, object]]] = {}
    for payload in baseline_payloads:
        intervals = payload.get("stage_intervals")
        resources = payload.get("stage_resources")
        seconds = payload.get("stage_seconds")
        if not all(
            isinstance(value, Mapping) for value in (intervals, resources, seconds)
        ):
            raise ValueError("baseline prediction lacks native stage measurements")
        assert isinstance(intervals, Mapping)
        assert isinstance(resources, Mapping)
        assert isinstance(seconds, Mapping)
        if set(intervals) != set(resources) or set(intervals) != set(seconds):
            raise ValueError("baseline native stage measurements do not align")
        for name in required_stages:
            if name in intervals:
                rows.setdefault(name, []).append((intervals[name], resources[name]))
    return _aggregate_native_stage_rows(source="baseline", rows=rows)


def _native_matcher_stages(
    matcher_payloads: Sequence[MatcherPredictionArtifact],
    required_stages: Sequence[str],
) -> Mapping[str, Mapping[str, object]]:
    """Expose the measured matcher forward interval under its domain stage."""

    eligible = tuple(
        name for name in required_stages if name in {"matching", "search"}
    )
    if not eligible or not matcher_payloads:
        return {}
    if len(eligible) != 1:
        raise ValueError("matcher measurement must bind one matching/search stage")
    rows = {
        eligible[0]: tuple(
            (
                {
                    "ended_monotonic_ns": payload.measurement.ended_monotonic_ns,
                    "started_monotonic_ns": payload.measurement.started_monotonic_ns,
                },
                payload.measurement.resources.to_dict(),
            )
            for payload in matcher_payloads
        )
    }
    return _aggregate_native_stage_rows(source="matcher", rows=rows)


def _metric_required_stages(metrics: Sequence[str]) -> Tuple[str, ...]:
    stages = set()
    for metric in metrics:
        if metric.startswith("stage_seconds."):
            stages.add(metric.split(".", 1)[1])
        elif metric.startswith("stage_resources."):
            parts = metric.split(".")
            if len(parts) >= 3:
                stages.add(parts[1])
    return tuple(sorted(stages))


def _validate_rq2_matcher_explanation_lineage(
    matcher_payloads: Sequence[MatcherPredictionArtifact],
    batch_manifest: ExplanationBatchManifest,
) -> None:
    """Require RQ2 matching and explanation to use the identical test split."""

    shared_lineage = (
        "pair_dataset_manifest_sha256",
        "pair_dataset_file_sha256",
        "pair_split_manifest_sha256",
        "pair_split_file_sha256",
        "transe_checkpoint_sha256",
        "matcher_checkpoint_sha256",
        "matcher_training_manifest_sha256",
        "matcher_training_manifest_file_sha256",
        "matcher_model_sha256",
        "execution_seed",
        "matcher_training_seed",
    )
    if any(
        getattr(matcher_artifact, name) != getattr(batch_manifest, name)
        for matcher_artifact in matcher_payloads
        for name in shared_lineage
    ):
        raise ValueError(
            "RQ2 matcher predictions and explanations have different lineage"
        )
    if any(
        matcher_artifact.partition_pair_sha256 != batch_manifest.test_pair_sha256
        for matcher_artifact in matcher_payloads
    ):
        raise ValueError(
            "RQ2 matcher predictions and explanations cover different test pairs"
        )


def _validate_hunt_seed_provenance(
    spec: PaperSuiteRunSpec, payload: Mapping[str, object]
) -> None:
    provenance = payload.get("seed_provenance")
    if not isinstance(provenance, Mapping) or set(provenance) != {
        "execution_seed",
        "matcher_training_seed",
        "reasoner_training_seed",
        "semantics",
    }:
        raise ValueError("hunt result lacks exact seed provenance")
    if (
        provenance["execution_seed"] != spec.point.seed
        or provenance["matcher_training_seed"] != spec.point.seed
    ):
        raise ValueError("hunt result differs from the paper point matcher seed")
    semantics = provenance["semantics"]
    uses_remote_reasoner = (
        spec.point.rq == "RQ3" and "zero_shot_gpt4o" in spec.point.method
    ) or (
        spec.point.rq == "RQ6"
        and spec.point.method == "AttackWeaver-GPT-4o-2024-11-20"
    )
    if not isinstance(semantics, Mapping) or dict(semantics) != {
        "matcher": "deterministic_inference_from_seeded_checkpoint",
        "partition": "execution_seeded",
        "reasoner": (
            "seeded_adapter"
            if provenance["reasoner_training_seed"] is not None
            else (
                "remote_provider_best_effort_seed_hint_not_determinism_guarantee"
                if uses_remote_reasoner
                else "fixed_untrained_backend"
            )
        ),
    }:
        raise ValueError("hunt result seed semantics are invalid")
    uses_untrained_reasoner = (
        spec.point.rq == "RQ3" and "zero_shot_" in spec.point.method
    ) or (
        spec.point.rq == "RQ6"
        and spec.point.method == "AttackWeaver-GPT-4o-2024-11-20"
    )
    expected_reasoner_seed = None if uses_untrained_reasoner else spec.point.seed
    if provenance["reasoner_training_seed"] != expected_reasoner_seed:
        raise ValueError("hunt reasoner training seed differs from the paper point")


def _producer_binding(
    source: Path,
    destination: Path,
    *,
    artifact_sha256: str,
    manifest_parent: Path,
    extra: Optional[Mapping[str, str]] = None,
) -> Mapping[str, str]:
    digest = _sha256_file(source)
    _copy_bound(source, destination, digest)
    value = {
        "artifact_sha256": _sha256("artifact_sha256", artifact_sha256),
        "file_sha256": digest,
        "path": destination.relative_to(manifest_parent).as_posix(),
    }
    if extra:
        value.update(extra)
    return value


def _execution_source(
    *, role: str, kind: str, path: Path
) -> Mapping[str, str]:
    source = path.resolve()
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"execution source {role!r} must be a regular file")
    return {
        "file_sha256": _sha256_file(source),
        "kind": kind,
        "path": str(source),
        "role": role,
    }


def _build_execution_record(
    *,
    command_runs: Sequence[Mapping[str, object]],
    environment_sha256: Mapping[str, str],
    repository_root: Path,
    request_sha256: str,
    run_id: str,
    seed: int,
    source_tree: SourceTreeBinding,
    spec_sha256: str,
    orchestration_inputs: Mapping[str, Path],
) -> Mapping[str, object]:
    """Build the strict producer-verified execution-record.v1 artifact."""

    sources: list[Mapping[str, str]] = []
    source_roles = []
    python_path = Path(sys.executable).resolve()
    python_role = "command-source:python"
    sources.append(
        _execution_source(role=python_role, kind="command_source", path=python_path)
    )
    source_roles.append(python_role)
    for index, item in enumerate(source_tree.files):
        role = f"command-source:repository:{index:05d}"
        sources.append(
            _execution_source(
                role=role,
                kind="command_source",
                path=repository_root / item.path,
            )
        )
        source_roles.append(role)

    orchestration_roles = []
    for index, (name, path) in enumerate(sorted(orchestration_inputs.items())):
        role = f"input:orchestration:{index:05d}:{name}"
        sources.append(_execution_source(role=role, kind="input", path=path))
        orchestration_roles.append(role)

    commands = []
    for command_index, run in enumerate(command_runs):
        command_id = _text("command_id", run["command_id"])
        raw_argv = run["argv"]
        if not isinstance(raw_argv, list) or not raw_argv:
            raise ValueError("execution command argv must be non-empty")
        argv = list(raw_argv)
        argv[0] = str(python_path)
        raw_inputs = run["input_paths"]
        raw_outputs = run["output_paths"]
        if not isinstance(raw_inputs, tuple) or not isinstance(raw_outputs, tuple):
            raise TypeError("execution command paths must be tuples")
        input_roles = list(orchestration_roles if command_index == 0 else ())
        for input_index, path in enumerate(raw_inputs):
            if not isinstance(path, Path):
                raise TypeError("execution command input path is invalid")
            role = f"input:{command_index:05d}:{input_index:05d}"
            sources.append(_execution_source(role=role, kind="input", path=path))
            input_roles.append(role)
        output_roles = []
        for output_index, path in enumerate(raw_outputs):
            if not isinstance(path, Path):
                raise TypeError("execution command output path is invalid")
            role = f"output:{command_index:05d}:{output_index:05d}"
            sources.append(_execution_source(role=role, kind="output", path=path))
            output_roles.append(role)
        stdout_path = run["stdout_path"]
        stderr_path = run["stderr_path"]
        if not isinstance(stdout_path, Path) or not isinstance(stderr_path, Path):
            raise TypeError("execution command log path is invalid")
        stdout_role = f"stdout:{command_index:05d}"
        stderr_role = f"stderr:{command_index:05d}"
        sources.append(
            _execution_source(role=stdout_role, kind="stdout", path=stdout_path)
        )
        sources.append(
            _execution_source(role=stderr_role, kind="stderr", path=stderr_path)
        )
        commands.append(
            {
                "argv": argv,
                "command_id": command_id,
                "command_source_roles": sorted(source_roles),
                "input_roles": sorted(input_roles),
                "output_roles": sorted(output_roles),
                "returncode": 0,
                "stderr_role": stderr_role,
                "stdout_role": stdout_role,
            }
        )
    stable_sources = sorted(
        sources,
        key=lambda row: (
            row["kind"],
            row["role"],
            row["path"],
            row["file_sha256"],
        ),
    )
    return ExecutionRecordArtifact(
        run_id=run_id,
        seed=seed,
        spec_sha256=spec_sha256,
        output_kind="paper_cell",
        request_sha256=request_sha256,
        cwd=str(repository_root),
        environment_sha256=environment_sha256,
        sources=tuple(stable_sources),
        commands=tuple(commands),
    ).to_dict()


def execute_request(
    request: Mapping[str, object], *, recipe_asset: str
) -> Mapping[str, str]:
    """Execute one verified request and return the evaluator stdout contract."""

    spec_payload = request["specification"]
    if not isinstance(spec_payload, Mapping):
        raise TypeError("request specification must be an object")
    spec = PaperSuiteRunSpec.from_dict(spec_payload)
    if request["cwd"] != str(Path.cwd().resolve()):
        raise ValueError("paper-point process cwd differs from the bound request")
    if request["environment_sha256"] != _environment_hashes():
        raise ValueError("paper-point process environment differs from the bound request")
    request_bound_files: Dict[str, Path] = {}
    for field in ("assets_manifest", "routing_manifest"):
        binding = request[field]
        if not isinstance(binding, Mapping):
            raise TypeError(f"request {field} binding must be an object")
        request_bound_files[field] = _read_bound_file(
            binding, f"request {field}"
        ).path
    raw_command_files = request["command_files"]
    if not isinstance(raw_command_files, Mapping) or "0" not in raw_command_files:
        raise ValueError("request command_files must bind its executable")
    command_file_paths = {}
    for raw_index, binding in raw_command_files.items():
        if not isinstance(raw_index, str) or not raw_index.isdigit():
            raise ValueError("request command_files keys must be argv indices")
        if not isinstance(binding, Mapping):
            raise TypeError("request command file binding must be an object")
        command_file_paths[int(raw_index)] = _read_bound_file(
            binding, f"request command_files[{raw_index}]"
        ).path
    request_command = request["command"]
    expected_command = [
        str(Path(sys.executable).resolve()),
        "-m",
        "attackweaver.cli",
        "execute-paper-point",
        "--recipe-asset",
        recipe_asset,
    ]
    if request_command != expected_command:
        raise ValueError(
            "request command must be the exact first-party paper-point executor argv"
        )
    for index, path in command_file_paths.items():
        if index >= len(request_command) or request_command[index] != str(path):
            raise ValueError("request command differs from its command-file binding")
    workspace = _safe_directory(
        Path(_text("workspace_root", request["workspace_root"])), "workspace root"
    )
    raw_assets = request["assets"]
    if not isinstance(raw_assets, Mapping) or not raw_assets:
        raise ValueError("request assets must be a non-empty object")
    assets: Dict[str, _BoundFile] = {}
    for raw_name, binding in raw_assets.items():
        name = _text("request asset name", raw_name)
        if not isinstance(binding, Mapping):
            raise TypeError(f"request asset {name!r} binding must be an object")
        assets[name] = _read_bound_file(binding, f"request asset {name!r}")
    recipe_name = _text("recipe_asset", recipe_asset)
    if recipe_name not in assets:
        raise ValueError("selected recipe asset is absent from the request")
    recipe = _recipe(
        _bound_content(assets[recipe_name], "paper-point execution recipe"),
        spec,
    )
    requested_assets = recipe["request_assets"]
    if (
        not isinstance(requested_assets, list)
        or any(not isinstance(name, str) for name in requested_assets)
        or len(requested_assets) != len(set(requested_assets))
    ):
        raise ValueError("recipe request_assets must be a unique text array")
    if set(assets) != {recipe_name, *requested_assets}:
        raise ValueError("request assets must exactly equal the recipe asset closure")

    repository_root = Path.cwd().resolve()
    source_tree_asset, source_tree = _load_source_tree(
        recipe["source_tree"],
        assets=assets,
        repository_root=repository_root,
    )

    request_sha256 = _sha256_json(request)
    source_root = _safe_directory(
        workspace / "evidence-sources" / spec.point.run_id,
        "paper-point source root",
        create=True,
    )
    output_root = _safe_directory(
        source_root / "outputs", "paper-point output root", create=True
    )
    raw_stages = recipe["stages"]
    if not isinstance(raw_stages, list) or not raw_stages:
        raise ValueError("paper-point recipe must contain executable stages")

    output_definitions: Dict[str, Mapping[str, object]] = {}
    commands = []
    for stage_index, raw_stage in enumerate(raw_stages):
        _exact_keys(raw_stage, ("commands", "name"), f"stage[{stage_index}]")
        stage_name = raw_stage["name"]
        if stage_name is not None:
            stage_name = _text(f"stage[{stage_index}].name", stage_name)
        stage_commands = raw_stage["commands"]
        if not isinstance(stage_commands, list) or not stage_commands:
            raise ValueError(f"stage[{stage_index}] requires commands")
        for command_index, raw_command in enumerate(stage_commands):
            _exact_keys(
                raw_command,
                (
                    "arguments",
                    "command_id",
                    "outputs",
                    "source_asset",
                    "subcommand",
                    "timeout_seconds",
                ),
                f"stage[{stage_index}].commands[{command_index}]",
            )
            command_id = _text("command_id", raw_command["command_id"])
            subcommand = _text("subcommand", raw_command["subcommand"])
            if subcommand not in _ALLOWED_SUBCOMMANDS[spec.point.rq]:
                raise ValueError(
                    f"subcommand {subcommand!r} is not allowed for {spec.point.rq}"
                )
            source_asset = _text("command source_asset", raw_command["source_asset"])
            if source_asset != source_tree_asset:
                raise ValueError(
                    "every paper-point command must bind the complete repository "
                    "source-tree asset"
                )
            raw_outputs = raw_command["outputs"]
            if not isinstance(raw_outputs, Mapping):
                raise TypeError("command outputs must be an object")
            command_output_ids = []
            for raw_output_id, raw_output in raw_outputs.items():
                output_id = _text("output_id", raw_output_id)
                if output_id in output_definitions:
                    raise ValueError("paper-point output IDs must be globally unique")
                output_definitions[output_id] = _output_definition(
                    output_id, raw_output, output_root
                )
                command_output_ids.append(output_id)
            commands.append(
                (
                    stage_index,
                    stage_name,
                    command_id,
                    subcommand,
                    raw_command["arguments"],
                    tuple(command_output_ids),
                    raw_command["timeout_seconds"],
                    source_asset,
                )
            )

    seen_command_ids = [row[2] for row in commands]
    if len(seen_command_ids) != len(set(seen_command_ids)):
        raise ValueError("paper-point command IDs must be unique")
    subcommands = {row[3] for row in commands}
    rq = spec.point.rq
    if rq == "RQ2":
        if not {
            "predict-matcher",
            "adapt-matcher-prediction",
            "explain-split",
        } <= subcommands:
            raise ValueError(
                "RQ2 requires measured matcher inference, typed adaptation, and "
                "full-split explanation"
            )
    elif rq in {"RQ3", "RQ4"} and "hunt" not in subcommands:
        raise ValueError(f"{rq} requires a first-party hunt execution")
    elif rq == "RQ1" and not (
        {"predict-matcher", "adapt-matcher-prediction"} <= subcommands
        or {"predict-baseline", "adapt-baseline-prediction"} <= subcommands
    ):
        raise ValueError(
            "RQ1 requires measured matcher or baseline inference plus typed adaptation"
        )
    elif rq in {"RQ5", "RQ6"} and not (
        "hunt" in subcommands
        or {"predict-baseline", "adapt-baseline-prediction"} <= subcommands
    ):
        raise ValueError(
            f"{rq} requires hunt or measured baseline inference plus typed adaptation"
        )
    elif rq == "RQ7":
        if "hunt" not in subcommands:
            raise ValueError("RQ7 requires a first-party hunt execution")
        condition = spec.point.condition
        if "camouflage" in condition and "apply-benign-camouflage" not in subcommands:
            raise ValueError("RQ7 camouflage point must execute the camouflage operator")
        if "dilution" in condition and "apply-ioc-dilution" not in subcommands:
            raise ValueError("RQ7 dilution point must execute the dilution operator")

    _validate_recipe_semantics(spec, commands, assets)

    used_assets = set()
    used_assets.add(source_tree_asset)
    for row in commands:
        used_assets.add(row[7])
        raw_arguments = row[4]
        if not isinstance(raw_arguments, list):
            raise TypeError("command arguments must be an array")
        for token in raw_arguments:
            if isinstance(token, Mapping) and set(token) == {"asset"}:
                used_assets.add(_text("command asset token", token["asset"]))
    domain_preflight = _logical_binding(recipe["domain"], "domain")
    if "request_asset" in domain_preflight:
        used_assets.add(domain_preflight["request_asset"])
    else:
        domain_output = domain_preflight["output"]
        if (
            domain_output not in output_definitions
            or output_definitions[domain_output]["role"] != "observation_domain"
        ):
            raise ValueError("recipe domain must bind a typed observation-domain output")
    raw_truth_preflight = recipe["ground_truth"]
    if not isinstance(raw_truth_preflight, list):
        raise ValueError("recipe ground_truth must be an array")
    if not raw_truth_preflight and not _is_stage_only_volume_point(spec):
        raise ValueError("recipe ground_truth must contain bindings")
    if raw_truth_preflight and _is_stage_only_volume_point(spec):
        raise ValueError("RQ5 volume recipes cannot bind ground truth")
    for index, row in enumerate(raw_truth_preflight):
        binding = _logical_binding(row, f"ground_truth[{index}]")
        if "request_asset" in binding:
            used_assets.add(binding["request_asset"])
        else:
            truth_output = binding["output"]
            if (
                truth_output not in output_definitions
                or output_definitions[truth_output]["role"] != "ground_truth"
            ):
                raise ValueError(
                    "recipe ground truth must bind a typed ground-truth output"
                )
    if recipe["pricing"] is not None:
        pricing_preflight = _logical_binding(recipe["pricing"], "pricing")
        if "request_asset" not in pricing_preflight:
            raise ValueError("pricing must remain a request-bound source")
        used_assets.add(pricing_preflight["request_asset"])
        if recipe["pricing_source_document"] is None:
            raise ValueError("pricing requires a request-bound source document")
        used_assets.add(
            _request_asset_binding(
                recipe["pricing_source_document"], "pricing_source_document"
            )
        )
    elif recipe["pricing_source_document"] is not None:
        raise ValueError("non-LLM recipe cannot bind a pricing source document")
    if used_assets != set(requested_assets):
        raise ValueError(
            "recipe request_assets must exactly equal all command/domain source assets"
        )

    final_preflight = recipe["final"]
    _exact_keys(
        final_preflight,
        ("derive_community_from_hunts", "explanations", "hunt_results", "predictions"),
        "recipe final",
    )  # type: ignore[arg-type]
    assert isinstance(final_preflight, Mapping)
    for field, expected_roles in (
        ("predictions", frozenset({"prediction"})),
        ("explanations", frozenset({"explanation", "explanation_batch"})),
        ("hunt_results", frozenset({"hunt_result"})),
    ):
        ids = final_preflight[field]
        if not isinstance(ids, list) or len(ids) != len(set(ids)):
            raise ValueError(f"recipe final.{field} must be a unique output-ID array")
        actual_ids = {
            output_id
            for output_id, definition in output_definitions.items()
            if definition["role"] in expected_roles
        }
        if set(ids) != actual_ids:
            raise ValueError(
                f"recipe final.{field} must cover every eligible output exactly"
            )
    if not final_preflight["predictions"] and not _is_stage_only_volume_point(spec):
        raise ValueError("paper-point recipe must produce typed predictions")
    if final_preflight["predictions"] and _is_stage_only_volume_point(spec):
        raise ValueError("RQ5 volume recipes cannot produce typed predictions")

    external_stages: Dict[str, Mapping[str, object]] = {}
    command_records = []
    for stage_index, raw_stage in enumerate(raw_stages):
        stage_commands = [row for row in commands if row[0] == stage_index]
        stage_name = stage_commands[0][1]
        monitor = ResourceMonitor(ResourcePolicy()) if stage_name is not None else None
        started = monotonic_ns()
        context = monitor if monitor is not None else nullcontext()
        with context:
            for (
                _,
                _,
                command_id,
                subcommand,
                raw_arguments,
                output_ids,
                raw_timeout,
                source_asset,
            ) in stage_commands:
                if not isinstance(raw_arguments, list):
                    raise TypeError("command arguments must be an array")
                timeout = raw_timeout
                if (
                    isinstance(timeout, bool)
                    or not isinstance(timeout, (int, float))
                    or not math.isfinite(float(timeout))
                    or timeout <= 0
                ):
                    raise ValueError("command timeout_seconds must be positive")
                for output_id in output_ids:
                    output_path = output_definitions[output_id]["path"]
                    assert isinstance(output_path, Path)
                    if output_path.exists() or output_path.is_symlink():
                        raise ValueError("paper-point command output already exists")
                argv = [
                    str(Path(sys.executable).resolve()),
                    "-m",
                    "attackweaver.cli",
                    subcommand,
                    *[
                        _argument(
                            token,
                            assets=assets,
                            outputs=output_definitions,
                            spec=spec,
                        )
                        for token in raw_arguments
                    ],
                ]
                adapter_manifest_path: Optional[Path] = None
                adapter_manifest_bytes: Optional[bytes] = None
                adapter_artifact_paths: Tuple[Path, ...] = tuple()
                adapter_snapshot: Optional[Mapping[str, Tuple[int, str]]] = None
                adapter_option = (
                    None
                    if subcommand == "merge-observation-domains"
                    else _command_flags(raw_arguments).get("--adapter-manifest")
                )
                if adapter_option is not None:
                    if (
                        not isinstance(adapter_option, Mapping)
                        or set(adapter_option) != {"asset"}
                    ):
                        raise ValueError(
                            "--adapter-manifest must bind a request asset"
                        )
                    adapter_asset = _text(
                        "--adapter-manifest request asset", adapter_option["asset"]
                    )
                    adapter_binding = assets[adapter_asset]
                    adapter_manifest_path = adapter_binding.path
                    adapter_manifest_bytes = _bound_content(
                        adapter_binding, "LoRA training manifest"
                    )
                    live_adapter = _strict_object_bytes(
                        adapter_manifest_bytes, "LoRA training manifest"
                    )
                    adapter_artifact_paths = _verified_adapter_artifact_paths(
                        adapter_manifest_path, live_adapter
                    )
                    adapter_snapshot = _input_file_snapshot(
                        (adapter_manifest_path, *adapter_artifact_paths)
                    )
                completed = subprocess.run(
                    argv,
                    cwd=str(Path.cwd().resolve()),
                    env=dict(os.environ),
                    capture_output=True,
                    check=False,
                    timeout=float(timeout),
                )
                stdout_path = source_root / "command-logs" / f"{command_id}.stdout"
                stderr_path = source_root / "command-logs" / f"{command_id}.stderr"
                _create_bytes(stdout_path, completed.stdout, "command stdout")
                _create_bytes(stderr_path, completed.stderr, "command stderr")
                if adapter_manifest_path is not None:
                    assert adapter_manifest_bytes is not None
                    assert adapter_snapshot is not None
                    closure = (adapter_manifest_path, *adapter_artifact_paths)
                    if _input_file_snapshot(closure) != adapter_snapshot:
                        raise ValueError(
                            "paper LoRA adapter closure changed during execution"
                        )
                    current_size, current_digest, current_manifest_bytes = (
                        _stream_file_identity(
                            adapter_manifest_path,
                            "LoRA training manifest",
                            capture_limit=_BOUND_JSON_LIMIT,
                        )
                    )
                    if (
                        current_size != len(adapter_manifest_bytes)
                        or current_digest
                        != hashlib.sha256(adapter_manifest_bytes).hexdigest()
                        or current_manifest_bytes != adapter_manifest_bytes
                    ):
                        raise ValueError(
                            "paper LoRA manifest changed during execution"
                        )
                    assert current_manifest_bytes is not None
                    current_payload = _strict_object_bytes(
                        current_manifest_bytes, "LoRA training manifest"
                    )
                    if _verified_adapter_artifact_paths(
                        adapter_manifest_path, current_payload
                    ) != adapter_artifact_paths:
                        raise ValueError(
                            "paper LoRA artifact closure changed during execution"
                        )
                if completed.returncode != 0:
                    detail = completed.stderr.decode("utf-8", "replace").strip()
                    raise RuntimeError(
                        f"paper-point command {command_id!r} failed with exit "
                        f"code {completed.returncode}: {detail}"
                    )
                output_paths = []
                for output_id in output_ids:
                    definition = output_definitions[output_id]
                    output_path = definition["path"]
                    assert isinstance(output_path, Path)
                    role = definition["role"]
                    if role in _DIRECTORY_OUTPUT_ROLES:
                        _safe_directory(output_path, f"output {output_id!r}")
                        for child in sorted(output_path.rglob("*")):
                            if child.is_symlink():
                                raise ValueError(
                                    "paper-point output directories cannot contain links"
                                )
                            if child.is_file():
                                output_paths.append(child.resolve())
                    else:
                        if output_path.is_symlink() or not output_path.is_file():
                            raise ValueError(
                                f"command failed to create output {output_id!r}"
                            )
                        output_paths.append(output_path.resolve())
                input_paths = []
                for token in raw_arguments:
                    if not isinstance(token, Mapping) or len(token) != 1:
                        continue
                    kind, raw_value = next(iter(token.items()))
                    if kind == "asset":
                        input_paths.append(
                            assets[_text("command input asset", raw_value)].path
                        )
                    elif kind == "output":
                        output_name = _text("command input output", raw_value)
                        if output_name not in output_ids:
                            path = output_definitions[output_name]["path"]
                            assert isinstance(path, Path)
                            input_paths.append(path)
                input_paths.extend(adapter_artifact_paths)
                input_paths = list(dict.fromkeys(path.resolve() for path in input_paths))
                command_records.append(
                    {
                        "argv": argv,
                        "command_id": command_id,
                        "input_paths": tuple(input_paths),
                        "output_paths": tuple(output_paths),
                        "stderr_path": stderr_path,
                        "stdout_path": stdout_path,
                    }
                )
        ended = monotonic_ns()
        if stage_name is not None:
            assert monitor is not None
            if stage_name in external_stages:
                raise ValueError("paper-point stage names must be unique")
            external_stages[stage_name] = _snapshot_stage(
                started, ended, monitor.snapshot
            )

    declared_files = {
        definition["path"].resolve()
        for definition in output_definitions.values()
        if definition["role"] not in _DIRECTORY_OUTPUT_ROLES
    }
    declared_directories = tuple(
        definition["path"].resolve()
        for definition in output_definitions.values()
        if definition["role"] in _DIRECTORY_OUTPUT_ROLES
    )
    for generated in output_root.rglob("*"):
        if generated.is_symlink():
            raise ValueError("paper-point output tree cannot contain symbolic links")
        if not generated.is_file():
            continue
        resolved = generated.resolve()
        allowed = resolved in declared_files
        if not allowed:
            for directory in declared_directories:
                try:
                    resolved.relative_to(directory)
                except ValueError:
                    continue
                allowed = True
                break
        if not allowed:
            raise ValueError(
                f"paper-point command created an undeclared output: {resolved}"
            )

    predictions: Dict[str, Tuple[PredictionArtifact, Path]] = {}
    explanations = []
    hunt_payloads = []
    baseline_payloads = []
    matcher_payloads = []
    explanation_label_bindings = []
    explanation_batch_results = []
    runtime_pair_datasets: Dict[str, GraphPairDataset] = {}
    runtime_pair_splits: Dict[str, PairSplitManifest] = {}
    runtime_truth_outputs: Dict[str, GroundTruthArtifact] = {}
    runtime_split_paths: Dict[str, Path] = {}
    runtime_truth_paths: Dict[str, Path] = {}
    community_pair_maps: Dict[str, CommunityPairMapArtifact] = {}
    runtime_domain_fragments = set()
    for output_id, definition in output_definitions.items():
        role = definition["role"]
        path = definition["path"]
        scenario_id = definition["scenario_id"]
        assert isinstance(path, Path)
        if role == "prediction":
            payload = _strict_object_bytes(
                _small_structured_file_content(path, f"prediction {output_id}"),
                f"prediction {output_id}",
            )
            artifact = PredictionArtifact.from_dict(payload)
            if scenario_id != artifact.scenario_id:
                raise ValueError("prediction output scenario binding mismatch")
            if artifact.scenario_id in predictions:
                raise ValueError("prediction outputs must be unique by scenario")
            predictions[artifact.scenario_id] = (artifact, path)
        elif role == "explanation":
            payload = _strict_object_bytes(
                _small_structured_file_content(path, f"explanation {output_id}"),
                f"explanation {output_id}",
            )
            artifact = ExplanationArtifact.from_dict(payload)
            explanations.append((artifact, path, scenario_id))
        elif role == "explanation_batch":
            producers = [row for row in commands if output_id in row[5]]
            if len(producers) != 1 or producers[0][3] != "explain-split":
                raise ValueError(
                    "explanation batch must be produced by one explain-split command"
                )
            if scenario_id is None:
                raise ValueError(
                    "explanation batch must bind its dataset-family scenario"
                )
            edge_labels_asset = _asset_for_option(producers[0], "--edge-labels")
            labels_artifact = load_explanation_edge_labels(
                assets[edge_labels_asset].path
            )
            result = load_explanation_batch(
                path, edge_labels_path=assets[edge_labels_asset].path
            )
            if (
                result.manifest.execution_seed != spec.point.seed
                or result.manifest.matcher_training_seed != spec.point.seed
            ):
                raise ValueError(
                    "explanation batch seed differs from the paper point seed"
                )
            expected_method = _EXPLAINER_METHODS[spec.point.method]
            if result.manifest.methods != (expected_method,):
                raise ValueError(
                    "explanation batch must contain exactly the selected paper method"
                )
            if len(result.manifest.records) != len(result.artifacts):
                raise ValueError("explanation batch record/artifact count mismatch")
            for record, artifact in zip(
                result.manifest.records, result.artifacts
            ):
                relative = PurePosixPath(record.artifact_relative_path)
                artifact_path = path.joinpath(*relative.parts).resolve()
                try:
                    artifact_path.relative_to(path.resolve())
                except ValueError as exc:
                    raise ValueError(
                        "explanation artifact escapes its declared batch directory"
                    ) from exc
                if artifact.pair_id != record.pair_id:
                    raise ValueError(
                        "explanation artifact differs from its batch pair binding"
                    )
                explanations.append((artifact, artifact_path, scenario_id))
            explanation_label_bindings.append(
                (labels_artifact, scenario_id, edge_labels_asset)
            )
            explanation_batch_results.append(result)
        elif role == "community_pair_map":
            artifact = CommunityPairMapArtifact.from_json(
                _small_structured_file_content(
                    path, f"community-pair map {output_id}"
                ).decode("utf-8")
            )
            if scenario_id is None or artifact.scenario_id != scenario_id:
                raise ValueError(
                    "community-pair artifact differs from its output scenario"
                )
            if scenario_id in community_pair_maps:
                raise ValueError("community-pair outputs must be unique by scenario")
            community_pair_maps[scenario_id] = artifact
        elif role == "graph_pairs":
            if scenario_id is None or scenario_id in runtime_pair_datasets:
                raise ValueError("runtime graph-pair output requires a unique scenario")
            runtime_pair_datasets[scenario_id] = load_graph_pair_jsonl(path)
        elif role == "pair_split":
            if scenario_id is None or scenario_id in runtime_pair_splits:
                raise ValueError("runtime pair-split output requires a unique scenario")
            runtime_pair_splits[scenario_id] = load_pair_split_manifest(path)
            runtime_split_paths[scenario_id] = path
        elif role == "ground_truth":
            artifact = GroundTruthArtifact.from_dict(
                _strict_object_bytes(
                    _small_structured_file_content(path, f"ground truth {output_id}"),
                    f"ground truth {output_id}",
                )
            )
            if (
                scenario_id is None
                or artifact.scenario_id != scenario_id
                or scenario_id in runtime_truth_outputs
            ):
                raise ValueError("runtime ground truth differs from its output scenario")
            runtime_truth_outputs[scenario_id] = artifact
            runtime_truth_paths[scenario_id] = path
        elif role == "observation_domain_fragment":
            payload = _strict_object_bytes(
                _small_structured_file_content(path, f"domain fragment {output_id}"),
                f"domain fragment {output_id}",
            )
            if (
                scenario_id is None
                or payload.get("format_version")
                != "attackweaver.observation-domain.v1"
                or payload.get("scenario_ids") != [scenario_id]
                or scenario_id in runtime_domain_fragments
            ):
                raise ValueError("runtime domain fragment has an invalid scenario binding")
            runtime_domain_fragments.add(scenario_id)
        elif role == "observation_domain":
            if scenario_id is not None:
                raise ValueError("merged observation domain cannot bind one scenario")
        elif role == "hunt_result":
            payload = _strict_object_bytes(
                _small_structured_file_content(path, f"hunt result {output_id}"),
                f"hunt result {output_id}",
            )
            _validate_hunt_seed_provenance(spec, payload)
            hunt_payloads.append((payload, path, scenario_id))
        elif role == "baseline_prediction":
            payload = _strict_object_bytes(
                _small_structured_file_content(
                    path, f"baseline prediction {output_id}"
                ),
                f"baseline prediction {output_id}",
            )
            artifact = BaselinePredictionArtifact.from_dict(payload)
            if artifact.method != spec.point.method:
                raise ValueError("baseline prediction method differs from paper point")
            if artifact.execution_seed != spec.point.seed:
                raise ValueError("baseline prediction seed differs from paper point")
            if spec.point.rq == "RQ6":
                if (
                    artifact.scenario_id != spec.point.scenario_id
                    or not artifact.scenario_input_sha256
                ):
                    raise ValueError(
                        "RQ6 baseline prediction lacks matching scenario lineage"
                    )
            elif artifact.scenario_input_sha256:
                raise ValueError(
                    "baseline scenario lineage is valid only for RQ6 paper points"
                )
            baseline_payloads.append(payload)
        elif role == "matcher_prediction":
            payload = _strict_object_bytes(
                _small_structured_file_content(
                    path, f"matcher prediction {output_id}"
                ),
                f"matcher prediction {output_id}",
            )
            artifact = MatcherPredictionArtifact.from_dict(payload)
            if artifact.partition != "test" or not artifact.require_complete_checkpoint:
                raise ValueError(
                    "paper matcher prediction must bind the completed test split"
                )
            if (
                artifact.execution_seed != spec.point.seed
                or artifact.matcher_training_seed != spec.point.seed
                or artifact.seed_semantics
                != "deterministic_inference_from_seeded_checkpoint"
            ):
                raise ValueError(
                    "matcher prediction seed differs from the paper point seed"
                )
            matcher_payloads.append(artifact)

    if runtime_pair_datasets or runtime_pair_splits:
        if set(runtime_pair_datasets) != set(runtime_pair_splits):
            raise ValueError("runtime graph-pair datasets and splits must align")
        for scenario_id, dataset in runtime_pair_datasets.items():
            validate_pair_split(dataset, runtime_pair_splits[scenario_id])
    dynamic_scenarios = set(runtime_pair_datasets)
    if any(
        values
        for values in (
            runtime_pair_datasets,
            runtime_pair_splits,
            runtime_truth_outputs,
            runtime_domain_fragments,
        )
    ) and not (
        dynamic_scenarios
        == set(runtime_pair_splits)
        == set(runtime_truth_outputs)
        == runtime_domain_fragments
    ):
        raise ValueError("runtime community-domain outputs must cover identical scenarios")
    if dynamic_scenarios:
        if set(community_pair_maps) != dynamic_scenarios:
            raise ValueError(
                "runtime community domains require one community-pair map per scenario"
            )
        for scenario_id in sorted(dynamic_scenarios):
            dataset = runtime_pair_datasets[scenario_id]
            split = runtime_pair_splits[scenario_id]
            truth = runtime_truth_outputs[scenario_id]
            community_map = community_pair_maps[scenario_id]
            bindings = community_map.bindings
            expected_hashes = tuple(binding.pair_sha256 for binding in bindings)
            if (
                dataset.manifest.file_sha256
                != community_map.graph_pair_file_sha256
                or tuple(split.test_pair_sha256) != expected_hashes
                or community_map.ground_truth_sha256 != truth.artifact_sha256
                or _sha256_file(runtime_split_paths[scenario_id])
                != community_map.source_sha256["pair_split"]
                or _sha256_file(runtime_truth_paths[scenario_id])
                != community_map.source_sha256["ground_truth"]
                or dict(truth.graph_pair_labels or {})
                != {binding.pair_id: binding.label for binding in bindings}
            ):
                raise ValueError(
                    "runtime pair corpus, split, truth, and community map disagree"
                )
            test_pairs = {
                pair.pair_sha256: pair
                for pair in dataset.pairs
                if pair.pair_sha256 in set(split.test_pair_sha256)
            }
            if set(test_pairs) != set(expected_hashes):
                raise ValueError("runtime test split lacks a community-bound pair")
            for binding in bindings:
                pair = test_pairs[binding.pair_sha256]
                candidate_edge_ids = set(
                    graph_edge_identifier_map(pair.candidate_graph)
                )
                if (
                    pair.manifest.pair_id != binding.pair_id
                    or pair.manifest.label is not binding.label
                    or pair.manifest.query_graph_sha256
                    != community_map.query_graph_sha256
                    or pair.manifest.query_parent_graph_sha256
                    != community_map.reviewed_query_graph_sha256
                    or pair.manifest.candidate_graph_sha256
                    != binding.community_graph_sha256
                    or tuple(sorted(node.id for node in pair.candidate_graph.nodes))
                    != binding.node_ids
                    or not set(binding.added_edge_ids).issubset(candidate_edge_ids)
                ):
                    raise ValueError(
                        "runtime graph pair differs from its effective query or "
                        "runtime community binding"
                    )

    expected_matcher_payloads = len(_commands_for(commands, "predict-matcher"))
    if (
        spec.point.rq == "RQ1" and spec.point.method == "AttackWeaver"
    ) or spec.point.rq == "RQ2":
        if (
            expected_matcher_payloads == 0
            or len(matcher_payloads) != expected_matcher_payloads
        ):
            raise ValueError(
                "matcher paper points require one measured artifact per scenario"
            )
    elif matcher_payloads:
        raise ValueError("matcher prediction artifacts are invalid for this paper point")
    if spec.point.rq == "RQ2":
        if len(explanation_batch_results) != 1:
            raise ValueError("RQ2 requires one loaded explanation batch")
        batch_manifest = explanation_batch_results[0].manifest
        _validate_rq2_matcher_explanation_lineage(
            matcher_payloads, batch_manifest
        )

    domain_binding = _logical_binding(recipe["domain"], "domain")
    truth_rows = recipe["ground_truth"]
    stage_only_volume = _is_stage_only_volume_point(spec)
    _validate_stage_only_query_containment(
        spec, commands, assets, hunt_payloads
    )
    if not isinstance(truth_rows, list):
        raise ValueError("recipe ground_truth must be an array")
    if not truth_rows and not stage_only_volume:
        raise ValueError("recipe ground_truth must contain bindings")
    if truth_rows and stage_only_volume:
        raise ValueError("RQ5 volume recipes cannot bind ground truth")
    truth_bindings = [
        _logical_binding(row, f"ground_truth[{index}]")
        for index, row in enumerate(truth_rows)
    ]
    pricing_binding = (
        None
        if recipe["pricing"] is None
        else _logical_binding(recipe["pricing"], "pricing")
    )
    pricing_document_request_asset = (
        None
        if recipe["pricing_source_document"] is None
        else _request_asset_binding(
            recipe["pricing_source_document"], "pricing_source_document"
        )
    )
    domain_file = _resolve_logical_binding(
        domain_binding,
        assets=assets,
        outputs=output_definitions,
        name="observation domain",
        expected_output_role="observation_domain",
    )
    truth_files = [
        _resolve_logical_binding(
            row,
            assets=assets,
            outputs=output_definitions,
            name=f"ground truth {index}",
            expected_output_role="ground_truth",
        )
        for index, row in enumerate(truth_bindings)
    ]
    truth_artifacts = tuple(
        GroundTruthArtifact.from_dict(
            _strict_object_bytes(
                _bound_content(binding, f"ground truth {index}"),
                f"ground truth {index}",
            )
        )
        for index, binding in enumerate(truth_files)
    )
    if len({truth.scenario_id for truth in truth_artifacts}) != len(truth_artifacts):
        raise ValueError("ground-truth bindings must have unique scenario IDs")
    source_asset_hashes = {
        row["asset_name"]: binding.sha256
        for row, binding in zip(truth_bindings, truth_files)
    }
    if dynamic_scenarios:
        for truth, binding in zip(truth_artifacts, truth_files):
            for prefix in (
                "ground_truth",
                "edge_ground_truth",
                "community_ground_truth",
            ):
                alias = f"{prefix}:{truth.scenario_id}"
                existing = source_asset_hashes.get(alias)
                if existing is not None and existing != binding.sha256:
                    raise ValueError(
                        "runtime ground-truth source aliases disagree on file identity"
                    )
                source_asset_hashes[alias] = binding.sha256
    if pricing_binding is not None:
        if "request_asset" not in pricing_binding:
            raise ValueError("pricing must remain a request-bound source")
        source_asset_hashes[pricing_binding["asset_name"]] = assets[
            pricing_binding["request_asset"]
        ].sha256
    source_asset_hashes[domain_binding["asset_name"]] = domain_file.sha256
    domain, domain_file_sha = load_observation_domain(
        domain_file.path,
        available_asset_sha256=source_asset_hashes,
        expected_unit_id=spec.point.unit_id,
        expected_scenario_id=None,
    )
    if not stage_only_volume and tuple(
        truth.scenario_id for truth in truth_artifacts
    ) != tuple(domain["scenario_ids"]):
        raise ValueError(
            "ground-truth bindings must match observation-domain scenario order"
        )
    if stage_only_volume and any(
        domain[name] is not None
        for name in (
            "graph_labels",
            "node_labels",
            "edge_labels",
            "community_truth",
        )
    ):
        raise ValueError("RQ5 volume observation domain must be label-free")
    if spec.point.rq == "RQ2":
        if len(explanation_label_bindings) != 1:
            raise ValueError("RQ2 must bind one reviewed full-split edge-label artifact")
        labels_artifact, label_scenario, _ = explanation_label_bindings[0]
        if not isinstance(labels_artifact, ExplanationEdgeLabelArtifact):
            raise TypeError("RQ2 edge-label binding is invalid")
        expected_scenario = spec.point.scenario_id or spec.point.unit_id
        if (
            labels_artifact.dataset_family != spec.point.unit_id
            or label_scenario != expected_scenario
            or label_scenario not in domain["scenario_ids"]
        ):
            raise ValueError(
                "RQ2 edge-label batch differs from its dataset-family scenario"
            )
        truth_for_scenario = []
        for truth in truth_artifacts:
            if truth.scenario_id == label_scenario:
                truth_for_scenario.append(truth)
        if len(truth_for_scenario) != 1:
            raise ValueError("RQ2 requires one family ground truth artifact")
        family_truth = truth_for_scenario[0]
        observation_labels = dict(labels_artifact.observation_labels)
        if family_truth.edge_labels is None or dict(family_truth.edge_labels) != observation_labels:
            raise ValueError(
                "RQ2 edge-label artifact differs from family ground truth"
            )
        if family_truth.graph_pair_labels is None or {
            row.pair_id for row in labels_artifact.records
        } != set(family_truth.graph_pair_labels):
            raise ValueError(
                "RQ2 edge-label test pairs differ from family graph-pair truth"
            )
        raw_domain_edges = domain["edge_labels"]
        if not isinstance(raw_domain_edges, tuple):
            raise ValueError("RQ2 observation domain lacks edge labels")
        domain_labels = {
            str(row["edge_id"]): bool(row["label"])
            for row in raw_domain_edges
            if row["scenario_id"] == label_scenario
        }
        if domain_labels != observation_labels:
            raise ValueError(
                "RQ2 edge-label artifact differs from observation-domain truth"
            )
    if stage_only_volume:
        if predictions:
            raise ValueError("RQ5 volume execution cannot load predictions")
    elif set(predictions) != set(domain["scenario_ids"]):
        raise ValueError("typed prediction outputs must cover domain scenarios exactly")

    final = recipe["final"]
    _exact_keys(
        final,
        ("derive_community_from_hunts", "explanations", "hunt_results", "predictions"),
        "recipe final",
    )  # type: ignore[arg-type]
    assert isinstance(final, Mapping)
    for field in ("predictions", "explanations", "hunt_results"):
        values = final[field]
        if not isinstance(values, list) or any(value not in output_definitions for value in values):
            raise ValueError(f"recipe final.{field} refers to undeclared outputs")
        expected_roles = {
            "predictions": frozenset({"prediction"}),
            "explanations": frozenset({"explanation", "explanation_batch"}),
            "hunt_results": frozenset({"hunt_result"}),
        }[field]
        if any(
            output_definitions[value]["role"] not in expected_roles
            for value in values
        ):
            raise ValueError(f"recipe final.{field} output role mismatch")

    required_stages = _metric_required_stages(spec.point.metrics)
    if not set(required_stages).issubset(set(domain["required_stages"])):
        raise ValueError(
            "paper-point metric stages are outside the shared observation domain"
        )
    stages = dict(external_stages)
    native = _native_hunt_stages(
        [(payload, path) for payload, path, _ in hunt_payloads], required_stages
    )
    baseline_native = _native_baseline_stages(
        baseline_payloads, required_stages
    )
    for name, value in baseline_native.items():
        if name in native:
            raise ValueError("hunt and baseline native stage measurements overlap")
        native[name] = value  # type: ignore[index]
    matcher_native = _native_matcher_stages(matcher_payloads, required_stages)
    for name, value in matcher_native.items():
        if name in native:
            raise ValueError("matcher and other native stage measurements overlap")
        native[name] = value  # type: ignore[index]
    for name, value in native.items():
        if name in stages:
            raise ValueError("external and hunt-native stage measurements overlap")
        stages[name] = value
    if set(stages) != set(required_stages):
        raise ValueError("measured execution stages differ from the observation domain")

    usage_recorder = ExecutionTraceRecorder(
        run_id=spec.point.run_id,
        seed=spec.point.seed,
        spec_sha256=spec.spec_sha256,
        unit_id=spec.point.unit_id,
        scenario_ids=tuple(domain["scenario_ids"]),
        domain_sha256=str(domain["domain_sha256"]),
        prediction_sha256={
            scenario: value[0].artifact_sha256 for scenario, value in predictions.items()
        },
        llm_enabled=pricing_binding is not None,
    )
    usage_root = source_root / "typed-usage"
    seen_call_ids = set()
    for hunt_index, (payload, _, _) in enumerate(hunt_payloads):
        raw_sources = payload.get("llm_usage_sources")
        if not isinstance(raw_sources, list):
            raise ValueError("hunt result must expose llm_usage_sources")
        local_usage_records = []
        for source_index, raw_source in enumerate(raw_sources):
            _exact_keys(
                raw_source,
                ("call_id", "file_sha256", "path", "source_kind"),
                "hunt LLM usage source",
            )  # type: ignore[arg-type]
            assert isinstance(raw_source, Mapping)
            local_call_id = _text("usage call_id", raw_source["call_id"])
            call_id = f"hunt-{hunt_index:04d}:{local_call_id}"
            if call_id in seen_call_ids:
                raise ValueError("LLM usage call IDs must be globally unique")
            seen_call_ids.add(call_id)
            source_path = Path(_text("usage source path", raw_source["path"]))
            if (
                not source_path.is_absolute()
                or source_path.is_symlink()
                or not source_path.is_file()
                or _sha256_file(source_path) != raw_source["file_sha256"]
            ):
                raise ValueError("hunt LLM usage source file binding mismatch")
            try:
                source_path.resolve().relative_to(source_root)
            except ValueError as exc:
                raise ValueError("LLM usage source must be below the fixed source root") from exc
            local_usage_records.append(
                UsageTraceRecord(
                    call_id=local_call_id,
                    source_kind=_text(
                        "usage source_kind", raw_source["source_kind"]
                    ),
                    path=source_path.resolve(),
                    file_sha256=_sha256(
                        "usage source file_sha256", raw_source["file_sha256"]
                    ),
                )
            )
            usage_root.mkdir(parents=True, exist_ok=True)
            usage_recorder.record_llm_call_from_source(
                call_id=call_id,
                source_kind=_text("usage source_kind", raw_source["source_kind"]),
                source_payload_path=source_path,
                usage_artifact_path=(
                    usage_root / f"{hunt_index:04d}-{source_index:06d}.json"
                ),
            )
        declared_aggregate = payload.get("llm_usage_trace_aggregate")
        if local_usage_records:
            replayed_aggregate = aggregate_usage_trace_records(
                tuple(local_usage_records),
                expected_provider_seed=spec.point.seed,
            )
            if not isinstance(declared_aggregate, Mapping) or dict(
                replayed_aggregate.to_dict()
            ) != dict(declared_aggregate):
                raise ValueError(
                    "hunt LLM usage aggregate does not replay from its raw sources"
                )
        elif declared_aggregate is not None:
            raise ValueError(
                "hunt cannot declare an LLM usage aggregate without raw sources"
            )
    usage_trace = usage_recorder.build()
    trace = ExecutionTraceArtifact(
        run_id=spec.point.run_id,
        seed=spec.point.seed,
        spec_sha256=spec.spec_sha256,
        unit_id=spec.point.unit_id,
        scenario_ids=tuple(domain["scenario_ids"]),
        domain_sha256=str(domain["domain_sha256"]),
        prediction_sha256={
            scenario: value[0].artifact_sha256 for scenario, value in predictions.items()
        },
        stages=stages,
        llm_calls=usage_trace.llm_calls,
    )
    trace_path = source_root / "execution-trace.json"
    _create_canonical(trace_path, trace.to_dict())

    community = None
    community_path = None
    derive_community = final["derive_community_from_hunts"]
    if not isinstance(derive_community, bool):
        raise ValueError("derive_community_from_hunts must be boolean")
    if domain["community_truth"] is not None:
        if not derive_community:
            raise ValueError("community truth requires derivation from measured hunt results")
        by_scenario = {}
        for payload, path, scenario in hunt_payloads:
            if scenario is None or scenario in by_scenario:
                raise ValueError("hunt outputs require unique scenario bindings")
            communities = payload.get("communities")
            if not isinstance(communities, list) or not communities:
                candidates = tuple()
            else:
                ranked = []
                for row in communities:
                    if not isinstance(row, Mapping):
                        raise ValueError("hunt communities must be objects")
                    community_id = row.get("community_id")
                    probability = row.get("match_probability")
                    node_ids = row.get("node_ids")
                    if (
                        isinstance(community_id, bool)
                        or not isinstance(community_id, int)
                        or community_id < 0
                        or isinstance(probability, bool)
                        or not isinstance(probability, (int, float))
                        or not math.isfinite(float(probability))
                        or not isinstance(node_ids, list)
                        or any(not isinstance(node, str) or not node for node in node_ids)
                    ):
                        raise ValueError("hunt community row is invalid")
                    ranked.append((float(probability), -community_id, tuple(sorted(node_ids))))
                candidates = max(ranked)[2]
            by_scenario[scenario] = (candidates, _sha256_file(path))
        if set(by_scenario) != set(domain["scenario_ids"]):
            raise ValueError("hunt outputs must cover community scenarios exactly")
        community = CommunityPredictionArtifact(
            unit_id=spec.point.unit_id,
            domain_sha256=str(domain["domain_sha256"]),
            scenario_candidates=tuple(
                {
                    "candidate_nodes": list(by_scenario[scenario][0]),
                    "scenario_id": scenario,
                }
                for scenario in sorted(by_scenario)
            ),
            ground_truth_sha256={
                truth.scenario_id: truth.artifact_sha256
                for truth in truth_artifacts
            },
            prediction_sha256={
                scenario: value[0].artifact_sha256 for scenario, value in predictions.items()
            },
            config_sha256=_sha256_json(
                {scenario: by_scenario[scenario][1] for scenario in sorted(by_scenario)}
            ),
        )
        community_path = source_root / "community-prediction.json"
        _create_canonical(community_path, community.to_dict())
    elif derive_community:
        raise ValueError("community derivation is invalid without community truth")

    # A source addition, removal, or byte change during execution invalidates the
    # run before evidence can be emitted.
    verify_repository_source_tree(source_tree, repository_root)
    orchestration_inputs = dict(request_bound_files)
    orchestration_inputs.update(
        {
            f"asset-{index:05d}": value.path
            for index, value in enumerate(assets.values())
        }
    )
    execution_record = _build_execution_record(
        command_runs=command_records,
        environment_sha256=request["environment_sha256"],  # type: ignore[arg-type]
        repository_root=repository_root,
        request_sha256=request_sha256,
        run_id=spec.point.run_id,
        seed=spec.point.seed,
        source_tree=source_tree,
        spec_sha256=spec.spec_sha256,
        orchestration_inputs=orchestration_inputs,
    )
    execution_record_path = source_root / "execution-record.json"
    _create_canonical(execution_record_path, execution_record)

    manifest_path = workspace / "producer-manifests" / f"{spec.point.run_id}.json"
    manifest_parent = manifest_path.parent
    manifest_parent.mkdir(parents=True, exist_ok=True)
    copied_root = manifest_parent / f"{spec.point.run_id}.sources"
    copied_root.mkdir(parents=True, exist_ok=True)
    domain_source = domain_file.path
    domain_copy = copied_root / "domain.json"
    _copy_bound(domain_source, domain_copy, domain_file_sha)
    raw_domain_sources = domain["source_assets"]
    if not isinstance(raw_domain_sources, Mapping):
        raise TypeError("normalized observation domain source_assets is invalid")
    truth_source_names = {
        str(name)
        for name, source in raw_domain_sources.items()
        if isinstance(source, Mapping)
        and source.get("kind")
        in {"ground_truth", "edge_ground_truth", "community_ground_truth"}
    }
    covered_truth_source_names = set()
    truth_manifest_rows = []
    for index, (row, binding, artifact) in enumerate(
        zip(truth_bindings, truth_files, truth_artifacts)
    ):
        source = binding.path
        base_binding = _producer_binding(
            source,
            copied_root / f"ground-truth-{index:03d}.json",
            artifact_sha256=artifact.artifact_sha256,
            manifest_parent=manifest_parent,
        )
        aliases = sorted(
            str(name)
            for name, domain_source in raw_domain_sources.items()
            if isinstance(domain_source, Mapping)
            and domain_source.get("kind")
            in {"ground_truth", "edge_ground_truth", "community_ground_truth"}
            and domain_source.get("file_sha256") == binding.sha256
            and domain_source.get("semantic_sha256") == artifact.artifact_sha256
        )
        if not aliases:
            raise ValueError(
                f"ground truth {artifact.scenario_id!r} is not a runtime domain source"
            )
        for alias in aliases:
            truth_manifest_rows.append(
                {**base_binding, "asset_name": alias}
            )
            covered_truth_source_names.add(alias)
    if covered_truth_source_names != truth_source_names:
        raise ValueError(
            "producer ground-truth bindings must cover every runtime domain alias"
        )
    prediction_manifest_rows = [
        _producer_binding(
            value[1],
            copied_root / f"prediction-{index:03d}.json",
            artifact_sha256=value[0].artifact_sha256,
            manifest_parent=manifest_parent,
        )
        for index, (_, value) in enumerate(sorted(predictions.items()))
    ]
    explanation_manifest_rows = [
        _producer_binding(
            path,
            copied_root / f"explanation-{index:03d}.json",
            artifact_sha256=artifact.artifact_sha256,
            manifest_parent=manifest_parent,
            extra={"scenario_id": _text("explanation scenario_id", scenario)},
        )
        for index, (artifact, path, scenario) in enumerate(explanations)
    ]
    pricing_manifest = None
    pricing_document_manifest = None
    if pricing_binding is not None:
        source = assets[pricing_binding["request_asset"]].path
        artifact = PricingArtifact.from_dict(
            _strict_object_bytes(
                _bound_content(
                    assets[pricing_binding["request_asset"]], "pricing source"
                ),
                "pricing source",
            )
        )
        pricing_manifest = _producer_binding(
            source,
            copied_root / "pricing.json",
            artifact_sha256=artifact.artifact_sha256,
            manifest_parent=manifest_parent,
            extra={"asset_name": pricing_binding["asset_name"]},
        )
        assert pricing_document_request_asset is not None
        pricing_document_source = assets[pricing_document_request_asset].path
        pricing_document_digest = _sha256_file(pricing_document_source)
        pricing_document_destination = copied_root / "pricing-source-document.json"
        _copy_bound(
            pricing_document_source,
            pricing_document_destination,
            pricing_document_digest,
        )
        pricing_document_manifest = {
            "file_sha256": pricing_document_digest,
            "path": pricing_document_destination.relative_to(
                manifest_parent
            ).as_posix(),
        }
    community_manifest = None
    if community is not None and community_path is not None:
        community_manifest = _producer_binding(
            community_path,
            copied_root / "community-prediction.json",
            artifact_sha256=community.artifact_sha256,
            manifest_parent=manifest_parent,
        )
    trace_manifest = _producer_binding(
        trace_path,
        copied_root / "execution-trace.json",
        artifact_sha256=trace.artifact_sha256,
        manifest_parent=manifest_parent,
    )
    execution_record_destination = copied_root / "execution-record.json"
    execution_record_digest = _sha256_file(execution_record_path)
    _copy_bound(
        execution_record_path,
        execution_record_destination,
        execution_record_digest,
    )
    execution_record_manifest = {
        "file_sha256": execution_record_digest,
        "path": execution_record_destination.relative_to(manifest_parent).as_posix(),
    }
    usage_manifest_rows = []
    for index, row in enumerate(
        usage_recorder.usage_source_bindings(relative_to=source_root)
    ):
        usage_source = source_root / row["path"]
        raw_payload = source_root / row["source_payload_path"]
        usage_destination = copied_root / f"usage-{index:03d}.json"
        payload_destination = copied_root / f"usage-payload-{index:03d}.json"
        _copy_bound(usage_source, usage_destination, row["file_sha256"])
        _copy_bound(
            raw_payload, payload_destination, row["source_payload_file_sha256"]
        )
        usage_manifest_rows.append(
            {
                "artifact_sha256": row["artifact_sha256"],
                "file_sha256": row["file_sha256"],
                "path": usage_destination.relative_to(manifest_parent).as_posix(),
                "source_payload_file_sha256": row[
                    "source_payload_file_sha256"
                ],
                "source_payload_path": payload_destination.relative_to(
                    manifest_parent
                ).as_posix(),
            }
        )
    manifest = {
        "community_prediction": community_manifest,
        "domain": {
            "asset_name": domain_binding["asset_name"],
            "domain_sha256": domain["domain_sha256"],
            "file_sha256": domain_file_sha,
            "output_id": domain_binding.get("output"),
            "path": domain_copy.relative_to(manifest_parent).as_posix(),
            "template_file_sha256": assets[
                domain_binding["asset_name"]
            ].sha256,
        },
        "execution_record": execution_record_manifest,
        "execution_llm_required": pricing_binding is not None,
        "execution_required_stages": list(required_stages),
        "execution_trace": trace_manifest,
        "explanations": explanation_manifest_rows,
        "format_version": PRODUCER_MANIFEST_VERSION,
        "ground_truth": truth_manifest_rows,
        "output_kind": "paper_cell",
        "predictions": prediction_manifest_rows,
        "pricing": pricing_manifest,
        "pricing_source_document": pricing_document_manifest,
        "request_sha256": request_sha256,
        "run_id": spec.point.run_id,
        "seed": spec.point.seed,
        "spec_sha256": spec.spec_sha256,
        "unit_id": spec.point.unit_id,
        "usage_sources": usage_manifest_rows,
    }
    manifest["manifest_sha256"] = _sha256_json(manifest)
    _create_canonical(manifest_path, manifest)
    evidence_path = workspace / "evidence" / f"{spec.point.run_id}.json"
    result = write_raw_evidence(manifest_path, evidence_path)
    relative = evidence_path.resolve().relative_to(workspace).as_posix()
    return MappingProxyType(
        {"evidence_path": relative, "evidence_sha256": result["evidence_sha256"]}
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="execute one first-party AttackWeaver paper-suite point"
    )
    parser.add_argument("--recipe-asset", required=True)
    args = parser.parse_args(argv)
    try:
        result = execute_request(_request_from_stdin(), recipe_asset=args.recipe_asset)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(_canonical_bytes(dict(result)).decode("utf-8"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "EXECUTION_RECIPE_VERSION",
    "EXECUTION_RECORD_VERSION",
    "execute_request",
]
