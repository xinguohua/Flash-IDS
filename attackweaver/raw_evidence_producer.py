"""Produce raw evaluation evidence from content-addressed source artifacts.

This module is the only supported bridge from execution artifacts to the raw
``observations`` accepted by the repository-owned metric reducers.  It does
not accept labels, confusion counts, aggregate metrics, prices, stage totals,
or token totals from a caller-supplied manifest.  Labels and prices come from
the bound observation domain; predictions, edge scores, stage measurements,
and per-call usage come from typed, content-addressed artifacts.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
from time import monotonic_ns
from types import MappingProxyType
from typing import Any, Dict, Iterable, Iterator, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import urlsplit

from .environment_snapshot import (
    ENVIRONMENT_SNAPSHOT_ENV_NAMES,
    ENVIRONMENT_SNAPSHOT_FILE_SHA256_ENV,
    ENVIRONMENT_SNAPSHOT_PATH_ENV,
    ENVIRONMENT_SNAPSHOT_SHA256_ENV,
    environment_snapshot_variables,
    load_environment_snapshot_file,
)
from .explainers import ExplanationArtifact
from .json_protocol import parse_strict_json_object
from .observation_domain import load_observation_domain
from .resource_monitor import ResourceMonitor, ResourcePolicy, ResourceSnapshot
from .scenario_evaluation import GroundTruthArtifact, PredictionArtifact
from .usage_tracing import parse_usage_trace_payload


PRODUCER_MANIFEST_VERSION = "attackweaver.raw-evidence-producer-manifest.v3"
COMMUNITY_PREDICTION_VERSION = "attackweaver.community-prediction.v1"
EXECUTION_TRACE_VERSION = "attackweaver.execution-trace.v1"
EXECUTION_RECORD_VERSION = "attackweaver.execution-record.v1"
PRICING_ARTIFACT_VERSION = "attackweaver.pricing-artifact.v2"
LLM_USAGE_SOURCE_VERSION = "attackweaver.llm-usage-source.v1"
PAPER_EVIDENCE_VERSION = "attackweaver.paper-cell-evidence.v4"
EXPERIMENT_EVIDENCE_VERSION = "attackweaver-experiment-evidence-v3"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RESOURCE_FIELDS = (
    "elapsed_seconds",
    "gpu_available",
    "gpu_peak_allocated_bytes",
    "gpu_peak_nvidia_smi_bytes",
    "gpu_peak_reserved_bytes",
    "host_available",
    "host_peak_rss_bytes",
    "notices",
    "nvidia_smi_available",
)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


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


def _nonnegative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _positive_int(name: str, value: object) -> int:
    result = _nonnegative_int(name, value)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_number(name: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0
    ):
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def _ids(name: str, value: object, *, allow_empty: bool = False) -> Tuple[str, ...]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a JSON array")
    result = tuple(_text(f"{name}[{index}]", item) for index, item in enumerate(value))
    if not allow_empty and not result:
        raise ValueError(f"{name} must not be empty")
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must contain unique IDs")
    if result != tuple(sorted(result)):
        raise ValueError(f"{name} must be sorted")
    return result


def _semantic_payload(payload: Mapping[str, Any], digest_field: str) -> Dict[str, Any]:
    content = dict(payload)
    content.pop(digest_field, None)
    return content


def _verify_semantic_hash(
    payload: Mapping[str, Any], digest_field: str, name: str
) -> str:
    declared = _sha256(f"{name}.{digest_field}", payload[digest_field])
    if _canonical_sha256(_semantic_payload(payload, digest_field)) != declared:
        raise ValueError(f"{name} {digest_field} mismatch")
    return declared


def _relative_path(name: str, value: object) -> Path:
    text = _text(name, value)
    path = Path(text)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise ValueError(f"{name} must be a normalized relative path")
    return path


def _regular_file(root: Path, relative: Path, name: str) -> Path:
    root = root.resolve()
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{name} cannot traverse a symbolic link")
    if not current.is_file():
        raise ValueError(f"{name} must be a regular file")
    resolved = current.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{name} escapes the manifest directory") from exc
    return resolved


def _load_file_bytes(
    root: Path,
    relative_path: object,
    expected_file_sha256: object,
    name: str,
    *,
    relocated_sources: Optional[Mapping[str, Path]] = None,
) -> Tuple[Path, bytes]:
    relative = _relative_path(f"{name}.path", relative_path)
    expected = _sha256(f"{name}.file_sha256", expected_file_sha256)
    candidate = root.resolve() / relative
    try:
        path = _regular_file(root, relative, name)
    except ValueError:
        if candidate.exists() or candidate.is_symlink():
            raise
        relocated = None if relocated_sources is None else relocated_sources.get(expected)
        if relocated is None:
            raise
        path, content = _read_absolute_regular_file(relocated, f"relocated {name}")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"relocated {name} file SHA-256 mismatch")
        return path, content
    before = path.stat()
    content = path.read_bytes()
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError(f"{name} changed while it was read")
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{name} file SHA-256 mismatch")
    return path, content


def _strict_object(content: bytes, name: str) -> Mapping[str, object]:
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{name} must be UTF-8 JSON") from exc
    try:
        return parse_strict_json_object(text)
    except ValueError as exc:
        raise ValueError(f"{name} must be duplicate-free JSON") from exc


def _usage_counts_from_payload(
    source_kind: str,
    content: bytes,
    name: str,
    *,
    expected_provider_seed: Optional[int] = None,
) -> Tuple[int, int]:
    try:
        payload = parse_usage_trace_payload(
            source_kind,
            content,
            expected_provider_seed=expected_provider_seed,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}: {exc}") from exc
    return payload.prompt_tokens, payload.completion_tokens


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    if isinstance(value, list):
        return [_thaw(item) for item in value]
    return value


def _canonical_absolute_path(name: str, value: object) -> str:
    text = _text(name, value)
    path = Path(text)
    if not path.is_absolute() or str(path.resolve(strict=False)) != text:
        raise ValueError(f"{name} must be a canonical absolute path")
    return text


@dataclass(frozen=True)
class ExecutionRecordArtifact:
    """A strict, source-bound record of commands that produced a run.

    Every executable/input/output/log named by a command is represented by a
    regular-file source row.  The raw producer reopens and hashes those files;
    this artifact therefore cannot be replaced by an empty or self-asserted
    success object.
    """

    run_id: str
    seed: int
    spec_sha256: str
    output_kind: str
    request_sha256: Optional[str]
    cwd: str
    environment_sha256: Mapping[str, str]
    sources: Tuple[Mapping[str, object], ...]
    commands: Tuple[Mapping[str, object], ...]

    _SOURCE_KINDS = frozenset(
        {"command_source", "input", "output", "stderr", "stdout"}
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _text("run_id", self.run_id))
        object.__setattr__(self, "seed", _nonnegative_int("seed", self.seed))
        object.__setattr__(
            self, "spec_sha256", _sha256("spec_sha256", self.spec_sha256)
        )
        if self.output_kind not in {"experiment", "paper_cell"}:
            raise ValueError("output_kind must be experiment or paper_cell")
        if self.output_kind == "paper_cell":
            request_sha256 = _sha256("request_sha256", self.request_sha256)
        else:
            if self.request_sha256 is not None:
                raise ValueError("experiment execution records require null request_sha256")
            request_sha256 = None
        object.__setattr__(self, "request_sha256", request_sha256)
        object.__setattr__(
            self, "cwd", _canonical_absolute_path("cwd", self.cwd)
        )

        if not isinstance(self.environment_sha256, Mapping):
            raise TypeError("environment_sha256 must be a JSON object")
        environment: Dict[str, str] = {}
        for raw_name, raw_digest in self.environment_sha256.items():
            name = _text("environment variable name", raw_name)
            if name in environment:
                raise ValueError("environment_sha256 contains duplicate names")
            environment[name] = _sha256(
                f"environment_sha256[{name!r}]", raw_digest
            )
        object.__setattr__(
            self,
            "environment_sha256",
            MappingProxyType(dict(sorted(environment.items()))),
        )

        raw_sources = tuple(self.sources)
        if not raw_sources:
            raise ValueError("execution record sources must not be empty")
        sources = []
        by_role: Dict[str, Mapping[str, object]] = {}
        for index, raw in enumerate(raw_sources):
            _exact_keys(
                raw,
                ("file_sha256", "kind", "path", "role"),
                f"execution record sources[{index}]",
            )
            role = _text(f"sources[{index}].role", raw["role"])
            if role in by_role:
                raise ValueError("execution record source roles must be unique")
            kind = _text(f"sources[{index}].kind", raw["kind"])
            if kind not in self._SOURCE_KINDS:
                raise ValueError("execution record source kind is unsupported")
            row = MappingProxyType(
                {
                    "file_sha256": _sha256(
                        f"sources[{index}].file_sha256", raw["file_sha256"]
                    ),
                    "kind": kind,
                    "path": _canonical_absolute_path(
                        f"sources[{index}].path", raw["path"]
                    ),
                    "role": role,
                }
            )
            by_role[role] = row
            sources.append(row)
        expected_source_order = sorted(
            sources,
            key=lambda row: (
                str(row["kind"]),
                str(row["role"]),
                str(row["path"]),
                str(row["file_sha256"]),
            ),
        )
        if sources != expected_source_order:
            raise ValueError("execution record sources must use stable sorted order")
        object.__setattr__(self, "sources", tuple(sources))

        raw_commands = tuple(self.commands)
        if not raw_commands:
            raise ValueError("execution record commands must not be empty")
        commands = []
        command_ids = set()
        referenced_roles = set()
        exclusive_counts: Dict[str, int] = {}

        def roles_for(
            raw: Mapping[str, object],
            field: str,
            expected_kind: str,
            command_index: int,
        ) -> Tuple[str, ...]:
            roles = _ids(
                f"commands[{command_index}].{field}",
                raw[field],
            )
            for role in roles:
                source = by_role.get(role)
                if source is None or source["kind"] != expected_kind:
                    raise ValueError(
                        f"commands[{command_index}].{field} references the wrong source kind"
                    )
                referenced_roles.add(role)
            return roles

        for index, raw in enumerate(raw_commands):
            _exact_keys(
                raw,
                (
                    "argv",
                    "command_id",
                    "command_source_roles",
                    "input_roles",
                    "output_roles",
                    "returncode",
                    "stderr_role",
                    "stdout_role",
                ),
                f"execution record commands[{index}]",
            )
            command_id = _text(f"commands[{index}].command_id", raw["command_id"])
            if command_id in command_ids:
                raise ValueError("execution record command IDs must be unique")
            command_ids.add(command_id)
            argv = raw["argv"]
            if (
                not isinstance(argv, list)
                or not argv
                or any(not isinstance(item, str) or not item for item in argv)
            ):
                raise ValueError("execution record argv must be a non-empty string array")
            executable = _canonical_absolute_path(
                f"commands[{index}].argv[0]", argv[0]
            )
            command_source_roles = roles_for(
                raw, "command_source_roles", "command_source", index
            )
            if executable not in {
                str(by_role[role]["path"]) for role in command_source_roles
            }:
                raise ValueError("execution record argv[0] is not a bound command source")
            input_roles = roles_for(raw, "input_roles", "input", index)
            output_roles = roles_for(raw, "output_roles", "output", index)
            returncode = raw["returncode"]
            if (
                isinstance(returncode, bool)
                or not isinstance(returncode, int)
                or returncode != 0
            ):
                raise ValueError("execution record commands must have integer returncode 0")
            stdout_role = _text(
                f"commands[{index}].stdout_role", raw["stdout_role"]
            )
            stderr_role = _text(
                f"commands[{index}].stderr_role", raw["stderr_role"]
            )
            if stdout_role == stderr_role:
                raise ValueError("execution record stdout/stderr roles must differ")
            for role, kind in ((stdout_role, "stdout"), (stderr_role, "stderr")):
                source = by_role.get(role)
                if source is None or source["kind"] != kind:
                    raise ValueError("execution record log role has the wrong source kind")
                referenced_roles.add(role)
            for role in (*output_roles, stdout_role, stderr_role):
                exclusive_counts[role] = exclusive_counts.get(role, 0) + 1
            commands.append(
                MappingProxyType(
                    {
                        "argv": tuple(argv),
                        "command_id": command_id,
                        "command_source_roles": command_source_roles,
                        "input_roles": input_roles,
                        "output_roles": output_roles,
                        "returncode": 0,
                        "stderr_role": stderr_role,
                        "stdout_role": stdout_role,
                    }
                )
            )
        if referenced_roles != set(by_role):
            raise ValueError("execution record commands must reference every source role")
        if any(count != 1 for count in exclusive_counts.values()):
            raise ValueError("execution record outputs and logs must belong to one command")
        expected_exclusive = {
            role
            for role, source in by_role.items()
            if source["kind"] in {"output", "stderr", "stdout"}
        }
        if set(exclusive_counts) != expected_exclusive:
            raise ValueError("execution record must bind every output and log exactly once")
        object.__setattr__(self, "commands", tuple(commands))

    def _content(self) -> Dict[str, object]:
        return {
            "commands": [
                {
                    **dict(row),
                    "argv": list(row["argv"]),
                    "command_source_roles": list(row["command_source_roles"]),
                    "input_roles": list(row["input_roles"]),
                    "output_roles": list(row["output_roles"]),
                }
                for row in self.commands
            ],
            "cwd": self.cwd,
            "environment_sha256": dict(self.environment_sha256),
            "format_version": EXECUTION_RECORD_VERSION,
            "output_kind": self.output_kind,
            "request_sha256": self.request_sha256,
            "run_id": self.run_id,
            "seed": self.seed,
            "sources": [dict(row) for row in self.sources],
            "spec_sha256": self.spec_sha256,
        }

    @property
    def record_sha256(self) -> str:
        return _canonical_sha256(self._content())

    def to_dict(self) -> Dict[str, object]:
        value = self._content()
        value["record_sha256"] = self.record_sha256
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExecutionRecordArtifact":
        _exact_keys(
            value,
            (
                "commands",
                "cwd",
                "environment_sha256",
                "format_version",
                "output_kind",
                "record_sha256",
                "request_sha256",
                "run_id",
                "seed",
                "sources",
                "spec_sha256",
            ),
            "execution record",
        )
        if value["format_version"] != EXECUTION_RECORD_VERSION:
            raise ValueError("unsupported execution record format_version")
        if not isinstance(value["sources"], list):
            raise TypeError("execution record sources must be a JSON array")
        if not isinstance(value["commands"], list):
            raise TypeError("execution record commands must be a JSON array")
        artifact = cls(
            run_id=value["run_id"],
            seed=value["seed"],
            spec_sha256=value["spec_sha256"],
            output_kind=value["output_kind"],
            request_sha256=value["request_sha256"],
            cwd=value["cwd"],
            environment_sha256=value["environment_sha256"],
            sources=tuple(value["sources"]),
            commands=tuple(value["commands"]),
        )
        if value["record_sha256"] != artifact.record_sha256:
            raise ValueError("execution record record_sha256 mismatch")
        return artifact


@dataclass(frozen=True)
class PricingArtifact:
    """A content-addressed price source; prices are copied only into a domain."""

    provider: str
    model: str
    currency: str
    effective_at: str
    source_url: str
    source_document_sha256: str
    prompt_cost_per_million_usd: float
    completion_cost_per_million_usd: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider", _text("provider", self.provider))
        object.__setattr__(self, "model", _text("model", self.model))
        currency = _text("currency", self.currency)
        if re.fullmatch(r"[A-Z]{3}", currency) is None:
            raise ValueError("currency must be a three-letter uppercase code")
        object.__setattr__(self, "currency", currency)
        effective_at = _text("effective_at", self.effective_at)
        try:
            timestamp = datetime.fromisoformat(effective_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("effective_at must be an ISO-8601 timestamp") from exc
        if timestamp.tzinfo is None:
            raise ValueError("effective_at must include a timezone")
        object.__setattr__(self, "effective_at", effective_at)
        source_url = _text("source_url", self.source_url)
        parsed_url = urlsplit(source_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("source_url must be an absolute HTTP(S) URL")
        object.__setattr__(self, "source_url", source_url)
        object.__setattr__(
            self,
            "source_document_sha256",
            _sha256("source_document_sha256", self.source_document_sha256),
        )
        object.__setattr__(
            self,
            "prompt_cost_per_million_usd",
            _nonnegative_number(
                "prompt_cost_per_million_usd", self.prompt_cost_per_million_usd
            ),
        )
        object.__setattr__(
            self,
            "completion_cost_per_million_usd",
            _nonnegative_number(
                "completion_cost_per_million_usd",
                self.completion_cost_per_million_usd,
            ),
        )

    def _content(self) -> Dict[str, object]:
        return {
            "completion_cost_per_million_usd": self.completion_cost_per_million_usd,
            "currency": self.currency,
            "effective_at": self.effective_at,
            "format_version": PRICING_ARTIFACT_VERSION,
            "model": self.model,
            "prompt_cost_per_million_usd": self.prompt_cost_per_million_usd,
            "provider": self.provider,
            "source_document_sha256": self.source_document_sha256,
            "source_url": self.source_url,
        }

    @property
    def artifact_sha256(self) -> str:
        return _canonical_sha256(self._content())

    def to_dict(self) -> Dict[str, object]:
        value = self._content()
        value["artifact_sha256"] = self.artifact_sha256
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "PricingArtifact":
        _exact_keys(
            value,
            (
                "artifact_sha256",
                "completion_cost_per_million_usd",
                "currency",
                "effective_at",
                "format_version",
                "model",
                "prompt_cost_per_million_usd",
                "provider",
                "source_document_sha256",
                "source_url",
            ),
            "pricing artifact",
        )
        if value["format_version"] != PRICING_ARTIFACT_VERSION:
            raise ValueError("unsupported pricing artifact format_version")
        artifact = cls(
            provider=value["provider"],
            model=value["model"],
            currency=value["currency"],
            effective_at=value["effective_at"],
            source_url=value["source_url"],
            source_document_sha256=value["source_document_sha256"],
            prompt_cost_per_million_usd=value["prompt_cost_per_million_usd"],
            completion_cost_per_million_usd=value[
                "completion_cost_per_million_usd"
            ],
        )
        if value["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("pricing artifact_sha256 mismatch")
        return artifact


@dataclass(frozen=True)
class LLMUsageSourceArtifact:
    """Per-call token usage bound to a raw provider response/tokenizer trace."""

    call_id: str
    source_kind: str
    prompt_tokens: int
    completion_tokens: int
    source_payload_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "call_id", _text("call_id", self.call_id))
        if self.source_kind not in {"provider_response", "tokenizer"}:
            raise ValueError("source_kind must be provider_response or tokenizer")
        object.__setattr__(
            self, "prompt_tokens", _nonnegative_int("prompt_tokens", self.prompt_tokens)
        )
        object.__setattr__(
            self,
            "completion_tokens",
            _nonnegative_int("completion_tokens", self.completion_tokens),
        )
        object.__setattr__(
            self,
            "source_payload_sha256",
            _sha256("source_payload_sha256", self.source_payload_sha256),
        )

    def _content(self) -> Dict[str, object]:
        return {
            "call_id": self.call_id,
            "completion_tokens": self.completion_tokens,
            "format_version": LLM_USAGE_SOURCE_VERSION,
            "prompt_tokens": self.prompt_tokens,
            "source_kind": self.source_kind,
            "source_payload_sha256": self.source_payload_sha256,
        }

    @property
    def artifact_sha256(self) -> str:
        return _canonical_sha256(self._content())

    def to_dict(self) -> Dict[str, object]:
        value = self._content()
        value["artifact_sha256"] = self.artifact_sha256
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LLMUsageSourceArtifact":
        _exact_keys(
            value,
            (
                "artifact_sha256",
                "call_id",
                "completion_tokens",
                "format_version",
                "prompt_tokens",
                "source_kind",
                "source_payload_sha256",
            ),
            "LLM usage source artifact",
        )
        if value["format_version"] != LLM_USAGE_SOURCE_VERSION:
            raise ValueError("unsupported LLM usage source format_version")
        artifact = cls(
            call_id=value["call_id"],
            source_kind=value["source_kind"],
            prompt_tokens=value["prompt_tokens"],
            completion_tokens=value["completion_tokens"],
            source_payload_sha256=value["source_payload_sha256"],
        )
        if value["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("LLM usage source artifact_sha256 mismatch")
        return artifact


@dataclass(frozen=True)
class CommunityPredictionArtifact:
    """Complete community candidates for a domain, bound to run predictions."""

    unit_id: str
    domain_sha256: str
    scenario_candidates: Tuple[Mapping[str, object], ...]
    ground_truth_sha256: Mapping[str, str]
    prediction_sha256: Mapping[str, str]
    config_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "unit_id", _text("unit_id", self.unit_id))
        object.__setattr__(
            self, "domain_sha256", _sha256("domain_sha256", self.domain_sha256)
        )
        object.__setattr__(
            self, "config_sha256", _sha256("config_sha256", self.config_sha256)
        )
        rows = []
        seen = set()
        for index, raw in enumerate(self.scenario_candidates):
            _exact_keys(
                raw,
                ("candidate_nodes", "scenario_id"),
                f"scenario_candidates[{index}]",
            )
            scenario_id = _text(
                f"scenario_candidates[{index}].scenario_id", raw["scenario_id"]
            )
            if scenario_id in seen:
                raise ValueError("scenario_candidates scenario IDs must be unique")
            seen.add(scenario_id)
            candidates = _ids(
                f"scenario_candidates[{index}].candidate_nodes",
                raw["candidate_nodes"],
                allow_empty=True,
            )
            rows.append(
                MappingProxyType(
                    {"candidate_nodes": candidates, "scenario_id": scenario_id}
                )
            )
        if not rows:
            raise ValueError("scenario_candidates must not be empty")
        rows.sort(key=lambda row: str(row["scenario_id"]))
        object.__setattr__(self, "scenario_candidates", tuple(rows))
        expected = set(seen)
        for field in ("ground_truth_sha256", "prediction_sha256"):
            raw_mapping = getattr(self, field)
            if not isinstance(raw_mapping, Mapping) or set(raw_mapping) != expected:
                raise ValueError(f"{field} must cover every candidate scenario exactly")
            normalized = {
                _text(f"{field} scenario", scenario): _sha256(
                    f"{field}[{scenario!r}]", digest
                )
                for scenario, digest in raw_mapping.items()
            }
            object.__setattr__(
                self, field, MappingProxyType(dict(sorted(normalized.items())))
            )

    def _content(self) -> Dict[str, object]:
        return {
            "config_sha256": self.config_sha256,
            "domain_sha256": self.domain_sha256,
            "format_version": COMMUNITY_PREDICTION_VERSION,
            "ground_truth_sha256": dict(self.ground_truth_sha256),
            "prediction_sha256": dict(self.prediction_sha256),
            "scenario_candidates": [
                {
                    "candidate_nodes": list(row["candidate_nodes"]),
                    "scenario_id": row["scenario_id"],
                }
                for row in self.scenario_candidates
            ],
            "unit_id": self.unit_id,
        }

    @property
    def artifact_sha256(self) -> str:
        return _canonical_sha256(self._content())

    def to_dict(self) -> Dict[str, object]:
        value = self._content()
        value["artifact_sha256"] = self.artifact_sha256
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CommunityPredictionArtifact":
        _exact_keys(
            value,
            (
                "artifact_sha256",
                "config_sha256",
                "domain_sha256",
                "format_version",
                "ground_truth_sha256",
                "prediction_sha256",
                "scenario_candidates",
                "unit_id",
            ),
            "community prediction artifact",
        )
        if value["format_version"] != COMMUNITY_PREDICTION_VERSION:
            raise ValueError("unsupported community prediction format_version")
        if not isinstance(value["scenario_candidates"], list):
            raise TypeError("scenario_candidates must be a JSON array")
        artifact = cls(
            unit_id=value["unit_id"],
            domain_sha256=value["domain_sha256"],
            scenario_candidates=tuple(value["scenario_candidates"]),
            ground_truth_sha256=value["ground_truth_sha256"],
            prediction_sha256=value["prediction_sha256"],
            config_sha256=value["config_sha256"],
        )
        if value["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("community prediction artifact_sha256 mismatch")
        return artifact


@dataclass(frozen=True)
class ExecutionTraceArtifact:
    """Independent stage/resource and per-call usage trace for one run."""

    run_id: str
    seed: int
    spec_sha256: str
    unit_id: str
    scenario_ids: Tuple[str, ...]
    domain_sha256: str
    prediction_sha256: Mapping[str, str]
    stages: Mapping[str, Mapping[str, object]]
    llm_calls: Optional[Tuple[Mapping[str, object], ...]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _text("run_id", self.run_id))
        object.__setattr__(self, "seed", _nonnegative_int("seed", self.seed))
        object.__setattr__(
            self, "spec_sha256", _sha256("spec_sha256", self.spec_sha256)
        )
        object.__setattr__(self, "unit_id", _text("unit_id", self.unit_id))
        scenarios = tuple(self.scenario_ids)
        if not scenarios or len(scenarios) != len(set(scenarios)):
            raise ValueError("scenario_ids must contain unique IDs")
        scenarios = tuple(sorted(_text("scenario_id", item) for item in scenarios))
        object.__setattr__(self, "scenario_ids", scenarios)
        object.__setattr__(
            self, "domain_sha256", _sha256("domain_sha256", self.domain_sha256)
        )
        if not isinstance(self.prediction_sha256, Mapping) or set(
            self.prediction_sha256
        ) not in (set(), set(scenarios)):
            raise ValueError(
                "prediction_sha256 must be empty or cover every scenario exactly"
            )
        predictions = {
            scenario: _sha256(
                f"prediction_sha256[{scenario!r}]", digest
            )
            for scenario, digest in sorted(self.prediction_sha256.items())
        }
        object.__setattr__(
            self, "prediction_sha256", MappingProxyType(predictions)
        )
        if not isinstance(self.stages, Mapping):
            raise TypeError("stages must be a JSON object")
        normalized_stages: Dict[str, Mapping[str, object]] = {}
        for raw_name, raw_stage in self.stages.items():
            stage = _text("stage name", raw_name)
            _exact_keys(
                raw_stage,
                ("ended_monotonic_ns", "resource_snapshot", "started_monotonic_ns"),
                f"stage {stage!r}",
            )
            started = _nonnegative_int(
                f"stage {stage!r}.started_monotonic_ns",
                raw_stage["started_monotonic_ns"],
            )
            ended = _positive_int(
                f"stage {stage!r}.ended_monotonic_ns",
                raw_stage["ended_monotonic_ns"],
            )
            if ended <= started:
                raise ValueError(f"stage {stage!r} must end after it starts")
            raw_snapshot = raw_stage["resource_snapshot"]
            _exact_keys(raw_snapshot, _RESOURCE_FIELDS, f"stage {stage!r} snapshot")
            notices = raw_snapshot["notices"]
            if not isinstance(notices, list) or any(
                not isinstance(item, str) for item in notices
            ):
                raise ValueError(f"stage {stage!r} notices must be a text array")
            for flag in (
                "gpu_available",
                "host_available",
                "nvidia_smi_available",
            ):
                if not isinstance(raw_snapshot[flag], bool):
                    raise ValueError(f"stage {stage!r} {flag} must be boolean")
            elapsed = _nonnegative_number(
                f"stage {stage!r}.resource_snapshot.elapsed_seconds",
                raw_snapshot["elapsed_seconds"],
            )
            snapshot = ResourceSnapshot(
                elapsed_seconds=elapsed,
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
            measured = (ended - started) / 1_000_000_000.0
            tolerance = max(0.005, 1e-3 * max(measured, snapshot.elapsed_seconds))
            if abs(measured - snapshot.elapsed_seconds) > tolerance:
                raise ValueError(
                    f"stage {stage!r} monotonic interval differs from resource elapsed"
                )
            normalized_stages[stage] = MappingProxyType(
                {
                    "ended_monotonic_ns": ended,
                    "resource_snapshot": MappingProxyType(
                        {
                            **snapshot.to_dict(),
                            "notices": tuple(snapshot.notices),
                        }
                    ),
                    "started_monotonic_ns": started,
                }
            )
        object.__setattr__(
            self, "stages", MappingProxyType(dict(sorted(normalized_stages.items())))
        )
        if self.llm_calls is None:
            return
        rows = []
        seen = set()
        for index, raw in enumerate(self.llm_calls):
            _exact_keys(
                raw,
                (
                    "call_id",
                    "completion_tokens",
                    "prompt_tokens",
                    "usage_source_sha256",
                ),
                f"llm_calls[{index}]",
            )
            call_id = _text(f"llm_calls[{index}].call_id", raw["call_id"])
            if call_id in seen:
                raise ValueError("llm call IDs must be unique")
            seen.add(call_id)
            rows.append(
                MappingProxyType(
                    {
                        "call_id": call_id,
                        "completion_tokens": _nonnegative_int(
                            f"llm_calls[{index}].completion_tokens",
                            raw["completion_tokens"],
                        ),
                        "prompt_tokens": _nonnegative_int(
                            f"llm_calls[{index}].prompt_tokens",
                            raw["prompt_tokens"],
                        ),
                        "usage_source_sha256": _sha256(
                            f"llm_calls[{index}].usage_source_sha256",
                            raw["usage_source_sha256"],
                        ),
                    }
                )
            )
        object.__setattr__(self, "llm_calls", tuple(rows))

    def _content(self) -> Dict[str, object]:
        return {
            "domain_sha256": self.domain_sha256,
            "format_version": EXECUTION_TRACE_VERSION,
            "llm_calls": None
            if self.llm_calls is None
            else [dict(row) for row in self.llm_calls],
            "prediction_sha256": dict(self.prediction_sha256),
            "run_id": self.run_id,
            "scenario_ids": list(self.scenario_ids),
            "seed": self.seed,
            "spec_sha256": self.spec_sha256,
            "stages": {
                name: {
                    "ended_monotonic_ns": row["ended_monotonic_ns"],
                    "resource_snapshot": {
                        **dict(row["resource_snapshot"]),
                        "notices": list(row["resource_snapshot"]["notices"]),
                    },
                    "started_monotonic_ns": row["started_monotonic_ns"],
                }
                for name, row in self.stages.items()
            },
            "unit_id": self.unit_id,
        }

    @property
    def artifact_sha256(self) -> str:
        return _canonical_sha256(self._content())

    def to_dict(self) -> Dict[str, object]:
        value = self._content()
        value["artifact_sha256"] = self.artifact_sha256
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ExecutionTraceArtifact":
        _exact_keys(
            value,
            (
                "artifact_sha256",
                "domain_sha256",
                "format_version",
                "llm_calls",
                "prediction_sha256",
                "run_id",
                "scenario_ids",
                "seed",
                "spec_sha256",
                "stages",
                "unit_id",
            ),
            "execution trace artifact",
        )
        if value["format_version"] != EXECUTION_TRACE_VERSION:
            raise ValueError("unsupported execution trace format_version")
        llm = value["llm_calls"]
        if llm is not None and not isinstance(llm, list):
            raise TypeError("llm_calls must be an array or null")
        scenarios = _ids("scenario_ids", value["scenario_ids"])
        artifact = cls(
            run_id=value["run_id"],
            seed=value["seed"],
            spec_sha256=value["spec_sha256"],
            unit_id=value["unit_id"],
            scenario_ids=scenarios,
            domain_sha256=value["domain_sha256"],
            prediction_sha256=value["prediction_sha256"],
            stages=value["stages"],
            llm_calls=None if llm is None else tuple(llm),
        )
        if value["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("execution trace artifact_sha256 mismatch")
        return artifact


def _read_absolute_regular_file(path: Union[str, Path], name: str) -> Tuple[Path, bytes]:
    source = Path(path).expanduser()
    if not source.is_absolute():
        source = source.resolve()
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"{name} must be a regular file, not a symbolic link")
    resolved = source.resolve()
    before = resolved.stat()
    content = resolved.read_bytes()
    after = resolved.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError(f"{name} changed while it was read")
    return resolved, content


def _verify_absolute_regular_file(
    path: Union[str, Path], expected_sha256: str, name: str
) -> Path:
    """Verify arbitrary-size lineage input without retaining its bytes."""

    source = Path(path).expanduser()
    if not source.is_absolute():
        source = source.resolve()
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"{name} must be a regular file, not a symbolic link")
    resolved = source.resolve()
    before = resolved.stat()
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    after = resolved.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError(f"{name} changed while it was read")
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"{name} file SHA-256 mismatch")
    return resolved


def _relocation_map(
    value: Optional[Mapping[str, Union[str, Path]]]
) -> Mapping[str, Path]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, Mapping):
        raise TypeError("relocated_sources must map SHA-256 digests to paths")
    normalized: Dict[str, Path] = {}
    for raw_digest, raw_path in value.items():
        digest = _sha256("relocated source digest", raw_digest)
        if digest in normalized:
            raise ValueError("relocated_sources contains a duplicate digest")
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = path.resolve()
        normalized[digest] = path
    return MappingProxyType(dict(sorted(normalized.items())))


def _read_expected_absolute_or_relocated(
    recorded_path: Path,
    expected_sha256: str,
    relocated_sources: Mapping[str, Path],
    name: str,
) -> Tuple[Path, bytes]:
    if recorded_path.exists() or recorded_path.is_symlink():
        path, content = _read_absolute_regular_file(recorded_path, name)
        if hashlib.sha256(content).hexdigest() != expected_sha256:
            raise ValueError(f"{name} file SHA-256 mismatch")
        return path, content
    relocated = relocated_sources.get(expected_sha256)
    if relocated is None:
        raise ValueError(f"{name} is unavailable and has no digest relocation")
    path, content = _read_absolute_regular_file(relocated, f"relocated {name}")
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"relocated {name} file SHA-256 mismatch")
    return path, content


def _verify_expected_absolute_or_relocated(
    recorded_path: Path,
    expected_sha256: str,
    relocated_sources: Mapping[str, Path],
    name: str,
) -> Path:
    """Verify a recorded lineage source by streaming, with digest relocation."""

    if recorded_path.exists() or recorded_path.is_symlink():
        return _verify_absolute_regular_file(recorded_path, expected_sha256, name)
    relocated = relocated_sources.get(expected_sha256)
    if relocated is None:
        raise ValueError(f"{name} is unavailable and has no digest relocation")
    return _verify_absolute_regular_file(
        relocated, expected_sha256, f"relocated {name}"
    )


def _environment_snapshot_source(
    value: Optional[Mapping[str, object]],
) -> Optional[Mapping[str, object]]:
    """Resolve the runtime snapshot from reserved variables or verifier input."""

    if value is None:
        present = {
            name: os.environ.get(name) for name in ENVIRONMENT_SNAPSHOT_ENV_NAMES
        }
        if all(item is None for item in present.values()):
            return None
        if any(item is None for item in present.values()):
            raise ValueError(
                "paper-cell environment snapshot variables are incomplete"
            )
        actual_path = Path(str(present[ENVIRONMENT_SNAPSHOT_PATH_ENV]))
        recorded_path = actual_path
        expected_file_sha256 = _sha256(
            ENVIRONMENT_SNAPSHOT_FILE_SHA256_ENV,
            present[ENVIRONMENT_SNAPSHOT_FILE_SHA256_ENV],
        )
        expected_snapshot_sha256 = _sha256(
            ENVIRONMENT_SNAPSHOT_SHA256_ENV,
            present[ENVIRONMENT_SNAPSHOT_SHA256_ENV],
        )
        verify_current = True
    else:
        _exact_keys(
            value,
            (
                "actual_path",
                "file_sha256",
                "recorded_path",
                "snapshot_sha256",
            ),
            "environment snapshot verifier binding",
        )
        actual_path = Path(
            _canonical_absolute_path(
                "environment snapshot actual_path", value["actual_path"]
            )
        )
        recorded_path = Path(
            _canonical_absolute_path(
                "environment snapshot recorded_path", value["recorded_path"]
            )
        )
        expected_file_sha256 = _sha256(
            "environment snapshot file_sha256", value["file_sha256"]
        )
        expected_snapshot_sha256 = _sha256(
            "environment snapshot snapshot_sha256", value["snapshot_sha256"]
        )
        verify_current = False
    try:
        snapshot, resolved, file_sha256 = load_environment_snapshot_file(
            actual_path,
            expected_file_sha256=expected_file_sha256,
            expected_snapshot_sha256=expected_snapshot_sha256,
            verify_current=verify_current,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid paper-cell environment snapshot: {error}") from error
    return MappingProxyType(
        {
            "actual_path": str(resolved),
            "file_sha256": file_sha256,
            "recorded_path": str(recorded_path.resolve(strict=False)),
            "snapshot": snapshot,
            "snapshot_sha256": snapshot.snapshot_sha256,
        }
    )


def _verify_execution_environment_snapshot(
    execution_record: ExecutionRecordArtifact,
    source: Mapping[str, object],
) -> None:
    expected = environment_snapshot_variables(
        Path(str(source["recorded_path"])),
        source["snapshot"],  # type: ignore[arg-type]
        str(source["file_sha256"]),
    )
    for name, value in expected.items():
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        if execution_record.environment_sha256.get(name) != digest:
            raise ValueError(
                "execution record is not bound to its environment snapshot"
            )


def _create_canonical_file(path: Union[str, Path], payload: Mapping[str, object]) -> str:
    target = Path(path).expanduser()
    if not target.is_absolute():
        target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    content = _canonical_bytes(payload) + b"\n"
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            target.unlink()
        except OSError:
            pass
        raise
    return hashlib.sha256(content).hexdigest()


class ExecutionTraceRecorder:
    """Build an execution trace from live ResourceMonitor and usage sources.

    ``stage`` records a monotonic interval around the same execution measured
    by :class:`ResourceMonitor`.  ``record_llm_call_from_source`` derives token
    counts from the raw provider response or tokenizer ID trace, creates a
    typed per-call usage artifact, and retains both paths for the producer
    manifest.  No aggregate metric, caller-supplied token total, or price is
    accepted by this recorder.
    """

    def __init__(
        self,
        *,
        run_id: str,
        seed: int,
        spec_sha256: str,
        unit_id: str,
        scenario_ids: Sequence[str],
        domain_sha256: str,
        prediction_sha256: Mapping[str, str],
        llm_enabled: bool,
        resource_policy: Optional[ResourcePolicy] = None,
    ) -> None:
        self.run_id = _text("run_id", run_id)
        self.seed = _nonnegative_int("seed", seed)
        self.spec_sha256 = _sha256("spec_sha256", spec_sha256)
        self.unit_id = _text("unit_id", unit_id)
        normalized_scenarios = tuple(sorted(_text("scenario_id", row) for row in scenario_ids))
        if not normalized_scenarios or len(set(normalized_scenarios)) != len(
            normalized_scenarios
        ):
            raise ValueError("scenario_ids must contain unique IDs")
        self.scenario_ids = normalized_scenarios
        self.domain_sha256 = _sha256("domain_sha256", domain_sha256)
        if not isinstance(prediction_sha256, Mapping) or set(
            prediction_sha256
        ) not in (set(), set(normalized_scenarios)):
            raise ValueError(
                "prediction_sha256 must be empty or cover scenarios exactly"
            )
        self.prediction_sha256 = MappingProxyType(
            {
                scenario: _sha256(f"prediction_sha256[{scenario!r}]", digest)
                for scenario, digest in sorted(prediction_sha256.items())
            }
        )
        if not isinstance(llm_enabled, bool):
            raise TypeError("llm_enabled must be boolean")
        self.llm_enabled = llm_enabled
        self.resource_policy = resource_policy or ResourcePolicy()
        self._stages: Dict[str, Mapping[str, object]] = {}
        self._active_stage: Optional[str] = None
        self._llm_calls: Dict[str, Mapping[str, object]] = {}
        self._usage_bindings: Dict[str, Mapping[str, object]] = {}
        self._source_payload_hashes = set()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        stage_name = _text("stage name", name)
        if self._active_stage is not None:
            raise RuntimeError("execution trace stages cannot be nested")
        if stage_name in self._stages:
            raise ValueError(f"stage {stage_name!r} has already been recorded")
        monitor = ResourceMonitor(self.resource_policy)
        self._active_stage = stage_name
        started = monotonic_ns()
        try:
            with monitor:
                yield
        except BaseException:
            raise
        else:
            ended = monotonic_ns()
            snapshot = monitor.snapshot
            self._stages[stage_name] = MappingProxyType(
                {
                    "ended_monotonic_ns": ended,
                    "resource_snapshot": MappingProxyType(snapshot.to_dict()),
                    "started_monotonic_ns": started,
                }
            )
        finally:
            self._active_stage = None

    def record_llm_call_from_source(
        self,
        *,
        call_id: str,
        source_kind: str,
        source_payload_path: Union[str, Path],
        usage_artifact_path: Union[str, Path],
    ) -> LLMUsageSourceArtifact:
        if not self.llm_enabled:
            raise ValueError("cannot record an LLM call for a non-LLM trace")
        normalized_call_id = _text("call_id", call_id)
        if normalized_call_id in self._llm_calls:
            raise ValueError(f"LLM call {normalized_call_id!r} is already recorded")
        source_path, source_content = _read_absolute_regular_file(
            source_payload_path, "LLM usage source payload"
        )
        source_hash = hashlib.sha256(source_content).hexdigest()
        if source_hash in self._source_payload_hashes:
            raise ValueError("each LLM call requires a distinct raw usage source")
        prompt_tokens, completion_tokens = _usage_counts_from_payload(
            source_kind,
            source_content,
            "LLM usage source payload",
            expected_provider_seed=self.seed,
        )
        artifact = LLMUsageSourceArtifact(
            call_id=normalized_call_id,
            source_kind=source_kind,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            source_payload_sha256=source_hash,
        )
        usage_path = Path(usage_artifact_path).expanduser()
        if not usage_path.is_absolute():
            usage_path = usage_path.resolve()
        usage_file_hash = _create_canonical_file(usage_path, artifact.to_dict())
        if usage_file_hash in self._usage_bindings:
            raise ValueError("LLM usage artifact files must be unique")
        self._llm_calls[normalized_call_id] = MappingProxyType(
            {
                "call_id": normalized_call_id,
                "completion_tokens": artifact.completion_tokens,
                "prompt_tokens": artifact.prompt_tokens,
                "usage_source_sha256": usage_file_hash,
            }
        )
        self._usage_bindings[usage_file_hash] = MappingProxyType(
            {
                "artifact_path": usage_path.resolve(),
                "artifact_sha256": artifact.artifact_sha256,
                "source_payload_file_sha256": source_hash,
                "source_payload_path": source_path,
            }
        )
        self._source_payload_hashes.add(source_hash)
        return artifact

    def build(self) -> ExecutionTraceArtifact:
        if self._active_stage is not None:
            raise RuntimeError("cannot build an execution trace during a stage")
        calls: Optional[Tuple[Mapping[str, object], ...]]
        if self.llm_enabled:
            calls = tuple(self._llm_calls[name] for name in sorted(self._llm_calls))
        else:
            calls = None
        return ExecutionTraceArtifact(
            run_id=self.run_id,
            seed=self.seed,
            spec_sha256=self.spec_sha256,
            unit_id=self.unit_id,
            scenario_ids=self.scenario_ids,
            domain_sha256=self.domain_sha256,
            prediction_sha256=self.prediction_sha256,
            stages=self._stages,
            llm_calls=calls,
        )

    def write_trace(
        self,
        path: Union[str, Path],
        *,
        relative_to: Optional[Union[str, Path]] = None,
    ) -> Mapping[str, str]:
        artifact = self.build()
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = target.resolve()
        reported_path = str(target)
        if relative_to is not None:
            root = Path(relative_to).expanduser().resolve()
            try:
                reported_path = target.relative_to(root).as_posix()
            except ValueError as exc:
                raise ValueError("trace path must be below relative_to") from exc
        file_hash = _create_canonical_file(target, artifact.to_dict())
        return MappingProxyType(
            {
                "artifact_sha256": artifact.artifact_sha256,
                "file_sha256": file_hash,
                "path": reported_path,
            }
        )

    def usage_source_bindings(
        self, *, relative_to: Union[str, Path]
    ) -> Tuple[Mapping[str, str], ...]:
        root = Path(relative_to).expanduser().resolve()
        rows = []
        for file_hash, raw in sorted(self._usage_bindings.items()):
            artifact_path, artifact_content = _read_absolute_regular_file(
                raw["artifact_path"], "LLM usage artifact"
            )
            source_path, source_content = _read_absolute_regular_file(
                raw["source_payload_path"], "LLM usage source payload"
            )
            if hashlib.sha256(artifact_content).hexdigest() != file_hash:
                raise ValueError("LLM usage artifact changed after recording")
            if hashlib.sha256(source_content).hexdigest() != raw[
                "source_payload_file_sha256"
            ]:
                raise ValueError("LLM usage source payload changed after recording")
            try:
                artifact_relative = artifact_path.relative_to(root).as_posix()
                source_relative = source_path.relative_to(root).as_posix()
            except ValueError as exc:
                raise ValueError("LLM usage files must be below relative_to") from exc
            rows.append(
                {
                    "artifact_sha256": str(raw["artifact_sha256"]),
                    "file_sha256": file_hash,
                    "path": artifact_relative,
                    "source_payload_file_sha256": str(
                        raw["source_payload_file_sha256"]
                    ),
                    "source_payload_path": source_relative,
                }
            )
        return tuple(rows)


@dataclass(frozen=True)
class _BoundArtifact:
    path: Path
    file_sha256: str
    artifact_sha256: str
    value: object
    asset_name: Optional[str] = None
    scenario_id: Optional[str] = None


@dataclass(frozen=True)
class _BoundUsageSource:
    file_sha256: str
    value: LLMUsageSourceArtifact
    path: Path
    source_payload_file_sha256: str
    source_payload_path: Path


def _artifact_binding(
    root: Path,
    raw: Mapping[str, Any],
    *,
    name: str,
    parser: Any,
    extra_fields: Sequence[str] = (),
    relocated_sources: Optional[Mapping[str, Path]] = None,
) -> _BoundArtifact:
    _exact_keys(
        raw,
        ("artifact_sha256", "file_sha256", "path", *extra_fields),
        name,
    )
    path, content = _load_file_bytes(
        root,
        raw["path"],
        raw["file_sha256"],
        name,
        relocated_sources=relocated_sources,
    )
    parsed = parser(_strict_object(content, name))
    declared = _sha256(f"{name}.artifact_sha256", raw["artifact_sha256"])
    if getattr(parsed, "artifact_sha256", None) != declared:
        raise ValueError(f"{name} semantic SHA-256 mismatch")
    return _BoundArtifact(
        path=path,
        file_sha256=_sha256(f"{name}.file_sha256", raw["file_sha256"]),
        artifact_sha256=declared,
        value=parsed,
        asset_name=_text(f"{name}.asset_name", raw["asset_name"])
        if "asset_name" in extra_fields
        else None,
        scenario_id=_text(f"{name}.scenario_id", raw["scenario_id"])
        if "scenario_id" in extra_fields
        else None,
    )


def _array(name: str, value: object) -> Sequence[Mapping[str, Any]]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a JSON array")
    return value


def _usage_source_bindings(
    root: Path,
    values: object,
    *,
    relocated_sources: Optional[Mapping[str, Path]] = None,
    expected_provider_seed: Optional[int] = None,
) -> Tuple[_BoundUsageSource, ...]:
    rows = []
    seen_file_hashes = set()
    seen_payload_hashes = set()
    seen_calls = set()
    for index, raw in enumerate(_array("usage_sources", values)):
        name = f"usage_sources[{index}]"
        _exact_keys(
            raw,
            (
                "artifact_sha256",
                "file_sha256",
                "path",
                "source_payload_file_sha256",
                "source_payload_path",
            ),
            name,
        )
        usage_path, content = _load_file_bytes(
            root,
            raw["path"],
            raw["file_sha256"],
            name,
            relocated_sources=relocated_sources,
        )
        artifact = LLMUsageSourceArtifact.from_dict(_strict_object(content, name))
        artifact_sha = _sha256(f"{name}.artifact_sha256", raw["artifact_sha256"])
        if artifact.artifact_sha256 != artifact_sha:
            raise ValueError(f"{name} semantic SHA-256 mismatch")
        file_hash = _sha256(f"{name}.file_sha256", raw["file_sha256"])
        if file_hash in seen_file_hashes:
            raise ValueError("usage source artifact file hashes must be unique")
        if artifact.call_id in seen_calls:
            raise ValueError("usage source call IDs must be unique")
        seen_file_hashes.add(file_hash)
        seen_calls.add(artifact.call_id)
        payload_path, payload_content = _load_file_bytes(
            root,
            raw["source_payload_path"],
            raw["source_payload_file_sha256"],
            f"{name}.source_payload",
            relocated_sources=relocated_sources,
        )
        payload_hash = hashlib.sha256(payload_content).hexdigest()
        if payload_hash in seen_payload_hashes:
            raise ValueError("each LLM call must bind a distinct raw usage source")
        seen_payload_hashes.add(payload_hash)
        if payload_hash != artifact.source_payload_sha256:
            raise ValueError(f"{name} raw source payload differs from its artifact")
        prompt_tokens, completion_tokens = _usage_counts_from_payload(
            artifact.source_kind,
            payload_content,
            f"{name}.source_payload",
            expected_provider_seed=expected_provider_seed,
        )
        if (
            prompt_tokens != artifact.prompt_tokens
            or completion_tokens != artifact.completion_tokens
        ):
            raise ValueError(f"{name} token counts differ from its raw source payload")
        rows.append(
            _BoundUsageSource(
                file_sha256=file_hash,
                value=artifact,
                path=usage_path,
                source_payload_file_sha256=payload_hash,
                source_payload_path=payload_path,
            )
        )
    return tuple(rows)


def _validate_usage_source_coverage(
    trace: ExecutionTraceArtifact, bindings: Sequence[_BoundUsageSource]
) -> None:
    calls = () if trace.llm_calls is None else trace.llm_calls
    by_file_hash = {binding.file_sha256: binding.value for binding in bindings}
    referenced = {str(row["usage_source_sha256"]) for row in calls}
    if referenced != set(by_file_hash):
        raise ValueError(
            "usage_sources must cover traced LLM calls exactly; "
            f"missing={sorted(referenced - set(by_file_hash))}, "
            f"extra={sorted(set(by_file_hash) - referenced)}"
        )
    for row in calls:
        source = by_file_hash[str(row["usage_source_sha256"])]
        if (
            source.call_id != row["call_id"]
            or source.prompt_tokens != row["prompt_tokens"]
            or source.completion_tokens != row["completion_tokens"]
        ):
            raise ValueError("traced LLM call differs from its bound usage source")


def _domain_rows_by_source(
    rows: object, source_name: str, scenario_id: str, id_field: str
) -> Optional[Dict[str, bool]]:
    if rows is None:
        return None
    selected = [
        row
        for row in rows
        if row["source_asset_name"] == source_name
        and row["scenario_id"] == scenario_id
    ]
    if not selected:
        return None
    return {
        str(row[id_field]): bool(row["label"])
        for row in selected
    }


def _validate_ground_truth_sources(
    domain: Mapping[str, object], bindings: Sequence[_BoundArtifact]
) -> Mapping[str, GroundTruthArtifact]:
    sources = domain["source_assets"]
    if not isinstance(sources, Mapping):
        raise TypeError("normalized domain source_assets is invalid")
    by_asset: Dict[str, GroundTruthArtifact] = {}
    for binding in bindings:
        assert isinstance(binding.value, GroundTruthArtifact)
        assert binding.asset_name is not None
        if binding.asset_name in by_asset:
            raise ValueError("ground-truth asset names must be unique")
        source = sources.get(binding.asset_name)
        if source is None or source["kind"] not in {
            "ground_truth",
            "edge_ground_truth",
            "community_ground_truth",
        }:
            raise ValueError("ground-truth binding is not a domain truth source")
        if source["file_sha256"] != binding.file_sha256:
            raise ValueError("ground-truth file hash differs from the domain")
        if source["semantic_sha256"] != binding.artifact_sha256:
            raise ValueError("ground-truth semantic hash differs from the domain")
        ground_truth = binding.value
        if ground_truth.scenario_id not in domain["scenario_ids"]:
            raise ValueError("ground-truth scenario is outside the domain")

        graph = _domain_rows_by_source(
            domain["graph_labels"],
            binding.asset_name,
            ground_truth.scenario_id,
            "example_id",
        )
        expected_graph = (
            None
            if ground_truth.graph_pair_labels is None
            else dict(ground_truth.graph_pair_labels)
        )
        if graph is not None and graph != expected_graph:
            raise ValueError("domain graph IDs/labels differ from ground truth")

        nodes = _domain_rows_by_source(
            domain["node_labels"],
            binding.asset_name,
            ground_truth.scenario_id,
            "node_id",
        )
        expected_nodes = {
            node_id: node_id in set(ground_truth.attack_node_ids)
            for node_id in ground_truth.all_node_ids
        }
        if nodes is not None and nodes != expected_nodes:
            raise ValueError("domain node IDs/labels differ from ground truth")

        edges = _domain_rows_by_source(
            domain["edge_labels"],
            binding.asset_name,
            ground_truth.scenario_id,
            "edge_id",
        )
        expected_edges = (
            None if ground_truth.edge_labels is None else dict(ground_truth.edge_labels)
        )
        if edges is not None and edges != expected_edges:
            raise ValueError("domain edge IDs/labels differ from ground truth")

        community = domain["community_truth"]
        if community is not None:
            rows = [
                row
                for row in community
                if row["source_asset_name"] == binding.asset_name
                and row["scenario_id"] == ground_truth.scenario_id
            ]
            if rows and (
                len(rows) != 1
                or tuple(rows[0]["truth_nodes"]) != ground_truth.attack_node_ids
            ):
                raise ValueError("domain community truth differs from ground truth")
        by_asset[binding.asset_name] = ground_truth

    required_truth_assets = {
        row["source_asset_name"]
        for key in ("graph_labels", "node_labels", "edge_labels", "community_truth")
        for row in (domain[key] or ())
    }
    if set(by_asset) != required_truth_assets:
        raise ValueError("ground-truth bindings must cover domain truth sources exactly")
    return MappingProxyType(by_asset)


def _ground_truth_by_scenario(
    values: Mapping[str, GroundTruthArtifact]
) -> Mapping[str, GroundTruthArtifact]:
    result: Dict[str, GroundTruthArtifact] = {}
    for value in values.values():
        if value.scenario_id in result and result[value.scenario_id] != value:
            raise ValueError("multiple distinct ground truths bind one scenario")
        result[value.scenario_id] = value
    return MappingProxyType(result)


def _validate_predictions(
    domain: Mapping[str, object],
    ground_truth: Mapping[str, GroundTruthArtifact],
    bindings: Sequence[_BoundArtifact],
) -> Mapping[str, PredictionArtifact]:
    labeled_domain = any(
        domain[name] is not None
        for name in (
            "graph_labels",
            "node_labels",
            "edge_labels",
            "community_truth",
        )
    )
    if not labeled_domain:
        if ground_truth or bindings:
            raise ValueError(
                "label-free stage domains cannot bind ground truth or predictions"
            )
        return MappingProxyType({})
    result: Dict[str, PredictionArtifact] = {}
    for binding in bindings:
        prediction = binding.value
        assert isinstance(prediction, PredictionArtifact)
        if prediction.scenario_id in result:
            raise ValueError("prediction artifacts must be unique by scenario")
        truth = ground_truth.get(prediction.scenario_id)
        if truth is None:
            raise ValueError("prediction scenario is outside the ground-truth domain")
        if prediction.dataset_id != truth.dataset_id:
            raise ValueError("prediction dataset differs from ground truth")
        if prediction.ground_truth_sha256 != truth.artifact_sha256:
            raise ValueError("prediction binds a different ground truth")
        if prediction.dataset_sha256 != truth.dataset_sha256:
            raise ValueError("prediction dataset hash differs from ground truth")
        if dict(prediction.source_sha256) != dict(truth.source_sha256):
            raise ValueError("prediction source hashes differ from ground truth")
        graph_ids = {
            str(row["example_id"])
            for row in (domain["graph_labels"] or ())
            if row["scenario_id"] == prediction.scenario_id
        }
        node_ids = {
            str(row["node_id"])
            for row in (domain["node_labels"] or ())
            if row["scenario_id"] == prediction.scenario_id
        }
        edge_ids = {
            str(row["edge_id"])
            for row in (domain["edge_labels"] or ())
            if row["scenario_id"] == prediction.scenario_id
        }
        for label, selected, universe in (
            ("matched pair", prediction.matched_pair_ids, graph_ids),
            ("reconstructed node", prediction.reconstructed_node_ids, node_ids),
            ("reconstructed event", prediction.reconstructed_event_ids, edge_ids),
        ):
            extra = set(selected) - universe
            if extra:
                raise ValueError(f"prediction has out-of-domain {label} IDs: {sorted(extra)}")
        result[prediction.scenario_id] = prediction
    if set(result) != set(domain["scenario_ids"]):
        raise ValueError("prediction artifacts must cover domain scenarios exactly")
    return MappingProxyType(result)


def _validate_pricing(
    binding: Optional[_BoundArtifact], *, llm_required: bool
) -> None:
    if not llm_required:
        if binding is not None:
            raise ValueError("a non-LLM execution cannot bind a pricing artifact")
        return
    if binding is None or not isinstance(binding.value, PricingArtifact):
        raise ValueError("an LLM execution requires a typed pricing artifact")
    pricing = binding.value
    if pricing.currency != "USD":
        raise ValueError("paper execution pricing must use USD")


def _observations(
    domain: Mapping[str, object],
    predictions: Mapping[str, PredictionArtifact],
    explanations: Sequence[_BoundArtifact],
    community: Optional[CommunityPredictionArtifact],
    trace: ExecutionTraceArtifact,
    ground_truth: Mapping[str, GroundTruthArtifact],
    *,
    required_stages: Sequence[str],
    llm_required: bool,
) -> Mapping[str, object]:
    graph = None
    if domain["graph_labels"] is not None:
        graph = [
            {
                "example_id": row["example_id"],
                "label": row["label"],
                "predicted": row["example_id"]
                in predictions[str(row["scenario_id"])].matched_pair_ids,
            }
            for row in domain["graph_labels"]
        ]
    nodes = None
    if domain["node_labels"] is not None:
        nodes = [
            {
                "label": row["label"],
                "node_id": row["node_id"],
                "predicted": row["node_id"]
                in predictions[str(row["scenario_id"])].reconstructed_node_ids,
            }
            for row in domain["node_labels"]
        ]

    edge_domain = domain["edge_labels"]
    edge_observations = None
    if edge_domain is not None:
        scores: Dict[str, float] = {}
        scenario_by_edge = {
            str(row["edge_id"]): str(row["scenario_id"]) for row in edge_domain
        }
        for binding in explanations:
            artifact = binding.value
            assert isinstance(artifact, ExplanationArtifact)
            assert binding.scenario_id is not None
            truth = ground_truth.get(binding.scenario_id)
            if truth is None:
                raise ValueError("explanation scenario is outside the domain")
            if artifact.provenance_input_sha256 not in truth.source_sha256.values():
                raise ValueError("explanation provenance input is not a bound source")
            if artifact.query_input_sha256 not in truth.source_sha256.values():
                raise ValueError("explanation query input is not a bound source")
            scenario_examples = {
                str(row["example_id"])
                for row in (domain["graph_labels"] or ())
                if row["scenario_id"] == binding.scenario_id
            }
            if scenario_examples and artifact.pair_id not in scenario_examples:
                raise ValueError("explanation pair is outside its bound scenario")
            for edge_id, score in zip(artifact.edge_ids, artifact.edge_scores):
                if edge_id in scores:
                    raise ValueError("explanation artifacts contain duplicate edge IDs")
                if scenario_by_edge.get(edge_id) != binding.scenario_id:
                    raise ValueError("explanation edge is outside its bound scenario")
                scores[edge_id] = score
        expected_edges = set(scenario_by_edge)
        if set(scores) != expected_edges:
            raise ValueError(
                "explanation artifacts must cover the edge domain exactly; "
                f"missing={sorted(expected_edges - set(scores))}, "
                f"extra={sorted(set(scores) - expected_edges)}"
            )
        edge_observations = [
            {
                "edge_id": row["edge_id"],
                "label": int(bool(row["label"])),
                "score": scores[str(row["edge_id"])],
            }
            for row in edge_domain
        ]
    elif explanations:
        raise ValueError("explanations require a declared edge domain")

    community_pairs = None
    if domain["community_truth"] is not None:
        if community is None:
            raise ValueError("community domain requires a community prediction artifact")
        candidates = {
            str(row["scenario_id"]): tuple(row["candidate_nodes"])
            for row in community.scenario_candidates
        }
        expected_scenarios = {
            str(row["scenario_id"]) for row in domain["community_truth"]
        }
        if set(candidates) != expected_scenarios:
            raise ValueError("community prediction must cover domain scenarios exactly")
        community_pairs = []
        for row in domain["community_truth"]:
            scenario_id = str(row["scenario_id"])
            outside = set(candidates[scenario_id]) - set(
                ground_truth[scenario_id].all_node_ids
            )
            if outside:
                raise ValueError(
                    f"community prediction has out-of-domain nodes: {sorted(outside)}"
                )
            community_pairs.append(
                {
                    "candidate_nodes": list(candidates[scenario_id]),
                    "scenario_id": scenario_id,
                    "truth_nodes": list(row["truth_nodes"]),
                }
            )
    elif community is not None:
        raise ValueError("community prediction requires community truth in the domain")

    required_stage_set = set(required_stages)
    if set(trace.stages) != required_stage_set:
        raise ValueError("execution trace stages differ from the point metric contract")
    if llm_required and not trace.llm_calls:
        raise ValueError("LLM domain requires at least one traced LLM call")
    if not llm_required and trace.llm_calls is not None:
        raise ValueError("non-LLM domain requires null traced LLM calls")
    stage_resources = {
        name: dict(row["resource_snapshot"]) for name, row in trace.stages.items()
    }
    return MappingProxyType(
        {
            "community_pairs": community_pairs,
            "edge_observations": edge_observations,
            "graph_observations": graph,
            "llm_calls": None
            if trace.llm_calls is None
            else [dict(row) for row in trace.llm_calls],
            "node_observations": nodes,
            "stage_resources": stage_resources,
            "stage_seconds": {
                name: row["resource_snapshot"]["elapsed_seconds"]
                for name, row in trace.stages.items()
            },
        }
    )


def produce_raw_evidence_from_manifest(
    manifest_path: Union[str, Path],
    *,
    relocated_sources: Optional[Mapping[str, Union[str, Path]]] = None,
    _provenance_manifest_path: Optional[Path] = None,
    _environment_snapshot_binding: Optional[Mapping[str, object]] = None,
) -> Mapping[str, object]:
    """Load, cross-check, and reduce one canonical producer manifest."""

    relocations = _relocation_map(relocated_sources)
    manifest_file = Path(manifest_path).expanduser()
    if not manifest_file.is_absolute():
        manifest_file = manifest_file.resolve()
    if manifest_file.is_symlink() or not manifest_file.is_file():
        raise ValueError("producer manifest must be a regular file")
    before = manifest_file.stat()
    raw_manifest = manifest_file.read_bytes()
    after = manifest_file.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("producer manifest changed while it was read")
    manifest = _strict_object(raw_manifest, "producer manifest")
    if raw_manifest != _canonical_bytes(manifest) + b"\n":
        raise ValueError("producer manifest must use canonical JSON plus newline")
    manifest_file = manifest_file.resolve()
    manifest_file_sha256 = hashlib.sha256(raw_manifest).hexdigest()
    _exact_keys(
        manifest,
        (
            "community_prediction",
            "domain",
            "execution_record",
            "execution_llm_required",
            "execution_required_stages",
            "execution_trace",
            "explanations",
            "format_version",
            "ground_truth",
            "manifest_sha256",
            "output_kind",
            "predictions",
            "pricing",
            "pricing_source_document",
            "request_sha256",
            "run_id",
            "seed",
            "spec_sha256",
            "unit_id",
            "usage_sources",
        ),
        "producer manifest",
    )
    if manifest["format_version"] != PRODUCER_MANIFEST_VERSION:
        raise ValueError("unsupported producer manifest format_version")
    manifest_semantic_sha256 = _verify_semantic_hash(
        manifest, "manifest_sha256", "producer manifest"
    )
    root = manifest_file.parent.resolve()
    provenance_manifest_path = (
        manifest_file
        if _provenance_manifest_path is None
        else Path(_provenance_manifest_path).expanduser()
    )
    if not provenance_manifest_path.is_absolute():
        raise ValueError("provenance manifest path must be absolute")
    provenance_manifest_path = provenance_manifest_path.resolve(strict=False)
    provenance_root = provenance_manifest_path.parent
    run_id = _text("manifest.run_id", manifest["run_id"])
    seed = _nonnegative_int("manifest.seed", manifest["seed"])
    spec_sha256 = _sha256("manifest.spec_sha256", manifest["spec_sha256"])
    unit_id = _text("manifest.unit_id", manifest["unit_id"])
    raw_required_stages = manifest["execution_required_stages"]
    if not isinstance(raw_required_stages, list):
        raise TypeError("manifest.execution_required_stages must be an array")
    execution_required_stages = tuple(
        _text(f"manifest.execution_required_stages[{index}]", value)
        for index, value in enumerate(raw_required_stages)
    )
    if (
        tuple(sorted(execution_required_stages)) != execution_required_stages
        or len(set(execution_required_stages)) != len(execution_required_stages)
    ):
        raise ValueError(
            "manifest.execution_required_stages must be sorted and unique"
        )
    execution_llm_required = manifest["execution_llm_required"]
    if not isinstance(execution_llm_required, bool):
        raise TypeError("manifest.execution_llm_required must be boolean")
    output_kind = manifest["output_kind"]
    if output_kind not in {"experiment", "paper_cell"}:
        raise ValueError("output_kind must be experiment or paper_cell")
    request_sha256 = manifest["request_sha256"]
    if output_kind == "paper_cell":
        request_sha256 = _sha256("manifest.request_sha256", request_sha256)
    elif request_sha256 is not None:
        raise ValueError("experiment output must use null request_sha256")
    snapshot_source = (
        _environment_snapshot_source(_environment_snapshot_binding)
        if output_kind == "paper_cell"
        else None
    )

    raw_domain = manifest["domain"]
    _exact_keys(
        raw_domain,
        (
            "asset_name",
            "domain_sha256",
            "file_sha256",
            "output_id",
            "path",
            "template_file_sha256",
        ),
        "domain binding",
    )
    domain_asset_name = _text("domain.asset_name", raw_domain["asset_name"])
    domain_template_file_sha256 = _sha256(
        "domain.template_file_sha256", raw_domain["template_file_sha256"]
    )
    domain_output_id = raw_domain["output_id"]
    if domain_output_id is not None:
        domain_output_id = _text("domain.output_id", domain_output_id)
        if output_kind != "paper_cell":
            raise ValueError("runtime observation domains are paper-cell outputs only")
    elif domain_template_file_sha256 != _sha256(
        "domain.file_sha256", raw_domain["file_sha256"]
    ):
        raise ValueError(
            "static observation-domain template must equal the evaluated file"
        )
    domain_path, _ = _load_file_bytes(
        root,
        raw_domain["path"],
        raw_domain["file_sha256"],
        "domain",
        relocated_sources=relocations,
    )

    raw_execution_record = manifest["execution_record"]
    _exact_keys(
        raw_execution_record,
        ("file_sha256", "path"),
        "execution_record binding",
    )
    _, execution_record_content = _load_file_bytes(
        root,
        raw_execution_record["path"],
        raw_execution_record["file_sha256"],
        "execution_record",
        relocated_sources=relocations,
    )
    execution_record = ExecutionRecordArtifact.from_dict(
        _strict_object(execution_record_content, "execution_record")
    )
    if (
        execution_record.run_id != run_id
        or execution_record.seed != seed
        or execution_record.spec_sha256 != spec_sha256
        or execution_record.output_kind != output_kind
        or execution_record.request_sha256 != request_sha256
    ):
        raise ValueError("execution record run/spec/request binding mismatch")
    if snapshot_source is not None:
        _verify_execution_environment_snapshot(execution_record, snapshot_source)
    for source in execution_record.sources:
        _verify_expected_absolute_or_relocated(
            Path(str(source["path"])),
            str(source["file_sha256"]),
            relocations,
            f"execution record source {source['role']!r}",
        )

    truth_bindings = [
        _artifact_binding(
            root,
            raw,
            name=f"ground_truth[{index}]",
            parser=GroundTruthArtifact.from_dict,
            extra_fields=("asset_name",),
            relocated_sources=relocations,
        )
        for index, raw in enumerate(_array("ground_truth", manifest["ground_truth"]))
    ]
    pricing_binding = None
    if manifest["pricing"] is not None:
        pricing_binding = _artifact_binding(
            root,
            manifest["pricing"],
            name="pricing",
            parser=PricingArtifact.from_dict,
            extra_fields=("asset_name",),
            relocated_sources=relocations,
        )
    raw_pricing_document = manifest["pricing_source_document"]
    pricing_document_sha256 = None
    if pricing_binding is None:
        if raw_pricing_document is not None:
            raise ValueError(
                "a non-LLM manifest cannot bind a pricing source document"
            )
    else:
        if raw_pricing_document is None:
            raise ValueError("pricing requires a bound source document")
        _exact_keys(
            raw_pricing_document,
            ("file_sha256", "path"),
            "pricing_source_document binding",
        )
        _, pricing_document_content = _load_file_bytes(
            root,
            raw_pricing_document["path"],
            raw_pricing_document["file_sha256"],
            "pricing_source_document",
            relocated_sources=relocations,
        )
        pricing_document_sha256 = hashlib.sha256(pricing_document_content).hexdigest()
        pricing_artifact = pricing_binding.value
        assert isinstance(pricing_artifact, PricingArtifact)
        if pricing_artifact.source_document_sha256 != pricing_document_sha256:
            raise ValueError(
                "pricing artifact source_document_sha256 differs from its file"
            )
    usage_bindings = _usage_source_bindings(
        root,
        manifest["usage_sources"],
        relocated_sources=relocations,
        expected_provider_seed=seed,
    )
    available_assets = {
        binding.asset_name: binding.file_sha256
        for binding in truth_bindings
        if binding.asset_name is not None
    }
    if pricing_binding is not None:
        assert pricing_binding.asset_name is not None
        if pricing_binding.asset_name in available_assets:
            raise ValueError("source asset names must be unique")
        available_assets[pricing_binding.asset_name] = pricing_binding.file_sha256
    if domain_asset_name in available_assets:
        raise ValueError("domain asset name must differ from every source asset name")
    available_assets[domain_asset_name] = _sha256(
        "domain.file_sha256", raw_domain["file_sha256"]
    )
    domain, domain_file_sha256 = load_observation_domain(
        domain_path,
        available_asset_sha256=available_assets,
        expected_unit_id=unit_id,
        expected_scenario_id=None,
    )
    if domain_file_sha256 != raw_domain["file_sha256"]:
        raise ValueError("domain changed while it was being validated")
    if domain["domain_sha256"] != _sha256(
        "domain.domain_sha256", raw_domain["domain_sha256"]
    ):
        raise ValueError("domain semantic SHA-256 mismatch")

    truth_by_asset = _validate_ground_truth_sources(domain, truth_bindings)
    truth_by_scenario = _ground_truth_by_scenario(truth_by_asset)
    prediction_bindings = [
        _artifact_binding(
            root,
            raw,
            name=f"predictions[{index}]",
            parser=PredictionArtifact.from_dict,
            relocated_sources=relocations,
        )
        for index, raw in enumerate(_array("predictions", manifest["predictions"]))
    ]
    predictions = _validate_predictions(
        domain, truth_by_scenario, prediction_bindings
    )
    _validate_pricing(pricing_binding, llm_required=execution_llm_required)

    explanation_bindings = [
        _artifact_binding(
            root,
            raw,
            name=f"explanations[{index}]",
            parser=ExplanationArtifact.from_dict,
            extra_fields=("scenario_id",),
            relocated_sources=relocations,
        )
        for index, raw in enumerate(_array("explanations", manifest["explanations"]))
    ]
    community = None
    community_binding = None
    if manifest["community_prediction"] is not None:
        community_binding = _artifact_binding(
            root,
            manifest["community_prediction"],
            name="community_prediction",
            parser=CommunityPredictionArtifact.from_dict,
            relocated_sources=relocations,
        )
        community = community_binding.value
        assert isinstance(community, CommunityPredictionArtifact)
        if community.unit_id != unit_id or community.domain_sha256 != domain["domain_sha256"]:
            raise ValueError("community prediction run/domain binding mismatch")
        expected_truth = {
            scenario: truth.artifact_sha256
            for scenario, truth in truth_by_scenario.items()
        }
        expected_predictions = {
            scenario: prediction.artifact_sha256
            for scenario, prediction in predictions.items()
        }
        if dict(community.ground_truth_sha256) != expected_truth:
            raise ValueError("community prediction ground-truth binding mismatch")
        if dict(community.prediction_sha256) != expected_predictions:
            raise ValueError("community prediction run-prediction binding mismatch")

    trace_binding = _artifact_binding(
        root,
        manifest["execution_trace"],
        name="execution_trace",
        parser=ExecutionTraceArtifact.from_dict,
        relocated_sources=relocations,
    )
    trace = trace_binding.value
    assert isinstance(trace, ExecutionTraceArtifact)
    expected_prediction_hashes = {
        scenario: prediction.artifact_sha256
        for scenario, prediction in predictions.items()
    }
    if (
        trace.run_id != run_id
        or trace.seed != seed
        or trace.spec_sha256 != spec_sha256
        or trace.unit_id != unit_id
        or trace.scenario_ids != tuple(sorted(domain["scenario_ids"]))
        or trace.domain_sha256 != domain["domain_sha256"]
        or dict(trace.prediction_sha256) != expected_prediction_hashes
    ):
        raise ValueError("execution trace run/domain/prediction binding mismatch")
    _validate_usage_source_coverage(trace, usage_bindings)

    observations = _observations(
        domain,
        predictions,
        explanation_bindings,
        community,
        trace,
        truth_by_scenario,
        required_stages=execution_required_stages,
        llm_required=execution_llm_required,
    )

    source_rows = []

    def add_source(role: str, raw_path: object, file_sha256: str) -> None:
        normalized_role = _text("producer provenance source role", role)
        relative = _relative_path(
            f"producer provenance source {normalized_role!r}.path", raw_path
        )
        historical_path = (provenance_root / relative).resolve(strict=False)
        source_rows.append(
            {
                "file_sha256": _sha256(
                    f"producer provenance source {normalized_role!r}.file_sha256",
                    file_sha256,
                ),
                "path": str(historical_path),
                "role": normalized_role,
            }
        )

    add_source("domain", raw_domain["path"], domain_file_sha256)
    if snapshot_source is not None:
        source_rows.append(
            {
                "file_sha256": str(snapshot_source["file_sha256"]),
                "path": str(snapshot_source["recorded_path"]),
                "role": "environment_snapshot",
            }
        )
    add_source(
        "execution_record",
        raw_execution_record["path"],
        hashlib.sha256(execution_record_content).hexdigest(),
    )
    for source in execution_record.sources:
        source_rows.append(
            {
                "file_sha256": str(source["file_sha256"]),
                "path": str(source["path"]),
                "role": f"execution_record_source:{source['role']}",
            }
        )
    for raw, binding in zip(manifest["ground_truth"], truth_bindings):
        add_source(
            f"ground_truth:{binding.asset_name}",
            raw["path"],
            binding.file_sha256,
        )
    for raw, binding in zip(manifest["predictions"], prediction_bindings):
        prediction = binding.value
        assert isinstance(prediction, PredictionArtifact)
        add_source(
            f"prediction:{prediction.scenario_id}", raw["path"], binding.file_sha256
        )
    for raw, binding in zip(manifest["explanations"], explanation_bindings):
        add_source(
            f"explanation:{binding.scenario_id}:{binding.artifact_sha256}",
            raw["path"],
            binding.file_sha256,
        )
    if community_binding is not None:
        add_source(
            "community_prediction",
            manifest["community_prediction"]["path"],
            community_binding.file_sha256,
        )
    add_source(
        "execution_trace",
        manifest["execution_trace"]["path"],
        trace_binding.file_sha256,
    )
    if pricing_binding is not None:
        add_source(
            f"pricing:{pricing_binding.asset_name}",
            manifest["pricing"]["path"],
            pricing_binding.file_sha256,
        )
        assert raw_pricing_document is not None
        assert pricing_document_sha256 is not None
        add_source(
            "pricing_source_document",
            raw_pricing_document["path"],
            pricing_document_sha256,
        )
    for raw, binding in zip(manifest["usage_sources"], usage_bindings):
        add_source(
            f"llm_usage:{binding.value.call_id}",
            raw["path"],
            binding.file_sha256,
        )
        add_source(
            f"llm_usage_payload:{binding.value.call_id}",
            raw["source_payload_path"],
            binding.source_payload_file_sha256,
        )
    source_rows.sort(key=lambda row: (row["role"], row["path"], row["file_sha256"]))
    roles = [row["role"] for row in source_rows]
    if len(roles) != len(set(roles)) or len(source_rows) != len(
        {
            (row["role"], row["path"], row["file_sha256"])
            for row in source_rows
        }
    ):
        raise ValueError("producer provenance source rows must be unique")
    producer_provenance = {
        "manifest_file_sha256": manifest_file_sha256,
        "manifest_path": str(provenance_manifest_path),
        "manifest_sha256": manifest_semantic_sha256,
        "sources": source_rows,
    }
    envelope: Dict[str, object] = {
        "domain_asset_name": domain_asset_name,
        "domain_file_sha256": domain_file_sha256,
        "domain_output_id": domain_output_id,
        "domain_template_file_sha256": domain_template_file_sha256,
        "evaluation_domain": _thaw(domain),
        "format_version": PAPER_EVIDENCE_VERSION
        if output_kind == "paper_cell"
        else EXPERIMENT_EVIDENCE_VERSION,
        "observations": _thaw(observations),
        "producer_provenance": producer_provenance,
        "run_id": run_id,
        "seed": seed,
        "spec_sha256": spec_sha256,
    }
    if output_kind == "paper_cell":
        envelope["request_sha256"] = request_sha256
    return MappingProxyType(envelope)


def _validated_producer_provenance(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError("producer_provenance must be a JSON object")
    _exact_keys(
        value,
        ("manifest_file_sha256", "manifest_path", "manifest_sha256", "sources"),
        "producer_provenance",
    )
    manifest_path_text = _text(
        "producer_provenance.manifest_path", value["manifest_path"]
    )
    manifest_path = Path(manifest_path_text)
    if (
        not manifest_path.is_absolute()
        or str(manifest_path.resolve(strict=False)) != manifest_path_text
    ):
        raise ValueError("producer_provenance.manifest_path must be canonical absolute")
    manifest_file_sha256 = _sha256(
        "producer_provenance.manifest_file_sha256",
        value["manifest_file_sha256"],
    )
    manifest_sha256 = _sha256(
        "producer_provenance.manifest_sha256", value["manifest_sha256"]
    )
    raw_sources = value["sources"]
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("producer_provenance.sources must be a non-empty array")
    sources = []
    roles = set()
    triples = set()
    for index, raw in enumerate(raw_sources):
        _exact_keys(
            raw,
            ("file_sha256", "path", "role"),
            f"producer_provenance.sources[{index}]",
        )
        role = _text(f"producer_provenance.sources[{index}].role", raw["role"])
        path_text = _text(
            f"producer_provenance.sources[{index}].path", raw["path"]
        )
        path = Path(path_text)
        if not path.is_absolute() or str(path.resolve(strict=False)) != path_text:
            raise ValueError("producer provenance source paths must be canonical absolute")
        digest = _sha256(
            f"producer_provenance.sources[{index}].file_sha256",
            raw["file_sha256"],
        )
        triple = (role, path_text, digest)
        if role in roles or triple in triples:
            raise ValueError("producer provenance source rows must be unique")
        roles.add(role)
        triples.add(triple)
        sources.append({"file_sha256": digest, "path": path_text, "role": role})
    if sources != sorted(
        sources, key=lambda row: (row["role"], row["path"], row["file_sha256"])
    ):
        raise ValueError("producer provenance sources must use stable sorted order")
    return MappingProxyType(
        {
            "manifest_file_sha256": manifest_file_sha256,
            "manifest_path": manifest_path_text,
            "manifest_sha256": manifest_sha256,
            "sources": tuple(MappingProxyType(row) for row in sources),
        }
    )


def verify_producer_provenance(
    evidence: Mapping[str, Any],
    *,
    relocated_sources: Optional[Mapping[str, Union[str, Path]]] = None,
) -> Mapping[str, object]:
    """Rebuild an evidence envelope and verify its complete producer lineage.

    Original absolute paths are preferred.  When an original file is absent,
    ``relocated_sources`` may map its recorded file digest to a replacement
    path (for example inside a portable evidence bundle).  A present but
    hash-mismatched original is never bypassed through relocation.
    """

    if not isinstance(evidence, Mapping):
        raise TypeError("evidence must be a JSON object")
    provenance = _validated_producer_provenance(evidence.get("producer_provenance"))
    relocations = _relocation_map(relocated_sources)
    recorded_manifest = Path(str(provenance["manifest_path"]))
    actual_manifest, _ = _read_expected_absolute_or_relocated(
        recorded_manifest,
        str(provenance["manifest_file_sha256"]),
        relocations,
        "producer manifest",
    )
    snapshot_rows = [
        row
        for row in provenance["sources"]
        if row["role"] == "environment_snapshot"
    ]
    snapshot_binding = None
    if snapshot_rows:
        if len(snapshot_rows) != 1:  # pragma: no cover - roles are already unique
            raise ValueError("producer provenance has multiple environment snapshots")
        snapshot_row = snapshot_rows[0]
        recorded_snapshot = Path(str(snapshot_row["path"]))
        actual_snapshot, _ = _read_expected_absolute_or_relocated(
            recorded_snapshot,
            str(snapshot_row["file_sha256"]),
            relocations,
            "producer environment snapshot",
        )
        try:
            snapshot, _, _ = load_environment_snapshot_file(
                actual_snapshot,
                expected_file_sha256=str(snapshot_row["file_sha256"]),
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            raise ValueError(
                f"invalid producer environment snapshot: {error}"
            ) from error
        snapshot_binding = {
            "actual_path": str(actual_snapshot),
            "file_sha256": str(snapshot_row["file_sha256"]),
            "recorded_path": str(recorded_snapshot),
            "snapshot_sha256": snapshot.snapshot_sha256,
        }
    rebuilt = produce_raw_evidence_from_manifest(
        actual_manifest,
        relocated_sources=relocations,
        _provenance_manifest_path=recorded_manifest,
        _environment_snapshot_binding=snapshot_binding,
    )
    try:
        supplied_bytes = _canonical_bytes(_thaw(evidence))
        rebuilt_bytes = _canonical_bytes(_thaw(rebuilt))
    except (TypeError, ValueError) as exc:
        raise ValueError("evidence must contain canonical strict-JSON values") from exc
    if supplied_bytes != rebuilt_bytes:
        raise ValueError("evidence differs from its rebuilt producer envelope")
    return provenance


def write_raw_evidence(
    manifest_path: Union[str, Path], output_path: Union[str, Path]
) -> Mapping[str, object]:
    """Produce evidence and create its canonical JSON file without overwriting."""

    evidence = produce_raw_evidence_from_manifest(manifest_path)
    target = Path(output_path).expanduser()
    if not target.is_absolute():
        target = target.resolve()
    file_hash = _create_canonical_file(target, _thaw(evidence))
    return MappingProxyType(
        {
            "evidence_path": str(target),
            "evidence_sha256": file_hash,
        }
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Produce raw AttackWeaver evidence from bound typed artifacts."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args(argv)
    result = write_raw_evidence(arguments.manifest, arguments.output)
    print(_canonical_bytes(dict(result)).decode("utf-8"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "COMMUNITY_PREDICTION_VERSION",
    "CommunityPredictionArtifact",
    "EXECUTION_RECORD_VERSION",
    "ExecutionRecordArtifact",
    "EXECUTION_TRACE_VERSION",
    "ExecutionTraceArtifact",
    "ExecutionTraceRecorder",
    "LLM_USAGE_SOURCE_VERSION",
    "LLMUsageSourceArtifact",
    "PRICING_ARTIFACT_VERSION",
    "PRODUCER_MANIFEST_VERSION",
    "PricingArtifact",
    "produce_raw_evidence_from_manifest",
    "verify_producer_provenance",
    "write_raw_evidence",
]
