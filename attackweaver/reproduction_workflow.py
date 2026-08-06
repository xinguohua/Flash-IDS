"""Fail-closed, hash-bound orchestration for full paper reproduction.

The workflow runner executes an explicitly versioned ordered DAG.  Every node
uses an argument vector with ``shell=False``; every external input is pinned by
SHA-256 or inherited from a verified upstream output.  Atomic state updates,
an exclusive lock, and output revalidation make completed nodes resumable
without silently accepting changed artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple


WORKFLOW_SPEC_VERSION = "attackweaver.reproduction-workflow.v1"
WORKFLOW_STATE_VERSION = "attackweaver.reproduction-workflow-state.v1"
WORKFLOW_PLAN_VERSION = "attackweaver.reproduction-workflow-plan.v1"
WORKFLOW_BINDING_VERSION = "attackweaver.reproduction-workflow-binding.v1"
DIRECTORY_DIGEST_VERSION = "attackweaver.directory-tree.v1"
WORKFLOW_STAGES = (
    "acquire",
    "ingest",
    "graph",
    "query-review-gate",
    "corpus-v2",
    "train",
    "suite",
    "aggregate",
    "export",
)

_STAGE_INDEX = {name: index for index, name in enumerate(WORKFLOW_STAGES)}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_PLACEHOLDER = re.compile(r"\{([a-z_][a-z0-9_]*)\}")
_ALLOWED_PLACEHOLDERS = frozenset(
    {"python", "repository_root", "workspace_root", "state_dir", "step_id"}
)
_SHELL_EXECUTABLES = frozenset(
    {
        "bash",
        "cmd",
        "cmd.exe",
        "dash",
        "fish",
        "ksh",
        "powershell",
        "powershell.exe",
        "pwsh",
        "sh",
        "tcsh",
        "zsh",
    }
)


class WorkflowError(RuntimeError):
    """Base class for paper-reproduction workflow failures."""


class WorkflowSpecError(WorkflowError):
    """Raised when a workflow specification is incomplete or inconsistent."""


class WorkflowIntegrityError(WorkflowError):
    """Raised when an artifact or state digest fails verification."""


class WorkflowGateError(WorkflowError):
    """Raised when real external evidence or reviewer inputs fail a gate."""


class WorkflowExecutionError(WorkflowError):
    """Raised when an argv command fails, times out, or omits its outputs."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _canonical_bytes(value: object) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise WorkflowSpecError("workflow content must be strict JSON") from error


def _canonical_sha256(value: object) -> str:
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


def _strict_json_loads(text: str, location: str) -> Any:
    def reject_duplicates(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise WorkflowSpecError(
                    f"duplicate JSON key in {location}: {key}"
                )
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise WorkflowSpecError(f"non-finite JSON value in {location}: {value}")

    try:
        return json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
        )
    except json.JSONDecodeError as error:
        raise WorkflowSpecError(f"invalid JSON in {location}: {error}") from error


def _exact_keys(
    payload: Mapping[str, Any],
    required: Iterable[str],
    optional: Iterable[str],
    location: str,
) -> None:
    if not isinstance(payload, Mapping):
        raise WorkflowSpecError(f"{location} must be a JSON object")
    required_set = set(required)
    allowed = required_set.union(optional)
    actual = set(payload)
    if not required_set.issubset(actual) or not actual.issubset(allowed):
        raise WorkflowSpecError(
            f"invalid {location} keys; "
            f"missing={sorted(required_set - actual)}, "
            f"extra={sorted(actual - allowed)}"
        )


def _text(name: str, value: object) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or "\x00" in value
    ):
        raise WorkflowSpecError(f"{name} must be non-empty trimmed text")
    return value


def _identifier(name: str, value: object) -> str:
    text = _text(name, value)
    if _IDENTIFIER.fullmatch(text) is None:
        raise WorkflowSpecError(
            f"{name} must contain lowercase letters, digits, dots, dashes, or underscores"
        )
    return text


def _digest(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise WorkflowSpecError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _relative_path(name: str, value: object) -> str:
    text = _text(name, value)
    pure = PurePosixPath(text)
    if (
        pure.is_absolute()
        or text != pure.as_posix()
        or text in {".", ".."}
        or any(part in {"", ".", ".."} for part in pure.parts)
    ):
        raise WorkflowSpecError(
            f"{name} must be a normalized, non-root repository-relative path"
        )
    return text


def _positive_timeout(value: object) -> Optional[float]:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise WorkflowSpecError("timeout_seconds must be finite and positive")
    return float(value)


@dataclass(frozen=True)
class ArtifactSpec:
    """One file or directory contract, relative to a controlled root."""

    scope: str
    path: str
    kind: str
    sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if self.scope not in {"repository", "workspace"}:
            raise WorkflowSpecError("artifact scope must be repository or workspace")
        object.__setattr__(self, "path", _relative_path("artifact path", self.path))
        if self.kind not in {"file", "directory"}:
            raise WorkflowSpecError("artifact kind must be file or directory")
        if self.sha256 is not None:
            object.__setattr__(
                self, "sha256", _digest("artifact sha256", self.sha256)
            )

    @property
    def logical_key(self) -> Tuple[str, str]:
        return self.scope, self.path

    def to_dict(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "path": self.path,
            "scope": self.scope,
            "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ArtifactSpec":
        _exact_keys(
            payload,
            ("kind", "path", "scope"),
            ("sha256",),
            "artifact",
        )
        return cls(
            scope=payload["scope"],
            path=payload["path"],
            kind=payload["kind"],
            sha256=payload.get("sha256"),
        )


@dataclass(frozen=True)
class GateSpec:
    """Hash-bound external-data or independent-human-review gate."""

    gate_id: str
    gate_type: str
    artifacts: Tuple[ArtifactSpec, ...]
    minimum_distinct_sha256: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "gate_id", _identifier("gate id", self.gate_id))
        if self.gate_type not in {"external-data", "independent-review"}:
            raise WorkflowSpecError(
                "gate type must be external-data or independent-review"
            )
        artifacts = tuple(self.artifacts)
        minimum = self.minimum_distinct_sha256
        if (
            isinstance(minimum, bool)
            or not isinstance(minimum, int)
            or minimum < 1
            or minimum > len(artifacts)
        ):
            raise WorkflowSpecError(
                "minimum_distinct_sha256 must be positive and no greater than gate artifacts"
            )
        if not artifacts or len({item.logical_key for item in artifacts}) != len(
            artifacts
        ):
            raise WorkflowSpecError("gate artifacts must be non-empty and unique")
        if any(item.sha256 is None for item in artifacts):
            raise WorkflowSpecError("gate artifacts require explicit SHA-256 values")
        if len({item.sha256 for item in artifacts}) < minimum:
            raise WorkflowSpecError(
                "gate contract does not declare enough distinct SHA-256 values"
            )
        if self.gate_type == "independent-review":
            if minimum < 3 or len(artifacts) < 3:
                raise WorkflowSpecError(
                    "independent-review gates require at least three distinct artifacts"
                )
            if any(item.kind != "file" for item in artifacts):
                raise WorkflowSpecError("independent reviews must be individual files")
        object.__setattr__(self, "artifacts", artifacts)

    def to_dict(self) -> Dict[str, object]:
        return {
            "artifacts": [item.to_dict() for item in self.artifacts],
            "gate_id": self.gate_id,
            "gate_type": self.gate_type,
            "minimum_distinct_sha256": self.minimum_distinct_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GateSpec":
        _exact_keys(
            payload,
            (
                "artifacts",
                "gate_id",
                "gate_type",
                "minimum_distinct_sha256",
            ),
            (),
            "gate",
        )
        raw_artifacts = payload["artifacts"]
        if not isinstance(raw_artifacts, list):
            raise WorkflowSpecError("gate artifacts must be an array")
        return cls(
            gate_id=payload["gate_id"],
            gate_type=payload["gate_type"],
            artifacts=tuple(ArtifactSpec.from_dict(item) for item in raw_artifacts),
            minimum_distinct_sha256=payload["minimum_distinct_sha256"],
        )


@dataclass(frozen=True)
class WorkflowStep:
    """One atomic resume boundary in the ordered reproduction DAG."""

    step_id: str
    stage: str
    needs: Tuple[str, ...]
    cwd: str
    command: Tuple[str, ...]
    inputs: Tuple[ArtifactSpec, ...]
    outputs: Tuple[ArtifactSpec, ...]
    gates: Tuple[GateSpec, ...] = ()
    timeout_seconds: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "step_id", _identifier("step id", self.step_id))
        if self.stage not in _STAGE_INDEX:
            raise WorkflowSpecError(f"unsupported workflow stage: {self.stage}")
        needs = tuple(_identifier("dependency id", value) for value in self.needs)
        if len(set(needs)) != len(needs) or self.step_id in needs:
            raise WorkflowSpecError("step dependencies must be unique and non-self")
        object.__setattr__(self, "needs", needs)
        if self.cwd not in {"repository", "workspace"}:
            raise WorkflowSpecError("step cwd must be repository or workspace")
        command = tuple(_text("command argument", value) for value in self.command)
        if not command:
            raise WorkflowSpecError("step command must be a non-empty argv array")
        for argument in command:
            unknown = set(_PLACEHOLDER.findall(argument)).difference(
                _ALLOWED_PLACEHOLDERS
            )
            if unknown:
                raise WorkflowSpecError(
                    f"step command uses unsupported placeholders: {sorted(unknown)}"
                )
        object.__setattr__(self, "command", command)
        inputs = tuple(self.inputs)
        outputs = tuple(self.outputs)
        gates = tuple(self.gates)
        if len({item.logical_key for item in inputs}) != len(inputs):
            raise WorkflowSpecError("step inputs must be unique")
        if not outputs or len({item.logical_key for item in outputs}) != len(outputs):
            raise WorkflowSpecError("step outputs must be non-empty and unique")
        if any(item.scope != "workspace" for item in outputs):
            raise WorkflowSpecError("workflow outputs must stay inside workspace scope")
        if len({gate.gate_id for gate in gates}) != len(gates):
            raise WorkflowSpecError("gate IDs must be unique within a step")
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "gates", gates)
        object.__setattr__(
            self, "timeout_seconds", _positive_timeout(self.timeout_seconds)
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "command": list(self.command),
            "cwd": self.cwd,
            "gates": [gate.to_dict() for gate in self.gates],
            "id": self.step_id,
            "inputs": [item.to_dict() for item in self.inputs],
            "needs": list(self.needs),
            "outputs": [item.to_dict() for item in self.outputs],
            "stage": self.stage,
            "timeout_seconds": self.timeout_seconds,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "WorkflowStep":
        _exact_keys(
            payload,
            ("command", "cwd", "id", "inputs", "needs", "outputs", "stage"),
            ("gates", "timeout_seconds"),
            "workflow step",
        )
        for name in ("command", "inputs", "needs", "outputs"):
            if not isinstance(payload[name], list):
                raise WorkflowSpecError(f"workflow step {name} must be an array")
        raw_gates = payload.get("gates", [])
        if not isinstance(raw_gates, list):
            raise WorkflowSpecError("workflow step gates must be an array")
        return cls(
            step_id=payload["id"],
            stage=payload["stage"],
            needs=tuple(payload["needs"]),
            cwd=payload["cwd"],
            command=tuple(payload["command"]),
            inputs=tuple(ArtifactSpec.from_dict(item) for item in payload["inputs"]),
            outputs=tuple(
                ArtifactSpec.from_dict(item) for item in payload["outputs"]
            ),
            gates=tuple(GateSpec.from_dict(item) for item in raw_gates),
            timeout_seconds=payload.get("timeout_seconds"),
        )


@dataclass(frozen=True)
class WorkflowSpec:
    """The complete ordered DAG for one paper reproduction."""

    workflow_id: str
    steps: Tuple[WorkflowStep, ...]
    format_version: str = WORKFLOW_SPEC_VERSION

    def __post_init__(self) -> None:
        if self.format_version != WORKFLOW_SPEC_VERSION:
            raise WorkflowSpecError("unsupported reproduction workflow version")
        object.__setattr__(
            self, "workflow_id", _identifier("workflow id", self.workflow_id)
        )
        steps = tuple(self.steps)
        if not steps:
            raise WorkflowSpecError("workflow must contain steps")
        identifiers = tuple(step.step_id for step in steps)
        if len(set(identifiers)) != len(identifiers):
            raise WorkflowSpecError("workflow step IDs must be unique")
        positions = {step_id: index for index, step_id in enumerate(identifiers)}
        stage_indexes = tuple(_STAGE_INDEX[step.stage] for step in steps)
        if stage_indexes != tuple(sorted(stage_indexes)):
            raise WorkflowSpecError("workflow steps must follow the paper stage order")
        if set(step.stage for step in steps) != set(WORKFLOW_STAGES):
            raise WorkflowSpecError("workflow must include every paper stage")

        by_id = {step.step_id: step for step in steps}
        for index, step in enumerate(steps):
            for dependency in step.needs:
                if dependency not in positions or positions[dependency] >= index:
                    raise WorkflowSpecError(
                        f"step {step.step_id} depends on a missing or later node"
                    )
            stage_index = _STAGE_INDEX[step.stage]
            if stage_index == 0:
                if step.needs and any(
                    by_id[item].stage != step.stage for item in step.needs
                ):
                    raise WorkflowSpecError("acquire nodes can depend only on acquire nodes")
            elif not any(
                _STAGE_INDEX[by_id[item].stage] == stage_index - 1
                for item in step.needs
            ):
                raise WorkflowSpecError(
                    f"step {step.step_id} must directly depend on the preceding stage"
                )

        previous_outputs: Dict[Tuple[str, str], WorkflowStep] = {}
        workspace_output_paths = []  # type: ignore[var-annotated]
        dependency_closures: Dict[str, set] = {}
        for step in steps:
            closure = set(step.needs)
            for dependency in step.needs:
                closure.update(dependency_closures[dependency])
            dependency_closures[step.step_id] = closure
            for item in step.inputs:
                if item.sha256 is None and item.logical_key not in previous_outputs:
                    raise WorkflowSpecError(
                        f"step {step.step_id} input {item.path} requires an explicit "
                        "SHA-256 or an exact upstream output"
                    )
                producer = previous_outputs.get(item.logical_key)
                if producer is not None and producer.step_id not in closure:
                    raise WorkflowSpecError(
                        f"step {step.step_id} consumes {item.path} without depending "
                        f"on producer {producer.step_id}"
                    )
            for item in step.outputs:
                if item.logical_key in {value.logical_key for value in step.inputs}:
                    raise WorkflowSpecError(
                        f"step {step.step_id} cannot overwrite input {item.path}"
                    )
                if any(
                    item.logical_key == value.logical_key
                    for gate in step.gates
                    for value in gate.artifacts
                ):
                    raise WorkflowSpecError(
                        f"step {step.step_id} cannot overwrite gate artifact {item.path}"
                    )
                if item.logical_key in previous_outputs:
                    raise WorkflowSpecError(
                        f"workflow output is declared more than once: {item.path}"
                    )
                candidate = PurePosixPath(item.path)
                for existing in workspace_output_paths:
                    if candidate in existing.parents or existing in candidate.parents:
                        raise WorkflowSpecError(
                            "workflow outputs cannot be nested across resume boundaries"
                        )
                workspace_output_paths.append(candidate)
                previous_outputs[item.logical_key] = step

        review_gates = [
            gate
            for step in steps
            if step.stage == "query-review-gate"
            for gate in step.gates
            if gate.gate_type == "independent-review"
        ]
        if not review_gates:
            raise WorkflowSpecError(
                "query-review-gate requires at least one three-reviewer gate"
            )

        reaches_export = set(
            step.step_id for step in steps if step.stage == "export"
        )
        changed = True
        while changed:
            changed = False
            for step in reversed(steps):
                if step.step_id in reaches_export:
                    for dependency in step.needs:
                        if dependency not in reaches_export:
                            reaches_export.add(dependency)
                            changed = True
        if reaches_export != set(identifiers):
            omitted = sorted(set(identifiers).difference(reaches_export))
            raise WorkflowSpecError(
                f"every workflow node must feed an export node; omitted={omitted}"
            )
        object.__setattr__(self, "steps", steps)

    def _content_dict(self) -> Dict[str, object]:
        return {
            "format_version": self.format_version,
            "steps": [step.to_dict() for step in self.steps],
            "workflow_id": self.workflow_id,
        }

    @property
    def spec_sha256(self) -> str:
        return _canonical_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["spec_sha256"] = self.spec_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "WorkflowSpec":
        _exact_keys(
            payload,
            ("format_version", "steps", "workflow_id"),
            ("spec_sha256",),
            "workflow specification",
        )
        raw_steps = payload["steps"]
        if not isinstance(raw_steps, list):
            raise WorkflowSpecError("workflow steps must be an array")
        spec = cls(
            workflow_id=payload["workflow_id"],
            steps=tuple(WorkflowStep.from_dict(item) for item in raw_steps),
            format_version=payload["format_version"],
        )
        supplied = payload.get("spec_sha256")
        if supplied is not None and _digest("spec_sha256", supplied) != spec.spec_sha256:
            raise WorkflowIntegrityError("workflow specification SHA-256 mismatch")
        return spec


@dataclass(frozen=True)
class ArtifactDigest:
    scope: str
    path: str
    kind: str
    sha256: str
    bytes: int
    file_count: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "bytes": self.bytes,
            "file_count": self.file_count,
            "kind": self.kind,
            "path": self.path,
            "scope": self.scope,
            "sha256": self.sha256,
        }


def load_workflow_spec(path: Path) -> WorkflowSpec:
    source = Path(path)
    try:
        payload = _strict_json_loads(
            source.read_text(encoding="utf-8"), str(source)
        )
    except FileNotFoundError as error:
        raise WorkflowSpecError(f"workflow specification is absent: {source}") from error
    if not isinstance(payload, Mapping):
        raise WorkflowSpecError("workflow specification must be a JSON object")
    return WorkflowSpec.from_dict(payload)


@dataclass(frozen=True)
class WorkflowBinding:
    """A materialized workflow plus an audit summary of its real bindings."""

    workflow: WorkflowSpec
    repository_artifacts_verified: int
    workspace_artifacts_bound: int
    workspace_bindings: Mapping[str, str]

    def to_dict(self, output_path: Path) -> Dict[str, object]:
        return {
            "format_version": WORKFLOW_BINDING_VERSION,
            "output": str(Path(output_path).resolve()),
            "repository_artifacts_verified": self.repository_artifacts_verified,
            "spec_sha256": self.workflow.spec_sha256,
            "workspace_artifacts_bound": self.workspace_artifacts_bound,
            "workspace_bindings": dict(sorted(self.workspace_bindings.items())),
            "workflow_id": self.workflow.workflow_id,
        }


def bind_workflow_spec(
    template: WorkflowSpec,
    *,
    repository_root: Path,
    workspace_root: Path,
) -> WorkflowBinding:
    """Bind external workspace inputs and verify all repository digests.

    Explicit SHA-256 values on workspace inputs and gate evidence are template
    binding slots.  Their real file or directory digests are measured once and
    substituted consistently everywhere that logical artifact is referenced.
    Repository bindings are immutable contracts and must already match.
    """

    runner = ReproductionWorkflowRunner(
        template,
        repository_root=repository_root,
        workspace_root=workspace_root,
    )
    declared_outputs = {
        artifact.logical_key for step in template.steps for artifact in step.outputs
    }
    occurrences = []
    for step in template.steps:
        occurrences.extend(step.inputs)
        for gate in step.gates:
            occurrences.extend(gate.artifacts)

    kinds: Dict[Tuple[str, str], str] = {}
    workspace_digests: Dict[Tuple[str, str], str] = {}
    repository_verified = set()
    for artifact in occurrences:
        if artifact.sha256 is None:
            continue
        previous_kind = kinds.setdefault(artifact.logical_key, artifact.kind)
        if previous_kind != artifact.kind:
            raise WorkflowSpecError(
                f"artifact kind changes across bindings: {artifact.scope}:{artifact.path}"
            )
        if artifact.scope == "workspace":
            if artifact.logical_key in declared_outputs:
                # An explicit digest on an upstream output is an expected-output
                # contract, not an external input to bind before execution.
                continue
            if artifact.logical_key not in workspace_digests:
                measured = runner._measure_artifact(
                    artifact, enforce_expected=False
                )
                workspace_digests[artifact.logical_key] = measured.sha256
        else:
            measured = runner._measure_artifact(artifact, enforce_expected=True)
            repository_verified.add(artifact.logical_key)

    def bind_artifact(artifact: ArtifactSpec) -> ArtifactSpec:
        digest = workspace_digests.get(artifact.logical_key)
        if digest is None or artifact.sha256 is None:
            return artifact
        return replace(artifact, sha256=digest)

    bound_steps = []
    for step in template.steps:
        gates = tuple(
            replace(
                gate,
                artifacts=tuple(bind_artifact(item) for item in gate.artifacts),
            )
            for gate in step.gates
        )
        bound_steps.append(
            replace(
                step,
                inputs=tuple(bind_artifact(item) for item in step.inputs),
                gates=gates,
            )
        )
    bound = WorkflowSpec(
        workflow_id=template.workflow_id,
        steps=tuple(bound_steps),
        format_version=template.format_version,
    )
    readable_bindings = MappingProxyType(
        {
            f"{scope}:{path}": digest
            for (scope, path), digest in sorted(workspace_digests.items())
        }
    )
    return WorkflowBinding(
        workflow=bound,
        repository_artifacts_verified=len(repository_verified),
        workspace_artifacts_bound=len(workspace_digests),
        workspace_bindings=readable_bindings,
    )


def bind_workflow_file(
    template_path: Path,
    *,
    repository_root: Path,
    workspace_root: Path,
    output_path: Path,
) -> WorkflowBinding:
    """Bind and atomically write one strict, directly executable workflow."""

    template_source = Path(template_path).resolve()
    destination = Path(output_path).resolve()
    if template_source == destination:
        raise WorkflowSpecError("bound workflow output must not overwrite its template")
    binding = bind_workflow_spec(
        load_workflow_spec(template_source),
        repository_root=repository_root,
        workspace_root=workspace_root,
    )
    _atomic_write_json(destination, binding.workflow.to_dict())
    # Prove the serialized artifact is strict, sealed, and reloadable before
    # reporting success to the caller.
    reloaded = load_workflow_spec(destination)
    if reloaded.to_dict() != binding.workflow.to_dict():
        raise WorkflowIntegrityError("bound workflow changed during serialization")
    return binding


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    encoded = _canonical_bytes(payload) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=str(path.parent)
    )
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_fd = os.open(str(path.parent), os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


class _StateLock:
    def __init__(self, state_path: Path, workflow_id: str) -> None:
        self.path = state_path.with_name(state_path.name + ".lock")
        self.workflow_id = workflow_id
        self._active = False

    def __enter__(self) -> "_StateLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(2):
            try:
                descriptor = os.open(
                    str(self.path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
                )
                break
            except FileExistsError as error:
                if attempt > 0 or not self._remove_stale_lock():
                    raise WorkflowExecutionError(
                        f"workflow state is locked by another process: {self.path}"
                    ) from error
        payload = _canonical_bytes(
            {
                "created_at": _utc_now(),
                "pid": os.getpid(),
                "workflow_id": self.workflow_id,
            }
        ) + b"\n"
        try:
            try:
                os.write(descriptor, payload)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except BaseException:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            raise
        self._active = True
        return self

    def _remove_stale_lock(self) -> bool:
        """Remove only a well-formed lock whose recorded process is gone."""

        try:
            payload = _strict_json_loads(
                self.path.read_text(encoding="utf-8"), str(self.path)
            )
            if not isinstance(payload, Mapping) or set(payload) != {
                "created_at",
                "pid",
                "workflow_id",
            }:
                return False
            pid = payload["pid"]
            if (
                isinstance(pid, bool)
                or not isinstance(pid, int)
                or pid <= 0
                or payload["workflow_id"] != self.workflow_id
            ):
                return False
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                self.path.unlink()
                return True
            except PermissionError:
                return False
            return False
        except (OSError, WorkflowError, UnicodeError):
            return False

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._active:
            try:
                self.path.unlink()
            finally:
                self._active = False


class ReproductionWorkflowRunner:
    """Validate, plan, execute, and resume one complete reproduction DAG."""

    def __init__(
        self,
        spec: WorkflowSpec,
        *,
        repository_root: Path,
        workspace_root: Path,
        state_path: Optional[Path] = None,
    ) -> None:
        if not isinstance(spec, WorkflowSpec):
            raise TypeError("spec must be a WorkflowSpec")
        self.spec = spec
        self.repository_root = Path(repository_root).resolve()
        self.workspace_root = Path(workspace_root).resolve()
        if not self.repository_root.is_dir():
            raise WorkflowSpecError(
                f"repository root is not a directory: {self.repository_root}"
            )
        default_state = (
            self.workspace_root / ".attackweaver" / "reproduction_state.json"
        )
        self.state_path = (
            default_state if state_path is None else Path(state_path).resolve()
        )
        self.log_root = self.state_path.parent / "reproduction_logs"
        for step in self.spec.steps:
            for output in step.outputs:
                path = self._artifact_path(output)
                if self.state_path == path or self.state_path in path.parents:
                    raise WorkflowSpecError(
                        "declared outputs cannot contain the workflow state"
                    )

    @staticmethod
    def _require_inside(path: Path, root: Path, name: str) -> None:
        try:
            path.relative_to(root)
        except ValueError as error:
            raise WorkflowSpecError(f"{name} must stay inside {root}") from error

    def _artifact_path(self, artifact: ArtifactSpec) -> Path:
        root = (
            self.repository_root
            if artifact.scope == "repository"
            else self.workspace_root
        )
        path = (root / artifact.path).resolve()
        self._require_inside(path, root, f"artifact {artifact.path}")
        return path

    def _measure_artifact(
        self,
        artifact: ArtifactSpec,
        *,
        enforce_expected: bool = True,
    ) -> ArtifactDigest:
        path = self._artifact_path(artifact)
        if path.is_symlink():
            raise WorkflowIntegrityError(f"artifact cannot be a symlink: {path}")
        if artifact.kind == "file":
            if not path.is_file():
                raise WorkflowIntegrityError(f"required file is absent: {path}")
            digest = ArtifactDigest(
                scope=artifact.scope,
                path=artifact.path,
                kind=artifact.kind,
                sha256=_sha256_file(path),
                bytes=path.stat().st_size,
                file_count=1,
            )
        else:
            if not path.is_dir():
                raise WorkflowIntegrityError(f"required directory is absent: {path}")
            rows = []
            total_bytes = 0
            for child in sorted(path.rglob("*"), key=lambda item: item.as_posix()):
                if child.is_symlink():
                    raise WorkflowIntegrityError(
                        f"directory artifacts cannot contain symlinks: {child}"
                    )
                if child.is_dir():
                    continue
                if not child.is_file():
                    raise WorkflowIntegrityError(
                        f"directory artifacts contain a non-file entry: {child}"
                    )
                relative = child.relative_to(path).as_posix()
                size = child.stat().st_size
                rows.append(
                    {
                        "bytes": size,
                        "path": relative,
                        "sha256": _sha256_file(child),
                    }
                )
                total_bytes += size
            digest = ArtifactDigest(
                scope=artifact.scope,
                path=artifact.path,
                kind=artifact.kind,
                sha256=_canonical_sha256(
                    {"files": rows, "format_version": DIRECTORY_DIGEST_VERSION}
                ),
                bytes=total_bytes,
                file_count=len(rows),
            )
        if (
            enforce_expected
            and artifact.sha256 is not None
            and digest.sha256 != artifact.sha256
        ):
            raise WorkflowIntegrityError(
                f"artifact SHA-256 mismatch for {artifact.scope}:{artifact.path}"
            )
        return digest

    def _resolve_command(self, step: WorkflowStep) -> Tuple[str, ...]:
        values = {
            "python": sys.executable,
            "repository_root": str(self.repository_root),
            "workspace_root": str(self.workspace_root),
            "state_dir": str(self.state_path.parent),
            "step_id": step.step_id,
        }
        resolved = []
        for raw in step.command:
            value = raw
            for name, replacement in values.items():
                value = value.replace("{" + name + "}", replacement)
            unresolved = _PLACEHOLDER.findall(value)
            if unresolved:
                raise WorkflowSpecError(
                    f"unresolved command placeholders in {step.step_id}: {unresolved}"
                )
            resolved.append(value)
        executable = Path(resolved[0]).name.lower()
        if executable in _SHELL_EXECUTABLES or executable == "env":
            raise WorkflowSpecError(
                f"workflow step {step.step_id} cannot invoke a shell wrapper"
            )
        if "reproduce-paper" in resolved[1:]:
            raise WorkflowSpecError("workflow steps cannot recursively invoke reproduce-paper")
        return tuple(resolved)

    def _command_sha256(self, step: WorkflowStep) -> str:
        return _canonical_sha256(
            {
                "argv": list(self._resolve_command(step)),
                "cwd": step.cwd,
                "timeout_seconds": step.timeout_seconds,
            }
        )

    def _new_state(self) -> Dict[str, Any]:
        created = _utc_now()
        state: Dict[str, Any] = {
            "created_at": created,
            "current_step": None,
            "format_version": WORKFLOW_STATE_VERSION,
            "repository_root": str(self.repository_root),
            "revision": 0,
            "spec_sha256": self.spec.spec_sha256,
            "status": "pending",
            "steps": {
                step.step_id: {
                    "attempts": 0,
                    "command_sha256": self._command_sha256(step),
                    "error": None,
                    "finished_at": None,
                    "inputs": [],
                    "outputs": [],
                    "returncode": None,
                    "stage": step.stage,
                    "started_at": None,
                    "status": "pending",
                    "stderr": None,
                    "stdout": None,
                }
                for step in self.spec.steps
            },
            "updated_at": created,
            "workflow_id": self.spec.workflow_id,
            "workspace_root": str(self.workspace_root),
        }
        return state

    @staticmethod
    def _sealed_state(state: Mapping[str, Any]) -> Dict[str, Any]:
        payload = dict(state)
        payload.pop("state_sha256", None)
        payload["state_sha256"] = _canonical_sha256(payload)
        return payload

    def _write_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        state["revision"] = int(state["revision"]) + 1
        state["updated_at"] = _utc_now()
        sealed = self._sealed_state(state)
        _atomic_write_json(self.state_path, sealed)
        state.clear()
        state.update(sealed)
        return state

    def _load_state(self) -> Dict[str, Any]:
        try:
            payload = _strict_json_loads(
                self.state_path.read_text(encoding="utf-8"), str(self.state_path)
            )
        except FileNotFoundError as error:
            raise WorkflowIntegrityError(
                f"workflow state is absent: {self.state_path}"
            ) from error
        if not isinstance(payload, Mapping):
            raise WorkflowIntegrityError("workflow state must be a JSON object")
        supplied = payload.get("state_sha256")
        if not isinstance(supplied, str) or _SHA256.fullmatch(supplied) is None:
            raise WorkflowIntegrityError("workflow state lacks a valid SHA-256 seal")
        content = dict(payload)
        content.pop("state_sha256", None)
        if _canonical_sha256(content) != supplied:
            raise WorkflowIntegrityError("workflow state SHA-256 seal mismatch")
        expected = {
            "created_at",
            "current_step",
            "format_version",
            "repository_root",
            "revision",
            "spec_sha256",
            "state_sha256",
            "status",
            "steps",
            "updated_at",
            "workflow_id",
            "workspace_root",
        }
        if set(payload) != expected:
            raise WorkflowIntegrityError("workflow state has an invalid field set")
        if (
            payload["format_version"] != WORKFLOW_STATE_VERSION
            or payload["workflow_id"] != self.spec.workflow_id
            or payload["spec_sha256"] != self.spec.spec_sha256
            or payload["repository_root"] != str(self.repository_root)
            or payload["workspace_root"] != str(self.workspace_root)
        ):
            raise WorkflowIntegrityError("workflow state belongs to another execution")
        if payload["status"] not in {"pending", "running", "failed", "completed"}:
            raise WorkflowIntegrityError("workflow state status is invalid")
        if (
            isinstance(payload["revision"], bool)
            or not isinstance(payload["revision"], int)
            or payload["revision"] < 1
        ):
            raise WorkflowIntegrityError("workflow state revision is invalid")
        for name in ("created_at", "updated_at"):
            if not isinstance(payload[name], str) or not payload[name]:
                raise WorkflowIntegrityError(f"workflow state {name} is invalid")
        current_step = payload["current_step"]
        if current_step is not None and current_step not in {
            step.step_id for step in self.spec.steps
        }:
            raise WorkflowIntegrityError("workflow current_step is invalid")
        raw_steps = payload["steps"]
        if not isinstance(raw_steps, Mapping) or set(raw_steps) != {
            step.step_id for step in self.spec.steps
        }:
            raise WorkflowIntegrityError("workflow state step registry is invalid")
        for step in self.spec.steps:
            record = raw_steps[step.step_id]
            if not isinstance(record, Mapping):
                raise WorkflowIntegrityError("workflow step state must be an object")
            expected_record_keys = {
                "attempts",
                "command_sha256",
                "error",
                "finished_at",
                "inputs",
                "outputs",
                "returncode",
                "stage",
                "started_at",
                "status",
                "stderr",
                "stdout",
            }
            if set(record) != expected_record_keys:
                raise WorkflowIntegrityError(
                    f"workflow step state has invalid fields: {step.step_id}"
                )
            if record.get("stage") != step.stage or record.get(
                "command_sha256"
            ) != self._command_sha256(step):
                raise WorkflowIntegrityError(
                    f"workflow state command binding changed for {step.step_id}"
                )
            if record.get("status") not in {
                "pending",
                "running",
                "failed",
                "completed",
            }:
                raise WorkflowIntegrityError("workflow step status is invalid")
            attempts = record.get("attempts")
            if (
                isinstance(attempts, bool)
                or not isinstance(attempts, int)
                or attempts < 0
            ):
                raise WorkflowIntegrityError("workflow step attempts is invalid")
            if not isinstance(record.get("inputs"), list) or not isinstance(
                record.get("outputs"), list
            ):
                raise WorkflowIntegrityError("workflow step artifacts are invalid")
            returncode = record.get("returncode")
            if returncode is not None and (
                isinstance(returncode, bool) or not isinstance(returncode, int)
            ):
                raise WorkflowIntegrityError("workflow step returncode is invalid")
            for name in ("error", "finished_at", "started_at"):
                value = record.get(name)
                if value is not None and (not isinstance(value, str) or not value):
                    raise WorkflowIntegrityError(
                        f"workflow step {name} is invalid"
                    )
            for name in ("stdout", "stderr"):
                value = record.get(name)
                if value is not None:
                    if not isinstance(value, Mapping) or set(value) != {
                        "bytes",
                        "path",
                        "sha256",
                    }:
                        raise WorkflowIntegrityError(
                            f"workflow step {name} record is invalid"
                        )
                    if (
                        isinstance(value["bytes"], bool)
                        or not isinstance(value["bytes"], int)
                        or value["bytes"] < 0
                        or not isinstance(value["path"], str)
                        or not value["path"]
                        or not isinstance(value["sha256"], str)
                        or _SHA256.fullmatch(value["sha256"]) is None
                    ):
                        raise WorkflowIntegrityError(
                            f"workflow step {name} record is invalid"
                        )
            status = record["status"]
            if status == "pending" and attempts == 0:
                if any(
                    record[name] is not None
                    for name in ("finished_at", "returncode", "started_at", "stdout", "stderr")
                ) or record["inputs"] or record["outputs"]:
                    raise WorkflowIntegrityError(
                        "unattempted workflow step contains execution evidence"
                    )
            recovered = (
                status == "completed"
                and record["error"] == "recovered from verified expected outputs"
            )
            if status == "completed" and (
                record["finished_at"] is None
                or record["started_at"] is None
                or (record["returncode"] != 0 and not recovered)
                or record["stdout"] is None
                or record["stderr"] is None
            ):
                raise WorkflowIntegrityError(
                    "completed workflow step lacks terminal evidence"
                )
        statuses = [raw_steps[step.step_id]["status"] for step in self.spec.steps]
        if payload["status"] == "completed" and any(
            status != "completed" for status in statuses
        ):
            raise WorkflowIntegrityError(
                "completed workflow state contains incomplete steps"
            )
        if payload["status"] == "failed" and "failed" not in statuses:
            raise WorkflowIntegrityError(
                "failed workflow state contains no failed step"
            )
        return dict(payload)

    def _recorded_outputs(
        self, state: Mapping[str, Any]
    ) -> Dict[Tuple[str, str], Mapping[str, Any]]:
        result = {}
        records = state["steps"]
        for step in self.spec.steps:
            record = records[step.step_id]
            if record["status"] != "completed":
                continue
            for output in record["outputs"]:
                key = (output["scope"], output["path"])
                result[key] = output
        return result

    def _verify_completed_step(
        self, step: WorkflowStep, record: Mapping[str, Any]
    ) -> None:
        raw_outputs = record.get("outputs")
        if not isinstance(raw_outputs, list) or len(raw_outputs) != len(step.outputs):
            raise WorkflowIntegrityError(
                f"completed step output inventory changed: {step.step_id}"
            )
        by_key = {
            (item.get("scope"), item.get("path")): item for item in raw_outputs
        }
        if set(by_key) != {item.logical_key for item in step.outputs}:
            raise WorkflowIntegrityError(
                f"completed step output paths changed: {step.step_id}"
            )
        for artifact in step.outputs:
            measured = self._measure_artifact(artifact)
            recorded = by_key[artifact.logical_key]
            if (
                measured.sha256 != recorded.get("sha256")
                or measured.bytes != recorded.get("bytes")
                or measured.file_count != recorded.get("file_count")
                or measured.kind != recorded.get("kind")
            ):
                raise WorkflowIntegrityError(
                    f"completed output changed for {step.step_id}: {artifact.path}"
                )

    def _verify_inputs(
        self, step: WorkflowStep, state: Mapping[str, Any]
    ) -> Tuple[ArtifactDigest, ...]:
        upstream = self._recorded_outputs(state)
        measured = []
        for artifact in step.inputs:
            digest = self._measure_artifact(artifact)
            recorded = upstream.get(artifact.logical_key)
            if recorded is not None and digest.sha256 != recorded.get("sha256"):
                raise WorkflowIntegrityError(
                    f"upstream output changed before {step.step_id}: {artifact.path}"
                )
            if artifact.sha256 is None and recorded is None:
                raise WorkflowIntegrityError(
                    f"input lacks a verified upstream binding: {artifact.path}"
                )
            measured.append(digest)
        for gate in step.gates:
            try:
                gate_digests = tuple(
                    self._measure_artifact(artifact) for artifact in gate.artifacts
                )
            except WorkflowIntegrityError as error:
                raise WorkflowGateError(
                    f"gate {gate.gate_id} rejected its evidence: {error}"
                ) from error
            if len({item.sha256 for item in gate_digests}) < gate.minimum_distinct_sha256:
                raise WorkflowGateError(
                    f"gate {gate.gate_id} lacks the required distinct evidence digests"
                )
            measured.extend(gate_digests)
        return tuple(measured)

    def _output_presence(self, step: WorkflowStep) -> Tuple[bool, ...]:
        return tuple(
            self._artifact_path(item).exists()
            or self._artifact_path(item).is_symlink()
            for item in step.outputs
        )

    def _prepare_resume(self, state: Dict[str, Any]) -> Dict[str, Any]:
        found_incomplete = False
        changed = False
        for step in self.spec.steps:
            record = state["steps"][step.step_id]
            status = record["status"]
            if status == "completed":
                if found_incomplete:
                    raise WorkflowIntegrityError(
                        "workflow state completes a node after an incomplete dependency"
                    )
                self._verify_completed_step(step, record)
                continue
            found_incomplete = True
            presence = self._output_presence(step)
            if status == "running" and all(presence) and all(
                item.sha256 is not None for item in step.outputs
            ):
                attempt = int(record["attempts"])
                prefix = (
                    f"{self.spec.steps.index(step) + 1:03d}-{step.step_id}-"
                    f"attempt-{attempt}"
                )
                stdout_path = self.log_root / f"{prefix}.stdout.log"
                stderr_path = self.log_root / f"{prefix}.stderr.log"
                if not stdout_path.is_file() or not stderr_path.is_file():
                    raise WorkflowIntegrityError(
                        f"running step has outputs but lacks execution logs: {step.step_id}"
                    )
                outputs = [self._measure_artifact(item).to_dict() for item in step.outputs]
                record["outputs"] = outputs
                record["status"] = "completed"
                record["finished_at"] = _utc_now()
                record["error"] = "recovered from verified expected outputs"
                record["stdout"] = self._log_record(stdout_path)
                record["stderr"] = self._log_record(stderr_path)
                found_incomplete = False
                changed = True
                continue
            if any(presence):
                raise WorkflowIntegrityError(
                    f"incomplete step has pre-existing declared outputs: {step.step_id}"
                )
            if status in {"running", "failed"}:
                record["status"] = "pending"
                record["error"] = None
                record["returncode"] = None
                changed = True
        if changed:
            state["status"] = "pending"
            state["current_step"] = None
            self._write_state(state)
        return state

    def _log_record(self, path: Path) -> Dict[str, object]:
        return {
            "bytes": path.stat().st_size,
            "path": str(path),
            "sha256": _sha256_file(path),
        }

    def _execute_step(
        self, step: WorkflowStep, state: Dict[str, Any]
    ) -> None:
        for dependency in step.needs:
            if state["steps"][dependency]["status"] != "completed":
                raise WorkflowIntegrityError(
                    f"dependency is incomplete for {step.step_id}: {dependency}"
                )
        inputs = self._verify_inputs(step, state)
        if any(self._output_presence(step)):
            raise WorkflowIntegrityError(
                f"declared output exists before execution: {step.step_id}"
            )
        record = state["steps"][step.step_id]
        attempt = int(record["attempts"]) + 1
        record.update(
            {
                "attempts": attempt,
                "error": None,
                "finished_at": None,
                "inputs": [item.to_dict() for item in inputs],
                "outputs": [],
                "returncode": None,
                "started_at": _utc_now(),
                "status": "running",
                "stderr": None,
                "stdout": None,
            }
        )
        state["current_step"] = step.step_id
        state["status"] = "running"
        self._write_state(state)

        self.log_root.mkdir(parents=True, exist_ok=True)
        prefix = f"{self.spec.steps.index(step) + 1:03d}-{step.step_id}-attempt-{attempt}"
        stdout_path = self.log_root / f"{prefix}.stdout.log"
        stderr_path = self.log_root / f"{prefix}.stderr.log"
        command = self._resolve_command(step)
        cwd = self.repository_root if step.cwd == "repository" else self.workspace_root
        cwd.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment.update(
            {
                "ATTACKWEAVER_REPOSITORY_ROOT": str(self.repository_root),
                "ATTACKWEAVER_WORKFLOW_ID": self.spec.workflow_id,
                "ATTACKWEAVER_WORKFLOW_STEP": step.step_id,
                "ATTACKWEAVER_WORKSPACE_ROOT": str(self.workspace_root),
            }
        )
        error_text: Optional[str] = None
        returncode: Optional[int] = None
        try:
            with stdout_path.open("xb") as stdout_handle, stderr_path.open(
                "xb"
            ) as stderr_handle:
                completed = subprocess.run(
                    list(command),
                    cwd=str(cwd),
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    timeout=step.timeout_seconds,
                    check=False,
                    shell=False,
                )
                stdout_handle.flush()
                stderr_handle.flush()
                os.fsync(stdout_handle.fileno())
                os.fsync(stderr_handle.fileno())
            returncode = int(completed.returncode)
            if returncode != 0:
                error_text = f"command exited with status {returncode}"
        except subprocess.TimeoutExpired:
            error_text = f"command timed out after {step.timeout_seconds} seconds"
        except OSError as error:
            error_text = f"command launch failed: {type(error).__name__}: {error}"

        record["returncode"] = returncode
        record["stdout"] = self._log_record(stdout_path)
        record["stderr"] = self._log_record(stderr_path)
        if error_text is not None:
            record["error"] = error_text
            record["finished_at"] = _utc_now()
            record["status"] = "failed"
            state["status"] = "failed"
            self._write_state(state)
            raise WorkflowExecutionError(f"step {step.step_id} failed: {error_text}")

        try:
            outputs = [self._measure_artifact(item).to_dict() for item in step.outputs]
        except WorkflowIntegrityError as error:
            record["error"] = str(error)
            record["finished_at"] = _utc_now()
            record["status"] = "failed"
            state["status"] = "failed"
            self._write_state(state)
            raise WorkflowExecutionError(
                f"step {step.step_id} did not satisfy its output contract: {error}"
            ) from error

        record["outputs"] = outputs
        record["finished_at"] = _utc_now()
        record["status"] = "completed"
        state["current_step"] = None
        self._write_state(state)

    def plan(self, *, check_files: bool = False) -> Dict[str, object]:
        """Return a static plan or a non-mutating readiness dry run."""

        state: Optional[Dict[str, Any]] = None
        if check_files and self.state_path.is_file():
            state = self._load_state()
            state = self._prepare_resume_read_only(state)
        rows = []
        simulated_completed = set()
        for step in self.spec.steps:
            status = "planned"
            detail = None
            if check_files:
                record_status = (
                    "pending"
                    if state is None
                    else state["steps"][step.step_id]["status"]
                )
                if record_status == "completed":
                    status = "completed"
                    simulated_completed.add(step.step_id)
                elif not set(step.needs).issubset(simulated_completed):
                    status = "dependency-pending"
                else:
                    dry_state = self._new_state() if state is None else state
                    for step_id in simulated_completed:
                        if state is not None:
                            dry_state["steps"][step_id] = state["steps"][step_id]
                    try:
                        self._verify_inputs(step, dry_state)
                        if any(self._output_presence(step)):
                            raise WorkflowIntegrityError(
                                "declared outputs already exist without completion state"
                            )
                        status = "ready"
                    except WorkflowError as error:
                        status = "blocked"
                        detail = str(error)
            rows.append(
                {
                    "command": list(self._resolve_command(step)),
                    "command_sha256": self._command_sha256(step),
                    "cwd": step.cwd,
                    "detail": detail,
                    "gates": [gate.to_dict() for gate in step.gates],
                    "id": step.step_id,
                    "inputs": [item.to_dict() for item in step.inputs],
                    "needs": list(step.needs),
                    "outputs": [item.to_dict() for item in step.outputs],
                    "stage": step.stage,
                    "status": status,
                    "timeout_seconds": step.timeout_seconds,
                }
            )
        return {
            "check_files": check_files,
            "format_version": WORKFLOW_PLAN_VERSION,
            "repository_root": str(self.repository_root),
            "spec_sha256": self.spec.spec_sha256,
            "state_path": str(self.state_path),
            "steps": rows,
            "workflow_id": self.spec.workflow_id,
            "workspace_root": str(self.workspace_root),
        }

    def _prepare_resume_read_only(self, state: Dict[str, Any]) -> Dict[str, Any]:
        found_incomplete = False
        for step in self.spec.steps:
            record = state["steps"][step.step_id]
            if record["status"] == "completed":
                if found_incomplete:
                    raise WorkflowIntegrityError(
                        "workflow state completes a node after an incomplete dependency"
                    )
                self._verify_completed_step(step, record)
            else:
                found_incomplete = True
        return state

    def run(self, *, resume: bool = False) -> Dict[str, object]:
        """Execute every pending node and return the sealed terminal state."""

        self.workspace_root.mkdir(parents=True, exist_ok=True)
        with _StateLock(self.state_path, self.spec.workflow_id):
            if self.state_path.exists():
                if not resume:
                    raise WorkflowExecutionError(
                        "workflow state already exists; pass --resume to continue"
                    )
                state = self._prepare_resume(self._load_state())
            else:
                state = self._new_state()
                self._write_state(state)
            if state["status"] == "completed":
                for step in self.spec.steps:
                    self._verify_completed_step(
                        step, state["steps"][step.step_id]
                    )
                return dict(state)
            for step in self.spec.steps:
                if state["steps"][step.step_id]["status"] == "completed":
                    continue
                try:
                    self._execute_step(step, state)
                except WorkflowError as error:
                    record = state["steps"][step.step_id]
                    if record["status"] != "failed":
                        record["error"] = str(error)
                        record["finished_at"] = _utc_now()
                        record["status"] = "failed"
                        state["current_step"] = step.step_id
                        state["status"] = "failed"
                        self._write_state(state)
                    raise
            state["current_step"] = None
            state["status"] = "completed"
            self._write_state(state)
            return dict(state)


__all__ = [
    "ArtifactDigest",
    "ArtifactSpec",
    "DIRECTORY_DIGEST_VERSION",
    "GateSpec",
    "ReproductionWorkflowRunner",
    "WORKFLOW_BINDING_VERSION",
    "WORKFLOW_PLAN_VERSION",
    "WORKFLOW_SPEC_VERSION",
    "WORKFLOW_STAGES",
    "WORKFLOW_STATE_VERSION",
    "WorkflowError",
    "WorkflowExecutionError",
    "WorkflowBinding",
    "WorkflowGateError",
    "WorkflowIntegrityError",
    "WorkflowSpec",
    "WorkflowSpecError",
    "WorkflowStep",
    "bind_workflow_file",
    "bind_workflow_spec",
    "load_workflow_spec",
]
