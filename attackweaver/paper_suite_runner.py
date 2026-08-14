"""Hash-bound, resumable execution of the complete paper-suite plan.

Every completed cell comes from an explicit subprocess evaluator.  The
checkpoint binds the canonical 2,220-point plan, all planning-input hashes,
the evaluator identity, every point specification, and every measured output.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, replace
from functools import cached_property
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from .paper_cell_evidence import verify_paper_cell_measurement
from .paper_suite import (
    DEFAULT_SEEDS,
    PAPER_SUITE_POINT_COUNT,
    PaperRunPoint,
    PaperSuitePlan,
    build_paper_suite_plan,
)
from .reproduction_workflow import build_repository_source_tree_binding


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_LEDGER_VERSION = "attackweaver.paper-suite-ledger.v3"
_EVALUATOR_PROTOCOL = "attackweaver.paper-suite-evaluator.v2"
CANONICAL_EVALUATOR_ID = "attackweaver-first-party-router"
_CANONICAL_EVALUATOR_MODULE = "attackweaver.paper_cell_evaluator"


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


def _strict_json_loads(payload: str) -> Any:
    def reject_duplicates(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise ValueError(f"non-finite JSON number: {value}")

    return json.loads(
        payload,
        object_pairs_hook=reject_duplicates,
        parse_constant=reject_constant,
    )


def _exact_keys(payload: Mapping[str, Any], expected: Sequence[str], name: str) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    actual = set(payload)
    required = set(expected)
    if actual != required:
        raise ValueError(
            f"invalid {name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be non-empty trimmed text")
    return value


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256 digest")
    return value


def canonical_paper_suite_evaluator_sha256(
    repository_root: Union[str, Path],
) -> str:
    """Return the semantic identity of the repository-owned paper evaluator."""

    source_tree = build_repository_source_tree_binding(Path(repository_root))
    return _sha256_json(
        {
            "evaluator_id": CANONICAL_EVALUATOR_ID,
            "module": _CANONICAL_EVALUATOR_MODULE,
            "protocol": _EVALUATOR_PROTOCOL,
            "source_tree_sha256": source_tree.source_tree_sha256,
        }
    )


def validate_canonical_paper_suite_evaluator_command(
    command: Sequence[str],
    repository_root: Union[str, Path],
) -> None:
    """Reject a canonical evaluator label on any non-first-party command."""

    values = tuple(command)
    if len(values) != 11 or values[1:3] != ("-m", _CANONICAL_EVALUATOR_MODULE):
        raise ValueError(
            "canonical paper-suite evaluator must invoke the first-party module"
        )
    executable = Path(values[0]).expanduser()
    if not executable.is_absolute() or executable.is_symlink() or not executable.is_file():
        raise ValueError("canonical paper-suite evaluator executable is invalid")
    raw_options = values[3:]
    if len(raw_options) % 2 != 0:
        raise ValueError("canonical paper-suite evaluator options are invalid")
    options: Dict[str, str] = {}
    for index in range(0, len(raw_options), 2):
        option, value = raw_options[index : index + 2]
        if option in options:
            raise ValueError("canonical paper-suite evaluator options must be unique")
        options[option] = value
    if set(options) != {
        "--asset-root",
        "--assets",
        "--repository-root",
        "--routing",
    }:
        raise ValueError(
            "canonical paper-suite evaluator requires routing, assets, repository, "
            "and artifact roots"
        )
    repository = Path(repository_root).resolve()
    if Path(options["--repository-root"]).resolve() != repository:
        raise ValueError("canonical evaluator repository root differs from the plan")
    for option in ("--routing", "--assets"):
        path = Path(options[option]).expanduser()
        if not path.is_absolute() or path.is_symlink() or not path.is_file():
            raise ValueError(f"canonical evaluator {option} must be a regular file")
    asset_root = Path(options["--asset-root"]).expanduser()
    if not asset_root.is_absolute() or asset_root.is_symlink() or not asset_root.is_dir():
        raise ValueError("canonical evaluator --asset-root must be a regular directory")


def _normalize_hashes(values: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("input_sha256 must be a non-empty mapping")
    result: Dict[str, str] = {}
    for raw_name, raw_digest in values.items():
        name = _require_text("input hash name", raw_name)
        result[name] = _require_sha256(f"input_sha256[{name!r}]", raw_digest)
    return MappingProxyType(dict(sorted(result.items())))


def _normalize_metrics(values: Mapping[str, float]) -> Mapping[str, float]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("metrics must be a non-empty mapping")
    result: Dict[str, float] = {}
    for raw_name, raw_value in values.items():
        name = _require_text("metric name", raw_name)
        if (
            isinstance(raw_value, bool)
            or not isinstance(raw_value, (int, float))
            or not math.isfinite(float(raw_value))
        ):
            raise ValueError(f"metric {name!r} must be a finite number")
        result[name] = float(raw_value)
    return MappingProxyType(dict(sorted(result.items())))


@dataclass(frozen=True)
class PaperSuiteRunSpec:
    """One evaluator input bound to the complete plan and all source assets."""

    point: PaperRunPoint
    plan_sha256: str
    input_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.point, PaperRunPoint):
            raise TypeError("point must be a PaperRunPoint")
        object.__setattr__(
            self, "plan_sha256", _require_sha256("plan_sha256", self.plan_sha256)
        )
        object.__setattr__(self, "input_sha256", _normalize_hashes(self.input_sha256))

    def _content_dict(self) -> Dict[str, object]:
        return {
            "input_sha256": dict(self.input_sha256),
            "plan_sha256": self.plan_sha256,
            "point": self.point.to_dict(),
            "protocol": _EVALUATOR_PROTOCOL,
        }

    @cached_property
    def spec_sha256(self) -> str:
        # plan_sha256 already commits to the complete input_sha256 mapping;
        # hashing it here avoids redundantly encoding the same 17-file map for
        # every one of the 2,220 cells while preserving the transitive binding.
        return _sha256_json(
            {
                "plan_sha256": self.plan_sha256,
                "point": self.point.to_dict(),
                "protocol": _EVALUATOR_PROTOCOL,
            }
        )

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["spec_sha256"] = self.spec_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PaperSuiteRunSpec":
        _exact_keys(
            payload,
            ("input_sha256", "plan_sha256", "point", "protocol", "spec_sha256"),
            "paper-suite run specification",
        )
        if payload["protocol"] != _EVALUATOR_PROTOCOL:
            raise ValueError("unsupported paper-suite evaluator protocol")
        if not isinstance(payload["point"], Mapping):
            raise TypeError("paper-suite specification point must be an object")
        spec = cls(
            point=PaperRunPoint.from_dict(payload["point"]),
            plan_sha256=payload["plan_sha256"],
            input_sha256=payload["input_sha256"],
        )
        if payload["spec_sha256"] != spec.spec_sha256:
            raise ValueError("paper-suite run specification SHA-256 mismatch")
        return spec


@dataclass(frozen=True)
class PaperSuiteEvaluationResult:
    """Measured values returned by the external evaluator for one cell."""

    metrics: Mapping[str, float]
    artifact_sha256: str
    artifact_path: Union[str, Path]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", _normalize_metrics(self.metrics))
        object.__setattr__(
            self,
            "artifact_sha256",
            _require_sha256("artifact_sha256", self.artifact_sha256),
        )
        path = Path(_require_text("artifact_path", str(self.artifact_path))).expanduser()
        if path.is_symlink() or not path.is_file():
            raise ValueError("artifact_path must identify an existing regular file")
        resolved = path.resolve()
        if hashlib.sha256(resolved.read_bytes()).hexdigest() != self.artifact_sha256:
            raise ValueError("artifact_path bytes do not match artifact_sha256")
        object.__setattr__(self, "artifact_path", resolved)


class SubprocessPaperSuiteEvaluator:
    """Call one shell-free external evaluator for each paper-suite cell."""

    def __init__(
        self, command: Sequence[str], *, timeout_seconds: float = 86_400.0
    ) -> None:
        values = tuple(command)
        if not values or any(not isinstance(value, str) or not value for value in values):
            raise ValueError("evaluator command must contain non-empty arguments")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(float(timeout_seconds))
            or timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be finite and positive")
        effective = list(values)
        executable = Path(values[0]).expanduser()
        if not executable.is_absolute():
            located = shutil.which(values[0])
            if located is None:
                raise ValueError(f"evaluator executable is not available: {values[0]}")
            executable = Path(located)
        executable = executable.resolve(strict=True)
        if not executable.is_file():
            raise ValueError("evaluator executable must resolve to a regular file")
        effective[0] = str(executable)
        bindings: Dict[str, Mapping[str, object]] = {}
        for index, value in enumerate(effective):
            path = Path(value).expanduser()
            if not path.is_file():
                continue
            if path.is_symlink():
                raise ValueError("evaluator command files cannot be symbolic links")
            resolved = path.resolve()
            effective[index] = str(resolved)
            bindings[str(index)] = {
                "bytes": resolved.stat().st_size,
                "path": str(resolved),
                "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
            }
        if "0" not in bindings:
            raise ValueError("evaluator executable bytes must be hash-bound")
        self.command = tuple(effective)
        self._file_bindings = MappingProxyType(dict(bindings))
        self.timeout_seconds = float(timeout_seconds)
        self.cwd = Path.cwd().resolve()
        self._environment = MappingProxyType(dict(os.environ))
        self._environment_sha256 = MappingProxyType(
            {
                name: hashlib.sha256(value.encode("utf-8")).hexdigest()
                for name, value in sorted(self._environment.items())
            }
        )

    @property
    def identity_sha256(self) -> str:
        return _sha256_json(
            {
                "command": list(self.command),
                "cwd": str(self.cwd),
                "environment_sha256": dict(self._environment_sha256),
                "file_bindings": dict(self._file_bindings),
                "protocol": _EVALUATOR_PROTOCOL,
                "timeout_seconds": self.timeout_seconds,
            }
        )

    def _verify_command_files(self) -> None:
        for binding in self._file_bindings.values():
            path = Path(str(binding["path"]))
            if path.is_symlink() or not path.is_file():
                raise ValueError("a bound evaluator command file is unavailable")
            if path.stat().st_size != binding["bytes"] or hashlib.sha256(
                path.read_bytes()
            ).hexdigest() != binding["sha256"]:
                raise ValueError("a bound evaluator command file changed")

    def __call__(self, specification: PaperSuiteRunSpec) -> PaperSuiteEvaluationResult:
        if not isinstance(specification, PaperSuiteRunSpec):
            raise TypeError("paper-suite evaluator requires a PaperSuiteRunSpec")
        self._verify_command_files()
        try:
            completed = subprocess.run(
                list(self.command),
                cwd=str(self.cwd),
                env=dict(self._environment),
                input=_canonical_bytes(specification.to_dict()).decode("utf-8") + "\n",
                capture_output=True,
                text=True,
                check=False,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"paper-suite evaluator timed out for {specification.point.run_id}"
            ) from exc
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(
                f"paper-suite evaluator failed for {specification.point.run_id} "
                f"with exit code {completed.returncode}: {detail}"
            )
        self._verify_command_files()
        payload = _strict_json_loads(completed.stdout)
        _exact_keys(
            payload,
            ("artifact_path", "artifact_sha256", "metrics"),
            "evaluator result",
        )
        return PaperSuiteEvaluationResult(
            metrics=payload["metrics"],
            artifact_sha256=payload["artifact_sha256"],
            artifact_path=payload["artifact_path"],
        )


@dataclass(frozen=True)
class PaperSuiteRunArtifact:
    run_id: str
    spec_sha256: str
    metrics: Mapping[str, float]
    output_artifact_sha256: str
    output_artifact_path: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _require_text("run_id", self.run_id))
        object.__setattr__(
            self, "spec_sha256", _require_sha256("spec_sha256", self.spec_sha256)
        )
        object.__setattr__(self, "metrics", _normalize_metrics(self.metrics))
        object.__setattr__(
            self,
            "output_artifact_sha256",
            _require_sha256(
                "output_artifact_sha256", self.output_artifact_sha256
            ),
        )
        path = Path(
            _require_text("output_artifact_path", self.output_artifact_path)
        ).expanduser()
        if not path.is_absolute():
            raise ValueError("output_artifact_path must be absolute")
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                "output_artifact_path must identify an existing regular file"
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.output_artifact_sha256:
            raise ValueError("output artifact bytes do not match its SHA-256")
        object.__setattr__(self, "output_artifact_path", str(path.resolve()))

    def _content_dict(self) -> Dict[str, object]:
        return {
            "metrics": dict(self.metrics),
            "output_artifact_path": self.output_artifact_path,
            "output_artifact_sha256": self.output_artifact_sha256,
            "run_id": self.run_id,
            "spec_sha256": self.spec_sha256,
        }

    @property
    def record_sha256(self) -> str:
        return _sha256_json(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["record_sha256"] = self.record_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PaperSuiteRunArtifact":
        _exact_keys(
            payload,
            (
                "metrics",
                "output_artifact_path",
                "output_artifact_sha256",
                "record_sha256",
                "run_id",
                "spec_sha256",
            ),
            "paper-suite run artifact",
        )
        artifact = cls(
            run_id=payload["run_id"],
            spec_sha256=payload["spec_sha256"],
            metrics=payload["metrics"],
            output_artifact_path=payload["output_artifact_path"],
            output_artifact_sha256=payload["output_artifact_sha256"],
        )
        if payload["record_sha256"] != artifact.record_sha256:
            raise ValueError("paper-suite run artifact SHA-256 mismatch")
        return artifact


@dataclass(frozen=True)
class PaperSuiteLedger:
    """Immutable plan snapshot plus an ordered verified result prefix."""

    specifications: Tuple[PaperSuiteRunSpec, ...]
    evaluator_id: str
    evaluator_sha256: str
    artifacts: Tuple[PaperSuiteRunArtifact, ...] = ()
    _trusted_artifact_prefix: InitVar[int] = 0

    def __post_init__(self, _trusted_artifact_prefix: int) -> None:
        specs = tuple(self.specifications)
        artifacts = tuple(self.artifacts)
        if _trusted_artifact_prefix != 0:
            raise ValueError("artifact verification cannot be bypassed")
        if len(specs) != PAPER_SUITE_POINT_COUNT or any(
            not isinstance(spec, PaperSuiteRunSpec) for spec in specs
        ):
            raise ValueError(
                "paper-suite ledger requires exactly "
                f"{PAPER_SUITE_POINT_COUNT:,} specifications"
            )
        reference = specs[0]
        if any(
            spec.plan_sha256 != reference.plan_sha256
            or spec.input_sha256 != reference.input_sha256
            for spec in specs[1:]
        ):
            raise ValueError("paper-suite specifications must share one plan binding")
        if len({spec.point.run_id for spec in specs}) != len(specs):
            raise ValueError("paper-suite run IDs must be unique")
        if len({spec.spec_sha256 for spec in specs}) != len(specs):
            raise ValueError("paper-suite specification hashes must be unique")
        if {spec.point.seed for spec in specs} != set(DEFAULT_SEEDS):
            raise ValueError("paper-suite ledger requires fixed seeds 2026-2030")
        seed_groups: Dict[Tuple[object, ...], set[int]] = {}
        for spec in specs:
            point = spec.point
            key = (
                point.rq,
                point.table,
                point.unit_id,
                point.method,
                point.condition,
                point.metrics,
                point.entrypoint,
                point.scenario_id,
            )
            seed_groups.setdefault(key, set()).add(point.seed)
        if any(seeds != set(DEFAULT_SEEDS) for seeds in seed_groups.values()):
            raise ValueError("every paper-suite cell requires all five fixed seeds")
        identity = _require_text("evaluator_id", self.evaluator_id)
        identity_sha256 = _require_sha256(
            "evaluator_sha256", self.evaluator_sha256
        )
        if any(not isinstance(row, PaperSuiteRunArtifact) for row in artifacts):
            raise TypeError("artifacts must be PaperSuiteRunArtifact values")
        if len({row.output_artifact_path for row in artifacts}) != len(artifacts):
            raise ValueError(
                "each paper-suite point requires a distinct output artifact"
            )
        by_hash = {spec.spec_sha256: spec for spec in specs}
        order = {spec.spec_sha256: index for index, spec in enumerate(specs)}
        seen = set()
        for artifact in artifacts:
            if artifact.spec_sha256 in seen:
                raise ValueError("a paper-suite specification has multiple results")
            seen.add(artifact.spec_sha256)
            spec = by_hash.get(artifact.spec_sha256)
            if spec is None or artifact.run_id != spec.point.run_id:
                raise ValueError("paper-suite artifact refers to a foreign specification")
            if set(artifact.metrics) != set(spec.point.metrics):
                raise ValueError("paper-suite artifact metrics differ from the plan")
            verified_metrics = verify_paper_cell_measurement(
                spec,
                artifact.output_artifact_path,
                artifact.output_artifact_sha256,
            )
            if dict(artifact.metrics) != dict(verified_metrics):
                raise ValueError(
                    "paper-suite artifact metrics differ from its raw evidence"
                )
        artifacts = tuple(sorted(artifacts, key=lambda row: order[row.spec_sha256]))
        if tuple(order[row.spec_sha256] for row in artifacts) != tuple(
            range(len(artifacts))
        ):
            raise ValueError("paper-suite artifacts must form an ordered result prefix")
        object.__setattr__(self, "specifications", specs)
        object.__setattr__(self, "evaluator_id", identity)
        object.__setattr__(self, "evaluator_sha256", identity_sha256)
        object.__setattr__(self, "artifacts", artifacts)

    @property
    def plan_sha256(self) -> str:
        return self.specifications[0].plan_sha256

    @property
    def input_sha256(self) -> Mapping[str, str]:
        return self.specifications[0].input_sha256

    @property
    def pending_specs(self) -> Tuple[PaperSuiteRunSpec, ...]:
        return self.specifications[len(self.artifacts) :]

    @property
    def completed(self) -> bool:
        return len(self.artifacts) == len(self.specifications)

    def with_artifact(self, artifact: PaperSuiteRunArtifact) -> "PaperSuiteLedger":
        return replace(
            self,
            artifacts=self.artifacts + (artifact,),
            _trusted_artifact_prefix=0,
        )

    def _verify_all_artifacts(self) -> None:
        by_hash = {spec.spec_sha256: spec for spec in self.specifications}
        for artifact in self.artifacts:
            spec = by_hash[artifact.spec_sha256]
            verified = verify_paper_cell_measurement(
                spec,
                artifact.output_artifact_path,
                artifact.output_artifact_sha256,
            )
            if dict(verified) != dict(artifact.metrics):
                raise ValueError(
                    "paper-suite artifact metrics differ from its raw evidence"
                )

    def _content_dict(self) -> Dict[str, object]:
        return {
            "artifacts": [row.to_dict() for row in self.artifacts],
            "evaluator_id": self.evaluator_id,
            "evaluator_sha256": self.evaluator_sha256,
            "format_version": _LEDGER_VERSION,
            "input_sha256": dict(self.input_sha256),
            "plan_sha256": self.plan_sha256,
            "spec_sha256": [spec.spec_sha256 for spec in self.specifications],
            "total_points": len(self.specifications),
        }

    @property
    def ledger_sha256(self) -> str:
        return _sha256_json(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["ledger_sha256"] = self.ledger_sha256
        return payload

    def to_json(self) -> str:
        return _canonical_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any], plan: PaperSuitePlan
    ) -> "PaperSuiteLedger":
        _exact_keys(
            payload,
            (
                "artifacts",
                "evaluator_id",
                "evaluator_sha256",
                "format_version",
                "input_sha256",
                "ledger_sha256",
                "plan_sha256",
                "spec_sha256",
                "total_points",
            ),
            "paper-suite ledger",
        )
        if payload["format_version"] != _LEDGER_VERSION:
            raise ValueError("unsupported paper-suite ledger format_version")
        if not isinstance(payload["spec_sha256"], list):
            raise TypeError("paper-suite spec_sha256 must be an array")
        if not isinstance(payload["artifacts"], list):
            raise TypeError("paper-suite artifacts must be an array")
        expected = build_paper_suite_ledger(
            plan,
            evaluator_id=payload["evaluator_id"],
            evaluator_sha256=payload["evaluator_sha256"],
        )
        ledger = cls(
            specifications=expected.specifications,
            evaluator_id=payload["evaluator_id"],
            evaluator_sha256=payload["evaluator_sha256"],
            artifacts=tuple(
                PaperSuiteRunArtifact.from_dict(row) for row in payload["artifacts"]
            ),
        )
        if payload["spec_sha256"] != [
            spec.spec_sha256 for spec in ledger.specifications
        ]:
            raise ValueError("paper-suite checkpoint specification hashes mismatch")
        if payload["input_sha256"] != dict(ledger.input_sha256):
            raise ValueError("paper-suite ledger input hashes mismatch")
        if payload["plan_sha256"] != ledger.plan_sha256:
            raise ValueError("paper-suite ledger plan SHA-256 mismatch")
        if payload["total_points"] != len(ledger.specifications):
            raise ValueError("paper-suite ledger total_points mismatch")
        if payload["ledger_sha256"] != ledger.ledger_sha256:
            raise ValueError("paper-suite ledger SHA-256 mismatch")
        return ledger

    @classmethod
    def load(
        cls, path: Union[str, Path], plan: PaperSuitePlan
    ) -> "PaperSuiteLedger":
        payload = _strict_json_loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise TypeError("paper-suite ledger JSON must contain an object")
        return cls.from_dict(payload, plan)

    def save_atomic(self, path: Union[str, Path]) -> Path:
        self._verify_all_artifacts()
        destination = Path(path)
        if destination.is_symlink():
            raise ValueError("paper-suite checkpoint cannot be a symbolic link")
        destination.parent.mkdir(parents=True, exist_ok=True)
        current = destination.parent.absolute()
        while current != current.parent:
            if current.is_symlink():
                raise ValueError(
                    "paper-suite checkpoint cannot traverse a symbolic link"
                )
            current = current.parent
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(_canonical_bytes(self.to_dict()) + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(temporary), str(destination))
        finally:
            if temporary.exists():
                temporary.unlink()
        return destination

    def long_form_records(self) -> Tuple[Dict[str, object], ...]:
        self._verify_all_artifacts()
        by_hash = {spec.spec_sha256: spec for spec in self.specifications}
        rows = []
        for artifact in self.artifacts:
            spec = by_hash[artifact.spec_sha256]
            point = spec.point
            for metric in point.metrics:
                rows.append(
                    {
                        "condition": point.condition,
                        "entrypoint": point.entrypoint,
                        "evaluator_id": self.evaluator_id,
                        "evaluator_sha256": self.evaluator_sha256,
                        "input_sha256": dict(spec.input_sha256),
                        "method": point.method,
                        "metric": metric,
                        "output_artifact_path": artifact.output_artifact_path,
                        "output_artifact_sha256": artifact.output_artifact_sha256,
                        "plan_sha256": spec.plan_sha256,
                        "record_sha256": artifact.record_sha256,
                        "rq": point.rq,
                        "run_id": point.run_id,
                        "scenario_id": point.scenario_id,
                        "seed": point.seed,
                        "spec_sha256": spec.spec_sha256,
                        "table": point.table,
                        "unit_id": point.unit_id,
                        "value": artifact.metrics[metric],
                    }
                )
        return tuple(rows)


def load_verified_paper_suite_plan(
    plan_path: Union[str, Path], repository_root: Union[str, Path]
) -> PaperSuitePlan:
    """Load a plan and prove it equals the current canonical repository plan."""

    payload = _strict_json_loads(Path(plan_path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError("paper-suite plan JSON must contain an object")
    supplied = PaperSuitePlan.from_dict(payload)
    expected = build_paper_suite_plan(Path(repository_root))
    if supplied.to_dict() != expected.to_dict():
        raise ValueError(
            "paper-suite plan differs from the current repository inputs or matrix"
        )
    return supplied


def build_paper_suite_ledger(
    plan: PaperSuitePlan, *, evaluator_id: str, evaluator_sha256: str
) -> PaperSuiteLedger:
    if not isinstance(plan, PaperSuitePlan):
        raise TypeError("plan must be a PaperSuitePlan")
    return PaperSuiteLedger(
        specifications=tuple(
            PaperSuiteRunSpec(
                point=point,
                plan_sha256=plan.plan_sha256,
                input_sha256=plan.input_sha256,
            )
            for point in plan.points
        ),
        evaluator_id=evaluator_id,
        evaluator_sha256=evaluator_sha256,
    )


def run_paper_suite(
    plan: PaperSuitePlan,
    evaluator: object,
    *,
    evaluator_id: str,
    evaluator_sha256: str,
    checkpoint_path: Union[str, Path],
    max_runs: Optional[int] = None,
) -> PaperSuiteLedger:
    """Execute pending plan cells and atomically checkpoint every measurement."""

    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    if max_runs is not None and (
        isinstance(max_runs, bool) or not isinstance(max_runs, int) or max_runs < 0
    ):
        raise ValueError("max_runs must be a non-negative integer or None")
    expected = build_paper_suite_ledger(
        plan,
        evaluator_id=evaluator_id,
        evaluator_sha256=evaluator_sha256,
    )
    path = Path(checkpoint_path)
    if path.exists():
        current = PaperSuiteLedger.load(path, plan)
        if current.plan_sha256 != expected.plan_sha256:
            raise ValueError("checkpoint plan differs from the requested paper suite")
        if [spec.to_dict() for spec in current.specifications] != [
            spec.to_dict() for spec in expected.specifications
        ]:
            raise ValueError("checkpoint specifications differ from the requested plan")
        if (current.evaluator_id, current.evaluator_sha256) != (
            expected.evaluator_id,
            expected.evaluator_sha256,
        ):
            raise ValueError("resume evaluator differs from the checkpoint evaluator")
    else:
        current = expected
        current.save_atomic(path)
    pending = current.pending_specs
    if max_runs is not None:
        pending = pending[:max_runs]
    for specification in pending:
        result = evaluator(specification)
        if not isinstance(result, PaperSuiteEvaluationResult):
            raise TypeError("evaluator must return PaperSuiteEvaluationResult")
        if set(result.metrics) != set(specification.point.metrics):
            raise ValueError(
                f"evaluator metrics differ from plan for {specification.point.run_id}"
            )
        artifact = PaperSuiteRunArtifact(
            run_id=specification.point.run_id,
            spec_sha256=specification.spec_sha256,
            metrics=result.metrics,
            output_artifact_path=str(result.artifact_path),
            output_artifact_sha256=result.artifact_sha256,
        )
        current = current.with_artifact(artifact)
        current.save_atomic(path)
    if current.artifacts:
        # Re-open every retained dependency before returning even a partial
        # ledger.  A later evaluator call cannot silently alter an earlier cell.
        current = replace(current, _trusted_artifact_prefix=0)
        current.save_atomic(path)
    return current


__all__ = [
    "CANONICAL_EVALUATOR_ID",
    "PaperSuiteEvaluationResult",
    "PaperSuiteLedger",
    "PaperSuiteRunArtifact",
    "PaperSuiteRunSpec",
    "SubprocessPaperSuiteEvaluator",
    "build_paper_suite_ledger",
    "canonical_paper_suite_evaluator_sha256",
    "load_verified_paper_suite_plan",
    "run_paper_suite",
    "validate_canonical_paper_suite_evaluator_command",
]
