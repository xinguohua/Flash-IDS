"""Hash-bound, resumable execution loop for the RQ3 and RQ4 experiments.

The runner never invents measurements.  Every completed point is produced by
an explicit evaluator call returning finite metrics and the verified bytes of
its measured artifact.  Specifications and results are independently hashed,
while an atomically replaced ledger supports one-point execution and safe
resume after interruption.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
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
from typing import (
    Any,
    Dict,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    Union,
    runtime_checkable,
)

from .ablations import AblationConfig, one_factor_ablation_matrix
from .paper_cell_evidence import derive_observation_metrics
from .raw_evidence_producer import verify_producer_provenance


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_LEDGER_VERSION = "attackweaver-experiment-ledger-v4"
_EXPERIMENT_EVIDENCE_VERSION = "attackweaver-experiment-evidence-v3"
_EXPERIMENTS = frozenset({"rq3", "rq4"})
_SWEEP_PATHS = {
    "gamma": ("partition", "gamma"),
    "lambda": ("matching", "selection_weight_lambda"),
    "threshold": ("matching", "match_threshold"),
    "max_depth": ("reasoning", "max_depth"),
    "top_k": ("reasoning", "top_k"),
}
RQ4_DATASETS = (
    "E3-Theia",
    "E3-Trace",
    "E3-Cadets",
    "E3-ClearScope",
    "E5-Theia",
    "E5-Cadets",
    "OpTC",
    "ATLAS",
)
RQ4_DEFAULT_DATASET = "E3-Trace"
RQ4_MATCHING_METRICS = (
    "graph.accuracy",
    "graph.precision",
    "graph.recall",
    "node.coverage",
    "node.workload_reduction",
    "stage_seconds.search",
)
RQ4_REASONING_METRICS = (
    "node.coverage",
    "node.workload_reduction",
    "stage_seconds.reconstruction",
)
RQ3_METRICS = (
    "graph.precision",
    "graph.recall",
    "node.coverage",
    "node.workload_reduction",
)
JsonScalar = Union[str, int, float, bool, None]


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
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    if value != value.strip():
        raise ValueError(f"{name} cannot contain leading or trailing whitespace")
    return value


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256 digest")
    return value


def _require_seed(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("seed must be a non-negative integer")
    return value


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


def _freeze_json(value: object, name: str) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must contain only finite JSON numbers")
        return value
    if isinstance(value, Mapping):
        result: Dict[str, object] = {}
        for raw_key, raw_value in value.items():
            key = _require_text(f"{name} key", raw_key)
            if key in result:
                raise ValueError(f"{name} contains duplicate keys")
            result[key] = _freeze_json(raw_value, f"{name}.{key}")
        return MappingProxyType(dict(sorted(result.items())))
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json(item, f"{name}[{index}]")
            for index, item in enumerate(value)
        )
    raise TypeError(f"{name} contains a non-JSON value: {type(value).__name__}")


def _thaw_json(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _thaw_json(item)
            for key, item in sorted(value.items(), key=lambda row: str(row[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_thaw_json(item) for item in value]
    return value


def _normalize_hashes(values: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("asset_sha256 must be a non-empty mapping")
    normalized: Dict[str, str] = {}
    for raw_name, raw_digest in values.items():
        name = _require_text("asset name", raw_name)
        normalized[name] = _require_sha256(f"asset_sha256[{name!r}]", raw_digest)
    return MappingProxyType(dict(sorted(normalized.items())))


def _normalize_metrics(values: Mapping[str, float]) -> Mapping[str, float]:
    if not isinstance(values, Mapping) or not values:
        raise ValueError("metrics must be a non-empty mapping")
    normalized: Dict[str, float] = {}
    for raw_name, raw_value in values.items():
        name = _require_text("metric name", raw_name)
        if (
            isinstance(raw_value, bool)
            or not isinstance(raw_value, (int, float))
            or not math.isfinite(float(raw_value))
        ):
            raise ValueError(f"metric {name!r} must be a finite number")
        normalized[name] = float(raw_value)
    return MappingProxyType(dict(sorted(normalized.items())))


@dataclass(frozen=True)
class RunSpec:
    """One immutable evaluator input, including all comparability bindings."""

    experiment: str
    run_id: str
    variant_id: str
    dataset_id: str
    seed: int
    asset_sha256: Mapping[str, str]
    backend_budget: Mapping[str, object]
    configuration: Mapping[str, object]
    baseline_config_sha256: str
    sweep_parameter: Optional[str] = None
    sweep_value: Optional[JsonScalar] = None

    def __post_init__(self) -> None:
        experiment = _require_text("experiment", self.experiment).lower()
        if experiment not in _EXPERIMENTS:
            raise ValueError("experiment must be rq3 or rq4")
        object.__setattr__(self, "experiment", experiment)
        for name in ("run_id", "variant_id", "dataset_id"):
            object.__setattr__(self, name, _require_text(name, getattr(self, name)))
        _require_seed(self.seed)
        object.__setattr__(self, "asset_sha256", _normalize_hashes(self.asset_sha256))
        budget = _freeze_json(self.backend_budget, "backend_budget")
        configuration = _freeze_json(self.configuration, "configuration")
        if not isinstance(budget, Mapping) or not budget:
            raise ValueError("backend_budget must be a non-empty JSON object")
        if not isinstance(configuration, Mapping) or not configuration:
            raise ValueError("configuration must be a non-empty JSON object")
        object.__setattr__(self, "backend_budget", budget)
        object.__setattr__(self, "configuration", configuration)
        object.__setattr__(
            self,
            "baseline_config_sha256",
            _require_sha256("baseline_config_sha256", self.baseline_config_sha256),
        )
        if self.experiment == "rq3":
            if self.sweep_parameter is not None or self.sweep_value is not None:
                raise ValueError("RQ3 specifications cannot contain sweep fields")
        else:
            if self.sweep_parameter not in _SWEEP_PATHS:
                raise ValueError("RQ4 sweep_parameter is unsupported")
            frozen_value = _freeze_json(self.sweep_value, "sweep_value")
            if (
                isinstance(frozen_value, bool)
                or not isinstance(frozen_value, (int, float))
                or not math.isfinite(float(frozen_value))
            ):
                raise ValueError("RQ4 sweep_value must be a finite numeric scalar")
            object.__setattr__(self, "sweep_value", frozen_value)

    def _content_dict(self) -> Dict[str, object]:
        return {
            "asset_sha256": dict(self.asset_sha256),
            "backend_budget": _thaw_json(self.backend_budget),
            "baseline_config_sha256": self.baseline_config_sha256,
            "configuration": _thaw_json(self.configuration),
            "dataset_id": self.dataset_id,
            "expected_metrics": list(self.expected_metrics),
            "experiment": self.experiment,
            "run_id": self.run_id,
            "seed": self.seed,
            "sweep_parameter": self.sweep_parameter,
            "sweep_value": self.sweep_value,
            "variant_id": self.variant_id,
        }

    @property
    def expected_metrics(self) -> Tuple[str, ...]:
        """Return the exact raw-evidence metric contract for this point."""

        if self.experiment == "rq3":
            return RQ3_METRICS
        if self.sweep_parameter in {"max_depth", "top_k"}:
            return RQ4_REASONING_METRICS
        return RQ4_MATCHING_METRICS

    @property
    def spec_sha256(self) -> str:
        return _sha256_json(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["spec_sha256"] = self.spec_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunSpec":
        _exact_keys(
            payload,
            (
                "asset_sha256",
                "backend_budget",
                "baseline_config_sha256",
                "configuration",
                "dataset_id",
                "expected_metrics",
                "experiment",
                "run_id",
                "seed",
                "spec_sha256",
                "sweep_parameter",
                "sweep_value",
                "variant_id",
            ),
            "run specification",
        )
        spec = cls(
            experiment=payload["experiment"],
            run_id=payload["run_id"],
            variant_id=payload["variant_id"],
            dataset_id=payload["dataset_id"],
            seed=payload["seed"],
            asset_sha256=payload["asset_sha256"],
            backend_budget=payload["backend_budget"],
            configuration=payload["configuration"],
            baseline_config_sha256=payload["baseline_config_sha256"],
            sweep_parameter=payload["sweep_parameter"],
            sweep_value=payload["sweep_value"],
        )
        if payload["expected_metrics"] != list(spec.expected_metrics):
            raise ValueError("run specification expected_metrics mismatch")
        if payload["spec_sha256"] != spec.spec_sha256:
            raise ValueError("run specification SHA-256 mismatch")
        return spec


@dataclass(frozen=True)
class EvaluationResult:
    """Repository-derived metrics plus the retained raw observation artifact."""

    metrics: Mapping[str, float]
    artifact_sha256: str
    artifact_path: Optional[Union[str, Path]] = None
    artifact_payload: Optional[Mapping[str, object]] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", _normalize_metrics(self.metrics))
        object.__setattr__(
            self,
            "artifact_sha256",
            _require_sha256("artifact_sha256", self.artifact_sha256),
        )
        if self.artifact_path is None:
            raise ValueError("artifact_path is required for raw experiment evidence")
        if isinstance(self.artifact_path, Path):
            path = self.artifact_path.expanduser()
        else:
            path = Path(_require_text("artifact_path", self.artifact_path)).expanduser()
        if not path.is_absolute():
            raise ValueError("artifact_path must be absolute")
        if path.is_symlink() or not path.is_file():
            raise ValueError("artifact_path must identify an existing regular file")
        resolved = path.resolve()
        actual = _sha256_file(resolved)
        if actual != self.artifact_sha256:
            raise ValueError("artifact_path bytes do not match artifact_sha256")
        object.__setattr__(self, "artifact_path", resolved)
        if self.artifact_payload is not None:
            frozen = _freeze_json(self.artifact_payload, "artifact_payload")
            if not isinstance(frozen, Mapping):
                raise TypeError("artifact_payload must be a JSON object")
            object.__setattr__(self, "artifact_payload", frozen)


def _derive_experiment_evidence(
    specification: RunSpec,
    artifact_path: Union[str, Path],
    artifact_sha256: str,
) -> Tuple[Mapping[str, float], Mapping[str, object]]:
    """Reopen one raw evidence artifact and derive its exact planned metrics."""

    path = Path(artifact_path).expanduser()
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError("experiment evidence must be an absolute regular file")
    path = path.resolve()
    if _sha256_file(path) != _require_sha256(
        "artifact_sha256", artifact_sha256
    ):
        raise ValueError("experiment evidence bytes do not match artifact_sha256")
    try:
        payload = _strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError("experiment evidence must be duplicate-free JSON") from exc
    if not isinstance(payload, Mapping):
        raise TypeError("experiment evidence must contain a JSON object")
    _exact_keys(
        payload,
        (
            "domain_asset_name",
            "domain_file_sha256",
            "domain_output_id",
            "domain_template_file_sha256",
            "evaluation_domain",
            "format_version",
            "observations",
            "producer_provenance",
            "run_id",
            "seed",
            "spec_sha256",
        ),
        "experiment evidence",
    )
    if payload["format_version"] != _EXPERIMENT_EVIDENCE_VERSION:
        raise ValueError("unsupported experiment evidence format_version")
    if payload["run_id"] != specification.run_id:
        raise ValueError("experiment evidence run_id mismatch")
    if payload["spec_sha256"] != specification.spec_sha256:
        raise ValueError("experiment evidence spec_sha256 mismatch")
    if payload["seed"] != specification.seed:
        raise ValueError("experiment evidence seed mismatch")
    verify_producer_provenance(payload)
    domain_asset_name = _require_text(
        "experiment evidence domain_asset_name", payload["domain_asset_name"]
    )
    domain_file_sha256 = _require_sha256(
        "experiment evidence domain_file_sha256", payload["domain_file_sha256"]
    )
    domain_template_file_sha256 = _require_sha256(
        "experiment evidence domain_template_file_sha256",
        payload["domain_template_file_sha256"],
    )
    if payload["domain_output_id"] is not None:
        raise ValueError("focused experiment evidence cannot use a runtime domain")
    if domain_file_sha256 != domain_template_file_sha256:
        raise ValueError("static experiment domain differs from its template")
    if (
        specification.asset_sha256.get(domain_asset_name)
        != domain_template_file_sha256
    ):
        raise ValueError("experiment evidence domain is not a bound run asset")
    domain = payload["evaluation_domain"]
    if not isinstance(domain, Mapping):
        raise TypeError("experiment evidence evaluation_domain must be an object")
    metrics = derive_observation_metrics(
        payload["observations"],
        planned_metrics=specification.expected_metrics,
        unit_id=specification.dataset_id,
        scenario_id=None,
        evaluation_domain=domain,
        available_asset_sha256=specification.asset_sha256,
    )
    return metrics, payload


@runtime_checkable
class ExperimentEvaluator(Protocol):
    """Explicit execution boundary for one real experiment point."""

    def __call__(self, specification: RunSpec) -> EvaluationResult:
        ...


class SubprocessExperimentEvaluator:
    """Execute one raw-observation command per specification.

    The command receives the canonical :class:`RunSpec` JSON on standard input.
    It may return only ``evidence_path`` and ``evidence_sha256``.  The referenced
    regular file is reopened and every planned metric is derived by repository
    code.  Invocation uses an argument vector directly and never a shell.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        timeout_seconds: float = 86_400.0,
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
            resolved_executable = shutil.which(values[0])
            if resolved_executable is None:
                raise ValueError(f"evaluator executable is not available: {values[0]}")
            executable = Path(resolved_executable)
        if not executable.is_file():
            raise ValueError("evaluator executable must be a regular file")
        effective[0] = str(executable.resolve())
        file_bindings: Dict[str, Mapping[str, object]] = {}
        for index, value in enumerate(effective):
            path = Path(value).expanduser()
            if not path.is_file():
                continue
            resolved = path.resolve()
            effective[index] = str(resolved)
            file_bindings[str(index)] = {
                "bytes": resolved.stat().st_size,
                "path": str(resolved),
                "sha256": _sha256_file(resolved),
            }
        self.command = tuple(effective)
        self._file_bindings = MappingProxyType(dict(file_bindings))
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
                "protocol": "attackweaver-subprocess-evaluator-v2",
                "timeout_seconds": self.timeout_seconds,
            }
        )

    def _verify_command_files(self) -> None:
        for binding in self._file_bindings.values():
            path = Path(str(binding["path"]))
            if path.is_symlink() or not path.is_file():
                raise ValueError("a bound evaluator command file is unavailable")
            if path.stat().st_size != binding["bytes"] or _sha256_file(
                path
            ) != binding["sha256"]:
                raise ValueError("a bound evaluator command file changed")

    def __call__(self, specification: RunSpec) -> EvaluationResult:
        if not isinstance(specification, RunSpec):
            raise TypeError("subprocess evaluator requires a RunSpec")
        self._verify_command_files()
        try:
            completed = subprocess.run(
                list(self.command),
                cwd=str(self.cwd),
                env=dict(self._environment),
                input=json.dumps(
                    specification.to_dict(),
                    ensure_ascii=False,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n",
                capture_output=True,
                text=True,
                check=False,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"experiment evaluator timed out for {specification.run_id}"
            ) from exc
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(
                f"experiment evaluator failed for {specification.run_id}: {detail}"
            )
        try:
            payload = _strict_json_loads(completed.stdout)
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError("experiment evaluator returned invalid JSON") from exc
        if not isinstance(payload, Mapping):
            raise TypeError("experiment evaluator result must be a JSON object")
        _exact_keys(
            payload,
            ("evidence_path", "evidence_sha256"),
            "experiment evaluator result",
        )
        evidence_path = Path(
            _require_text("evidence_path", payload["evidence_path"])
        ).expanduser()
        if not evidence_path.is_absolute():
            raise ValueError("evidence_path must be absolute")
        evidence_sha256 = _require_sha256(
            "evidence_sha256", payload["evidence_sha256"]
        )
        metrics, evidence = _derive_experiment_evidence(
            specification,
            evidence_path,
            evidence_sha256,
        )
        self._verify_command_files()
        result = EvaluationResult(
            metrics=metrics,
            artifact_sha256=evidence_sha256,
            artifact_path=evidence_path,
            artifact_payload=evidence,
        )
        return result


@dataclass(frozen=True)
class RunArtifact:
    """One evaluator result cryptographically bound to its exact specification."""

    run_id: str
    spec_sha256: str
    evaluator_id: str
    evaluator_sha256: str
    metrics: Mapping[str, float]
    output_artifact_sha256: str
    output_artifact_path: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _require_text("run_id", self.run_id))
        object.__setattr__(
            self, "spec_sha256", _require_sha256("spec_sha256", self.spec_sha256)
        )
        object.__setattr__(
            self, "evaluator_id", _require_text("evaluator_id", self.evaluator_id)
        )
        object.__setattr__(
            self,
            "evaluator_sha256",
            _require_sha256("evaluator_sha256", self.evaluator_sha256),
        )
        object.__setattr__(self, "metrics", _normalize_metrics(self.metrics))
        object.__setattr__(
            self,
            "output_artifact_sha256",
            _require_sha256(
                "output_artifact_sha256", self.output_artifact_sha256
            ),
        )
        if self.output_artifact_path is None:
            raise ValueError("run artifact must retain its raw evidence path")
        supplied = Path(
            _require_text("output_artifact_path", self.output_artifact_path)
        ).expanduser()
        if not supplied.is_absolute():
            raise ValueError("output_artifact_path must be absolute")
        if supplied.is_symlink() or not supplied.is_file():
            raise ValueError(
                "output_artifact_path must identify an existing regular file"
            )
        resolved = supplied.resolve()
        if (
            _sha256_file(resolved)
            != self.output_artifact_sha256
        ):
            raise ValueError(
                "output_artifact_path bytes do not match output_artifact_sha256"
            )
        object.__setattr__(self, "output_artifact_path", str(resolved))

    def verify_output_artifact(self, *, required: bool = True) -> None:
        """Re-read a retained measurement artifact and verify its digest."""

        if self.output_artifact_path is None:
            raise ValueError("run artifact must retain its raw evidence path")
        path = Path(self.output_artifact_path)
        if path.is_symlink() or not path.is_file():
            raise ValueError(
                "output_artifact_path must identify an existing regular file"
            )
        if _sha256_file(path) != self.output_artifact_sha256:
            raise ValueError(
                "output_artifact_path bytes do not match output_artifact_sha256"
            )

    def _content_dict(self) -> Dict[str, object]:
        return {
            "evaluator_id": self.evaluator_id,
            "evaluator_sha256": self.evaluator_sha256,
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
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunArtifact":
        _exact_keys(
            payload,
            (
                "evaluator_id",
                "evaluator_sha256",
                "metrics",
                "output_artifact_path",
                "output_artifact_sha256",
                "record_sha256",
                "run_id",
                "spec_sha256",
            ),
            "run artifact",
        )
        artifact = cls(
            run_id=payload["run_id"],
            spec_sha256=payload["spec_sha256"],
            evaluator_id=payload["evaluator_id"],
            evaluator_sha256=payload["evaluator_sha256"],
            metrics=payload["metrics"],
            output_artifact_path=payload["output_artifact_path"],
            output_artifact_sha256=payload["output_artifact_sha256"],
        )
        if payload["record_sha256"] != artifact.record_sha256:
            raise ValueError("run artifact SHA-256 mismatch")
        return artifact


@dataclass(frozen=True)
class ExperimentLedger:
    """Ordered plan plus the verified subset of completed evaluator calls."""

    experiment: str
    specifications: Tuple[RunSpec, ...]
    artifacts: Tuple[RunArtifact, ...] = ()

    def __post_init__(self) -> None:
        experiment = _require_text("experiment", self.experiment).lower()
        if experiment not in _EXPERIMENTS:
            raise ValueError("experiment must be rq3 or rq4")
        specs = tuple(self.specifications)
        artifacts = tuple(self.artifacts)
        if not specs or any(not isinstance(spec, RunSpec) for spec in specs):
            raise ValueError("specifications must contain at least one RunSpec")
        if any(spec.experiment != experiment for spec in specs):
            raise ValueError("all specifications must match the ledger experiment")
        if len({spec.run_id for spec in specs}) != len(specs):
            raise ValueError("run_id must be unique within an experiment plan")
        if len({spec.variant_id for spec in specs}) != len(specs):
            raise ValueError("variant_id must be unique within an experiment plan")
        if len({spec.spec_sha256 for spec in specs}) != len(specs):
            raise ValueError("specification hashes must be unique")
        reference = specs[0]
        for spec in specs[1:]:
            if spec.dataset_id != reference.dataset_id:
                raise ValueError("all specifications must use the same dataset")
            if spec.seed != reference.seed:
                raise ValueError("all specifications must use the same seed")
            if dict(spec.asset_sha256) != dict(reference.asset_sha256):
                raise ValueError("all specifications must use the same assets")
            if _thaw_json(spec.backend_budget) != _thaw_json(
                reference.backend_budget
            ):
                raise ValueError(
                    "all specifications must use the same backend budget"
                )
            if spec.baseline_config_sha256 != reference.baseline_config_sha256:
                raise ValueError(
                    "all specifications must share one baseline configuration"
                )
        if any(not isinstance(artifact, RunArtifact) for artifact in artifacts):
            raise TypeError("artifacts must contain RunArtifact values")
        if len({artifact.spec_sha256 for artifact in artifacts}) != len(artifacts):
            raise ValueError("a specification cannot have multiple run artifacts")
        by_hash = {spec.spec_sha256: spec for spec in specs}
        for artifact in artifacts:
            spec = by_hash.get(artifact.spec_sha256)
            if spec is None:
                raise ValueError("run artifact refers to a foreign specification")
            if artifact.run_id != spec.run_id:
                raise ValueError("run artifact run_id differs from its specification")
            if set(artifact.metrics) != set(spec.expected_metrics):
                raise ValueError(
                    "run artifact metrics differ from its specification"
                )
            artifact.verify_output_artifact()
            assert artifact.output_artifact_path is not None
            derived, _ = _derive_experiment_evidence(
                spec,
                artifact.output_artifact_path,
                artifact.output_artifact_sha256,
            )
            if dict(derived) != dict(artifact.metrics):
                raise ValueError("run artifact metrics differ from raw evidence")
        if len(
            {artifact.output_artifact_path for artifact in artifacts}
        ) != len(artifacts):
            raise ValueError("experiment evidence artifact paths must be unique")
        evaluator_bindings = {
            (artifact.evaluator_id, artifact.evaluator_sha256)
            for artifact in artifacts
        }
        if len(evaluator_bindings) > 1:
            raise ValueError("one ledger cannot mix evaluator identities")
        if experiment == "rq3":
            _validate_rq3_specifications(specs)
        else:
            _validate_rq4_specifications(specs)
        order = {spec.spec_sha256: index for index, spec in enumerate(specs)}
        artifacts = tuple(sorted(artifacts, key=lambda row: order[row.spec_sha256]))
        object.__setattr__(self, "experiment", experiment)
        object.__setattr__(self, "specifications", specs)
        object.__setattr__(self, "artifacts", artifacts)

    @property
    def plan_sha256(self) -> str:
        return _sha256_json(
            {
                "experiment": self.experiment,
                "spec_sha256": [spec.spec_sha256 for spec in self.specifications],
            }
        )

    @property
    def completed(self) -> bool:
        return len(self.artifacts) == len(self.specifications)

    @property
    def pending_specs(self) -> Tuple[RunSpec, ...]:
        complete = {artifact.spec_sha256 for artifact in self.artifacts}
        return tuple(
            spec for spec in self.specifications if spec.spec_sha256 not in complete
        )

    def require_complete(self) -> None:
        if not self.completed:
            missing = [spec.run_id for spec in self.pending_specs]
            raise ValueError(f"experiment ledger is missing results: {missing}")

    def with_artifact(self, artifact: RunArtifact) -> "ExperimentLedger":
        if not isinstance(artifact, RunArtifact):
            raise TypeError("artifact must be a RunArtifact")
        if artifact.spec_sha256 in {
            existing.spec_sha256 for existing in self.artifacts
        }:
            raise ValueError("the specification already has a result")
        return replace(self, artifacts=self.artifacts + (artifact,))

    def _content_dict(self) -> Dict[str, object]:
        return {
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "experiment": self.experiment,
            "format_version": _LEDGER_VERSION,
            "plan_sha256": self.plan_sha256,
            "specifications": [spec.to_dict() for spec in self.specifications],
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
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExperimentLedger":
        _exact_keys(
            payload,
            (
                "artifacts",
                "experiment",
                "format_version",
                "ledger_sha256",
                "plan_sha256",
                "specifications",
            ),
            "experiment ledger",
        )
        if payload["format_version"] != _LEDGER_VERSION:
            raise ValueError("unsupported experiment-ledger format_version")
        if not isinstance(payload["specifications"], list):
            raise TypeError("ledger specifications must be a JSON array")
        if not isinstance(payload["artifacts"], list):
            raise TypeError("ledger artifacts must be a JSON array")
        ledger = cls(
            experiment=payload["experiment"],
            specifications=tuple(
                RunSpec.from_dict(row) for row in payload["specifications"]
            ),
            artifacts=tuple(
                RunArtifact.from_dict(row) for row in payload["artifacts"]
            ),
        )
        if payload["plan_sha256"] != ledger.plan_sha256:
            raise ValueError("experiment plan SHA-256 mismatch")
        if payload["ledger_sha256"] != ledger.ledger_sha256:
            raise ValueError("experiment ledger SHA-256 mismatch")
        return ledger

    @classmethod
    def from_json(cls, payload: str) -> "ExperimentLedger":
        decoded = _strict_json_loads(payload)
        if not isinstance(decoded, Mapping):
            raise TypeError("experiment-ledger JSON must contain an object")
        return cls.from_dict(decoded)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ExperimentLedger":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def save_atomic(self, path: Union[str, Path]) -> Path:
        """Durably replace a checkpoint without exposing a partial JSON file."""

        self._verify_all_artifacts()
        destination = Path(path)
        if destination.is_symlink():
            raise ValueError("experiment checkpoint cannot be a symbolic link")
        destination.parent.mkdir(parents=True, exist_ok=True)
        current = destination.parent.absolute()
        while current != current.parent:
            if current.is_symlink():
                raise ValueError("experiment checkpoint cannot traverse a symbolic link")
            current = current.parent
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(self.to_json())
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(str(temporary), str(destination))
        finally:
            if temporary.exists():
                temporary.unlink()
        return destination

    def long_form_records(self) -> Tuple[Dict[str, object], ...]:
        """Return one serializable row per measured metric, after completeness."""

        self.require_complete()
        self._verify_all_artifacts()
        by_spec = {spec.spec_sha256: spec for spec in self.specifications}
        rows = []
        for artifact in self.artifacts:
            spec = by_spec[artifact.spec_sha256]
            for metric, value in artifact.metrics.items():
                rows.append(
                    {
                        "asset_sha256": dict(spec.asset_sha256),
                        "backend_budget": _thaw_json(spec.backend_budget),
                        "baseline_config_sha256": spec.baseline_config_sha256,
                        "dataset_id": spec.dataset_id,
                        "evaluator_id": artifact.evaluator_id,
                        "evaluator_sha256": artifact.evaluator_sha256,
                        "experiment": spec.experiment,
                        "metric": metric,
                        "output_artifact_path": artifact.output_artifact_path,
                        "output_artifact_sha256": artifact.output_artifact_sha256,
                        "record_sha256": artifact.record_sha256,
                        "run_id": spec.run_id,
                        "seed": spec.seed,
                        "spec_sha256": spec.spec_sha256,
                        "sweep_parameter": spec.sweep_parameter,
                        "sweep_value": spec.sweep_value,
                        "value": value,
                        "variant_id": spec.variant_id,
                    }
                )
        return tuple(rows)

    def _verify_all_artifacts(self) -> None:
        by_hash = {spec.spec_sha256: spec for spec in self.specifications}
        for artifact in self.artifacts:
            artifact.verify_output_artifact()
            assert artifact.output_artifact_path is not None
            derived, _ = _derive_experiment_evidence(
                by_hash[artifact.spec_sha256],
                artifact.output_artifact_path,
                artifact.output_artifact_sha256,
            )
            if dict(derived) != dict(artifact.metrics):
                raise ValueError("run artifact metrics differ from raw evidence")


def _resume_or_create(
    expected: ExperimentLedger, checkpoint_path: Optional[Union[str, Path]]
) -> ExperimentLedger:
    if checkpoint_path is None:
        return expected
    path = Path(checkpoint_path)
    if not path.exists():
        expected.save_atomic(path)
        return expected
    loaded = ExperimentLedger.load(path)
    if loaded.plan_sha256 != expected.plan_sha256:
        raise ValueError("checkpoint plan differs from the requested experiment")
    if [spec.to_dict() for spec in loaded.specifications] != [
        spec.to_dict() for spec in expected.specifications
    ]:
        raise ValueError("checkpoint specifications differ from the requested plan")
    return loaded


def execute_ledger(
    ledger: ExperimentLedger,
    evaluator: ExperimentEvaluator,
    *,
    evaluator_id: str,
    evaluator_sha256: str,
    checkpoint_path: Optional[Union[str, Path]] = None,
    max_runs: Optional[int] = None,
) -> ExperimentLedger:
    """Call the evaluator for pending points and checkpoint after each result."""

    if not isinstance(ledger, ExperimentLedger):
        raise TypeError("ledger must be an ExperimentLedger")
    if not callable(evaluator):
        raise TypeError("evaluator must be callable")
    identity = _require_text("evaluator_id", evaluator_id)
    identity_sha256 = _require_sha256("evaluator_sha256", evaluator_sha256)
    if max_runs is not None and (
        isinstance(max_runs, bool) or not isinstance(max_runs, int) or max_runs < 0
    ):
        raise ValueError("max_runs must be a non-negative integer or None")
    if ledger.artifacts:
        existing = ledger.artifacts[0]
        if (existing.evaluator_id, existing.evaluator_sha256) != (
            identity,
            identity_sha256,
        ):
            raise ValueError("resume evaluator differs from prior completed points")

    current = ledger
    if checkpoint_path is not None:
        current.save_atomic(checkpoint_path)
    pending = current.pending_specs
    if max_runs is not None:
        pending = pending[:max_runs]
    for spec in pending:
        result = evaluator(spec)
        if not isinstance(result, EvaluationResult):
            raise TypeError("evaluator must return EvaluationResult")
        if set(result.metrics) != set(spec.expected_metrics):
            raise ValueError(
                f"evaluator metrics differ from specification {spec.run_id}"
            )
        assert result.artifact_path is not None
        derived, evidence = _derive_experiment_evidence(
            spec,
            result.artifact_path,
            result.artifact_sha256,
        )
        if dict(derived) != dict(result.metrics):
            raise ValueError("evaluator metrics differ from raw experiment evidence")
        object.__setattr__(
            result, "artifact_payload", _freeze_json(evidence, "artifact_payload")
        )
        artifact = RunArtifact(
            run_id=spec.run_id,
            spec_sha256=spec.spec_sha256,
            evaluator_id=identity,
            evaluator_sha256=identity_sha256,
            metrics=result.metrics,
            output_artifact_path=str(result.artifact_path),
            output_artifact_sha256=result.artifact_sha256,
        )
        current = current.with_artifact(artifact)
        if checkpoint_path is not None:
            current.save_atomic(checkpoint_path)
    current._verify_all_artifacts()
    return current


def _ablation_configuration(config: AblationConfig) -> Dict[str, object]:
    payload = config.to_dict()
    payload.pop("experiment_id")
    return {"ablation": payload}


def _validate_rq3_specifications(specs: Sequence[RunSpec]) -> None:
    expected_variants = one_factor_ablation_matrix(AblationConfig())
    if len(specs) != len(expected_variants):
        raise ValueError("RQ3 requires full configuration plus all ten ablations")
    expected_hashes = {
        _sha256_json(_ablation_configuration(config)) for config in expected_variants
    }
    actual_hashes = {
        _sha256_json(_thaw_json(spec.configuration)) for spec in specs
    }
    if actual_hashes != expected_hashes:
        raise ValueError("RQ3 specifications omit or add an ablation configuration")
    full = [spec for spec in specs if spec.variant_id == "full"]
    if len(full) != 1:
        raise ValueError("RQ3 requires exactly one full configuration")
    if _sha256_json(_thaw_json(full[0].configuration)) != full[0].baseline_config_sha256:
        raise ValueError("RQ3 full configuration does not match the baseline hash")


def _configuration_value(
    configuration: Mapping[str, object], path: Tuple[str, str]
) -> object:
    section = configuration.get(path[0])
    if not isinstance(section, Mapping) or path[1] not in section:
        raise ValueError(f"RQ4 configuration lacks {'.'.join(path)}")
    return section[path[1]]


def _validate_rq4_specifications(specs: Sequence[RunSpec]) -> None:
    if len(specs) != 25:
        raise ValueError("RQ4 requires all 25 paper sensitivity points")
    groups: Dict[str, list[RunSpec]] = {name: [] for name in _SWEEP_PATHS}
    for spec in specs:
        assert spec.sweep_parameter is not None
        groups[spec.sweep_parameter].append(spec)
    if any(len(rows) != 5 for rows in groups.values()):
        raise ValueError("RQ4 requires five points for each sensitivity parameter")
    for parameter, rows in groups.items():
        values = [row.sweep_value for row in rows]
        if len(set(values)) != 5:
            raise ValueError(f"RQ4 parameter {parameter!r} requires unique values")
        for row in rows:
            if _configuration_value(row.configuration, _SWEEP_PATHS[parameter]) != row.sweep_value:
                raise ValueError("RQ4 configuration value differs from sweep_value")
    baseline_rows = [
        spec
        for spec in specs
        if _sha256_json(_thaw_json(spec.configuration))
        == spec.baseline_config_sha256
    ]
    if len(baseline_rows) != 5 or {
        row.sweep_parameter for row in baseline_rows
    } != set(_SWEEP_PATHS):
        raise ValueError("RQ4 requires one baseline point in every parameter grid")
    baseline = baseline_rows[0].configuration
    for spec in specs:
        target = _SWEEP_PATHS[spec.sweep_parameter]  # type: ignore[index]
        changed = _changed_leaf_paths(baseline, spec.configuration)
        expected = () if spec in baseline_rows else (target,)
        if changed != expected:
            raise ValueError("RQ4 specification changes a non-target parameter")


def build_rq3_ledger(
    *,
    dataset_id: str,
    asset_sha256: Mapping[str, str],
    seed: int,
    backend_budget: Mapping[str, object],
) -> ExperimentLedger:
    """Build full AttackWeaver plus every existing one-factor RQ3 variant."""

    baseline = AblationConfig()
    variants = one_factor_ablation_matrix(baseline)
    baseline_configuration = _ablation_configuration(baseline)
    baseline_sha256 = _sha256_json(baseline_configuration)
    specs = []
    for index, variant in enumerate(variants):
        variant_id = "full" if variant == baseline else variant.experiment_id
        specs.append(
            RunSpec(
                experiment="rq3",
                run_id=f"rq3::{index:02d}::{variant_id}",
                variant_id=variant_id,
                dataset_id=dataset_id,
                seed=seed,
                asset_sha256=asset_sha256,
                backend_budget=backend_budget,
                configuration=_ablation_configuration(variant),
                baseline_config_sha256=baseline_sha256,
            )
        )
    ledger = ExperimentLedger("rq3", tuple(specs))
    expected_configurations = {
        _sha256_json(_ablation_configuration(config)) for config in variants
    }
    actual_configurations = {
        _sha256_json(_thaw_json(spec.configuration))
        for spec in ledger.specifications
    }
    if actual_configurations != expected_configurations:
        raise RuntimeError("RQ3 plan does not cover every one-factor variant")
    return ledger


def _paper_payload(
    paper_config: Union[str, Path, Mapping[str, object]]
) -> Dict[str, object]:
    if isinstance(paper_config, (str, Path)):
        decoded = _strict_json_loads(Path(paper_config).read_text(encoding="utf-8"))
    else:
        decoded = paper_config
    if not isinstance(decoded, Mapping):
        raise TypeError("paper configuration must be a JSON object")
    frozen = _freeze_json(decoded, "paper_config")
    assert isinstance(frozen, Mapping)
    thawed = _thaw_json(frozen)
    assert isinstance(thawed, dict)
    return thawed


def _nested_mapping(
    payload: Mapping[str, object], key: str, name: str
) -> Mapping[str, object]:
    value = payload.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"paper configuration requires {name}")
    return value


def _positive_number(name: str, value: object) -> Union[int, float]:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or value <= 0
    ):
        raise ValueError(f"{name} values must be finite and positive")
    return value


def _validate_sweep_value(name: str, value: object) -> JsonScalar:
    number = _positive_number(name, value)
    if name in {"max_depth", "top_k"} and not isinstance(number, int):
        raise ValueError(f"{name} values must be positive integers")
    if name == "threshold" and not 0 < float(number) < 1:
        raise ValueError("threshold values must lie in (0, 1)")
    return number


def _set_nested(
    baseline: Mapping[str, object], path: Tuple[str, str], value: JsonScalar
) -> Dict[str, object]:
    copied = _thaw_json(_freeze_json(baseline, "baseline"))
    assert isinstance(copied, dict)
    section = copied.get(path[0])
    if not isinstance(section, dict) or path[1] not in section:
        raise ValueError(f"paper configuration lacks {'.'.join(path)}")
    section[path[1]] = value
    return copied


def _leaf_values(value: object, prefix: Tuple[str, ...] = ()) -> Dict[Tuple[str, ...], object]:
    if isinstance(value, Mapping):
        result: Dict[Tuple[str, ...], object] = {}
        for key, item in value.items():
            result.update(_leaf_values(item, prefix + (str(key),)))
        return result
    if isinstance(value, (list, tuple)):
        result = {}
        for index, item in enumerate(value):
            result.update(_leaf_values(item, prefix + (str(index),)))
        return result
    return {prefix: value}


def _changed_leaf_paths(
    baseline: Mapping[str, object], candidate: Mapping[str, object]
) -> Tuple[Tuple[str, ...], ...]:
    left = _leaf_values(baseline)
    right = _leaf_values(candidate)
    if set(left) != set(right):
        raise ValueError("sweep configuration changed the paper schema")
    return tuple(sorted(path for path in left if left[path] != right[path]))


def build_rq4_ledger(
    paper_config: Union[str, Path, Mapping[str, object]],
    *,
    asset_sha256: Mapping[str, str],
    backend_budget: Mapping[str, object],
    dataset_id: Optional[str] = None,
    seed: Optional[int] = None,
) -> ExperimentLedger:
    """Build one dataset/seed's exact five single-factor RQ4 grids.

    ``configs/paper.json`` supplies the manuscript-default E3-Trace/2026
    coordinates.  Explicit overrides make every dataset and seed enumerated by
    the paper-suite plan executable through the same measured protocol.  The
    selected coordinates are embedded in both the configuration and each run
    identifier, preventing checkpoints from being reused across datasets or
    seeds.
    """

    baseline = _paper_payload(paper_config)
    evaluation = _nested_mapping(baseline, "evaluation", "evaluation object")
    configured_dataset = _require_text(
        "evaluation.sensitivity_dataset", evaluation.get("sensitivity_dataset")
    )
    configured_datasets = evaluation.get("sensitivity_datasets")
    if not isinstance(configured_datasets, (list, tuple)) or tuple(
        _require_text("evaluation.sensitivity_datasets value", value)
        for value in configured_datasets
    ) != RQ4_DATASETS:
        raise ValueError(
            "evaluation.sensitivity_datasets must list the eight paper release views"
        )
    if configured_dataset != RQ4_DEFAULT_DATASET:
        raise ValueError(
            f"evaluation.sensitivity_dataset must be {RQ4_DEFAULT_DATASET}"
        )
    selected_dataset = _require_text(
        "dataset_id", configured_dataset if dataset_id is None else dataset_id
    )
    if selected_dataset not in RQ4_DATASETS:
        raise ValueError(
            "dataset_id must be one of the paper RQ4 datasets: "
            + ", ".join(RQ4_DATASETS)
        )

    configured_seed = _require_seed(baseline.get("seed"))
    selected_seed = _require_seed(configured_seed if seed is None else seed)
    configured_seeds = evaluation.get("seeds")
    if not isinstance(configured_seeds, (list, tuple)) or any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in configured_seeds
    ):
        raise ValueError("evaluation.seeds must be an integer array")
    if selected_seed not in configured_seeds:
        raise ValueError("seed must be listed in evaluation.seeds")

    # Bind the requested run coordinates into the evaluator configuration.
    # Every stochastic component with a declared paper seed receives the same
    # replicate seed; the sensitivity comparison then changes only its target
    # hyperparameter relative to this dataset/seed-specific baseline.
    baseline["seed"] = selected_seed
    for section_name in ("partition", "embedding", "gnn_training", "lora"):
        section = baseline.get(section_name)
        if not isinstance(section, dict) or "seed" not in section:
            raise ValueError(f"paper configuration requires {section_name}.seed")
        section["seed"] = selected_seed
    evaluation = baseline.get("evaluation")
    assert isinstance(evaluation, dict)
    evaluation["sensitivity_dataset"] = selected_dataset

    partition = _nested_mapping(baseline, "partition", "partition object")
    matching = _nested_mapping(baseline, "matching", "matching object")
    reasoning = _nested_mapping(baseline, "reasoning", "reasoning object")
    evaluation = _nested_mapping(baseline, "evaluation", "evaluation object")
    sweeps = _nested_mapping(evaluation, "sweeps", "evaluation.sweeps object")
    if set(sweeps) != set(_SWEEP_PATHS):
        raise ValueError(
            "paper evaluation.sweeps must contain exactly gamma, lambda, "
            "threshold, max_depth, and top_k"
        )
    baseline_values = {
        "gamma": partition.get("gamma"),
        "lambda": matching.get("selection_weight_lambda"),
        "threshold": matching.get("match_threshold"),
        "max_depth": reasoning.get("max_depth"),
        "top_k": reasoning.get("top_k"),
    }
    baseline_sha256 = _sha256_json(baseline)
    specs = []
    for parameter in _SWEEP_PATHS:
        raw_values = sweeps[parameter]
        if not isinstance(raw_values, (list, tuple)) or not raw_values:
            raise ValueError(f"RQ4 sweep {parameter!r} must be a non-empty array")
        values = tuple(
            _validate_sweep_value(parameter, value) for value in raw_values
        )
        if len(set(values)) != len(values):
            raise ValueError(f"RQ4 sweep {parameter!r} contains duplicate values")
        baseline_value = _validate_sweep_value(
            parameter, baseline_values[parameter]
        )
        if baseline_value not in values:
            raise ValueError(f"RQ4 sweep {parameter!r} omits its baseline point")
        target_path = _SWEEP_PATHS[parameter]
        for index, value in enumerate(values):
            configuration = _set_nested(baseline, target_path, value)
            changed = _changed_leaf_paths(baseline, configuration)
            expected_change = () if value == baseline_value else (target_path,)
            if changed != expected_change:
                raise RuntimeError(
                    f"RQ4 point {parameter}={value!r} changed non-target fields"
                )
            variant_id = f"{parameter}={value}"
            specs.append(
                RunSpec(
                    experiment="rq4",
                    run_id=(
                        f"rq4::{selected_dataset}::{selected_seed}::"
                        f"{parameter}::{index:02d}"
                    ),
                    variant_id=variant_id,
                    dataset_id=selected_dataset,
                    seed=selected_seed,
                    asset_sha256=asset_sha256,
                    backend_budget=backend_budget,
                    configuration=configuration,
                    baseline_config_sha256=baseline_sha256,
                    sweep_parameter=parameter,
                    sweep_value=value,
                )
            )
    return ExperimentLedger("rq4", tuple(specs))


def run_rq3(
    evaluator: ExperimentEvaluator,
    *,
    dataset_id: str,
    asset_sha256: Mapping[str, str],
    seed: int,
    backend_budget: Mapping[str, object],
    evaluator_id: str,
    evaluator_sha256: str,
    checkpoint_path: Optional[Union[str, Path]] = None,
    max_runs: Optional[int] = None,
) -> ExperimentLedger:
    expected = build_rq3_ledger(
        dataset_id=dataset_id,
        asset_sha256=asset_sha256,
        seed=seed,
        backend_budget=backend_budget,
    )
    ledger = _resume_or_create(expected, checkpoint_path)
    return execute_ledger(
        ledger,
        evaluator,
        evaluator_id=evaluator_id,
        evaluator_sha256=evaluator_sha256,
        checkpoint_path=checkpoint_path,
        max_runs=max_runs,
    )


def run_rq4(
    evaluator: ExperimentEvaluator,
    paper_config: Union[str, Path, Mapping[str, object]],
    *,
    asset_sha256: Mapping[str, str],
    backend_budget: Mapping[str, object],
    evaluator_id: str,
    evaluator_sha256: str,
    dataset_id: Optional[str] = None,
    seed: Optional[int] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    max_runs: Optional[int] = None,
) -> ExperimentLedger:
    expected = build_rq4_ledger(
        paper_config,
        asset_sha256=asset_sha256,
        backend_budget=backend_budget,
        dataset_id=dataset_id,
        seed=seed,
    )
    ledger = _resume_or_create(expected, checkpoint_path)
    return execute_ledger(
        ledger,
        evaluator,
        evaluator_id=evaluator_id,
        evaluator_sha256=evaluator_sha256,
        checkpoint_path=checkpoint_path,
        max_runs=max_runs,
    )


__all__ = [
    "EvaluationResult",
    "ExperimentEvaluator",
    "ExperimentLedger",
    "RunArtifact",
    "RunSpec",
    "RQ4_DATASETS",
    "RQ4_DEFAULT_DATASET",
    "RQ3_METRICS",
    "RQ4_MATCHING_METRICS",
    "RQ4_REASONING_METRICS",
    "SubprocessExperimentEvaluator",
    "build_rq3_ledger",
    "build_rq4_ledger",
    "execute_ledger",
    "run_rq3",
    "run_rq4",
]
