#!/usr/bin/env python3
"""Aggregate paper-suite records and export/verify a portable evidence bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from statistics import mean, stdev
import sys
import tempfile
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attackweaver.paper_cell_evidence import verify_paper_cell_measurement
from attackweaver.paper_suite import PAPER_SUITE_POINT_COUNT, PaperSuitePlan
from attackweaver.paper_suite_runner import (
    PaperSuiteLedger,
    PaperSuiteRunSpec,
    load_verified_paper_suite_plan,
)


PAPER_SEEDS = (2026, 2027, 2028, 2029, 2030)
AGGREGATE_VERSION = "attackweaver.paper-suite-aggregate.v1"
BUNDLE_VERSION = "attackweaver.paper-reproduction-evidence-bundle.v5"
BUNDLE_INDEX_VERSION = "attackweaver.paper-reproduction-evidence-index.v3"
BUNDLE_INSPECTION_VERSION = (
    "attackweaver.paper-reproduction-bundle-inspection.v1"
)
BUNDLE_VERIFICATION_VERSION = (
    "attackweaver.paper-reproduction-bundle-verification.v1"
)
LEDGER_VERSION = "attackweaver.paper-suite-ledger.v3"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CORE_ARTIFACTS = {
    "aggregate": "paper-suite-aggregate.json",
    "index": "paper-suite-evidence-index.json",
    "ledger": "paper-suite-ledger.json",
    "plan": "paper-suite-plan.json",
    "records": "paper-suite-long.json",
}
_ARTIFACT_ROLES = frozenset(
    (*_CORE_ARTIFACTS, "dependency", "evidence", "measurement", "request")
)
GROUP_FIELDS = (
    "rq",
    "table",
    "unit_id",
    "method",
    "condition",
    "scenario_id",
    "metric",
)


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha_json(value: object) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_json(path: Path) -> Any:
    def reject_duplicates(pairs: Sequence[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key in {path}: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> object:
        raise ValueError(f"non-finite number in {path}: {value}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicates,
        parse_constant=reject_constant,
    )


def _write_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_bytes(payload) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def _exact_keys(
    payload: Mapping[str, Any], expected: Sequence[str], name: str
) -> None:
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
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or "\x00" in value
    ):
        raise ValueError(f"{name} must be non-empty trimmed text")
    return value


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _relative_path(name: str, value: object) -> str:
    text = _require_text(name, value)
    path = PurePosixPath(text)
    if (
        path.is_absolute()
        or text != path.as_posix()
        or text in {".", ".."}
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise ValueError(f"{name} must be a normalized relative POSIX path")
    return text


def _finite_metrics(name: str, value: object) -> Dict[str, float]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{name} must be a non-empty metric object")
    metrics: Dict[str, float] = {}
    for raw_metric, raw_value in value.items():
        metric = _require_text(f"{name} metric", raw_metric)
        if (
            isinstance(raw_value, bool)
            or not isinstance(raw_value, (int, float))
            or not math.isfinite(float(raw_value))
        ):
            raise ValueError(f"{name}.{metric} must be finite")
        metrics[metric] = float(raw_value)
    return dict(sorted(metrics.items()))


def _canonical_file_required(path: Path, payload: object, name: str) -> None:
    if path.read_bytes() != _canonical_bytes(payload) + b"\n":
        raise ValueError(f"{name} must use canonical JSON encoding")


def _artifact_row(path: Path, root: Path, role: str) -> Dict[str, object]:
    if role not in _ARTIFACT_ROLES:
        raise ValueError(f"unsupported bundle artifact role: {role}")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"bundle artifact must be a regular file: {path}")
    try:
        relative = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"bundle artifact escapes its root: {path}") from error
    return {
        "bytes": path.stat().st_size,
        "path": relative,
        "role": role,
        "sha256": _sha_file(path),
    }


def _copy_once(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"bundle source must be a regular file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if (
            destination.is_symlink()
            or not destination.is_file()
            or _sha_file(destination) != _sha_file(source)
        ):
            raise ValueError(f"bundle destination collision: {destination}")
        return
    shutil.copyfile(source, destination)


def _workspace_regular_file(root: Path, relative: str, name: str) -> Path:
    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{name} cannot traverse a symbolic link")
    if not current.is_file():
        raise ValueError(f"{name} must be a regular workspace file")
    resolved = current.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"{name} escapes its workspace") from error
    return resolved


def _bound_dependency(
    value: object, name: str
) -> Tuple[Path, str, int]:
    """Resolve and byte-verify one REQUEST v3 three-field file binding."""

    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    _exact_keys(value, ("bytes", "path", "sha256"), name)
    byte_count = value["bytes"]
    if (
        isinstance(byte_count, bool)
        or not isinstance(byte_count, int)
        or byte_count < 0
    ):
        raise ValueError(f"{name}.bytes must be a non-negative integer")
    source = Path(_require_text(f"{name}.path", value["path"]))
    if not source.is_absolute():
        raise ValueError(f"{name}.path must be absolute")
    current = Path(source.anchor)
    for part in source.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{name}.path cannot traverse a symbolic link")
    if not source.is_file():
        raise ValueError(f"{name}.path must be an existing regular file")
    resolved = source.resolve()
    digest = _require_sha256(f"{name}.sha256", value["sha256"])
    if resolved.stat().st_size != byte_count or _sha_file(resolved) != digest:
        raise ValueError(f"{name} bytes differ from its binding")
    return resolved, digest, byte_count


def _declared_dependency_digest(value: object, name: str) -> str:
    """Validate a bundled request binding without opening its original path."""

    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    _exact_keys(value, ("bytes", "path", "sha256"), name)
    byte_count = value["bytes"]
    if (
        isinstance(byte_count, bool)
        or not isinstance(byte_count, int)
        or byte_count < 0
    ):
        raise ValueError(f"{name}.bytes must be a non-negative integer")
    path = Path(_require_text(f"{name}.path", value["path"]))
    if not path.is_absolute():
        raise ValueError(f"{name}.path must be absolute")
    return _require_sha256(f"{name}.sha256", value["sha256"])


def _declared_environment_snapshot(
    measurement: Mapping[str, Any], name: str
) -> Tuple[str, str]:
    value = measurement.get("environment_snapshot")
    if not isinstance(value, Mapping):
        raise TypeError(f"{name}.environment_snapshot must be an object")
    _exact_keys(
        value,
        ("file", "snapshot_sha256"),
        f"{name}.environment_snapshot",
    )
    file_sha256 = _declared_dependency_digest(
        value["file"], f"{name}.environment_snapshot.file"
    )
    snapshot_sha256 = _require_sha256(
        f"{name}.environment_snapshot.snapshot_sha256",
        value["snapshot_sha256"],
    )
    return file_sha256, snapshot_sha256


def _request_dependency_bindings(
    request: object, name: str
) -> Tuple[Tuple[str, Mapping[str, Any]], ...]:
    """Return every file binding referenced by one canonical REQUEST v3."""

    if not isinstance(request, Mapping):
        raise TypeError(f"{name} must be a JSON object")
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
        name,
    )
    if request["protocol"] != "attackweaver.paper-cell-command.v3":
        raise ValueError(f"{name} must use REQUEST v3")
    rows = []
    assets = request["assets"]
    if not isinstance(assets, Mapping) or not assets:
        raise ValueError(f"{name}.assets must be a non-empty object")
    for raw_asset_name, binding in sorted(assets.items()):
        asset_name = _require_text(f"{name} asset name", raw_asset_name)
        if not isinstance(binding, Mapping):
            raise TypeError(f"{name}.assets[{asset_name!r}] must be an object")
        rows.append((f"assets[{asset_name!r}]", binding))
    for field in ("assets_manifest", "routing_manifest"):
        binding = request[field]
        if not isinstance(binding, Mapping):
            raise TypeError(f"{name}.{field} must be an object")
        rows.append((field, binding))
    command_files = request["command_files"]
    if not isinstance(command_files, Mapping) or "0" not in command_files:
        raise ValueError(f"{name}.command_files must bind executable index 0")
    for raw_index, binding in sorted(
        command_files.items(), key=lambda row: str(row[0])
    ):
        index = _require_text(f"{name} command file index", raw_index)
        if not index.isdigit() or not isinstance(binding, Mapping):
            raise ValueError(f"{name}.command_files has an invalid binding")
        rows.append((f"command_files[{index}]", binding))
    return tuple(rows)


def _copy_request_dependencies(
    request: object,
    *,
    request_name: str,
    bundle_root: Path,
    roles: Dict[str, str],
    relocated: Dict[str, Path],
) -> Tuple[str, ...]:
    digests = set()
    for binding_name, binding in _request_dependency_bindings(
        request, request_name
    ):
        source, digest, _ = _bound_dependency(
            binding, f"{request_name}.{binding_name}"
        )
        relative = f"dependencies/sha256/{digest}"
        destination = bundle_root / relative
        _copy_once(source, destination)
        previous_role = roles.setdefault(relative, "dependency")
        if previous_role != "dependency":
            raise ValueError(f"bundle path has conflicting roles: {relative}")
        previous = relocated.setdefault(digest, destination.resolve())
        if previous != destination.resolve():
            raise ValueError("one dependency digest maps to multiple bundle files")
        digests.add(digest)
    return tuple(sorted(digests))


def _producer_dependency_bindings(
    evidence: object, name: str
) -> Tuple[Tuple[str, str, str], ...]:
    """Return the manifest and every source bound by producer provenance.

    Producer outputs are created after REQUEST v3 is sealed, so they cannot be
    request assets without introducing a hash cycle.  Their own provenance is
    therefore an independent dependency closure that must travel with the
    portable bundle and be re-opened by the repository producer verifier.
    """

    if not isinstance(evidence, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    provenance = evidence.get("producer_provenance")
    if not isinstance(provenance, Mapping):
        raise TypeError(f"{name}.producer_provenance must be an object")
    _exact_keys(
        provenance,
        ("manifest_file_sha256", "manifest_path", "manifest_sha256", "sources"),
        f"{name}.producer_provenance",
    )
    manifest_path = Path(
        _require_text(
            f"{name}.producer_provenance.manifest_path",
            provenance["manifest_path"],
        )
    )
    if not manifest_path.is_absolute():
        raise ValueError(f"{name} producer manifest path must be absolute")
    manifest_digest = _require_sha256(
        f"{name}.producer_provenance.manifest_file_sha256",
        provenance["manifest_file_sha256"],
    )
    _require_sha256(
        f"{name}.producer_provenance.manifest_sha256",
        provenance["manifest_sha256"],
    )
    raw_sources = provenance["sources"]
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError(f"{name} producer sources must be a non-empty array")
    rows = [("producer_manifest", str(manifest_path), manifest_digest)]
    seen_roles = set()
    ordered = []
    for index, raw in enumerate(raw_sources):
        if not isinstance(raw, Mapping):
            raise TypeError(f"{name} producer source {index} must be an object")
        _exact_keys(
            raw,
            ("file_sha256", "path", "role"),
            f"{name} producer source {index}",
        )
        role = _require_text(f"{name} producer source {index} role", raw["role"])
        if role in seen_roles:
            raise ValueError(f"{name} producer source roles must be unique")
        seen_roles.add(role)
        source_path = Path(
            _require_text(f"{name} producer source {index} path", raw["path"])
        )
        if not source_path.is_absolute():
            raise ValueError(f"{name} producer source paths must be absolute")
        digest = _require_sha256(
            f"{name} producer source {index} SHA-256", raw["file_sha256"]
        )
        ordered.append((role, str(source_path), digest))
    if ordered != sorted(ordered, key=lambda row: (row[0], row[1], row[2])):
        raise ValueError(f"{name} producer sources must use stable sorted order")
    rows.extend(ordered)
    return tuple(rows)


def _copy_producer_dependencies(
    evidence: object,
    *,
    evidence_name: str,
    bundle_root: Path,
    roles: Dict[str, str],
    relocated: Dict[str, Path],
) -> Tuple[str, ...]:
    digests = set()
    for role, path_text, digest in _producer_dependency_bindings(
        evidence, evidence_name
    ):
        source = Path(path_text)
        # Reuse the same no-symlink, stable-byte boundary as REQUEST files.
        source, verified_digest, _ = _bound_dependency(
            {
                "bytes": source.stat().st_size if source.is_file() else -1,
                "path": path_text,
                "sha256": digest,
            },
            f"{evidence_name}.{role}",
        )
        if verified_digest != digest:  # pragma: no cover - helper already checks
            raise ValueError("producer dependency digest changed")
        relative = f"dependencies/sha256/{digest}"
        destination = bundle_root / relative
        _copy_once(source, destination)
        previous_role = roles.setdefault(relative, "dependency")
        if previous_role != "dependency":
            raise ValueError(f"bundle path has conflicting roles: {relative}")
        previous = relocated.setdefault(digest, destination.resolve())
        if previous != destination.resolve():
            raise ValueError("one producer digest maps to multiple bundle files")
        digests.add(digest)
    return tuple(sorted(digests))


def _portable_specs(plan: PaperSuitePlan) -> Tuple[PaperSuiteRunSpec, ...]:
    return tuple(
        PaperSuiteRunSpec(
            point=point,
            plan_sha256=plan.plan_sha256,
            input_sha256=plan.input_sha256,
        )
        for point in plan.points
    )


def _aggregate_payload(rows: object, records_sha256: str) -> Dict[str, object]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("paper-suite long records must be a non-empty JSON array")
    groups: Dict[Tuple[object, ...], list] = {}
    plan_hashes = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"paper-suite record {index} must be an object")
        missing = set(GROUP_FIELDS).union({"seed", "value", "plan_sha256"}).difference(row)
        if missing:
            raise ValueError(f"paper-suite record {index} lacks {sorted(missing)}")
        seed = row["seed"]
        value = row["value"]
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"paper-suite record {index} seed must be an integer")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"paper-suite record {index} value must be finite")
        key = tuple(row[field] for field in GROUP_FIELDS)
        groups.setdefault(key, []).append((seed, float(value)))
        plan_hashes.add(row["plan_sha256"])
    if len(plan_hashes) != 1:
        raise ValueError("paper-suite records must bind one plan SHA-256")

    aggregates = []
    for key in sorted(groups, key=lambda value: tuple(str(item) for item in value)):
        observations = groups[key]
        seeds = [seed for seed, _ in observations]
        if tuple(sorted(seeds)) != PAPER_SEEDS:
            raise ValueError(
                "every paper-suite aggregate requires exactly seeds 2026-2030"
            )
        values = [value for _, value in observations]
        aggregate = dict(zip(GROUP_FIELDS, key))
        aggregate.update(
            {
                "mean": mean(values),
                "sample_std": stdev(values),
                "seeds": sorted(seeds),
                "values_by_seed": {
                    str(seed): value for seed, value in sorted(observations)
                },
            }
        )
        aggregates.append(aggregate)
    return {
        "aggregate_count": len(aggregates),
        "aggregates": aggregates,
        "format_version": AGGREGATE_VERSION,
        "plan_sha256": next(iter(plan_hashes)),
        "record_count": len(rows),
        "records_sha256": records_sha256,
    }


def aggregate_records(records_path: Path, output_path: Path) -> Mapping[str, object]:
    rows = _load_json(records_path)
    content = _aggregate_payload(rows, _sha_file(records_path))
    content["aggregate_sha256"] = _sha_json(content)
    _write_atomic(output_path, content)
    return content


def _verify_ledger_payload(
    payload: object,
    plan: PaperSuitePlan,
) -> Tuple[Tuple[PaperSuiteRunSpec, ...], Tuple[Mapping[str, Any], ...], str, str]:
    if not isinstance(payload, Mapping):
        raise TypeError("paper-suite ledger must be a JSON object")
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
    if payload["format_version"] != LEDGER_VERSION:
        raise ValueError("unsupported paper-suite ledger format_version")
    supplied_ledger_sha256 = _require_sha256(
        "ledger_sha256", payload["ledger_sha256"]
    )
    ledger_content = dict(payload)
    ledger_content.pop("ledger_sha256")
    if supplied_ledger_sha256 != _sha_json(ledger_content):
        raise ValueError("paper-suite ledger SHA-256 mismatch")
    specs = _portable_specs(plan)
    expected_spec_sha256 = [spec.spec_sha256 for spec in specs]
    if payload["plan_sha256"] != plan.plan_sha256:
        raise ValueError("paper-suite ledger plan SHA-256 mismatch")
    if payload["input_sha256"] != dict(plan.input_sha256):
        raise ValueError("paper-suite ledger input hashes mismatch")
    if payload["spec_sha256"] != expected_spec_sha256:
        raise ValueError("paper-suite ledger specification hashes mismatch")
    if payload["total_points"] != len(specs):
        raise ValueError("paper-suite ledger total_points mismatch")
    evaluator_id = _require_text("evaluator_id", payload["evaluator_id"])
    evaluator_sha256 = _require_sha256(
        "evaluator_sha256", payload["evaluator_sha256"]
    )
    raw_artifacts = payload["artifacts"]
    if not isinstance(raw_artifacts, list) or len(raw_artifacts) != len(specs):
        raise ValueError(
            "evidence bundle requires one completed ledger artifact for every plan point"
        )
    artifacts = []
    source_paths = set()
    for index, (raw, spec) in enumerate(zip(raw_artifacts, specs)):
        if not isinstance(raw, Mapping):
            raise TypeError(f"paper-suite ledger artifact {index} must be an object")
        _exact_keys(
            raw,
            (
                "metrics",
                "output_artifact_path",
                "output_artifact_sha256",
                "record_sha256",
                "run_id",
                "spec_sha256",
            ),
            f"paper-suite ledger artifact {index}",
        )
        record_sha256 = _require_sha256(
            f"ledger artifact {index} record_sha256", raw["record_sha256"]
        )
        record_content = dict(raw)
        record_content.pop("record_sha256")
        if record_sha256 != _sha_json(record_content):
            raise ValueError(
                f"paper-suite ledger artifact {index} record SHA-256 mismatch"
            )
        if raw["run_id"] != spec.point.run_id:
            raise ValueError(f"paper-suite ledger artifact {index} run_id mismatch")
        if raw["spec_sha256"] != spec.spec_sha256:
            raise ValueError(
                f"paper-suite ledger artifact {index} spec_sha256 mismatch"
            )
        metrics = _finite_metrics(f"ledger artifact {index} metrics", raw["metrics"])
        if set(metrics) != set(spec.point.metrics):
            raise ValueError(
                f"paper-suite ledger artifact {index} metric set differs from plan"
            )
        source_path = _require_text(
            f"ledger artifact {index} output path", raw["output_artifact_path"]
        )
        if not Path(source_path).is_absolute() or source_path in source_paths:
            raise ValueError(
                "source ledger measurement paths must be unique absolute paths"
            )
        source_paths.add(source_path)
        _require_sha256(
            f"ledger artifact {index} output SHA-256",
            raw["output_artifact_sha256"],
        )
        artifacts.append(raw)
    return specs, tuple(artifacts), evaluator_id, evaluator_sha256


def _expected_records(
    specs: Sequence[PaperSuiteRunSpec],
    artifacts: Sequence[Mapping[str, Any]],
    evaluator_id: str,
    evaluator_sha256: str,
) -> list:
    rows = []
    for spec, artifact in zip(specs, artifacts):
        point = spec.point
        metrics = _finite_metrics("ledger artifact metrics", artifact["metrics"])
        for metric in point.metrics:
            rows.append(
                {
                    "condition": point.condition,
                    "entrypoint": point.entrypoint,
                    "evaluator_id": evaluator_id,
                    "evaluator_sha256": evaluator_sha256,
                    "input_sha256": dict(spec.input_sha256),
                    "method": point.method,
                    "metric": metric,
                    "output_artifact_path": artifact["output_artifact_path"],
                    "output_artifact_sha256": artifact[
                        "output_artifact_sha256"
                    ],
                    "plan_sha256": spec.plan_sha256,
                    "record_sha256": artifact["record_sha256"],
                    "rq": point.rq,
                    "run_id": point.run_id,
                    "scenario_id": point.scenario_id,
                    "seed": point.seed,
                    "spec_sha256": spec.spec_sha256,
                    "table": point.table,
                    "unit_id": point.unit_id,
                    "value": metrics[metric],
                }
            )
    return rows


def _verify_records_and_aggregate(
    records: object,
    records_path: Path,
    aggregate: object,
    specs: Sequence[PaperSuiteRunSpec],
    artifacts: Sequence[Mapping[str, Any]],
    evaluator_id: str,
    evaluator_sha256: str,
) -> None:
    expected_records = _expected_records(
        specs, artifacts, evaluator_id, evaluator_sha256
    )
    if records != expected_records:
        raise ValueError(
            "long-form records do not exactly match plan-bound ledger artifacts"
        )
    if not isinstance(aggregate, Mapping):
        raise TypeError("paper-suite aggregate must be a JSON object")
    expected_aggregate = _aggregate_payload(records, _sha_file(records_path))
    expected_aggregate["aggregate_sha256"] = _sha_json(expected_aggregate)
    if dict(aggregate) != expected_aggregate:
        raise ValueError(
            "paper-suite aggregate does not exactly match verified long-form records"
        )


def _load_measurement_dependencies(
    measurement_path: Path,
    expected_sha256: str,
) -> Tuple[Mapping[str, Any], Path, str, Path, str, str]:
    if measurement_path.is_symlink() or not measurement_path.is_file():
        raise ValueError(
            f"paper-cell measurement must be a regular file: {measurement_path}"
        )
    if _sha_file(measurement_path) != expected_sha256:
        raise ValueError("paper-cell measurement bytes do not match ledger SHA-256")
    measurement = _load_json(measurement_path)
    evidence_relative = _relative_path(
        "paper-cell evidence_path", measurement.get("evidence_path")
    )
    if measurement_path.parent.name != "measurements":
        raise ValueError("paper-cell measurement must reside in workspace/measurements")
    workspace_root = measurement_path.parent.parent.resolve()
    request_relative = _relative_path(
        "paper-cell request_path", measurement.get("request_path")
    )
    request_path = _workspace_regular_file(
        workspace_root, request_relative, "paper-cell request"
    )
    request_sha256 = _require_sha256(
        "paper-cell request_sha256", measurement.get("request_sha256")
    )
    request_file_sha256 = _sha_file(request_path)
    evidence_path = _workspace_regular_file(
        workspace_root, evidence_relative, "paper-cell evidence"
    )
    evidence_sha256 = _require_sha256(
        "paper-cell evidence_sha256", measurement.get("evidence_sha256")
    )
    if _sha_file(evidence_path) != evidence_sha256:
        raise ValueError("paper-cell evidence bytes do not match measurement SHA-256")
    return (
        measurement,
        evidence_path,
        evidence_sha256,
        request_path,
        request_sha256,
        request_file_sha256,
    )


def export_bundle(
    aggregate_path: Path,
    ledger_path: Path,
    records_path: Path,
    plan_path: Path,
    repository_root: Path,
    output_dir: Path,
) -> Mapping[str, object]:
    for path in (aggregate_path, ledger_path, records_path, plan_path):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"bundle input must be a regular file: {path}")
    aggregate = _load_json(aggregate_path)
    if not isinstance(aggregate, Mapping):
        raise ValueError("aggregate must be a JSON object")
    supplied = aggregate.get("aggregate_sha256")
    content = dict(aggregate)
    content.pop("aggregate_sha256", None)
    if supplied != _sha_json(content):
        raise ValueError("aggregate SHA-256 mismatch")
    if aggregate.get("records_sha256") != _sha_file(records_path):
        raise ValueError("aggregate is bound to different long-form records")

    plan = load_verified_paper_suite_plan(plan_path, repository_root)
    ledger = PaperSuiteLedger.load(ledger_path, plan)
    if ledger.plan_sha256 != aggregate.get("plan_sha256"):
        raise ValueError("ledger and aggregate use different plan SHA-256 values")
    if not ledger.completed:
        raise ValueError(
            "paper-suite ledger is not a complete "
            f"{PAPER_SUITE_POINT_COUNT:,}-point execution"
        )
    records = _load_json(records_path)
    if records != list(ledger.long_form_records()):
        raise ValueError("long-form records do not exactly match the verified ledger")
    expected_aggregate = _aggregate_payload(records, _sha_file(records_path))
    expected_aggregate["aggregate_sha256"] = _sha_json(expected_aggregate)
    if dict(aggregate) != expected_aggregate:
        raise ValueError("aggregate does not exactly match the verified long-form records")
    plan_payload = _load_json(plan_path)
    ledger_payload = _load_json(ledger_path)
    _canonical_file_required(plan_path, plan_payload, "paper-suite plan")
    _canonical_file_required(ledger_path, ledger_payload, "paper-suite ledger")
    _canonical_file_required(records_path, records, "paper-suite records")
    _canonical_file_required(aggregate_path, aggregate, "paper-suite aggregate")
    specs, source_artifacts, evaluator_id, evaluator_sha256 = (
        _verify_ledger_payload(ledger_payload, plan)
    )
    _verify_records_and_aggregate(
        records,
        records_path,
        aggregate,
        specs,
        source_artifacts,
        evaluator_id,
        evaluator_sha256,
    )
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"bundle output already exists: {output_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
    )
    try:
        sources = (
            (aggregate_path, _CORE_ARTIFACTS["aggregate"], "aggregate"),
            (ledger_path, _CORE_ARTIFACTS["ledger"], "ledger"),
            (plan_path, _CORE_ARTIFACTS["plan"], "plan"),
            (records_path, _CORE_ARTIFACTS["records"], "records"),
        )
        roles: Dict[str, str] = {}
        relocated_dependencies: Dict[str, Path] = {}
        for source, name, role in sources:
            destination = temporary / name
            shutil.copyfile(source, destination)
            roles[name] = role

        index_entries = []
        for ordinal, (spec, artifact) in enumerate(
            zip(specs, source_artifacts)
        ):
            source_measurement = Path(artifact["output_artifact_path"])
            measurement_sha256 = artifact["output_artifact_sha256"]
            (
                measurement,
                source_evidence,
                evidence_sha256,
                source_request,
                request_sha256,
                request_file_sha256,
            ) = _load_measurement_dependencies(
                source_measurement, measurement_sha256
            )
            request = _load_json(source_request)
            _canonical_file_required(
                source_request, request, f"paper-cell request {ordinal}"
            )
            request_dependency_sha256 = _copy_request_dependencies(
                request,
                request_name=f"paper-cell request {ordinal}",
                bundle_root=temporary,
                roles=roles,
                relocated=relocated_dependencies,
            )
            evidence = _load_json(source_evidence)
            _canonical_file_required(
                source_evidence, evidence, f"paper-cell evidence {ordinal}"
            )
            producer_dependency_sha256 = _copy_producer_dependencies(
                evidence,
                evidence_name=f"paper-cell evidence {ordinal}",
                bundle_root=temporary,
                roles=roles,
                relocated=relocated_dependencies,
            )
            environment_snapshot_file_sha256, environment_snapshot_sha256 = (
                _declared_environment_snapshot(
                    measurement, f"paper-cell measurement {ordinal}"
                )
            )
            if environment_snapshot_file_sha256 not in producer_dependency_sha256:
                raise ValueError(
                    "measured environment snapshot is absent from producer provenance"
                )
            evidence_relative = _relative_path(
                "paper-cell evidence_path", measurement["evidence_path"]
            )
            request_relative = _relative_path(
                "paper-cell request_path", measurement["request_path"]
            )
            measurement_relative = f"cells/measurements/{ordinal:06d}.json"
            evidence_bundle_relative = f"cells/{evidence_relative}"
            request_bundle_relative = f"cells/{request_relative}"
            _copy_once(source_evidence, temporary / evidence_bundle_relative)
            _copy_once(source_request, temporary / request_bundle_relative)
            _copy_once(source_measurement, temporary / measurement_relative)
            for relative, role in (
                (evidence_bundle_relative, "evidence"),
                (request_bundle_relative, "request"),
                (measurement_relative, "measurement"),
            ):
                previous_role = roles.setdefault(relative, role)
                if previous_role != role:
                    raise ValueError(
                        f"bundle path has conflicting roles: {relative}"
                    )
            copied_metrics = verify_paper_cell_measurement(
                spec,
                (temporary / measurement_relative).resolve(),
                measurement_sha256,
                relocated_dependencies=relocated_dependencies,
            )
            if dict(copied_metrics) != _finite_metrics(
                f"ledger artifact {ordinal} metrics", artifact["metrics"]
            ):
                raise ValueError(
                    f"copied paper-cell {ordinal} metrics differ from durable evidence"
                )
            index_entries.append(
                {
                    "evidence_path": evidence_bundle_relative,
                    "evidence_sha256": evidence_sha256,
                    "environment_snapshot_file_sha256": (
                        environment_snapshot_file_sha256
                    ),
                    "environment_snapshot_sha256": environment_snapshot_sha256,
                    "measurement_path": measurement_relative,
                    "measurement_sha256": measurement_sha256,
                    "ordinal": ordinal,
                    "producer_dependency_sha256": list(
                        producer_dependency_sha256
                    ),
                    "request_file_sha256": request_file_sha256,
                    "request_dependency_sha256": list(request_dependency_sha256),
                    "request_path": request_bundle_relative,
                    "request_sha256": request_sha256,
                    "run_id": spec.point.run_id,
                    "source_record_sha256": artifact["record_sha256"],
                    "spec_sha256": spec.spec_sha256,
                }
            )
        index: Dict[str, object] = {
            "entries": index_entries,
            "format_version": BUNDLE_INDEX_VERSION,
            "ledger_sha256": ledger_payload["ledger_sha256"],
            "plan_sha256": plan.plan_sha256,
        }
        index["index_sha256"] = _sha_json(index)
        index_path = temporary / _CORE_ARTIFACTS["index"]
        _write_atomic(index_path, index)
        roles[_CORE_ARTIFACTS["index"]] = "index"

        artifact_rows = [
            _artifact_row(temporary / relative, temporary, role)
            for relative, role in sorted(roles.items())
        ]
        manifest: Dict[str, object] = {
            "artifacts": artifact_rows,
            "format_version": BUNDLE_VERSION,
            "index_sha256": index["index_sha256"],
            "plan_sha256": plan.plan_sha256,
            "source_aggregate_sha256": aggregate["aggregate_sha256"],
            "source_ledger_sha256": ledger_payload["ledger_sha256"],
            "source_records_sha256": _sha_file(records_path),
        }
        manifest["bundle_sha256"] = _sha_json(manifest)
        _write_atomic(temporary / "manifest.json", manifest)
        verify_bundle(
            temporary,
            expected_bundle_sha256=manifest["bundle_sha256"],
        )
        os.replace(str(temporary), str(output_dir))
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _manifest_inventory(
    root: Path, manifest: Mapping[str, Any]
) -> Tuple[Mapping[str, Mapping[str, Any]], Mapping[str, str]]:
    raw_artifacts = manifest["artifacts"]
    if not isinstance(raw_artifacts, list) or not raw_artifacts:
        raise ValueError("bundle manifest artifacts must be a non-empty array")
    by_path: Dict[str, Mapping[str, Any]] = {}
    role_paths: Dict[str, str] = {}
    ordered_paths = []
    for index, row in enumerate(raw_artifacts):
        if not isinstance(row, Mapping):
            raise TypeError(f"bundle artifact {index} must be an object")
        _exact_keys(
            row,
            ("bytes", "path", "role", "sha256"),
            f"bundle artifact {index}",
        )
        relative = _relative_path(f"bundle artifact {index} path", row["path"])
        if relative == "manifest.json" or relative in by_path:
            raise ValueError("bundle artifact paths must be unique and omit manifest.json")
        role = _require_text(f"bundle artifact {index} role", row["role"])
        if role not in _ARTIFACT_ROLES:
            raise ValueError(f"unsupported bundle artifact role: {role}")
        if role in _CORE_ARTIFACTS:
            if role in role_paths or relative != _CORE_ARTIFACTS[role]:
                raise ValueError(f"bundle requires one canonical {role} artifact")
            role_paths[role] = relative
        byte_count = row["bytes"]
        if (
            isinstance(byte_count, bool)
            or not isinstance(byte_count, int)
            or byte_count < 0
        ):
            raise ValueError(f"bundle artifact {index} bytes is invalid")
        _require_sha256(f"bundle artifact {index} SHA-256", row["sha256"])
        by_path[relative] = row
        ordered_paths.append(relative)
    if ordered_paths != sorted(ordered_paths):
        raise ValueError("bundle manifest artifacts must be path-sorted")
    if set(role_paths) != set(_CORE_ARTIFACTS):
        raise ValueError("bundle manifest omits a required canonical artifact")

    actual_files = set()
    actual_directories = set()
    for child in root.rglob("*"):
        if child.is_symlink():
            raise ValueError(f"evidence bundle cannot contain symbolic links: {child}")
        relative = child.relative_to(root).as_posix()
        if child.is_dir():
            actual_directories.add(relative)
        elif child.is_file():
            actual_files.add(relative)
        else:
            raise ValueError(f"evidence bundle contains a non-file entry: {child}")
    expected_files = set(by_path).union({"manifest.json"})
    if actual_files != expected_files:
        raise ValueError(
            "evidence bundle file set differs from its manifest; "
            f"missing={sorted(expected_files - actual_files)}, "
            f"extra={sorted(actual_files - expected_files)}"
        )
    expected_directories = set()
    for relative in expected_files:
        parent = PurePosixPath(relative).parent
        while parent.as_posix() != ".":
            expected_directories.add(parent.as_posix())
            parent = parent.parent
    if actual_directories != expected_directories:
        raise ValueError(
            "evidence bundle directory set differs from its manifest; "
            f"missing={sorted(expected_directories - actual_directories)}, "
            f"extra={sorted(actual_directories - expected_directories)}"
        )
    for relative, row in by_path.items():
        path = root / relative
        try:
            path.resolve().relative_to(root)
        except ValueError as error:
            raise ValueError(f"bundle artifact escapes its root: {relative}") from error
        if path.stat().st_size != row["bytes"] or _sha_file(path) != row["sha256"]:
            raise ValueError(f"bundle artifact bytes differ from manifest: {relative}")
    return by_path, role_paths


def inspect_bundle(bundle_dir: Path) -> Mapping[str, object]:
    """Inspect internal consistency without asserting an external trust anchor.

    A successful inspection proves that the bundle is self-consistent.  It does
    not prove that the bundle is the one published or otherwise trusted by the
    caller; a fully rewritten bundle can be internally re-sealed.
    """

    supplied_root = Path(bundle_dir)
    if supplied_root.is_symlink() or not supplied_root.is_dir():
        raise ValueError("evidence bundle root must be a regular directory")
    root = supplied_root.resolve()
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("evidence bundle manifest is absent or linked")
    manifest = _load_json(manifest_path)
    if not isinstance(manifest, Mapping):
        raise TypeError("evidence bundle manifest must be a JSON object")
    _exact_keys(
        manifest,
        (
            "artifacts",
            "bundle_sha256",
            "format_version",
            "index_sha256",
            "plan_sha256",
            "source_aggregate_sha256",
            "source_ledger_sha256",
            "source_records_sha256",
        ),
        "evidence bundle manifest",
    )
    if manifest["format_version"] != BUNDLE_VERSION:
        raise ValueError("unsupported evidence bundle format_version")
    supplied_bundle_sha256 = _require_sha256(
        "bundle_sha256", manifest["bundle_sha256"]
    )
    manifest_content = dict(manifest)
    manifest_content.pop("bundle_sha256")
    if supplied_bundle_sha256 != _sha_json(manifest_content):
        raise ValueError("evidence bundle manifest SHA-256 mismatch")
    _canonical_file_required(manifest_path, manifest, "evidence bundle manifest")
    inventory, role_paths = _manifest_inventory(root, manifest)
    relocated_dependencies: Dict[str, Path] = {}
    for relative, row in inventory.items():
        if row["role"] != "dependency":
            continue
        digest = _require_sha256("bundle dependency SHA-256", row["sha256"])
        if relative != f"dependencies/sha256/{digest}":
            raise ValueError(
                "bundle dependencies must use their SHA-256 as the content address"
            )
        if digest in relocated_dependencies:
            raise ValueError("bundle dependency SHA-256 values must be unique")
        relocated_dependencies[digest] = (root / relative).resolve()
    if not relocated_dependencies:
        raise ValueError("evidence bundle must contain request-bound dependencies")

    plan_path = root / role_paths["plan"]
    ledger_path = root / role_paths["ledger"]
    records_path = root / role_paths["records"]
    aggregate_path = root / role_paths["aggregate"]
    index_path = root / role_paths["index"]
    plan_payload = _load_json(plan_path)
    if not isinstance(plan_payload, Mapping):
        raise TypeError("paper-suite plan must be a JSON object")
    plan = PaperSuitePlan.from_dict(plan_payload)
    if plan.plan_sha256 != manifest["plan_sha256"]:
        raise ValueError("bundle plan SHA-256 differs from manifest")
    ledger_payload = _load_json(ledger_path)
    specs, artifacts, evaluator_id, evaluator_sha256 = _verify_ledger_payload(
        ledger_payload, plan
    )
    if ledger_payload["ledger_sha256"] != manifest["source_ledger_sha256"]:
        raise ValueError("bundle ledger SHA-256 differs from manifest")
    records = _load_json(records_path)
    aggregate = _load_json(aggregate_path)
    if _sha_file(records_path) != manifest["source_records_sha256"]:
        raise ValueError("bundle records SHA-256 differs from manifest")
    if not isinstance(aggregate, Mapping) or aggregate.get(
        "aggregate_sha256"
    ) != manifest["source_aggregate_sha256"]:
        raise ValueError("bundle aggregate SHA-256 differs from manifest")
    for path, payload, name in (
        (plan_path, plan_payload, "paper-suite plan"),
        (ledger_path, ledger_payload, "paper-suite ledger"),
        (records_path, records, "paper-suite records"),
        (aggregate_path, aggregate, "paper-suite aggregate"),
    ):
        _canonical_file_required(path, payload, name)

    index = _load_json(index_path)
    if not isinstance(index, Mapping):
        raise TypeError("paper-suite evidence index must be a JSON object")
    _exact_keys(
        index,
        (
            "entries",
            "format_version",
            "index_sha256",
            "ledger_sha256",
            "plan_sha256",
        ),
        "paper-suite evidence index",
    )
    if index["format_version"] != BUNDLE_INDEX_VERSION:
        raise ValueError("unsupported paper-suite evidence index version")
    index_content = dict(index)
    supplied_index_sha256 = _require_sha256(
        "index_sha256", index_content.pop("index_sha256")
    )
    if supplied_index_sha256 != _sha_json(index_content):
        raise ValueError("paper-suite evidence index SHA-256 mismatch")
    if supplied_index_sha256 != manifest["index_sha256"]:
        raise ValueError("paper-suite evidence index differs from manifest")
    if (
        index["plan_sha256"] != plan.plan_sha256
        or index["ledger_sha256"] != ledger_payload["ledger_sha256"]
    ):
        raise ValueError("paper-suite evidence index uses a foreign plan or ledger")
    _canonical_file_required(index_path, index, "paper-suite evidence index")
    entries = index["entries"]
    if not isinstance(entries, list) or len(entries) != len(specs):
        raise ValueError("paper-suite evidence index must cover every plan point")
    measurement_paths = set()
    evidence_paths = set()
    request_paths = set()
    environment_snapshot_bindings = 0
    referenced_dependency_sha256 = set()
    for ordinal, (entry, spec, artifact) in enumerate(
        zip(entries, specs, artifacts)
    ):
        if not isinstance(entry, Mapping):
            raise TypeError(f"paper-suite evidence index entry {ordinal} must be an object")
        _exact_keys(
            entry,
            (
                "evidence_path",
                "evidence_sha256",
                "environment_snapshot_file_sha256",
                "environment_snapshot_sha256",
                "measurement_path",
                "measurement_sha256",
                "ordinal",
                "producer_dependency_sha256",
                "request_file_sha256",
                "request_dependency_sha256",
                "request_path",
                "request_sha256",
                "run_id",
                "source_record_sha256",
                "spec_sha256",
            ),
            f"paper-suite evidence index entry {ordinal}",
        )
        if entry["ordinal"] != ordinal:
            raise ValueError("paper-suite evidence index ordinal mismatch")
        if entry["run_id"] != spec.point.run_id:
            raise ValueError("paper-suite evidence index run_id mismatch")
        if entry["spec_sha256"] != spec.spec_sha256:
            raise ValueError("paper-suite evidence index spec_sha256 mismatch")
        if entry["source_record_sha256"] != artifact["record_sha256"]:
            raise ValueError("paper-suite evidence index record SHA-256 mismatch")
        measurement_relative = _relative_path(
            "indexed measurement path", entry["measurement_path"]
        )
        evidence_relative = _relative_path(
            "indexed evidence path", entry["evidence_path"]
        )
        request_relative = _relative_path(
            "indexed request path", entry["request_path"]
        )
        if not measurement_relative.startswith("cells/measurements/"):
            raise ValueError("indexed measurements must use cells/measurements/")
        if measurement_relative in measurement_paths:
            raise ValueError("indexed measurement paths must be unique")
        measurement_paths.add(measurement_relative)
        evidence_paths.add(evidence_relative)
        request_paths.add(request_relative)
        measurement_sha256 = _require_sha256(
            "indexed measurement SHA-256", entry["measurement_sha256"]
        )
        evidence_sha256 = _require_sha256(
            "indexed evidence SHA-256", entry["evidence_sha256"]
        )
        request_file_sha256 = _require_sha256(
            "indexed request file SHA-256", entry["request_file_sha256"]
        )
        request_sha256 = _require_sha256(
            "indexed request SHA-256", entry["request_sha256"]
        )
        environment_snapshot_file_sha256 = _require_sha256(
            "indexed environment snapshot file SHA-256",
            entry["environment_snapshot_file_sha256"],
        )
        environment_snapshot_sha256 = _require_sha256(
            "indexed environment snapshot semantic SHA-256",
            entry["environment_snapshot_sha256"],
        )
        if measurement_sha256 != artifact["output_artifact_sha256"]:
            raise ValueError("indexed measurement SHA-256 differs from ledger")
        for relative, role, digest in (
            (measurement_relative, "measurement", measurement_sha256),
            (evidence_relative, "evidence", evidence_sha256),
            (request_relative, "request", request_file_sha256),
        ):
            manifest_row = inventory.get(relative)
            if manifest_row is None or manifest_row["role"] != role:
                raise ValueError(f"indexed {role} is absent from bundle manifest")
            if manifest_row["sha256"] != digest:
                raise ValueError(f"indexed {role} SHA-256 differs from manifest")
        measurement_path = (root / measurement_relative).resolve()
        measurement = _load_json(measurement_path)
        if not isinstance(measurement, Mapping):
            raise TypeError("indexed measurement must be a JSON object")
        cell_root = measurement_path.parent.parent
        internal_evidence = _relative_path(
            "measurement evidence_path", measurement.get("evidence_path")
        )
        internal_request = _relative_path(
            "measurement request_path", measurement.get("request_path")
        )
        if (cell_root / internal_evidence).resolve() != (
            root / evidence_relative
        ).resolve():
            raise ValueError("portable evidence index mapping disagrees with measurement")
        if (cell_root / internal_request).resolve() != (
            root / request_relative
        ).resolve():
            raise ValueError("portable request index mapping disagrees with measurement")
        if measurement.get("evidence_sha256") != evidence_sha256:
            raise ValueError("measurement evidence SHA-256 differs from portable index")
        if measurement.get("request_sha256") != request_sha256:
            raise ValueError("measurement request SHA-256 differs from portable index")
        measured_snapshot_file_sha256, measured_snapshot_sha256 = (
            _declared_environment_snapshot(
                measurement, f"bundled paper-cell measurement {ordinal}"
            )
        )
        if (
            measured_snapshot_file_sha256 != environment_snapshot_file_sha256
            or measured_snapshot_sha256 != environment_snapshot_sha256
        ):
            raise ValueError(
                "measurement environment snapshot differs from portable index"
            )
        request_path = (root / request_relative).resolve()
        request = _load_json(request_path)
        _canonical_file_required(
            request_path, request, f"bundled paper-cell request {ordinal}"
        )
        request_dependencies = set()
        for binding_name, binding in _request_dependency_bindings(
            request, f"bundled paper-cell request {ordinal}"
        ):
            digest = _declared_dependency_digest(
                binding,
                f"bundled paper-cell request {ordinal}.{binding_name}",
            )
            if digest not in relocated_dependencies:
                raise ValueError(
                    "paper-cell request dependency is absent from the bundle"
                )
            request_dependencies.add(digest)
            referenced_dependency_sha256.add(digest)
        indexed_request_dependencies = entry["request_dependency_sha256"]
        if (
            not isinstance(indexed_request_dependencies, list)
            or indexed_request_dependencies != sorted(request_dependencies)
        ):
            raise ValueError(
                "indexed request dependency closure differs from the request"
            )

        evidence_path = (root / evidence_relative).resolve()
        evidence = _load_json(evidence_path)
        _canonical_file_required(
            evidence_path, evidence, f"bundled paper-cell evidence {ordinal}"
        )
        producer_dependencies = set()
        for _, _, digest in _producer_dependency_bindings(
            evidence, f"bundled paper-cell evidence {ordinal}"
        ):
            if digest not in relocated_dependencies:
                raise ValueError(
                    "paper-cell producer dependency is absent from the bundle"
                )
            producer_dependencies.add(digest)
            referenced_dependency_sha256.add(digest)
        indexed_producer_dependencies = entry["producer_dependency_sha256"]
        if (
            not isinstance(indexed_producer_dependencies, list)
            or indexed_producer_dependencies != sorted(producer_dependencies)
        ):
            raise ValueError(
                "indexed producer dependency closure differs from the evidence"
            )
        if environment_snapshot_file_sha256 not in producer_dependencies:
            raise ValueError(
                "environment snapshot is absent from producer dependency closure"
            )
        environment_snapshot_bindings += 1
        recomputed = verify_paper_cell_measurement(
            spec,
            measurement_path,
            measurement_sha256,
            relocated_dependencies=relocated_dependencies,
        )
        if dict(recomputed) != _finite_metrics(
            f"ledger artifact {ordinal} metrics", artifact["metrics"]
        ):
            raise ValueError(
                f"paper-cell {ordinal} metrics differ from bundled raw evidence"
            )
    manifest_measurements = {
        path for path, row in inventory.items() if row["role"] == "measurement"
    }
    manifest_evidence = {
        path for path, row in inventory.items() if row["role"] == "evidence"
    }
    manifest_requests = {
        path for path, row in inventory.items() if row["role"] == "request"
    }
    if manifest_measurements != measurement_paths:
        raise ValueError("bundle contains unindexed or missing measurement files")
    if manifest_evidence != evidence_paths:
        raise ValueError("bundle contains unindexed or missing evidence files")
    if manifest_requests != request_paths:
        raise ValueError("bundle contains unindexed or missing request files")
    if referenced_dependency_sha256 != set(relocated_dependencies):
        raise ValueError("bundle contains an unreferenced dependency")
    _verify_records_and_aggregate(
        records,
        records_path,
        aggregate,
        specs,
        artifacts,
        evaluator_id,
        evaluator_sha256,
    )
    return {
        "aggregate_count": aggregate["aggregate_count"],
        "bundle_sha256": supplied_bundle_sha256,
        "dependency_files": len(relocated_dependencies),
        "evidence_files": len(evidence_paths),
        "environment_snapshot_bindings": environment_snapshot_bindings,
        "format_version": BUNDLE_INSPECTION_VERSION,
        "inspection_scope": "internal_consistency_only",
        "inspected_runs": len(specs),
        "measurement_files": len(measurement_paths),
        "plan_sha256": plan.plan_sha256,
        "request_files": len(request_paths),
        "trusted": False,
    }


def verify_bundle(
    bundle_dir: Path,
    *,
    expected_bundle_sha256: str,
) -> Mapping[str, object]:
    """Verify a bundle against a caller-supplied external SHA-256 trust anchor."""

    expected = _require_sha256(
        "expected_bundle_sha256", expected_bundle_sha256
    )
    inspection = inspect_bundle(bundle_dir)
    supplied = inspection["bundle_sha256"]
    if supplied != expected:
        raise ValueError("evidence bundle differs from the trusted bundle SHA-256")
    return {
        "aggregate_count": inspection["aggregate_count"],
        "bundle_sha256": supplied,
        "dependency_files": inspection["dependency_files"],
        "evidence_files": inspection["evidence_files"],
        "environment_snapshot_bindings": inspection[
            "environment_snapshot_bindings"
        ],
        "format_version": BUNDLE_VERIFICATION_VERSION,
        "measurement_files": inspection["measurement_files"],
        "plan_sha256": inspection["plan_sha256"],
        "request_files": inspection["request_files"],
        "trust_anchor_sha256": expected,
        "verification_scope": "external_sha256_anchor",
        "verified_runs": inspection["inspected_runs"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--records", type=Path, required=True)
    aggregate.add_argument("--output", type=Path, required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--aggregate", type=Path, required=True)
    export.add_argument("--ledger", type=Path, required=True)
    export.add_argument("--records", type=Path, required=True)
    export.add_argument("--plan", type=Path, required=True)
    export.add_argument("--repository-root", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, required=True)
    inspect = subparsers.add_parser("inspect")
    inspect.add_argument("--bundle", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--bundle", type=Path, required=True)
    verify.add_argument("--expected-bundle-sha256", required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "aggregate":
            aggregate_records(args.records, args.output)
        elif args.command == "export":
            export_bundle(
                args.aggregate,
                args.ledger,
                args.records,
                args.plan,
                args.repository_root,
                args.output_dir,
            )
        elif args.command == "inspect":
            inspection = inspect_bundle(args.bundle)
            os.sys.stdout.write(
                _canonical_bytes(inspection).decode("utf-8") + "\n"
            )
        else:
            verification = verify_bundle(
                args.bundle,
                expected_bundle_sha256=args.expected_bundle_sha256,
            )
            os.sys.stdout.write(
                _canonical_bytes(verification).decode("utf-8") + "\n"
            )
        return 0
    except (OSError, TypeError, ValueError) as error:
        print(str(error), file=os.sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
