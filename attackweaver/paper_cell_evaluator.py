"""First-party routing and metric-reduction adapter for one paper-suite cell.

The adapter verifies plan-bound routing and assets, invokes exactly one
configured command without a shell, then accepts only raw, hash-bound evidence.
All planned metrics are recomputed inside this repository before a canonical
measurement artifact is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .environment_snapshot import (
    capture_environment_snapshot,
    environment_snapshot_variables,
    load_environment_snapshot_file,
    verify_environment_snapshot,
)
from .paper_cell_evidence import (
    MEASUREMENT_VERSION,
    REQUEST_VERSION,
    derive_paper_cell_metrics,
    verify_paper_cell_domain_output_closure,
)
from .paper_point_routing import build_first_party_routing
from .paper_suite import PaperSuitePlan, build_paper_suite_plan
from .paper_suite_runner import PaperSuiteRunSpec
from .raw_evidence_producer import verify_producer_provenance


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ROUTING_VERSION = "attackweaver.paper-cell-routing.v1"
_ASSET_VERSION = "attackweaver.paper-cell-assets.v1"
_REQUEST_PROTOCOL = REQUEST_VERSION
_MATCH_FIELDS = (
    "condition",
    "method",
    "rq",
    "scenario_id",
    "seed",
    "table",
    "unit_id",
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


def _assert_unlinked_path(path: Path, name: str, *, require_file: bool) -> Path:
    """Reject linked path components and return one absolute regular path.

    Resolving first and checking only the leaf silently accepts a linked parent.
    Paper-cell manifests, commands, and durable artifacts are trust anchors, so
    every component supplied to this process is checked before the bytes are
    opened.
    """

    candidate = path.expanduser()
    if not candidate.is_absolute():
        candidate = candidate.absolute()
    current = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{name} cannot traverse a symbolic link")
    if require_file and not candidate.is_file():
        raise ValueError(f"{name} must be an existing regular file")
    return candidate.resolve(strict=require_file)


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


def _load_object(path: Path, name: str) -> Mapping[str, Any]:
    source = _assert_unlinked_path(path, name, require_file=True)
    payload = _strict_json_loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must contain a JSON object")
    return payload


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> None:
    absolute = path.expanduser()
    if not absolute.is_absolute():
        absolute = absolute.absolute()
    current = Path(absolute.anchor)
    for part in absolute.parts[1:-1]:
        current = current / part
        if current.exists() and current.is_symlink():
            raise ValueError("paper-cell durable artifact cannot traverse a symbolic link")
    path = absolute
    if path.is_symlink():
        raise ValueError("paper-cell durable artifact cannot be a symbolic link")
    encoded = _canonical_bytes(payload) + b"\n"
    if path.exists():
        if not path.is_file():
            raise ValueError("paper-cell durable artifact must be a regular file")
        if path.read_bytes() == encoded:
            return
        raise ValueError("paper-cell durable artifact already contains different bytes")
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_unlinked_path(path.parent, "paper-cell artifact directory", require_file=False)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _resolve_bound_file(root: Path, value: object, digest: object, name: str) -> Path:
    relative = Path(_require_text(f"{name}.path", value))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{name}.path must be root-relative and traversal-free")
    resolved_root = root.resolve()
    path = resolved_root / relative
    expected = _require_sha256(f"{name}.sha256", digest)
    current = resolved_root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            resolved_path = current.resolve()
            try:
                resolved_path.relative_to(resolved_root)
            except ValueError as exc:
                raise ValueError(f"{name}.path escapes its configured root") from exc
            raise ValueError(f"{name}.path cannot traverse a symbolic link")
    if not path.is_file():
        raise ValueError(f"bound file is absent: {relative.as_posix()}")
    resolved_path = path.resolve()
    try:
        resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(f"{name}.path escapes its configured root") from exc
    if _sha256_file(resolved_path) != expected:
        raise ValueError(f"bound file SHA-256 mismatch: {relative.as_posix()}")
    return resolved_path


def _file_binding(path: Path, name: str) -> Mapping[str, object]:
    source = _assert_unlinked_path(path, name, require_file=True)
    return {
        "bytes": source.stat().st_size,
        "path": str(source),
        "sha256": _sha256_file(source),
    }


def _load_assets(
    path: Path, repository_root: Path, plan_sha256: str
) -> Tuple[Mapping[str, Mapping[str, str]], str]:
    source = _assert_unlinked_path(path, "paper-cell asset manifest", require_file=True)
    payload = _load_object(source, "paper-cell asset manifest")
    _exact_keys(payload, ("assets", "plan_sha256", "schema_version"), "asset manifest")
    if payload["schema_version"] != _ASSET_VERSION:
        raise ValueError("unsupported paper-cell asset schema_version")
    if payload["plan_sha256"] != plan_sha256:
        raise ValueError("paper-cell assets use a different plan SHA-256")
    rows = payload["assets"]
    if not isinstance(rows, Mapping) or not rows:
        raise ValueError("paper-cell assets must be a non-empty object")
    assets: Dict[str, Mapping[str, str]] = {}
    for raw_name, raw_row in rows.items():
        name = _require_text("asset name", raw_name)
        _exact_keys(raw_row, ("path", "sha256"), f"asset {name!r}")
        resolved = _resolve_bound_file(
            repository_root, raw_row["path"], raw_row["sha256"], f"asset {name!r}"
        )
        assets[name] = {
            "bytes": resolved.stat().st_size,
            "path": str(resolved),
            "sha256": raw_row["sha256"],
        }
    return assets, _sha256_file(source)


def _route_matches(match: Mapping[str, object], spec: PaperSuiteRunSpec) -> bool:
    point = spec.point.to_dict()
    return all(point[name] == value for name, value in match.items())


def _canonical_routing(
    payload: Mapping[str, Any], plan: PaperSuitePlan
) -> None:
    """Require byte-equivalent output of the first-party routing generator."""

    routes = payload.get("routes")
    if not isinstance(routes, list):
        raise ValueError("canonical routing routes must be an array")
    recipe_rows: Dict[str, Mapping[str, object]] = {}
    for route in routes:
        if not isinstance(route, Mapping):
            raise TypeError("canonical routing rows must be objects")
        command = route.get("command")
        match = route.get("match")
        if not isinstance(command, list) or len(command) != 6:
            raise ValueError("canonical route command has invalid arity")
        if command[1:5] != [
            "-m",
            "attackweaver.cli",
            "execute-paper-point",
            "--recipe-asset",
        ]:
            raise ValueError("canonical routes must invoke execute-paper-point exactly")
        if not isinstance(match, Mapping):
            raise TypeError("canonical route match must be an object")
        run_ids = [
            point.run_id
            for point in plan.points
            if all(getattr(point, name) == value for name, value in match.items())
        ]
        if len(run_ids) != 1:
            raise ValueError("canonical route does not select one exact plan point")
        recipe_rows[run_ids[0]] = {
            "asset_names": route.get("asset_names"),
            "recipe_asset": command[5],
            "timeout_seconds": route.get("timeout_seconds"),
        }
    index = {
        "format_version": "attackweaver.paper-point-recipe-index.v1",
        "plan_sha256": plan.plan_sha256,
        "recipes": recipe_rows,
    }
    if build_first_party_routing(plan, index) != payload:
        raise ValueError("routing manifest is not canonical generator output")


def _select_route(
    path: Path,
    spec: PaperSuiteRunSpec,
    *,
    canonical_plan: Optional[PaperSuitePlan] = None,
) -> Tuple[Mapping[str, Any], str]:
    source = _assert_unlinked_path(path, "paper-cell routing manifest", require_file=True)
    payload = _load_object(source, "paper-cell routing manifest")
    _exact_keys(
        payload, ("plan_sha256", "routes", "schema_version"), "routing manifest"
    )
    if payload["schema_version"] != _ROUTING_VERSION:
        raise ValueError("unsupported paper-cell routing schema_version")
    if payload["plan_sha256"] != spec.plan_sha256:
        raise ValueError("paper-cell routing uses a different plan SHA-256")
    if canonical_plan is not None:
        if canonical_plan.plan_sha256 != spec.plan_sha256:
            raise ValueError("paper-cell specification is outside the canonical plan")
        _canonical_routing(payload, canonical_plan)
    routes = payload["routes"]
    if not isinstance(routes, list) or not routes:
        raise ValueError("paper-cell routing requires at least one route")
    matches = []
    route_ids = set()
    for index, route in enumerate(routes):
        _exact_keys(
            route,
            ("asset_names", "command", "match", "route_id", "timeout_seconds"),
            f"route[{index}]",
        )
        route_id = _require_text(f"route[{index}].route_id", route["route_id"])
        if route_id in route_ids:
            raise ValueError("paper-cell route IDs must be unique")
        route_ids.add(route_id)
        match = route["match"]
        if not isinstance(match, Mapping) or any(
            name not in _MATCH_FIELDS for name in match
        ):
            raise ValueError(f"route {route_id!r} has unsupported match fields")
        if not match:
            raise ValueError(f"route {route_id!r} must constrain at least one field")
        command = route["command"]
        if (
            not isinstance(command, list)
            or not command
            or any(not isinstance(value, str) or not value for value in command)
        ):
            raise ValueError(
                f"route {route_id!r} command must be a non-empty argv array"
            )
        asset_names = route["asset_names"]
        if (
            not isinstance(asset_names, list)
            or not asset_names
            or any(not isinstance(value, str) or not value for value in asset_names)
            or len(set(asset_names)) != len(asset_names)
        ):
            raise ValueError(f"route {route_id!r} asset_names must be unique text")
        timeout = route["timeout_seconds"]
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(float(timeout))
            or timeout <= 0
        ):
            raise ValueError(f"route {route_id!r} timeout_seconds must be positive")
        if _route_matches(match, spec):
            matches.append(route)
    if len(matches) != 1:
        raise ValueError(
            f"paper-cell routing must select exactly one route; matches={len(matches)}"
        )
    return matches[0], _sha256_file(source)


def _resolve_command(
    command: Sequence[str], repository_root: Path, *, extension_mode: bool = False
) -> Tuple[Tuple[str, ...], Mapping[str, Mapping[str, object]]]:
    effective = list(command)
    first = Path(effective[0]).expanduser()
    if not first.is_absolute():
        repository_candidate = repository_root / first
        if repository_candidate.is_file():
            first = repository_candidate
        else:
            located = shutil.which(effective[0])
            if located is None:
                raise ValueError(
                    f"paper-cell executable is not available: {effective[0]}"
                )
            first = Path(located)
    # Interpreter launchers are commonly symlinks.  Execute and bind the final
    # target bytes instead of trusting the mutable launcher path.
    first = _assert_unlinked_path(
        first.resolve(strict=True), "paper-cell executable", require_file=True
    )
    effective[0] = str(first)

    bindings: Dict[str, Mapping[str, object]] = {}
    for index, value in enumerate(effective):
        candidate = Path(value).expanduser()
        if not candidate.is_absolute():
            candidate = repository_root / candidate
        if not candidate.is_file():
            continue
        binding = _file_binding(candidate, f"paper-cell command argument {index}")
        effective[index] = str(binding["path"])
        bindings[str(index)] = binding
    if "0" not in bindings:
        raise ValueError("paper-cell executable bytes must be hash-bound")
    if not extension_mode:
        expected = (
            str(Path(sys.executable).resolve()),
            "-m",
            "attackweaver.cli",
            "execute-paper-point",
            "--recipe-asset",
            effective[5] if len(effective) == 6 else "",
        )
        if tuple(effective) != expected:
            raise ValueError(
                "canonical paper cells require the exact execute-paper-point command"
            )
    return tuple(effective), bindings


def _environment_hashes(environment: Mapping[str, str]) -> Mapping[str, str]:
    return {
        name: hashlib.sha256(value.encode("utf-8")).hexdigest()
        for name, value in sorted(environment.items())
    }


def _verify_producer_environment_snapshot(
    provenance: Mapping[str, object],
    *,
    snapshot_path: Path,
    snapshot_file_sha256: str,
) -> None:
    sources = provenance.get("sources")
    if not isinstance(sources, tuple):
        raise ValueError("producer provenance sources are invalid")
    matches = [
        row
        for row in sources
        if isinstance(row, Mapping) and row.get("role") == "environment_snapshot"
    ]
    if len(matches) != 1:
        raise ValueError(
            "cell evidence must bind exactly one producer environment snapshot"
        )
    source = matches[0]
    if (
        source.get("path") != str(snapshot_path.resolve())
        or source.get("file_sha256") != snapshot_file_sha256
    ):
        raise ValueError(
            "cell producer environment snapshot differs from the measured snapshot"
        )


def evaluate_one(
    spec: PaperSuiteRunSpec,
    *,
    routing_path: Path,
    assets_path: Path,
    repository_root: Path,
    asset_root: Optional[Path] = None,
    extension_mode: bool = False,
) -> Mapping[str, object]:
    repository_root = _assert_unlinked_path(
        repository_root, "repository root", require_file=False
    )
    resolved_asset_root = (
        repository_root
        if asset_root is None
        else _assert_unlinked_path(asset_root, "asset root", require_file=False)
    )
    resolved_routing_path = _assert_unlinked_path(
        routing_path, "paper-cell routing manifest", require_file=True
    )
    resolved_assets_path = _assert_unlinked_path(
        assets_path, "paper-cell asset manifest", require_file=True
    )
    canonical_plan = (
        None if extension_mode else build_paper_suite_plan(repository_root)
    )
    route, routing_sha256 = _select_route(
        resolved_routing_path, spec, canonical_plan=canonical_plan
    )
    assets, assets_sha256 = _load_assets(
        resolved_assets_path, resolved_asset_root, spec.plan_sha256
    )
    selected = {}
    for name in route["asset_names"]:
        if name not in assets:
            raise ValueError(f"route refers to undeclared asset: {name}")
        selected[name] = assets[name]
    command, command_files = _resolve_command(
        route["command"], repository_root, extension_mode=extension_mode
    )
    environment_snapshot = capture_environment_snapshot()
    snapshot_output = (
        resolved_asset_root
        / "environment-snapshots"
        / f"{spec.point.run_id}.json"
    )
    _write_json_atomic(snapshot_output, environment_snapshot.to_dict())
    snapshot_file_sha256 = _sha256_file(snapshot_output)
    snapshot_file_binding = _file_binding(
        snapshot_output, "paper-cell environment snapshot"
    )
    execution_environment = dict(os.environ)
    execution_environment.update(
        environment_snapshot_variables(
            snapshot_output,
            environment_snapshot,
            snapshot_file_sha256,
        )
    )
    timeout_seconds = float(route["timeout_seconds"])
    request = {
        "assets": selected,
        "assets_manifest": _file_binding(
            resolved_assets_path, "paper-cell asset manifest"
        ),
        "command": list(command),
        "command_files": command_files,
        "cwd": str(repository_root),
        "environment_sha256": _environment_hashes(execution_environment),
        "protocol": _REQUEST_PROTOCOL,
        "route_id": route["route_id"],
        "routing_manifest": _file_binding(
            resolved_routing_path, "paper-cell routing manifest"
        ),
        "specification": spec.to_dict(),
        "timeout_seconds": timeout_seconds,
        "workspace_root": str(resolved_asset_root),
    }
    request_sha256 = _sha256_json(request)
    request_output = resolved_asset_root / "requests" / f"{spec.point.run_id}.json"
    _write_json_atomic(request_output, request)
    request_file_sha256 = _sha256_file(request_output)
    try:
        completed = subprocess.run(
            list(command),
            cwd=str(repository_root),
            env=execution_environment,
            input=_canonical_bytes(request).decode("utf-8") + "\n",
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"paper-cell command timed out for {spec.point.run_id}"
        ) from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(
            f"paper-cell command failed for {spec.point.run_id} with exit code "
            f"{completed.returncode}: {detail}"
        )
    verify_environment_snapshot(environment_snapshot)
    _, verified_snapshot_path, verified_snapshot_file_sha256 = (
        load_environment_snapshot_file(
            snapshot_output,
            expected_file_sha256=snapshot_file_sha256,
            expected_snapshot_sha256=environment_snapshot.snapshot_sha256,
        )
    )
    if (
        verified_snapshot_path != snapshot_output.resolve()
        or verified_snapshot_file_sha256 != snapshot_file_sha256
        or _file_binding(snapshot_output, "paper-cell environment snapshot")
        != snapshot_file_binding
    ):
        raise ValueError("paper-cell environment snapshot changed during execution")
    result = _strict_json_loads(completed.stdout)
    _exact_keys(result, ("evidence_path", "evidence_sha256"), "cell result")
    evidence_path = _resolve_bound_file(
        resolved_asset_root,
        result["evidence_path"],
        result["evidence_sha256"],
        "cell evidence artifact",
    )
    for name, binding in selected.items():
        if _sha256_file(Path(binding["path"])) != binding["sha256"]:
            raise ValueError(f"paper-cell command modified bound asset: {name}")
    if _sha256_file(request_output) != request_file_sha256:
        raise ValueError("paper-cell command modified its persisted request")
    post_route, post_routing_sha256 = _select_route(
        resolved_routing_path, spec, canonical_plan=canonical_plan
    )
    if post_route != route or post_routing_sha256 != routing_sha256:
        raise ValueError("paper-cell command modified the routing manifest")
    _, post_assets_sha256 = _load_assets(
        resolved_assets_path, resolved_asset_root, spec.plan_sha256
    )
    if post_assets_sha256 != assets_sha256:
        raise ValueError("paper-cell command modified the asset manifest")
    for binding in command_files.values():
        command_path = _assert_unlinked_path(
            Path(str(binding["path"])), "bound command file", require_file=True
        )
        if (
            command_path.stat().st_size != binding["bytes"]
            or _sha256_file(command_path) != binding["sha256"]
        ):
            raise ValueError("paper-cell command modified a bound command file")
    try:
        evidence = _strict_json_loads(evidence_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError("cell evidence artifact must be duplicate-free JSON") from exc
    if not isinstance(evidence, Mapping):
        raise TypeError("cell evidence artifact must contain a JSON object")
    try:
        provenance = verify_producer_provenance(evidence)
    except (TypeError, ValueError) as exc:
        raise ValueError("cell evidence has invalid producer provenance") from exc
    _verify_producer_environment_snapshot(
        provenance,
        snapshot_path=snapshot_output,
        snapshot_file_sha256=snapshot_file_sha256,
    )
    domain_asset_name = evidence.get("domain_asset_name")
    if not isinstance(domain_asset_name, str) or domain_asset_name not in selected:
        raise ValueError("cell evidence must name a selected observation-domain asset")
    runtime_domain_outputs = verify_paper_cell_domain_output_closure(
        evidence,
        provenance,
        request_command=request["command"],
        request_asset_paths={
            name: str(binding["path"]) for name, binding in selected.items()
        },
        request_asset_sha256={
            name: str(binding["sha256"]) for name, binding in selected.items()
        },
        request_sha256=request_sha256,
        run_id=spec.point.run_id,
        spec_sha256=spec.spec_sha256,
    )
    if evidence.get("domain_output_id") is None:
        domain_binding = selected[domain_asset_name]
        domain_payload = _load_object(
            Path(domain_binding["path"]), "paper-cell observation domain"
        )
        if evidence.get("evaluation_domain") != domain_payload:
            raise ValueError("cell evidence embeds a different observation domain")
    normalized = dict(
        derive_paper_cell_metrics(
            spec,
            evidence,
            request_sha256=request_sha256,
            available_asset_sha256={
                name: binding["sha256"] for name, binding in selected.items()
            },
            verified_runtime_domain_outputs=runtime_domain_outputs,
            environment_snapshot_path=snapshot_output,
            environment_snapshot_file_sha256=snapshot_file_sha256,
        )
    )
    measurement = {
        "assets_manifest_sha256": assets_sha256,
        "evidence_path": evidence_path.relative_to(resolved_asset_root).as_posix(),
        "evidence_sha256": _sha256_file(evidence_path),
        "environment_snapshot": {
            "file": snapshot_file_binding,
            "snapshot_sha256": environment_snapshot.snapshot_sha256,
        },
        "format_version": MEASUREMENT_VERSION,
        "input_asset_sha256": {
            name: binding["sha256"] for name, binding in sorted(selected.items())
        },
        "metrics": normalized,
        "request_path": request_output.relative_to(resolved_asset_root).as_posix(),
        "request_sha256": request_sha256,
        "route_id": route["route_id"],
        "routing_manifest_sha256": routing_sha256,
        "run_id": spec.point.run_id,
        "spec_sha256": spec.spec_sha256,
    }
    output = resolved_asset_root / "measurements" / f"{spec.point.run_id}.json"
    resolved_output_parent = output.parent.resolve()
    try:
        resolved_output_parent.relative_to(resolved_asset_root)
    except ValueError as exc:
        raise ValueError(
            "paper-cell measurement directory escapes the workspace"
        ) from exc
    _write_json_atomic(output, measurement)
    return {
        "artifact_path": str(output.resolve()),
        "artifact_sha256": _sha256_file(output),
        "metrics": normalized,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="route and verify one measured AttackWeaver paper-suite cell"
    )
    parser.add_argument("--routing", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--repository-root",
        type=Path,
        default=Path("."),
        help="repository root used for routing and command execution",
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        help="root for manifest assets and output artifacts (defaults to repository root)",
    )
    parser.add_argument(
        "--extension-mode",
        action="store_true",
        help=(
            "allow a non-canonical external worker for development only; "
            "outputs are not eligible for release-ready paper evidence"
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        payload = _strict_json_loads(sys.stdin.read())
        if not isinstance(payload, Mapping):
            raise TypeError("paper-suite specification stdin must contain an object")
        spec = PaperSuiteRunSpec.from_dict(payload)
        result = evaluate_one(
            spec,
            routing_path=args.routing,
            assets_path=args.assets,
            repository_root=args.repository_root.resolve(),
            asset_root=(None if args.asset_root is None else args.asset_root.resolve()),
            extension_mode=args.extension_mode,
        )
        sys.stdout.write(_canonical_bytes(result).decode("utf-8") + "\n")
        return 0
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
