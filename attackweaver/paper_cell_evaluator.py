"""First-party routing adapter for one measured paper-suite cell.

The adapter reads a :class:`PaperSuiteRunSpec` from standard input, verifies
the plan-bound routing and asset manifests, invokes exactly one configured
measurement command without a shell, and accepts the result only after the
declared output artifact is byte-hash verified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from .paper_suite_runner import PaperSuiteRunSpec


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ROUTING_VERSION = "attackweaver.paper-cell-routing.v1"
_ASSET_VERSION = "attackweaver.paper-cell-assets.v1"
_REQUEST_PROTOCOL = "attackweaver.paper-cell-command.v1"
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    payload = _strict_json_loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must contain a JSON object")
    return payload


def _resolve_bound_file(root: Path, value: object, digest: object, name: str) -> Path:
    relative = Path(_require_text(f"{name}.path", value))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{name}.path must be root-relative and traversal-free")
    resolved_root = root.resolve()
    path = resolved_root / relative
    expected = _require_sha256(f"{name}.sha256", digest)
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


def _load_assets(
    path: Path, repository_root: Path, plan_sha256: str
) -> Tuple[Mapping[str, Mapping[str, str]], str]:
    payload = _load_object(path, "paper-cell asset manifest")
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
            "path": str(resolved),
            "sha256": raw_row["sha256"],
        }
    return assets, _sha256_json(payload)


def _route_matches(match: Mapping[str, object], spec: PaperSuiteRunSpec) -> bool:
    point = spec.point.to_dict()
    return all(point[name] == value for name, value in match.items())


def _select_route(
    path: Path, spec: PaperSuiteRunSpec
) -> Tuple[Mapping[str, Any], str]:
    payload = _load_object(path, "paper-cell routing manifest")
    _exact_keys(payload, ("plan_sha256", "routes", "schema_version"), "routing manifest")
    if payload["schema_version"] != _ROUTING_VERSION:
        raise ValueError("unsupported paper-cell routing schema_version")
    if payload["plan_sha256"] != spec.plan_sha256:
        raise ValueError("paper-cell routing uses a different plan SHA-256")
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
            raise ValueError(f"route {route_id!r} command must be a non-empty argv array")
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
    return matches[0], _sha256_json(payload)


def evaluate_one(
    spec: PaperSuiteRunSpec,
    *,
    routing_path: Path,
    assets_path: Path,
    repository_root: Path,
    asset_root: Optional[Path] = None,
) -> Mapping[str, object]:
    repository_root = repository_root.resolve()
    resolved_asset_root = (
        repository_root if asset_root is None else asset_root.resolve()
    )
    route, routing_sha256 = _select_route(routing_path, spec)
    assets, assets_sha256 = _load_assets(
        assets_path, resolved_asset_root, spec.plan_sha256
    )
    selected = {}
    for name in route["asset_names"]:
        if name not in assets:
            raise ValueError(f"route refers to undeclared asset: {name}")
        selected[name] = assets[name]
    command = list(route["command"])
    command_files = {}
    for index, value in enumerate(command):
        candidate = Path(value)
        if not candidate.is_absolute():
            candidate = repository_root / candidate
        if candidate.is_file():
            command_files[str(index)] = {
                "path": str(candidate),
                "sha256": _sha256_file(candidate),
            }
            command[index] = str(candidate)
    request = {
        "assets": selected,
        "assets_manifest_sha256": assets_sha256,
        "command_files": command_files,
        "protocol": _REQUEST_PROTOCOL,
        "route_id": route["route_id"],
        "routing_manifest_sha256": routing_sha256,
        "specification": spec.to_dict(),
    }
    try:
        completed = subprocess.run(
            command,
            cwd=str(repository_root),
            input=_canonical_bytes(request).decode("utf-8") + "\n",
            capture_output=True,
            text=True,
            check=False,
            timeout=float(route["timeout_seconds"]),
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
    result = _strict_json_loads(completed.stdout)
    _exact_keys(result, ("artifact_path", "artifact_sha256", "metrics"), "cell result")
    metrics = result["metrics"]
    if not isinstance(metrics, Mapping) or set(metrics) != set(spec.point.metrics):
        raise ValueError("paper-cell command metrics differ from the planned metrics")
    normalized = {}
    for name, value in metrics.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"paper-cell metric {name!r} must be finite")
        normalized[name] = float(value)
    output = _resolve_bound_file(
        resolved_asset_root,
        result["artifact_path"],
        result["artifact_sha256"],
        "cell result artifact",
    )
    return {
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
            asset_root=(
                None if args.asset_root is None else args.asset_root.resolve()
            ),
        )
        sys.stdout.write(_canonical_bytes(result).decode("utf-8") + "\n")
        return 0
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
