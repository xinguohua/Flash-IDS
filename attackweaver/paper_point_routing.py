"""Build complete paper-cell routing for the first-party point executor."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Mapping, Sequence, Tuple, Union

from .json_protocol import parse_strict_json_object
from .paper_suite import PaperSuitePlan


RECIPE_INDEX_VERSION = "attackweaver.paper-point-recipe-index.v1"
ROUTING_VERSION = "attackweaver.paper-cell-routing.v1"


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _read_object(path: Union[str, Path], name: str) -> Mapping[str, object]:
    source = Path(path).expanduser()
    if not source.is_absolute():
        source = source.resolve()
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"{name} must be a regular file")
    content = source.read_bytes()
    try:
        value = parse_strict_json_object(content.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"{name} must contain duplicate-free UTF-8 JSON") from exc
    if content != _canonical_bytes(value) + b"\n":
        raise ValueError(f"{name} must be canonical JSON plus newline")
    return value


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be non-empty trimmed text")
    return value


def _write_atomic(path: Union[str, Path], payload: Mapping[str, object]) -> None:
    target = Path(path).expanduser()
    if not target.is_absolute():
        target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError("routing output cannot be a symbolic link")
    content = _canonical_bytes(payload) + b"\n"
    descriptor = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            target.unlink()
        except OSError:
            pass
        raise


def build_first_party_routing(
    plan: PaperSuitePlan, recipe_index: Mapping[str, object]
) -> Mapping[str, object]:
    """Return one unambiguous first-party route for every plan point."""

    if set(recipe_index) != {"format_version", "plan_sha256", "recipes"}:
        raise ValueError("paper-point recipe index has invalid keys")
    if recipe_index["format_version"] != RECIPE_INDEX_VERSION:
        raise ValueError("unsupported paper-point recipe index format_version")
    if recipe_index["plan_sha256"] != plan.plan_sha256:
        raise ValueError("paper-point recipe index uses a different plan")
    recipes = recipe_index["recipes"]
    if not isinstance(recipes, Mapping):
        raise TypeError("paper-point recipe index recipes must be an object")
    expected_run_ids = {point.run_id for point in plan.points}
    if set(recipes) != expected_run_ids:
        raise ValueError("recipe index must cover every paper point exactly")
    routes = []
    for point in plan.points:
        row = recipes[point.run_id]
        if not isinstance(row, Mapping) or set(row) != {
            "asset_names",
            "recipe_asset",
            "timeout_seconds",
        }:
            raise ValueError(f"recipe index row {point.run_id!r} has invalid keys")
        recipe_asset = _text("recipe_asset", row["recipe_asset"])
        asset_names = row["asset_names"]
        if (
            not isinstance(asset_names, list)
            or not asset_names
            or any(not isinstance(name, str) or not name for name in asset_names)
            or len(asset_names) != len(set(asset_names))
            or recipe_asset not in asset_names
        ):
            raise ValueError("recipe index asset_names must be unique and include recipe")
        timeout = row["timeout_seconds"]
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or float(timeout) <= 0
        ):
            raise ValueError("recipe index timeout_seconds must be positive")
        routes.append(
            {
                "asset_names": list(asset_names),
                "command": [
                    sys.executable,
                    "-m",
                    "attackweaver.cli",
                    "execute-paper-point",
                    "--recipe-asset",
                    recipe_asset,
                ],
                "match": {
                    "condition": point.condition,
                    "method": point.method,
                    "rq": point.rq,
                    "scenario_id": point.scenario_id,
                    "seed": point.seed,
                    "table": point.table,
                    "unit_id": point.unit_id,
                },
                "route_id": f"first-party-{point.run_id}",
                "timeout_seconds": float(timeout),
            }
        )
    return {
        "plan_sha256": plan.plan_sha256,
        "routes": routes,
        "schema_version": ROUTING_VERSION,
    }


def write_first_party_routing(
    plan_path: Union[str, Path],
    recipe_index_path: Union[str, Path],
    output_path: Union[str, Path],
) -> Mapping[str, object]:
    plan_payload = _read_object(plan_path, "paper-suite plan")
    index_payload = _read_object(recipe_index_path, "paper-point recipe index")
    plan = PaperSuitePlan.from_dict(plan_payload)
    routing = build_first_party_routing(plan, index_payload)
    _write_atomic(output_path, routing)
    return routing


__all__ = [
    "RECIPE_INDEX_VERSION",
    "ROUTING_VERSION",
    "build_first_party_routing",
    "write_first_party_routing",
]
