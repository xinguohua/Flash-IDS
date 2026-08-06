#!/usr/bin/env python3
"""Aggregate five-seed paper-suite records and export a hash manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean, stdev
import tempfile
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


AGGREGATE_VERSION = "attackweaver.paper-suite-aggregate.v1"
BUNDLE_VERSION = "attackweaver.paper-reproduction-bundle.v1"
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


def _write_atomic(path: Path, payload: Mapping[str, object]) -> None:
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


def aggregate_records(records_path: Path, output_path: Path) -> Mapping[str, object]:
    rows = _load_json(records_path)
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
        if len(observations) != 5 or len(set(seeds)) != 5:
            raise ValueError(
                "every paper-suite aggregate requires exactly five distinct seeds"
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
    content: Dict[str, object] = {
        "aggregate_count": len(aggregates),
        "aggregates": aggregates,
        "format_version": AGGREGATE_VERSION,
        "plan_sha256": next(iter(plan_hashes)),
        "record_count": len(rows),
        "records_sha256": _sha_file(records_path),
    }
    content["aggregate_sha256"] = _sha_json(content)
    _write_atomic(output_path, content)
    return content


def export_bundle(
    aggregate_path: Path,
    ledger_path: Path,
    records_path: Path,
    output_dir: Path,
) -> Mapping[str, object]:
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
    for path in (aggregate_path, ledger_path, records_path):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"bundle input must be a regular file: {path}")
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError(f"bundle output already exists: {output_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=str(output_dir.parent))
    )
    try:
        sources = (
            (aggregate_path, "paper-suite-aggregate.json"),
            (ledger_path, "paper-suite-ledger.json"),
            (records_path, "paper-suite-long.json"),
        )
        artifacts = []
        for source, name in sources:
            destination = temporary / name
            shutil.copyfile(source, destination)
            artifacts.append(
                {
                    "bytes": destination.stat().st_size,
                    "path": name,
                    "sha256": _sha_file(destination),
                }
            )
        manifest: Dict[str, object] = {
            "artifacts": artifacts,
            "format_version": BUNDLE_VERSION,
            "source_aggregate_sha256": supplied,
        }
        manifest["bundle_sha256"] = _sha_json(manifest)
        _write_atomic(temporary / "manifest.json", manifest)
        os.replace(str(temporary), str(output_dir))
        return manifest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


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
    export.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "aggregate":
            aggregate_records(args.records, args.output)
        else:
            export_bundle(
                args.aggregate,
                args.ledger,
                args.records,
                args.output_dir,
            )
        return 0
    except (OSError, TypeError, ValueError) as error:
        print(str(error), file=os.sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
