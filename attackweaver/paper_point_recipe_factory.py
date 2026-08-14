"""Strict v2 recipe and asset-bundle factory for the complete paper plan.

The caller supplies one catalog of measured, content-addressed *input* files.
The factory owns all executable coordinates: it expands dataset cells into
scenario jobs, builds recipes, generates the repository source-tree binding,
and atomically publishes the recipe index, canonical routing, and evaluator
asset manifest.  Catalog rows cannot inject commands, outputs, or metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Set, Tuple, Union

from .benign_truth import load_benign_ground_truth
from .graph import GraphBuildConfig
from .json_protocol import parse_strict_json_object
from .observation_domain import load_observation_domain
from .paper_point_executor import EXECUTION_RECIPE_VERSION
from .paper_point_routing import RECIPE_INDEX_VERSION, build_first_party_routing
from .paper_suite import PaperRunPoint, PaperSuitePlan
from .paper_suite_runner import PaperSuiteRunSpec
from .paper_seed_training import validate_paper_seed_bundle
from .reproduction_workflow import (
    SourceTreeBinding,
    build_repository_source_tree_binding,
    verify_repository_source_tree,
)
from .scenario_evaluation import GroundTruthArtifact
from .scenario_registry import PAPER_SCENARIO_SPECS


ASSET_CATALOG_VERSION = "attackweaver.paper-point-asset-catalog.v2"
ASSET_LAYOUT_VERSION = "attackweaver.paper-point-asset-layout.v1"
ASSET_REQUIREMENTS_VERSION = "attackweaver.paper-point-asset-requirements.v1"
BUNDLE_MANIFEST_VERSION = "attackweaver.paper-point-recipe-bundle.v1"
PAPER_CELL_ASSETS_VERSION = "attackweaver.paper-cell-assets.v1"
GENERATED_SOURCE_TREE_ASSET = "generated:repository-source-tree"

# One place to update when the first-party CLI surface changes.  Recipes use
# these hooks; catalogs never name subcommands.
COMMAND_HOOKS: Mapping[str, str] = MappingProxyType(
    {
        "adapt_baseline": "adapt-baseline-prediction",
        "adapt_matcher": "adapt-matcher-prediction",
        "apply_camouflage": "apply-benign-camouflage",
        "apply_dilution": "apply-ioc-dilution",
        "explain_batch": "explain-split",
        "hunt": "hunt",
        "ingest_release": "ingest-release",
        "materialize_community_domain": "materialize-community-domain",
        "materialize_community_pairs": "materialize-community-pair-map",
        "merge_observation_domains": "merge-observation-domains",
        "predict_baseline": "predict-baseline",
        "predict_matcher": "predict-matcher",
    }
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_BASELINE_METHODS = frozenset(
    {"APT-CGLP", "DeepHunter", "IsoNet++", "Poirot", "ProvG-Searcher"}
)
_EXPLAINER_IDS = {
    "AttackWeaver": "attackweaver",
    "CGIB": "cgib",
    "GNNExplainer": "gnnexplainer",
    "PGExplainer": "pgexplainer",
}
_RQ4_FLAGS = {
    "gamma": "--gamma",
    "lambda": "--selection-weight",
    "max_depth": "--max-depth",
    "threshold": "--match-threshold",
    "top_k": "--top-k",
}
_SCENARIO_ORDER = {
    scenario_id: order
    for order, scenario_id, _name, _source, _family in PAPER_SCENARIO_SPECS
}
_SCENARIO_SOURCE = {
    scenario_id: source
    for _order, scenario_id, _name, source, _family in PAPER_SCENARIO_SPECS
}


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


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be non-empty trimmed text")
    if any(ord(character) < 32 for character in value):
        raise ValueError(f"{name} cannot contain control characters")
    return value


def _sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _positive_timeout(name: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _exact_keys(value: object, expected: Iterable[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    actual = set(value)
    required = set(expected)
    if actual != required:
        raise ValueError(
            f"invalid {name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )
    return value


def _normalized_relative_path(name: str, value: object) -> str:
    raw = _text(name, value)
    pure = PurePosixPath(raw)
    if (
        pure.is_absolute()
        or raw in {".", ".."}
        or "\\" in raw
        or "//" in raw
        or raw.endswith("/")
        or any(part in {"", ".", ".."} for part in pure.parts)
        or pure.as_posix() != raw
    ):
        raise ValueError(f"{name} must be a normalized traversal-free relative path")
    return raw


def _absolute_unlinked(path: Union[str, Path], name: str, *, directory: bool) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = candidate.absolute()
    current = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        current = current / part
        if current.exists() and current.is_symlink():
            raise ValueError(f"{name} cannot traverse a symbolic link")
    if candidate.is_symlink():
        raise ValueError(f"{name} cannot be a symbolic link")
    if directory:
        if not candidate.is_dir():
            raise ValueError(f"{name} must be an existing directory")
    elif not candidate.is_file():
        raise ValueError(f"{name} must be an existing regular file")
    return candidate.resolve()


def _read_canonical_object(path: Union[str, Path], name: str) -> Mapping[str, object]:
    source = _absolute_unlinked(path, name, directory=False)
    content = source.read_bytes()
    try:
        value = parse_strict_json_object(content.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"{name} must contain duplicate-free UTF-8 JSON") from exc
    if content != _canonical_bytes(value) + b"\n":
        raise ValueError(f"{name} must be canonical JSON plus newline")
    return value


def _create_canonical(path: Path, value: Mapping[str, object]) -> Mapping[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise ValueError(f"bundle output already exists: {path}")
    content = _canonical_bytes(value) + b"\n"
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
    return {
        "bytes": len(content),
        "path": path,
        "sha256": hashlib.sha256(content).hexdigest(),
    }


@dataclass(frozen=True)
class _MeasuredAsset:
    name: str
    relative_path: str
    path: Path
    sha256: str
    bytes: int
    identity: Tuple[int, int, int, int]


def _measure_catalog_assets(
    asset_root: Path, bindings: Mapping[str, Mapping[str, object]]
) -> Mapping[str, _MeasuredAsset]:
    measured: Dict[str, _MeasuredAsset] = {}
    identities: Dict[Tuple[int, int], str] = {}
    for name in sorted(bindings):
        raw = bindings[name]
        relative = str(raw["path"])
        path = asset_root.joinpath(*PurePosixPath(relative).parts)
        current = asset_root
        for part in PurePosixPath(relative).parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"catalog asset {name!r} traverses a symbolic link")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"catalog asset {name!r} is absent or not a regular file")
        before = path.stat()
        digest = _sha256_file(path)
        after = path.stat()
        first = (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        second = (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        if first != second or path.is_symlink():
            raise ValueError(f"catalog asset {name!r} changed while measured")
        if raw["bytes"] != after.st_size:
            raise ValueError(f"catalog asset {name!r} byte count mismatch")
        if raw["sha256"] != digest:
            raise ValueError(f"catalog asset {name!r} SHA-256 mismatch")
        inode = (after.st_dev, after.st_ino)
        if inode in identities:
            raise ValueError(
                f"duplicate asset aliases {identities[inode]!r} and {name!r} bind one file"
            )
        identities[inode] = name
        measured[name] = _MeasuredAsset(
            name=name,
            relative_path=relative,
            path=path.resolve(),
            sha256=digest,
            bytes=after.st_size,
            identity=second,
        )
    return MappingProxyType(measured)


def _verify_measured_assets(measured: Mapping[str, _MeasuredAsset]) -> None:
    for item in measured.values():
        if item.path.is_symlink() or not item.path.is_file():
            raise ValueError(f"catalog asset {item.name!r} changed after measurement")
        current = item.path.stat()
        identity = (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns)
        if identity != item.identity:
            raise ValueError(f"catalog asset {item.name!r} changed after measurement")


def _lit(value: object) -> Mapping[str, object]:
    return {"literal": str(value)}


def _asset(value: str) -> Mapping[str, object]:
    return {"asset": value}


def _output(value: str) -> Mapping[str, object]:
    return {"output": value}


def _point(value: str) -> Mapping[str, object]:
    return {"point": value}


def _out(path: str, role: str, scenario_id: Optional[str]) -> Mapping[str, object]:
    return {"path": path, "role": role, "scenario_id": scenario_id}


def _command(
    command_id: str,
    hook: str,
    arguments: Sequence[Mapping[str, object]],
    outputs: Mapping[str, Mapping[str, object]],
    source_tree: str,
    timeout: float,
) -> Mapping[str, object]:
    return {
        "arguments": list(arguments),
        "command_id": command_id,
        "outputs": dict(outputs),
        "source_asset": source_tree,
        "subcommand": COMMAND_HOOKS[hook],
        "timeout_seconds": timeout,
    }


def _source_scenarios(source: str) -> Tuple[str, ...]:
    return tuple(
        scenario_id
        for _order, scenario_id, _name, data_source, _family in PAPER_SCENARIO_SPECS
        if data_source == source
    )


def scenario_contract(point: PaperRunPoint) -> Mapping[str, object]:
    """Return the canonical scenario universe and its exact coverage rule."""

    if point.scenario_id is not None:
        return MappingProxyType(
            {"allowed_scenario_ids": (point.scenario_id,), "coverage": "exact"}
        )
    # Only RQ3/RQ4 dataset cells aggregate the canonical attack scenarios.
    # RQ1/RQ2 and stage-wise RQ5 use their paper unit as the single typed
    # observation domain (RQ2's reviewed edge labels are family-scoped).
    if point.rq == "RQ3" and point.unit_id == "all-26-paper-scenarios":
        allowed = tuple(row[1] for row in PAPER_SCENARIO_SPECS)
    elif point.rq == "RQ5" and point.unit_id == "OpTC-fixed-attack-scenario":
        allowed = _source_scenarios("OpTC")
    elif point.rq in {"RQ3", "RQ4", "RQ7"}:
        allowed = _source_scenarios(point.unit_id)
    else:
        allowed = (point.unit_id,)
    if not allowed:
        raise ValueError(f"paper point has no canonical scenario universe: {point.unit_id}")
    return MappingProxyType(
        {"allowed_scenario_ids": allowed, "coverage": "exact"}
    )


def _execution_kind(point: PaperRunPoint) -> str:
    if point.rq == "RQ2":
        return "matcher_explanation"
    if point.rq == "RQ1" and point.method == "AttackWeaver":
        return "matcher"
    if point.method in _BASELINE_METHODS and point.rq in {"RQ1", "RQ5", "RQ6"}:
        return "baseline"
    return "hunt"


def _remote_method(method: str) -> bool:
    return method == "AttackWeaver-GPT-4o-2024-11-20" or "zero_shot_gpt4o" in method


def _base_model_method(method: str) -> bool:
    return "zero_shot_qwen2.5_14b" in method


def _requires_pricing(point: PaperRunPoint) -> bool:
    return point.rq == "RQ6" and point.method.startswith("AttackWeaver-")


def _is_stage_only_volume(point: PaperRunPoint) -> bool:
    return point.rq == "RQ5" and point.condition.startswith(
        "audit-log-volume-gb="
    )


def _requires_runtime_community_domain(point: PaperRunPoint) -> bool:
    """Whether the executed event stream makes the test domain run-derived."""

    return point.rq in {"RQ3", "RQ4", "RQ7"}


def point_catalog_requirements(point: PaperRunPoint) -> Mapping[str, Tuple[str, ...]]:
    """Return exact point-level and per-scenario role names for catalog v2."""

    common: Set[str] = {"domain"}
    stage_only_volume = _is_stage_only_volume(point)
    scenario: Set[str] = set() if stage_only_volume else {"ground_truth"}
    kind = _execution_kind(point)
    if kind == "baseline":
        common.update(
            {"baseline_checkpoint", "baseline_manifest", "prediction_policy", "transe"}
        )
        if point.method == "APT-CGLP":
            common.add("report_embeddings")
        scenario.update({"pairs", "split"})
        if point.rq == "RQ6":
            # RQ6 baselines still execute graph-pair inference, but the
            # scenario sources used by every reconstruction method are bound
            # and verified as first-class provenance inputs.
            scenario.update(
                {"events", "query_artifact", "report"}
            )
    elif kind in {"matcher", "matcher_explanation"}:
        common.update({"matcher", "matcher_manifest", "prediction_policy", "transe"})
        scenario.update({"pairs", "split"})
        if kind == "matcher_explanation":
            common.update(
                {
                    "edge_labels",
                    "explainer_config",
                }
            )
    else:
        common.update({"matcher", "matcher_manifest", "transe"})
        if stage_only_volume:
            scenario.update({"query_artifact", "report"})
            common.update({"dataset_registry", "volume_slice", "volume_source"})
        else:
            scenario.update(
                {"ground_truth", "pairs", "query_artifact", "report", "split"}
            )
            scenario.add("events")
        if point.rq == "RQ5" and point.condition == "stage-wise-overhead":
            scenario.add("split")
        if _remote_method(point.method):
            common.add("remote_config")
        elif _base_model_method(point.method):
            common.add("base_model_config")
        else:
            common.add("adapter_manifest")
        if point.rq == "RQ3" and point.method != "full":
            common.add("ablation_registry")
        if point.rq == "RQ7" and "camouflage" in point.condition:
            scenario.update({"benign_events", "benign_ground_truth"})
    if _requires_pricing(point):
        common.update({"pricing", "pricing_source_document"})
    return MappingProxyType(
        {
            "point_roles": tuple(sorted(common)),
            "scenario_roles": tuple(sorted(scenario)),
        }
    )


def _role_map(value: object, name: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{name} must be a non-empty object")
    result: Dict[str, str] = {}
    for raw_role, raw_asset in value.items():
        role = _text(f"{name} role", raw_role)
        asset_name = _text(f"{name}[{role!r}]", raw_asset)
        if asset_name == GENERATED_SOURCE_TREE_ASSET or asset_name.startswith("recipe:"):
            raise ValueError(f"{name} cannot use a factory-reserved asset name")
        result[role] = asset_name
    if len(set(result.values())) != len(result):
        raise ValueError(f"{name} cannot alias one asset under multiple roles")
    return MappingProxyType(dict(sorted(result.items())))


def _normalize_point_entry(
    point: PaperRunPoint, value: object, name: str
) -> Mapping[str, object]:
    row = _exact_keys(value, ("assets", "scenario_jobs", "timeout_seconds"), name)
    common = _role_map(row["assets"], f"{name}.assets")
    raw_jobs = row["scenario_jobs"]
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ValueError(f"{name}.scenario_jobs must be a non-empty array")
    jobs = []
    seen = set()
    for index, raw_job in enumerate(raw_jobs):
        job = _exact_keys(
            raw_job,
            ("assets", "scenario_id"),
            f"{name}.scenario_jobs[{index}]",
        )
        scenario_id = _text(
            f"{name}.scenario_jobs[{index}].scenario_id", job["scenario_id"]
        )
        if scenario_id in seen:
            raise ValueError(f"{name}.scenario_jobs contains duplicate scenario IDs")
        seen.add(scenario_id)
        job_assets = _role_map(
            job["assets"], f"{name}.scenario_jobs[{index}].assets"
        )
        overlap = set(common.values()).intersection(job_assets.values())
        if overlap:
            raise ValueError(
                f"{name}.scenario_jobs[{index}] aliases point assets: {sorted(overlap)}"
            )
        jobs.append({"assets": job_assets, "scenario_id": scenario_id})

    contract = scenario_contract(point)
    allowed = tuple(contract["allowed_scenario_ids"])
    actual = {str(job["scenario_id"]) for job in jobs}
    if contract["coverage"] == "exact":
        if actual != set(allowed):
            raise ValueError(
                f"{name}.scenario_jobs must cover its canonical scenarios exactly; "
                f"missing={sorted(set(allowed) - actual)}, extra={sorted(actual - set(allowed))}"
            )
    elif len(actual) != 1 or not actual.issubset(set(allowed)):
        raise ValueError(f"{name}.scenario_jobs must select one canonical scenario")
    order = {scenario_id: index for index, scenario_id in enumerate(allowed)}
    jobs.sort(key=lambda job: order[str(job["scenario_id"])])

    requirements = point_catalog_requirements(point)
    expected_common = set(requirements["point_roles"])
    optional_pricing = {"pricing", "pricing_source_document"}
    if not _requires_pricing(point) and optional_pricing.issubset(common):
        expected_common.update(optional_pricing)
    if bool(optional_pricing.intersection(common)) != optional_pricing.issubset(common):
        raise ValueError(f"{name} must bind pricing and pricing_source_document together")
    if set(common) != expected_common:
        raise ValueError(
            f"{name}.assets has invalid roles; missing={sorted(expected_common - set(common))}, "
            f"extra={sorted(set(common) - expected_common)}"
        )
    expected_scenario = set(requirements["scenario_roles"])
    for index, job in enumerate(jobs):
        assets = job["assets"]
        assert isinstance(assets, Mapping)
        if set(assets) != expected_scenario:
            raise ValueError(
                f"{name}.scenario_jobs[{index}].assets has invalid roles; "
                f"missing={sorted(expected_scenario - set(assets))}, "
                f"extra={sorted(set(assets) - expected_scenario)}"
            )
    return MappingProxyType(
        {
            "assets": common,
            "scenario_jobs": tuple(jobs),
            "timeout_seconds": _positive_timeout(
                f"{name}.timeout_seconds", row["timeout_seconds"]
            ),
        }
    )


def _scenario_asset_signature(
    row: Mapping[str, object], roles: Optional[Iterable[str]] = None
) -> Tuple[Tuple[str, Tuple[Tuple[str, str], ...]], ...]:
    """Return scenario bindings by *global catalog asset name*.

    Role aliases are deliberately not sufficient for comparability: two
    points both having a role called ``events`` still differ if that role is
    bound to a different catalog asset.  This signature therefore records the
    role values after catalog normalization.
    """

    jobs = row["scenario_jobs"]
    assert isinstance(jobs, tuple)
    selected = None if roles is None else tuple(sorted(set(roles)))
    signature = []
    for job in jobs:
        assert isinstance(job, Mapping)
        assets = job["assets"]
        assert isinstance(assets, Mapping)
        names = tuple(sorted(assets)) if selected is None else selected
        missing = set(names) - set(assets)
        if missing:
            raise ValueError(
                "cross-point comparability invariant refers to absent scenario "
                f"roles: {sorted(missing)}"
            )
        signature.append(
            (
                str(job["scenario_id"]),
                tuple((name, str(assets[name])) for name in names),
            )
        )
    return tuple(signature)


def _common_asset_signature(
    row: Mapping[str, object], roles: Optional[Iterable[str]] = None
) -> Tuple[Tuple[str, str], ...]:
    assets = row["assets"]
    assert isinstance(assets, Mapping)
    names = tuple(sorted(assets)) if roles is None else tuple(sorted(set(roles)))
    missing = set(names) - set(assets)
    if missing:
        raise ValueError(
            "cross-point comparability invariant refers to absent point roles: "
            f"{sorted(missing)}"
        )
    return tuple((name, str(assets[name])) for name in names)


def _require_shared_signature(
    label: str,
    entries: Sequence[Tuple[PaperRunPoint, Mapping[str, object]]],
    *,
    common_roles: Optional[Iterable[str]],
    scenario_roles: Optional[Iterable[str]],
) -> None:
    if len(entries) < 2:
        return
    reference_point, reference_row = entries[0]
    common = _common_asset_signature(reference_row, common_roles)
    scenarios = _scenario_asset_signature(reference_row, scenario_roles)
    for point, row in entries[1:]:
        if _common_asset_signature(row, common_roles) != common:
            raise ValueError(
                f"{label} cross-point comparability invariant failed: point assets "
                f"differ between {reference_point.run_id!r} and {point.run_id!r}"
            )
        if _scenario_asset_signature(row, scenario_roles) != scenarios:
            raise ValueError(
                f"{label} cross-point comparability invariant failed: scenario "
                f"assets differ between {reference_point.run_id!r} and {point.run_id!r}"
            )


def _require_shared_optional_common_role(
    label: str,
    entries: Sequence[Tuple[PaperRunPoint, Mapping[str, object]]],
    role: str,
) -> None:
    applicable = []
    for point, row in entries:
        assets = row["assets"]
        assert isinstance(assets, Mapping)
        if role in assets:
            applicable.append((point, row))
    _require_shared_signature(
        label, applicable, common_roles=(role,), scenario_roles=()
    )


def _require_shared_optional_scenario_role(
    label: str,
    entries: Sequence[Tuple[PaperRunPoint, Mapping[str, object]]],
    role: str,
) -> None:
    applicable = []
    for point, row in entries:
        jobs = row["scenario_jobs"]
        assert isinstance(jobs, tuple)
        if jobs and all(role in job["assets"] for job in jobs):
            applicable.append((point, row))
    _require_shared_signature(
        label, applicable, common_roles=(), scenario_roles=(role,)
    )


def _validate_cross_point_comparability(
    plan: PaperSuitePlan, points: Mapping[str, Mapping[str, object]]
) -> None:
    """Fail closed when a paper comparison changes an uncontrolled input."""

    by_rq: Dict[str, list[Tuple[PaperRunPoint, Mapping[str, object]]]] = {}
    for point in plan.points:
        by_rq.setdefault(point.rq, []).append((point, points[point.run_id]))

    def grouped(
        rq: str, key
    ) -> Iterable[Tuple[object, list[Tuple[PaperRunPoint, Mapping[str, object]]]]]:
        result: Dict[object, list[Tuple[PaperRunPoint, Mapping[str, object]]]] = {}
        for entry in by_rq.get(rq, []):
            result.setdefault(key(entry[0]), []).append(entry)
        return result.items()

    for _key, entries in grouped("RQ1", lambda p: (p.unit_id, p.seed)):
        _require_shared_signature(
            "RQ1",
            entries,
            common_roles=("domain", "prediction_policy", "transe"),
            scenario_roles=("ground_truth", "pairs", "split"),
        )

    for _key, entries in grouped("RQ2", lambda p: (p.unit_id, p.seed)):
        _require_shared_signature(
            "RQ2",
            entries,
            common_roles=(
                "domain",
                "edge_labels",
                "matcher",
                "matcher_manifest",
                "prediction_policy",
                "transe",
            ),
            scenario_roles=("ground_truth", "pairs", "split"),
        )

    for _key, entries in grouped(
        "RQ3", lambda p: (p.table, p.unit_id, p.seed)
    ):
        _require_shared_signature(
            "RQ3",
            entries,
            common_roles=(
                "domain",
                "matcher",
                "matcher_manifest",
                "transe",
            ),
            scenario_roles=(
                "events",
                "ground_truth",
                "pairs",
                "query_artifact",
                "report",
                "split",
            ),
        )
        _require_shared_optional_common_role(
            "RQ3 local backend", entries, "adapter_manifest"
        )

    for _key, entries in grouped("RQ4", lambda p: (p.unit_id, p.seed)):
        _require_shared_signature(
            "RQ4", entries, common_roles=None, scenario_roles=None
        )

    stage_entries = [
        entry
        for entry in by_rq.get("RQ5", [])
        if entry[0].condition == "stage-wise-overhead"
    ]
    stage_groups: Dict[Tuple[str, int], list[Tuple[PaperRunPoint, Mapping[str, object]]]] = {}
    for entry in stage_entries:
        stage_groups.setdefault((entry[0].unit_id, entry[0].seed), []).append(entry)
    for entries in stage_groups.values():
        _require_shared_signature(
            "RQ5 stage-wise",
            entries,
            common_roles=("domain", "transe"),
            scenario_roles=("ground_truth", "pairs", "split"),
        )

    scale_entries = [
        entry
        for entry in by_rq.get("RQ5", [])
        if entry[0].condition.startswith("audit-log-volume-gb=")
    ]
    scale_groups: Dict[Tuple[str, int], list[Tuple[PaperRunPoint, Mapping[str, object]]]] = {}
    for entry in scale_entries:
        scale_groups.setdefault((entry[0].unit_id, entry[0].seed), []).append(entry)
    for entries in scale_groups.values():
        if len(entries) < 2:
            continue
        reference_assets = entries[0][1]["assets"]
        assert isinstance(reference_assets, Mapping)
        fixed_roles = tuple(
            sorted(set(reference_assets) - {"volume_slice", "volume_source"})
        )
        _require_shared_signature(
            "RQ5 scalability",
            entries,
            common_roles=fixed_roles,
            scenario_roles=None,
        )
        volume_bindings = []
        for _point, row in entries:
            assets = row["assets"]
            assert isinstance(assets, Mapping)
            if set(assets) - {"volume_slice", "volume_source"} != set(fixed_roles):
                raise ValueError(
                    "RQ5 scalability cross-point comparability invariant failed: "
                    "non-volume point roles differ"
                )
            volume_bindings.append(
                (str(assets["volume_slice"]), str(assets["volume_source"]))
            )
        if len(volume_bindings) != len(set(volume_bindings)):
            raise ValueError(
                "RQ5 scalability cross-point comparability invariant failed: "
                "each audit-log volume must bind its own source and slice"
            )

    for _key, entries in grouped("RQ6", lambda p: (p.unit_id, p.seed)):
        _require_shared_signature(
            "RQ6",
            entries,
            common_roles=("domain", "transe"),
            scenario_roles=(
                "events",
                "ground_truth",
                "pairs",
                "query_artifact",
                "report",
                "split",
            ),
        )

    for _key, entries in grouped("RQ7", lambda p: p.seed):
        _require_shared_signature(
            "RQ7",
            entries,
            common_roles=(
                "adapter_manifest",
                "domain",
                "matcher",
                "matcher_manifest",
                "transe",
            ),
            scenario_roles=(
                "events",
                "ground_truth",
                "pairs",
                "query_artifact",
                "report",
                "split",
            ),
        )
        camouflage = [entry for entry in entries if "camouflage" in entry[0].condition]
        _require_shared_signature(
            "RQ7 camouflage",
            camouflage,
            common_roles=(),
            scenario_roles=("benign_events", "benign_ground_truth"),
        )

    # Five-run statistics must repeatedly execute the same evaluation data.
    # Training checkpoints/manifests may be seed-specific, but changing the
    # label universe or raw scenario sources would turn seed variance into
    # dataset variance and invalidate the paper comparison.
    for _key, entries in grouped("RQ1", lambda p: p.unit_id):
        _require_shared_signature(
            "RQ1 cross-seed data",
            entries,
            common_roles=("domain", "prediction_policy"),
            scenario_roles=("ground_truth", "pairs", "split"),
        )

    for _key, entries in grouped("RQ2", lambda p: p.unit_id):
        _require_shared_signature(
            "RQ2 cross-seed data",
            entries,
            common_roles=("domain", "edge_labels", "prediction_policy"),
            scenario_roles=("ground_truth", "pairs", "split"),
        )

    for _key, entries in grouped("RQ3", lambda p: (p.table, p.unit_id)):
        _require_shared_signature(
            "RQ3 cross-seed data",
            entries,
            common_roles=("domain",),
            scenario_roles=(
                "events",
                "ground_truth",
                "pairs",
                "query_artifact",
                "report",
                "split",
            ),
        )

    for _key, entries in grouped("RQ4", lambda p: p.unit_id):
        _require_shared_signature(
            "RQ4 cross-seed data",
            entries,
            common_roles=("domain",),
            scenario_roles=(
                "events",
                "ground_truth",
                "pairs",
                "query_artifact",
                "report",
                "split",
            ),
        )

    if stage_entries:
        stage_cross_seed: Dict[str, list[Tuple[PaperRunPoint, Mapping[str, object]]]] = {}
        for entry in stage_entries:
            stage_cross_seed.setdefault(entry[0].unit_id, []).append(entry)
        for entries in stage_cross_seed.values():
            _require_shared_signature(
                "RQ5 stage-wise cross-seed data",
                entries,
                common_roles=("domain",),
                scenario_roles=("ground_truth", "pairs", "split"),
            )
            _require_shared_optional_common_role(
                "RQ5 stage-wise cross-seed policy",
                entries,
                "prediction_policy",
            )
            for role in ("events", "query_artifact", "report"):
                _require_shared_optional_scenario_role(
                    "RQ5 stage-wise cross-seed scenario", entries, role
                )

    if scale_entries:
        scale_cross_seed: Dict[str, list[Tuple[PaperRunPoint, Mapping[str, object]]]] = {}
        for entry in scale_entries:
            scale_cross_seed.setdefault(entry[0].unit_id, []).append(entry)
        for entries in scale_cross_seed.values():
            _require_shared_signature(
                "RQ5 scalability cross-seed data",
                entries,
                common_roles=("dataset_registry", "domain"),
                scenario_roles=("query_artifact", "report"),
            )
        by_volume: Dict[Tuple[str, str], list[Tuple[PaperRunPoint, Mapping[str, object]]]] = {}
        for entry in scale_entries:
            by_volume.setdefault(
                (entry[0].unit_id, entry[0].condition), []
            ).append(entry)
        for entries in by_volume.values():
            _require_shared_signature(
                "RQ5 volume slice cross-seed",
                entries,
                common_roles=("volume_slice", "volume_source"),
                scenario_roles=(),
            )

    for _key, entries in grouped("RQ6", lambda p: p.unit_id):
        _require_shared_signature(
            "RQ6 cross-seed data",
            entries,
            common_roles=("domain",),
            scenario_roles=(
                "events",
                "ground_truth",
                "pairs",
                "query_artifact",
                "report",
                "split",
            ),
        )
        _require_shared_optional_common_role(
            "RQ6 cross-seed policy", entries, "prediction_policy"
        )

    rq7_entries = by_rq.get("RQ7", [])
    if rq7_entries:
        _require_shared_signature(
            "RQ7 cross-seed data",
            rq7_entries,
            common_roles=("domain",),
            scenario_roles=(
                "events",
                "ground_truth",
                "pairs",
                "query_artifact",
                "report",
                "split",
            ),
        )
        camouflage = [
            entry for entry in rq7_entries if "camouflage" in entry[0].condition
        ]
        _require_shared_signature(
            "RQ7 camouflage cross-seed data",
            camouflage,
            common_roles=(),
            scenario_roles=("benign_events", "benign_ground_truth"),
        )


def _normalize_catalog(
    plan: PaperSuitePlan, catalog: Mapping[str, object]
) -> Mapping[str, object]:
    root = _exact_keys(
        catalog, ("assets", "format_version", "plan_sha256", "points"), "asset catalog"
    )
    if root["format_version"] != ASSET_CATALOG_VERSION:
        raise ValueError("unsupported paper-point asset catalog format_version")
    if root["plan_sha256"] != plan.plan_sha256:
        raise ValueError("paper-point asset catalog uses a different plan")
    raw_assets = root["assets"]
    if not isinstance(raw_assets, Mapping) or not raw_assets:
        raise ValueError("asset catalog assets must be a non-empty object")
    assets: Dict[str, Mapping[str, object]] = {}
    seen_paths: Dict[str, str] = {}
    for raw_name, raw_binding in raw_assets.items():
        name = _text("catalog asset name", raw_name)
        if name == GENERATED_SOURCE_TREE_ASSET or name.startswith("recipe:"):
            raise ValueError("catalog asset name uses a factory-reserved prefix")
        binding = _exact_keys(
            raw_binding, ("bytes", "path", "sha256"), f"catalog asset {name!r}"
        )
        size = binding["bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError(f"catalog asset {name!r}.bytes must be non-negative")
        path = _normalized_relative_path(
            f"catalog asset {name!r}.path", binding["path"]
        )
        if path in seen_paths:
            raise ValueError(
                f"duplicate asset aliases {seen_paths[path]!r} and {name!r} bind {path!r}"
            )
        seen_paths[path] = name
        assets[name] = MappingProxyType(
            {
                "bytes": size,
                "path": path,
                "sha256": _sha256(
                    f"catalog asset {name!r}.sha256", binding["sha256"]
                ),
            }
        )

    raw_points = root["points"]
    expected_ids = {point.run_id for point in plan.points}
    if not isinstance(raw_points, Mapping) or set(raw_points) != expected_ids:
        actual = set(raw_points) if isinstance(raw_points, Mapping) else set()
        raise ValueError(
            "asset catalog must cover every plan point exactly; "
            f"missing={sorted(expected_ids - actual)}, extra={sorted(actual - expected_ids)}"
        )
    points: Dict[str, Mapping[str, object]] = {}
    referenced = set()
    domain_signatures: Dict[str, Tuple[object, ...]] = {}
    truth_scenarios: Dict[str, str] = {}
    for point in plan.points:
        row = _normalize_point_entry(
            point, raw_points[point.run_id], f"points[{point.run_id!r}]"
        )
        points[point.run_id] = row
        common = row["assets"]
        jobs = row["scenario_jobs"]
        assert isinstance(common, Mapping) and isinstance(jobs, tuple)
        referenced.update(common.values())
        scenario_ids = tuple(str(job["scenario_id"]) for job in jobs)
        signature = (
            point.unit_id,
            scenario_ids,
        )
        domain_name = str(common["domain"])
        prior_signature = domain_signatures.setdefault(domain_name, signature)
        if prior_signature != signature:
            raise ValueError(
                f"domain asset {domain_name!r} is reused across incompatible point domains"
            )
        for job in jobs:
            job_assets = job["assets"]
            assert isinstance(job_assets, Mapping)
            referenced.update(job_assets.values())
            if _is_stage_only_volume(point):
                continue
            truth_name = str(job_assets["ground_truth"])
            scenario_id = str(job["scenario_id"])
            prior_scenario = truth_scenarios.setdefault(truth_name, scenario_id)
            if prior_scenario != scenario_id:
                raise ValueError(
                    f"ground-truth asset {truth_name!r} is reused for multiple scenarios"
                )
    _validate_cross_point_comparability(plan, points)
    missing = referenced - set(assets)
    unused = set(assets) - referenced
    if missing or unused:
        raise ValueError(
            "catalog global assets must equal the role-map closure; "
            f"missing={sorted(missing)}, unused={sorted(unused)}"
        )
    return MappingProxyType(
        {
            "assets": MappingProxyType(dict(sorted(assets.items()))),
            "format_version": ASSET_CATALOG_VERSION,
            "plan_sha256": plan.plan_sha256,
            "points": MappingProxyType(points),
        }
    )


def _job_asset(job: Mapping[str, object], role: str) -> str:
    assets = job["assets"]
    assert isinstance(assets, Mapping)
    return str(assets[role])


def _baseline_commands(
    point: PaperRunPoint,
    common: Mapping[str, str],
    job: Mapping[str, object],
    tag: str,
    source_tree: str,
    timeout: float,
) -> Tuple[Mapping[str, object], ...]:
    scenario_id = str(job["scenario_id"])
    base = f"jobs/{tag}"
    baseline_id = f"baseline_prediction_{tag}"
    prediction_id = f"prediction_{tag}"
    prefix: Tuple[Mapping[str, object], ...] = ()
    arguments = [
        _lit("--pairs"), _asset(_job_asset(job, "pairs")),
        _lit("--split"), _asset(_job_asset(job, "split")),
        _lit("--transe"), _asset(common["transe"]),
        _lit("--checkpoint"), _asset(common["baseline_checkpoint"]),
        _lit("--manifest"), _asset(common["baseline_manifest"]),
        _lit("--seed"), _point("seed"),
        _lit("--device"), _lit("cuda"),
    ]
    if point.rq == "RQ6":
        community_pair_id = f"community_pair_map_{tag}"
        prefix = (
            _command(
                f"materialize-community-pairs-{tag}",
                "materialize_community_pairs",
                (
                    _lit("--events"), _asset(_job_asset(job, "events")),
                    _lit("--query-artifact"), _asset(_job_asset(job, "query_artifact")),
                    _lit("--ground-truth"), _asset(_job_asset(job, "ground_truth")),
                    _lit("--pairs"), _asset(_job_asset(job, "pairs")),
                    _lit("--split"), _asset(_job_asset(job, "split")),
                    _lit("--seed"), _point("seed"),
                    _lit("--output"), _output(community_pair_id),
                ),
                {
                    community_pair_id: _out(
                        f"{base}/community-pair-map.json",
                        "community_pair_map",
                        scenario_id,
                    )
                },
                source_tree,
                timeout,
            ),
        )
        arguments.extend(
            (
                _lit("--scenario-ground-truth"),
                _asset(_job_asset(job, "ground_truth")),
                _lit("--scenario-report"),
                _asset(_job_asset(job, "report")),
                _lit("--scenario-query-artifact"),
                _asset(_job_asset(job, "query_artifact")),
                _lit("--scenario-events"),
                _asset(_job_asset(job, "events")),
                _lit("--scenario-community-pair-map"),
                _output(community_pair_id),
            )
        )
    if point.method == "APT-CGLP":
        arguments.extend(
            (_lit("--report-embeddings"), _asset(common["report_embeddings"]))
        )
    if point.rq == "RQ5":
        arguments.extend(
            (
                _lit("--measure-stages"),
                _lit("--host-memory-policy"), _lit("required"),
                _lit("--gpu-memory-policy"), _lit("required"),
                _lit("--nvidia-smi-policy"), _lit("required"),
            )
        )
    arguments.extend((_lit("--output"), _output(baseline_id)))
    predict = _command(
        f"predict-baseline-{tag}",
        "predict_baseline",
        arguments,
        {
            baseline_id: _out(
                f"{base}/baseline-prediction.json", "baseline_prediction", scenario_id
            )
        },
        source_tree,
        timeout,
    )
    adapt = _command(
        f"adapt-baseline-{tag}",
        "adapt_baseline",
        (
            _lit("--baseline"), _output(baseline_id),
            _lit("--ground-truth"), _asset(_job_asset(job, "ground_truth")),
            _lit("--policy"), _asset(common["prediction_policy"]),
            _lit("--output"), _output(prediction_id),
        ),
        {
            prediction_id: _out(
                f"{base}/prediction.json", "prediction", scenario_id
            )
        },
        source_tree,
        timeout,
    )
    return (*prefix, predict, adapt)


def _matcher_commands(
    point: PaperRunPoint,
    common: Mapping[str, str],
    job: Mapping[str, object],
    tag: str,
    source_tree: str,
    timeout: float,
) -> Tuple[Mapping[str, object], ...]:
    scenario_id = str(job["scenario_id"])
    base = f"jobs/{tag}"
    matcher_id = f"matcher_prediction_{tag}"
    prediction_id = f"prediction_{tag}"
    predict = _command(
        f"predict-matcher-{tag}",
        "predict_matcher",
        (
            _lit("--pairs"), _asset(_job_asset(job, "pairs")),
            _lit("--split"), _asset(_job_asset(job, "split")),
            _lit("--transe"), _asset(common["transe"]),
            _lit("--matcher"), _asset(common["matcher"]),
            _lit("--matcher-manifest"), _asset(common["matcher_manifest"]),
            _lit("--partition"), _lit("test"),
            _lit("--batch-size"), _lit("20"),
            _lit("--seed"), _point("seed"),
            _lit("--device"), _lit("cuda"),
            _lit("--output"), _output(matcher_id),
        ),
        {
            matcher_id: _out(
                f"{base}/matcher-prediction.json", "matcher_prediction", scenario_id
            )
        },
        source_tree,
        timeout,
    )
    adapt = _command(
        f"adapt-matcher-{tag}",
        "adapt_matcher",
        (
            _lit("--matcher-prediction"), _output(matcher_id),
            _lit("--ground-truth"), _asset(_job_asset(job, "ground_truth")),
            _lit("--policy"), _asset(common["prediction_policy"]),
            _lit("--output"), _output(prediction_id),
        ),
        {
            prediction_id: _out(
                f"{base}/prediction.json", "prediction", scenario_id
            )
        },
        source_tree,
        timeout,
    )
    return predict, adapt


def _hunt_backend_arguments(
    point: PaperRunPoint, common: Mapping[str, str]
) -> Tuple[Mapping[str, object], ...]:
    if _remote_method(point.method):
        return (
            _lit("--backend"),
            _lit("openai"),
            _lit("--remote-config"),
            _asset(common["remote_config"]),
        )
    if _base_model_method(point.method):
        return (
            _lit("--backend"),
            _lit("local-base"),
            _lit("--base-model-config"),
            _asset(common["base_model_config"]),
        )
    return (
        _lit("--backend"),
        _lit("local"),
        _lit("--adapter-manifest"),
        _asset(common["adapter_manifest"]),
    )


def _hunt_command(
    point: PaperRunPoint,
    common: Mapping[str, str],
    job: Mapping[str, object],
    tag: str,
    source_tree: str,
    timeout: float,
    *,
    events: Optional[Mapping[str, object]] = None,
    community_pair_map: Optional[Mapping[str, object]],
    ground_truth: Optional[Mapping[str, object]] = None,
    graph_pairs: Optional[Mapping[str, object]] = None,
    pair_split: Optional[Mapping[str, object]] = None,
    extra_arguments: Sequence[Mapping[str, object]] = (),
) -> Mapping[str, object]:
    scenario_id = str(job["scenario_id"])
    base = f"jobs/{tag}"
    hunt_id = f"hunt_result_{tag}"
    prediction_id = f"prediction_{tag}"
    usage_id = f"usage_trace_{tag}"
    stage_only_volume = _is_stage_only_volume(point)
    arguments = [
        _lit("--report-file"), _asset(_job_asset(job, "report")),
        _lit("--query-artifact"), _asset(_job_asset(job, "query_artifact")),
        _lit("--events"), events or _asset(_job_asset(job, "events")),
        _lit("--transe"), _asset(common["transe"]),
        _lit("--matcher"), _asset(common["matcher"]),
        _lit("--matcher-manifest"), _asset(common["matcher_manifest"]),
        _lit("--seed"), _point("seed"),
        _lit("--device"), _lit("cuda"),
        _lit("--output"), _output(hunt_id),
    ]
    if stage_only_volume:
        if any(
            value is not None
            for value in (
                community_pair_map,
                ground_truth,
                graph_pairs,
                pair_split,
            )
        ):
            raise ValueError("RQ5 volume hunt cannot bind evaluation labels")
        arguments.append(_lit("--require-reviewed-query-containment"))
    else:
        if community_pair_map is None:
            raise ValueError("evaluated hunt requires a community-pair map")
        arguments[12:12] = [
            _lit("--ground-truth"),
            ground_truth or _asset(_job_asset(job, "ground_truth")),
            _lit("--community-pair-map"),
            community_pair_map,
            _lit("--graph-pairs"),
            graph_pairs or _asset(_job_asset(job, "pairs")),
            _lit("--pair-split"),
            pair_split or _asset(_job_asset(job, "split")),
            _lit("--prediction-output"),
            _output(prediction_id),
        ]
        arguments.extend(
            (_lit("--llm-usage-trace-dir"), _output(usage_id))
        )
    arguments.extend(extra_arguments)
    if point.rq == "RQ5":
        arguments.extend(
            (
                _lit("--host-memory-policy"), _lit("required"),
                _lit("--gpu-memory-policy"), _lit("required"),
                _lit("--nvidia-smi-policy"), _lit("required"),
            )
        )
    arguments.extend(_hunt_backend_arguments(point, common))
    if point.rq == "RQ3" and point.method != "full":
        arguments.extend(
            (
                _lit("--ablation-config"), _asset(common["ablation_registry"]),
                _lit("--ablation-id"), _point("method"),
            )
        )
    if point.rq == "RQ4":
        parameter, value = point.condition.split("=", 1)
        if parameter not in _RQ4_FLAGS:
            raise ValueError("RQ4 condition uses an unsupported parameter")
        normalized = (
            str(int(float(value)))
            if parameter in {"max_depth", "top_k"}
            else str(float(value))
        )
        arguments.extend((_lit(_RQ4_FLAGS[parameter]), _lit(normalized)))
    outputs = {
        hunt_id: _out(f"{base}/hunt-result.json", "hunt_result", scenario_id),
    }
    if not stage_only_volume:
        outputs[prediction_id] = _out(
            f"{base}/prediction.json", "prediction", scenario_id
        )
        outputs[usage_id] = _out(
            f"{base}/usage", "usage_trace_directory", scenario_id
        )
    return _command(
        f"hunt-{tag}",
        "hunt",
        arguments,
        outputs,
        source_tree,
        timeout,
    )


def _hunt_job_commands(
    point: PaperRunPoint,
    common: Mapping[str, str],
    job: Mapping[str, object],
    tag: str,
    source_tree: str,
    timeout: float,
) -> Tuple[Mapping[str, object], ...]:
    commands = []
    events: Optional[Mapping[str, object]] = None
    extra = []
    query_perturbation: Optional[Mapping[str, object]] = None
    base = f"jobs/{tag}"
    if point.rq == "RQ5" and point.condition.startswith("audit-log-volume-gb="):
        events_id = f"ingested_events_{tag}"
        manifest_id = f"ingest_manifest_{tag}"
        commands.append(
            _command(
                f"ingest-release-{tag}",
                "ingest_release",
                (
                    _lit("optc"),
                    _lit("--registry"), _asset(common["dataset_registry"]),
                    _lit("--input"), _asset(common["volume_source"]),
                    _lit("--slice"), _asset(common["volume_slice"]),
                    _lit("--output"), _output(events_id),
                    _lit("--manifest"), _output(manifest_id),
                ),
                {
                    events_id: _out(
                        f"{base}/ingested-events.jsonl", "auxiliary", None
                    ),
                    manifest_id: _out(
                        f"{base}/ingest-manifest.json", "auxiliary", None
                    ),
                },
                source_tree,
                timeout,
            )
        )
        events = _output(events_id)
    if _is_stage_only_volume(point):
        commands.append(
            _hunt_command(
                point,
                common,
                job,
                tag,
                source_tree,
                timeout,
                events=events,
                community_pair_map=None,
            )
        )
        return tuple(commands)
    if point.rq == "RQ7" and point.condition != "none":
        percentage = point.condition.rsplit("-", 1)[1]
        perturbation_id = f"perturbation_{tag}"
        if "camouflage" in point.condition:
            events_id = f"perturbed_events_{tag}"
            commands.append(
                _command(
                    f"apply-camouflage-{tag}",
                    "apply_camouflage",
                    (
                        _lit("--provenance-events"), _asset(_job_asset(job, "events")),
                        _lit("--benign-events"), _asset(_job_asset(job, "benign_events")),
                        _lit("--benign-ground-truth"),
                        _asset(_job_asset(job, "benign_ground_truth")),
                        _lit("--ground-truth"), _asset(_job_asset(job, "ground_truth")),
                        _lit("--percentage"), _lit(percentage),
                        _lit("--seed"), _point("seed"),
                        _lit("--events-output"), _output(events_id),
                        _lit("--output"), _output(perturbation_id),
                    ),
                    {
                        perturbation_id: _out(
                            f"{base}/perturbation.json", "auxiliary", None
                        ),
                        events_id: _out(
                            f"{base}/perturbed-events.jsonl", "auxiliary", None
                        ),
                    },
                    source_tree,
                    timeout,
                )
            )
            events = _output(events_id)
            extra.extend(
                (
                    _lit("--perturbation-manifest"), _output(perturbation_id),
                    _lit("--perturbation-parent-events"), _asset(_job_asset(job, "events")),
                    _lit("--perturbation-source-events"), _asset(_job_asset(job, "benign_events")),
                    _lit("--perturbation-benign-ground-truth"),
                    _asset(_job_asset(job, "benign_ground_truth")),
                )
            )
        else:
            commands.append(
                _command(
                    f"apply-dilution-{tag}",
                    "apply_dilution",
                    (
                        _lit("--query-artifact"), _asset(_job_asset(job, "query_artifact")),
                        _lit("--percentage"), _lit(percentage),
                        _lit("--seed"), _point("seed"),
                        _lit("--output"), _output(perturbation_id),
                    ),
                    {
                        perturbation_id: _out(
                            f"{base}/perturbation.json", "auxiliary", None
                        )
                    },
                    source_tree,
                    timeout,
                )
            )
            extra.extend(
                (
                    _lit("--query-perturbation"), _output(perturbation_id),
                    _lit("--perturbation-manifest"), _output(perturbation_id),
                )
            )
            query_perturbation = _output(perturbation_id)

    # Partition-sensitive paper points must derive their complete test domain
    # from the actual runtime partition.  The catalog pairs/split are immutable
    # train/validation sources and the catalog truth supplies reviewed node/event
    # labels; none of them may masquerade as condition-specific test output.
    community_pair_id = f"community_pair_map_{tag}"
    hunt_ground_truth: Optional[Mapping[str, object]] = None
    hunt_graph_pairs: Optional[Mapping[str, object]] = None
    hunt_pair_split: Optional[Mapping[str, object]] = None
    if _requires_runtime_community_domain(point):
        pairs_id = f"derived_pairs_{tag}"
        split_id = f"derived_split_{tag}"
        truth_id = f"derived_ground_truth_{tag}"
        domain_id = f"domain_fragment_{tag}"
        producer_arguments = [
            _lit("--events"), events or _asset(_job_asset(job, "events")),
            _lit("--query-artifact"), _asset(_job_asset(job, "query_artifact")),
            _lit("--node-ground-truth"), _asset(_job_asset(job, "ground_truth")),
            _lit("--source-pairs"), _asset(_job_asset(job, "pairs")),
            _lit("--source-split"), _asset(_job_asset(job, "split")),
            _lit("--seed"), _point("seed"),
            _lit("--pairs-output"), _output(pairs_id),
            _lit("--split-output"), _output(split_id),
            _lit("--ground-truth-output"), _output(truth_id),
            _lit("--community-pair-map-output"), _output(community_pair_id),
            _lit("--domain-template"), _asset(common["domain"]),
            _lit("--domain-output"), _output(domain_id),
        ]
        if query_perturbation is not None:
            producer_arguments.extend(
                (_lit("--query-perturbation"), query_perturbation)
            )
        if point.rq == "RQ7" and "camouflage" in point.condition:
            producer_arguments.extend(
                (
                    _lit("--event-perturbation"), _output(perturbation_id),
                    _lit("--perturbation-parent-events"),
                    _asset(_job_asset(job, "events")),
                    _lit("--perturbation-source-events"),
                    _asset(_job_asset(job, "benign_events")),
                    _lit("--benign-ground-truth"),
                    _asset(_job_asset(job, "benign_ground_truth")),
                )
            )
        if point.rq == "RQ3" and point.method != "full":
            producer_arguments.extend(
                (
                    _lit("--ablation-config"), _asset(common["ablation_registry"]),
                    _lit("--ablation-id"), _point("method"),
                )
            )
        if point.rq == "RQ4" and point.condition.startswith("gamma="):
            producer_arguments.extend(
                (_lit("--gamma"), _lit(str(float(point.condition.split("=", 1)[1]))))
            )
        commands.append(
            _command(
                f"materialize-community-domain-{tag}",
                "materialize_community_domain",
                producer_arguments,
                {
                    pairs_id: _out(f"{base}/derived-pairs.jsonl", "graph_pairs", str(job["scenario_id"])),
                    split_id: _out(f"{base}/derived-split.json", "pair_split", str(job["scenario_id"])),
                    truth_id: _out(f"{base}/derived-ground-truth.json", "ground_truth", str(job["scenario_id"])),
                    community_pair_id: _out(f"{base}/community-pair-map.json", "community_pair_map", str(job["scenario_id"])),
                    domain_id: _out(f"{base}/domain-fragment.json", "observation_domain_fragment", str(job["scenario_id"])),
                },
                source_tree,
                timeout,
            )
        )
        hunt_ground_truth = _output(truth_id)
        hunt_graph_pairs = _output(pairs_id)
        hunt_pair_split = _output(split_id)
    else:
        producer_arguments = [
            _lit("--events"), events or _asset(_job_asset(job, "events")),
            _lit("--query-artifact"), _asset(_job_asset(job, "query_artifact")),
            _lit("--ground-truth"), _asset(_job_asset(job, "ground_truth")),
            _lit("--pairs"), _asset(_job_asset(job, "pairs")),
            _lit("--split"), _asset(_job_asset(job, "split")),
            _lit("--seed"), _point("seed"),
            _lit("--output"), _output(community_pair_id),
        ]
        commands.append(
            _command(
                f"materialize-community-pairs-{tag}",
                "materialize_community_pairs",
                producer_arguments,
                {
                    community_pair_id: _out(
                        f"{base}/community-pair-map.json",
                        "community_pair_map",
                        str(job["scenario_id"]),
                    )
                },
                source_tree,
                timeout,
            )
        )
    commands.append(
        _hunt_command(
            point,
            common,
            job,
            tag,
            source_tree,
            timeout,
            events=events,
            community_pair_map=_output(community_pair_id),
            ground_truth=hunt_ground_truth,
            graph_pairs=hunt_graph_pairs,
            pair_split=hunt_pair_split,
            extra_arguments=extra,
        )
    )
    return tuple(commands)


def _explanation_batch_command(
    point: PaperRunPoint,
    common: Mapping[str, str],
    job: Mapping[str, object],
    source_tree: str,
    timeout: float,
) -> Mapping[str, object]:
    method = _EXPLAINER_IDS[point.method]
    output_id = "explanation_batch"
    return _command(
        "explain-split",
        "explain_batch",
        (
            _lit("--pairs"), _asset(_job_asset(job, "pairs")),
            _lit("--split"), _asset(_job_asset(job, "split")),
            _lit("--transe"), _asset(common["transe"]),
            _lit("--matcher"), _asset(common["matcher"]),
            _lit("--matcher-manifest"), _asset(common["matcher_manifest"]),
            _lit("--edge-labels"), _asset(common["edge_labels"]),
            _lit("--method"), _lit(method),
            _lit("--config"), _asset(common["explainer_config"]),
            _lit("--seed"), _point("seed"),
            _lit("--device"), _lit("cuda"),
            _lit("--output-dir"), _output(output_id),
        ),
        {
            output_id: _out(
                "explanation-batch", "explanation_batch", point.unit_id
            )
        },
        source_tree,
        timeout,
    )


def _asset_tokens(recipe: Mapping[str, object]) -> Set[str]:
    result = set()
    stages = recipe["stages"]
    assert isinstance(stages, list)
    for stage in stages:
        assert isinstance(stage, Mapping)
        commands = stage["commands"]
        assert isinstance(commands, list)
        for command in commands:
            assert isinstance(command, Mapping)
            result.add(str(command["source_asset"]))
            arguments = command["arguments"]
            assert isinstance(arguments, list)
            for token in arguments:
                if isinstance(token, Mapping) and set(token) == {"asset"}:
                    result.add(str(token["asset"]))
    return result


def _build_point_recipe(
    point: PaperRunPoint,
    row: Mapping[str, object],
    *,
    spec_sha256: str,
    source_tree_asset: str,
) -> Mapping[str, object]:
    common = row["assets"]
    jobs = row["scenario_jobs"]
    timeout = float(row["timeout_seconds"])
    assert isinstance(common, Mapping) and isinstance(jobs, tuple)
    commands = []
    predictions = []
    hunts = []
    kind = _execution_kind(point)
    for index, job in enumerate(jobs):
        assert isinstance(job, Mapping)
        tag = f"{index:03d}-{job['scenario_id']}"
        if kind == "baseline":
            commands.extend(
                _baseline_commands(point, common, job, tag, source_tree_asset, timeout)
            )
        elif kind in {"matcher", "matcher_explanation"}:
            commands.extend(
                _matcher_commands(point, common, job, tag, source_tree_asset, timeout)
            )
        else:
            commands.extend(
                _hunt_job_commands(point, common, job, tag, source_tree_asset, timeout)
            )
            hunts.append(f"hunt_result_{tag}")
        if not _is_stage_only_volume(point):
            predictions.append(f"prediction_{tag}")
    runtime_domain_id: Optional[str] = None
    if _requires_runtime_community_domain(point):
        runtime_domain_id = "runtime_observation_domain"
        merge_arguments = []
        for index, job in enumerate(jobs):
            tag = f"{index:03d}-{job['scenario_id']}"
            merge_arguments.extend(
                (_lit("--domain"), _output(f"domain_fragment_{tag}"))
            )
        merge_arguments.extend(
            (_lit("--output"), _output(runtime_domain_id))
        )
        commands.append(
            _command(
                "merge-runtime-observation-domain",
                "merge_observation_domains",
                merge_arguments,
                {
                    runtime_domain_id: _out(
                        "runtime-observation-domain.json",
                        "observation_domain",
                        None,
                    )
                },
                source_tree_asset,
                timeout,
            )
        )
    explanations = []
    if kind == "matcher_explanation":
        if len(jobs) != 1:
            raise ValueError("RQ2 family explanation requires one unit-level scenario job")
        commands.append(
            _explanation_batch_command(
                point, common, jobs[0], source_tree_asset, timeout
            )
        )
        explanations.append("explanation_batch")

    truth_bindings = []
    for index, job in enumerate(jobs):
        if _is_stage_only_volume(point):
            continue
        if runtime_domain_id is None:
            truth_bindings.append(
                {
                    "asset_name": _job_asset(job, "ground_truth"),
                    "request_asset": _job_asset(job, "ground_truth"),
                }
            )
        else:
            tag = f"{index:03d}-{job['scenario_id']}"
            truth_bindings.append(
                {
                    "asset_name": _job_asset(job, "ground_truth"),
                    "output": f"derived_ground_truth_{tag}",
                }
            )
    recipe: Dict[str, object] = {
        "domain": (
            {
                "asset_name": common["domain"],
                "request_asset": common["domain"],
            }
            if runtime_domain_id is None
            else {"asset_name": common["domain"], "output": runtime_domain_id}
        ),
        "final": {
            "derive_community_from_hunts": point.table == "fig:partition_quality",
            "explanations": explanations,
            "hunt_results": hunts,
            "predictions": predictions,
        },
        "format_version": EXECUTION_RECIPE_VERSION,
        "ground_truth": truth_bindings,
        "operation": {
            "RQ1": "graph_matching",
            "RQ2": "edge_explanation",
            "RQ3": "component_ablation",
            "RQ4": "sensitivity",
            "RQ5": "runtime_scalability",
            "RQ6": "reconstruction_backend",
            "RQ7": "adversarial_robustness",
        }[point.rq],
        "pricing": None,
        "pricing_source_document": None,
        "recipe_sha256": "",
        "request_assets": [],
        "source_tree": {"request_asset": source_tree_asset},
        "spec_sha256": _sha256("spec_sha256", spec_sha256),
        "stages": [{"commands": commands, "name": None}],
    }
    request_assets = _asset_tokens(recipe)
    # Runtime bindings are generated outputs.  Their immutable source templates
    # and reviewed truth are already present in command asset tokens.
    if runtime_domain_id is None:
        request_assets.add(str(common["domain"]))
        if not _is_stage_only_volume(point):
            request_assets.update(_job_asset(job, "ground_truth") for job in jobs)
    if "pricing" in common:
        recipe["pricing"] = {
            "asset_name": common["pricing"],
            "request_asset": common["pricing"],
        }
        recipe["pricing_source_document"] = {
            "request_asset": common["pricing_source_document"]
        }
        request_assets.update(
            (str(common["pricing"]), str(common["pricing_source_document"]))
        )
    supplied = set(common.values())
    for job in jobs:
        assets = job["assets"]
        assert isinstance(assets, Mapping)
        supplied.update(assets.values())
    supplied.add(source_tree_asset)
    if request_assets != supplied:
        raise ValueError(
            "point role maps must equal the generated recipe asset closure; "
            f"unused={sorted(supplied - request_assets)}, missing={sorted(request_assets - supplied)}"
        )
    recipe["request_assets"] = sorted(request_assets)
    semantic = dict(recipe)
    semantic.pop("recipe_sha256")
    recipe["recipe_sha256"] = _sha256_json(semantic)
    _preflight_recipe_outputs(point, row, recipe)
    return recipe


def build_point_recipe(
    point: PaperRunPoint,
    assets: Mapping[str, str],
    *,
    scenario_jobs: Sequence[Mapping[str, object]],
    spec_sha256: str,
    timeout_seconds: float,
    source_tree_asset: str = GENERATED_SOURCE_TREE_ASSET,
) -> Mapping[str, object]:
    """Build one canonical v2 recipe from role maps, never caller commands."""

    row = _normalize_point_entry(
        point,
        {
            "assets": dict(assets),
            "scenario_jobs": list(scenario_jobs),
            "timeout_seconds": timeout_seconds,
        },
        f"point {point.run_id!r}",
    )
    return _build_point_recipe(
        point,
        row,
        spec_sha256=spec_sha256,
        source_tree_asset=_text("source_tree_asset", source_tree_asset),
    )


def _output_rows(recipe: Mapping[str, object]) -> Mapping[str, Mapping[str, object]]:
    result: Dict[str, Mapping[str, object]] = {}
    paths = set()
    stages = recipe["stages"]
    assert isinstance(stages, list)
    for stage in stages:
        assert isinstance(stage, Mapping)
        commands = stage["commands"]
        assert isinstance(commands, list)
        for command in commands:
            assert isinstance(command, Mapping)
            outputs = command["outputs"]
            assert isinstance(outputs, Mapping)
            for output_id, raw in outputs.items():
                if output_id in result:
                    raise ValueError("recipe output IDs must be globally unique")
                assert isinstance(raw, Mapping)
                path = str(raw["path"])
                _normalized_relative_path("recipe output path", path)
                if path in paths:
                    raise ValueError("recipe output paths must be globally unique")
                paths.add(path)
                result[str(output_id)] = raw
    return MappingProxyType(result)


def _preflight_recipe_outputs(
    point: PaperRunPoint,
    row: Mapping[str, object],
    recipe: Mapping[str, object],
) -> None:
    jobs = row["scenario_jobs"]
    assert isinstance(jobs, tuple)
    scenarios = tuple(str(job["scenario_id"]) for job in jobs)
    outputs = _output_rows(recipe)
    final = recipe["final"]
    assert isinstance(final, Mapping)
    for field, role in (
        ("predictions", "prediction"),
        ("hunt_results", "hunt_result"),
        ("explanations", "explanation_batch"),
    ):
        ids = final[field]
        if not isinstance(ids, list) or len(ids) != len(set(ids)):
            raise ValueError(f"recipe final.{field} must contain unique output IDs")
        expected = {
            output_id for output_id, output in outputs.items() if output["role"] == role
        }
        if set(ids) != expected:
            raise ValueError(f"recipe final.{field} does not exactly cover role {role!r}")
    prediction_scenarios = tuple(
        str(outputs[output_id]["scenario_id"])
        for output_id in final["predictions"]
    )
    expected_prediction_scenarios = (
        tuple() if _is_stage_only_volume(point) else scenarios
    )
    if prediction_scenarios != expected_prediction_scenarios:
        raise ValueError("recipe predictions must cover scenario jobs in canonical order")
    domain_binding = recipe["domain"]
    assert isinstance(domain_binding, Mapping)
    if _requires_runtime_community_domain(point):
        if set(domain_binding) != {"asset_name", "output"}:
            raise ValueError("runtime observation domain must bind one typed output")
        domain_output = str(domain_binding["output"])
        if (
            domain_output not in outputs
            or outputs[domain_output]["role"] != "observation_domain"
        ):
            raise ValueError("runtime observation domain output role mismatch")
    elif set(domain_binding) != {"asset_name", "request_asset"}:
        raise ValueError("static observation domain must bind one request asset")
    truth = recipe["ground_truth"]
    assert isinstance(truth, list)
    if _is_stage_only_volume(point):
        if truth:
            raise ValueError("RQ5 volume recipes cannot bind ground truth")
    elif _requires_runtime_community_domain(point):
        expected_truth = [
            f"derived_ground_truth_{index:03d}-{job['scenario_id']}"
            for index, job in enumerate(jobs)
        ]
        actual_truth = [str(binding.get("output", "")) for binding in truth]
        if actual_truth != expected_truth or any(
            output_id not in outputs
            or outputs[output_id]["role"] != "ground_truth"
            or outputs[output_id]["scenario_id"] != scenario_id
            for output_id, scenario_id in zip(actual_truth, scenarios)
        ):
            raise ValueError(
                "recipe runtime ground_truth must cover scenario jobs exactly"
            )
    else:
        expected_truth = [_job_asset(job, "ground_truth") for job in jobs]
        actual_truth = [str(binding.get("request_asset", "")) for binding in truth]
        if actual_truth != expected_truth or len(set(actual_truth)) != len(actual_truth):
            raise ValueError("recipe ground_truth must cover scenario jobs exactly")
    if point.rq == "RQ2":
        if len(final["explanations"]) != 1:
            raise ValueError("RQ2 must emit one explanation batch")
    elif final["explanations"]:
        raise ValueError("only RQ2 may emit an explanation batch")
    if point.table == "fig:partition_quality":
        if not final["derive_community_from_hunts"] or len(final["hunt_results"]) != 26:
            raise ValueError("RQ3 partition-quality recipe must derive all 26 hunts")
    elif final["derive_community_from_hunts"]:
        raise ValueError("community derivation is exclusive to partition quality")


def _build_all_recipes(
    plan: PaperSuitePlan, normalized: Mapping[str, object]
) -> Mapping[str, Mapping[str, object]]:
    points = normalized["points"]
    assert isinstance(points, Mapping)
    result: Dict[str, Mapping[str, object]] = {}
    for point in plan.points:
        spec = PaperSuiteRunSpec(
            point=point,
            plan_sha256=plan.plan_sha256,
            input_sha256=plan.input_sha256,
        )
        row = points[point.run_id]
        assert isinstance(row, Mapping)
        result[point.run_id] = _build_point_recipe(
            point,
            row,
            spec_sha256=spec.spec_sha256,
            source_tree_asset=GENERATED_SOURCE_TREE_ASSET,
        )
    return MappingProxyType(result)


def preflight_recipe_catalog(
    plan: PaperSuitePlan, catalog: Mapping[str, object]
) -> Mapping[str, Mapping[str, object]]:
    """Run full-plan structural/semantic preflight without touching files."""

    normalized = _normalize_catalog(plan, catalog)
    return _build_all_recipes(plan, normalized)


def describe_asset_requirements(
    plan_or_path: Union[PaperSuitePlan, str, Path]
) -> Mapping[str, object]:
    """Describe every required role without inventing paths, hashes, or sizes."""

    plan = (
        plan_or_path
        if isinstance(plan_or_path, PaperSuitePlan)
        else PaperSuitePlan.from_dict(
            _read_canonical_object(plan_or_path, "paper-suite plan")
        )
    )
    points: Dict[str, object] = {}
    for point in plan.points:
        requirements = point_catalog_requirements(point)
        contract = scenario_contract(point)
        allowed = list(contract["allowed_scenario_ids"])
        points[point.run_id] = {
            "coordinates": {
                "condition": point.condition,
                "method": point.method,
                "rq": point.rq,
                "scenario_id": point.scenario_id,
                "seed": point.seed,
                "table": point.table,
                "unit_id": point.unit_id,
            },
            "point_roles": list(requirements["point_roles"]),
            "scenario_contract": {
                "allowed_scenario_ids": allowed,
                "coverage": contract["coverage"],
                "scenario_roles": list(requirements["scenario_roles"]),
            },
            "timeout_seconds": None,
        }
    return {
        "format_version": ASSET_REQUIREMENTS_VERSION,
        "plan_sha256": plan.plan_sha256,
        "points": points,
    }


def _atomic_canonical_noreplace(
    path: Union[str, Path], payload: Mapping[str, object], name: str
) -> Mapping[str, object]:
    target = Path(path).expanduser()
    if not target.is_absolute():
        target = target.absolute()
    target.parent.mkdir(parents=True, exist_ok=True)
    parent = _absolute_unlinked(target.parent, f"{name} parent", directory=True)
    target = parent / target.name
    if target.exists() or target.is_symlink():
        raise ValueError(f"{name} already exists")
    encoded = _canonical_bytes(payload) + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        # Linking publishes the complete inode and fails if target appeared;
        # unlike replace/rename it never overwrites an existing catalog.
        os.link(temporary, target)
        temporary.unlink()
        try:
            parent_descriptor = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(parent_descriptor)
            finally:
                os.close(parent_descriptor)
        except OSError:
            pass
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "bytes": len(encoded),
        "path": str(target.resolve()),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _normalize_layout(
    plan: PaperSuitePlan, layout: Mapping[str, object]
) -> Mapping[str, object]:
    root = _exact_keys(
        layout, ("assets", "format_version", "plan_sha256", "points"), "asset layout"
    )
    if root["format_version"] != ASSET_LAYOUT_VERSION:
        raise ValueError("unsupported paper-point asset layout format_version")
    if root["plan_sha256"] != plan.plan_sha256:
        raise ValueError("paper-point asset layout uses a different plan")
    raw_assets = root["assets"]
    if not isinstance(raw_assets, Mapping) or not raw_assets:
        raise ValueError("asset layout assets must be a non-empty object")
    paths: Dict[str, str] = {}
    aliases: Dict[str, str] = {}
    for raw_name, raw_path in raw_assets.items():
        name = _text("layout asset name", raw_name)
        if name == GENERATED_SOURCE_TREE_ASSET or name.startswith("recipe:"):
            raise ValueError("layout asset name uses a factory-reserved prefix")
        relative = _normalized_relative_path(
            f"layout asset {name!r} path", raw_path
        )
        if relative in aliases:
            raise ValueError(
                f"duplicate layout aliases {aliases[relative]!r} and {name!r}"
            )
        aliases[relative] = name
        paths[name] = relative
    # Provisional in-memory descriptors reuse the exact role/scenario/closure
    # validator.  They are discarded here; catalog sealing later measures and
    # validates every real file identity before anything is published.
    structural_catalog = {
        "assets": {
            name: {"bytes": 0, "path": path, "sha256": "0" * 64}
            for name, path in paths.items()
        },
        "format_version": ASSET_CATALOG_VERSION,
        "plan_sha256": plan.plan_sha256,
        "points": root["points"],
    }
    normalized = _normalize_catalog(plan, structural_catalog)
    return MappingProxyType(
        {
            "assets": MappingProxyType(dict(sorted(paths.items()))),
            "format_version": ASSET_LAYOUT_VERSION,
            "plan_sha256": plan.plan_sha256,
            "points": normalized["points"],
        }
    )


def _measure_layout_bindings(
    asset_root: Path, paths: Mapping[str, str]
) -> Tuple[Mapping[str, Mapping[str, object]], Mapping[str, _MeasuredAsset]]:
    provisional: Dict[str, Mapping[str, object]] = {}
    for name, relative in paths.items():
        path = asset_root.joinpath(*PurePosixPath(relative).parts)
        current = asset_root
        for part in PurePosixPath(relative).parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"layout asset {name!r} traverses a symbolic link")
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"layout asset {name!r} is absent or not a regular file")
        before = path.stat()
        digest = _sha256_file(path)
        after = path.stat()
        if (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ) != (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ) or path.is_symlink():
            raise ValueError(f"layout asset {name!r} changed while measured")
        provisional[name] = {
            "bytes": after.st_size,
            "path": relative,
            "sha256": digest,
        }
    # Reuse the catalog measurement pass to reject inode aliases and retain
    # stable identities for the post-seal check.
    measured = _measure_catalog_assets(asset_root, provisional)
    return MappingProxyType(provisional), measured


def _model_seed_bundle_preflight(
    plan: PaperSuitePlan,
    catalog: Mapping[str, object],
    asset_root: Path,
    manifest_path: Path,
) -> None:
    """Prove every learned AttackWeaver asset came from the workflow bundle."""

    manifest = manifest_path.expanduser()
    if not manifest.is_absolute():
        manifest = asset_root / manifest
    manifest = manifest.resolve(strict=True)
    try:
        manifest.relative_to(asset_root)
    except ValueError as exc:
        raise ValueError("model seed bundle must lie beneath asset_root") from exc
    if manifest.name != "bundle-manifest.json":
        raise ValueError("model seed bundle must bind bundle-manifest.json")
    bundle_root = manifest.parent
    bundle = validate_paper_seed_bundle(bundle_root)
    raw_records = bundle["records"]
    if not isinstance(raw_records, list):
        raise ValueError("model seed bundle records must be an array")
    records = {
        int(record["seed"]): record
        for record in raw_records
        if isinstance(record, Mapping)
    }
    bindings = catalog["assets"]
    points = catalog["points"]
    assert isinstance(bindings, Mapping) and isinstance(points, Mapping)
    role_records = {
        "adapter_manifest": "lora_manifest",
        "matcher": "matcher_checkpoint",
        "matcher_manifest": "matcher_manifest",
        "transe": "transe_checkpoint",
    }
    for point in plan.points:
        record = records.get(point.seed)
        if not isinstance(record, Mapping):
            raise ValueError("model seed bundle does not cover every paper seed")
        row = points[point.run_id]
        assert isinstance(row, Mapping)
        common = row["assets"]
        assert isinstance(common, Mapping)
        for role, record_name in role_records.items():
            if role not in common:
                continue
            asset_name = str(common[role])
            binding = bindings[asset_name]
            expected = record.get(record_name)
            if not isinstance(binding, Mapping) or not isinstance(expected, Mapping):
                raise ValueError("model seed bundle asset record is invalid")
            expected_relative = expected.get("path")
            if not isinstance(expected_relative, str):
                raise ValueError("model seed bundle asset path is invalid")
            actual_path = asset_root.joinpath(
                *PurePosixPath(str(binding["path"])).parts
            ).resolve(strict=True)
            expected_path = bundle_root.joinpath(
                *PurePosixPath(expected_relative).parts
            ).resolve(strict=True)
            if (
                actual_path != expected_path
                or binding.get("sha256") != expected.get("sha256")
                or binding.get("bytes") != expected.get("bytes")
            ):
                raise ValueError(
                    f"paper point {point.run_id} {role} is not the seed-{point.seed} "
                    "DAG-produced model asset"
                )
        if "baseline_checkpoint" in common:
            baseline_records = record.get("baselines")
            baseline_record = (
                None
                if not isinstance(baseline_records, Mapping)
                else baseline_records.get(point.method)
            )
            if not isinstance(baseline_record, Mapping):
                raise ValueError(
                    f"seed-{point.seed} bundle lacks baseline {point.method}"
                )
            for role, record_name in (
                ("baseline_checkpoint", "checkpoint"),
                ("baseline_manifest", "manifest"),
            ):
                asset_name = str(common[role])
                binding = bindings[asset_name]
                expected = baseline_record.get(record_name)
                if not isinstance(binding, Mapping) or not isinstance(
                    expected, Mapping
                ):
                    raise ValueError("model seed bundle baseline record is invalid")
                actual_path = asset_root.joinpath(
                    *PurePosixPath(str(binding["path"])).parts
                ).resolve(strict=True)
                expected_path = bundle_root.joinpath(
                    *PurePosixPath(str(expected["path"])).parts
                ).resolve(strict=True)
                if (
                    actual_path != expected_path
                    or binding.get("sha256") != expected.get("sha256")
                    or binding.get("bytes") != expected.get("bytes")
                ):
                    raise ValueError(
                        f"paper point {point.run_id} {role} is not the seed-"
                        f"{point.seed} DAG-produced baseline asset"
                    )


def seal_asset_catalog(
    plan_path: Union[str, Path],
    layout_path: Union[str, Path],
    *,
    asset_root: Union[str, Path],
    output_path: Union[str, Path],
    model_seed_bundle_manifest: Optional[Union[str, Path]] = None,
) -> Mapping[str, object]:
    """Measure an unhashed v1 layout and atomically seal one strict v2 catalog."""

    plan = PaperSuitePlan.from_dict(
        _read_canonical_object(plan_path, "paper-suite plan")
    )
    layout_payload = _read_canonical_object(layout_path, "paper-point asset layout")
    layout = _normalize_layout(plan, layout_payload)
    root = _absolute_unlinked(asset_root, "asset_root", directory=True)
    paths = layout["assets"]
    assert isinstance(paths, Mapping)
    bindings, measured = _measure_layout_bindings(root, paths)
    points = layout["points"]
    assert isinstance(points, Mapping)
    # Convert immutable normalized rows back to ordinary JSON containers.
    point_payload = {
        run_id: {
            "assets": dict(row["assets"]),
            "scenario_jobs": [
                {
                    "assets": dict(job["assets"]),
                    "scenario_id": job["scenario_id"],
                }
                for job in row["scenario_jobs"]
            ],
            "timeout_seconds": row["timeout_seconds"],
        }
        for run_id, row in points.items()
    }
    catalog: Mapping[str, object] = {
        "assets": {name: dict(binding) for name, binding in bindings.items()},
        "format_version": ASSET_CATALOG_VERSION,
        "plan_sha256": plan.plan_sha256,
        "points": point_payload,
    }
    normalized = _normalize_catalog(plan, catalog)
    if model_seed_bundle_manifest is not None:
        _model_seed_bundle_preflight(
            plan,
            normalized,
            root,
            Path(model_seed_bundle_manifest),
        )
    _volume_preflight(plan, normalized, measured)
    _verify_measured_assets(measured)
    _atomic_canonical_noreplace(output_path, catalog, "sealed asset catalog")
    _verify_measured_assets(measured)
    return catalog


def _required_stages(point: PaperRunPoint) -> Set[str]:
    stages = set()
    for metric in point.metrics:
        if metric.startswith("stage_seconds."):
            stages.add(metric.split(".", 1)[1])
        elif metric.startswith("stage_resources."):
            parts = metric.split(".")
            if len(parts) >= 3:
                stages.add(parts[1])
    return stages


def _required_label_kinds(point: PaperRunPoint) -> Set[str]:
    kinds = set()
    for metric in point.metrics:
        if metric.startswith("graph."):
            kinds.add("graph_labels")
        elif metric.startswith("node."):
            kinds.add("node_labels")
        elif metric.startswith("edge."):
            kinds.add("edge_labels")
        elif metric == "community_f1":
            kinds.add("community_truth")
    return kinds


def _source_domain_label_kinds(point: PaperRunPoint) -> Set[str]:
    """Labels that must exist before a runtime community domain is derived."""

    kinds = _required_label_kinds(point)
    if _requires_runtime_community_domain(point):
        kinds.discard("graph_labels")
    return kinds


def _strict_artifact(path: Path, name: str) -> Mapping[str, object]:
    content = path.read_bytes()
    try:
        payload = parse_strict_json_object(content.decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"{name} must contain duplicate-free UTF-8 JSON") from exc
    if content != _canonical_bytes(payload) + b"\n":
        raise ValueError(f"{name} must be canonical JSON plus newline")
    return payload


def _preflight_bound_domains(
    plan: PaperSuitePlan,
    normalized: Mapping[str, object],
    measured: Mapping[str, _MeasuredAsset],
) -> None:
    available = {name: item.sha256 for name, item in measured.items()}
    points = normalized["points"]
    assert isinstance(points, Mapping)
    truth_cache: Dict[str, GroundTruthArtifact] = {}
    # A domain is the shared label/evaluation universe of a comparison cell,
    # not a method-specific execution request.  Its stage list therefore
    # covers the union requested by points sharing that domain; individual
    # executors later select the subset named by their own metric contract.
    stage_contracts: Dict[str, Set[str]] = {}
    label_contracts: Dict[str, Set[str]] = {}
    for point in plan.points:
        row = points[point.run_id]
        assert isinstance(row, Mapping)
        common = row["assets"]
        assert isinstance(common, Mapping)
        domain_name = str(common["domain"])
        stage_contracts.setdefault(domain_name, set()).update(
            _required_stages(point)
        )
        label_contracts.setdefault(domain_name, set()).update(
            _source_domain_label_kinds(point)
        )
    for point in plan.points:
        row = points[point.run_id]
        assert isinstance(row, Mapping)
        common = row["assets"]
        jobs = row["scenario_jobs"]
        assert isinstance(common, Mapping) and isinstance(jobs, tuple)
        truths: Dict[str, GroundTruthArtifact] = {}
        truth_names = []
        for job in (() if _is_stage_only_volume(point) else jobs):
            assert isinstance(job, Mapping)
            scenario_id = str(job["scenario_id"])
            truth_name = _job_asset(job, "ground_truth")
            truth_names.append(truth_name)
            if truth_name not in truth_cache:
                truth_cache[truth_name] = GroundTruthArtifact.from_dict(
                    _strict_artifact(
                        measured[truth_name].path,
                        f"ground-truth asset {truth_name!r}",
                    )
                )
            truth = truth_cache[truth_name]
            if truth.scenario_id != scenario_id:
                raise ValueError(
                    f"ground-truth asset {truth_name!r} scenario differs from its job"
                )
            if (
                _requires_runtime_community_domain(point)
                and truth.graph_pair_labels is not None
            ):
                raise ValueError(
                    "partition-sensitive source ground truth must contain only "
                    "reviewed node/event truth; graph-pair labels are derived from "
                    "the runtime communities"
                )
            truths[scenario_id] = truth
        domain_name = str(common["domain"])
        domain, _file_sha = load_observation_domain(
            measured[domain_name].path,
            available_asset_sha256=available,
            expected_unit_id=point.unit_id,
            expected_scenario_id=point.scenario_id,
        )
        expected_scenarios = tuple(str(job["scenario_id"]) for job in jobs)
        if tuple(domain["scenario_ids"]) != expected_scenarios:
            raise ValueError("observation domain must equal canonical scenario_jobs order")
        source_assets = domain["source_assets"]
        assert isinstance(source_assets, Mapping)
        expected_sources = set(truth_names)
        domain_pricing_name = domain["llm_policy"]["pricing_asset_name"]
        if domain_pricing_name is not None:
            expected_sources.add(str(domain_pricing_name))
        if set(source_assets) != expected_sources:
            raise ValueError(
                "observation-domain source assets must equal ground truth plus its "
                "optional domain-level pricing source"
            )
        for scenario_id, truth in truths.items():
            job = next(job for job in jobs if job["scenario_id"] == scenario_id)
            truth_name = _job_asset(job, "ground_truth")
            binding = source_assets[truth_name]
            assert isinstance(binding, Mapping)
            if binding["semantic_sha256"] != truth.artifact_sha256:
                raise ValueError("domain ground-truth semantic SHA-256 mismatch")
        if set(domain["required_stages"]) != stage_contracts[domain_name]:
            raise ValueError(
                "observation-domain required stages differ from the comparison-cell "
                "metric union"
            )
        required_labels = label_contracts[domain_name]
        for field in ("graph_labels", "node_labels", "edge_labels", "community_truth"):
            present = domain[field] is not None
            if present != (field in required_labels):
                raise ValueError(
                    f"observation-domain {field} presence differs from point metrics"
                )


def _volume_preflight(
    plan: PaperSuitePlan,
    normalized: Mapping[str, object],
    measured: Mapping[str, _MeasuredAsset],
) -> None:
    points = normalized["points"]
    assert isinstance(points, Mapping)
    for point in plan.points:
        if point.rq != "RQ5" or not point.condition.startswith("audit-log-volume-gb="):
            continue
        row = points[point.run_id]
        assert isinstance(row, Mapping)
        common = row["assets"]
        assert isinstance(common, Mapping)
        volume_gb = int(point.condition.split("=", 1)[1])
        source = measured[str(common["volume_source"])]
        if source.bytes != volume_gb * 1_000_000_000:
            raise ValueError(
                "RQ5 volume_source bytes must exactly equal the selected decimal-GB slice"
            )


def _benign_truth_preflight(
    plan: PaperSuitePlan,
    normalized: Mapping[str, object],
    measured: Mapping[str, _MeasuredAsset],
) -> None:
    """Verify every RQ7 benign source has exact independent all-negative truth."""

    points = normalized["points"]
    assert isinstance(points, Mapping)
    verified = set()
    graph_config = GraphBuildConfig(prune_self_loops=False)
    for point in plan.points:
        if point.rq != "RQ7" or "camouflage" not in point.condition:
            continue
        row = points[point.run_id]
        assert isinstance(row, Mapping)
        jobs = row["scenario_jobs"]
        assert isinstance(jobs, tuple)
        for job in jobs:
            assert isinstance(job, Mapping)
            event_name = _job_asset(job, "benign_events")
            truth_name = _job_asset(job, "benign_ground_truth")
            identity = (event_name, truth_name)
            if identity in verified:
                continue
            load_benign_ground_truth(
                measured[truth_name].path,
                events_path=measured[event_name].path,
                graph_build_config=graph_config,
            )
            verified.add(identity)


def _bundle_relative(target: Path, asset_root: Path, suffix: str) -> str:
    final = target / suffix
    try:
        relative = final.relative_to(asset_root).as_posix()
    except ValueError as exc:
        raise ValueError("bundle output directory must lie beneath asset_root") from exc
    return _normalized_relative_path("bundle asset path", relative)


def _bundle_record(
    record: Mapping[str, object], staging_root: Path
) -> Mapping[str, object]:
    path = record["path"]
    assert isinstance(path, Path)
    return {
        "bytes": record["bytes"],
        "path": path.relative_to(staging_root).as_posix(),
        "sha256": record["sha256"],
    }


def materialize_recipe_bundle(
    plan_path: Union[str, Path],
    catalog_path: Union[str, Path],
    *,
    repository_root: Union[str, Path],
    asset_root: Union[str, Path],
    output_dir: Union[str, Path],
) -> Mapping[str, object]:
    """Atomically publish the complete v2 recipe/routing/assets bundle.

    ``asset_root`` resolves catalog paths and evaluator manifest paths.
    ``repository_root`` is independently measured into a generated source-tree
    asset.  ``output_dir`` must be a fresh directory below ``asset_root``.
    """

    repository = _absolute_unlinked(
        repository_root, "repository_root", directory=True
    )
    assets_root = _absolute_unlinked(asset_root, "asset_root", directory=True)
    target = Path(output_dir).expanduser()
    if not target.is_absolute():
        target = target.absolute()
    target_parent = _absolute_unlinked(
        target.parent, "bundle output parent", directory=True
    )
    target = target_parent / target.name
    try:
        target.relative_to(assets_root)
    except ValueError as exc:
        raise ValueError("bundle output directory must lie beneath asset_root") from exc
    if target.exists() or target.is_symlink():
        raise ValueError("bundle output directory already exists")

    plan_payload = _read_canonical_object(plan_path, "paper-suite plan")
    catalog_payload = _read_canonical_object(catalog_path, "paper-point asset catalog")
    plan = PaperSuitePlan.from_dict(plan_payload)
    normalized = _normalize_catalog(plan, catalog_payload)
    bindings = normalized["assets"]
    assert isinstance(bindings, Mapping)
    measured = _measure_catalog_assets(assets_root, bindings)
    recipes = _build_all_recipes(plan, normalized)
    _preflight_bound_domains(plan, normalized, measured)
    _volume_preflight(plan, normalized, measured)
    _benign_truth_preflight(plan, normalized, measured)
    source_tree = build_repository_source_tree_binding(repository)

    staging = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=str(target_parent))
    )
    published = False
    try:
        recipe_records: Dict[str, Mapping[str, object]] = {}
        recipe_index: Dict[str, object] = {}
        for point in plan.points:
            recipe = recipes[point.run_id]
            recipe_path = staging / "recipes" / f"{point.run_id}.json"
            record = _create_canonical(recipe_path, recipe)
            recipe_asset = f"recipe:{point.run_id}"
            recipe_records[point.run_id] = {
                "asset_name": recipe_asset,
                **_bundle_record(record, staging),
            }
            request_assets = recipe["request_assets"]
            assert isinstance(request_assets, list)
            row = normalized["points"][point.run_id]  # type: ignore[index]
            assert isinstance(row, Mapping)
            recipe_index[point.run_id] = {
                "asset_names": sorted({recipe_asset, *request_assets}),
                "recipe_asset": recipe_asset,
                "timeout_seconds": row["timeout_seconds"],
            }

        index = {
            "format_version": RECIPE_INDEX_VERSION,
            "plan_sha256": plan.plan_sha256,
            "recipes": recipe_index,
        }
        index_record = _create_canonical(staging / "recipe-index.json", index)
        routing = build_first_party_routing(plan, index)
        routing_record = _create_canonical(
            staging / "paper-cell-routing.json", routing
        )
        source_record = _create_canonical(
            staging / "repository-source-tree.json", source_tree.to_dict()
        )

        manifest_assets: Dict[str, Mapping[str, object]] = {
            name: {"path": item.relative_path, "sha256": item.sha256}
            for name, item in measured.items()
        }
        manifest_assets[GENERATED_SOURCE_TREE_ASSET] = {
            "path": _bundle_relative(
                target, assets_root, "repository-source-tree.json"
            ),
            "sha256": source_record["sha256"],
        }
        for run_id, record in recipe_records.items():
            manifest_assets[str(record["asset_name"])] = {
                "path": _bundle_relative(target, assets_root, str(record["path"])),
                "sha256": record["sha256"],
            }
        assets_manifest = {
            "assets": dict(sorted(manifest_assets.items())),
            "plan_sha256": plan.plan_sha256,
            "schema_version": PAPER_CELL_ASSETS_VERSION,
        }
        assets_record = _create_canonical(
            staging / "paper-cell-assets.json", assets_manifest
        )
        bundle_manifest: Dict[str, object] = {
            "catalog_sha256": _sha256_file(
                _absolute_unlinked(catalog_path, "paper-point asset catalog", directory=False)
            ),
            "files": {
                "assets": _bundle_record(assets_record, staging),
                "recipe_index": _bundle_record(index_record, staging),
                "routing": _bundle_record(routing_record, staging),
                "source_tree": _bundle_record(source_record, staging),
            },
            "format_version": BUNDLE_MANIFEST_VERSION,
            "plan_sha256": plan.plan_sha256,
            "recipe_count": len(recipe_records),
            "recipes": recipe_records,
        }
        semantic = dict(bundle_manifest)
        bundle_manifest["bundle_sha256"] = _sha256_json(semantic)
        _create_canonical(staging / "bundle-manifest.json", bundle_manifest)

        # Re-read every generated trust anchor before publication.
        _read_canonical_object(staging / "recipe-index.json", "generated recipe index")
        _read_canonical_object(staging / "paper-cell-routing.json", "generated routing")
        _read_canonical_object(staging / "paper-cell-assets.json", "generated assets")
        _read_canonical_object(staging / "bundle-manifest.json", "generated bundle manifest")
        _verify_measured_assets(measured)
        verify_repository_source_tree(source_tree, repository)
        if target.exists() or target.is_symlink():
            raise ValueError("bundle output directory appeared during materialization")
        os.rename(staging, target)
        published = True
        try:
            descriptor = os.open(target_parent, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        except OSError:
            pass
        return bundle_manifest
    finally:
        if not published and staging.exists():
            shutil.rmtree(staging)


__all__ = [
    "ASSET_CATALOG_VERSION",
    "ASSET_LAYOUT_VERSION",
    "ASSET_REQUIREMENTS_VERSION",
    "BUNDLE_MANIFEST_VERSION",
    "COMMAND_HOOKS",
    "GENERATED_SOURCE_TREE_ASSET",
    "PAPER_CELL_ASSETS_VERSION",
    "build_point_recipe",
    "describe_asset_requirements",
    "materialize_recipe_bundle",
    "point_catalog_requirements",
    "preflight_recipe_catalog",
    "scenario_contract",
    "seal_asset_catalog",
]
