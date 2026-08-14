"""Content-addressed evaluation universes for paper-cell observations.

An observation list is not evidence of completeness by itself.  This module
defines the immutable label/domain contract that every paper-cell and focused
RQ3/RQ4 evidence artifact must cover exactly.  Domain rows point back to
hash-bound source assets; evaluators may supply predictions, never labels or a
cherry-picked ID subset.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from .json_protocol import parse_strict_json_object


DOMAIN_VERSION = "attackweaver.observation-domain.v1"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_KINDS = frozenset(
    {"ground_truth", "edge_ground_truth", "community_ground_truth", "pricing"}
)
_DOMAIN_FIELDS = {
    "community_truth",
    "domain_sha256",
    "edge_labels",
    "format_version",
    "graph_labels",
    "llm_policy",
    "node_labels",
    "required_stages",
    "scenario_ids",
    "source_assets",
    "unit_id",
}


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be non-empty trimmed text")
    return value


def _require_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _require_number(name: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0
    ):
        raise ValueError(f"{name} must be finite and non-negative")
    return float(value)


def _text_array(name: str, value: object, *, allow_empty: bool = False) -> Tuple[str, ...]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be an array")
    rows = tuple(_require_text(f"{name}[{index}]", item) for index, item in enumerate(value))
    if not allow_empty and not rows:
        raise ValueError(f"{name} must not be empty")
    if len(rows) != len(set(rows)):
        raise ValueError(f"{name} must contain unique values")
    return rows


def _source_assets(value: object) -> Mapping[str, Mapping[str, str]]:
    if not isinstance(value, Mapping):
        raise ValueError("source_assets must be an object")
    result: Dict[str, Mapping[str, str]] = {}
    for raw_name, raw_binding in value.items():
        name = _require_text("source asset name", raw_name)
        if not isinstance(raw_binding, Mapping) or set(raw_binding) != {
            "file_sha256",
            "kind",
            "semantic_sha256",
        }:
            raise ValueError(f"source asset {name!r} has an invalid schema")
        kind = _require_text(f"source asset {name!r}.kind", raw_binding["kind"])
        if kind not in _SOURCE_KINDS:
            raise ValueError(f"source asset {name!r} has an unsupported kind")
        result[name] = MappingProxyType(
            {
                "file_sha256": _require_sha256(
                    f"source asset {name!r}.file_sha256",
                    raw_binding["file_sha256"],
                ),
                "kind": kind,
                "semantic_sha256": _require_sha256(
                    f"source asset {name!r}.semantic_sha256",
                    raw_binding["semantic_sha256"],
                ),
            }
        )
    return MappingProxyType(dict(sorted(result.items())))


def _label_rows(
    name: str,
    value: object,
    *,
    id_field: str,
    scenario_ids: Sequence[str],
    source_assets: Mapping[str, Mapping[str, str]],
    source_kinds: Sequence[str],
) -> Optional[Tuple[Mapping[str, object], ...]]:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty array or null")
    rows = []
    identities = set()
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping) or set(raw) != {
            id_field,
            "label",
            "scenario_id",
            "source_asset_name",
        }:
            raise ValueError(f"{name}[{index}] has an invalid schema")
        identity = _require_text(f"{name}[{index}].{id_field}", raw[id_field])
        if identity in identities:
            raise ValueError(f"{name} {id_field} values must be globally unique")
        identities.add(identity)
        scenario_id = _require_text(
            f"{name}[{index}].scenario_id", raw["scenario_id"]
        )
        if scenario_id not in scenario_ids:
            raise ValueError(f"{name}[{index}] refers to an unknown scenario")
        source_name = _require_text(
            f"{name}[{index}].source_asset_name", raw["source_asset_name"]
        )
        if source_name not in source_assets:
            raise ValueError(f"{name}[{index}] refers to an unknown source asset")
        if source_assets[source_name]["kind"] not in set(source_kinds):
            raise ValueError(f"{name}[{index}] uses the wrong source asset kind")
        label = raw["label"]
        if not isinstance(label, bool):
            raise ValueError(f"{name}[{index}].label must be boolean")
        rows.append(
            MappingProxyType(
                {
                    id_field: identity,
                    "label": label,
                    "scenario_id": scenario_id,
                    "source_asset_name": source_name,
                }
            )
        )
    covered = {str(row["scenario_id"]) for row in rows}
    if covered != set(scenario_ids):
        raise ValueError(f"{name} must cover every declared scenario")
    return tuple(rows)


def _community_rows(
    value: object,
    *,
    scenario_ids: Sequence[str],
    source_assets: Mapping[str, Mapping[str, str]],
) -> Optional[Tuple[Mapping[str, object], ...]]:
    if value is None:
        return None
    if not isinstance(value, list) or not value:
        raise ValueError("community_truth must be a non-empty array or null")
    rows = []
    seen = set()
    for index, raw in enumerate(value):
        if not isinstance(raw, Mapping) or set(raw) != {
            "scenario_id",
            "source_asset_name",
            "truth_nodes",
        }:
            raise ValueError(f"community_truth[{index}] has an invalid schema")
        scenario_id = _require_text(
            f"community_truth[{index}].scenario_id", raw["scenario_id"]
        )
        if scenario_id in seen or scenario_id not in scenario_ids:
            raise ValueError("community_truth scenario IDs must be unique and declared")
        seen.add(scenario_id)
        source_name = _require_text(
            f"community_truth[{index}].source_asset_name",
            raw["source_asset_name"],
        )
        if source_name not in source_assets:
            raise ValueError("community_truth refers to an unknown source asset")
        if source_assets[source_name]["kind"] != "community_ground_truth":
            raise ValueError("community_truth uses the wrong source asset kind")
        truth_nodes = _text_array(
            f"community_truth[{index}].truth_nodes", raw["truth_nodes"]
        )
        rows.append(
            MappingProxyType(
                {
                    "scenario_id": scenario_id,
                    "source_asset_name": source_name,
                    "truth_nodes": truth_nodes,
                }
            )
        )
    if seen != set(scenario_ids):
        raise ValueError("community_truth must cover every declared scenario exactly")
    return tuple(rows)


def _llm_policy(
    value: object,
    source_assets: Mapping[str, Mapping[str, str]],
) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != {
        "completion_cost_per_million_usd",
        "pricing_asset_name",
        "prompt_cost_per_million_usd",
        "required",
    }:
        raise ValueError("llm_policy has an invalid schema")
    required = value["required"]
    if not isinstance(required, bool):
        raise ValueError("llm_policy.required must be boolean")
    pricing_name = value["pricing_asset_name"]
    prompt_rate = value["prompt_cost_per_million_usd"]
    completion_rate = value["completion_cost_per_million_usd"]
    if required:
        pricing_name = _require_text("llm_policy.pricing_asset_name", pricing_name)
        binding = source_assets.get(pricing_name)
        if binding is None or binding["kind"] != "pricing":
            raise ValueError("llm_policy must reference a declared pricing asset")
        prompt_rate = _require_number(
            "llm_policy.prompt_cost_per_million_usd", prompt_rate
        )
        completion_rate = _require_number(
            "llm_policy.completion_cost_per_million_usd", completion_rate
        )
    elif any(item is not None for item in (pricing_name, prompt_rate, completion_rate)):
        raise ValueError("a disabled llm_policy must use null pricing fields")
    return MappingProxyType(
        {
            "completion_cost_per_million_usd": completion_rate,
            "pricing_asset_name": pricing_name,
            "prompt_cost_per_million_usd": prompt_rate,
            "required": required,
        }
    )


def observation_domain_sha256(value: Mapping[str, object]) -> str:
    content = dict(value)
    content.pop("domain_sha256", None)
    return hashlib.sha256(_canonical_bytes(content)).hexdigest()


def build_stage_only_observation_domain(
    *,
    unit_id: str,
    scenario_ids: Sequence[str],
    required_stages: Sequence[str],
) -> Mapping[str, object]:
    """Build the label-free domain used by pure timing/resource paper cells."""

    normalized_unit = _require_text("unit_id", unit_id)
    normalized_scenarios = tuple(
        _require_text(f"scenario_ids[{index}]", value)
        for index, value in enumerate(scenario_ids)
    )
    if not normalized_scenarios or len(set(normalized_scenarios)) != len(
        normalized_scenarios
    ):
        raise ValueError("scenario_ids must contain unique values")
    normalized_stages = tuple(
        sorted(
            _require_text(f"required_stages[{index}]", value)
            for index, value in enumerate(required_stages)
        )
    )
    if not normalized_stages or len(set(normalized_stages)) != len(
        normalized_stages
    ):
        raise ValueError("required_stages must contain unique values")
    payload: Dict[str, object] = {
        "community_truth": None,
        "domain_sha256": "",
        "edge_labels": None,
        "format_version": DOMAIN_VERSION,
        "graph_labels": None,
        "llm_policy": {
            "completion_cost_per_million_usd": None,
            "pricing_asset_name": None,
            "prompt_cost_per_million_usd": None,
            "required": False,
        },
        "node_labels": None,
        "required_stages": list(normalized_stages),
        "scenario_ids": list(normalized_scenarios),
        "source_assets": {},
        "unit_id": normalized_unit,
    }
    payload["domain_sha256"] = observation_domain_sha256(payload)
    return MappingProxyType(payload)


def write_stage_only_observation_domain(
    path: Union[str, Path],
    *,
    unit_id: str,
    scenario_ids: Sequence[str],
    required_stages: Sequence[str],
) -> Mapping[str, object]:
    """Create one canonical, non-overwriting label-free stage domain file."""

    payload = build_stage_only_observation_domain(
        unit_id=unit_id,
        scenario_ids=scenario_ids,
        required_stages=required_stages,
    )
    target = Path(path).expanduser()
    if not target.is_absolute():
        target = target.resolve()
    if target.is_symlink():
        raise ValueError("stage-only observation domain cannot be a symbolic link")
    target.parent.mkdir(parents=True, exist_ok=True)
    content = _canonical_bytes(payload) + b"\n"
    with target.open("xb") as handle:
        handle.write(content)
    return payload


def validate_observation_domain(
    value: Mapping[str, Any],
    *,
    available_asset_sha256: Mapping[str, str],
    expected_unit_id: str,
    expected_scenario_id: Optional[str],
) -> Mapping[str, object]:
    """Validate a complete domain and bind every source file to run assets."""

    if not isinstance(value, Mapping) or set(value) != _DOMAIN_FIELDS:
        raise ValueError("observation domain has an invalid schema")
    if value["format_version"] != DOMAIN_VERSION:
        raise ValueError("unsupported observation-domain format_version")
    unit_id = _require_text("observation domain unit_id", value["unit_id"])
    if unit_id != _require_text("expected_unit_id", expected_unit_id):
        raise ValueError("observation domain unit_id differs from the run")
    scenario_ids = _text_array("scenario_ids", value["scenario_ids"])
    if expected_scenario_id is not None and scenario_ids != (expected_scenario_id,):
        raise ValueError("observation domain must contain exactly the run scenario")
    sources = _source_assets(value["source_assets"])
    for name, binding in sources.items():
        if available_asset_sha256.get(name) != binding["file_sha256"]:
            raise ValueError(
                f"observation-domain source asset {name!r} is not bound to the run"
            )
    graph = _label_rows(
        "graph_labels",
        value["graph_labels"],
        id_field="example_id",
        scenario_ids=scenario_ids,
        source_assets=sources,
        source_kinds=("ground_truth",),
    )
    nodes = _label_rows(
        "node_labels",
        value["node_labels"],
        id_field="node_id",
        scenario_ids=scenario_ids,
        source_assets=sources,
        source_kinds=("ground_truth",),
    )
    edges = _label_rows(
        "edge_labels",
        value["edge_labels"],
        id_field="edge_id",
        scenario_ids=scenario_ids,
        source_assets=sources,
        source_kinds=("edge_ground_truth",),
    )
    communities = _community_rows(
        value["community_truth"],
        scenario_ids=scenario_ids,
        source_assets=sources,
    )
    required_stages = _text_array(
        "required_stages", value["required_stages"], allow_empty=True
    )
    llm = _llm_policy(value["llm_policy"], sources)
    referenced_sources = {
        str(row["source_asset_name"])
        for rows in (graph, nodes, edges, communities)
        if rows is not None
        for row in rows
    }
    if llm["required"]:
        referenced_sources.add(str(llm["pricing_asset_name"]))
    if referenced_sources != set(sources):
        raise ValueError(
            "observation-domain source_assets must be used exactly by its truth/pricing rows"
        )
    declared_hash = _require_sha256("domain_sha256", value["domain_sha256"])
    if observation_domain_sha256(value) != declared_hash:
        raise ValueError("observation domain SHA-256 mismatch")
    return MappingProxyType(
        {
            "community_truth": communities,
            "domain_sha256": declared_hash,
            "edge_labels": edges,
            "format_version": DOMAIN_VERSION,
            "graph_labels": graph,
            "llm_policy": llm,
            "node_labels": nodes,
            "required_stages": required_stages,
            "scenario_ids": scenario_ids,
            "source_assets": sources,
            "unit_id": unit_id,
        }
    )


def load_observation_domain(
    path: Union[str, Path],
    *,
    available_asset_sha256: Mapping[str, str],
    expected_unit_id: str,
    expected_scenario_id: Optional[str] = None,
) -> Tuple[Mapping[str, object], str]:
    """Load one canonical domain file and return its validated payload/hash."""

    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("observation domain must be a regular file")
    payload = parse_strict_json_object(source.read_text(encoding="utf-8"))
    if source.read_bytes() != _canonical_bytes(payload) + b"\n":
        raise ValueError("observation domain must use canonical JSON plus newline")
    domain = validate_observation_domain(
        payload,
        available_asset_sha256=available_asset_sha256,
        expected_unit_id=expected_unit_id,
        expected_scenario_id=expected_scenario_id,
    )
    return domain, hashlib.sha256(source.read_bytes()).hexdigest()


__all__ = [
    "DOMAIN_VERSION",
    "build_stage_only_observation_domain",
    "load_observation_domain",
    "observation_domain_sha256",
    "validate_observation_domain",
    "write_stage_only_observation_domain",
]
