"""Validate raw paper-cell evidence and derive every planned metric.

The paper-suite adapter deliberately does not accept metrics computed by an
external command.  A command emits this raw, run-bound evidence contract; the
repository-owned reducer below recomputes the requested values from item-level
labels and predictions, edge scores, node sets, resource snapshots, and token
counters.
"""

from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple, Union

from .environment_snapshot import (
    environment_snapshot_variables,
    load_environment_snapshot_file,
)
from .json_protocol import parse_strict_json_object
from .observation_domain import validate_observation_domain
from .raw_evidence_producer import (
    ExecutionRecordArtifact,
    verify_producer_provenance,
)
from .resource_monitor import ResourceSnapshot

if TYPE_CHECKING:
    from .paper_suite_runner import PaperSuiteRunSpec


EVIDENCE_VERSION = "attackweaver.paper-cell-evidence.v4"
MEASUREMENT_VERSION = "attackweaver.paper-cell-measurement.v5"
REQUEST_VERSION = "attackweaver.paper-cell-command.v3"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_OBSERVATION_KEYS = (
    "community_pairs",
    "edge_observations",
    "graph_observations",
    "llm_calls",
    "node_observations",
    "stage_resources",
    "stage_seconds",
)
_CONFUSION_KEYS = ("fn", "fp", "tn", "tp")
_RESOURCE_KEYS = (
    "elapsed_seconds",
    "gpu_available",
    "gpu_peak_allocated_bytes",
    "gpu_peak_nvidia_smi_bytes",
    "gpu_peak_reserved_bytes",
    "host_available",
    "host_peak_rss_bytes",
    "notices",
    "nvidia_smi_available",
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


def _require_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _require_number(name: str, value: object, *, non_negative: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or (non_negative and float(value) < 0)
    ):
        qualifier = "finite and non-negative" if non_negative else "finite"
        raise ValueError(f"{name} must be {qualifier}")
    return float(value)


def _binary_observations(
    value: object,
    *,
    name: str,
    id_field: str,
) -> Mapping[str, int]:
    """Derive a confusion matrix from item-level labels and predictions."""

    if value is None:
        return MappingProxyType({})
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty array or null")
    counts = {key: 0 for key in _CONFUSION_KEYS}
    seen = set()
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise TypeError(f"{name}[{index}] must be an object")
        _exact_keys(row, (id_field, "label", "predicted"), f"{name}[{index}]")
        identity = _require_text(f"{name}[{index}].{id_field}", row[id_field])
        if identity in seen:
            raise ValueError(f"{name} {id_field} values must be unique")
        seen.add(identity)
        label = row["label"]
        predicted = row["predicted"]
        if not isinstance(label, bool) or not isinstance(predicted, bool):
            raise ValueError(f"{name} labels and predictions must be boolean")
        key = (
            "tp"
            if label and predicted
            else "fn" if label else "fp" if predicted else "tn"
        )
        counts[key] += 1
    return MappingProxyType(counts)


def _ratio(numerator: int, denominator: int, name: str) -> float:
    if denominator <= 0:
        raise ValueError(f"{name} is undefined because its denominator is zero")
    return numerator / denominator


def _graph_metrics(counts: Mapping[str, int]) -> Mapping[str, float]:
    if not counts:
        return MappingProxyType({})
    tp, tn, fp, fn = (counts[name] for name in ("tp", "tn", "fp", "fn"))
    result = {
        "graph.accuracy": _ratio(tp + tn, tp + tn + fp + fn, "graph.accuracy"),
        "graph.precision": tp / (tp + fp) if tp + fp else 0.0,
    }
    if tp + fn:
        recall = tp / (tp + fn)
        result["graph.recall"] = recall
        precision = result["graph.precision"]
        result["graph.f1"] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
    if fp + tn:
        result["graph.false_positive_rate"] = fp / (fp + tn)
    return MappingProxyType(result)


def _node_metrics(counts: Mapping[str, int]) -> Mapping[str, float]:
    if not counts:
        return MappingProxyType({})
    tp, tn, fp, fn = (counts[name] for name in ("tp", "tn", "fp", "fn"))
    total = tp + tn + fp + fn
    result = {
        "node.precision": tp / (tp + fp) if tp + fp else 0.0,
        "node.workload_reduction": 1.0
        - _ratio(tp + fp, total, "node.workload_reduction"),
    }
    if tp + fn:
        result["node.coverage"] = tp / (tp + fn)
    if fp + tn:
        result["node.false_positive_rate"] = fp / (fp + tn)
    return MappingProxyType(result)


def _edge_auc(value: object) -> Mapping[str, float]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, list) or not value:
        raise ValueError("edge_observations must be a non-empty array or null")
    rows = []
    seen = set()
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise TypeError(f"edge_observations[{index}] must be an object")
        _exact_keys(row, ("edge_id", "label", "score"), f"edge_observations[{index}]")
        edge_id = _require_text(f"edge_observations[{index}].edge_id", row["edge_id"])
        if edge_id in seen:
            raise ValueError("edge_observations edge_id values must be unique")
        seen.add(edge_id)
        label = row["label"]
        if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
            raise ValueError("edge observation labels must be integer 0 or 1")
        rows.append(
            (
                edge_id,
                _require_number(f"edge_observations[{index}].score", row["score"]),
                label,
            )
        )
    positive = sum(row[2] for row in rows)
    negative = len(rows) - positive
    if positive == 0 or negative == 0:
        raise ValueError("edge.roc_auc requires both positive and negative labels")
    ordered = sorted(rows, key=lambda row: (row[1], row[0]))
    rank_by_id: Dict[str, float] = {}
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and ordered[end][1] == ordered[start][1]:
            end += 1
        rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            rank_by_id[ordered[position][0]] = rank
        start = end
    positive_rank_sum = sum(
        rank_by_id[edge_id] for edge_id, _, label in rows if label == 1
    )
    auc = (positive_rank_sum - positive * (positive + 1) / 2.0) / (positive * negative)
    return MappingProxyType({"edge.roc_auc": auc})


def _node_set(name: str, value: object) -> Tuple[str, ...]:
    if not isinstance(value, list):
        raise TypeError(f"{name} must be an array")
    result = tuple(_require_text(f"{name} item", item) for item in value)
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicate node IDs")
    return result


def _community_metric(value: object, unit_id: str) -> Mapping[str, float]:
    if value is None:
        return MappingProxyType({})
    if not isinstance(value, list) or not value:
        raise ValueError("community_pairs must be a non-empty array or null")
    values = []
    scenario_ids = set()
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise TypeError(f"community_pairs[{index}] must be an object")
        _exact_keys(
            row,
            ("candidate_nodes", "scenario_id", "truth_nodes"),
            f"community_pairs[{index}]",
        )
        scenario_id = _require_text(
            f"community_pairs[{index}].scenario_id", row["scenario_id"]
        )
        if scenario_id in scenario_ids:
            raise ValueError("community_pairs scenario_id values must be unique")
        scenario_ids.add(scenario_id)
        candidate = set(
            _node_set(
                f"community_pairs[{index}].candidate_nodes", row["candidate_nodes"]
            )
        )
        truth = set(
            _node_set(f"community_pairs[{index}].truth_nodes", row["truth_nodes"])
        )
        if not candidate and not truth:
            raise ValueError("community F1 is undefined for two empty node sets")
        values.append(2 * len(candidate & truth) / (len(candidate) + len(truth)))
    if unit_id == "all-26-paper-scenarios" and len(values) != 26:
        raise ValueError("the all-26 partition cell requires exactly 26 scenario pairs")
    return MappingProxyType({"community_f1": sum(values) / len(values)})


def _stage_metrics(
    seconds_value: object,
    resources_value: object,
    required_stages: Sequence[str],
) -> Mapping[str, float]:
    if not isinstance(seconds_value, Mapping):
        raise TypeError("stage_seconds must be an object")
    if not isinstance(resources_value, Mapping):
        raise TypeError("stage_resources must be an object")
    if set(seconds_value) != set(required_stages) or set(resources_value) != set(
        required_stages
    ):
        raise ValueError(
            "stage observations must cover the domain's required stages exactly"
        )
    metrics: Dict[str, float] = {}
    stage_seconds: Dict[str, float] = {}
    for raw_stage, raw_seconds in seconds_value.items():
        stage = _require_text("stage_seconds name", raw_stage)
        seconds = _require_number(
            f"stage_seconds.{stage}", raw_seconds, non_negative=True
        )
        stage_seconds[stage] = seconds
        metrics[f"stage_seconds.{stage}"] = seconds
    for raw_stage, raw_snapshot in resources_value.items():
        stage = _require_text("stage_resources name", raw_stage)
        if not isinstance(raw_snapshot, Mapping):
            raise TypeError(f"stage_resources.{stage} must be an object")
        _exact_keys(raw_snapshot, _RESOURCE_KEYS, f"stage_resources.{stage}")
        notices = raw_snapshot["notices"]
        if not isinstance(notices, list) or any(
            not isinstance(notice, str) for notice in notices
        ):
            raise ValueError(f"stage_resources.{stage}.notices must be a text array")
        for field in ("host_available", "gpu_available", "nvidia_smi_available"):
            if not isinstance(raw_snapshot[field], bool):
                raise ValueError(f"stage_resources.{stage}.{field} must be boolean")
        snapshot = ResourceSnapshot(
            elapsed_seconds=raw_snapshot["elapsed_seconds"],
            host_peak_rss_bytes=raw_snapshot["host_peak_rss_bytes"],
            gpu_peak_allocated_bytes=raw_snapshot["gpu_peak_allocated_bytes"],
            gpu_peak_reserved_bytes=raw_snapshot["gpu_peak_reserved_bytes"],
            gpu_peak_nvidia_smi_bytes=raw_snapshot["gpu_peak_nvidia_smi_bytes"],
            host_available=raw_snapshot["host_available"],
            gpu_available=raw_snapshot["gpu_available"],
            nvidia_smi_available=raw_snapshot["nvidia_smi_available"],
            notices=tuple(notices),
        )
        seconds = stage_seconds[stage]
        tolerance = max(1e-9, 1e-6 * max(seconds, snapshot.elapsed_seconds))
        if abs(snapshot.elapsed_seconds - seconds) > tolerance:
            raise ValueError(
                f"stage_resources.{stage}.elapsed_seconds differs from stage_seconds"
            )
        for field in (
            "host_peak_rss_bytes",
            "gpu_peak_allocated_bytes",
            "gpu_peak_reserved_bytes",
            "gpu_peak_nvidia_smi_bytes",
        ):
            measured = getattr(snapshot, field)
            if measured is not None:
                metrics[f"stage_resources.{stage}.{field}"] = float(measured)
    return MappingProxyType(dict(sorted(metrics.items())))


def _llm_metrics(
    value: object, policy: Mapping[str, object]
) -> Mapping[str, float]:
    required = policy["required"]
    if not isinstance(required, bool):  # pragma: no cover - domain validator guards this
        raise TypeError("llm policy required flag is invalid")
    if not required:
        if value is not None:
            raise ValueError("non-LLM cells must use null llm_calls")
        return MappingProxyType({})
    if not isinstance(value, list) or not value:
        raise ValueError("LLM cells require a non-empty llm_calls array")
    prompt_rate = _require_number(
        "domain prompt price",
        policy["prompt_cost_per_million_usd"],
        non_negative=True,
    )
    completion_rate = _require_number(
        "domain completion price",
        policy["completion_cost_per_million_usd"],
        non_negative=True,
    )
    prompt_tokens = 0
    completion_tokens = 0
    estimated_cost = 0.0
    call_ids = set()
    for index, row in enumerate(value):
        if not isinstance(row, Mapping):
            raise TypeError(f"llm_calls[{index}] must be an object")
        _exact_keys(
            row,
            (
                "call_id",
                "completion_tokens",
                "prompt_tokens",
                "usage_source_sha256",
            ),
            f"llm_calls[{index}]",
        )
        call_id = _require_text(f"llm_calls[{index}].call_id", row["call_id"])
        if call_id in call_ids:
            raise ValueError("llm_calls call_id values must be unique")
        call_ids.add(call_id)
        row_prompt_tokens = _require_count(
            f"llm_calls[{index}].prompt_tokens", row["prompt_tokens"]
        )
        row_completion_tokens = _require_count(
            f"llm_calls[{index}].completion_tokens", row["completion_tokens"]
        )
        _measurement_sha256(
            f"llm_calls[{index}].usage_source_sha256",
            row["usage_source_sha256"],
        )
        prompt_tokens += row_prompt_tokens
        completion_tokens += row_completion_tokens
        estimated_cost += (
            row_prompt_tokens * prompt_rate + row_completion_tokens * completion_rate
        ) / 1_000_000.0
    return MappingProxyType(
        {
            "llm_calls": float(len(value)),
            "prompt_tokens": float(prompt_tokens),
            "completion_tokens": float(completion_tokens),
            "total_tokens": float(prompt_tokens + completion_tokens),
            "estimated_cost_usd": estimated_cost,
        }
    )


def _domain_labels(
    rows: object, *, id_field: str, name: str
) -> Optional[Mapping[str, bool]]:
    if rows is None:
        return None
    if not isinstance(rows, tuple):
        raise TypeError(f"normalized domain {name} is invalid")
    result: Dict[str, bool] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError(f"normalized domain {name} row is invalid")
        result[str(row[id_field])] = bool(row["label"])
    return MappingProxyType(result)


def _observation_labels(
    rows: object,
    *,
    id_field: str,
    label_is_boolean: bool,
    name: str,
) -> Optional[Mapping[str, bool]]:
    if rows is None:
        return None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{name} must be a non-empty array or null")
    result: Dict[str, bool] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"{name}[{index}] must be an object")
        identity = _require_text(f"{name}[{index}].{id_field}", row.get(id_field))
        if identity in result:
            raise ValueError(f"{name} {id_field} values must be unique")
        label = row.get("label")
        if label_is_boolean:
            if not isinstance(label, bool):
                raise ValueError(f"{name} labels must be boolean")
            result[identity] = label
        else:
            if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
                raise ValueError(f"{name} labels must be integer 0 or 1")
            result[identity] = bool(label)
    return MappingProxyType(result)


def _validate_domain_coverage(
    observations: Mapping[str, Any], domain: Mapping[str, object]
) -> None:
    for observation_key, domain_key, id_field, boolean_label in (
        ("graph_observations", "graph_labels", "example_id", True),
        ("node_observations", "node_labels", "node_id", True),
        ("edge_observations", "edge_labels", "edge_id", False),
    ):
        observed = _observation_labels(
            observations[observation_key],
            id_field=id_field,
            label_is_boolean=boolean_label,
            name=observation_key,
        )
        expected = _domain_labels(
            domain[domain_key], id_field=id_field, name=domain_key
        )
        if observed != expected:
            observed_ids = set() if observed is None else set(observed)
            expected_ids = set() if expected is None else set(expected)
            raise ValueError(
                f"{observation_key} differs from its complete evaluation domain; "
                f"missing={sorted(expected_ids - observed_ids)}, "
                f"extra={sorted(observed_ids - expected_ids)}"
            )

    community_rows = observations["community_pairs"]
    domain_rows = domain["community_truth"]
    if community_rows is None or domain_rows is None:
        if community_rows is not None or domain_rows is not None:
            raise ValueError("community observations differ from their domain")
    else:
        if not isinstance(community_rows, list) or not isinstance(domain_rows, tuple):
            raise TypeError("community observations or domain are invalid")
        expected_truth = {
            str(row["scenario_id"]): tuple(row["truth_nodes"])
            for row in domain_rows
            if isinstance(row, Mapping)
        }
        observed_truth: Dict[str, Tuple[str, ...]] = {}
        for index, row in enumerate(community_rows):
            if not isinstance(row, Mapping):
                raise TypeError(f"community_pairs[{index}] must be an object")
            scenario_id = _require_text(
                f"community_pairs[{index}].scenario_id", row.get("scenario_id")
            )
            if scenario_id in observed_truth:
                raise ValueError("community_pairs scenario IDs must be unique")
            observed_truth[scenario_id] = _node_set(
                f"community_pairs[{index}].truth_nodes", row.get("truth_nodes")
            )
        if observed_truth != expected_truth:
            raise ValueError(
                "community_pairs must cover the exact scenario/truth domain"
            )


def derive_observation_metrics(
    observations: Mapping[str, Any],
    *,
    planned_metrics: Sequence[str],
    unit_id: str,
    scenario_id: Optional[str],
    evaluation_domain: Mapping[str, Any],
    available_asset_sha256: Mapping[str, str],
) -> Mapping[str, float]:
    """Derive an exact metric contract from item-level observations.

    This reducer is shared by the complete paper-suite runner and the focused
    RQ3/RQ4 runners.  Neither execution path may accept aggregate confusion
    counts or evaluator-supplied metric values.
    """

    if not isinstance(observations, Mapping):
        raise TypeError("paper-cell evidence observations must be an object")
    _exact_keys(observations, _OBSERVATION_KEYS, "paper-cell observations")
    metrics = tuple(
        _require_text(f"planned_metrics[{index}]", name)
        for index, name in enumerate(planned_metrics)
    )
    if not metrics or len(set(metrics)) != len(metrics):
        raise ValueError("planned_metrics must contain unique metric names")
    normalized_unit_id = _require_text("unit_id", unit_id)
    domain = validate_observation_domain(
        evaluation_domain,
        available_asset_sha256=available_asset_sha256,
        expected_unit_id=normalized_unit_id,
        expected_scenario_id=scenario_id,
    )
    _validate_domain_coverage(observations, domain)

    derived: Dict[str, float] = {}
    sources = (
        _graph_metrics(
            _binary_observations(
                observations["graph_observations"],
                name="graph_observations",
                id_field="example_id",
            )
        ),
        _node_metrics(
            _binary_observations(
                observations["node_observations"],
                name="node_observations",
                id_field="node_id",
            )
        ),
        _edge_auc(observations["edge_observations"]),
        _community_metric(observations["community_pairs"], normalized_unit_id),
        _stage_metrics(
            observations["stage_seconds"],
            observations["stage_resources"],
            domain["required_stages"],
        ),
        _llm_metrics(observations["llm_calls"], domain["llm_policy"]),
    )
    for source in sources:
        overlap = set(derived) & set(source)
        if overlap:
            raise ValueError(f"duplicate derived metrics: {sorted(overlap)}")
        derived.update(source)
    missing = set(metrics) - set(derived)
    if missing:
        raise ValueError(
            f"paper-cell evidence cannot derive planned metrics: {sorted(missing)}"
        )
    return MappingProxyType({name: derived[name] for name in metrics})


def derive_paper_cell_metrics(
    specification: "PaperSuiteRunSpec",
    evidence: Mapping[str, Any],
    *,
    request_sha256: str,
    available_asset_sha256: Mapping[str, str],
    verified_runtime_domain_outputs: Optional[Mapping[str, str]] = None,
    relocated_sources: Optional[Mapping[str, Union[str, Path]]] = None,
    environment_snapshot_path: Optional[Union[str, Path]] = None,
    environment_snapshot_file_sha256: Optional[str] = None,
) -> Mapping[str, float]:
    """Validate one evidence record and return exactly the planned metrics."""

    if not hasattr(specification, "point") or not hasattr(specification, "spec_sha256"):
        raise TypeError("specification must be a PaperSuiteRunSpec")
    _exact_keys(
        evidence,
        (
            "domain_asset_name",
            "domain_file_sha256",
            "domain_output_id",
            "domain_template_file_sha256",
            "evaluation_domain",
            "format_version",
            "observations",
            "producer_provenance",
            "request_sha256",
            "run_id",
            "seed",
            "spec_sha256",
        ),
        "paper-cell evidence",
    )
    if evidence["format_version"] != EVIDENCE_VERSION:
        raise ValueError("unsupported paper-cell evidence format_version")
    if evidence["request_sha256"] != request_sha256:
        raise ValueError("paper-cell evidence does not bind the current request")
    if evidence["run_id"] != specification.point.run_id:
        raise ValueError("paper-cell evidence run_id mismatch")
    if evidence["spec_sha256"] != specification.spec_sha256:
        raise ValueError("paper-cell evidence spec_sha256 mismatch")
    if evidence["seed"] != specification.point.seed:
        raise ValueError("paper-cell evidence seed mismatch")
    provenance = verify_producer_provenance(
        evidence,
        relocated_sources=relocated_sources,
    )
    if (environment_snapshot_path is None) != (
        environment_snapshot_file_sha256 is None
    ):
        raise ValueError(
            "environment snapshot path and file SHA-256 must be supplied together"
        )
    if environment_snapshot_path is not None:
        expected_path = str(Path(environment_snapshot_path).resolve(strict=False))
        expected_digest = _measurement_sha256(
            "environment_snapshot_file_sha256",
            environment_snapshot_file_sha256,
        )
        matches = [
            row
            for row in provenance["sources"]
            if row["role"] == "environment_snapshot"
        ]
        if len(matches) != 1 or (
            matches[0]["path"], matches[0]["file_sha256"]
        ) != (expected_path, expected_digest):
            raise ValueError(
                "paper-cell producer provenance is not bound to the measured "
                "environment snapshot"
            )
    domain_asset_name = _require_text(
        "paper-cell evidence domain_asset_name", evidence["domain_asset_name"]
    )
    domain_file_sha256 = _measurement_sha256(
        "paper-cell evidence domain_file_sha256", evidence["domain_file_sha256"]
    )
    domain_template_file_sha256 = _measurement_sha256(
        "paper-cell evidence domain_template_file_sha256",
        evidence["domain_template_file_sha256"],
    )
    if available_asset_sha256.get(domain_asset_name) != domain_template_file_sha256:
        raise ValueError(
            "paper-cell evidence domain template is not a bound request asset"
        )
    domain_output_id = evidence["domain_output_id"]
    if domain_output_id is None:
        if domain_file_sha256 != domain_template_file_sha256:
            raise ValueError(
                "static paper-cell evidence domain differs from its request asset"
            )
    else:
        domain_output_id = _require_text(
            "paper-cell evidence domain_output_id", domain_output_id
        )
        if (
            verified_runtime_domain_outputs is None
            or verified_runtime_domain_outputs.get(domain_output_id)
            != domain_file_sha256
        ):
            raise ValueError(
                "runtime paper-cell evidence domain is outside the verified recipe "
                "output closure"
            )
    domain = evidence["evaluation_domain"]
    if not isinstance(domain, Mapping):
        raise TypeError("paper-cell evidence evaluation_domain must be an object")
    domain_assets = dict(available_asset_sha256)
    for row in provenance["sources"]:
        role = str(row["role"])
        if not role.startswith("ground_truth:"):
            continue
        asset_name = role[len("ground_truth:") :]
        digest = str(row["file_sha256"])
        existing = domain_assets.get(asset_name)
        if existing is not None and existing != digest:
            raise ValueError(
                "producer ground-truth alias conflicts with a request asset"
            )
        domain_assets[asset_name] = digest
    return derive_observation_metrics(
        evidence["observations"],
        planned_metrics=specification.point.metrics,
        unit_id=specification.point.unit_id,
        scenario_id=specification.point.scenario_id,
        evaluation_domain=domain,
        available_asset_sha256=domain_assets,
    )


def _provenance_source_path(
    provenance: Mapping[str, object],
    role: str,
    *,
    relocated_sources: Optional[Mapping[str, Union[str, Path]]],
) -> Tuple[Path, Mapping[str, object]]:
    raw_sources = provenance.get("sources")
    if not isinstance(raw_sources, tuple):
        raise ValueError("producer provenance sources are invalid")
    matches = [
        row
        for row in raw_sources
        if isinstance(row, Mapping) and row.get("role") == role
    ]
    if len(matches) != 1:
        raise ValueError(f"producer provenance must bind exactly one {role!r} source")
    row = matches[0]
    digest = _measurement_sha256(
        f"producer provenance source {role!r} SHA-256", row.get("file_sha256")
    )
    declared = Path(_require_text(f"producer provenance source {role!r}", row.get("path")))
    try:
        path = _absolute_regular_file(declared, f"producer provenance source {role!r}")
    except ValueError:
        relocated = None
        if relocated_sources is not None:
            raw_relocated = relocated_sources.get(digest)
            if raw_relocated is not None:
                relocated = Path(raw_relocated)
        if relocated is None:
            raise
        path = _absolute_regular_file(
            relocated, f"relocated producer provenance source {role!r}"
        )
    if _sha256_file(path) != digest:
        raise ValueError(f"producer provenance source {role!r} bytes changed")
    return path, row


def _canonical_recipe_object(path: Path) -> Mapping[str, Any]:
    try:
        content = path.read_bytes()
        recipe = parse_strict_json_object(content.decode("utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError("runtime-domain recipe must be canonical strict JSON") from exc
    if content != json.dumps(
        recipe,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8") + b"\n":
        raise ValueError("runtime-domain recipe must be canonical JSON plus newline")
    _exact_keys(
        recipe,
        (
            "domain",
            "final",
            "format_version",
            "ground_truth",
            "operation",
            "pricing",
            "pricing_source_document",
            "recipe_sha256",
            "request_assets",
            "source_tree",
            "spec_sha256",
            "stages",
        ),
        "runtime-domain recipe",
    )
    if recipe["format_version"] != "attackweaver.paper-point-execution.v1":
        raise ValueError("unsupported runtime-domain recipe format_version")
    declared = _measurement_sha256(
        "runtime-domain recipe_sha256", recipe["recipe_sha256"]
    )
    semantic = dict(recipe)
    semantic.pop("recipe_sha256")
    if hashlib.sha256(
        json.dumps(
            semantic,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest() != declared:
        raise ValueError("runtime-domain recipe SHA-256 mismatch")
    return recipe


def verify_paper_cell_domain_output_closure(
    evidence: Mapping[str, Any],
    provenance: Mapping[str, object],
    *,
    request_command: Sequence[str],
    request_asset_paths: Mapping[str, Union[str, Path]],
    request_asset_sha256: Mapping[str, str],
    request_sha256: str,
    run_id: str,
    spec_sha256: str,
    relocated_sources: Optional[Mapping[str, Union[str, Path]]] = None,
) -> Mapping[str, str]:
    """Verify a dynamic domain through recipe, execution, and output bytes.

    Static domains are a separate tagged case and must equal their selected
    template byte-for-byte.  A dynamic domain is accepted only when the bound
    recipe declares it as an ``observation_domain`` output and the verified
    execution record proves that the owning command wrote those exact bytes.
    """

    domain_asset_name = _require_text(
        "paper-cell evidence domain_asset_name", evidence.get("domain_asset_name")
    )
    domain_file_sha256 = _measurement_sha256(
        "paper-cell evidence domain_file_sha256", evidence.get("domain_file_sha256")
    )
    domain_template_file_sha256 = _measurement_sha256(
        "paper-cell evidence domain_template_file_sha256",
        evidence.get("domain_template_file_sha256"),
    )
    if request_asset_sha256.get(domain_asset_name) != domain_template_file_sha256:
        raise ValueError("paper-cell domain template is not a selected request asset")
    _, copied_domain_source = _provenance_source_path(
        provenance, "domain", relocated_sources=relocated_sources
    )
    if copied_domain_source.get("file_sha256") != domain_file_sha256:
        raise ValueError("paper-cell domain differs from its producer source")

    raw_output_id = evidence.get("domain_output_id")
    if raw_output_id is None:
        if domain_file_sha256 != domain_template_file_sha256:
            raise ValueError("static paper-cell domain differs from its template")
        return MappingProxyType({})

    output_id = _require_text("paper-cell domain_output_id", raw_output_id)
    if (
        len(request_command) != 6
        or request_command[1:5]
        != ["-m", "attackweaver.cli", "execute-paper-point", "--recipe-asset"]
    ):
        raise ValueError("runtime domain requires the first-party recipe executor")
    recipe_asset_name = _require_text(
        "runtime-domain recipe asset", request_command[5]
    )
    raw_recipe_path = request_asset_paths.get(recipe_asset_name)
    recipe_digest = request_asset_sha256.get(recipe_asset_name)
    if raw_recipe_path is None or recipe_digest is None:
        raise ValueError("runtime-domain recipe is not a selected request asset")
    recipe_path = _absolute_regular_file(
        Path(raw_recipe_path), "runtime-domain selected recipe"
    )
    if _sha256_file(recipe_path) != _measurement_sha256(
        "runtime-domain recipe asset SHA-256", recipe_digest
    ):
        raise ValueError("runtime-domain recipe bytes differ from their request binding")
    recipe = _canonical_recipe_object(recipe_path)
    if recipe["spec_sha256"] != spec_sha256:
        raise ValueError("runtime-domain recipe specification mismatch")
    raw_domain_binding = recipe["domain"]
    if not isinstance(raw_domain_binding, Mapping) or dict(raw_domain_binding) != {
        "asset_name": domain_asset_name,
        "output": output_id,
    }:
        raise ValueError("runtime-domain evidence differs from the recipe domain binding")

    raw_stages = recipe["stages"]
    if not isinstance(raw_stages, list) or not raw_stages:
        raise ValueError("runtime-domain recipe requires executable stages")
    owners = []
    for stage_index, raw_stage in enumerate(raw_stages):
        if not isinstance(raw_stage, Mapping):
            raise TypeError(f"runtime-domain recipe stage[{stage_index}] must be an object")
        _exact_keys(raw_stage, ("commands", "name"), f"runtime-domain stage[{stage_index}]")
        raw_commands = raw_stage["commands"]
        if not isinstance(raw_commands, list) or not raw_commands:
            raise ValueError("runtime-domain recipe stages require commands")
        for command_index, raw_command in enumerate(raw_commands):
            if not isinstance(raw_command, Mapping):
                raise TypeError("runtime-domain recipe command must be an object")
            _exact_keys(
                raw_command,
                (
                    "arguments",
                    "command_id",
                    "outputs",
                    "source_asset",
                    "subcommand",
                    "timeout_seconds",
                ),
                f"runtime-domain stage[{stage_index}].commands[{command_index}]",
            )
            raw_outputs = raw_command["outputs"]
            if not isinstance(raw_outputs, Mapping):
                raise TypeError("runtime-domain command outputs must be an object")
            if output_id in raw_outputs:
                owners.append(raw_command)
    if len(owners) != 1:
        raise ValueError("runtime domain must have exactly one recipe output owner")
    owner = owners[0]
    raw_definition = owner["outputs"][output_id]  # type: ignore[index]
    if not isinstance(raw_definition, Mapping):
        raise TypeError("runtime-domain output definition must be an object")
    _exact_keys(
        raw_definition,
        ("path", "role", "scenario_id"),
        "runtime-domain output definition",
    )
    if raw_definition["role"] != "observation_domain" or raw_definition["scenario_id"] is not None:
        raise ValueError("runtime domain must use an unscoped observation_domain output")
    relative_output = Path(
        _require_text("runtime-domain output path", raw_definition["path"])
    )
    if (
        relative_output.is_absolute()
        or ".." in relative_output.parts
        or relative_output.as_posix() != raw_definition["path"]
    ):
        raise ValueError("runtime-domain output path must be normalized and relative")
    raw_arguments = owner["arguments"]
    if not isinstance(raw_arguments, list):
        raise TypeError("runtime-domain owner arguments must be an array")
    output_token_indices = [
        index
        for index, token in enumerate(raw_arguments)
        if isinstance(token, Mapping) and dict(token) == {"output": output_id}
    ]
    if (
        len(output_token_indices) != 1
        or output_token_indices[0] == 0
        or raw_arguments[output_token_indices[0] - 1] != {"literal": "--output"}
    ):
        raise ValueError("runtime-domain owner must write its output through --output")

    execution_path, _ = _provenance_source_path(
        provenance, "execution_record", relocated_sources=relocated_sources
    )
    try:
        execution_payload = parse_strict_json_object(
            execution_path.read_text(encoding="utf-8")
        )
        execution = ExecutionRecordArtifact.from_dict(execution_payload)
    except (OSError, UnicodeError, TypeError, ValueError) as exc:
        raise ValueError("runtime-domain execution record is invalid") from exc
    if (
        execution.output_kind != "paper_cell"
        or execution.run_id != run_id
        or execution.spec_sha256 != spec_sha256
        or execution.request_sha256 != request_sha256
    ):
        raise ValueError("runtime-domain execution record binding mismatch")
    command_id = _require_text("runtime-domain command_id", owner["command_id"])
    execution_commands = [
        command for command in execution.commands if command["command_id"] == command_id
    ]
    if len(execution_commands) != 1:
        raise ValueError("runtime-domain owner is absent from the execution record")
    executed = execution_commands[0]
    subcommand = _require_text("runtime-domain subcommand", owner["subcommand"])
    argv = tuple(executed["argv"])
    if len(argv) != 4 + len(raw_arguments) or argv[1:4] != (
        "-m",
        "attackweaver.cli",
        subcommand,
    ):
        raise ValueError("runtime-domain execution argv differs from its recipe owner")
    output_path = Path(argv[4 + output_token_indices[0]])
    if not output_path.is_absolute():
        raise ValueError("runtime-domain executed output path must be absolute")
    expected_tail = ("evidence-sources", run_id, "outputs", *relative_output.parts)
    if tuple(output_path.parts[-len(expected_tail) :]) != expected_tail:
        raise ValueError("runtime-domain executed output path differs from its recipe path")
    sources_by_role = {str(row["role"]): row for row in execution.sources}
    output_sources = [
        sources_by_role[role]
        for role in executed["output_roles"]
        if role in sources_by_role and sources_by_role[role]["path"] == str(output_path)
    ]
    if len(output_sources) != 1 or output_sources[0]["file_sha256"] != domain_file_sha256:
        raise ValueError("runtime-domain output bytes are not bound to the owner command")
    execution_source_role = f"execution_record_source:{output_sources[0]['role']}"
    _, provenance_output = _provenance_source_path(
        provenance, execution_source_role, relocated_sources=relocated_sources
    )
    if (
        provenance_output.get("path") != str(output_path)
        or provenance_output.get("file_sha256") != domain_file_sha256
    ):
        raise ValueError("runtime-domain output is outside producer provenance")
    return MappingProxyType({output_id: domain_file_sha256})


def _measurement_sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _measurement_relative_path(name: str, value: object) -> Path:
    text = _require_text(name, value)
    path = Path(text)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise ValueError(f"{name} must be a normalized workspace-relative path")
    return path


def _workspace_regular_file(root: Path, relative: Path, name: str) -> Path:
    """Resolve one workspace file without accepting linked path components."""

    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{name} cannot traverse a symbolic link")
    if not current.is_file():
        raise ValueError(f"{name} must be a regular workspace file")
    resolved = current.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{name} escapes the workspace") from exc
    return resolved


def _absolute_regular_file(path: Path, name: str) -> Path:
    """Open-boundary validation that rejects a linked leaf or ancestor."""

    candidate = path.expanduser()
    if not candidate.is_absolute():
        raise ValueError(f"{name} path must be absolute")
    current = Path(candidate.anchor)
    for part in candidate.parts[1:]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"{name} cannot traverse a symbolic link")
    if not candidate.is_file():
        raise ValueError(f"{name} must be an existing regular file")
    return candidate.resolve()


def _verified_file_binding(
    value: object,
    name: str,
    *,
    within_root: Optional[Path] = None,
    relocated_dependencies: Optional[Mapping[str, Path]] = None,
) -> Tuple[Path, str]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be an object")
    _exact_keys(value, ("bytes", "path", "sha256"), name)
    size = _require_count(f"{name}.bytes", value["bytes"])
    declared_path = Path(_require_text(f"{name}.path", value["path"]))
    if not declared_path.is_absolute():
        raise ValueError(f"{name} path must be absolute")
    if within_root is not None:
        try:
            declared_path.relative_to(within_root)
        except ValueError as exc:
            raise ValueError(f"{name} escapes its declared workspace") from exc
    digest = _measurement_sha256(f"{name}.sha256", value["sha256"])
    try:
        path = _absolute_regular_file(declared_path, name)
    except ValueError:
        relocated = None if relocated_dependencies is None else relocated_dependencies.get(digest)
        if relocated is None:
            raise
        path = _absolute_regular_file(relocated, f"relocated {name}")
    if path.stat().st_size != size or _sha256_file(path) != digest:
        raise ValueError(f"{name} bytes differ from its binding")
    return path, digest


def _verified_environment_snapshot_binding(
    value: object,
    *,
    within_root: Path,
    relocated_dependencies: Optional[Mapping[str, Path]],
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError("measurement.environment_snapshot must be an object")
    _exact_keys(
        value,
        ("file", "snapshot_sha256"),
        "measurement.environment_snapshot",
    )
    raw_file = value["file"]
    path, file_sha256 = _verified_file_binding(
        raw_file,
        "measurement.environment_snapshot.file",
        within_root=within_root,
        relocated_dependencies=relocated_dependencies,
    )
    snapshot_sha256 = _measurement_sha256(
        "measurement.environment_snapshot.snapshot_sha256",
        value["snapshot_sha256"],
    )
    try:
        snapshot, _, _ = load_environment_snapshot_file(
            path,
            expected_file_sha256=file_sha256,
            expected_snapshot_sha256=snapshot_sha256,
        )
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid measured environment snapshot: {error}") from error
    assert isinstance(raw_file, Mapping)
    return MappingProxyType(
        {
            "actual_path": path,
            "declared_path": str(raw_file["path"]),
            "file_sha256": file_sha256,
            "snapshot": snapshot,
            "snapshot_sha256": snapshot_sha256,
        }
    )


def _request_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _verify_request_binding(
    specification: "PaperSuiteRunSpec",
    request: Mapping[str, Any],
    measurement: Mapping[str, Any],
    *,
    relocated_dependencies: Optional[Mapping[str, Path]],
    environment_snapshot: Mapping[str, object],
) -> Tuple[str, Mapping[str, str], Mapping[str, Path]]:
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
        "paper-cell request",
    )
    if request["protocol"] != REQUEST_VERSION:
        raise ValueError("unsupported paper-cell request protocol")
    if request["specification"] != specification.to_dict():
        raise ValueError("paper-cell request specification mismatch")
    if request["route_id"] != measurement["route_id"]:
        raise ValueError("paper-cell request route_id mismatch")
    workspace_root = Path(
        _require_text("request.workspace_root", request["workspace_root"])
    )
    if not workspace_root.is_absolute():
        raise ValueError("request.workspace_root must be absolute")
    workspace_root = workspace_root.resolve()
    assets_manifest_path, assets_manifest_sha256 = _verified_file_binding(
        request["assets_manifest"],
        "request.assets_manifest",
        relocated_dependencies=relocated_dependencies,
    )
    del assets_manifest_path
    if assets_manifest_sha256 != measurement["assets_manifest_sha256"]:
        raise ValueError("paper-cell request assets manifest SHA-256 mismatch")
    routing_manifest_path, routing_manifest_sha256 = _verified_file_binding(
        request["routing_manifest"],
        "request.routing_manifest",
        relocated_dependencies=relocated_dependencies,
    )
    del routing_manifest_path
    if routing_manifest_sha256 != measurement["routing_manifest_sha256"]:
        raise ValueError("paper-cell request routing manifest SHA-256 mismatch")
    assets = request["assets"]
    if not isinstance(assets, Mapping) or not assets:
        raise ValueError("paper-cell request assets must be a non-empty object")
    request_asset_hashes: Dict[str, str] = {}
    request_asset_paths: Dict[str, Path] = {}
    for raw_name, raw_binding in assets.items():
        name = _require_text("request asset name", raw_name)
        request_asset_paths[name], request_asset_hashes[name] = _verified_file_binding(
            raw_binding,
            f"request asset {name!r}",
            within_root=workspace_root,
            relocated_dependencies=relocated_dependencies,
        )
    if request_asset_hashes != dict(measurement["input_asset_sha256"]):
        raise ValueError("paper-cell request input asset hashes mismatch")
    command = request["command"]
    if (
        not isinstance(command, list)
        or not command
        or any(not isinstance(value, str) or not value for value in command)
    ):
        raise ValueError("paper-cell request command must be a non-empty argv array")
    command_files = request["command_files"]
    if not isinstance(command_files, Mapping):
        raise TypeError("paper-cell request command_files must be an object")
    if "0" not in command_files:
        raise ValueError("paper-cell request must bind its executable bytes")
    for raw_index, raw_binding in command_files.items():
        index = _require_text("request command file index", raw_index)
        if not index.isdigit() or int(index) >= len(command):
            raise ValueError("paper-cell request command file binding is invalid")
        path, _ = _verified_file_binding(
            raw_binding,
            f"command_files[{index!r}]",
            relocated_dependencies=relocated_dependencies,
        )
        del path
        if raw_binding["path"] != command[int(index)]:
            raise ValueError("paper-cell command file path differs from argv")
    executable = Path(command[0])
    if not executable.is_absolute():
        raise ValueError("paper-cell request executable must be resolved")

    cwd = Path(_require_text("request.cwd", request["cwd"]))
    if not cwd.is_absolute():
        raise ValueError("paper-cell request cwd must be absolute")
    environment = request["environment_sha256"]
    if not isinstance(environment, Mapping):
        raise TypeError("paper-cell request environment_sha256 must be an object")
    for raw_name, raw_digest in environment.items():
        env_name = _require_text("environment variable name", raw_name)
        _measurement_sha256(f"environment_sha256[{env_name!r}]", raw_digest)
    expected_snapshot_variables = environment_snapshot_variables(
        Path(str(environment_snapshot["declared_path"])),
        environment_snapshot["snapshot"],  # type: ignore[arg-type]
        str(environment_snapshot["file_sha256"]),
    )
    for name, raw_value in expected_snapshot_variables.items():
        expected_digest = hashlib.sha256(raw_value.encode("utf-8")).hexdigest()
        if environment.get(name) != expected_digest:
            raise ValueError(
                "paper-cell request is not bound to its measured environment snapshot"
            )
    timeout = request["timeout_seconds"]
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(float(timeout))
        or float(timeout) <= 0
    ):
        raise ValueError("paper-cell request timeout_seconds must be finite and positive")
    return (
        _request_sha256(request),
        MappingProxyType(request_asset_hashes),
        MappingProxyType(request_asset_paths),
    )


def verify_paper_cell_measurement(
    specification: "PaperSuiteRunSpec",
    artifact_path: Union[str, Path],
    artifact_sha256: str,
    *,
    relocated_dependencies: Optional[Mapping[str, Path]] = None,
    relocated_sources: Optional[Mapping[str, Union[str, Path]]] = None,
) -> Mapping[str, float]:
    """Reopen a durable measurement, its evidence, and recompute all metrics."""

    path = Path(artifact_path).expanduser()
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError("paper-cell measurement must be an absolute regular file")
    path = path.resolve()
    expected_artifact_sha256 = _measurement_sha256("artifact_sha256", artifact_sha256)
    if _sha256_file(path) != expected_artifact_sha256:
        raise ValueError("paper-cell measurement bytes do not match artifact_sha256")
    try:
        measurement = parse_strict_json_object(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError("paper-cell measurement must be duplicate-free JSON") from exc
    _exact_keys(
        measurement,
        (
            "assets_manifest_sha256",
            "evidence_path",
            "evidence_sha256",
            "environment_snapshot",
            "format_version",
            "input_asset_sha256",
            "metrics",
            "request_path",
            "request_sha256",
            "route_id",
            "routing_manifest_sha256",
            "run_id",
            "spec_sha256",
        ),
        "paper-cell measurement",
    )
    if measurement["format_version"] != MEASUREMENT_VERSION:
        raise ValueError("unsupported paper-cell measurement format_version")
    if measurement["run_id"] != specification.point.run_id:
        raise ValueError("paper-cell measurement run_id mismatch")
    if measurement["spec_sha256"] != specification.spec_sha256:
        raise ValueError("paper-cell measurement spec_sha256 mismatch")
    declared_request_sha256 = _measurement_sha256(
        "request_sha256", measurement["request_sha256"]
    )
    for name in (
        "assets_manifest_sha256",
        "evidence_sha256",
        "routing_manifest_sha256",
    ):
        _measurement_sha256(name, measurement[name])
    _require_text("route_id", measurement["route_id"])
    input_hashes = measurement["input_asset_sha256"]
    if not isinstance(input_hashes, Mapping) or not input_hashes:
        raise ValueError("input_asset_sha256 must be a non-empty object")
    for raw_name, raw_digest in input_hashes.items():
        name = _require_text("input asset name", raw_name)
        _measurement_sha256(f"input_asset_sha256[{name!r}]", raw_digest)

    if path.parent.name != "measurements":
        raise ValueError("paper-cell measurement must reside in workspace/measurements")
    workspace_root = path.parent.parent.resolve()
    request_relative = _measurement_relative_path(
        "request_path", measurement["request_path"]
    )
    request_path = _workspace_regular_file(
        workspace_root, request_relative, "paper-cell request"
    )
    try:
        request = parse_strict_json_object(request_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError("paper-cell request must be duplicate-free JSON") from exc
    declared_workspace_root = Path(
        _require_text("request.workspace_root", request.get("workspace_root"))
    )
    if not declared_workspace_root.is_absolute():
        raise ValueError("request.workspace_root must be absolute")
    environment_snapshot = _verified_environment_snapshot_binding(
        measurement["environment_snapshot"],
        within_root=declared_workspace_root.resolve(strict=False),
        relocated_dependencies=relocated_dependencies,
    )
    (
        recomputed_request_sha256,
        request_asset_hashes,
        request_asset_paths,
    ) = _verify_request_binding(
        specification,
        request,
        measurement,
        relocated_dependencies=relocated_dependencies,
        environment_snapshot=environment_snapshot,
    )
    if recomputed_request_sha256 != declared_request_sha256:
        raise ValueError("paper-cell request bytes do not match request_sha256")

    evidence_relative = _measurement_relative_path(
        "evidence_path", measurement["evidence_path"]
    )
    evidence_path = _workspace_regular_file(
        workspace_root, evidence_relative, "paper-cell evidence"
    )
    if (
        _sha256_file(evidence_path)
        != measurement["evidence_sha256"]
    ):
        raise ValueError("paper-cell evidence bytes do not match evidence_sha256")
    try:
        evidence = parse_strict_json_object(evidence_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError("paper-cell evidence must be duplicate-free JSON") from exc
    source_relocations = (
        relocated_sources
        if relocated_sources is not None
        else relocated_dependencies
    )
    provenance = verify_producer_provenance(
        evidence,
        relocated_sources=source_relocations,
    )
    runtime_domain_outputs = verify_paper_cell_domain_output_closure(
        evidence,
        provenance,
        request_command=request["command"],
        request_asset_paths=request_asset_paths,
        request_asset_sha256=request_asset_hashes,
        request_sha256=declared_request_sha256,
        run_id=specification.point.run_id,
        spec_sha256=specification.spec_sha256,
        relocated_sources=source_relocations,
    )
    recomputed = derive_paper_cell_metrics(
        specification,
        evidence,
        request_sha256=declared_request_sha256,
        available_asset_sha256=request_asset_hashes,
        verified_runtime_domain_outputs=runtime_domain_outputs,
        relocated_sources=source_relocations,
        environment_snapshot_path=environment_snapshot["declared_path"],
        environment_snapshot_file_sha256=environment_snapshot["file_sha256"],
    )
    metrics = measurement["metrics"]
    if not isinstance(metrics, Mapping):
        raise TypeError("paper-cell measurement metrics must be an object")
    normalized: Dict[str, float] = {}
    for raw_name, raw_value in metrics.items():
        name = _require_text("paper-cell metric name", raw_name)
        normalized[name] = _require_number(f"metrics.{name}", raw_value)
    if normalized != dict(recomputed):
        raise ValueError("paper-cell measurement metrics differ from raw evidence")
    return MappingProxyType(dict(recomputed))


__all__ = [
    "EVIDENCE_VERSION",
    "MEASUREMENT_VERSION",
    "REQUEST_VERSION",
    "derive_observation_metrics",
    "derive_paper_cell_metrics",
    "verify_paper_cell_domain_output_closure",
    "verify_paper_cell_measurement",
]
