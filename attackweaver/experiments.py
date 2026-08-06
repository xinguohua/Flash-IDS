"""Strict five-run evaluation records, aggregation, sweeps, and exports.

The manuscript reports results over five runs.  This module makes that
protocol executable: a summary cannot be constructed from fewer than five
runs, repeated seeds, or records whose seeds do not match the declared plan.
Standard deviations are always the sample standard deviation (``n - 1``).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SCHEMA_VERSION = "attackweaver.evaluation.v1"
_RUN_RECORD_SCHEMA_VERSION = "attackweaver.run-record.v3"
SweepScalar = Union[str, int, float, bool]


def sha256_file(path: Union[str, Path], *, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file without loading it all into memory."""

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """Hash a value using the repository's canonical JSON representation."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _require_int(name: str, value: int, *, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _require_finite(name: str, value: float, *, minimum: float = 0.0) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    if not math.isfinite(float(value)) or float(value) < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}")


def _require_sha256(name: str, digest: str) -> None:
    if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
        raise ValueError(f"{name} must be a lowercase hexadecimal SHA-256 digest")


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

    return json.loads(payload, object_pairs_hook=reject_duplicates)


@dataclass(frozen=True)
class FiveRunPlan:
    """Exactly five distinct integer seeds, in execution order."""

    seeds: Tuple[int, int, int, int, int]

    def __post_init__(self) -> None:
        seeds = tuple(self.seeds)
        if len(seeds) != 5:
            raise ValueError("the paper-aligned evaluation requires exactly five seeds")
        for index, seed in enumerate(seeds):
            _require_int(f"seeds[{index}]", seed)
        if len(set(seeds)) != 5:
            raise ValueError("all five evaluation seeds must be distinct")
        object.__setattr__(self, "seeds", seeds)

    @classmethod
    def consecutive(cls, first_seed: int) -> "FiveRunPlan":
        _require_int("first_seed", first_seed)
        return cls(tuple(range(first_seed, first_seed + 5)))  # type: ignore[arg-type]

    def validate_records(self, records: Sequence["RunRecord"]) -> None:
        if len(records) != 5:
            raise ValueError("exactly five run records are required")
        record_seeds = [record.seed for record in records]
        if len(set(record_seeds)) != 5:
            raise ValueError("run records must use five distinct seeds")
        if set(record_seeds) != set(self.seeds):
            raise ValueError("run-record seeds do not match the five-run plan")
        run_ids = [record.run_id for record in records]
        if len(set(run_ids)) != 5:
            raise ValueError("run_id must be unique across the five runs")


@dataclass(frozen=True)
class RunRecord:
    """Complete, auditable outcome of one end-to-end evaluation run."""

    run_id: str
    seed: int
    tp: int
    tn: int
    fp: int
    fn: int
    attack_nodes_total: int
    attack_nodes_recovered: int
    stage_seconds: Mapping[str, float]
    host_peak_rss_bytes: Optional[int]
    gpu_peak_allocated_bytes: Optional[int]
    gpu_peak_reserved_bytes: Optional[int]
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
    asset_sha256: Mapping[str, str]
    config_sha256: str
    checkpoint_sha256: str
    gpu_peak_nvidia_smi_bytes: Optional[int] = None
    perturbation_manifest_sha256: Optional[str] = None
    node_confusion: Optional[Mapping[str, int]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be a non-empty string")
        _require_int("seed", self.seed)
        for name in ("tp", "tn", "fp", "fn"):
            _require_int(name, getattr(self, name))
        if self.tp + self.tn + self.fp + self.fn == 0:
            raise ValueError("the confusion matrix cannot be empty")
        if self.tp + self.fn == 0:
            raise ValueError("recall is undefined when tp + fn is zero")
        if self.fp + self.tn == 0:
            raise ValueError("false-positive rate is undefined when fp + tn is zero")

        _require_int("attack_nodes_total", self.attack_nodes_total, minimum=1)
        _require_int("attack_nodes_recovered", self.attack_nodes_recovered)
        if self.attack_nodes_recovered > self.attack_nodes_total:
            raise ValueError("attack_nodes_recovered cannot exceed attack_nodes_total")

        if not self.stage_seconds:
            raise ValueError("stage_seconds must contain at least one measured stage")
        stages: Dict[str, float] = {}
        for stage, duration in self.stage_seconds.items():
            if not isinstance(stage, str) or not stage.strip():
                raise ValueError("stage names must be non-empty strings")
            _require_finite(f"stage_seconds[{stage!r}]", duration)
            stages[stage] = float(duration)
        object.__setattr__(
            self, "stage_seconds", MappingProxyType(dict(sorted(stages.items())))
        )

        for name in (
            "host_peak_rss_bytes",
            "gpu_peak_allocated_bytes",
            "gpu_peak_reserved_bytes",
            "gpu_peak_nvidia_smi_bytes",
        ):
            value = getattr(self, name)
            if value is not None:
                _require_int(name, value)
        for name in ("llm_calls", "prompt_tokens", "completion_tokens"):
            _require_int(name, getattr(self, name))
        _require_finite("estimated_cost_usd", self.estimated_cost_usd)

        if not self.asset_sha256:
            raise ValueError("asset_sha256 must identify at least one evaluated asset")
        assets: Dict[str, str] = {}
        for asset, digest in self.asset_sha256.items():
            if not isinstance(asset, str) or not asset.strip():
                raise ValueError("asset names must be non-empty strings")
            if asset in assets:
                raise ValueError(f"duplicate asset name: {asset}")
            _require_sha256(f"asset_sha256[{asset!r}]", digest)
            assets[asset] = digest
        object.__setattr__(
            self, "asset_sha256", MappingProxyType(dict(sorted(assets.items())))
        )
        _require_sha256("config_sha256", self.config_sha256)
        _require_sha256("checkpoint_sha256", self.checkpoint_sha256)
        if self.perturbation_manifest_sha256 is not None:
            _require_sha256(
                "perturbation_manifest_sha256", self.perturbation_manifest_sha256
            )

        if self.node_confusion is not None:
            if not isinstance(self.node_confusion, Mapping):
                raise TypeError("node_confusion must be a mapping or None")
            expected = {"tp", "tn", "fp", "fn"}
            if set(self.node_confusion) != expected:
                raise ValueError(
                    "node_confusion must contain exactly tp, tn, fp, and fn"
                )
            node_counts: Dict[str, int] = {}
            for name in sorted(expected):
                value = self.node_confusion[name]
                _require_int(f"node_confusion[{name!r}]", value)
                node_counts[name] = value
            if sum(node_counts.values()) == 0:
                raise ValueError("the node confusion matrix cannot be empty")
            if node_counts["tp"] + node_counts["fn"] == 0:
                raise ValueError(
                    "node coverage is undefined when node tp + fn is zero"
                )
            if node_counts["fp"] + node_counts["tn"] == 0:
                raise ValueError(
                    "node false-positive rate is undefined when node fp + tn is zero"
                )
            if node_counts["tp"] + node_counts["fn"] != self.attack_nodes_total:
                raise ValueError(
                    "attack_nodes_total must equal node tp + fn"
                )
            if node_counts["tp"] != self.attack_nodes_recovered:
                raise ValueError(
                    "attack_nodes_recovered must equal node tp"
                )
            object.__setattr__(
                self,
                "node_confusion",
                MappingProxyType(node_counts),
            )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def numeric_metrics(self) -> Mapping[str, float]:
        """Return the strict, flat metric set used by five-run aggregation."""

        total = self.tp + self.tn + self.fp + self.fn
        precision_denominator = self.tp + self.fp
        precision = self.tp / precision_denominator if precision_denominator else 0.0
        recall = self.tp / (self.tp + self.fn)
        metrics: Dict[str, float] = {
            "accuracy": (self.tp + self.tn) / total,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0,
            "false_positive_rate": self.fp / (self.fp + self.tn),
            "tp": float(self.tp),
            "tn": float(self.tn),
            "fp": float(self.fp),
            "fn": float(self.fn),
            "attack_nodes_total": float(self.attack_nodes_total),
            "attack_nodes_recovered": float(self.attack_nodes_recovered),
            "attack_node_coverage": self.attack_nodes_recovered
            / self.attack_nodes_total,
            "llm_calls": float(self.llm_calls),
            "prompt_tokens": float(self.prompt_tokens),
            "completion_tokens": float(self.completion_tokens),
            "total_tokens": float(self.total_tokens),
            "estimated_cost_usd": float(self.estimated_cost_usd),
        }
        # The unprefixed keys above are retained for serialized v1 records and
        # callers that predate the separate node confusion matrix.  New code
        # can select the unambiguous graph.* and node.* namespaces.
        for name in (
            "accuracy",
            "precision",
            "recall",
            "f1",
            "false_positive_rate",
            "tp",
            "tn",
            "fp",
            "fn",
        ):
            metrics[f"graph.{name}"] = metrics[name]
        if self.node_confusion is not None:
            node_tp = self.node_confusion["tp"]
            node_tn = self.node_confusion["tn"]
            node_fp = self.node_confusion["fp"]
            node_fn = self.node_confusion["fn"]
            node_selected = node_tp + node_fp
            node_precision = node_tp / node_selected if node_selected else 0.0
            node_coverage = node_tp / (node_tp + node_fn)
            node_total = node_tp + node_tn + node_fp + node_fn
            metrics.update(
                {
                    "node.tp": float(node_tp),
                    "node.tn": float(node_tn),
                    "node.fp": float(node_fp),
                    "node.fn": float(node_fn),
                    "node.coverage": node_coverage,
                    "node.precision": node_precision,
                    "node.false_positive_rate": node_fp / (node_fp + node_tn),
                    "node.workload_reduction": 1.0
                    - (node_tp + node_fp) / node_total,
                }
            )
        for stage, duration in self.stage_seconds.items():
            metrics[f"stage_seconds.{stage}"] = duration
        if self.host_peak_rss_bytes is not None:
            metrics["host_peak_rss_bytes"] = float(self.host_peak_rss_bytes)
        if self.gpu_peak_allocated_bytes is not None:
            metrics["gpu_peak_allocated_bytes"] = float(
                self.gpu_peak_allocated_bytes
            )
        if self.gpu_peak_reserved_bytes is not None:
            metrics["gpu_peak_reserved_bytes"] = float(self.gpu_peak_reserved_bytes)
        if self.gpu_peak_nvidia_smi_bytes is not None:
            metrics["gpu_peak_nvidia_smi_bytes"] = float(
                self.gpu_peak_nvidia_smi_bytes
            )
        return MappingProxyType(dict(sorted(metrics.items())))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": _RUN_RECORD_SCHEMA_VERSION,
            "run_id": self.run_id,
            "seed": self.seed,
            "confusion": {"tp": self.tp, "tn": self.tn, "fp": self.fp, "fn": self.fn},
            "graph_confusion": {
                "tp": self.tp,
                "tn": self.tn,
                "fp": self.fp,
                "fn": self.fn,
            },
            "node_confusion": dict(self.node_confusion)
            if self.node_confusion is not None
            else None,
            "attack_nodes": {
                "total": self.attack_nodes_total,
                "recovered": self.attack_nodes_recovered,
            },
            "stage_seconds": dict(self.stage_seconds),
            "resources": {
                "host_peak_rss_bytes": self.host_peak_rss_bytes,
                "gpu_peak_allocated_bytes": self.gpu_peak_allocated_bytes,
                "gpu_peak_reserved_bytes": self.gpu_peak_reserved_bytes,
                "gpu_peak_nvidia_smi_bytes": self.gpu_peak_nvidia_smi_bytes,
            },
            "llm_usage": {
                "calls": self.llm_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "estimated_cost_usd": self.estimated_cost_usd,
            },
            "sha256": {
                "assets": dict(self.asset_sha256),
                "config": self.config_sha256,
                "checkpoint": self.checkpoint_sha256,
                "perturbation_manifest": self.perturbation_manifest_sha256,
            },
            "derived_metrics": dict(self.numeric_metrics()),
        }

    def to_json(self) -> str:
        """Return the canonical, fully derived run-record representation."""

        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RunRecord":
        """Decode a nested :meth:`to_dict` record and verify every derived value."""

        _exact_keys(
            payload,
            (
                "attack_nodes",
                "confusion",
                "derived_metrics",
                "graph_confusion",
                "llm_usage",
                "node_confusion",
                "resources",
                "run_id",
                "schema_version",
                "seed",
                "sha256",
                "stage_seconds",
            ),
            "run record",
        )
        if payload["schema_version"] != _RUN_RECORD_SCHEMA_VERSION:
            raise ValueError("unsupported run-record schema_version")
        confusion = payload["confusion"]
        graph_confusion = payload["graph_confusion"]
        _exact_keys(confusion, ("fn", "fp", "tn", "tp"), "confusion")
        _exact_keys(
            graph_confusion, ("fn", "fp", "tn", "tp"), "graph_confusion"
        )
        if dict(confusion) != dict(graph_confusion):
            raise ValueError("confusion and graph_confusion must be identical")
        attack_nodes = payload["attack_nodes"]
        resources = payload["resources"]
        llm_usage = payload["llm_usage"]
        hashes = payload["sha256"]
        _exact_keys(attack_nodes, ("recovered", "total"), "attack_nodes")
        _exact_keys(
            resources,
            (
                "gpu_peak_allocated_bytes",
                "gpu_peak_nvidia_smi_bytes",
                "gpu_peak_reserved_bytes",
                "host_peak_rss_bytes",
            ),
            "resources",
        )
        _exact_keys(
            llm_usage,
            (
                "calls",
                "completion_tokens",
                "estimated_cost_usd",
                "prompt_tokens",
                "total_tokens",
            ),
            "llm_usage",
        )
        _exact_keys(
            hashes,
            ("assets", "checkpoint", "config", "perturbation_manifest"),
            "sha256",
        )
        if not isinstance(payload["stage_seconds"], Mapping):
            raise TypeError("stage_seconds must be a JSON object")
        if not isinstance(hashes["assets"], Mapping):
            raise TypeError("sha256.assets must be a JSON object")
        node_confusion = payload["node_confusion"]
        if node_confusion is not None:
            _exact_keys(
                node_confusion, ("fn", "fp", "tn", "tp"), "node_confusion"
            )
        record = cls(
            run_id=payload["run_id"],
            seed=payload["seed"],
            tp=confusion["tp"],
            tn=confusion["tn"],
            fp=confusion["fp"],
            fn=confusion["fn"],
            attack_nodes_total=attack_nodes["total"],
            attack_nodes_recovered=attack_nodes["recovered"],
            stage_seconds=payload["stage_seconds"],
            host_peak_rss_bytes=resources["host_peak_rss_bytes"],
            gpu_peak_allocated_bytes=resources["gpu_peak_allocated_bytes"],
            gpu_peak_reserved_bytes=resources["gpu_peak_reserved_bytes"],
            gpu_peak_nvidia_smi_bytes=resources[
                "gpu_peak_nvidia_smi_bytes"
            ],
            llm_calls=llm_usage["calls"],
            prompt_tokens=llm_usage["prompt_tokens"],
            completion_tokens=llm_usage["completion_tokens"],
            estimated_cost_usd=llm_usage["estimated_cost_usd"],
            asset_sha256=hashes["assets"],
            config_sha256=hashes["config"],
            checkpoint_sha256=hashes["checkpoint"],
            perturbation_manifest_sha256=hashes["perturbation_manifest"],
            node_confusion=node_confusion,
        )
        if llm_usage["total_tokens"] != record.total_tokens:
            raise ValueError("llm_usage.total_tokens does not match token counts")
        derived = payload["derived_metrics"]
        if not isinstance(derived, Mapping):
            raise TypeError("derived_metrics must be a JSON object")
        expected_metrics = record.numeric_metrics()
        if set(derived) != set(expected_metrics):
            raise ValueError("derived_metrics do not match the run-record metric schema")
        for name, expected in expected_metrics.items():
            actual = derived[name]
            if (
                isinstance(actual, bool)
                or not isinstance(actual, (int, float))
                or not math.isfinite(float(actual))
                or not math.isclose(
                    float(actual), float(expected), rel_tol=0.0, abs_tol=1e-15
                )
            ):
                raise ValueError(
                    f"derived metric {name!r} does not match the run record"
                )
        return record

    @classmethod
    def from_json(cls, payload: str) -> "RunRecord":
        decoded = _strict_json_loads(payload)
        if not isinstance(decoded, Mapping):
            raise TypeError("run-record JSON must contain an object")
        return cls.from_dict(decoded)


@dataclass(frozen=True)
class MetricAggregate:
    mean: float
    sample_std: float

    def formatted(self, digits: int = 6) -> str:
        _require_int("digits", digits)
        return f"{self.mean:.{digits}f} ± {self.sample_std:.{digits}f}"

    def to_dict(self) -> Dict[str, float]:
        return {"mean": self.mean, "sample_std": self.sample_std}


@dataclass(frozen=True)
class FiveRunSummary:
    plan: FiveRunPlan
    records: Tuple[RunRecord, RunRecord, RunRecord, RunRecord, RunRecord]
    metrics: Mapping[str, MetricAggregate]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "protocol": {
                "run_count": 5,
                "seeds": list(self.plan.seeds),
                "standard_deviation": "sample (n-1)",
            },
            "runs": [record.to_dict() for record in self.records],
            "aggregate": {
                name: {
                    **aggregate.to_dict(),
                    "mean_plus_minus_sample_std": aggregate.formatted(),
                }
                for name, aggregate in self.metrics.items()
            },
        }


def aggregate_five_runs(
    plan: FiveRunPlan, records: Sequence[RunRecord]
) -> FiveRunSummary:
    """Aggregate exactly five plan-matching runs with sample standard deviation."""

    plan.validate_records(records)
    by_seed = {record.seed: record for record in records}
    ordered = tuple(by_seed[seed] for seed in plan.seeds)
    metric_rows = [record.numeric_metrics() for record in ordered]
    keys = set(metric_rows[0])
    if any(set(row) != keys for row in metric_rows[1:]):
        raise ValueError(
            "all five runs must expose identical stages and resource measurements"
        )
    aggregates: Dict[str, MetricAggregate] = {}
    for key in sorted(keys):
        values = [float(row[key]) for row in metric_rows]
        aggregates[key] = MetricAggregate(mean(values), stdev(values))
    return FiveRunSummary(
        plan,
        ordered,  # type: ignore[arg-type]
        MappingProxyType(aggregates),
    )


def _write_text(path: Union[str, Path], content: str) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(content, encoding="utf-8")
    return destination


def export_json(summary: FiveRunSummary, path: Union[str, Path]) -> Path:
    """Export the complete records and aggregate in machine-readable JSON."""

    return _write_text(
        path,
        json.dumps(summary.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
    )


def _flatten_record(record: RunRecord) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "row_type": "run",
        "run_id": record.run_id,
        "seed": record.seed,
        "config_sha256": record.config_sha256,
        "checkpoint_sha256": record.checkpoint_sha256,
        "perturbation_manifest_sha256": record.perturbation_manifest_sha256 or "",
    }
    row.update(record.numeric_metrics())
    for name, digest in record.asset_sha256.items():
        row[f"asset_sha256.{name}"] = digest
    return row


def export_csv(summary: FiveRunSummary, path: Union[str, Path]) -> Path:
    """Export five run rows plus mean and sample-standard-deviation rows."""

    rows = [_flatten_record(record) for record in summary.records]
    mean_row: Dict[str, Any] = {"row_type": "mean", "run_id": "", "seed": ""}
    std_row: Dict[str, Any] = {
        "row_type": "sample_std",
        "run_id": "",
        "seed": "",
    }
    for name, aggregate in summary.metrics.items():
        mean_row[name] = aggregate.mean
        std_row[name] = aggregate.sample_std
    rows.extend((mean_row, std_row))
    fieldnames = sorted({key for row in rows for key in row})
    for leading in reversed(("row_type", "run_id", "seed")):
        fieldnames.remove(leading)
        fieldnames.insert(0, leading)

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    return destination


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in text)


def export_latex(
    summary: FiveRunSummary, path: Union[str, Path], *, digits: int = 6
) -> Path:
    """Export a standalone LaTeX tabular with mean and sample standard deviation."""

    _require_int("digits", digits)
    lines = [
        r"\begin{tabular}{lr}",
        r"\hline",
        r"Metric & Mean $\pm$ Sample Std. \\",
        r"\hline",
    ]
    for name, aggregate in summary.metrics.items():
        lines.append(
            f"{_latex_escape(name)} & {aggregate.mean:.{digits}f} "
            f"$\\pm$ {aggregate.sample_std:.{digits}f} \\\\"
        )
    lines.extend((r"\hline", r"\end{tabular}"))
    return _write_text(path, "\n".join(lines) + "\n")


def export_website_json(
    summary: FiveRunSummary, path: Union[str, Path], *, digits: int = 6
) -> Path:
    """Export a display-ready JSON payload while retaining run provenance."""

    _require_int("digits", digits)
    payload = summary.to_dict()
    payload["presentation"] = {
        "notation": "mean ± sample standard deviation",
        "run_count": 5,
        "metrics": [
            {
                "key": name,
                "mean": aggregate.mean,
                "sample_std": aggregate.sample_std,
                "display": aggregate.formatted(digits),
            }
            for name, aggregate in summary.metrics.items()
        ],
    }
    return _write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )


@dataclass(frozen=True)
class ParameterSweepPlan:
    """A caller-executed parameter sweep over five-run evaluation points."""

    parameter: str
    values: Tuple[SweepScalar, ...]
    runs: FiveRunPlan

    def __post_init__(self) -> None:
        if not isinstance(self.parameter, str) or not self.parameter.strip():
            raise ValueError("parameter must be a non-empty string")
        values = tuple(self.values)
        if not values:
            raise ValueError("a sweep requires at least one value")
        identities = []
        for value in values:
            if not isinstance(value, (str, int, float, bool)):
                raise ValueError("sweep values must be JSON scalar values")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("floating-point sweep values must be finite")
            identities.append(json.dumps(value, sort_keys=True, allow_nan=False))
        if len(set(identities)) != len(identities):
            raise ValueError("sweep values must be distinct")
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class SweepTask:
    parameter: str
    value: SweepScalar
    seed: int
    run_index: int


@dataclass(frozen=True)
class SweepResult:
    plan: ParameterSweepPlan
    summaries: Tuple[Tuple[SweepScalar, FiveRunSummary], ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "sweep": {
                "parameter": self.plan.parameter,
                "values": list(self.plan.values),
                "seeds": list(self.plan.runs.seeds),
            },
            "points": [
                {"value": value, "evaluation": summary.to_dict()}
                for value, summary in self.summaries
            ],
        }


def run_parameter_sweep(
    plan: ParameterSweepPlan, runner: Callable[[SweepTask], RunRecord]
) -> SweepResult:
    """Execute a sweep through a caller-provided experiment function.

    The framework never invents commands, datasets, or checkpoints.  The
    caller receives each parameter/seed task and must return its measured
    :class:`RunRecord`.
    """

    if not callable(runner):
        raise ValueError("runner must be callable")
    summaries = []
    all_run_ids = set()
    for value in plan.values:
        records = []
        for run_index, seed in enumerate(plan.runs.seeds):
            record = runner(SweepTask(plan.parameter, value, seed, run_index))
            if not isinstance(record, RunRecord):
                raise TypeError("runner must return RunRecord")
            if record.seed != seed:
                raise ValueError("runner returned a record with the wrong seed")
            if record.run_id in all_run_ids:
                raise ValueError("run_id must be unique across the entire sweep")
            all_run_ids.add(record.run_id)
            records.append(record)
        summaries.append((value, aggregate_five_runs(plan.runs, records)))
    return SweepResult(plan, tuple(summaries))


def export_sweep_json(result: SweepResult, path: Union[str, Path]) -> Path:
    return _write_text(
        path,
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
        + "\n",
    )
