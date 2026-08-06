"""Metrics exactly matching the definitions in the TDSC manuscript."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Iterable, Mapping, Sequence


def _ratio(numerator: float, denominator: float, name: str) -> float:
    if denominator <= 0:
        raise ValueError(f"{name} is undefined because its denominator is zero")
    return numerator / denominator


@dataclass(frozen=True)
class BinaryMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float


@dataclass(frozen=True)
class NodeMetrics:
    coverage: float
    precision: float
    false_positive_rate: float
    workload_reduction: float


def graph_metrics(*, tp: int, tn: int, fp: int, fn: int) -> BinaryMetrics:
    """Compute graph-pair metrics from the manuscript's confusion counts."""

    for name, value in {"tp": tp, "tn": tn, "fp": fp, "fn": fn}.items():
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    accuracy = _ratio(tp + tn, tp + tn + fp + fn, "accuracy")
    precision = _ratio(tp, tp + fp, "precision")
    recall = _ratio(tp, tp + fn, "recall")
    f1 = _ratio(2 * precision * recall, precision + recall, "f1")
    fpr = _ratio(fp, fp + tn, "false_positive_rate")
    return BinaryMetrics(accuracy, precision, recall, f1, fpr)


def community_f1(candidate_nodes: Iterable[str], truth_nodes: Iterable[str]) -> float:
    """CF1 = 2|candidate intersect truth| / (|candidate| + |truth|)."""

    candidate = set(candidate_nodes)
    truth = set(truth_nodes)
    if not candidate and not truth:
        raise ValueError("community_f1 is undefined for two empty communities")
    return 2 * len(candidate & truth) / (len(candidate) + len(truth))


def node_metrics(*, tp: int, tn: int, fp: int, fn: int) -> NodeMetrics:
    """Compute Cov, Prec, FPR, and WR as defined in Eq. (node-metrics)."""

    for name, value in {"tp": tp, "tn": tn, "fp": fp, "fn": fn}.items():
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
    coverage = _ratio(tp, tp + fn, "coverage")
    precision = _ratio(tp, tp + fp, "precision")
    fpr = _ratio(fp, fp + tn, "false_positive_rate")
    total = tp + tn + fp + fn
    workload_reduction = 1 - _ratio(tp + fp, total, "workload_reduction")
    return NodeMetrics(coverage, precision, fpr, workload_reduction)


def aggregate_runs(
    rows: Sequence[Mapping[str, float]], *, ddof: int = 0
) -> dict[str, tuple[float, float]]:
    """Return ``metric -> (mean, std)`` for repeated runs.

    The manuscript does not specify whether its standard deviation is a sample
    or population statistic. ``ddof`` is therefore explicit and defaults to
    population standard deviation.
    """

    if not rows:
        raise ValueError("at least one run is required")
    if ddof < 0 or ddof >= len(rows):
        raise ValueError("ddof must satisfy 0 <= ddof < number of runs")
    keys = set(rows[0])
    if any(set(row) != keys for row in rows):
        raise ValueError("all runs must contain the same metric names")

    result: dict[str, tuple[float, float]] = {}
    for key in sorted(keys):
        values = [float(row[key]) for row in rows]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / (
            len(values) - ddof
        )
        result[key] = (mean, sqrt(variance))
    return result
