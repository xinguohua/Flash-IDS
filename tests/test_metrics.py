from math import isclose

import pytest

from attackweaver.metrics import (
    aggregate_runs,
    community_f1,
    graph_metrics,
    node_metrics,
)


def test_node_metrics_follow_manuscript_equations() -> None:
    metrics = node_metrics(tp=80, fn=20, fp=10, tn=90)
    assert isclose(metrics.coverage, 0.8)
    assert isclose(metrics.precision, 80 / 90)
    assert isclose(metrics.false_positive_rate, 0.1)
    assert isclose(metrics.workload_reduction, 0.55)


def test_graph_and_community_metrics() -> None:
    metrics = graph_metrics(tp=8, tn=9, fp=1, fn=2)
    assert isclose(metrics.accuracy, 0.85)
    assert isclose(metrics.precision, 8 / 9)
    assert isclose(metrics.recall, 0.8)
    assert isclose(metrics.false_positive_rate, 0.1)
    assert isclose(community_f1({"a", "b", "c"}, {"b", "c", "d"}), 2 / 3)


def test_aggregate_runs_requires_explicit_consistent_rows() -> None:
    summary = aggregate_runs([{"cov": 0.8}, {"cov": 1.0}], ddof=0)
    assert summary["cov"] == pytest.approx((0.9, 0.1))
    with pytest.raises(ValueError):
        aggregate_runs([{"cov": 0.8}, {"wr": 0.5}])
