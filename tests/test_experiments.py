import csv
import json
import math

import pytest

from attackweaver.experiments import (
    FiveRunPlan,
    ParameterSweepPlan,
    RunRecord,
    aggregate_five_runs,
    export_csv,
    export_json,
    export_latex,
    export_sweep_json,
    export_website_json,
    run_parameter_sweep,
    sha256_file,
    sha256_json,
)
from attackweaver.cli import _load_run_records


def _record(seed, index, *, prefix="run", gpu=True):
    return RunRecord(
        run_id=f"{prefix}-{seed}",
        seed=seed,
        tp=index + 1,
        tn=20,
        fp=1,
        fn=1,
        attack_nodes_total=10,
        attack_nodes_recovered=5 + index,
        stage_seconds={"matching": 1.0 + index, "reasoning": 2.0 + index},
        host_peak_rss_bytes=1_000 + index,
        gpu_peak_allocated_bytes=2_000 + index if gpu else None,
        gpu_peak_reserved_bytes=3_000 + index if gpu else None,
        llm_calls=7 + index,
        prompt_tokens=100 + index,
        completion_tokens=50 + index,
        estimated_cost_usd=0.01 * index,
        asset_sha256={"dataset": "a" * 64, "split": "b" * 64},
        config_sha256="c" * 64,
        checkpoint_sha256="d" * 64,
        gpu_peak_nvidia_smi_bytes=4_000 + index if gpu else None,
        perturbation_manifest_sha256="e" * 64,
    )


def test_five_run_plan_requires_exactly_five_distinct_integer_seeds():
    with pytest.raises(ValueError, match="exactly five"):
        FiveRunPlan((1, 2, 3, 4))
    with pytest.raises(ValueError, match="distinct"):
        FiveRunPlan((1, 2, 3, 4, 4))
    with pytest.raises(ValueError, match="integer"):
        FiveRunPlan((1, 2, 3, 4, True))
    assert FiveRunPlan.consecutive(10).seeds == (10, 11, 12, 13, 14)


def test_run_record_validates_hashes_counts_and_optional_resources():
    record = _record(10, 0, gpu=False)
    assert record.total_tokens == 150
    assert "gpu_peak_allocated_bytes" not in record.numeric_metrics()
    assert "gpu_peak_nvidia_smi_bytes" not in record.numeric_metrics()
    assert record.numeric_metrics()["graph.precision"] == record.numeric_metrics()[
        "precision"
    ]
    assert not any(key.startswith("node.") for key in record.numeric_metrics())
    assert record.to_dict()["node_confusion"] is None
    assert record.to_dict()["sha256"]["assets"]["dataset"] == "a" * 64
    assert RunRecord.from_json(record.to_json()).to_dict() == record.to_dict()

    tampered = record.to_dict()
    tampered["derived_metrics"]["graph.accuracy"] = 0.0
    with pytest.raises(ValueError, match="derived metric"):
        RunRecord.from_dict(tampered)

    values = record.to_dict()
    with pytest.raises(ValueError, match="lowercase hexadecimal"):
        RunRecord(
            run_id="bad",
            seed=1,
            tp=1,
            tn=1,
            fp=1,
            fn=1,
            attack_nodes_total=1,
            attack_nodes_recovered=1,
            stage_seconds={"all": 1.0},
            host_peak_rss_bytes=None,
            gpu_peak_allocated_bytes=None,
            gpu_peak_reserved_bytes=None,
            llm_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            estimated_cost_usd=0.0,
            asset_sha256={"dataset": "not-a-hash"},
            config_sha256=values["sha256"]["config"],
            checkpoint_sha256=values["sha256"]["checkpoint"],
        )


def test_run_record_exposes_independent_node_metrics_without_changing_legacy_keys():
    base = _record(10, 0)
    record = RunRecord(
        run_id=base.run_id,
        seed=base.seed,
        tp=base.tp,
        tn=base.tn,
        fp=base.fp,
        fn=base.fn,
        attack_nodes_total=10,
        attack_nodes_recovered=8,
        stage_seconds=base.stage_seconds,
        host_peak_rss_bytes=base.host_peak_rss_bytes,
        gpu_peak_allocated_bytes=base.gpu_peak_allocated_bytes,
        gpu_peak_reserved_bytes=base.gpu_peak_reserved_bytes,
        llm_calls=base.llm_calls,
        prompt_tokens=base.prompt_tokens,
        completion_tokens=base.completion_tokens,
        estimated_cost_usd=base.estimated_cost_usd,
        asset_sha256=base.asset_sha256,
        config_sha256=base.config_sha256,
        checkpoint_sha256=base.checkpoint_sha256,
        node_confusion={"tp": 8, "tn": 90, "fp": 10, "fn": 2},
    )
    metrics = record.numeric_metrics()
    assert metrics["precision"] == metrics["graph.precision"]
    assert metrics["node.coverage"] == pytest.approx(0.8)
    assert metrics["node.precision"] == pytest.approx(8 / 18)
    assert metrics["node.false_positive_rate"] == pytest.approx(0.1)
    assert metrics["node.workload_reduction"] == pytest.approx(1 - 18 / 110)
    assert record.to_dict()["node_confusion"]["tn"] == 90

    with pytest.raises(ValueError, match="attack_nodes_total"):
        RunRecord(
            run_id=base.run_id,
            seed=base.seed,
            tp=base.tp,
            tn=base.tn,
            fp=base.fp,
            fn=base.fn,
            attack_nodes_total=11,
            attack_nodes_recovered=8,
            stage_seconds=base.stage_seconds,
            host_peak_rss_bytes=None,
            gpu_peak_allocated_bytes=None,
            gpu_peak_reserved_bytes=None,
            llm_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            estimated_cost_usd=0,
            asset_sha256=base.asset_sha256,
            config_sha256=base.config_sha256,
            checkpoint_sha256=base.checkpoint_sha256,
            node_confusion={"tp": 8, "tn": 90, "fp": 10, "fn": 2},
        )


def test_aggregate_is_strict_and_uses_sample_standard_deviation():
    plan = FiveRunPlan.consecutive(10)
    records = [_record(seed, index) for index, seed in enumerate(plan.seeds)]
    summary = aggregate_five_runs(plan, list(reversed(records)))

    assert [record.seed for record in summary.records] == list(plan.seeds)
    assert summary.metrics["tp"].mean == 3.0
    assert summary.metrics["tp"].sample_std == pytest.approx(math.sqrt(2.5))
    assert summary.to_dict()["protocol"]["standard_deviation"] == "sample (n-1)"

    with pytest.raises(ValueError, match="exactly five"):
        aggregate_five_runs(plan, records[:4])
    with pytest.raises(ValueError, match="do not match"):
        aggregate_five_runs(FiveRunPlan.consecutive(20), records)

    mixed_resources = list(records)
    mixed_resources[-1] = _record(plan.seeds[-1], 4, gpu=False)
    with pytest.raises(ValueError, match="identical stages and resource"):
        aggregate_five_runs(plan, mixed_resources)


def test_all_four_export_formats_preserve_results_and_provenance(tmp_path):
    plan = FiveRunPlan.consecutive(30)
    summary = aggregate_five_runs(
        plan, [_record(seed, index) for index, seed in enumerate(plan.seeds)]
    )
    json_path = export_json(summary, tmp_path / "result.json")
    csv_path = export_csv(summary, tmp_path / "result.csv")
    latex_path = export_latex(summary, tmp_path / "result.tex", digits=3)
    website_path = export_website_json(
        summary, tmp_path / "result.website.json", digits=3
    )

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["runs"]) == 5
    assert payload["runs"][0]["sha256"]["checkpoint"] == "d" * 64
    assert payload["aggregate"]["tp"]["sample_std"] == pytest.approx(
        math.sqrt(2.5)
    )
    assert len(_load_run_records(json_path)) == 5

    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["row_type"] for row in rows] == [
        "run",
        "run",
        "run",
        "run",
        "run",
        "mean",
        "sample_std",
    ]
    assert rows[0]["asset_sha256.dataset"] == "a" * 64

    latex = latex_path.read_text(encoding="utf-8")
    assert "Mean $\\pm$ Sample Std." in latex
    assert "$\\pm$" in latex
    assert "false\\_positive\\_rate" in latex
    website = json.loads(website_path.read_text(encoding="utf-8"))
    assert website["presentation"]["notation"] == "mean ± sample standard deviation"
    assert any(
        item["key"] == "tp" and "±" in item["display"]
        for item in website["presentation"]["metrics"]
    )


def test_parameter_sweep_is_executed_only_through_caller_runner(tmp_path):
    runs = FiveRunPlan.consecutive(100)
    plan = ParameterSweepPlan("threshold", (0.3, 0.5), runs)
    calls = []

    def runner(task):
        calls.append((task.value, task.seed, task.run_index))
        value_name = str(task.value).replace(".", "_")
        return _record(
            task.seed,
            task.run_index,
            prefix=f"threshold-{value_name}",
        )

    result = run_parameter_sweep(plan, runner)
    assert len(calls) == 10
    assert [value for value, _ in result.summaries] == [0.3, 0.5]
    path = export_sweep_json(result, tmp_path / "sweep.json")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["sweep"]["parameter"] == "threshold"
    assert len(payload["points"]) == 2


def test_canonical_hash_helpers(tmp_path):
    path = tmp_path / "asset.bin"
    path.write_bytes(b"attackweaver")
    assert sha256_file(path) == (
        "42edd5334cb4de9b41078a91df8bf85d8e386eaee5a557868867668336bf3bb8"
    )
    assert sha256_json({"b": 2, "a": 1}) == sha256_json({"a": 1, "b": 2})
