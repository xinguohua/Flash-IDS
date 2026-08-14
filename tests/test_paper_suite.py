from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from attackweaver.paper_suite import (
    DATASET_FAMILIES,
    DEFAULT_SEEDS,
    EVALUATION_DATASETS,
    GRAPH_DATASETS,
    INPUT_FILES,
    PAPER_SWEEP_VALUES,
    PaperRunPoint,
    PaperSuitePlan,
    RQ1_METHODS,
    RQ2_METHODS,
    RQ5_METHODS,
    RQ6_METHODS,
    RQ7_CONDITIONS,
    SCALABILITY_VOLUMES_GB,
    SENSITIVITY_DATASETS,
    SWEEP_PARAMETERS,
    build_paper_suite_plan,
)


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_COUNTS = {
    "RQ1": 240,  # 8 datasets x 6 methods x 5 runs
    "RQ2": 80,  # 4 families x 4 explainers x 5 runs
    "RQ3": 75,  # 11 table variants + 4 CF1 variants, each x 5 runs
    "RQ4": 1000,  # 8 release views x 5 parameters x 5 values x 5 runs
    "RQ5": 150,  # 4 families x 6 methods x 5 + 6 scales x 5
    "RQ6": 650,  # 26 scenarios x 5 methods x 5 runs
    "RQ7": 25,  # 5 perturbation conditions x 5 runs
}


@pytest.fixture(scope="module")
def plan() -> PaperSuitePlan:
    return build_paper_suite_plan(ROOT)


def _rq(plan: PaperSuitePlan, name: str):
    return tuple(point for point in plan.points if point.rq == name)


def _copy_inputs(destination: Path) -> None:
    for relative_path in INPUT_FILES:
        source = ROOT / relative_path
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def test_complete_matrix_has_exact_paper_point_counts(plan: PaperSuitePlan) -> None:
    assert dict(plan.counts_by_rq) == EXPECTED_COUNTS
    assert len(plan.points) == sum(EXPECTED_COUNTS.values()) == 2220
    assert len({point.run_id for point in plan.points}) == len(plan.points)


def test_rq1_and_rq2_are_exact_cartesian_products(plan: PaperSuitePlan) -> None:
    rq1 = _rq(plan, "RQ1")
    assert {
        (point.unit_id, point.method, point.seed) for point in rq1
    } == {
        (dataset, method, seed)
        for dataset in GRAPH_DATASETS
        for method in RQ1_METHODS
        for seed in DEFAULT_SEEDS
    }
    assert {point.metrics for point in rq1} == {
        (
            "graph.accuracy",
            "graph.f1",
            "graph.precision",
            "graph.recall",
            "graph.false_positive_rate",
        )
    }

    rq2 = _rq(plan, "RQ2")
    assert {
        (point.unit_id, point.method, point.seed) for point in rq2
    } == {
        (family, method, seed)
        for family in DATASET_FAMILIES
        for method in RQ2_METHODS
        for seed in DEFAULT_SEEDS
    }
    assert {point.metrics for point in rq2} == {("edge.roc_auc",)}


def test_rq3_separates_table_ablation_from_partition_quality(plan: PaperSuitePlan) -> None:
    rq3 = _rq(plan, "RQ3")
    table = tuple(point for point in rq3 if point.condition == "component-ablation")
    partition = tuple(point for point in rq3 if point.condition == "partition-quality")

    assert len(table) == 55
    assert len({point.method for point in table}) == 11
    assert {point.unit_id for point in table} == {"E3-Theia"}
    assert {point.metrics for point in table} == {
        (
            "graph.precision",
            "graph.recall",
            "node.coverage",
            "node.workload_reduction",
        )
    }

    assert len(partition) == 20
    assert len({point.method for point in partition}) == 4
    assert "full" in {point.method for point in partition}
    assert all(
        point.method == "full" or "partition=" in point.method
        for point in partition
    )
    assert {point.unit_id for point in partition} == {"all-26-paper-scenarios"}
    assert {point.metrics for point in partition} == {("community_f1",)}


def test_rq4_covers_main_and_promised_website_sensitivity_grids(
    plan: PaperSuitePlan,
) -> None:
    rq4 = _rq(plan, "RQ4")
    assert len(rq4) == 1000
    assert {point.unit_id for point in rq4} == set(SENSITIVITY_DATASETS)
    assert sum(point.table == "fig:param_analysis" for point in rq4) == 125
    assert sum(
        point.table == "website:hyperparameter-sensitivity" for point in rq4
    ) == 875

    expected_conditions = {
        f"{parameter}={value}"
        for parameter in SWEEP_PARAMETERS
        for value in PAPER_SWEEP_VALUES[parameter]
    }
    for dataset in SENSITIVITY_DATASETS:
        rows = tuple(point for point in rq4 if point.unit_id == dataset)
        assert {point.condition for point in rows} == expected_conditions
        assert {
            (point.condition, point.seed) for point in rows
        } == {
            (condition, seed)
            for condition in expected_conditions
            for seed in DEFAULT_SEEDS
        }

    matching = tuple(
        point
        for point in rq4
        if point.condition.split("=", 1)[0] in {"gamma", "lambda", "threshold"}
    )
    reasoning = tuple(
        point
        for point in rq4
        if point.condition.split("=", 1)[0] in {"max_depth", "top_k"}
    )
    assert {point.metrics for point in matching} == {
        (
            "graph.accuracy",
            "graph.precision",
            "graph.recall",
            "node.coverage",
            "node.workload_reduction",
            "stage_seconds.search",
        )
    }
    assert {point.metrics for point in reasoning} == {
        (
            "node.coverage",
            "node.workload_reduction",
            "stage_seconds.reconstruction",
        )
    }


def test_rq5_uses_four_table_families_and_includes_scalability(plan: PaperSuitePlan) -> None:
    rq5 = _rq(plan, "RQ5")
    overhead = tuple(point for point in rq5 if point.table == "tab:perform")
    scalability = tuple(point for point in rq5 if point.table == "fig:scalability")

    assert len(overhead) == 120
    assert {
        (point.unit_id, point.method, point.seed) for point in overhead
    } == {
        (dataset, method, seed)
        for dataset in EVALUATION_DATASETS
        for method in RQ5_METHODS
        for seed in DEFAULT_SEEDS
    }
    by_method = {
        method: next(point.metrics for point in overhead if point.method == method)
        for method in RQ5_METHODS
    }
    assert "stage_seconds.partition" not in by_method["Poirot"]
    assert "stage_seconds.reconstruction" not in by_method["IsoNet++"]
    assert "stage_seconds.partition" in by_method["ProvG-Searcher"]
    assert "stage_resources.reconstruction.gpu_peak_nvidia_smi_bytes" not in by_method[
        "ProvG-Searcher"
    ]
    assert "stage_resources.reconstruction.gpu_peak_nvidia_smi_bytes" in by_method[
        "AttackWeaver"
    ]

    assert len(scalability) == 30
    assert {
        (point.condition, point.seed) for point in scalability
    } == {
        (f"audit-log-volume-gb={volume}", seed)
        for volume in SCALABILITY_VOLUMES_GB
        for seed in DEFAULT_SEEDS
    }


def test_rq6_and_rq7_match_scenarios_backends_and_perturbations(
    plan: PaperSuitePlan,
) -> None:
    rq6 = _rq(plan, "RQ6")
    assert len(rq6) == 650
    scenario_ids = {point.scenario_id for point in rq6}
    assert None not in scenario_ids
    assert len(scenario_ids) == 26
    for scenario_id in scenario_ids:
        rows = tuple(point for point in rq6 if point.scenario_id == scenario_id)
        assert len(rows) == 25
        assert {
            (point.method, point.seed) for point in rows
        } == {
            (method, seed) for method in RQ6_METHODS for seed in DEFAULT_SEEDS
        }
    for point in rq6:
        if point.method.startswith("AttackWeaver-"):
            assert "total_tokens" in point.metrics
            assert "llm_calls" in point.metrics
            assert "estimated_cost_usd" in point.metrics
        else:
            assert point.metrics == (
                "node.coverage",
                "node.precision",
                "node.false_positive_rate",
                "node.workload_reduction",
            )

    rq7 = _rq(plan, "RQ7")
    assert {
        (point.condition, point.seed) for point in rq7
    } == {
        (condition, seed)
        for condition in RQ7_CONDITIONS
        for seed in DEFAULT_SEEDS
    }
    assert {point.metrics for point in rq7} == {
        ("graph.f1", "node.coverage", "node.workload_reduction")
    }


def test_plan_is_deterministic_and_hashes_every_declared_input(
    plan: PaperSuitePlan,
) -> None:
    second = build_paper_suite_plan(ROOT)
    assert second.to_dict() == plan.to_dict()
    assert second.plan_sha256 == plan.plan_sha256
    assert tuple(plan.input_sha256) == tuple(sorted(INPUT_FILES))
    assert dict(plan.input_sha256) == {
        relative_path: hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
        for relative_path in INPUT_FILES
    }
    canonical = json.dumps(
        plan.to_dict(),
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    assert json.loads(canonical)["plan_sha256"] == plan.plan_sha256
    with pytest.raises(TypeError):
        plan.input_sha256["new"] = "0" * 64  # type: ignore[index]


def test_byte_change_changes_input_and_plan_hash_but_not_run_matrix(
    tmp_path: Path,
) -> None:
    _copy_inputs(tmp_path)
    before = build_paper_suite_plan(tmp_path)
    baseline_path = tmp_path / "configs/baselines/poirot.json"
    baseline_path.write_text(
        baseline_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    after = build_paper_suite_plan(tmp_path)

    assert before.input_sha256["configs/baselines/poirot.json"] != after.input_sha256[
        "configs/baselines/poirot.json"
    ]
    assert before.plan_sha256 != after.plan_sha256
    assert [point.to_dict() for point in before.points] == [
        point.to_dict() for point in after.points
    ]


def test_plan_rejects_changed_seed_grid_sweep_and_manuscript_binding(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="fixed seeds"):
        build_paper_suite_plan(ROOT, seeds=(2026, 2027, 2028, 2029))

    sweep_root = tmp_path / "sweep"
    _copy_inputs(sweep_root)
    evaluation_path = sweep_root / "configs/evaluation.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    evaluation["sweeps"]["gamma"][0] = 0.25
    evaluation_path.write_text(json.dumps(evaluation), encoding="utf-8")
    with pytest.raises(ValueError, match="gamma values"):
        build_paper_suite_plan(sweep_root)

    manuscript_root = tmp_path / "manuscript"
    _copy_inputs(manuscript_root)
    manifest_path = manuscript_root / "results/reported/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_manuscript_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="fixed manuscript"):
        build_paper_suite_plan(manuscript_root)


def test_run_id_binds_metrics_and_entrypoint() -> None:
    point = PaperRunPoint(
        rq="RQ1",
        table="table",
        unit_id="unit",
        method="method",
        condition="condition",
        seed=2026,
        metrics=("graph.f1",),
        entrypoint="attackweaver evaluate-scenario",
    )
    assert replace(point, metrics=("graph.accuracy",)).run_id != point.run_id
    assert replace(point, entrypoint="attackweaver hunt").run_id != point.run_id


def test_module_syntax_is_python_39_compatible() -> None:
    source = (ROOT / "attackweaver/paper_suite.py").read_text(encoding="utf-8")
    ast.parse(source, filename="paper_suite.py", feature_version=(3, 9))
