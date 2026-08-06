from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import pytest

from attackweaver.experiment_runner import (
    EvaluationResult,
    ExperimentLedger,
    SubprocessExperimentEvaluator,
    build_rq3_ledger,
    build_rq4_ledger,
    execute_ledger,
    run_rq3,
)


ASSETS = {"dataset": "a" * 64, "checkpoint": "b" * 64}
BUDGET = {"max_llm_calls": 64, "max_output_tokens": 1024}
EVALUATOR_SHA256 = "c" * 64
PAPER_CONFIG = Path(__file__).parents[1] / "configs" / "paper.json"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class RecordingEvaluator:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, specification):
        self.calls.append(specification.spec_sha256)
        measured = int(specification.spec_sha256[:8], 16) / 0xFFFFFFFF
        return EvaluationResult(
            metrics={"measured_score": measured},
            artifact_sha256=_digest("artifact:" + specification.spec_sha256),
        )


def _rq3():
    return build_rq3_ledger(
        dataset_id="DARPA-E3",
        asset_sha256=ASSETS,
        seed=2026,
        backend_budget=BUDGET,
    )


def _flatten(value, prefix=()):
    if isinstance(value, dict):
        rows = {}
        for key, item in value.items():
            rows.update(_flatten(item, prefix + (key,)))
        return rows
    if isinstance(value, list):
        rows = {}
        for index, item in enumerate(value):
            rows.update(_flatten(item, prefix + (str(index),)))
        return rows
    return {prefix: value}


def test_rq3_plan_is_deterministic_complete_and_calls_evaluator_per_variant() -> None:
    first = _rq3()
    second = _rq3()
    assert first.plan_sha256 == second.plan_sha256
    assert [spec.to_dict() for spec in first.specifications] == [
        spec.to_dict() for spec in second.specifications
    ]
    assert len(first.specifications) == 11
    assert first.specifications[0].variant_id == "full"
    assert len({spec.variant_id for spec in first.specifications}) == 11
    assert {spec.seed for spec in first.specifications} == {2026}
    assert {spec.dataset_id for spec in first.specifications} == {"DARPA-E3"}
    assert all(dict(spec.asset_sha256) == ASSETS for spec in first.specifications)
    assert all(
        spec.to_dict()["backend_budget"] == BUDGET
        for spec in first.specifications
    )

    evaluator = RecordingEvaluator()
    completed = execute_ledger(
        first,
        evaluator,
        evaluator_id="measured-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
    )
    assert completed.completed
    assert evaluator.calls == [spec.spec_sha256 for spec in first.specifications]
    assert len(completed.artifacts) == 11
    assert all(
        artifact.output_artifact_sha256
        == _digest("artifact:" + artifact.spec_sha256)
        for artifact in completed.artifacts
    )
    rows = completed.long_form_records()
    assert len(rows) == 11
    assert json.loads(json.dumps(rows))[0]["metric"] == "measured_score"


def test_atomic_checkpoint_resume_runs_only_pending_points(tmp_path) -> None:
    checkpoint = tmp_path / "rq3-ledger.json"
    first_evaluator = RecordingEvaluator()
    partial = run_rq3(
        first_evaluator,
        dataset_id="DARPA-E3",
        asset_sha256=ASSETS,
        seed=2026,
        backend_budget=BUDGET,
        evaluator_id="measured-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
        checkpoint_path=checkpoint,
        max_runs=3,
    )
    assert len(partial.artifacts) == 3
    assert ExperimentLedger.load(checkpoint).ledger_sha256 == partial.ledger_sha256
    assert not list(tmp_path.glob(".rq3-ledger.json.*.tmp"))

    resumed_evaluator = RecordingEvaluator()
    completed = run_rq3(
        resumed_evaluator,
        dataset_id="DARPA-E3",
        asset_sha256=ASSETS,
        seed=2026,
        backend_budget=BUDGET,
        evaluator_id="measured-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
        checkpoint_path=checkpoint,
    )
    assert completed.completed
    assert len(resumed_evaluator.calls) == 8
    assert resumed_evaluator.calls == [
        spec.spec_sha256 for spec in partial.pending_specs
    ]

    no_calls = RecordingEvaluator()
    again = run_rq3(
        no_calls,
        dataset_id="DARPA-E3",
        asset_sha256=ASSETS,
        seed=2026,
        backend_budget=BUDGET,
        evaluator_id="measured-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
        checkpoint_path=checkpoint,
    )
    assert again.ledger_sha256 == completed.ledger_sha256
    assert no_calls.calls == []

    with pytest.raises(ValueError, match="resume evaluator differs"):
        run_rq3(
            RecordingEvaluator(),
            dataset_id="DARPA-E3",
            asset_sha256=ASSETS,
            seed=2026,
            backend_budget=BUDGET,
            evaluator_id="different-evaluator",
            evaluator_sha256="d" * 64,
            checkpoint_path=checkpoint,
        )

    interrupted_checkpoint = tmp_path / "interrupted.json"
    interrupted_calls = []

    def interrupted_evaluator(specification):
        interrupted_calls.append(specification.spec_sha256)
        if len(interrupted_calls) == 2:
            raise RuntimeError("measured evaluator interrupted")
        return EvaluationResult(
            {"measured_score": 1.0},
            _digest("interrupted:" + specification.spec_sha256),
        )

    with pytest.raises(RuntimeError, match="interrupted"):
        run_rq3(
            interrupted_evaluator,
            dataset_id="DARPA-E3",
            asset_sha256=ASSETS,
            seed=2026,
            backend_budget=BUDGET,
            evaluator_id="measured-evaluator",
            evaluator_sha256=EVALUATOR_SHA256,
            checkpoint_path=interrupted_checkpoint,
        )
    interrupted = ExperimentLedger.load(interrupted_checkpoint)
    assert len(interrupted.artifacts) == 1
    assert interrupted.artifacts[0].spec_sha256 == interrupted_calls[0]


def test_missing_forged_and_non_evaluator_results_are_rejected(tmp_path) -> None:
    ledger = _rq3()
    evaluator = RecordingEvaluator()
    partial = execute_ledger(
        ledger,
        evaluator,
        evaluator_id="measured-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
        max_runs=1,
    )
    with pytest.raises(ValueError, match="missing results"):
        partial.long_form_records()

    payload = partial.to_dict()
    payload["artifacts"][0]["metrics"]["measured_score"] = 0.123
    with pytest.raises(ValueError, match="artifact SHA-256"):
        ExperimentLedger.from_dict(payload)

    plan_payload = ledger.to_dict()
    plan_payload["specifications"].pop()
    with pytest.raises(ValueError, match="full configuration plus all ten"):
        ExperimentLedger.from_dict(plan_payload)

    checkpoint = tmp_path / "invalid-evaluator.json"

    def invalid_evaluator(specification):
        return {"metrics": {"score": 1.0}, "artifact_sha256": "e" * 64}

    with pytest.raises(TypeError, match="must return EvaluationResult"):
        execute_ledger(
            ledger,
            invalid_evaluator,
            evaluator_id="invalid",
            evaluator_sha256="e" * 64,
            checkpoint_path=checkpoint,
        )
    assert ExperimentLedger.load(checkpoint).artifacts == ()


def test_rq4_paper_grid_changes_only_one_target_and_emits_long_records() -> None:
    ledger = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=ASSETS,
        backend_budget=BUDGET,
    )
    assert len(ledger.specifications) == 25
    assert {spec.sweep_parameter for spec in ledger.specifications} == {
        "gamma",
        "lambda",
        "threshold",
        "max_depth",
        "top_k",
    }
    assert all(
        len(
            {
                spec.sweep_value
                for spec in ledger.specifications
                if spec.sweep_parameter == parameter
            }
        )
        == 5
        for parameter in ("gamma", "lambda", "threshold", "max_depth", "top_k")
    )
    baseline = json.loads(PAPER_CONFIG.read_text(encoding="utf-8"))
    baseline_leaves = _flatten(baseline)
    paths = {
        "gamma": ("partition", "gamma"),
        "lambda": ("matching", "selection_weight_lambda"),
        "threshold": ("matching", "match_threshold"),
        "max_depth": ("reasoning", "max_depth"),
        "top_k": ("reasoning", "top_k"),
    }
    baseline_points = set()
    for spec in ledger.specifications:
        configuration = spec.to_dict()["configuration"]
        leaves = _flatten(configuration)
        changed = {path for path in leaves if leaves[path] != baseline_leaves[path]}
        target = paths[spec.sweep_parameter]
        if changed:
            assert changed == {target}
        else:
            baseline_points.add(spec.sweep_parameter)
        assert leaves[target] == spec.sweep_value
    assert baseline_points == set(paths)

    evaluator = RecordingEvaluator()
    completed = execute_ledger(
        ledger,
        evaluator,
        evaluator_id="measured-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
    )
    assert len(evaluator.calls) == 25
    rows = completed.long_form_records()
    assert len(rows) == 25
    assert all(row["sweep_parameter"] in paths for row in rows)
    json.dumps(rows, allow_nan=False)


def test_rq4_rejects_missing_baseline_and_multi_parameter_change() -> None:
    payload = json.loads(PAPER_CONFIG.read_text(encoding="utf-8"))
    payload["evaluation"]["sweeps"]["gamma"] = [0.2, 0.5, 1.5, 2.0, 2.5]
    with pytest.raises(ValueError, match="omits its baseline"):
        build_rq4_ledger(
            payload,
            asset_sha256=ASSETS,
            backend_budget=BUDGET,
        )

    ledger = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=ASSETS,
        backend_budget=BUDGET,
    )
    index = next(
        index
        for index, spec in enumerate(ledger.specifications)
        if spec.sweep_parameter == "gamma" and spec.sweep_value != 1.0
    )
    spec = ledger.specifications[index]
    configuration = spec.to_dict()["configuration"]
    configuration["reasoning"]["top_k"] = 9
    forged = replace(spec, configuration=configuration)
    specifications = list(ledger.specifications)
    specifications[index] = forged
    with pytest.raises(ValueError, match="non-target"):
        ExperimentLedger("rq4", tuple(specifications))


def test_subprocess_evaluator_executes_strict_measured_protocol(tmp_path) -> None:
    evaluator_script = tmp_path / "evaluator.py"
    evaluator_script.write_text(
        "import hashlib,json,sys\n"
        "spec=json.load(sys.stdin)\n"
        "artifact=hashlib.sha256(spec['spec_sha256'].encode()).hexdigest()\n"
        "json.dump({'metrics':{'measured':float(spec['seed'])},"
        "'artifact_sha256':artifact},sys.stdout)\n",
        encoding="utf-8",
    )
    evaluator = SubprocessExperimentEvaluator(
        (sys.executable, str(evaluator_script)), timeout_seconds=10
    )
    result = evaluator(_rq3().specifications[0])
    assert result.metrics == {"measured": 2026.0}
    assert len(result.artifact_sha256) == 64
    assert len(evaluator.identity_sha256) == 64

    invalid_script = tmp_path / "invalid.py"
    invalid_script.write_text("print('{}')\n", encoding="utf-8")
    invalid = SubprocessExperimentEvaluator((sys.executable, str(invalid_script)))
    with pytest.raises(ValueError, match="invalid evaluator result keys"):
        invalid(_rq3().specifications[0])
