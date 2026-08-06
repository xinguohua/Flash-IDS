from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys

import pytest

from attackweaver.cli import main
from attackweaver.paper_suite import DEFAULT_SEEDS, build_paper_suite_plan
from attackweaver.paper_suite_runner import (
    PaperSuiteEvaluationResult,
    PaperSuiteLedger,
    SubprocessPaperSuiteEvaluator,
    build_paper_suite_ledger,
    load_verified_paper_suite_plan,
    run_paper_suite,
)


ROOT = Path(__file__).resolve().parents[1]
EVALUATOR_SHA256 = "e" * 64


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write_plan(path: Path):
    plan = build_paper_suite_plan(ROOT)
    path.write_text(
        json.dumps(
            plan.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    return plan


class RecordingEvaluator:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, specification):
        self.calls.append(specification.spec_sha256)
        value = int(specification.spec_sha256[:8], 16) / 0xFFFFFFFF
        return PaperSuiteEvaluationResult(
            metrics={metric: value for metric in specification.point.metrics},
            artifact_sha256=_digest("artifact:" + specification.spec_sha256),
        )


def test_verified_plan_and_ledger_bind_all_1720_points_and_five_seeds(
    tmp_path: Path,
) -> None:
    plan_path = tmp_path / "plan.json"
    original = _write_plan(plan_path)
    loaded = load_verified_paper_suite_plan(plan_path, ROOT)
    assert loaded.to_dict() == original.to_dict()

    ledger = build_paper_suite_ledger(
        loaded,
        evaluator_id="recording-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
    )
    assert len(ledger.specifications) == 1720
    assert {spec.point.seed for spec in ledger.specifications} == set(DEFAULT_SEEDS)
    assert {spec.plan_sha256 for spec in ledger.specifications} == {
        loaded.plan_sha256
    }
    assert all(
        dict(spec.input_sha256) == dict(loaded.input_sha256)
        for spec in ledger.specifications
    )
    assert len({spec.point.run_id for spec in ledger.specifications}) == 1720
    assert len({spec.spec_sha256 for spec in ledger.specifications}) == 1720


def test_plan_sha_run_id_and_repository_input_tampering_fail_closed(
    tmp_path: Path,
) -> None:
    plan_path = tmp_path / "plan.json"
    _write_plan(plan_path)
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    payload["plan_sha256"] = "0" * 64
    plan_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="plan SHA-256"):
        load_verified_paper_suite_plan(plan_path, ROOT)

    _write_plan(plan_path)
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    payload["points"][0]["run_id"] = "forged"
    plan_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="run_id mismatch"):
        load_verified_paper_suite_plan(plan_path, ROOT)

    _write_plan(plan_path)
    payload = json.loads(plan_path.read_text(encoding="utf-8"))
    first_input = sorted(payload["input_sha256"])[0]
    payload["input_sha256"][first_input] = "f" * 64
    content = dict(payload)
    content.pop("plan_sha256")
    payload["plan_sha256"] = hashlib.sha256(
        json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    plan_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="current repository inputs"):
        load_verified_paper_suite_plan(plan_path, ROOT)


def test_atomic_checkpoint_resume_and_partial_long_form_records(tmp_path: Path) -> None:
    plan = build_paper_suite_plan(ROOT)
    checkpoint = tmp_path / "suite.json"
    evaluator = RecordingEvaluator()
    partial = run_paper_suite(
        plan,
        evaluator,
        evaluator_id="recording-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
        checkpoint_path=checkpoint,
        max_runs=2,
    )
    assert len(partial.artifacts) == 2
    assert len(evaluator.calls) == 2
    assert not partial.completed
    assert len(partial.long_form_records()) == sum(
        len(spec.point.metrics) for spec in partial.specifications[:2]
    )
    loaded = PaperSuiteLedger.load(checkpoint, plan)
    assert loaded.ledger_sha256 == partial.ledger_sha256
    assert not list(tmp_path.glob(".suite.json.*.tmp"))

    forged_path = tmp_path / "forged.json"
    forged = json.loads(checkpoint.read_text(encoding="utf-8"))
    first_metric = next(iter(forged["artifacts"][0]["metrics"]))
    forged["artifacts"][0]["metrics"][first_metric] = -123.0
    forged_path.write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(ValueError, match="run artifact SHA-256"):
        PaperSuiteLedger.load(forged_path, plan)

    resumed = RecordingEvaluator()
    later = run_paper_suite(
        plan,
        resumed,
        evaluator_id="recording-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
        checkpoint_path=checkpoint,
        max_runs=1,
    )
    assert len(later.artifacts) == 3
    assert resumed.calls == [partial.pending_specs[0].spec_sha256]

    with pytest.raises(ValueError, match="resume evaluator differs"):
        run_paper_suite(
            plan,
            RecordingEvaluator(),
            evaluator_id="different",
            evaluator_sha256="d" * 64,
            checkpoint_path=checkpoint,
            max_runs=0,
        )


def test_evaluator_failure_and_wrong_metric_set_preserve_checkpoint(
    tmp_path: Path,
) -> None:
    plan = build_paper_suite_plan(ROOT)
    checkpoint = tmp_path / "failed.json"

    def interrupted(specification):
        raise RuntimeError("instrumentation failed")

    with pytest.raises(RuntimeError, match="instrumentation failed"):
        run_paper_suite(
            plan,
            interrupted,
            evaluator_id="failed-evaluator",
            evaluator_sha256=EVALUATOR_SHA256,
            checkpoint_path=checkpoint,
            max_runs=1,
        )
    assert PaperSuiteLedger.load(checkpoint, plan).artifacts == ()

    def wrong_metrics(specification):
        return PaperSuiteEvaluationResult(
            metrics={"invented.metric": 1.0}, artifact_sha256="a" * 64
        )

    with pytest.raises(ValueError, match="metrics differ from plan"):
        run_paper_suite(
            plan,
            wrong_metrics,
            evaluator_id="failed-evaluator",
            evaluator_sha256=EVALUATOR_SHA256,
            checkpoint_path=checkpoint,
            max_runs=1,
        )
    assert PaperSuiteLedger.load(checkpoint, plan).artifacts == ()


def test_subprocess_protocol_and_cli_emit_one_hash_bound_cell(
    tmp_path: Path, capsys
) -> None:
    plan_path = tmp_path / "plan.json"
    plan = _write_plan(plan_path)
    evaluator_path = tmp_path / "evaluator.py"
    evaluator_path.write_text(
        "import hashlib,json,sys\n"
        "spec=json.load(sys.stdin)\n"
        "metrics={name:float(spec['point']['seed']) for name in spec['point']['metrics']}\n"
        "artifact=hashlib.sha256(spec['spec_sha256'].encode()).hexdigest()\n"
        "json.dump({'metrics':metrics,'artifact_sha256':artifact},sys.stdout)\n",
        encoding="utf-8",
    )
    evaluator = SubprocessPaperSuiteEvaluator(
        (sys.executable, str(evaluator_path)), timeout_seconds=10
    )
    ledger = build_paper_suite_ledger(
        plan,
        evaluator_id="subprocess",
        evaluator_sha256=evaluator.identity_sha256,
    )
    result = evaluator(ledger.specifications[0])
    assert set(result.metrics) == set(ledger.specifications[0].point.metrics)

    checkpoint = tmp_path / "cli-ledger.json"
    long_output = tmp_path / "records.json"
    assert main(
        [
            "run-paper-suite",
            "--plan",
            str(plan_path),
            "--repository-root",
            str(ROOT),
            "--evaluator",
            sys.executable,
            "--evaluator-arg",
            str(evaluator_path),
            "--evaluator-id",
            "cli-evaluator",
            "--checkpoint",
            str(checkpoint),
            "--max-runs",
            "1",
            "--long-output",
            str(long_output),
        ]
    ) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["completed_points"] == 1
    assert status["total_points"] == 1720
    assert status["plan_sha256"] == plan.plan_sha256
    rows = json.loads(long_output.read_text(encoding="utf-8"))
    assert len(rows) == len(plan.points[0].metrics)
    assert {row["run_id"] for row in rows} == {plan.points[0].run_id}
    assert all(row["plan_sha256"] == plan.plan_sha256 for row in rows)


def test_runner_is_python_39_compatible() -> None:
    source = (ROOT / "attackweaver/paper_suite_runner.py").read_text(
        encoding="utf-8"
    )
    ast.parse(source, filename="paper_suite_runner.py", feature_version=(3, 9))
