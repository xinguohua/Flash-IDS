from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import sys

import pytest

from attackweaver.cli import main
from attackweaver.paper_cell_evidence import derive_paper_cell_metrics
from attackweaver.environment_snapshot import (
    ENVIRONMENT_SNAPSHOT_ENV_NAMES,
    capture_environment_snapshot,
    environment_snapshot_variables,
)
from attackweaver.paper_suite import DEFAULT_SEEDS, build_paper_suite_plan
from attackweaver.paper_suite_runner import (
    PaperSuiteEvaluationResult,
    PaperSuiteLedger,
    SubprocessPaperSuiteEvaluator,
    build_paper_suite_ledger,
    load_verified_paper_suite_plan,
    run_paper_suite,
)
from evidence_fixture import build_producer_case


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


def _write_verified_measurement(specification, workspace: Path) -> tuple[Path, dict]:
    workspace.mkdir(parents=True, exist_ok=True)
    scenario_id = specification.point.scenario_id or "fixture-scenario"
    source_root = workspace / "producer-sources" / specification.spec_sha256
    prepared = build_producer_case(
        source_root,
        output_kind="paper_cell",
        run_id=specification.point.run_id,
        seed=specification.point.seed,
        spec_sha256=specification.spec_sha256,
        unit_id=specification.point.unit_id,
        scenario_id=scenario_id,
        request_sha256="0" * 64,
        domain_asset_name="observation-domain",
        ground_truth_asset_name="test-input",
        required_stages=(),
    )
    source = prepared.asset_paths["test-input"]
    domain_path = prepared.asset_paths["observation-domain"]
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    domain_sha256 = hashlib.sha256(domain_path.read_bytes()).hexdigest()
    worker = workspace / "bound-worker.py"
    if not worker.exists():
        worker.write_text("# hash-bound test worker\n", encoding="utf-8")

    bindings = workspace / "bindings"
    bindings.mkdir(exist_ok=True)
    assets_manifest = bindings / f"assets-{specification.spec_sha256}.json"
    routing_manifest = bindings / f"routing-{specification.spec_sha256}.json"
    assets_manifest.write_text('{"bound":true}\n', encoding="utf-8")
    routing_manifest.write_text('{"bound":true}\n', encoding="utf-8")

    def file_binding(path: Path) -> dict:
        resolved = path.resolve()
        return {
            "bytes": resolved.stat().st_size,
            "path": str(resolved),
            "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
        }

    environment_snapshot = capture_environment_snapshot()
    environment_snapshot_path = (
        workspace / "environment-snapshots" / f"{specification.spec_sha256}.json"
    )
    environment_snapshot_path.parent.mkdir(exist_ok=True)
    environment_snapshot_path.write_text(
        json.dumps(
            environment_snapshot.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    environment_snapshot_file_sha256 = hashlib.sha256(
        environment_snapshot_path.read_bytes()
    ).hexdigest()
    snapshot_variables = dict(
        environment_snapshot_variables(
            environment_snapshot_path,
            environment_snapshot,
            environment_snapshot_file_sha256,
        )
    )

    request = {
        "assets": {
            "test-input": file_binding(source),
            "observation-domain": file_binding(domain_path),
        },
        "assets_manifest": file_binding(assets_manifest),
        "command": [str(worker.resolve())],
        "command_files": {"0": file_binding(worker)},
        "cwd": str(workspace.resolve()),
        "environment_sha256": {
            name: hashlib.sha256(value.encode("utf-8")).hexdigest()
            for name, value in snapshot_variables.items()
        },
        "protocol": "attackweaver.paper-cell-command.v3",
        "route_id": "test-route",
        "routing_manifest": file_binding(routing_manifest),
        "specification": specification.to_dict(),
        "timeout_seconds": 10.0,
        "workspace_root": str(workspace.resolve()),
    }
    request_text = json.dumps(
        request,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    request_sha256 = _digest(request_text)
    request_path = workspace / "requests" / f"{specification.spec_sha256}.json"
    request_path.parent.mkdir(exist_ok=True)
    request_path.write_text(request_text + "\n", encoding="utf-8")
    evidence_path = workspace / "evidence" / f"{specification.spec_sha256}.json"
    previous_snapshot_environment = {
        name: os.environ.get(name) for name in ENVIRONMENT_SNAPSHOT_ENV_NAMES
    }
    os.environ.update(snapshot_variables)
    try:
        case = build_producer_case(
            source_root,
            output_kind="paper_cell",
            run_id=specification.point.run_id,
            seed=specification.point.seed,
            spec_sha256=specification.spec_sha256,
            unit_id=specification.point.unit_id,
            scenario_id=scenario_id,
            request_sha256=request_sha256,
            domain_asset_name="observation-domain",
            ground_truth_asset_name="test-input",
            required_stages=(),
            evidence_path=evidence_path,
        )
    finally:
        for name, previous in previous_snapshot_environment.items():
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous
    evidence = dict(case.evidence)
    metrics = dict(
        derive_paper_cell_metrics(
            specification,
            evidence,
            request_sha256=request_sha256,
            available_asset_sha256={
                "test-input": source_sha256,
                "observation-domain": domain_sha256,
            },
            environment_snapshot_path=environment_snapshot_path,
            environment_snapshot_file_sha256=environment_snapshot_file_sha256,
        )
    )
    measurement = {
        "assets_manifest_sha256": file_binding(assets_manifest)["sha256"],
        "evidence_path": evidence_path.relative_to(workspace).as_posix(),
        "evidence_sha256": hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
        "environment_snapshot": {
            "file": file_binding(environment_snapshot_path),
            "snapshot_sha256": environment_snapshot.snapshot_sha256,
        },
        "format_version": "attackweaver.paper-cell-measurement.v5",
        "input_asset_sha256": {
            "observation-domain": domain_sha256,
            "test-input": source_sha256,
        },
        "metrics": metrics,
        "request_path": request_path.relative_to(workspace).as_posix(),
        "request_sha256": request_sha256,
        "route_id": "test-route",
        "routing_manifest_sha256": file_binding(routing_manifest)["sha256"],
        "run_id": specification.point.run_id,
        "spec_sha256": specification.spec_sha256,
    }
    artifact = workspace / "measurements" / f"{specification.spec_sha256}.json"
    artifact.parent.mkdir(exist_ok=True)
    artifact.write_text(json.dumps(measurement, sort_keys=True), encoding="utf-8")
    return artifact, metrics


class RecordingEvaluator:
    def __init__(self, output_dir: Path) -> None:
        self.calls = []
        self.output_dir = output_dir

    def __call__(self, specification):
        self.calls.append(specification.spec_sha256)
        artifact, metrics = _write_verified_measurement(specification, self.output_dir)
        return PaperSuiteEvaluationResult(
            metrics=metrics,
            artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
            artifact_path=artifact,
        )


def test_verified_plan_and_ledger_bind_all_2220_points_and_five_seeds(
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
    assert len(ledger.specifications) == 2220
    assert {spec.point.seed for spec in ledger.specifications} == set(DEFAULT_SEEDS)
    assert {spec.plan_sha256 for spec in ledger.specifications} == {loaded.plan_sha256}
    assert all(
        dict(spec.input_sha256) == dict(loaded.input_sha256)
        for spec in ledger.specifications
    )
    assert len({spec.point.run_id for spec in ledger.specifications}) == 2220
    assert len({spec.spec_sha256 for spec in ledger.specifications}) == 2220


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
    evaluator = RecordingEvaluator(tmp_path)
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

    evidence_path = (
        tmp_path / "evidence" / f"{partial.specifications[0].spec_sha256}.json"
    )
    original_evidence = evidence_path.read_bytes()
    evidence_path.write_text('{"forged":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="evidence bytes"):
        PaperSuiteLedger.load(checkpoint, plan)
    evidence_path.write_bytes(original_evidence)

    request_path = (
        tmp_path / "requests" / f"{partial.specifications[0].spec_sha256}.json"
    )
    original_request = request_path.read_bytes()
    request_payload = json.loads(request_path.read_text(encoding="utf-8"))
    request_payload["route_id"] = "forged-route"
    request_path.write_text(json.dumps(request_payload), encoding="utf-8")
    with pytest.raises(ValueError, match="request route_id mismatch"):
        PaperSuiteLedger.load(checkpoint, plan)
    request_path.write_bytes(original_request)

    forged_path = tmp_path / "forged.json"
    forged = json.loads(checkpoint.read_text(encoding="utf-8"))
    first_metric = next(iter(forged["artifacts"][0]["metrics"]))
    forged["artifacts"][0]["metrics"][first_metric] = -123.0
    forged_path.write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(ValueError, match="run artifact SHA-256"):
        PaperSuiteLedger.load(forged_path, plan)

    resumed = RecordingEvaluator(tmp_path)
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
            RecordingEvaluator(tmp_path),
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
        artifact = tmp_path / "wrong-metrics.json"
        artifact.write_text('{"measured":true}', encoding="utf-8")
        return PaperSuiteEvaluationResult(
            metrics={"invented.metric": 1.0},
            artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
            artifact_path=artifact,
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

    def self_reported_metrics(specification):
        artifact = tmp_path / "measurements" / "self-reported.json"
        artifact.parent.mkdir(exist_ok=True)
        artifact.write_text(
            json.dumps(
                {
                    "run_id": specification.point.run_id,
                    "metrics": {name: 1.0 for name in specification.point.metrics},
                }
            ),
            encoding="utf-8",
        )
        return PaperSuiteEvaluationResult(
            metrics={name: 1.0 for name in specification.point.metrics},
            artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
            artifact_path=artifact,
        )

    with pytest.raises(ValueError, match="paper-cell measurement"):
        run_paper_suite(
            plan,
            self_reported_metrics,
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
        "import hashlib,json,pathlib,sys\n"
        f"sys.path.insert(0,{str(ROOT)!r})\n"
        f"sys.path.insert(0,{str(ROOT / 'tests')!r})\n"
        "from attackweaver.paper_suite_runner import PaperSuiteRunSpec\n"
        "from test_paper_suite_runner import _write_verified_measurement\n"
        "raw=json.load(sys.stdin);spec=PaperSuiteRunSpec.from_dict(raw)\n"
        f"root=pathlib.Path({str(tmp_path)!r})\n"
        "path,metrics=_write_verified_measurement(spec,root)\n"
        "artifact=hashlib.sha256(path.read_bytes()).hexdigest()\n"
        "json.dump({'metrics':metrics,'artifact_sha256':artifact,'artifact_path':str(path)},sys.stdout)\n",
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
    assert (
        main(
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
        )
        == 0
    )
    status = json.loads(capsys.readouterr().out)
    assert status["completed_points"] == 1
    assert status["total_points"] == 2220
    assert status["plan_sha256"] == plan.plan_sha256
    rows = json.loads(long_output.read_text(encoding="utf-8"))
    assert len(rows) == len(plan.points[0].metrics)
    assert {row["run_id"] for row in rows} == {plan.points[0].run_id}
    assert all(row["plan_sha256"] == plan.plan_sha256 for row in rows)


def test_runner_is_python_39_compatible() -> None:
    source = (ROOT / "attackweaver/paper_suite_runner.py").read_text(encoding="utf-8")
    ast.parse(source, filename="paper_suite_runner.py", feature_version=(3, 9))
