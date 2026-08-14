from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import pytest

from attackweaver.experiment_runner import (
    EvaluationResult,
    ExperimentLedger,
    RunArtifact,
    SubprocessExperimentEvaluator,
    RQ4_DATASETS,
    RQ4_DEFAULT_DATASET,
    build_rq3_ledger,
    build_rq4_ledger,
    execute_ledger,
    run_rq3,
)
from attackweaver.paper_cell_evidence import derive_observation_metrics
from evidence_fixture import build_producer_case, experiment_asset_sha256


ROOT = Path(__file__).resolve().parents[1]
ASSETS = dict(experiment_asset_sha256("DARPA-E3"))
RQ4_ASSETS = dict(experiment_asset_sha256("E3-Trace"))
BUDGET = {"max_llm_calls": 64, "max_output_tokens": 1024}
EVALUATOR_SHA256 = "c" * 64
PAPER_CONFIG = ROOT / "configs" / "paper.json"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class RecordingEvaluator:
    def __init__(self, artifact_dir=None) -> None:
        self.calls = []
        self.artifact_dir = (
            Path(tempfile.mkdtemp(prefix="attackweaver-runner-test-"))
            if artifact_dir is None
            else Path(artifact_dir)
        ).resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, specification):
        self.calls.append(specification.spec_sha256)
        artifact = self.artifact_dir / f"{specification.spec_sha256}.json"
        metrics = _write_experiment_evidence(specification, artifact)
        return EvaluationResult(
            metrics=metrics,
            artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
            artifact_path=artifact,
        )


def _write_experiment_evidence(specification, artifact: Path):
    source_root = artifact.parent / (
        f".{artifact.name}.sources-{specification.spec_sha256[:12]}"
    )
    case = build_producer_case(
        source_root,
        output_kind="experiment",
        run_id=specification.run_id,
        seed=specification.seed,
        spec_sha256=specification.spec_sha256,
        unit_id=specification.dataset_id,
        evidence_path=artifact,
    )
    assert specification.asset_sha256["dataset"] == case.available_asset_sha256[
        "dataset"
    ]
    assert specification.asset_sha256[
        "observation_domain"
    ] == case.available_asset_sha256["observation_domain"]
    return dict(
        derive_observation_metrics(
            case.evidence["observations"],
            planned_metrics=specification.expected_metrics,
            unit_id=specification.dataset_id,
            scenario_id=None,
            evaluation_domain=case.evidence["evaluation_domain"],
            available_asset_sha256=specification.asset_sha256,
        )
    )


SUBPROCESS_EVIDENCE_WORKER = f"""\
import hashlib,json,pathlib,sys
sys.path.insert(0,{str(ROOT)!r})
sys.path.insert(0,{str(ROOT / 'tests')!r})
from evidence_fixture import build_producer_case
spec=json.load(sys.stdin)
out=pathlib.Path(sys.argv[1]).resolve()
case=build_producer_case(out.parent/('.'+out.name+'.sources-'+spec['spec_sha256'][:12]),output_kind='experiment',run_id=spec['run_id'],seed=spec['seed'],spec_sha256=spec['spec_sha256'],unit_id=spec['dataset_id'],evidence_path=out)
json.dump({{'evidence_path':str(out),'evidence_sha256':hashlib.sha256(out.read_bytes()).hexdigest()}},sys.stdout)
"""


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
    rows = completed.long_form_records()
    assert len(rows) == 11 * 4
    assert json.loads(json.dumps(rows))[0]["metric"] == "graph.precision"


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
    valid_interrupted = RecordingEvaluator(tmp_path / "interrupted-evidence")

    def interrupted_evaluator(specification):
        interrupted_calls.append(specification.spec_sha256)
        if len(interrupted_calls) == 2:
            raise RuntimeError("measured evaluator interrupted")
        return valid_interrupted(specification)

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
    payload["artifacts"][0]["metrics"]["graph.precision"] = 0.123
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


def test_rq4_paper_grid_changes_only_one_target_and_emits_long_records(
    tmp_path,
) -> None:
    ledger = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=RQ4_ASSETS,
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

    evaluator = RecordingEvaluator(tmp_path)
    completed = execute_ledger(
        ledger,
        evaluator,
        evaluator_id="measured-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
    )
    assert len(evaluator.calls) == 25
    rows = completed.long_form_records()
    assert len(rows) == sum(
        len(spec.expected_metrics) for spec in ledger.specifications
    )
    assert all(row["sweep_parameter"] in paths for row in rows)
    assert {
        row["metric"]
        for row in rows
        if row["sweep_parameter"] in {"gamma", "lambda", "threshold"}
    } == set(ledger.specifications[0].expected_metrics)
    json.dumps(rows, allow_nan=False)


def test_rq4_binds_each_planned_dataset_and_seed_into_the_configuration() -> None:
    assert RQ4_DATASETS == (
        "E3-Theia",
        "E3-Trace",
        "E3-Cadets",
        "E3-ClearScope",
        "E5-Theia",
        "E5-Cadets",
        "OpTC",
        "ATLAS",
    )
    default = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=RQ4_ASSETS,
        backend_budget=BUDGET,
    )
    assert {spec.dataset_id for spec in default.specifications} == {
        RQ4_DEFAULT_DATASET
    }
    for dataset_id in RQ4_DATASETS:
        ledger = build_rq4_ledger(
            PAPER_CONFIG,
            asset_sha256=RQ4_ASSETS,
            backend_budget=BUDGET,
            dataset_id=dataset_id,
            seed=2030,
        )
        assert {spec.dataset_id for spec in ledger.specifications} == {dataset_id}
        assert {spec.seed for spec in ledger.specifications} == {2030}
        assert len({spec.run_id for spec in ledger.specifications}) == 25
        for spec in ledger.specifications:
            configuration = spec.to_dict()["configuration"]
            assert configuration["evaluation"]["sensitivity_dataset"] == dataset_id
            assert configuration["seed"] == 2030
            assert {
                configuration[name]["seed"]
                for name in ("partition", "embedding", "gnn_training", "lora")
            } == {2030}


def test_rq4_rejects_unplanned_dataset_and_seed_overrides() -> None:
    with pytest.raises(ValueError, match="paper RQ4 datasets"):
        build_rq4_ledger(
            PAPER_CONFIG,
            asset_sha256=RQ4_ASSETS,
            backend_budget=BUDGET,
            dataset_id="unreleased-dataset",
        )
    with pytest.raises(ValueError, match="listed in evaluation.seeds"):
        build_rq4_ledger(
            PAPER_CONFIG,
            asset_sha256=RQ4_ASSETS,
            backend_budget=BUDGET,
            seed=2031,
        )


def test_rq4_spec_and_ledger_reject_wrong_metric_contract(tmp_path: Path) -> None:
    ledger = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=RQ4_ASSETS,
        backend_budget=BUDGET,
    )
    spec = ledger.specifications[0]
    assert spec.expected_metrics == (
        "graph.accuracy",
        "graph.precision",
        "graph.recall",
        "node.coverage",
        "node.workload_reduction",
        "stage_seconds.search",
    )
    reasoning_spec = next(
        row for row in ledger.specifications if row.sweep_parameter == "max_depth"
    )
    assert reasoning_spec.expected_metrics == (
        "node.coverage",
        "node.workload_reduction",
        "stage_seconds.reconstruction",
    )

    payload = spec.to_dict()
    payload["expected_metrics"] = ["invented.metric"]
    with pytest.raises(ValueError, match="expected_metrics mismatch"):
        type(spec).from_dict(payload)

    wrong_file = tmp_path / "wrong.json"
    wrong_file.write_text('{"raw":true}\n', encoding="utf-8")
    wrong = RunArtifact(
        run_id=spec.run_id,
        spec_sha256=spec.spec_sha256,
        evaluator_id="wrong-metrics",
        evaluator_sha256=EVALUATOR_SHA256,
        metrics={"invented.metric": 1.0},
        output_artifact_path=str(wrong_file.resolve()),
        output_artifact_sha256=hashlib.sha256(wrong_file.read_bytes()).hexdigest(),
    )
    with pytest.raises(ValueError, match="metrics differ from its specification"):
        ExperimentLedger("rq4", ledger.specifications, (wrong,))


def test_rq4_execution_requires_verified_artifact_file(tmp_path) -> None:
    ledger = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=RQ4_ASSETS,
        backend_budget=BUDGET,
    )

    def missing_artifact(specification):
        return EvaluationResult(
            metrics={name: 1.0 for name in specification.expected_metrics},
            artifact_sha256="a" * 64,
        )

    with pytest.raises(ValueError, match="artifact_path is required"):
        execute_ledger(
            ledger,
            missing_artifact,
            evaluator_id="missing-artifact",
            evaluator_sha256=EVALUATOR_SHA256,
            max_runs=1,
        )

    spec = ledger.specifications[0]
    metrics = {name: 1.0 for name in spec.expected_metrics}
    artifact = tmp_path / "rq4-measurement.json"
    artifact.write_text(
        json.dumps(
            {
                "format_version": "attackweaver-rq4-measurement-v1",
                "metrics": metrics,
                "run_id": spec.run_id,
                "spec_sha256": spec.spec_sha256,
            }
        ),
        encoding="utf-8",
    )
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    result = EvaluationResult(
        metrics=metrics,
        artifact_sha256=digest,
        artifact_path=artifact,
    )
    assert result.artifact_path == artifact.resolve()

    with pytest.raises(ValueError, match="bytes do not match"):
        EvaluationResult(
            metrics={"score": 1.0},
            artifact_sha256="f" * 64,
            artifact_path=artifact,
        )
    with pytest.raises(ValueError, match="existing regular file"):
        EvaluationResult(
            metrics={"score": 1.0},
            artifact_sha256="f" * 64,
            artifact_path=tmp_path / "missing.json",
        )


def test_rq4_checkpoint_revalidates_retained_measurement_bytes(tmp_path) -> None:
    ledger = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=RQ4_ASSETS,
        backend_budget=BUDGET,
    )
    checkpoint = tmp_path / "rq4-ledger.json"
    completed = execute_ledger(
        ledger,
        RecordingEvaluator(tmp_path),
        evaluator_id="measured-evaluator",
        evaluator_sha256=EVALUATOR_SHA256,
        checkpoint_path=checkpoint,
        max_runs=1,
    )
    retained = Path(completed.artifacts[0].output_artifact_path)
    assert ExperimentLedger.load(checkpoint).artifacts[0].output_artifact_path == str(
        retained
    )

    retained.write_text('{"tampered":true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bytes do not match"):
        ExperimentLedger.load(checkpoint)

    retained.unlink()
    with pytest.raises(ValueError, match="existing regular file"):
        ExperimentLedger.load(checkpoint)


def test_rq4_execution_rejects_wrong_metrics_even_with_real_artifact(tmp_path) -> None:
    ledger = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=RQ4_ASSETS,
        backend_budget=BUDGET,
    )
    artifact = tmp_path / "wrong-metrics.json"
    artifact.write_text('{"measured":true}\n', encoding="utf-8")

    def wrong_metrics(_specification):
        return EvaluationResult(
            metrics={"invented.metric": 1.0},
            artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
            artifact_path=artifact,
        )

    with pytest.raises(ValueError, match="metrics differ from specification"):
        execute_ledger(
            ledger,
            wrong_metrics,
            evaluator_id="wrong-metrics",
            evaluator_sha256=EVALUATOR_SHA256,
            max_runs=1,
        )


def test_rq4_execution_rejects_unbound_or_reused_measurement_artifact(
    tmp_path,
) -> None:
    ledger = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=RQ4_ASSETS,
        backend_budget=BUDGET,
    )
    first, second = ledger.specifications[:2]
    artifact = tmp_path / "measurement.json"
    metrics = _write_experiment_evidence(first, artifact)

    result = EvaluationResult(
        metrics=metrics,
        artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        artifact_path=artifact,
    )
    execute_ledger(
        ledger,
        lambda _specification: result,
        evaluator_id="bound-artifact",
        evaluator_sha256=EVALUATOR_SHA256,
        max_runs=1,
    )
    with pytest.raises(ValueError, match="run_id mismatch"):
        execute_ledger(
            ledger,
            lambda _specification: result,
            evaluator_id="bound-artifact",
            evaluator_sha256=EVALUATOR_SHA256,
            checkpoint_path=(tmp_path / "bound-ledger.json"),
            max_runs=2,
        )


def test_rq4_rejects_missing_baseline_and_multi_parameter_change() -> None:
    payload = json.loads(PAPER_CONFIG.read_text(encoding="utf-8"))
    payload["evaluation"]["sweeps"]["gamma"] = [0.2, 0.5, 1.5, 2.0, 2.5]
    with pytest.raises(ValueError, match="omits its baseline"):
        build_rq4_ledger(
            payload,
            asset_sha256=RQ4_ASSETS,
            backend_budget=BUDGET,
        )

    ledger = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=RQ4_ASSETS,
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
    evaluator_script.write_text(SUBPROCESS_EVIDENCE_WORKER, encoding="utf-8")
    artifact = tmp_path / "rq3-evidence.json"
    evaluator = SubprocessExperimentEvaluator(
        (sys.executable, str(evaluator_script), str(artifact)), timeout_seconds=10
    )
    result = evaluator(_rq3().specifications[0])
    assert set(result.metrics) == set(_rq3().specifications[0].expected_metrics)
    assert len(result.artifact_sha256) == 64
    assert result.artifact_path == artifact.resolve()
    assert len(evaluator.identity_sha256) == 64

    invalid_script = tmp_path / "invalid.py"
    invalid_script.write_text("print('{}')\n", encoding="utf-8")
    invalid = SubprocessExperimentEvaluator((sys.executable, str(invalid_script)))
    with pytest.raises(ValueError, match="invalid experiment evaluator result keys"):
        invalid(_rq3().specifications[0])


def test_rq4_subprocess_evaluator_verifies_returned_artifact_bytes(tmp_path) -> None:
    evaluator_script = tmp_path / "rq4_evaluator.py"
    evaluator_script.write_text(SUBPROCESS_EVIDENCE_WORKER, encoding="utf-8")
    artifact = tmp_path / "measured-rq4.json"
    evaluator = SubprocessExperimentEvaluator(
        (sys.executable, str(evaluator_script), str(artifact)), timeout_seconds=10
    )
    spec = build_rq4_ledger(
        PAPER_CONFIG,
        asset_sha256=RQ4_ASSETS,
        backend_budget=BUDGET,
    ).specifications[0]
    result = evaluator(spec)
    assert result.artifact_path == artifact.resolve()
    assert set(result.metrics) == set(spec.expected_metrics)

    missing_path_script = tmp_path / "missing_path.py"
    missing_path_script.write_text(
        "import json,sys\n"
        "spec=json.load(sys.stdin)\n"
        "json.dump({'metrics':{name:1.0 for name in spec['expected_metrics']},"
        "'artifact_sha256':'0'*64},sys.stdout)\n",
        encoding="utf-8",
    )
    missing_path = SubprocessExperimentEvaluator(
        (sys.executable, str(missing_path_script)), timeout_seconds=10
    )
    with pytest.raises(ValueError, match="invalid experiment evaluator result keys"):
        missing_path(spec)
