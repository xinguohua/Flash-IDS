from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Optional

import pytest

import attackweaver.reproduction_workflow as workflow_module
from attackweaver.cli import build_parser, main
from attackweaver.environment_snapshot import (
    EnvironmentSnapshotError,
    capture_environment_snapshot,
)
from attackweaver.paper_suite import build_paper_suite_plan
from attackweaver.reproduction_workflow import (
    ArtifactSpec,
    GateSpec,
    ReproductionWorkflowRunner,
    WORKFLOW_SPEC_VERSION,
    WORKFLOW_STAGES,
    WorkflowExecutionError,
    WorkflowGateError,
    WorkflowIntegrityError,
    WorkflowSpec,
    WorkflowSpecError,
    WorkflowStep,
    bind_workflow_file,
    build_repository_source_tree_binding,
    load_workflow_spec,
)


ROOT = Path(__file__).resolve().parents[1]


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _artifact(path: str, *, sha256: Optional[str] = None) -> ArtifactSpec:
    return ArtifactSpec(
        scope="workspace",
        path=path,
        kind="file",
        sha256=sha256,
    )


def _build_fixture(
    tmp_path: Path,
    *,
    create_reviews: bool = True,
) -> tuple[Path, Path, WorkflowSpec]:
    repository = tmp_path / "repository"
    workspace = tmp_path / "workspace"
    repository.mkdir(parents=True)
    _write(repository / "attackweaver" / "fixture_runtime.py", "VALUE = 1\n")
    _write(repository / "scripts" / "fixture_step.py", "VALUE = 1\n")
    _write(repository / "pyproject.toml", "[project]\nname = 'fixture'\n")
    seed = repository / "seed.txt"
    _write(seed, "source-bound-input")

    reviews = []
    for index in range(3):
        content = f"independent-review-{index}"
        path = f"gates/reviewer-{index}.json"
        if create_reviews:
            _write(workspace / path, content)
        reviews.append(_artifact(path, sha256=_sha(content)))

    review_gate = GateSpec(
        gate_id="three-independent-reviewers",
        gate_type="independent-review",
        artifacts=tuple(reviews),
        minimum_distinct_sha256=3,
    )
    steps = []
    previous_id = None
    previous_output = None
    writer = (
        "from pathlib import Path;import sys;"
        "p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True);"
        "p.write_text(sys.argv[2],encoding='utf-8')"
    )
    for index, stage in enumerate(WORKFLOW_STAGES):
        step_id = f"step-{index:02d}-{stage}"
        output = _artifact(f"artifacts/{index:02d}-{stage}.txt")
        if previous_output is None:
            inputs = (
                ArtifactSpec(
                    scope="repository",
                    path="seed.txt",
                    kind="file",
                    sha256=_sha("source-bound-input"),
                ),
            )
            needs = ()
        else:
            inputs = (previous_output,)
            needs = (previous_id,)
        steps.append(
            WorkflowStep(
                step_id=step_id,
                stage=stage,
                needs=needs,
                cwd="repository",
                command=(
                    "{python}",
                    "-c",
                    writer,
                    f"{{workspace_root}}/{output.path}",
                    step_id,
                ),
                inputs=inputs,
                outputs=(output,),
                gates=(review_gate,) if stage == "query-review-gate" else (),
                timeout_seconds=10,
            )
        )
        previous_id = step_id
        previous_output = output
    return (
        repository,
        workspace,
        WorkflowSpec(
            workflow_id="test-complete-paper",
            steps=tuple(steps),
            source_tree=build_repository_source_tree_binding(repository),
            environment=capture_environment_snapshot(),
        ),
    )


def _write_spec(path: Path, spec: WorkflowSpec) -> None:
    path.write_text(
        json.dumps(
            spec.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )


def test_complete_ordered_plan_is_versioned_and_hash_bound(tmp_path: Path) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    runner = ReproductionWorkflowRunner(
        spec,
        repository_root=repository,
        workspace_root=workspace,
    )
    plan = runner.plan(check_files=False)
    assert plan["format_version"] == "attackweaver.reproduction-workflow-plan.v1"
    assert plan["spec_sha256"] == spec.spec_sha256
    assert tuple(row["stage"] for row in plan["steps"]) == WORKFLOW_STAGES
    assert all(row["status"] == "planned" for row in plan["steps"])
    assert all(isinstance(row["command"], list) for row in plan["steps"])
    assert plan == runner.plan(check_files=False)


def test_execute_all_stages_shell_free_and_resume_skips_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    runner = ReproductionWorkflowRunner(
        spec,
        repository_root=repository,
        workspace_root=workspace,
    )
    original_run = subprocess.run
    calls = []

    def recording_run(*args, **kwargs):
        calls.append((args, kwargs))
        assert kwargs["shell"] is False
        assert isinstance(args[0], list)
        return original_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", recording_run)
    state = runner.run()
    assert state["status"] == "completed"
    assert spec.environment is not None
    assert (
        state["environment_snapshot_sha256"]
        == spec.environment.snapshot_sha256
    )
    assert len(calls) == len(WORKFLOW_STAGES)
    assert all(
        state["steps"][step.step_id]["status"] == "completed" for step in spec.steps
    )
    assert all(
        state["steps"][step.step_id]["outputs"][0]["sha256"] == _sha(step.step_id)
        for step in spec.steps
    )
    revision = state["revision"]
    resumed = runner.run(resume=True)
    assert resumed["status"] == "completed"
    assert resumed["revision"] == revision
    assert len(calls) == len(WORKFLOW_STAGES)
    assert not runner.state_path.with_name(runner.state_path.name + ".lock").exists()
    assert not list(runner.state_path.parent.glob(".reproduction_state.json.*"))


def test_failure_is_atomic_and_resume_continues_at_failed_step(tmp_path: Path) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    train_index = WORKFLOW_STAGES.index("train")
    train = spec.steps[train_index]
    marker = "{workspace_root}/retry.marker"
    output = f"{{workspace_root}}/{train.outputs[0].path}"
    fail_once = (
        "from pathlib import Path;import sys;"
        "m=Path(sys.argv[1]);o=Path(sys.argv[2]);first=not m.exists();"
        "m.write_text('attempted',encoding='utf-8') if first else "
        "o.write_text(sys.argv[3],encoding='utf-8');"
        "sys.exit(7 if first else 0)"
    )
    changed_steps = list(spec.steps)
    changed_steps[train_index] = replace(
        train,
        command=("{python}", "-c", fail_once, marker, output, train.step_id),
    )
    failing_spec = WorkflowSpec(
        spec.workflow_id,
        tuple(changed_steps),
        source_tree=spec.source_tree,
        environment=spec.environment,
    )
    runner = ReproductionWorkflowRunner(
        failing_spec,
        repository_root=repository,
        workspace_root=workspace,
    )
    with pytest.raises(WorkflowExecutionError, match="status 7"):
        runner.run()
    failed = json.loads(runner.state_path.read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["steps"][train.step_id]["status"] == "failed"
    assert failed["steps"][train.step_id]["attempts"] == 1
    assert not (workspace / train.outputs[0].path).exists()

    completed = runner.run(resume=True)
    assert completed["status"] == "completed"
    assert completed["steps"][train.step_id]["attempts"] == 2
    assert all(
        completed["steps"][step.step_id]["attempts"] == 1
        for step in spec.steps[:train_index]
    )


def test_resume_rejects_tampered_completed_output_and_state(tmp_path: Path) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    runner = ReproductionWorkflowRunner(
        spec,
        repository_root=repository,
        workspace_root=workspace,
    )
    runner.run()
    _write(workspace / spec.steps[0].outputs[0].path, "tampered")
    with pytest.raises(WorkflowIntegrityError, match="completed output changed"):
        runner.run(resume=True)

    repository2, workspace2, spec2 = _build_fixture(tmp_path / "second")
    runner2 = ReproductionWorkflowRunner(
        spec2,
        repository_root=repository2,
        workspace_root=workspace2,
    )
    runner2.run()
    payload = json.loads(runner2.state_path.read_text(encoding="utf-8"))
    payload["status"] = "failed"
    runner2.state_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(WorkflowIntegrityError, match="seal mismatch"):
        runner2.run(resume=True)


def test_review_gate_blocks_missing_or_reused_evidence(tmp_path: Path) -> None:
    repository, workspace, spec = _build_fixture(tmp_path, create_reviews=False)
    runner = ReproductionWorkflowRunner(
        spec,
        repository_root=repository,
        workspace_root=workspace,
    )
    with pytest.raises(WorkflowGateError, match="three-independent-reviewers"):
        runner.run()
    query_step = spec.steps[WORKFLOW_STAGES.index("query-review-gate")]
    assert query_step.gates[0].minimum_distinct_sha256 == 3

    duplicate = _artifact("gate/a.json", sha256="a" * 64)
    with pytest.raises(WorkflowSpecError, match="distinct SHA-256"):
        GateSpec(
            gate_id="not-independent",
            gate_type="independent-review",
            artifacts=(
                duplicate,
                _artifact("gate/b.json", sha256="a" * 64),
                _artifact("gate/c.json", sha256="a" * 64),
            ),
            minimum_distinct_sha256=3,
        )


def test_plan_and_dry_run_are_non_mutating(tmp_path: Path) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    runner = ReproductionWorkflowRunner(
        spec,
        repository_root=repository,
        workspace_root=workspace,
    )
    before = sorted(path.relative_to(workspace) for path in workspace.rglob("*"))
    static = runner.plan(check_files=False)
    dry = runner.plan(check_files=True)
    after = sorted(path.relative_to(workspace) for path in workspace.rglob("*"))
    assert static["steps"][0]["status"] == "planned"
    assert dry["steps"][0]["status"] == "ready"
    assert dry["steps"][1]["status"] == "dependency-pending"
    assert before == after
    assert not runner.state_path.exists()


def test_binder_measures_workspace_slots_and_verifies_repository_inputs(
    tmp_path: Path,
) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    query_index = WORKFLOW_STAGES.index("query-review-gate")
    query = spec.steps[query_index]
    placeholder_reviews = tuple(
        replace(artifact, sha256=str(index + 1) * 64)
        for index, artifact in enumerate(query.gates[0].artifacts)
    )
    placeholder_gate = replace(query.gates[0], artifacts=placeholder_reviews)
    changed = list(spec.steps)
    changed[query_index] = replace(
        query,
        inputs=query.inputs + (placeholder_reviews[0],),
        gates=(placeholder_gate,),
    )
    template = WorkflowSpec(spec.workflow_id, tuple(changed))
    template_path = tmp_path / "workflow.template.json"
    output_path = workspace / "workflow.bound.json"
    _write_spec(template_path, template)
    binding = bind_workflow_file(
        template_path,
        repository_root=repository,
        workspace_root=workspace,
        output_path=output_path,
    )
    assert binding.workspace_artifacts_bound == 3
    assert binding.repository_artifacts_verified == 1
    assert binding.repository_source_files_bound == 3
    bound = load_workflow_spec(output_path)
    assert bound.source_tree is not None
    assert binding.repository_source_tree_sha256 == bound.source_tree.source_tree_sha256
    assert bound.environment is not None
    assert (
        binding.environment_snapshot_sha256
        == bound.environment.snapshot_sha256
    )
    assert binding.installed_distributions_bound == len(
        bound.environment.distributions
    )
    bound_query = bound.steps[query_index]
    expected = tuple(_sha(f"independent-review-{index}") for index in range(3))
    assert tuple(item.sha256 for item in bound_query.gates[0].artifacts) == expected
    assert bound_query.inputs[-1].sha256 == expected[0]
    serialized = json.loads(output_path.read_text(encoding="utf-8"))
    assert serialized["spec_sha256"] == bound.spec_sha256
    assert not list(workspace.glob(".workflow.bound.json.*"))

    stale_steps = list(template.steps)
    stale_steps[0] = replace(
        stale_steps[0],
        inputs=(replace(stale_steps[0].inputs[0], sha256="f" * 64),),
    )
    stale = WorkflowSpec(template.workflow_id, tuple(stale_steps))
    stale_path = tmp_path / "stale.template.json"
    _write_spec(stale_path, stale)
    with pytest.raises(WorkflowIntegrityError, match="SHA-256 mismatch"):
        bind_workflow_file(
            stale_path,
            repository_root=repository,
            workspace_root=workspace,
            output_path=workspace / "stale.bound.json",
        )


@pytest.mark.parametrize(
    "relative",
    (
        "attackweaver/fixture_runtime.py",
        "attackweaver/injected_runtime.py",
        "scripts/fixture_step.py",
        "pyproject.toml",
    ),
)
def test_bound_workflow_rejects_tampered_execution_source_before_run(
    tmp_path: Path,
    relative: str,
) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    template = WorkflowSpec(spec.workflow_id, spec.steps)
    template_path = tmp_path / "workflow.template.json"
    output_path = workspace / "workflow.bound.json"
    _write_spec(template_path, template)
    bind_workflow_file(
        template_path,
        repository_root=repository,
        workspace_root=workspace,
        output_path=output_path,
    )
    bound = load_workflow_spec(output_path)
    assert bound.source_tree is not None
    _write(repository / relative, "tampered execution source\n")
    runner = ReproductionWorkflowRunner(
        bound,
        repository_root=repository,
        workspace_root=workspace,
    )
    with pytest.raises(WorkflowIntegrityError, match="source tree changed"):
        runner.run()


def test_resume_revalidates_bound_repository_source_tree(tmp_path: Path) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    template_path = tmp_path / "workflow.template.json"
    output_path = workspace / "workflow.bound.json"
    _write_spec(template_path, WorkflowSpec(spec.workflow_id, spec.steps))
    bind_workflow_file(
        template_path,
        repository_root=repository,
        workspace_root=workspace,
        output_path=output_path,
    )
    bound = load_workflow_spec(output_path)
    runner = ReproductionWorkflowRunner(
        bound,
        repository_root=repository,
        workspace_root=workspace,
    )
    runner.run()
    _write(repository / "attackweaver" / "fixture_runtime.py", "VALUE = 2\n")
    with pytest.raises(WorkflowIntegrityError, match="source tree changed"):
        runner.run(resume=True)


def test_execution_rejects_an_unbound_source_tree(tmp_path: Path) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    unbound = WorkflowSpec(spec.workflow_id, spec.steps)
    runner = ReproductionWorkflowRunner(
        unbound,
        repository_root=repository,
        workspace_root=workspace,
    )
    with pytest.raises(
        WorkflowIntegrityError, match="no repository source-tree binding"
    ):
        runner.run()


def test_execution_rejects_an_unbound_or_changed_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    without_environment = WorkflowSpec(
        spec.workflow_id,
        spec.steps,
        source_tree=spec.source_tree,
    )
    runner = ReproductionWorkflowRunner(
        without_environment,
        repository_root=repository,
        workspace_root=workspace,
    )
    with pytest.raises(
        WorkflowIntegrityError, match="no execution-environment binding"
    ):
        runner.run()

    changed_runner = ReproductionWorkflowRunner(
        spec,
        repository_root=repository,
        workspace_root=workspace,
    )

    def reject_changed_environment(_):
        raise EnvironmentSnapshotError(
            "execution environment changed after workflow binding"
        )

    monkeypatch.setattr(
        workflow_module,
        "verify_environment_snapshot",
        reject_changed_environment,
    )
    with pytest.raises(WorkflowIntegrityError, match="environment changed"):
        changed_runner.run()


def test_artifact_verification_rejects_an_internal_symlink(tmp_path: Path) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    target = workspace / "real-review.json"
    _write(target, '{"reviewed":true}\n')
    linked = workspace / "linked-review.json"
    linked.symlink_to(target.name)
    runner = ReproductionWorkflowRunner(
        spec,
        repository_root=repository,
        workspace_root=workspace,
    )
    artifact = ArtifactSpec(
        scope="workspace",
        path=linked.name,
        kind="file",
        sha256=_sha('{"reviewed":true}\n'),
    )

    with pytest.raises(WorkflowIntegrityError, match="symbolic links"):
        runner._measure_artifact(artifact)


def test_bind_cli_and_default_reproduce_spec_path(tmp_path: Path, capsys) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    template_path = tmp_path / "workflow.template.json"
    _write_spec(template_path, spec)
    assert (
        main(
            [
                "bind-reproduction-workflow",
                "--template",
                str(template_path),
                "--repository-root",
                str(repository),
                "--workspace-root",
                str(workspace),
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    bound_path = workspace / "reproduction-workflow.bound.json"
    assert report["output"] == str(bound_path)
    assert report["spec_sha256"] == load_workflow_spec(bound_path).spec_sha256
    assert (
        main(
            [
                "reproduce-paper",
                "--repository-root",
                str(repository),
                "--workspace-root",
                str(workspace),
                "--plan",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["spec_sha256"] == report["spec_sha256"]


def test_preexisting_output_and_live_lock_fail_closed(tmp_path: Path) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    runner = ReproductionWorkflowRunner(
        spec,
        repository_root=repository,
        workspace_root=workspace,
    )
    _write(workspace / spec.steps[0].outputs[0].path, "untracked")
    with pytest.raises(WorkflowIntegrityError, match="output exists"):
        runner.run()

    repository2, workspace2, spec2 = _build_fixture(tmp_path / "locked")
    runner2 = ReproductionWorkflowRunner(
        spec2,
        repository_root=repository2,
        workspace_root=workspace2,
    )
    lock = runner2.state_path.with_name(runner2.state_path.name + ".lock")
    _write(
        lock,
        json.dumps(
            {
                "created_at": "now",
                "pid": os.getpid(),
                "workflow_id": spec2.workflow_id,
            }
        ),
    )
    with pytest.raises(WorkflowExecutionError, match="locked"):
        runner2.run()


def test_spec_rejects_incomplete_dag_unbound_inputs_and_shells(
    tmp_path: Path,
) -> None:
    _, _, spec = _build_fixture(tmp_path)
    with pytest.raises(WorkflowSpecError, match="every paper stage"):
        WorkflowSpec(spec.workflow_id, spec.steps[:-1])

    changed = list(spec.steps)
    changed[1] = replace(
        changed[1],
        inputs=(_artifact("external/unbound.json"),),
    )
    with pytest.raises(WorkflowSpecError, match="explicit SHA-256"):
        WorkflowSpec(spec.workflow_id, tuple(changed))

    changed = list(spec.steps)
    changed[-1] = replace(changed[-1], command=("/bin/sh", "-c", "true"))
    shell_spec = WorkflowSpec(spec.workflow_id, tuple(changed))
    with pytest.raises(WorkflowSpecError, match="shell wrapper"):
        ReproductionWorkflowRunner(
            shell_spec,
            repository_root=tmp_path / "repository",
            workspace_root=tmp_path / "workspace",
        ).plan()

    changed = list(spec.steps)
    changed[1] = replace(changed[1], needs=(spec.steps[0].step_id,))
    changed[0] = replace(
        changed[0],
        outputs=(
            _artifact(
                "artifacts/tree",
            ),
        ),
    )
    changed[1] = replace(
        changed[1],
        inputs=(_artifact("artifacts/tree"),),
        outputs=(
            _artifact(
                "artifacts/tree/child",
            ),
        ),
    )
    with pytest.raises(WorkflowSpecError, match="cannot be nested"):
        WorkflowSpec(spec.workflow_id, tuple(changed))


def test_cli_plan_execute_and_resume(tmp_path: Path, capsys) -> None:
    repository, workspace, spec = _build_fixture(tmp_path)
    spec_path = tmp_path / "workflow.json"
    _write_spec(spec_path, spec)
    assert (
        main(
            [
                "reproduce-paper",
                "--spec",
                str(spec_path),
                "--repository-root",
                str(repository),
                "--workspace-root",
                str(workspace),
                "--plan",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["spec_sha256"] == spec.spec_sha256
    assert (
        main(
            [
                "reproduce-paper",
                "--spec",
                str(spec_path),
                "--repository-root",
                str(repository),
                "--workspace-root",
                str(workspace),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "completed"
    assert (
        main(
            [
                "reproduce-paper",
                "--spec",
                str(spec_path),
                "--repository-root",
                str(repository),
                "--workspace-root",
                str(workspace),
                "--resume",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "completed"


def test_checked_in_schema_and_sample_workflow_are_valid() -> None:
    schema = json.loads(
        (ROOT / "schemas/reproduction_workflow.schema.json").read_text(encoding="utf-8")
    )
    assert schema["$schema"].endswith("2020-12/schema")
    sample = load_workflow_spec(ROOT / "configs/reproduction_workflow.template.json")
    assert sample.format_version == WORKFLOW_SPEC_VERSION
    assert tuple(dict.fromkeys(step.stage for step in sample.steps)) == WORKFLOW_STAGES
    counts = {
        stage: sum(step.stage == stage for step in sample.steps)
        for stage in WORKFLOW_STAGES
    }
    assert counts["acquire"] == 3
    assert counts["ingest"] == 8
    assert counts["graph"] == 8
    trainer = next(
        step
        for step in sample.steps
        if step.step_id == "train-five-seed-model-bundle"
    )
    assert trainer.command.count("--graph") == 8
    assert trainer.command.count("--baseline-config") == 5
    assert "train-paper-seed-bundle" in trainer.command
    assert "--output-root" in trainer.command
    assert "{workspace_root}/models/seeds" in trainer.command
    assert "--device" in trainer.command
    assert trainer.command[trainer.command.index("--device") + 1] == "cuda"
    assert "verify-complete-query-bundle" in trainer.needs
    assert "--query-bundle-manifest" in trainer.command
    assert "--query-bundle-verification" in trainer.command
    assert "--query-artifact-root" in trainer.command
    lora = trainer
    assert (
        "{workspace_root}/corpus-v2/attackweaver_instruction_corpus_v2.jsonl"
        in lora.command
    )
    protocol = next(
        step for step in sample.steps if step.step_id == "materialize-runtime-protocol"
    )
    assert protocol.stage == "corpus-v2"
    assert "materialize-paper-corpus-v2" in protocol.needs
    assert "--review-annotations" in protocol.command
    assert "--runtime-observations" in protocol.command
    assert "--corpus-provenance" in protocol.command
    protocol_output = protocol.command[protocol.command.index("--output") + 1]
    assert lora.command[lora.command.index("--runtime-protocol") + 1] == protocol_output
    assert lora.command[lora.command.index("--corpus-provenance") + 1] == (
        "{workspace_root}/corpus-v2/corpus_v2_provenance.jsonl"
    )
    assert protocol.step_id in lora.needs
    query = next(
        step for step in sample.steps if step.step_id == "verify-complete-query-bundle"
    )
    assert "verify-query-bundle" in query.command
    assert "--artifact-root" in query.command
    suite = next(
        step for step in sample.steps if step.step_id == "run-complete-paper-suite"
    )
    marker = suite.command.index("--evaluator-arg=--asset-root")
    assert suite.command[marker + 1] == "--evaluator-arg={workspace_root}"
    resolved = [
        value.replace("{python}", sys.executable)
        .replace("{repository_root}", str(ROOT))
        .replace("{workspace_root}", "/tmp/paper-workspace")
        for value in suite.command
    ]
    parsed = build_parser().parse_args(resolved[3:])
    assert parsed.evaluator_arg[-2:] == ["--asset-root", "/tmp/paper-workspace"]
    assert any(
        gate.gate_type == "independent-review"
        for step in sample.steps
        for gate in step.gates
    )


def test_checked_in_template_binds_every_external_workspace_slot(
    tmp_path: Path,
) -> None:
    template_path = ROOT / "configs/reproduction_workflow.template.json"
    template = load_workflow_spec(template_path)
    workspace = tmp_path / "paper-workspace"
    external = {}
    declared_outputs = {
        artifact.logical_key for step in template.steps for artifact in step.outputs
    }
    for step in template.steps:
        artifacts = list(step.inputs)
        for gate in step.gates:
            artifacts.extend(gate.artifacts)
        for artifact in artifacts:
            if (
                artifact.scope == "workspace"
                and artifact.sha256 is not None
                and artifact.logical_key not in declared_outputs
            ):
                external[artifact.logical_key] = artifact
    for (_, relative), artifact in sorted(external.items()):
        path = workspace / relative
        if artifact.kind == "directory":
            path.mkdir(parents=True, exist_ok=True)
        else:
            _write(path, f"real caller input for {relative}")
    output = workspace / "reproduction-workflow.bound.json"
    binding = bind_workflow_file(
        template_path,
        repository_root=ROOT,
        workspace_root=workspace,
        output_path=output,
    )
    assert binding.workspace_artifacts_bound == len(external) == 29
    bound = load_workflow_spec(output)
    assert bound.spec_sha256 == binding.workflow.spec_sha256
    runner = ReproductionWorkflowRunner(
        template,
        repository_root=ROOT,
        workspace_root=workspace,
    )
    assert all(
        digest
        == runner._measure_artifact(
            external[("workspace", logical.split(":", 1)[1])],
            enforce_expected=False,
        ).sha256
        for logical, digest in binding.workspace_bindings.items()
    )


def test_complete_workflow_rejects_external_or_unbound_runtime_protocol() -> None:
    template = load_workflow_spec(
        ROOT / "configs/reproduction_workflow.template.json"
    )
    steps = list(template.steps)
    trainer_index = next(
        index
        for index, step in enumerate(steps)
        if step.step_id == "train-five-seed-model-bundle"
    )
    trainer = steps[trainer_index]

    command = list(trainer.command)
    provenance_index = command.index("--corpus-provenance")
    del command[provenance_index : provenance_index + 2]
    steps[trainer_index] = replace(trainer, command=tuple(command))
    with pytest.raises(WorkflowSpecError, match="--corpus-provenance"):
        WorkflowSpec(template.workflow_id, tuple(steps))

    steps = list(template.steps)
    trainer = steps[trainer_index]
    command = list(trainer.command)
    runtime_index = command.index("--runtime-protocol") + 1
    command[runtime_index] = (
        "{workspace_root}/workflow-inputs/corpus/caller-runtime-protocol.jsonl"
    )
    steps[trainer_index] = replace(trainer, command=tuple(command))
    with pytest.raises(WorkflowSpecError, match="consume the materialized"):
        WorkflowSpec(template.workflow_id, tuple(steps))

    steps = list(template.steps)
    trainer = steps[trainer_index]
    command = list(trainer.command)
    command[command.index("--device") + 1] = "cpu"
    steps[trainer_index] = replace(trainer, command=tuple(command))
    with pytest.raises(WorkflowSpecError, match="CUDA training explicitly"):
        WorkflowSpec(template.workflow_id, tuple(steps))

    steps = list(template.steps)
    trainer = steps[trainer_index]
    command = list(trainer.command)
    graph_index = command.index("--graph")
    del command[graph_index : graph_index + 2]
    steps[trainer_index] = replace(trainer, command=tuple(command))
    with pytest.raises(WorkflowSpecError, match="eight canonical graphs"):
        WorkflowSpec(template.workflow_id, tuple(steps))



def test_five_seed_aggregate_requires_the_fixed_paper_seeds(tmp_path: Path) -> None:
    records = []
    for seed, value in zip((2026, 2027, 2028, 2029, 2030), (1, 2, 3, 4, 5)):
        records.append(
            {
                "condition": "paper",
                "method": "AttackWeaver",
                "metric": "graph.f1",
                "plan_sha256": "f" * 64,
                "rq": "RQ1",
                "scenario_id": "scenario-1",
                "seed": seed,
                "table": "tab:method-comparison",
                "unit_id": "scenario-1",
                "value": value,
            }
        )
    records_path = tmp_path / "records.json"
    records_path.write_text(json.dumps(records), encoding="utf-8")
    aggregate_path = tmp_path / "aggregate.json"
    script = ROOT / "scripts/aggregate_paper_suite.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "aggregate",
            "--records",
            str(records_path),
            "--output",
            str(aggregate_path),
        ],
        check=False,
        capture_output=True,
        text=True,
        shell=False,
    )
    assert completed.returncode == 0, completed.stderr
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    assert aggregate["aggregate_count"] == 1
    assert aggregate["aggregates"][0]["mean"] == 3
    assert aggregate["aggregates"][0]["sample_std"] == pytest.approx(2.5**0.5)

    records[0]["seed"] = 2025
    records_path.write_text(json.dumps(records), encoding="utf-8")
    rejected = subprocess.run(
        [
            sys.executable,
            str(script),
            "aggregate",
            "--records",
            str(records_path),
            "--output",
            str(tmp_path / "rejected.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
        shell=False,
    )
    assert rejected.returncode == 2
    assert "seeds 2026-2030" in rejected.stderr


def test_bundle_rejects_an_unverified_placeholder_ledger(tmp_path: Path) -> None:
    plan = build_paper_suite_plan(ROOT)
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan.to_dict()), encoding="utf-8")
    records = []
    for seed, value in zip((2026, 2027, 2028, 2029, 2030), (1, 2, 3, 4, 5)):
        records.append(
            {
                "condition": "paper",
                "method": "AttackWeaver",
                "metric": "graph.f1",
                "plan_sha256": plan.plan_sha256,
                "rq": "RQ1",
                "scenario_id": "scenario-1",
                "seed": seed,
                "table": "tab:method-comparison",
                "unit_id": "scenario-1",
                "value": value,
            }
        )
    records_path = tmp_path / "records.json"
    records_path.write_text(json.dumps(records), encoding="utf-8")
    aggregate_path = tmp_path / "aggregate.json"
    script = ROOT / "scripts/aggregate_paper_suite.py"
    assert (
        subprocess.run(
            [
                sys.executable,
                str(script),
                "aggregate",
                "--records",
                str(records_path),
                "--output",
                str(aggregate_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            shell=False,
        ).returncode
        == 0
    )
    ledger = tmp_path / "ledger.json"
    ledger.write_text('{"measured":true}\n', encoding="utf-8")
    bundle = tmp_path / "bundle"
    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "export",
            "--aggregate",
            str(aggregate_path),
            "--ledger",
            str(ledger),
            "--records",
            str(records_path),
            "--plan",
            str(plan_path),
            "--repository-root",
            str(ROOT),
            "--output-dir",
            str(bundle),
        ],
        check=False,
        capture_output=True,
        text=True,
        shell=False,
    )
    assert completed.returncode == 2
    assert "paper-suite ledger keys" in completed.stderr
    assert not bundle.exists()


def test_workflow_module_is_python_39_compatible() -> None:
    source = (ROOT / "attackweaver/reproduction_workflow.py").read_text(
        encoding="utf-8"
    )
    ast.parse(source, filename="reproduction_workflow.py", feature_version=(3, 9))
