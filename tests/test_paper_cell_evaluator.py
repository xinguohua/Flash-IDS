from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from attackweaver.environment_snapshot import (
    ENVIRONMENT_SNAPSHOT_ENV_NAMES,
    environment_snapshot_variables,
    load_environment_snapshot_file,
)
from attackweaver.observation_domain import observation_domain_sha256
from attackweaver.paper_cell_evidence import (
    derive_paper_cell_metrics,
    verify_paper_cell_measurement,
)
from attackweaver.paper_cell_evaluator import evaluate_one
from attackweaver.paper_cell_evaluator import build_parser
from attackweaver.paper_suite import build_paper_suite_plan
from attackweaver.paper_suite_runner import (
    SubprocessPaperSuiteEvaluator,
    build_paper_suite_ledger,
)
from attackweaver.query import canonical_json_sha256
from attackweaver.raw_evidence_producer import (
    ExecutionRecordArtifact,
    produce_raw_evidence_from_manifest,
    verify_producer_provenance,
)
from evidence_fixture import build_producer_case


ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _write_canonical_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _fixture(tmp_path: Path):
    plan = build_paper_suite_plan(ROOT)
    ledger = build_paper_suite_ledger(
        plan, evaluator_id="adapter", evaluator_sha256="a" * 64
    )
    spec = ledger.specifications[0]

    prepared = build_producer_case(
        tmp_path / "producer-source",
        output_kind="paper_cell",
        run_id=spec.point.run_id,
        seed=spec.point.seed,
        spec_sha256=spec.spec_sha256,
        unit_id=spec.point.unit_id,
        request_sha256="0" * 64,
        ground_truth_asset_name="measurement_input",
        required_stages=(),
    )
    asset = prepared.asset_paths["measurement_input"]
    domain_path = prepared.asset_paths["observation_domain"]
    worker = tmp_path / "measured_worker.py"
    worker.write_text(
        "import hashlib,json,pathlib,sys\n"
        f"sys.path.insert(0,{str(ROOT)!r})\n"
        f"sys.path.insert(0,{str(ROOT / 'tests')!r})\n"
        "from evidence_fixture import build_producer_case\n"
        "req=json.load(sys.stdin)\n"
        "spec=req['specification']\n"
        "assert pathlib.Path(req['assets']['measurement_input']['path']).is_file()\n"
        "root=pathlib.Path(req['workspace_root'])\n"
        "request_sha=hashlib.sha256(json.dumps(req,sort_keys=True,separators=(',',':')).encode()).hexdigest()\n"
        "case=build_producer_case(root/'producer-source',output_kind='paper_cell',run_id=spec['point']['run_id'],seed=spec['point']['seed'],spec_sha256=spec['spec_sha256'],unit_id=spec['point']['unit_id'],request_sha256=request_sha,ground_truth_asset_name='measurement_input',required_stages=())\n"
        "out=case.evidence_path\n"
        "digest=hashlib.sha256(out.read_bytes()).hexdigest()\n"
        "json.dump({'evidence_path':str(out.relative_to(root)),"
        "'evidence_sha256':digest},sys.stdout)\n",
        encoding="utf-8",
    )
    assets_path = tmp_path / "assets.json"
    _write_json(
        assets_path,
        {
            "schema_version": "attackweaver.paper-cell-assets.v1",
            "plan_sha256": plan.plan_sha256,
            "assets": {
                "measurement_input": {
                    "path": str(asset.relative_to(tmp_path)),
                    "sha256": _sha(asset),
                },
                "observation_domain": {
                    "path": str(domain_path.relative_to(tmp_path)),
                    "sha256": _sha(domain_path),
                },
            },
        },
    )
    routing_path = tmp_path / "routing.json"
    _write_json(
        routing_path,
        {
            "schema_version": "attackweaver.paper-cell-routing.v1",
            "plan_sha256": plan.plan_sha256,
            "routes": [
                {
                    "route_id": "rq1-measured-worker",
                    "match": {"rq": spec.point.rq},
                    "command": [sys.executable, worker.name],
                    "asset_names": ["measurement_input", "observation_domain"],
                    "timeout_seconds": 10,
                }
            ],
        },
    )
    return spec, routing_path, assets_path, asset


def test_first_party_adapter_routes_shell_free_and_verifies_output_artifact(
    tmp_path: Path,
) -> None:
    spec, routing, assets, _ = _fixture(tmp_path)
    result = evaluate_one(
        spec,
        routing_path=routing,
        assets_path=assets,
        repository_root=tmp_path,
        extension_mode=True,
    )
    assert set(result["metrics"]) == set(spec.point.metrics)
    assert result["metrics"]["graph.accuracy"] == pytest.approx(0.8)
    assert result["metrics"]["graph.precision"] == pytest.approx(0.9)
    output = tmp_path / "measurements" / f"{spec.point.run_id}.json"
    request = tmp_path / "requests" / f"{spec.point.run_id}.json"
    assert result["artifact_path"] == str(output.resolve())
    assert result["artifact_sha256"] == _sha(output)
    assert request.is_file()
    measurement = json.loads(output.read_text(encoding="utf-8"))
    assert measurement["format_version"] == "attackweaver.paper-cell-measurement.v5"
    snapshot = measurement["environment_snapshot"]
    assert len(snapshot["snapshot_sha256"]) == 64
    assert Path(snapshot["file"]["path"]).is_file()
    assert snapshot["file"]["sha256"] == _sha(Path(snapshot["file"]["path"]))
    assert measurement["request_path"] == request.relative_to(tmp_path).as_posix()
    captured, _, _ = load_environment_snapshot_file(
        Path(snapshot["file"]["path"]),
        expected_file_sha256=snapshot["file"]["sha256"],
        expected_snapshot_sha256=snapshot["snapshot_sha256"],
    )
    request_payload = json.loads(request.read_text(encoding="utf-8"))
    expected_variables = environment_snapshot_variables(
        Path(snapshot["file"]["path"]), captured, snapshot["file"]["sha256"]
    )
    assert set(expected_variables) == set(ENVIRONMENT_SNAPSHOT_ENV_NAMES)
    assert all(
        request_payload["environment_sha256"][name]
        == hashlib.sha256(value.encode("utf-8")).hexdigest()
        for name, value in expected_variables.items()
    )
    evidence = json.loads(
        (tmp_path / measurement["evidence_path"]).read_text(encoding="utf-8")
    )
    provenance = verify_producer_provenance(evidence)
    snapshot_sources = [
        row for row in provenance["sources"] if row["role"] == "environment_snapshot"
    ]
    assert len(snapshot_sources) == 1
    assert snapshot_sources[0]["file_sha256"] == snapshot["file"]["sha256"]


def test_evaluate_one_verifies_runtime_domain_recipe_execution_output_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = build_paper_suite_plan(ROOT)
    ledger = build_paper_suite_ledger(
        plan, evaluator_id="adapter", evaluator_sha256="a" * 64
    )
    spec = next(row for row in ledger.specifications if row.point.rq == "RQ3")
    template_case = build_producer_case(
        tmp_path / "template-source",
        output_kind="experiment",
        run_id="template-source",
        seed=spec.point.seed,
        spec_sha256=spec.spec_sha256,
        unit_id=spec.point.unit_id,
        ground_truth_asset_name="measurement_input",
        required_stages=(),
    )
    selected_truth = template_case.asset_paths["measurement_input"]
    template_path = template_case.asset_paths["observation_domain"]
    template = json.loads(template_path.read_text(encoding="utf-8"))
    template["graph_labels"] = None
    template["domain_sha256"] = observation_domain_sha256(template)
    _write_canonical_json(template_path, template)
    template_sha256 = _sha(template_path)

    recipe_asset_name = f"recipe:{spec.point.run_id}"
    runtime_output_id = "runtime_observation_domain"
    owner_command_id = "merge-runtime-observation-domain"
    recipe = {
        "domain": {
            "asset_name": "observation_domain",
            "output": runtime_output_id,
        },
        "final": {
            "derive_community_from_hunts": False,
            "explanations": [],
            "hunt_results": [],
            "predictions": [],
        },
        "format_version": "attackweaver.paper-point-execution.v1",
        "ground_truth": [
            {
                "asset_name": "measurement_input",
                "request_asset": "measurement_input",
            }
        ],
        "operation": "component_ablation",
        "pricing": None,
        "pricing_source_document": None,
        "recipe_sha256": "",
        "request_assets": ["measurement_input", "observation_domain"],
        "source_tree": {"request_asset": "measurement_input"},
        "spec_sha256": spec.spec_sha256,
        "stages": [
            {
                "commands": [
                    {
                        "arguments": [
                            {"literal": "--domain"},
                            {"asset": "observation_domain"},
                            {"literal": "--output"},
                            {"output": runtime_output_id},
                        ],
                        "command_id": owner_command_id,
                        "outputs": {
                            runtime_output_id: {
                                "path": "runtime-domain.json",
                                "role": "observation_domain",
                                "scenario_id": None,
                            }
                        },
                        "source_asset": "measurement_input",
                        "subcommand": "merge-observation-domains",
                        "timeout_seconds": 10,
                    }
                ],
                "name": None,
            }
        ],
    }
    recipe["recipe_sha256"] = canonical_json_sha256(
        {name: value for name, value in recipe.items() if name != "recipe_sha256"}
    )
    recipe_path = tmp_path / "runtime-recipe.json"
    _write_canonical_json(recipe_path, recipe)

    assets_path = tmp_path / "assets.json"
    _write_json(
        assets_path,
        {
            "schema_version": "attackweaver.paper-cell-assets.v1",
            "plan_sha256": plan.plan_sha256,
            "assets": {
                "measurement_input": {
                    "path": str(selected_truth.relative_to(tmp_path)),
                    "sha256": _sha(selected_truth),
                },
                "observation_domain": {
                    "path": str(template_path.relative_to(tmp_path)),
                    "sha256": template_sha256,
                },
                recipe_asset_name: {
                    "path": str(recipe_path.relative_to(tmp_path)),
                    "sha256": _sha(recipe_path),
                },
            },
        },
    )
    routing_path = tmp_path / "routing.json"
    _write_json(
        routing_path,
        {
            "schema_version": "attackweaver.paper-cell-routing.v1",
            "plan_sha256": plan.plan_sha256,
            "routes": [
                {
                    "route_id": "runtime-domain-cell",
                    "match": {"rq": spec.point.rq},
                    "command": [
                        sys.executable,
                        "-m",
                        "attackweaver.cli",
                        "execute-paper-point",
                        "--recipe-asset",
                        recipe_asset_name,
                    ],
                    "asset_names": [
                        "measurement_input",
                        "observation_domain",
                        recipe_asset_name,
                    ],
                    "timeout_seconds": 10,
                }
            ],
        },
    )

    def fake_executor(argv, **kwargs):
        request = json.loads(kwargs["input"])
        request_sha256 = hashlib.sha256(
            json.dumps(
                request, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        source_root = (
            Path(request["workspace_root"])
            / "evidence-sources"
            / spec.point.run_id
        )
        with monkeypatch.context() as context:
            for name in ENVIRONMENT_SNAPSHOT_ENV_NAMES:
                context.setenv(name, kwargs["env"][name])
            case = build_producer_case(
                source_root,
                output_kind="paper_cell",
                run_id=spec.point.run_id,
                seed=spec.point.seed,
                spec_sha256=spec.spec_sha256,
                unit_id=spec.point.unit_id,
                request_sha256=request_sha256,
                ground_truth_asset_name="measurement_input",
                required_stages=(),
            )
            manifest = json.loads(case.manifest_path.read_text(encoding="utf-8"))
            execution_path = source_root / manifest["execution_record"]["path"]
            execution_payload = json.loads(execution_path.read_text(encoding="utf-8"))
            runtime_domain_path = source_root / "outputs" / "runtime-domain.json"
            runtime_domain_path.parent.mkdir(parents=True, exist_ok=True)
            runtime_domain_path.write_bytes(
                case.asset_paths["observation_domain"].read_bytes()
            )
            runtime_domain_sha256 = _sha(runtime_domain_path)
            runtime_stdout = source_root / "runtime-domain.stdout"
            runtime_stderr = source_root / "runtime-domain.stderr"
            runtime_stdout.write_bytes(b"")
            runtime_stderr.write_bytes(b"")

            def source(role: str, kind: str, path: Path):
                return {
                    "file_sha256": _sha(path),
                    "kind": kind,
                    "path": str(path.resolve()),
                    "role": role,
                }

            execution_sources = list(execution_payload["sources"])
            execution_sources.extend(
                (
                    source("output:runtime-domain", "output", runtime_domain_path),
                    source("runtime-domain:stderr", "stderr", runtime_stderr),
                    source("runtime-domain:stdout", "stdout", runtime_stdout),
                )
            )
            execution_sources.sort(
                key=lambda row: (
                    row["kind"], row["role"], row["path"], row["file_sha256"]
                )
            )
            execution_commands = list(execution_payload["commands"])
            execution_commands.append(
                {
                    "argv": [
                        str(Path(sys.executable).resolve()),
                        "-m",
                        "attackweaver.cli",
                        "merge-observation-domains",
                        "--domain",
                        str(template_path.resolve()),
                        "--output",
                        str(runtime_domain_path.resolve()),
                    ],
                    "command_id": owner_command_id,
                    "command_source_roles": ["command-source:python"],
                    "input_roles": ["input:ground-truth"],
                    "output_roles": ["output:runtime-domain"],
                    "returncode": 0,
                    "stderr_role": "runtime-domain:stderr",
                    "stdout_role": "runtime-domain:stdout",
                }
            )
            execution = ExecutionRecordArtifact(
                run_id=execution_payload["run_id"],
                seed=execution_payload["seed"],
                spec_sha256=execution_payload["spec_sha256"],
                output_kind=execution_payload["output_kind"],
                request_sha256=execution_payload["request_sha256"],
                cwd=execution_payload["cwd"],
                environment_sha256=execution_payload["environment_sha256"],
                sources=tuple(execution_sources),
                commands=tuple(execution_commands),
            )
            _write_canonical_json(execution_path, execution.to_dict())
            manifest["domain"] = {
                "asset_name": "observation_domain",
                "domain_sha256": case.evidence["evaluation_domain"]["domain_sha256"],
                "file_sha256": runtime_domain_sha256,
                "output_id": runtime_output_id,
                "path": runtime_domain_path.relative_to(source_root).as_posix(),
                "template_file_sha256": template_sha256,
            }
            manifest["execution_record"]["file_sha256"] = _sha(execution_path)
            manifest["manifest_sha256"] = canonical_json_sha256(
                {
                    name: value
                    for name, value in manifest.items()
                    if name != "manifest_sha256"
                }
            )
            _write_canonical_json(case.manifest_path, manifest)
            evidence = dict(produce_raw_evidence_from_manifest(case.manifest_path))
            _write_canonical_json(case.evidence_path, evidence)
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout=json.dumps(
                {
                    "evidence_path": case.evidence_path.relative_to(tmp_path).as_posix(),
                    "evidence_sha256": _sha(case.evidence_path),
                }
            ),
            stderr="",
        )

    monkeypatch.setattr(
        "attackweaver.paper_cell_evaluator.subprocess.run", fake_executor
    )
    result = evaluate_one(
        spec,
        routing_path=routing_path,
        assets_path=assets_path,
        repository_root=tmp_path,
        extension_mode=True,
    )
    assert set(result["metrics"]) == set(spec.point.metrics)
    measurement_path = Path(str(result["artifact_path"]))
    assert dict(
        verify_paper_cell_measurement(
            spec, measurement_path, str(result["artifact_sha256"])
        )
    ) == result["metrics"]


@pytest.mark.parametrize("attack", ("tamper", "missing"))
def test_measurement_rejects_tampered_or_missing_environment_snapshot(
    tmp_path: Path, attack: str
) -> None:
    spec, routing, assets, _ = _fixture(tmp_path)
    result = evaluate_one(
        spec,
        routing_path=routing,
        assets_path=assets,
        repository_root=tmp_path,
        extension_mode=True,
    )
    measurement_path = Path(str(result["artifact_path"]))
    measurement = json.loads(measurement_path.read_text(encoding="utf-8"))
    snapshot_path = Path(measurement["environment_snapshot"]["file"]["path"])
    if attack == "tamper":
        snapshot_path.write_bytes(snapshot_path.read_bytes() + b" ")
    else:
        snapshot_path.unlink()
    with pytest.raises(ValueError, match="environment snapshot|snapshot"):
        verify_paper_cell_measurement(
            spec,
            measurement_path,
            str(result["artifact_sha256"]),
        )


def test_producer_provenance_rejects_removed_environment_snapshot_source(
    tmp_path: Path,
) -> None:
    spec, routing, assets, _ = _fixture(tmp_path)
    result = evaluate_one(
        spec,
        routing_path=routing,
        assets_path=assets,
        repository_root=tmp_path,
        extension_mode=True,
    )
    measurement = json.loads(
        Path(str(result["artifact_path"])).read_text(encoding="utf-8")
    )
    evidence_path = tmp_path / measurement["evidence_path"]
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence["producer_provenance"]["sources"] = [
        row
        for row in evidence["producer_provenance"]["sources"]
        if row["role"] != "environment_snapshot"
    ]
    snapshot = measurement["environment_snapshot"]
    with pytest.raises(ValueError, match="producer provenance"):
        derive_paper_cell_metrics(
            spec,
            evidence,
            request_sha256=measurement["request_sha256"],
            available_asset_sha256=measurement["input_asset_sha256"],
            environment_snapshot_path=snapshot["file"]["path"],
            environment_snapshot_file_sha256=snapshot["file"]["sha256"],
        )


def test_adapter_rejects_command_tampering_with_the_persisted_request(
    tmp_path: Path,
) -> None:
    spec, routing, assets, _ = _fixture(tmp_path)
    route = json.loads(routing.read_text(encoding="utf-8"))
    worker = tmp_path / "request_tamper_worker.py"
    worker.write_text(
        "import hashlib,json,pathlib,sys\n"
        "req=json.load(sys.stdin);spec=req['specification']\n"
        "root=pathlib.Path(req['workspace_root'])\n"
        "request=root/'requests'/(spec['point']['run_id']+'.json')\n"
        "request.write_text('{}')\n"
        "out=root/'evidence'/(spec['point']['run_id']+'.json');out.parent.mkdir(exist_ok=True)\n"
        "request_sha=hashlib.sha256(json.dumps(req,sort_keys=True,separators=(',',':')).encode()).hexdigest()\n"
        "graph_observations=([{'example_id':'tp-'+str(i),'label':True,'predicted':True} for i in range(9)]"
        "+[{'example_id':'tn-'+str(i),'label':False,'predicted':False} for i in range(7)]"
        "+[{'example_id':'fp-'+str(i),'label':False,'predicted':True} for i in range(1)]"
        "+[{'example_id':'fn-'+str(i),'label':True,'predicted':False} for i in range(3)])\n"
        "observations={'graph_observations':graph_observations,"
        "'node_observations':None,'edge_observations':None,'community_pairs':None,"
        "'stage_seconds':{},'stage_resources':{},'llm_calls':None}\n"
        "out.write_text(json.dumps({'format_version':'attackweaver.paper-cell-evidence.v2',"
        "'request_sha256':request_sha,'run_id':spec['point']['run_id'],"
        "'seed':spec['point']['seed'],'spec_sha256':spec['spec_sha256'],"
        "'observations':observations},sort_keys=True))\n"
        "json.dump({'evidence_path':str(out.relative_to(root)),"
        "'evidence_sha256':hashlib.sha256(out.read_bytes()).hexdigest()},sys.stdout)\n",
        encoding="utf-8",
    )
    route["routes"][0]["command"] = [sys.executable, worker.name]
    _write_json(routing, route)

    with pytest.raises(ValueError, match="modified its persisted request"):
        evaluate_one(
            spec,
            routing_path=routing,
            assets_path=assets,
            repository_root=tmp_path,
            extension_mode=True,
        )


def test_adapter_is_a_real_subprocess_evaluator_entry_point(tmp_path: Path) -> None:
    spec, routing, assets, _ = _fixture(tmp_path)
    entry = ROOT / "scripts" / "evaluate_paper_cell.py"
    evaluator = SubprocessPaperSuiteEvaluator(
        (
            sys.executable,
            str(entry),
            "--routing",
            str(routing),
            "--assets",
            str(assets),
            "--repository-root",
            str(tmp_path),
            "--extension-mode",
        ),
        timeout_seconds=20,
    )
    result = evaluator(spec)
    assert set(result.metrics) == set(spec.point.metrics)
    assert result.artifact_sha256 == _sha(
        tmp_path / "measurements" / f"{spec.point.run_id}.json"
    )
    assert (
        result.artifact_path
        == (tmp_path / "measurements" / f"{spec.point.run_id}.json").resolve()
    )
    assert len(evaluator.identity_sha256) == 64


def test_adapter_rejects_asset_tampering_before_command(tmp_path: Path) -> None:
    spec, routing, assets, asset = _fixture(tmp_path)
    asset.write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="bound file SHA-256 mismatch"):
        evaluate_one(
            spec,
            routing_path=routing,
            assets_path=assets,
            repository_root=tmp_path,
            extension_mode=True,
        )


def test_adapter_never_overwrites_a_different_durable_measurement(
    tmp_path: Path,
) -> None:
    spec, routing, assets, _ = _fixture(tmp_path)
    output = tmp_path / "measurements" / f"{spec.point.run_id}.json"
    output.parent.mkdir()
    output.write_text('{"older":"measurement"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="already contains different bytes"):
        evaluate_one(
            spec,
            routing_path=routing,
            assets_path=assets,
            repository_root=tmp_path,
            extension_mode=True,
        )
    assert output.read_text(encoding="utf-8") == '{"older":"measurement"}\n'


def test_adapter_rejects_command_supplied_metrics_and_bad_evidence_hash(
    tmp_path: Path,
) -> None:
    spec, routing, assets, _ = _fixture(tmp_path)
    route = json.loads(routing.read_text(encoding="utf-8"))
    worker = tmp_path / "bad_worker.py"
    worker.write_text(
        "import json,pathlib,sys\n"
        "json.load(sys.stdin)\n"
        "out=pathlib.Path('bad.json');out.write_text('evidence')\n"
        "json.dump({'metrics':{'wrong':1.0},'artifact_path':'bad.json',"
        "'artifact_sha256':'0'*64},sys.stdout)\n",
        encoding="utf-8",
    )
    route["routes"][0]["command"] = [sys.executable, worker.name]
    _write_json(routing, route)
    with pytest.raises(ValueError, match="invalid cell result keys"):
        evaluate_one(
            spec,
            routing_path=routing,
            assets_path=assets,
            repository_root=tmp_path,
            extension_mode=True,
        )


def test_adapter_rejects_a_hashed_but_unbound_placeholder_artifact(
    tmp_path: Path,
) -> None:
    spec, routing, assets, _ = _fixture(tmp_path)
    route = json.loads(routing.read_text(encoding="utf-8"))
    worker = tmp_path / "placeholder_worker.py"
    worker.write_text(
        "import hashlib,json,pathlib,sys\n"
        "req=json.load(sys.stdin)\n"
        "root=pathlib.Path(req['workspace_root'])\n"
        "out=root/'placeholder.json';out.write_text(json.dumps({'measured':True}))\n"
        "json.dump({'evidence_path':'placeholder.json',"
        "'evidence_sha256':hashlib.sha256(out.read_bytes()).hexdigest()},sys.stdout)\n",
        encoding="utf-8",
    )
    route["routes"][0]["command"] = [sys.executable, worker.name]
    _write_json(routing, route)

    with pytest.raises(ValueError, match="cell evidence"):
        evaluate_one(
            spec,
            routing_path=routing,
            assets_path=assets,
            repository_root=tmp_path,
            extension_mode=True,
        )
    (tmp_path / "requests" / f"{spec.point.run_id}.json").unlink()

    worker.write_text(
        "import json,pathlib,sys\n"
        "req=json.load(sys.stdin)\n"
        "root=pathlib.Path(req['workspace_root'])\n"
        "out=root/'bad.json';out.write_text('evidence')\n"
        "json.dump({'evidence_path':'bad.json','evidence_sha256':'0'*64},sys.stdout)\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bound file SHA-256 mismatch"):
        evaluate_one(
            spec,
            routing_path=routing,
            assets_path=assets,
            repository_root=tmp_path,
            extension_mode=True,
        )


def test_asset_root_separates_workspace_assets_from_repository_commands(
    tmp_path: Path,
) -> None:
    repository_root = tmp_path / "repository"
    asset_root = tmp_path / "workspace"
    repository_root.mkdir()
    asset_root.mkdir()
    plan = build_paper_suite_plan(ROOT)
    spec = build_paper_suite_ledger(
        plan, evaluator_id="adapter", evaluator_sha256="a" * 64
    ).specifications[0]

    prepared = build_producer_case(
        asset_root / "producer-source",
        output_kind="paper_cell",
        run_id=spec.point.run_id,
        seed=spec.point.seed,
        spec_sha256=spec.spec_sha256,
        unit_id=spec.point.unit_id,
        request_sha256="0" * 64,
        ground_truth_asset_name="matcher",
        required_stages=(),
    )
    asset = prepared.asset_paths["matcher"]
    domain_path = prepared.asset_paths["observation_domain"]
    worker = repository_root / "worker.py"
    worker.write_text(
        "import hashlib,json,pathlib,sys\n"
        f"sys.path.insert(0,{str(ROOT)!r})\n"
        f"sys.path.insert(0,{str(ROOT / 'tests')!r})\n"
        "from evidence_fixture import build_producer_case\n"
        "req=json.load(sys.stdin)\n"
        "root=pathlib.Path(req['workspace_root'])\n"
        "spec=req['specification']\n"
        "request_sha=hashlib.sha256(json.dumps(req,sort_keys=True,separators=(',',':')).encode()).hexdigest()\n"
        "case=build_producer_case(root/'producer-source',output_kind='paper_cell',run_id=spec['point']['run_id'],seed=spec['point']['seed'],spec_sha256=spec['spec_sha256'],unit_id=spec['point']['unit_id'],request_sha256=request_sha,ground_truth_asset_name='matcher',required_stages=())\n"
        "out=case.evidence_path\n"
        "json.dump({'evidence_path':str(out.relative_to(root)),"
        "'evidence_sha256':hashlib.sha256(out.read_bytes()).hexdigest()},sys.stdout)\n",
        encoding="utf-8",
    )
    assets = tmp_path / "assets.json"
    _write_json(
        assets,
        {
            "schema_version": "attackweaver.paper-cell-assets.v1",
            "plan_sha256": plan.plan_sha256,
            "assets": {
                "matcher": {
                    "path": str(asset.relative_to(asset_root)),
                    "sha256": _sha(asset),
                },
                "observation_domain": {
                    "path": str(domain_path.relative_to(asset_root)),
                    "sha256": _sha(domain_path),
                },
            },
        },
    )
    routing = tmp_path / "routing.json"
    _write_json(
        routing,
        {
            "schema_version": "attackweaver.paper-cell-routing.v1",
            "plan_sha256": plan.plan_sha256,
            "routes": [
                {
                    "route_id": "workspace-cell",
                    "match": {"rq": spec.point.rq},
                    "command": [sys.executable, "worker.py"],
                    "asset_names": ["matcher", "observation_domain"],
                    "timeout_seconds": 10,
                }
            ],
        },
    )
    result = evaluate_one(
        spec,
        routing_path=routing,
        assets_path=assets,
        repository_root=repository_root,
        asset_root=asset_root,
        extension_mode=True,
    )
    assert set(result["metrics"]) == set(spec.point.metrics)
    assert (asset_root / "measurements" / f"{spec.point.run_id}.json").is_file()
    assert not (repository_root / "measurements").exists()


def test_asset_root_rejects_parent_and_symlink_escape(tmp_path: Path) -> None:
    spec, routing, assets, _ = _fixture(tmp_path)
    payload = json.loads(assets.read_text(encoding="utf-8"))
    payload["assets"]["measurement_input"]["path"] = "../outside.json"
    _write_json(assets, payload)
    with pytest.raises(ValueError, match="traversal-free"):
        evaluate_one(
            spec,
            routing_path=routing,
            assets_path=assets,
            repository_root=tmp_path,
            asset_root=tmp_path,
            extension_mode=True,
        )

    outside = tmp_path / "outside" / "asset.json"
    outside.parent.mkdir()
    outside.write_text("outside", encoding="utf-8")
    asset_root = tmp_path / "workspace"
    asset_root.mkdir()
    link = asset_root / "linked.json"
    link.symlink_to(outside)
    payload["assets"]["measurement_input"] = {
        "path": "linked.json",
        "sha256": _sha(outside),
    }
    _write_json(assets, payload)
    with pytest.raises(ValueError, match="escapes its configured root"):
        evaluate_one(
            spec,
            routing_path=routing,
            assets_path=assets,
            repository_root=tmp_path,
            asset_root=asset_root,
            extension_mode=True,
        )


def test_adapter_help_exposes_asset_root_default(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "--asset-root ASSET_ROOT" in help_text
    assert "defaults to repository root" in help_text


def test_adapter_modules_are_python_39_compatible() -> None:
    for relative in (
        "attackweaver/paper_cell_evidence.py",
        "attackweaver/paper_cell_evaluator.py",
        "scripts/evaluate_paper_cell.py",
    ):
        ast.parse(
            (ROOT / relative).read_text(encoding="utf-8"),
            filename=relative,
            feature_version=(3, 9),
        )
