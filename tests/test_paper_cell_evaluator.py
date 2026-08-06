from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys

import pytest

from attackweaver.paper_cell_evaluator import evaluate_one
from attackweaver.paper_cell_evaluator import build_parser
from attackweaver.paper_suite import build_paper_suite_plan
from attackweaver.paper_suite_runner import (
    SubprocessPaperSuiteEvaluator,
    build_paper_suite_ledger,
)


ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _fixture(tmp_path: Path):
    plan = build_paper_suite_plan(ROOT)
    ledger = build_paper_suite_ledger(
        plan, evaluator_id="adapter", evaluator_sha256="a" * 64
    )
    spec = ledger.specifications[0]

    asset = tmp_path / "inputs" / "measured-input.json"
    _write_json(asset, {"source": "instrumented-test"})
    worker = tmp_path / "measured_worker.py"
    worker.write_text(
        "import hashlib,json,pathlib,sys\n"
        "req=json.load(sys.stdin)\n"
        "spec=req['specification']\n"
        "assert pathlib.Path(req['assets']['measurement_input']['path']).is_file()\n"
        "out=pathlib.Path('outputs')/(spec['point']['run_id']+'.json')\n"
        "out.parent.mkdir(exist_ok=True)\n"
        "out.write_text(json.dumps({'run_id':spec['point']['run_id']}))\n"
        "digest=hashlib.sha256(out.read_bytes()).hexdigest()\n"
        "metrics={name:float(spec['point']['seed']) for name in spec['point']['metrics']}\n"
        "json.dump({'metrics':metrics,'artifact_path':str(out),"
        "'artifact_sha256':digest},sys.stdout)\n",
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
                }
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
                    "asset_names": ["measurement_input"],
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
    )
    assert set(result["metrics"]) == set(spec.point.metrics)
    output = tmp_path / "outputs" / f"{spec.point.run_id}.json"
    assert result["artifact_sha256"] == _sha(output)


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
        ),
        timeout_seconds=20,
    )
    result = evaluator(spec)
    assert set(result.metrics) == set(spec.point.metrics)
    assert result.artifact_sha256 == _sha(
        tmp_path / "outputs" / f"{spec.point.run_id}.json"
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
        )


def test_adapter_rejects_wrong_metrics_and_artifact_hash(tmp_path: Path) -> None:
    spec, routing, assets, _ = _fixture(tmp_path)
    route = json.loads(routing.read_text(encoding="utf-8"))
    worker = tmp_path / "bad_worker.py"
    worker.write_text(
        "import json,pathlib,sys\n"
        "json.load(sys.stdin)\n"
        "out=pathlib.Path('bad.json');out.write_text('measured')\n"
        "json.dump({'metrics':{'wrong':1.0},'artifact_path':'bad.json',"
        "'artifact_sha256':'0'*64},sys.stdout)\n",
        encoding="utf-8",
    )
    route["routes"][0]["command"] = [sys.executable, worker.name]
    _write_json(routing, route)
    with pytest.raises(ValueError, match="metrics differ"):
        evaluate_one(
            spec,
            routing_path=routing,
            assets_path=assets,
            repository_root=tmp_path,
        )

    worker.write_text(
        "import json,pathlib,sys\n"
        "req=json.load(sys.stdin)\n"
        "out=pathlib.Path('bad.json');out.write_text('measured')\n"
        "metrics={name:1.0 for name in req['specification']['point']['metrics']}\n"
        "json.dump({'metrics':metrics,'artifact_path':'bad.json',"
        "'artifact_sha256':'0'*64},sys.stdout)\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="bound file SHA-256 mismatch"):
        evaluate_one(
            spec,
            routing_path=routing,
            assets_path=assets,
            repository_root=tmp_path,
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

    asset = asset_root / "models" / "matcher.pt"
    asset.parent.mkdir()
    asset.write_bytes(b"measured-checkpoint")
    worker = repository_root / "worker.py"
    worker.write_text(
        "import hashlib,json,pathlib,sys\n"
        "req=json.load(sys.stdin)\n"
        "bound=pathlib.Path(req['assets']['matcher']['path'])\n"
        "out=bound.parents[1]/'records'/('cell-'+req['specification']['point']['run_id']+'.json')\n"
        "out.parent.mkdir(exist_ok=True)\n"
        "out.write_text(json.dumps({'checkpoint':str(bound)}))\n"
        "metrics={name:1.0 for name in req['specification']['point']['metrics']}\n"
        "json.dump({'metrics':metrics,'artifact_path':str(out.relative_to(bound.parents[1])),"
        "'artifact_sha256':hashlib.sha256(out.read_bytes()).hexdigest()},sys.stdout)\n",
        encoding="utf-8",
    )
    assets = tmp_path / "assets.json"
    _write_json(
        assets,
        {
            "schema_version": "attackweaver.paper-cell-assets.v1",
            "plan_sha256": plan.plan_sha256,
            "assets": {"matcher": {"path": "models/matcher.pt", "sha256": _sha(asset)}},
        },
    )
    routing = tmp_path / "routing.json"
    _write_json(
        routing,
        {
            "schema_version": "attackweaver.paper-cell-routing.v1",
            "plan_sha256": plan.plan_sha256,
            "routes": [{
                "route_id": "workspace-cell",
                "match": {"rq": spec.point.rq},
                "command": [sys.executable, "worker.py"],
                "asset_names": ["matcher"],
                "timeout_seconds": 10,
            }],
        },
    )
    result = evaluate_one(
        spec,
        routing_path=routing,
        assets_path=assets,
        repository_root=repository_root,
        asset_root=asset_root,
    )
    assert set(result["metrics"]) == set(spec.point.metrics)
    assert (asset_root / "records" / f"cell-{spec.point.run_id}.json").is_file()
    assert not (repository_root / "records").exists()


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
        "attackweaver/paper_cell_evaluator.py",
        "scripts/evaluate_paper_cell.py",
    ):
        ast.parse(
            (ROOT / relative).read_text(encoding="utf-8"),
            filename=relative,
            feature_version=(3, 9),
        )
