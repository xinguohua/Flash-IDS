from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
from types import MappingProxyType

import pytest

import attackweaver.paper_suite as plan_module
import attackweaver.paper_suite_runner as runner_module
from attackweaver.environment_snapshot import (
    ENVIRONMENT_SNAPSHOT_ENV_NAMES,
    capture_environment_snapshot,
    environment_snapshot_variables,
)
from attackweaver.paper_cell_evidence import (
    REQUEST_VERSION,
    derive_paper_cell_metrics,
)
from attackweaver.paper_suite import DEFAULT_SEEDS, PaperRunPoint, PaperSuitePlan
from attackweaver.paper_suite_runner import (
    PaperSuiteLedger,
    PaperSuiteRunArtifact,
    PaperSuiteRunSpec,
)
import scripts.aggregate_paper_suite as bundle_module
from evidence_fixture import build_producer_case


ROOT = Path(__file__).resolve().parents[1]


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical_bytes(value) + b"\n")


def _sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_binding(path: Path) -> dict[str, object]:
    return {
        "bytes": path.stat().st_size,
        "path": str(path.resolve()),
        "sha256": _sha_file(path),
    }


def _mini_plan(monkeypatch: pytest.MonkeyPatch) -> PaperSuitePlan:
    counts = {f"RQ{index}": 0 for index in range(1, 8)}
    counts["RQ1"] = len(DEFAULT_SEEDS)
    monkeypatch.setattr(
        plan_module, "PAPER_SUITE_COUNTS", MappingProxyType(counts)
    )
    monkeypatch.setattr(
        plan_module, "PAPER_SUITE_POINT_COUNT", len(DEFAULT_SEEDS)
    )
    monkeypatch.setattr(
        runner_module, "PAPER_SUITE_POINT_COUNT", len(DEFAULT_SEEDS)
    )
    monkeypatch.setattr(
        bundle_module, "PAPER_SUITE_POINT_COUNT", len(DEFAULT_SEEDS)
    )
    return PaperSuitePlan(
        points=tuple(
            PaperRunPoint(
                rq="RQ1",
                table="tab:test",
                unit_id="fixture-unit",
                method="AttackWeaver",
                condition="paper",
                seed=seed,
                metrics=("graph.accuracy", "graph.f1"),
                entrypoint="fixture",
                scenario_id="fixture-scenario",
            )
            for seed in DEFAULT_SEEDS
        ),
        input_sha256={"fixture-input": "a" * 64},
    )


def _measurement(spec: PaperSuiteRunSpec, workspace: Path) -> tuple[Path, dict]:
    source_root = workspace / "producer-sources" / spec.point.run_id
    prepared = build_producer_case(
        source_root,
        output_kind="paper_cell",
        run_id=spec.point.run_id,
        seed=spec.point.seed,
        spec_sha256=spec.spec_sha256,
        unit_id=spec.point.unit_id,
        request_sha256="0" * 64,
        domain_asset_name="fixture-domain",
        ground_truth_asset_name="fixture-input",
        required_stages=(),
    )
    source_input = prepared.asset_paths["fixture-input"]
    domain_path = prepared.asset_paths["fixture-domain"]
    source_input_sha256 = _sha_file(source_input)
    domain_file_sha256 = _sha_file(domain_path)
    worker_path = workspace / "fixture-workers" / spec.point.run_id
    worker_path.parent.mkdir(parents=True, exist_ok=True)
    worker_path.write_bytes(b"#!/bin/sh\nexit 0\n")
    assets_manifest_path = (
        workspace / "request-manifests" / f"{spec.point.run_id}-assets.json"
    )
    _write_json(
        assets_manifest_path,
        {
            "assets": {
                "fixture-domain": _file_binding(domain_path),
                "fixture-input": _file_binding(source_input),
            },
            "plan_sha256": spec.plan_sha256,
            "schema_version": "attackweaver.paper-cell-assets.v1",
        },
    )
    routing_manifest_path = (
        workspace / "request-manifests" / f"{spec.point.run_id}-routing.json"
    )
    _write_json(
        routing_manifest_path,
        {
            "plan_sha256": spec.plan_sha256,
            "routes": [
                {
                    "asset_names": ["fixture-domain", "fixture-input"],
                    "command": [str(worker_path.resolve())],
                    "match": {"unit_id": spec.point.unit_id},
                    "route_id": "fixture-route",
                    "timeout_seconds": 30.0,
                }
            ],
            "schema_version": "attackweaver.paper-cell-routing.v1",
        },
    )
    assets_manifest_sha256 = _sha_file(assets_manifest_path)
    routing_manifest_sha256 = _sha_file(routing_manifest_path)
    asset_hashes = {
        "fixture-domain": domain_file_sha256,
        "fixture-input": source_input_sha256,
    }
    environment_snapshot = capture_environment_snapshot()
    environment_snapshot_path = (
        workspace / "environment-snapshots" / f"{spec.point.run_id}.json"
    )
    _write_json(environment_snapshot_path, environment_snapshot.to_dict())
    environment_snapshot_file_sha256 = _sha_file(environment_snapshot_path)
    snapshot_variables = dict(
        environment_snapshot_variables(
            environment_snapshot_path,
            environment_snapshot,
            environment_snapshot_file_sha256,
        )
    )
    request = {
        "assets": {
            "fixture-input": _file_binding(source_input),
            "fixture-domain": _file_binding(domain_path),
        },
        "assets_manifest": _file_binding(assets_manifest_path),
        "command": [str(worker_path.resolve())],
        "command_files": {"0": _file_binding(worker_path)},
        "cwd": str(workspace.resolve()),
        "environment_sha256": {
            name: hashlib.sha256(value.encode("utf-8")).hexdigest()
            for name, value in snapshot_variables.items()
        },
        "protocol": REQUEST_VERSION,
        "route_id": "fixture-route",
        "routing_manifest": _file_binding(routing_manifest_path),
        "specification": spec.to_dict(),
        "timeout_seconds": 30.0,
        "workspace_root": str(workspace.resolve()),
    }
    request_sha256 = hashlib.sha256(_canonical_bytes(request)).hexdigest()
    request_path = workspace / "requests" / f"{spec.point.run_id}.json"
    _write_json(request_path, request)
    evidence_path = workspace / "evidence" / f"{spec.point.run_id}.json"
    previous_snapshot_environment = {
        name: os.environ.get(name) for name in ENVIRONMENT_SNAPSHOT_ENV_NAMES
    }
    os.environ.update(snapshot_variables)
    try:
        case = build_producer_case(
            source_root,
            output_kind="paper_cell",
            run_id=spec.point.run_id,
            seed=spec.point.seed,
            spec_sha256=spec.spec_sha256,
            unit_id=spec.point.unit_id,
            request_sha256=request_sha256,
            domain_asset_name="fixture-domain",
            ground_truth_asset_name="fixture-input",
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
            spec,
            evidence,
            request_sha256=request_sha256,
            available_asset_sha256=asset_hashes,
            environment_snapshot_path=environment_snapshot_path,
            environment_snapshot_file_sha256=environment_snapshot_file_sha256,
        )
    )
    measurement = {
        "assets_manifest_sha256": assets_manifest_sha256,
        "evidence_path": evidence_path.relative_to(workspace).as_posix(),
        "evidence_sha256": _sha_file(evidence_path),
        "environment_snapshot": {
            "file": _file_binding(environment_snapshot_path),
            "snapshot_sha256": environment_snapshot.snapshot_sha256,
        },
        "format_version": "attackweaver.paper-cell-measurement.v5",
        "input_asset_sha256": asset_hashes,
        "metrics": metrics,
        "request_path": request_path.relative_to(workspace).as_posix(),
        "request_sha256": request_sha256,
        "route_id": "fixture-route",
        "routing_manifest_sha256": routing_manifest_sha256,
        "run_id": spec.point.run_id,
        "spec_sha256": spec.spec_sha256,
    }
    path = workspace / "measurements" / f"{spec.point.run_id}.json"
    _write_json(path, measurement)
    return path, metrics


def _build_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path]:
    plan = _mini_plan(monkeypatch)
    workspace = tmp_path / "source-workspace"
    specs = tuple(
        PaperSuiteRunSpec(
            point=point,
            plan_sha256=plan.plan_sha256,
            input_sha256=plan.input_sha256,
        )
        for point in plan.points
    )
    artifacts = []
    for spec in specs:
        measurement_path, metrics = _measurement(spec, workspace)
        artifacts.append(
            PaperSuiteRunArtifact(
                run_id=spec.point.run_id,
                spec_sha256=spec.spec_sha256,
                metrics=metrics,
                output_artifact_path=str(measurement_path.resolve()),
                output_artifact_sha256=_sha_file(measurement_path),
            )
        )
    ledger = PaperSuiteLedger(
        specifications=specs,
        evaluator_id="fixture-evaluator",
        evaluator_sha256="e" * 64,
        artifacts=tuple(artifacts),
    )
    plan_path = tmp_path / "plan.json"
    ledger_path = tmp_path / "ledger.json"
    records_path = tmp_path / "records.json"
    aggregate_path = tmp_path / "aggregate.json"
    _write_json(plan_path, plan.to_dict())
    ledger.save_atomic(ledger_path)
    _write_json(records_path, list(ledger.long_form_records()))
    bundle_module.aggregate_records(records_path, aggregate_path)
    monkeypatch.setattr(
        bundle_module,
        "load_verified_paper_suite_plan",
        lambda _path, _root: plan,
    )
    output = tmp_path / "bundle"
    bundle_module.export_bundle(
        aggregate_path,
        ledger_path,
        records_path,
        plan_path,
        tmp_path,
        output,
    )
    return output, workspace


def _reseal_artifact(bundle: Path, relative: str) -> None:
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    row = next(item for item in manifest["artifacts"] if item["path"] == relative)
    row["bytes"] = (bundle / relative).stat().st_size
    row["sha256"] = _sha_file(bundle / relative)
    content = dict(manifest)
    content.pop("bundle_sha256")
    manifest["bundle_sha256"] = hashlib.sha256(_canonical_bytes(content)).hexdigest()
    _write_json(manifest_path, manifest)


def _reseal_manifest(bundle: Path, manifest: dict) -> None:
    content = dict(manifest)
    content.pop("bundle_sha256", None)
    manifest["bundle_sha256"] = hashlib.sha256(
        _canonical_bytes(content)
    ).hexdigest()
    _write_json(bundle / "manifest.json", manifest)


def _reseal_index(bundle: Path, index: dict) -> None:
    content = dict(index)
    content.pop("index_sha256", None)
    index["index_sha256"] = hashlib.sha256(_canonical_bytes(content)).hexdigest()
    index_path = bundle / "paper-suite-evidence-index.json"
    _write_json(index_path, index)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["index_sha256"] = index["index_sha256"]
    _write_json(manifest_path, manifest)
    _reseal_artifact(bundle, "paper-suite-evidence-index.json")


def test_exported_bundle_is_self_contained_portable_and_cli_verifiable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle, source_workspace = _build_bundle(tmp_path, monkeypatch)
    bundle_manifest = json.loads(
        (bundle / "manifest.json").read_text(encoding="utf-8")
    )
    dependency_count = sum(
        row["role"] == "dependency" for row in bundle_manifest["artifacts"]
    )
    assert dependency_count > 5
    inspection = bundle_module.inspect_bundle(bundle)
    assert inspection["inspection_scope"] == "internal_consistency_only"
    assert inspection["trusted"] is False
    assert inspection["inspected_runs"] == len(DEFAULT_SEEDS)
    assert inspection["dependency_files"] == dependency_count
    assert "verified_runs" not in inspection
    verification = bundle_module.verify_bundle(
        bundle, expected_bundle_sha256=inspection["bundle_sha256"]
    )
    assert verification["verification_scope"] == "external_sha256_anchor"
    assert verification["verified_runs"] == len(DEFAULT_SEEDS)
    assert verification["dependency_files"] == dependency_count
    assert verification["environment_snapshot_bindings"] == len(DEFAULT_SEEDS)
    assert verification["measurement_files"] == len(DEFAULT_SEEDS)
    assert verification["evidence_files"] == len(DEFAULT_SEEDS)
    assert verification["request_files"] == len(DEFAULT_SEEDS)
    with pytest.raises(ValueError, match="trusted bundle SHA-256"):
        bundle_module.verify_bundle(
            bundle, expected_bundle_sha256="0" * 64
        )
    moved_source = tmp_path / "source-workspace-moved"
    source_workspace.rename(moved_source)
    moved_bundle = tmp_path / "portable-bundle"
    bundle.rename(moved_bundle)
    assert bundle_module.inspect_bundle(moved_bundle)["inspected_runs"] == 5
    assert bundle_module.main(["inspect", "--bundle", str(moved_bundle)]) == 0
    inspection_receipt = json.loads(capsys.readouterr().out)
    assert inspection_receipt["trusted"] is False
    assert bundle_module.main(
        [
            "verify",
            "--bundle",
            str(moved_bundle),
            "--expected-bundle-sha256",
            inspection["bundle_sha256"],
        ]
    ) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["bundle_sha256"] == verification["bundle_sha256"]


@pytest.mark.parametrize("attack", ("tamper", "missing"))
def test_bundle_rejects_tampered_or_missing_environment_snapshot_dependency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attack: str,
) -> None:
    bundle, _ = _build_bundle(tmp_path, monkeypatch)
    index = json.loads(
        (bundle / "paper-suite-evidence-index.json").read_text(encoding="utf-8")
    )
    digest = index["entries"][0]["environment_snapshot_file_sha256"]
    snapshot_dependency = bundle / "dependencies" / "sha256" / digest
    if attack == "tamper":
        snapshot_dependency.write_bytes(snapshot_dependency.read_bytes() + b" ")
    else:
        snapshot_dependency.unlink()
    with pytest.raises(ValueError, match="bundle|snapshot|artifact|file set"):
        bundle_module.inspect_bundle(bundle)


@pytest.mark.parametrize(
    "attack",
    ("extra", "missing", "measurement", "evidence", "request", "dependency"),
)
def test_bundle_rejects_file_set_and_byte_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    attack: str,
) -> None:
    bundle, _ = _build_bundle(tmp_path, monkeypatch)
    index = json.loads(
        (bundle / "paper-suite-evidence-index.json").read_text(encoding="utf-8")
    )
    if attack == "extra":
        (bundle / "unmanifested.txt").write_text("extra", encoding="utf-8")
        pattern = "file set"
    elif attack == "missing":
        (bundle / index["entries"][0]["evidence_path"]).unlink()
        pattern = "file set"
    elif attack == "measurement":
        (bundle / index["entries"][0]["measurement_path"]).write_text(
            '{"forged":true}', encoding="utf-8"
        )
        pattern = "bytes differ"
    elif attack == "evidence":
        (bundle / index["entries"][0]["evidence_path"]).write_text(
            '{"forged":true}', encoding="utf-8"
        )
        pattern = "bytes differ"
    elif attack == "dependency":
        manifest = json.loads(
            (bundle / "manifest.json").read_text(encoding="utf-8")
        )
        dependency = next(
            row for row in manifest["artifacts"] if row["role"] == "dependency"
        )
        (bundle / dependency["path"]).write_bytes(b"forged-dependency")
        pattern = "bytes differ"
    else:
        (bundle / index["entries"][0]["request_path"]).write_text(
            '{"forged":true}', encoding="utf-8"
        )
        pattern = "bytes differ"
    with pytest.raises(ValueError, match=pattern):
        bundle_module.inspect_bundle(bundle)


def test_bundle_rejects_missing_and_unreferenced_dependency_closure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    missing_root = tmp_path / "missing-dependency"
    missing_root.mkdir()
    missing_bundle, _ = _build_bundle(missing_root, monkeypatch)
    missing_manifest = json.loads(
        (missing_bundle / "manifest.json").read_text(encoding="utf-8")
    )
    missing_row = next(
        row
        for row in missing_manifest["artifacts"]
        if row["role"] == "dependency"
    )
    (missing_bundle / missing_row["path"]).unlink()
    missing_manifest["artifacts"].remove(missing_row)
    _reseal_manifest(missing_bundle, missing_manifest)
    with pytest.raises(ValueError, match="dependency is absent"):
        bundle_module.inspect_bundle(missing_bundle)

    extra_root = tmp_path / "extra-dependency"
    extra_root.mkdir()
    extra_bundle, _ = _build_bundle(extra_root, monkeypatch)
    extra_bytes = b"internally-sealed-but-unreferenced\n"
    extra_sha256 = hashlib.sha256(extra_bytes).hexdigest()
    extra_relative = f"dependencies/sha256/{extra_sha256}"
    extra_path = extra_bundle / extra_relative
    extra_path.parent.mkdir(parents=True, exist_ok=True)
    extra_path.write_bytes(extra_bytes)
    extra_manifest = json.loads(
        (extra_bundle / "manifest.json").read_text(encoding="utf-8")
    )
    extra_manifest["artifacts"].append(
        {
            "bytes": len(extra_bytes),
            "path": extra_relative,
            "role": "dependency",
            "sha256": extra_sha256,
        }
    )
    extra_manifest["artifacts"].sort(key=lambda row: row["path"])
    _reseal_manifest(extra_bundle, extra_manifest)
    with pytest.raises(ValueError, match="unreferenced dependency"):
        bundle_module.inspect_bundle(extra_bundle)


def test_bundle_rejects_resealed_portable_index_swap_and_path_escape(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle, _ = _build_bundle(tmp_path, monkeypatch)
    index_path = bundle / "paper-suite-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    first = index["entries"][0]
    second = index["entries"][1]
    first["measurement_path"], second["measurement_path"] = (
        second["measurement_path"],
        first["measurement_path"],
    )
    _reseal_index(bundle, index)
    with pytest.raises(ValueError, match="measurement SHA-256 differs"):
        bundle_module.inspect_bundle(bundle)

    clean_root = tmp_path / "clean"
    clean_root.mkdir()
    clean, _ = _build_bundle(clean_root, monkeypatch)
    escaped = json.loads(
        (clean / "paper-suite-evidence-index.json").read_text(encoding="utf-8")
    )
    escaped["entries"][0]["evidence_path"] = "../outside.json"
    _reseal_index(clean, escaped)
    with pytest.raises(ValueError, match="normalized relative POSIX path"):
        bundle_module.inspect_bundle(clean)


def test_bundle_rejects_symlinks_and_resealed_ledger_run_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle, _ = _build_bundle(tmp_path, monkeypatch)
    target = bundle / "paper-suite-plan.json"
    (bundle / "linked-plan.json").symlink_to(target)
    with pytest.raises(ValueError, match="symbolic links"):
        bundle_module.inspect_bundle(bundle)
    (bundle / "linked-plan.json").unlink()

    ledger_path = bundle / "paper-suite-ledger.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    row = ledger["artifacts"][0]
    row["run_id"] = "forged-run"
    row_content = dict(row)
    row_content.pop("record_sha256")
    row["record_sha256"] = hashlib.sha256(_canonical_bytes(row_content)).hexdigest()
    ledger_content = dict(ledger)
    ledger_content.pop("ledger_sha256")
    ledger["ledger_sha256"] = hashlib.sha256(
        _canonical_bytes(ledger_content)
    ).hexdigest()
    _write_json(ledger_path, ledger)
    manifest_path = bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["source_ledger_sha256"] = ledger["ledger_sha256"]
    _write_json(manifest_path, manifest)
    _reseal_artifact(bundle, "paper-suite-ledger.json")
    with pytest.raises(ValueError, match="run_id mismatch"):
        bundle_module.inspect_bundle(bundle)


def test_fully_resealed_replacement_requires_the_original_external_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trusted_root = tmp_path / "trusted-export"
    replacement_root = tmp_path / "replacement-export"
    trusted_root.mkdir()
    replacement_root.mkdir()
    trusted_bundle, _ = _build_bundle(trusted_root, monkeypatch)
    replacement_bundle, _ = _build_bundle(replacement_root, monkeypatch)

    trusted = bundle_module.inspect_bundle(trusted_bundle)
    replacement = bundle_module.inspect_bundle(replacement_bundle)
    assert trusted["bundle_sha256"] != replacement["bundle_sha256"]
    assert replacement["trusted"] is False

    with pytest.raises(ValueError, match="trusted bundle SHA-256"):
        bundle_module.verify_bundle(
            replacement_bundle,
            expected_bundle_sha256=trusted["bundle_sha256"],
        )
    with pytest.raises(TypeError, match="expected_bundle_sha256"):
        bundle_module.verify_bundle(replacement_bundle)
    with pytest.raises(SystemExit) as missing_anchor:
        bundle_module.main(["verify", "--bundle", str(replacement_bundle)])
    assert missing_anchor.value.code == 2


def test_evidence_bundle_exporter_is_python39_compatible() -> None:
    source = (ROOT / "scripts" / "aggregate_paper_suite.py").read_text(
        encoding="utf-8"
    )
    ast.parse(
        source,
        filename="aggregate_paper_suite.py",
        feature_version=(3, 9),
    )
