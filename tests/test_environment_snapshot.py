from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

import attackweaver.environment_snapshot as snapshot_module
from attackweaver.environment_snapshot import (
    ENVIRONMENT_SNAPSHOT_VERSION,
    EnvironmentSnapshot,
    EnvironmentSnapshotError,
    capture_environment_snapshot,
    compare_environment_snapshots,
    verify_environment_snapshot,
)


ROOT = Path(__file__).resolve().parents[1]


def test_requirements_is_only_a_pyproject_compatibility_entry() -> None:
    lines = [
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines == ["-e .[llm,training,experiments,test]"]


def test_snapshot_is_deterministic_strict_and_hash_sealed() -> None:
    first = capture_environment_snapshot()
    second = capture_environment_snapshot()

    assert first.to_dict() == second.to_dict()
    assert first.format_version == ENVIRONMENT_SNAPSHOT_VERSION
    assert first.python["executable"] == str(Path(sys.executable).resolve())
    assert len(first.python["executable_sha256"]) == 64
    assert tuple(row["name"] for row in first.distributions) == tuple(
        sorted(row["name"] for row in first.distributions)
    )
    assert first.torch["status"] in {"available", "unavailable", "error"}
    assert first.nvidia_smi["status"] in {"available", "unavailable", "error"}

    serialized = json.loads(json.dumps(first.to_dict()))
    restored = EnvironmentSnapshot.from_dict(serialized)
    assert restored.to_dict() == first.to_dict()


def test_capture_collapses_identical_metadata_but_rejects_conflicting_versions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Distribution:
        def __init__(self, name: str, version: str) -> None:
            self.metadata = {"Name": name}
            self.version = version

    monkeypatch.setattr(
        snapshot_module.importlib.metadata,
        "distributions",
        lambda: (
            Distribution("Example_Package", "1.0"),
            Distribution("example-package", "1.0"),
        ),
    )
    assert snapshot_module._installed_distributions() == (
        {"name": "example-package", "version": "1.0"},
    )

    monkeypatch.setattr(
        snapshot_module.importlib.metadata,
        "distributions",
        lambda: (
            Distribution("example-package", "1.0"),
            Distribution("example.package", "2.0"),
        ),
    )
    with pytest.raises(EnvironmentSnapshotError, match="conflicting versions"):
        snapshot_module._installed_distributions()


def test_snapshot_rejects_tampering_unknown_fields_and_duplicate_packages() -> None:
    snapshot = capture_environment_snapshot()
    payload = snapshot.to_dict()
    payload["python"]["version"] = "0.0.0"
    with pytest.raises(EnvironmentSnapshotError, match="snapshot SHA-256 mismatch"):
        EnvironmentSnapshot.from_dict(payload)

    payload = snapshot.to_dict()
    payload["unexpected"] = True
    with pytest.raises(EnvironmentSnapshotError, match="invalid environment snapshot keys"):
        EnvironmentSnapshot.from_dict(payload)

    with pytest.raises(EnvironmentSnapshotError, match="unique and sorted"):
        replace(
            snapshot,
            distributions=snapshot.distributions + (snapshot.distributions[-1],),
        )


def test_verifier_reports_actual_package_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = capture_environment_snapshot()
    rows = list(expected.distributions)
    rows.append({"name": "test-only-injected-package", "version": "1"})
    rows.sort(key=lambda item: item["name"])
    measured = replace(
        expected,
        distributions=tuple(rows),
    )
    assert any(
        row["name"] == "test-only-injected-package"
        for row in measured.distributions
    )
    differences = compare_environment_snapshots(expected, measured)
    assert differences["added_distributions"] == (
        "test-only-injected-package",
    )
    monkeypatch.setattr(
        snapshot_module, "capture_environment_snapshot", lambda: measured
    )
    with pytest.raises(EnvironmentSnapshotError, match="environment changed"):
        verify_environment_snapshot(expected)


def test_nvidia_smi_probe_records_query_failure_without_inventing_gpu_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = tmp_path / "nvidia-smi"
    binary.write_bytes(b"fake nvidia-smi")
    monkeypatch.setattr(snapshot_module.shutil, "which", lambda _: str(binary))

    class Result:
        returncode = 9
        stdout = ""
        stderr = "driver unavailable"

    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return Result()

    monkeypatch.setattr(snapshot_module.subprocess, "run", fake_run)
    snapshot = capture_environment_snapshot()
    record = snapshot.nvidia_smi
    assert record["status"] == "error"
    assert record["error_type"] == "NvidiaSmiQueryError"
    assert record["returncode"] == 9
    assert record["gpus"] == ()
    assert len(record["executable_sha256"]) == 64
    assert calls[0][1]["shell"] is False


def test_module_is_python_39_compatible() -> None:
    import ast

    source = (ROOT / "attackweaver/environment_snapshot.py").read_text(
        encoding="utf-8"
    )
    ast.parse(source, filename="environment_snapshot.py", feature_version=(3, 9))
