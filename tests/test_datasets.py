import hashlib
import json

import pytest

from attackweaver.datasets import (
    PublicDatasetSource,
    build_dataset_snapshot_manifest,
    load_public_dataset_registry,
)


def test_release_registry_pins_all_four_evaluation_families() -> None:
    registry = load_public_dataset_registry("configs/public_datasets.json")
    assert {family for source in registry.sources for family in source.families} == {
        "DARPA-E3",
        "DARPA-E5",
        "OpTC",
        "ATLAS",
    }
    assert len(registry.registry_sha256) == 64
    assert all(len(source.commit) == 40 for source in registry.sources)


def test_snapshot_manifest_hashes_every_real_file(tmp_path) -> None:
    (tmp_path / "raw_logs").mkdir()
    (tmp_path / "raw_logs" / "events.jsonl").write_text(
        '{"event":"exec"}\n', encoding="utf-8"
    )
    source = PublicDatasetSource(
        source_id="fixture",
        repository="https://github.com/example/fixture.git",
        commit="a" * 40,
        families=("fixture-family",),
        entrypoints=("raw_logs",),
    )
    manifest = build_dataset_snapshot_manifest(
        source,
        tmp_path,
        registry_sha256="b" * 64,
    )
    assert manifest["file_count"] == 1
    assert manifest["files"][0]["path"] == "raw_logs/events.jsonl"
    assert manifest["files"][0]["sha256"] == hashlib.sha256(
        b'{"event":"exec"}\n'
    ).hexdigest()
    assert len(manifest["snapshot_sha256"]) == 64


def test_registry_rejects_floating_revision(tmp_path) -> None:
    path = tmp_path / "registry.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "attackweaver.public-datasets.v1",
                "sources": {
                    "source": {
                        "repository": "https://github.com/example/source.git",
                        "commit": "main",
                        "families": ["family"],
                        "entrypoints": ["README.md"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="full lowercase Git commit"):
        load_public_dataset_registry(path)
