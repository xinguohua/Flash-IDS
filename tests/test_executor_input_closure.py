from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from attackweaver.paper_point_executor import (
    _BOUND_FILE_CACHE_LIMIT,
    _input_file_snapshot,
    _read_bound_file,
    _verified_adapter_artifact_paths,
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def test_large_request_asset_is_streamed_and_not_cached(tmp_path, monkeypatch):
    source = tmp_path / "large-volume.jsonl"
    with source.open("wb") as handle:
        handle.truncate(_BOUND_FILE_CACHE_LIMIT + 4096)
    digest = _file_sha256(source)

    def reject_read_bytes(_self):  # pragma: no cover - called only on regression
        raise AssertionError("large request assets must not use Path.read_bytes")

    monkeypatch.setattr(Path, "read_bytes", reject_read_bytes)
    binding = _read_bound_file(
        {
            "bytes": source.stat().st_size,
            "path": str(source.resolve()),
            "sha256": digest,
        },
        "large volume fixture",
    )
    assert binding.cached_content is None
    assert binding.size == _BOUND_FILE_CACHE_LIMIT + 4096
    assert binding.sha256 == digest


def test_adapter_signed_files_form_streamed_execution_input_closure(
    tmp_path, monkeypatch
):
    root = tmp_path / "adapter"
    root.mkdir()
    manifest = root / "training_manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    adapter = root / "adapter_model.safetensors"
    tokenizer = root / "tokenizer.json"
    adapter.write_bytes(b"adapter-weights")
    tokenizer.write_bytes(b"tokenizer-state")
    payload = {
        "artifacts": [
            {
                "bytes": path.stat().st_size,
                "path": path.name,
                "sha256": _file_sha256(path),
            }
            for path in (adapter, tokenizer)
        ]
    }

    def reject_read_bytes(_self):  # pragma: no cover - called only on regression
        raise AssertionError("adapter closure must be streamed")

    monkeypatch.setattr(Path, "read_bytes", reject_read_bytes)
    paths = _verified_adapter_artifact_paths(manifest, payload)
    assert paths == tuple(sorted((adapter.resolve(), tokenizer.resolve()), key=str))
    snapshot = _input_file_snapshot((manifest.resolve(), *paths))
    assert set(snapshot) == {str(manifest.resolve()), *(str(path) for path in paths)}

    with adapter.open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="size mismatch"):
        _verified_adapter_artifact_paths(manifest, payload)
