"""Pinned public-dataset acquisition and byte-level snapshot manifests."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Dict, Mapping, Sequence, Tuple, Union


PathLike = Union[str, Path]
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class PublicDatasetSource:
    source_id: str
    repository: str
    commit: str
    families: Tuple[str, ...]
    entrypoints: Tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.source_id, str) or not _SOURCE_ID.fullmatch(
            self.source_id
        ):
            raise ValueError("source_id must use lowercase letters, digits, and hyphens")
        if (
            not isinstance(self.repository, str)
            or not self.repository.startswith("https://github.com/")
            or not self.repository.endswith(".git")
        ):
            raise ValueError("repository must be an HTTPS GitHub clone URL")
        if not isinstance(self.commit, str) or not _COMMIT.fullmatch(self.commit):
            raise ValueError("commit must be a full lowercase Git commit digest")
        families = tuple(self.families)
        entrypoints = tuple(self.entrypoints)
        if not families or any(
            not isinstance(value, str) or not value for value in families
        ):
            raise ValueError("families must contain non-empty names")
        if len(families) != len(set(families)):
            raise ValueError("families must be unique")
        if not entrypoints or any(
            not isinstance(value, str)
            or not value
            or Path(value).is_absolute()
            or ".." in Path(value).parts
            for value in entrypoints
        ):
            raise ValueError("entrypoints must be safe relative paths")
        object.__setattr__(self, "families", families)
        object.__setattr__(self, "entrypoints", entrypoints)

    def to_dict(self) -> Dict[str, object]:
        return {
            "source_id": self.source_id,
            "repository": self.repository,
            "commit": self.commit,
            "families": list(self.families),
            "entrypoints": list(self.entrypoints),
        }


@dataclass(frozen=True)
class PublicDatasetRegistry:
    sources: Tuple[PublicDatasetSource, ...]

    SCHEMA_VERSION = "attackweaver.public-datasets.v1"

    def __post_init__(self) -> None:
        sources = tuple(self.sources)
        if not sources:
            raise ValueError("dataset registry must contain at least one source")
        ids = tuple(source.source_id for source in sources)
        if len(ids) != len(set(ids)):
            raise ValueError("dataset source IDs must be unique")
        families = tuple(family for source in sources for family in source.families)
        if len(families) != len(set(families)):
            raise ValueError("dataset families must map to exactly one source")
        object.__setattr__(self, "sources", tuple(sorted(sources, key=lambda x: x.source_id)))

    @property
    def registry_sha256(self) -> str:
        return hashlib.sha256(_canonical_json(self.to_dict())).hexdigest()

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "sources": {
                source.source_id: {
                    "repository": source.repository,
                    "commit": source.commit,
                    "families": list(source.families),
                    "entrypoints": list(source.entrypoints),
                }
                for source in self.sources
            },
        }

    def source(self, source_id: str) -> PublicDatasetSource:
        matches = [source for source in self.sources if source.source_id == source_id]
        if len(matches) != 1:
            raise ValueError(f"dataset registry has no source {source_id!r}")
        return matches[0]


def load_public_dataset_registry(path: PathLike) -> PublicDatasetRegistry:
    source_path = Path(path)
    try:
        payload = json.loads(source_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid public-dataset registry JSON: {exc}") from exc
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema_version",
        "sources",
    }:
        raise ValueError("public-dataset registry has an invalid top-level schema")
    if payload["schema_version"] != PublicDatasetRegistry.SCHEMA_VERSION:
        raise ValueError("unsupported public-dataset registry schema")
    raw_sources = payload["sources"]
    if not isinstance(raw_sources, Mapping):
        raise ValueError("registry sources must be a JSON object")
    decoded = []
    for source_id, value in raw_sources.items():
        if not isinstance(value, Mapping) or set(value) != {
            "repository",
            "commit",
            "families",
            "entrypoints",
        }:
            raise ValueError(f"dataset source {source_id!r} has an invalid schema")
        decoded.append(
            PublicDatasetSource(
                source_id=source_id,
                repository=value["repository"],
                commit=value["commit"],
                families=tuple(value["families"]),
                entrypoints=tuple(value["entrypoints"]),
            )
        )
    return PublicDatasetRegistry(tuple(decoded))


def build_dataset_snapshot_manifest(
    source: PublicDatasetSource,
    checkout: PathLike,
    *,
    registry_sha256: str,
) -> Dict[str, object]:
    root = Path(checkout).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("dataset checkout must be a directory")
    if not _SHA256.fullmatch(registry_sha256):
        raise ValueError("registry_sha256 must be a lowercase SHA-256 digest")
    for entrypoint in source.entrypoints:
        if not (root / entrypoint).exists():
            raise ValueError(f"dataset entrypoint is absent: {entrypoint}")
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or ".git" in path.relative_to(root).parts:
            continue
        relative = path.relative_to(root).as_posix()
        files.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    if not files:
        raise ValueError("dataset checkout contains no files")
    unsigned = {
        "schema_version": "attackweaver.dataset-snapshot.v1",
        "source": source.to_dict(),
        "registry_sha256": registry_sha256,
        "file_count": len(files),
        "total_bytes": sum(item["bytes"] for item in files),
        "files": files,
    }
    payload = dict(unsigned)
    payload["snapshot_sha256"] = hashlib.sha256(_canonical_json(unsigned)).hexdigest()
    return payload


def _run_git(arguments: Sequence[str]) -> str:
    completed = subprocess.run(
        ["git"] + list(arguments),
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"git dataset acquisition failed: {detail}")
    return completed.stdout.strip()


def fetch_public_dataset_source(
    registry: PublicDatasetRegistry,
    source_id: str,
    output_root: PathLike,
) -> Tuple[Path, Path, Mapping[str, object]]:
    """Fetch one pinned source and emit its byte-level snapshot manifest."""

    source = registry.source(source_id)
    root = Path(output_root).expanduser().resolve()
    checkout = root / "sources" / source.source_id
    manifest_path = root / "manifests" / f"{source.source_id}.json"
    root.mkdir(parents=True, exist_ok=True)
    if checkout.exists() and any(checkout.iterdir()):
        if not (checkout / ".git").is_dir():
            raise ValueError("existing dataset destination is not a Git checkout")
    else:
        checkout.mkdir(parents=True, exist_ok=True)
        _run_git(["-C", str(checkout), "init"])
        _run_git(
            ["-C", str(checkout), "remote", "add", "origin", source.repository]
        )
        _run_git(
            [
                "-C",
                str(checkout),
                "fetch",
                "--depth",
                "1",
                "origin",
                source.commit,
            ]
        )
        _run_git(["-C", str(checkout), "checkout", "--detach", "FETCH_HEAD"])
    actual_commit = _run_git(["-C", str(checkout), "rev-parse", "HEAD"])
    if actual_commit != source.commit:
        raise ValueError("dataset checkout commit differs from the pinned registry")
    manifest = build_dataset_snapshot_manifest(
        source,
        checkout,
        registry_sha256=registry.registry_sha256,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return checkout, manifest_path, manifest


__all__ = [
    "PublicDatasetRegistry",
    "PublicDatasetSource",
    "build_dataset_snapshot_manifest",
    "fetch_public_dataset_source",
    "load_public_dataset_registry",
]
