"""Verification boundary for the complete 26-scenario query-review bundle."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple, Union

from .query import QueryGraphArtifact, canonical_json_sha256
from .scenario_registry import ScenarioRegistry


PathLike = Union[str, Path]
_BUNDLE_VERSION = "attackweaver-query-review-bundle-v1"
_VERIFICATION_VERSION = "attackweaver-query-review-bundle-verification-v1"
_REGISTRY_PATH = "configs/paper_scenarios.json"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class QueryBundleError(RuntimeError):
    """Raised when a bundle is incomplete, non-canonical, or hash-inconsistent."""


def _strict_json_loads(text: str, artifact_name: str) -> object:
    def reject_duplicates(items: Sequence[Tuple[str, object]]) -> Dict[str, object]:
        result: Dict[str, object] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        return json.loads(
            text,
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON number {value}")
            ),
        )
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid {artifact_name}: {error}") from error


def _exact_keys(
    payload: Mapping[str, Any], expected: Iterable[str], artifact_name: str
) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{artifact_name} must be a JSON object")
    required = set(expected)
    actual = set(payload)
    if actual != required:
        raise ValueError(
            f"invalid {artifact_name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field_name} must be trimmed non-empty text")
    return value


def _sha256(value: object, field_name: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{field_name} must be a lowercase hexadecimal SHA-256")
    return value


def _relative_path(value: object, field_name: str) -> str:
    text = _text(value, field_name)
    path = Path(text)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise ValueError(f"{field_name} must be a normalized repository-relative path")
    return text


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise QueryBundleError(f"cannot hash bundle artifact {path}: {error}") from error


def _read_utf8(path: Path, artifact_name: str) -> Tuple[bytes, str]:
    try:
        raw = path.read_bytes()
        return raw, raw.decode("utf-8")
    except OSError as error:
        raise QueryBundleError(f"cannot read {artifact_name} {path}: {error}") from error
    except UnicodeDecodeError as error:
        raise QueryBundleError(f"{artifact_name} must be UTF-8") from error


@dataclass(frozen=True)
class QueryBundleEntry:
    scenario_id: str
    query_artifact_path: str
    query_artifact_file_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "scenario_id", _text(self.scenario_id, "scenario_id"))
        object.__setattr__(
            self,
            "query_artifact_path",
            _relative_path(self.query_artifact_path, "query_artifact_path"),
        )
        object.__setattr__(
            self,
            "query_artifact_file_sha256",
            _sha256(
                self.query_artifact_file_sha256,
                "query_artifact_file_sha256",
            ),
        )

    def to_dict(self) -> Dict[str, str]:
        return {
            "query_artifact_file_sha256": self.query_artifact_file_sha256,
            "query_artifact_path": self.query_artifact_path,
            "scenario_id": self.scenario_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "QueryBundleEntry":
        _exact_keys(
            payload,
            (
                "query_artifact_file_sha256",
                "query_artifact_path",
                "scenario_id",
            ),
            "query bundle entry",
        )
        return cls(
            scenario_id=payload["scenario_id"],
            query_artifact_path=payload["query_artifact_path"],
            query_artifact_file_sha256=payload["query_artifact_file_sha256"],
        )


@dataclass(frozen=True)
class QueryReviewBundleManifest:
    scenario_registry_path: str
    scenario_registry_file_sha256: str
    entries: Tuple[QueryBundleEntry, ...]

    def __post_init__(self) -> None:
        registry_path = _relative_path(
            self.scenario_registry_path, "scenario_registry_path"
        )
        if registry_path != _REGISTRY_PATH:
            raise ValueError(f"scenario_registry_path must be {_REGISTRY_PATH!r}")
        object.__setattr__(self, "scenario_registry_path", registry_path)
        object.__setattr__(
            self,
            "scenario_registry_file_sha256",
            _sha256(
                self.scenario_registry_file_sha256,
                "scenario_registry_file_sha256",
            ),
        )
        entries = tuple(self.entries)
        if len(entries) != 26 or not all(
            isinstance(entry, QueryBundleEntry) for entry in entries
        ):
            raise ValueError("query-review bundle must contain exactly 26 entries")
        for name, values in (
            ("scenario IDs", [entry.scenario_id for entry in entries]),
            ("query paths", [entry.query_artifact_path for entry in entries]),
            (
                "query file hashes",
                [entry.query_artifact_file_sha256 for entry in entries],
            ),
        ):
            if len(set(values)) != 26:
                raise ValueError(f"bundle {name} must be unique")
        object.__setattr__(self, "entries", entries)

    def _content_dict(self) -> Dict[str, object]:
        return {
            "format_version": _BUNDLE_VERSION,
            "scenario_registry_file_sha256": self.scenario_registry_file_sha256,
            "scenario_registry_path": self.scenario_registry_path,
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @property
    def bundle_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["bundle_sha256"] = self.bundle_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "QueryReviewBundleManifest":
        _exact_keys(
            payload,
            (
                "bundle_sha256",
                "entries",
                "format_version",
                "scenario_registry_file_sha256",
                "scenario_registry_path",
            ),
            "query-review bundle manifest",
        )
        if payload["format_version"] != _BUNDLE_VERSION:
            raise ValueError("unsupported query-review bundle format_version")
        if not isinstance(payload["entries"], list):
            raise ValueError("query-review bundle entries must be a JSON array")
        manifest = cls(
            scenario_registry_path=payload["scenario_registry_path"],
            scenario_registry_file_sha256=payload[
                "scenario_registry_file_sha256"
            ],
            entries=tuple(QueryBundleEntry.from_dict(row) for row in payload["entries"]),
        )
        if payload["bundle_sha256"] != manifest.bundle_sha256:
            raise ValueError("query-review bundle_sha256 mismatch")
        if manifest.to_dict() != dict(payload):
            raise ValueError("query-review bundle manifest is not canonical")
        return manifest

    @classmethod
    def from_json(cls, text: str) -> "QueryReviewBundleManifest":
        payload = _strict_json_loads(text, "query-review bundle manifest")
        if not isinstance(payload, Mapping):
            raise ValueError("query-review bundle manifest must be a JSON object")
        return cls.from_dict(payload)


@dataclass(frozen=True)
class VerifiedQueryBundleEntry:
    scenario_id: str
    query_artifact_path: str
    query_artifact_file_sha256: str
    query_artifact_id: str
    query_artifact_sha256: str
    graph_sha256: str
    consensus_sha256: str
    reviewer_ids: Tuple[str, ...]
    independent_review_sha256: Tuple[str, ...]
    review_record_sha256: Tuple[str, ...]
    node_count: int
    edge_count: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "consensus_sha256": self.consensus_sha256,
            "edge_count": self.edge_count,
            "graph_sha256": self.graph_sha256,
            "independent_review_sha256": list(self.independent_review_sha256),
            "node_count": self.node_count,
            "query_artifact_file_sha256": self.query_artifact_file_sha256,
            "query_artifact_id": self.query_artifact_id,
            "query_artifact_path": self.query_artifact_path,
            "query_artifact_sha256": self.query_artifact_sha256,
            "review_record_sha256": list(self.review_record_sha256),
            "reviewer_ids": list(self.reviewer_ids),
            "scenario_id": self.scenario_id,
        }


@dataclass(frozen=True)
class QueryBundleVerification:
    bundle_manifest_file_sha256: str
    bundle_sha256: str
    scenario_registry_file_sha256: str
    scenario_registry_sha256: str
    entries: Tuple[VerifiedQueryBundleEntry, ...]

    def _content_dict(self) -> Dict[str, object]:
        return {
            "format_version": _VERIFICATION_VERSION,
            "bundle_manifest_file_sha256": self.bundle_manifest_file_sha256,
            "bundle_sha256": self.bundle_sha256,
            "scenario_registry_file_sha256": self.scenario_registry_file_sha256,
            "scenario_registry_sha256": self.scenario_registry_sha256,
            "scenario_count": len(self.entries),
            "query_artifact_count": len(self.entries),
            "review_record_count": sum(
                len(entry.review_record_sha256) for entry in self.entries
            ),
            "entries": [entry.to_dict() for entry in self.entries],
        }

    @property
    def verification_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["verification_sha256"] = self.verification_sha256
        return payload


def verify_query_review_bundle(
    manifest_path: PathLike,
    *,
    repository_root: PathLike = ".",
    artifact_root: Union[PathLike, None] = None,
) -> QueryBundleVerification:
    """Verify exact scenario coverage and all 78 independent review records."""

    root = Path(repository_root).resolve()
    artifacts = root if artifact_root is None else Path(artifact_root).resolve()
    manifest_source = Path(manifest_path)
    if not manifest_source.is_absolute():
        manifest_source = artifacts / manifest_source
    manifest_source = manifest_source.resolve()
    manifest_raw, manifest_text = _read_utf8(
        manifest_source, "query-review bundle manifest"
    )
    manifest = QueryReviewBundleManifest.from_json(manifest_text)

    registry_source = (root / manifest.scenario_registry_path).resolve()
    try:
        registry_source.relative_to(root)
    except ValueError as error:
        raise QueryBundleError("scenario registry escapes repository root") from error
    registry_raw, registry_text = _read_utf8(registry_source, "scenario registry")
    registry_file_sha256 = hashlib.sha256(registry_raw).hexdigest()
    if registry_file_sha256 != manifest.scenario_registry_file_sha256:
        raise QueryBundleError("scenario registry file SHA-256 mismatch")
    registry_payload = _strict_json_loads(registry_text, "scenario registry")
    if not isinstance(registry_payload, Mapping):
        raise ValueError("scenario registry must be a JSON object")
    registry = ScenarioRegistry.from_dict(registry_payload)
    scenario_ids = tuple(row.scenario_id for row in registry.scenarios)
    bundle_scenario_ids = tuple(entry.scenario_id for entry in manifest.entries)
    if bundle_scenario_ids != scenario_ids:
        if set(bundle_scenario_ids) != set(scenario_ids):
            raise QueryBundleError(
                "query bundle scenario set differs from configs/paper_scenarios.json"
            )
        raise QueryBundleError("query bundle entries must follow canonical scenario order")

    verified = []
    artifact_ids = set()
    artifact_hashes = set()
    independent_review_hashes = set()
    for entry in manifest.entries:
        query_source = (artifacts / entry.query_artifact_path).resolve()
        try:
            query_source.relative_to(artifacts)
        except ValueError as error:
            raise QueryBundleError(
                f"query artifact escapes artifact root: {entry.query_artifact_path!r}"
            ) from error
        query_raw, query_text = _read_utf8(query_source, "query graph artifact")
        query_file_sha256 = hashlib.sha256(query_raw).hexdigest()
        if query_file_sha256 != entry.query_artifact_file_sha256:
            raise QueryBundleError(
                f"query artifact file SHA-256 mismatch for {entry.scenario_id}"
            )
        query_payload = _strict_json_loads(query_text, "query graph artifact")
        if not isinstance(query_payload, Mapping):
            raise ValueError("query graph artifact must be a JSON object")
        artifact = QueryGraphArtifact.from_dict(query_payload)
        if artifact.artifact_id in artifact_ids:
            raise QueryBundleError("query artifact IDs must be unique across scenarios")
        if artifact.artifact_sha256 in artifact_hashes:
            raise QueryBundleError("query artifacts must be unique across scenarios")
        artifact_ids.add(artifact.artifact_id)
        artifact_hashes.add(artifact.artifact_sha256)
        review_hashes = tuple(
            review.independent_review_sha256 for review in artifact.reviews
        )
        overlap = independent_review_hashes.intersection(review_hashes)
        if overlap:
            raise QueryBundleError(
                "independent review artifacts must be unique across the bundle"
            )
        independent_review_hashes.update(review_hashes)
        verified.append(
            VerifiedQueryBundleEntry(
                scenario_id=entry.scenario_id,
                query_artifact_path=entry.query_artifact_path,
                query_artifact_file_sha256=query_file_sha256,
                query_artifact_id=artifact.artifact_id,
                query_artifact_sha256=artifact.artifact_sha256,
                graph_sha256=artifact.graph_sha256,
                consensus_sha256=artifact.consensus_sha256,
                reviewer_ids=tuple(review.reviewer_id for review in artifact.reviews),
                independent_review_sha256=review_hashes,
                review_record_sha256=tuple(
                    review.record_sha256 for review in artifact.reviews
                ),
                node_count=len(artifact.graph.nodes),
                edge_count=len(artifact.graph.edges),
            )
        )
    if len(independent_review_hashes) != 78:
        raise QueryBundleError("complete bundle must contain 78 independent reviews")
    return QueryBundleVerification(
        bundle_manifest_file_sha256=hashlib.sha256(manifest_raw).hexdigest(),
        bundle_sha256=manifest.bundle_sha256,
        scenario_registry_file_sha256=registry_file_sha256,
        scenario_registry_sha256=registry.registry_sha256,
        entries=tuple(verified),
    )


__all__ = [
    "QueryBundleEntry",
    "QueryBundleError",
    "QueryBundleVerification",
    "QueryReviewBundleManifest",
    "verify_query_review_bundle",
]
