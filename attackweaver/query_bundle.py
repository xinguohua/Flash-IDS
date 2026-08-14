"""Verification boundary for the complete 26-scenario query-review bundle."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, ClassVar, Dict, Iterable, Mapping, Sequence, Tuple, Union

from .graph import CanonicalTriple
from .query import QueryGraphArtifact, canonical_json_bytes, canonical_json_sha256
from .scenario_registry import ScenarioRegistry


PathLike = Union[str, Path]
_BUNDLE_VERSION = "attackweaver-query-review-bundle-v3"
_VERIFICATION_VERSION = "attackweaver-query-review-bundle-verification-v3"
_INDEPENDENT_REVIEW_VERSION = "attackweaver-independent-query-review.v1"
_REVIEWER_ROLE = "doctoral_researcher_in_system_security"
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


def _read_bytes(path: Path, artifact_name: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise QueryBundleError(
            f"cannot read {artifact_name} {path}: {error}"
        ) from error


def _read_utf8(path: Path, artifact_name: str) -> Tuple[bytes, str]:
    raw = _read_bytes(path, artifact_name)
    try:
        return raw, raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise QueryBundleError(f"{artifact_name} must be UTF-8") from error


def _regular_non_symlink_artifact(
    artifact_root: Path,
    relative_path: str,
    artifact_name: str,
) -> Path:
    """Return a confined regular file while rejecting symlinks in its path."""

    try:
        normalized_path = _relative_path(relative_path, f"{artifact_name} path")
    except ValueError as error:
        raise QueryBundleError(str(error)) from error
    source = artifact_root / normalized_path
    cursor = source
    while cursor != artifact_root:
        if cursor.is_symlink():
            raise QueryBundleError(
                f"{artifact_name} must not use symlinks: {relative_path!r}"
            )
        cursor = cursor.parent
    resolved = source.resolve()
    try:
        resolved.relative_to(artifact_root)
    except ValueError as error:
        raise QueryBundleError(
            f"{artifact_name} escapes artifact root: {relative_path!r}"
        ) from error
    if not source.is_file():
        raise QueryBundleError(
            f"{artifact_name} must be an existing regular file: {relative_path!r}"
        )
    return source


def _supplied_artifact_path(
    artifact_root: Path,
    value: PathLike,
    artifact_name: str,
) -> Path:
    supplied = Path(value)
    if supplied.is_absolute():
        try:
            relative = supplied.relative_to(artifact_root)
        except ValueError as error:
            raise QueryBundleError(f"{artifact_name} escapes artifact root") from error
    else:
        relative = supplied
    return _regular_non_symlink_artifact(
        artifact_root,
        relative.as_posix(),
        artifact_name,
    )


def _review_edge_dict(edge: CanonicalTriple) -> Dict[str, str]:
    if not isinstance(edge, CanonicalTriple):
        raise TypeError("independent review edges must be CanonicalTriple values")
    return {
        "head": _text(edge.head, "attack_edge.head"),
        "relation": _text(edge.relation, "attack_edge.relation"),
        "tail": _text(edge.tail, "attack_edge.tail"),
    }


def _review_edge_from_dict(payload: Mapping[str, Any]) -> CanonicalTriple:
    _exact_keys(payload, ("head", "relation", "tail"), "independent review edge")
    return CanonicalTriple(
        head=_text(payload["head"], "attack_edge.head"),
        relation=_text(payload["relation"], "attack_edge.relation"),
        tail=_text(payload["tail"], "attack_edge.tail"),
    )


@dataclass(frozen=True)
class IndependentQueryReviewRecord:
    """Canonical independent graph review; hashes do not authenticate identity."""

    FORMAT_VERSION: ClassVar[str] = _INDEPENDENT_REVIEW_VERSION

    scenario_id: str
    reviewer_id: str
    reviewer_role: str
    report_source_id: str
    report_sha256: str
    audit_source_id: str
    audit_sha256: str
    extracted_query_sha256: str
    attack_node_ids: Tuple[str, ...]
    attack_edges: Tuple[CanonicalTriple, ...]
    verdict: str
    rationale: str

    def __post_init__(self) -> None:
        for field_name in (
            "scenario_id",
            "reviewer_id",
            "report_source_id",
            "audit_source_id",
            "rationale",
        ):
            object.__setattr__(
                self,
                field_name,
                _text(getattr(self, field_name), field_name),
            )
        role = _text(self.reviewer_role, "reviewer_role")
        if role != _REVIEWER_ROLE:
            raise ValueError(f"reviewer_role must be {_REVIEWER_ROLE!r}")
        object.__setattr__(self, "reviewer_role", role)
        for field_name in (
            "report_sha256",
            "audit_sha256",
            "extracted_query_sha256",
        ):
            object.__setattr__(
                self,
                field_name,
                _sha256(getattr(self, field_name), field_name),
            )
        verdict = _text(self.verdict, "verdict")
        if verdict not in {"approve", "revise"}:
            raise ValueError("verdict must be 'approve' or 'revise'")
        object.__setattr__(self, "verdict", verdict)
        if isinstance(self.attack_node_ids, (str, bytes)):
            raise ValueError("attack_node_ids must be a sequence of node IDs")
        nodes = tuple(
            sorted(_text(value, "attack_node_id") for value in self.attack_node_ids)
        )
        if not nodes or len(nodes) != len(set(nodes)):
            raise ValueError("attack_node_ids must be non-empty and unique")
        raw_edges = tuple(self.attack_edges)
        if not all(isinstance(edge, CanonicalTriple) for edge in raw_edges):
            raise TypeError("independent review edges must be CanonicalTriple values")
        triples = tuple(
            sorted(
                CanonicalTriple(
                    _text(edge.head, "attack_edge.head"),
                    _text(edge.relation, "attack_edge.relation"),
                    _text(edge.tail, "attack_edge.tail"),
                )
                for edge in raw_edges
            )
        )
        if not triples or len(triples) != len(set(triples)):
            raise ValueError("attack_edges must be non-empty and unique")
        if any(edge.head not in nodes or edge.tail not in nodes for edge in triples):
            raise ValueError(
                "every independent review edge endpoint must be an attack node"
            )
        object.__setattr__(self, "attack_node_ids", nodes)
        object.__setattr__(self, "attack_edges", triples)

    def _content_dict(self) -> Dict[str, object]:
        return {
            "attack_edges": [_review_edge_dict(edge) for edge in self.attack_edges],
            "attack_node_ids": list(self.attack_node_ids),
            "audit_sha256": self.audit_sha256,
            "audit_source_id": self.audit_source_id,
            "extracted_query_sha256": self.extracted_query_sha256,
            "format_version": self.FORMAT_VERSION,
            "rationale": self.rationale,
            "report_sha256": self.report_sha256,
            "report_source_id": self.report_source_id,
            "reviewer_id": self.reviewer_id,
            "reviewer_role": self.reviewer_role,
            "scenario_id": self.scenario_id,
            "verdict": self.verdict,
        }

    @property
    def record_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["record_sha256"] = self.record_sha256
        return payload

    def to_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict()) + b"\n"

    def to_json(self) -> str:
        return self.to_bytes().decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "IndependentQueryReviewRecord":
        _exact_keys(
            payload,
            (
                "attack_edges",
                "attack_node_ids",
                "audit_sha256",
                "audit_source_id",
                "extracted_query_sha256",
                "format_version",
                "rationale",
                "record_sha256",
                "report_sha256",
                "report_source_id",
                "reviewer_id",
                "reviewer_role",
                "scenario_id",
                "verdict",
            ),
            "independent query review record",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported independent query review format_version")
        raw_nodes = payload["attack_node_ids"]
        raw_edges = payload["attack_edges"]
        if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
            raise ValueError("independent review nodes and edges must be JSON arrays")
        record = cls(
            scenario_id=payload["scenario_id"],
            reviewer_id=payload["reviewer_id"],
            reviewer_role=payload["reviewer_role"],
            report_source_id=payload["report_source_id"],
            report_sha256=payload["report_sha256"],
            audit_source_id=payload["audit_source_id"],
            audit_sha256=payload["audit_sha256"],
            extracted_query_sha256=payload["extracted_query_sha256"],
            attack_node_ids=tuple(raw_nodes),
            attack_edges=tuple(_review_edge_from_dict(row) for row in raw_edges),
            verdict=payload["verdict"],
            rationale=payload["rationale"],
        )
        if payload["record_sha256"] != record.record_sha256:
            raise ValueError("record_sha256 does not match independent review record")
        if record.to_dict() != dict(payload):
            raise ValueError("independent query review record is not canonical")
        return record

    @classmethod
    def from_json(cls, text: str) -> "IndependentQueryReviewRecord":
        if not isinstance(text, str):
            raise TypeError("independent query review JSON must be text")
        payload = _strict_json_loads(text, "independent query review record")
        if not isinstance(payload, Mapping):
            raise ValueError("independent query review record must be a JSON object")
        record = cls.from_dict(payload)
        if text.encode("utf-8") != record.to_bytes():
            raise ValueError(
                "independent query review must be canonical JSON followed by "
                "exactly one newline"
            )
        return record


@dataclass(frozen=True)
class IndependentReviewFile:
    """Manifest binding from a reviewer ID to review-file bytes."""

    reviewer_id: str
    review_path: str
    review_file_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "reviewer_id", _text(self.reviewer_id, "reviewer_id"))
        object.__setattr__(
            self,
            "review_path",
            _relative_path(self.review_path, "review_path"),
        )
        object.__setattr__(
            self,
            "review_file_sha256",
            _sha256(self.review_file_sha256, "review_file_sha256"),
        )

    def to_dict(self) -> Dict[str, str]:
        return {
            "review_file_sha256": self.review_file_sha256,
            "review_path": self.review_path,
            "reviewer_id": self.reviewer_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "IndependentReviewFile":
        _exact_keys(
            payload,
            ("review_file_sha256", "review_path", "reviewer_id"),
            "independent review file binding",
        )
        return cls(
            reviewer_id=payload["reviewer_id"],
            review_path=payload["review_path"],
            review_file_sha256=payload["review_file_sha256"],
        )


@dataclass(frozen=True)
class VerifiedIndependentReviewFile:
    reviewer_id: str
    review_path: str
    review_file_sha256: str
    independent_review_record_sha256: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "independent_review_record_sha256": (self.independent_review_record_sha256),
            "review_file_sha256": self.review_file_sha256,
            "review_path": self.review_path,
            "reviewer_id": self.reviewer_id,
        }


@dataclass(frozen=True)
class QueryBundleEntry:
    scenario_id: str
    query_artifact_path: str
    query_artifact_file_sha256: str
    independent_review_files: Tuple[IndependentReviewFile, ...]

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
        bindings = tuple(self.independent_review_files)
        if len(bindings) != 3 or not all(
            isinstance(binding, IndependentReviewFile) for binding in bindings
        ):
            raise ValueError(
                "each query bundle entry must bind exactly three independent review files"
            )
        if bindings != tuple(sorted(bindings, key=lambda binding: binding.reviewer_id)):
            raise ValueError(
                "independent review file bindings must follow canonical reviewer order"
            )
        for name, values in (
            ("reviewer IDs", [binding.reviewer_id for binding in bindings]),
            ("review paths", [binding.review_path for binding in bindings]),
            (
                "review file hashes",
                [binding.review_file_sha256 for binding in bindings],
            ),
        ):
            if len(set(values)) != 3:
                raise ValueError(f"entry {name} must be unique")
        object.__setattr__(self, "independent_review_files", bindings)

    def to_dict(self) -> Dict[str, object]:
        return {
            "independent_review_files": [
                binding.to_dict() for binding in self.independent_review_files
            ],
            "query_artifact_file_sha256": self.query_artifact_file_sha256,
            "query_artifact_path": self.query_artifact_path,
            "scenario_id": self.scenario_id,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "QueryBundleEntry":
        _exact_keys(
            payload,
            (
                "independent_review_files",
                "query_artifact_file_sha256",
                "query_artifact_path",
                "scenario_id",
            ),
            "query bundle entry",
        )
        if not isinstance(payload["independent_review_files"], list):
            raise ValueError("independent_review_files must be a JSON array")
        return cls(
            scenario_id=payload["scenario_id"],
            query_artifact_path=payload["query_artifact_path"],
            query_artifact_file_sha256=payload["query_artifact_file_sha256"],
            independent_review_files=tuple(
                IndependentReviewFile.from_dict(row)
                for row in payload["independent_review_files"]
            ),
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
        review_paths = [
            binding.review_path
            for entry in entries
            for binding in entry.independent_review_files
        ]
        review_hashes = [
            binding.review_file_sha256
            for entry in entries
            for binding in entry.independent_review_files
        ]
        if len(set(review_paths)) != 78:
            raise ValueError("bundle review paths must be globally unique")
        if len(set(review_hashes)) != 78:
            raise ValueError("bundle review file hashes must be globally unique")
        query_paths = {entry.query_artifact_path for entry in entries}
        query_hashes = {entry.query_artifact_file_sha256 for entry in entries}
        if query_paths.intersection(review_paths):
            raise ValueError("query artifact paths and review paths must be disjoint")
        if query_hashes.intersection(review_hashes):
            raise ValueError(
                "query artifact bytes and review-file bytes must be distinct"
            )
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
            scenario_registry_file_sha256=payload["scenario_registry_file_sha256"],
            entries=tuple(
                QueryBundleEntry.from_dict(row) for row in payload["entries"]
            ),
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
    independent_review_files: Tuple[VerifiedIndependentReviewFile, ...]
    review_record_sha256: Tuple[str, ...]
    node_count: int
    edge_count: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "consensus_sha256": self.consensus_sha256,
            "edge_count": self.edge_count,
            "graph_sha256": self.graph_sha256,
            "independent_review_files": [
                binding.to_dict() for binding in self.independent_review_files
            ],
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
            "independent_review_file_count": sum(
                len(entry.independent_review_files) for entry in self.entries
            ),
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
    """Verify scenario coverage and bind all 78 review digests to file bytes."""

    root = Path(repository_root).resolve()
    artifacts = root if artifact_root is None else Path(artifact_root).resolve()
    manifest_source = _supplied_artifact_path(
        artifacts,
        manifest_path,
        "query-review bundle manifest",
    )
    manifest_raw, manifest_text = _read_utf8(
        manifest_source, "query-review bundle manifest"
    )
    manifest = QueryReviewBundleManifest.from_json(manifest_text)

    registry_source = _regular_non_symlink_artifact(
        root,
        manifest.scenario_registry_path,
        "scenario registry",
    )
    registry_raw, registry_text = _read_utf8(registry_source, "scenario registry")
    registry_file_sha256 = hashlib.sha256(registry_raw).hexdigest()
    if registry_file_sha256 != manifest.scenario_registry_file_sha256:
        raise QueryBundleError("scenario registry file SHA-256 mismatch")
    registry_payload = _strict_json_loads(registry_text, "scenario registry")
    if not isinstance(registry_payload, Mapping):
        raise ValueError("scenario registry must be a JSON object")
    registry = ScenarioRegistry.from_dict(registry_payload)
    scenario_ids = tuple(row.scenario_id for row in registry.scenarios)
    scenarios_by_id = {row.scenario_id: row for row in registry.scenarios}
    bundle_scenario_ids = tuple(entry.scenario_id for entry in manifest.entries)
    if bundle_scenario_ids != scenario_ids:
        if set(bundle_scenario_ids) != set(scenario_ids):
            raise QueryBundleError(
                "query bundle scenario set differs from configs/paper_scenarios.json"
            )
        raise QueryBundleError(
            "query bundle entries must follow canonical scenario order"
        )

    verified = []
    artifact_ids = set()
    artifact_hashes = set()
    independent_review_hashes = set()
    independent_review_paths = set()
    for entry in manifest.entries:
        query_source = _regular_non_symlink_artifact(
            artifacts,
            entry.query_artifact_path,
            "query graph artifact",
        )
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
        if artifact.artifact_id != f"query:{entry.scenario_id}":
            raise QueryBundleError(
                "query artifact ID must bind the bundle scenario_id; "
                f"scenario={entry.scenario_id!r}, artifact_id={artifact.artifact_id!r}"
            )
        projection = scenarios_by_id[entry.scenario_id].reviewed_subscenario_projection
        if projection is not None:
            expected_report_sha256 = projection.evidence.official_report.sha256
            if artifact.report_sha256 != expected_report_sha256:
                raise QueryBundleError(
                    "reviewed projection query does not match the registered official "
                    f"report; scenario={entry.scenario_id!r}"
                )
            allowed_audit_sha256 = {
                source.sha256 for source in projection.evidence.raw_window_sources
            }
            if artifact.audit_sha256 not in allowed_audit_sha256:
                raise QueryBundleError(
                    "reviewed projection query does not match a registered raw-window "
                    f"audit source; scenario={entry.scenario_id!r}"
                )
        if artifact.artifact_id in artifact_ids:
            raise QueryBundleError("query artifact IDs must be unique across scenarios")
        if artifact.artifact_sha256 in artifact_hashes:
            raise QueryBundleError("query artifacts must be unique across scenarios")
        artifact_ids.add(artifact.artifact_id)
        artifact_hashes.add(artifact.artifact_sha256)
        reviews_by_id = {review.reviewer_id: review for review in artifact.reviews}
        binding_reviewer_ids = tuple(
            binding.reviewer_id for binding in entry.independent_review_files
        )
        if set(binding_reviewer_ids) != set(reviews_by_id):
            raise QueryBundleError(
                "review-file reviewer IDs must match query artifact reviewer IDs; "
                f"scenario={entry.scenario_id!r}"
            )
        verified_review_files = []
        for binding in entry.independent_review_files:
            review_source = _regular_non_symlink_artifact(
                artifacts,
                binding.review_path,
                "independent review file",
            )
            resolved_review_source = review_source.resolve()
            if resolved_review_source in {
                manifest_source.resolve(),
                registry_source.resolve(),
                query_source.resolve(),
            }:
                raise QueryBundleError(
                    "independent review files must be separate from bundle, registry, "
                    f"and query artifacts: {binding.review_path!r}"
                )
            if resolved_review_source in independent_review_paths:
                raise QueryBundleError(
                    "independent review files must use globally unique paths"
                )
            review_raw, review_text = _read_utf8(
                review_source,
                f"independent review file for {binding.reviewer_id}",
            )
            actual_review_sha256 = hashlib.sha256(review_raw).hexdigest()
            if actual_review_sha256 != binding.review_file_sha256:
                raise QueryBundleError(
                    "independent review file SHA-256 mismatch; "
                    f"scenario={entry.scenario_id!r}, "
                    f"reviewer_id={binding.reviewer_id!r}"
                )
            try:
                review_payload = _strict_json_loads(
                    review_text,
                    "independent query review record",
                )
                if not isinstance(review_payload, Mapping):
                    raise ValueError(
                        "independent query review record must be a JSON object"
                    )
                independent_record = IndependentQueryReviewRecord.from_dict(
                    review_payload
                )
            except (TypeError, ValueError) as error:
                raise QueryBundleError(
                    "invalid independent query review record; "
                    f"scenario={entry.scenario_id!r}, "
                    f"reviewer_id={binding.reviewer_id!r}: {error}"
                ) from error
            if review_raw != independent_record.to_bytes():
                raise QueryBundleError(
                    "independent query review file must be canonical JSON followed "
                    "by exactly one newline; "
                    f"scenario={entry.scenario_id!r}, "
                    f"reviewer_id={binding.reviewer_id!r}"
                )
            if independent_record.scenario_id != entry.scenario_id:
                raise QueryBundleError(
                    "independent review scenario_id does not match bundle entry; "
                    f"scenario={entry.scenario_id!r}, "
                    f"reviewer_id={binding.reviewer_id!r}"
                )
            if independent_record.reviewer_id != binding.reviewer_id:
                raise QueryBundleError(
                    "independent review reviewer_id does not match file binding; "
                    f"scenario={entry.scenario_id!r}, "
                    f"reviewer_id={binding.reviewer_id!r}"
                )
            artifact_review = reviews_by_id[binding.reviewer_id]
            identity_fields = (
                "reviewer_id",
                "reviewer_role",
                "report_source_id",
                "report_sha256",
                "audit_source_id",
                "audit_sha256",
                "extracted_query_sha256",
            )
            identity_mismatches = [
                field_name
                for field_name in identity_fields
                if getattr(independent_record, field_name)
                != getattr(artifact_review, field_name)
            ]
            if identity_mismatches:
                raise QueryBundleError(
                    "independent review identity/source fields do not match query "
                    "expert review; "
                    f"scenario={entry.scenario_id!r}, "
                    f"reviewer_id={binding.reviewer_id!r}, "
                    f"fields={identity_mismatches}"
                )
            artifact_review_sha256 = artifact_review.independent_review_sha256
            if actual_review_sha256 != artifact_review_sha256:
                raise QueryBundleError(
                    "independent review file SHA-256 does not match query artifact; "
                    f"scenario={entry.scenario_id!r}, "
                    f"reviewer_id={binding.reviewer_id!r}"
                )
            # The final verified attack subgraph is the node/edge annotation
            # carried by the corresponding final ExpertReviewRecord.
            if independent_record.verdict == "approve" and (
                independent_record.attack_node_ids != artifact_review.attack_node_ids
                or independent_record.attack_edges != artifact_review.attack_edges
            ):
                raise QueryBundleError(
                    "approved independent review graph does not match final verified "
                    "attack graph; "
                    f"scenario={entry.scenario_id!r}, "
                    f"reviewer_id={binding.reviewer_id!r}"
                )
            if actual_review_sha256 in independent_review_hashes:
                raise QueryBundleError(
                    "independent review file bytes must be unique across the bundle"
                )
            independent_review_paths.add(resolved_review_source)
            independent_review_hashes.add(actual_review_sha256)
            verified_review_files.append(
                VerifiedIndependentReviewFile(
                    reviewer_id=binding.reviewer_id,
                    review_path=binding.review_path,
                    review_file_sha256=actual_review_sha256,
                    independent_review_record_sha256=independent_record.record_sha256,
                )
            )
        review_hashes = tuple(
            review.independent_review_sha256 for review in artifact.reviews
        )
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
                independent_review_files=tuple(verified_review_files),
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
    "IndependentQueryReviewRecord",
    "IndependentReviewFile",
    "QueryBundleEntry",
    "QueryBundleError",
    "QueryBundleVerification",
    "QueryReviewBundleManifest",
    "verify_query_review_bundle",
]
