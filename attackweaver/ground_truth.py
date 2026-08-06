"""Versioned attack-node annotations and scenario ground-truth materialization.

The release preserves the Orthrus/PIDSMaker CSV annotations byte-for-byte and
builds a canonical catalog over them.  A scenario artifact is materialized only
after the annotation IDs are resolved against a concrete canonical provenance
graph, which supplies the complete attack/benign evaluation domain.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, ClassVar, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from .graph import CanonicalGraph
from .scenario_evaluation import GroundTruthArtifact


PathLike = Union[str, Path]
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    if value != value.strip():
        raise ValueError(f"{name} cannot contain surrounding whitespace")
    return value


def _digest(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _exact(payload: Mapping[str, Any], fields: Iterable[str], name: str) -> None:
    expected = set(fields)
    actual = set(payload)
    if actual != expected:
        raise ValueError(
            f"invalid {name} keys; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


@dataclass(frozen=True)
class AttackNodeAnnotation:
    """One source CSV bound to its stable scenario and node identifiers."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-attack-node-annotation-v1"

    dataset_id: str
    scenario_id: str
    relative_path: str
    source_sha256: str
    source_bytes: int
    source_row_count: int
    duplicate_node_rows: int
    node_ids: Tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_id", _text("dataset_id", self.dataset_id))
        object.__setattr__(self, "scenario_id", _text("scenario_id", self.scenario_id))
        relative = _text("relative_path", self.relative_path)
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("relative_path must stay inside the annotation root")
        object.__setattr__(self, "relative_path", path.as_posix())
        object.__setattr__(
            self, "source_sha256", _digest("source_sha256", self.source_sha256)
        )
        for name in ("source_bytes", "source_row_count", "duplicate_node_rows"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        nodes = tuple(sorted(_text("node_id", value) for value in self.node_ids))
        if len(nodes) != len(set(nodes)):
            raise ValueError("node_ids must be unique")
        if len(nodes) > self.source_row_count:
            raise ValueError("node count cannot exceed source_row_count")
        if len(nodes) + self.duplicate_node_rows > self.source_row_count:
            raise ValueError("unique and duplicate node rows exceed source_row_count")
        object.__setattr__(self, "node_ids", nodes)

    @property
    def evaluation_ready(self) -> bool:
        return bool(self.node_ids)

    def _content(self) -> Dict[str, object]:
        return {
            "dataset_id": self.dataset_id,
            "duplicate_node_rows": self.duplicate_node_rows,
            "evaluation_ready": self.evaluation_ready,
            "format_version": self.FORMAT_VERSION,
            "node_ids": list(self.node_ids),
            "relative_path": self.relative_path,
            "scenario_id": self.scenario_id,
            "source_bytes": self.source_bytes,
            "source_row_count": self.source_row_count,
            "source_sha256": self.source_sha256,
        }

    @property
    def annotation_sha256(self) -> str:
        return _sha256_bytes(_canonical_bytes(self._content()))

    def to_dict(self) -> Dict[str, object]:
        payload = self._content()
        payload["annotation_sha256"] = self.annotation_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "AttackNodeAnnotation":
        _exact(
            payload,
            (
                "annotation_sha256",
                "dataset_id",
                "duplicate_node_rows",
                "evaluation_ready",
                "format_version",
                "node_ids",
                "relative_path",
                "scenario_id",
                "source_bytes",
                "source_row_count",
                "source_sha256",
            ),
            "attack-node annotation",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported attack-node annotation format_version")
        if not isinstance(payload["node_ids"], list):
            raise ValueError("node_ids must be a JSON array")
        annotation = cls(
            dataset_id=payload["dataset_id"],
            scenario_id=payload["scenario_id"],
            relative_path=payload["relative_path"],
            source_sha256=payload["source_sha256"],
            source_bytes=payload["source_bytes"],
            source_row_count=payload["source_row_count"],
            duplicate_node_rows=payload["duplicate_node_rows"],
            node_ids=tuple(payload["node_ids"]),
        )
        if payload["evaluation_ready"] is not annotation.evaluation_ready:
            raise ValueError("evaluation_ready does not match node_ids")
        if payload["annotation_sha256"] != annotation.annotation_sha256:
            raise ValueError("annotation_sha256 mismatch")
        return annotation


@dataclass(frozen=True)
class AnnotationCatalog:
    """Canonical identity and accounting for an annotation directory."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-annotation-catalog-v1"
    source_root_name: str
    annotations: Tuple[AttackNodeAnnotation, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "source_root_name", _text("source_root_name", self.source_root_name)
        )
        rows = tuple(sorted(self.annotations, key=lambda row: row.relative_path))
        if not rows:
            raise ValueError("annotation catalog must contain at least one CSV")
        if len({row.relative_path for row in rows}) != len(rows):
            raise ValueError("annotation relative paths must be unique")
        if len({row.scenario_id for row in rows}) != len(rows):
            raise ValueError("annotation scenario IDs must be unique")
        object.__setattr__(self, "annotations", rows)

    def _content(self) -> Dict[str, object]:
        return {
            "annotation_count": len(self.annotations),
            "annotation_sha256": [row.annotation_sha256 for row in self.annotations],
            "evaluation_ready_count": sum(row.evaluation_ready for row in self.annotations),
            "format_version": self.FORMAT_VERSION,
            "source_file_sha256": {
                row.relative_path: row.source_sha256 for row in self.annotations
            },
            "source_root_name": self.source_root_name,
            "total_unique_node_references": sum(
                len(row.node_ids) for row in self.annotations
            ),
        }

    @property
    def catalog_sha256(self) -> str:
        return _sha256_bytes(_canonical_bytes(self._content()))

    def to_dict(self) -> Dict[str, object]:
        payload = self._content()
        payload["catalog_sha256"] = self.catalog_sha256
        return payload


def load_attack_node_csv(path: PathLike, *, root: PathLike) -> AttackNodeAnnotation:
    """Read one original annotation CSV without interpreting its attribute text."""

    source = Path(path).resolve()
    base = Path(root).resolve()
    try:
        relative = source.relative_to(base)
    except ValueError as error:
        raise ValueError("annotation path must be inside root") from error
    raw = source.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"annotation is not UTF-8: {relative}") from error
    rows = tuple(csv.reader(text.splitlines()))
    node_ids = []
    for line_number, row in enumerate(rows, start=1):
        if not row or not any(field.strip() for field in row):
            continue
        node_id = row[0].strip()
        if not node_id:
            raise ValueError(f"blank node ID at {relative}:{line_number}")
        node_ids.append(node_id)
    unique_node_ids = tuple(dict.fromkeys(node_ids))
    dataset_id = relative.parts[0] if len(relative.parts) > 1 else base.name
    scenario_id = "/".join((*relative.parts[:-1], relative.stem))
    return AttackNodeAnnotation(
        dataset_id=dataset_id,
        scenario_id=scenario_id,
        relative_path=relative.as_posix(),
        source_sha256=_sha256_bytes(raw),
        source_bytes=len(raw),
        source_row_count=len(rows),
        duplicate_node_rows=len(node_ids) - len(unique_node_ids),
        node_ids=unique_node_ids,
    )


def build_annotation_catalog(root: PathLike) -> AnnotationCatalog:
    """Catalog every CSV below ``root`` in deterministic path order."""

    base = Path(root).resolve()
    paths = tuple(sorted(path for path in base.rglob("*.csv") if path.is_file()))
    return AnnotationCatalog(
        source_root_name=base.name,
        annotations=tuple(load_attack_node_csv(path, root=base) for path in paths),
    )


def write_annotation_catalog(
    catalog: AnnotationCatalog, output_dir: PathLike
) -> Tuple[Path, Path]:
    """Write canonical JSONL entries and their catalog manifest atomically."""

    if not isinstance(catalog, AnnotationCatalog):
        raise TypeError("catalog must be an AnnotationCatalog")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    jsonl_path = destination / "attack_node_annotations.jsonl"
    manifest_path = destination / "annotation_manifest.json"
    jsonl_payload = b"".join(
        _canonical_bytes(row.to_dict()) + b"\n" for row in catalog.annotations
    )
    manifest_payload = _canonical_bytes(catalog.to_dict()) + b"\n"
    for path, payload in (
        (jsonl_path, jsonl_payload),
        (manifest_path, manifest_payload),
    ):
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(payload)
        temporary.replace(path)
    return jsonl_path, manifest_path


def load_annotation_jsonl(path: PathLike) -> Tuple[AttackNodeAnnotation, ...]:
    """Load and verify canonical annotation JSONL."""

    rows = []
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line:
            raise ValueError(f"blank annotation record at line {line_number}")
        try:
            payload = json.loads(line)
            if not isinstance(payload, Mapping):
                raise TypeError("record must be an object")
            rows.append(AttackNodeAnnotation.from_dict(payload))
        except (json.JSONDecodeError, TypeError, ValueError) as error:
            raise ValueError(
                f"invalid annotation record at line {line_number}: {error}"
            ) from error
    if not rows:
        raise ValueError("annotation JSONL must contain at least one record")
    return tuple(rows)


def materialize_ground_truth(
    annotation: AttackNodeAnnotation,
    graph: CanonicalGraph,
    *,
    dataset_sha256: str,
    graph_pair_labels: Optional[Mapping[str, bool]] = None,
    edge_labels: Optional[Mapping[str, bool]] = None,
) -> GroundTruthArtifact:
    """Resolve raw annotation IDs against one exact canonical scenario graph."""

    if not isinstance(annotation, AttackNodeAnnotation):
        raise TypeError("annotation must be an AttackNodeAnnotation")
    if not annotation.evaluation_ready:
        raise ValueError("annotation source contains no attack-node IDs")
    if not isinstance(graph, CanonicalGraph) or not graph.nodes:
        raise ValueError("graph must be a non-empty CanonicalGraph")
    dataset_digest = _digest("dataset_sha256", dataset_sha256)
    canonical_ids = {node.id for node in graph.nodes}
    raw_to_canonical: Dict[str, list[str]] = {}
    for node in graph.nodes:
        raw_to_canonical.setdefault(node.raw_id, []).append(node.id)
    resolved = []
    for source_id in annotation.node_ids:
        if source_id in canonical_ids:
            resolved.append(source_id)
            continue
        candidates = raw_to_canonical.get(source_id, [])
        if len(candidates) != 1:
            raise ValueError(
                f"annotation node {source_id!r} resolves to {len(candidates)} "
                "canonical graph nodes"
            )
        resolved.append(candidates[0])
    return GroundTruthArtifact(
        scenario_id=annotation.scenario_id,
        dataset_id=annotation.dataset_id,
        scenario_sha256=annotation.source_sha256,
        dataset_sha256=dataset_digest,
        source_sha256={
            "annotation": annotation.source_sha256,
            "dataset": dataset_digest,
        },
        all_node_ids=tuple(canonical_ids),
        attack_node_ids=tuple(resolved),
        graph_pair_labels=graph_pair_labels,
        edge_labels=edge_labels,
    )


__all__ = [
    "AnnotationCatalog",
    "AttackNodeAnnotation",
    "build_annotation_catalog",
    "load_annotation_jsonl",
    "load_attack_node_csv",
    "materialize_ground_truth",
    "write_annotation_catalog",
]
