"""Release-specific, hash-bound ingestion for the eight paper datasets.

The generic :mod:`attackweaver.ingest` adapter consumes already tabular audit
events.  This module starts one layer earlier and parses the public releases
used by the paper: DARPA CDM18/CDM20 Avro-JSONL, OpTC eCAR JSONL/CSV, and
ATLAS DOT.  Every source path and byte digest, the selected release contract,
and the caller-supplied slice are committed to the resulting manifest.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from types import MappingProxyType
from typing import (
    Any,
    Dict,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)
import unicodedata

from .graph import AuditEvent, EntityType, canonical_entity_type, canonical_relation
from .ingest import IdentifiedAuditEvent


PathLike = Union[str, Path]
SliceScalar = Union[None, bool, int, float, str]
SliceBoundary = Union[int, float, str]
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DATASET_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
PAPER_DATASET_IDS = (
    "atlas",
    "e3-cadets",
    "e3-clearscope",
    "e3-theia",
    "e3-trace",
    "e5-cadets",
    "e5-theia",
    "optc",
)
_PARSERS = {
    "darpa_cdm_avro_jsonl": {"cdm18", "cdm20"},
    "optc_jsonl_csv": {"ecar"},
    "atlas_dot": {"atlas-dot"},
}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return unicodedata.normalize("NFC", value.strip())


def _json_scalar(value: object, name: str) -> SliceScalar:
    if value is None or isinstance(value, (bool, int, str)):
        if isinstance(value, str):
            return unicodedata.normalize("NFC", value)
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise ValueError(f"{name} must be a finite JSON scalar")


def _unique_json_object(pairs: Iterable[Tuple[str, Any]]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


@dataclass(frozen=True)
class DatasetReleaseConfig:
    """One concrete parser/schema/namespace contract from the paper."""

    dataset_id: str
    display_name: str
    engagement: str
    producer: str
    parser: str
    schema: str
    namespace: str
    file_suffixes: Tuple[str, ...]
    source_selection: str
    range_field: str
    range_semantics: str
    slice_fields: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not _DATASET_ID.fullmatch(
            self.dataset_id
        ):
            raise ValueError("dataset_id must use lowercase letters, digits, and hyphens")
        for name in (
            "display_name",
            "engagement",
            "producer",
            "parser",
            "schema",
            "namespace",
            "source_selection",
            "range_field",
            "range_semantics",
        ):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        if self.parser not in _PARSERS or self.schema not in _PARSERS[self.parser]:
            raise ValueError("parser and schema are not a supported release pairing")
        if self.source_selection != "caller_supplied_exact_files":
            raise ValueError("source_selection must bind caller-supplied exact files")
        if self.range_field != "timestamp":
            raise ValueError("release ranges must use the normalized timestamp field")
        if self.range_semantics != "start_inclusive_end_exclusive":
            raise ValueError("release ranges must use [start, end) semantics")
        suffixes = tuple(self.file_suffixes)
        if not suffixes or len(suffixes) != len(set(suffixes)):
            raise ValueError("file_suffixes must be non-empty and unique")
        if any(
            not isinstance(value, str)
            or not re.fullmatch(r"\.[a-z0-9]+", value)
            for value in suffixes
        ):
            raise ValueError("file_suffixes must be lowercase extensions")
        fields: Dict[str, str] = {}
        for name, description in self.slice_fields.items():
            key = _text(name, "slice field name")
            if key in fields:
                raise ValueError("slice field names must be unique")
            fields[key] = _text(description, f"slice field {key!r} description")
        required = {
            "source_path",
            "source_record_number",
            "timestamp",
            "action",
            "actor_id",
            "actor_type",
            "object_id",
            "object_type",
        }
        if not required.issubset(fields):
            raise ValueError("slice field contract omits normalized audit fields")
        object.__setattr__(self, "file_suffixes", suffixes)
        object.__setattr__(self, "slice_fields", MappingProxyType(fields))

    def to_dict(self) -> Dict[str, object]:
        return {
            "display_name": self.display_name,
            "engagement": self.engagement,
            "producer": self.producer,
            "parser": self.parser,
            "schema": self.schema,
            "namespace": self.namespace,
            "file_suffixes": list(self.file_suffixes),
            "source_selection": self.source_selection,
            "slice": {
                "range_field": self.range_field,
                "range_semantics": self.range_semantics,
                "include_exclude_fields": dict(sorted(self.slice_fields.items())),
            },
        }

    @property
    def config_sha256(self) -> str:
        return _canonical_sha256(
            {"dataset_id": self.dataset_id, "contract": self.to_dict()}
        )


@dataclass(frozen=True)
class DatasetReleaseRegistry:
    datasets: Tuple[DatasetReleaseConfig, ...]

    SCHEMA_VERSION = "attackweaver.dataset-releases.v1"

    def __post_init__(self) -> None:
        datasets = tuple(sorted(self.datasets, key=lambda item: item.dataset_id))
        identifiers = tuple(item.dataset_id for item in datasets)
        if identifiers != PAPER_DATASET_IDS:
            raise ValueError(
                "release registry must contain exactly the eight paper dataset IDs"
            )
        namespaces = tuple(item.namespace for item in datasets)
        if len(namespaces) != len(set(namespaces)):
            raise ValueError("dataset namespaces must be unique")
        object.__setattr__(self, "datasets", datasets)

    def to_dict(self) -> Dict[str, object]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "datasets": {
                item.dataset_id: item.to_dict() for item in self.datasets
            },
        }

    @property
    def registry_sha256(self) -> str:
        return _canonical_sha256(self.to_dict())

    def dataset(self, dataset_id: str) -> DatasetReleaseConfig:
        for item in self.datasets:
            if item.dataset_id == dataset_id:
                return item
        raise ValueError(f"release registry has no dataset {dataset_id!r}")


def load_dataset_release_registry(path: PathLike) -> DatasetReleaseRegistry:
    source = Path(path)
    try:
        payload = json.loads(
            source.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant {value}")
            ),
        )
    except (json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"invalid dataset release registry JSON: {error}") from error
    if not isinstance(payload, Mapping) or set(payload) != {
        "schema_version",
        "datasets",
    }:
        raise ValueError("dataset release registry has an invalid top-level schema")
    if payload["schema_version"] != DatasetReleaseRegistry.SCHEMA_VERSION:
        raise ValueError("unsupported dataset release registry schema")
    raw_datasets = payload["datasets"]
    if not isinstance(raw_datasets, Mapping):
        raise ValueError("dataset release registry datasets must be an object")
    decoded = []
    contract_keys = {
        "display_name",
        "engagement",
        "producer",
        "parser",
        "schema",
        "namespace",
        "file_suffixes",
        "source_selection",
        "slice",
    }
    for dataset_id, raw in raw_datasets.items():
        if not isinstance(raw, Mapping) or set(raw) != contract_keys:
            raise ValueError(f"dataset {dataset_id!r} has an invalid contract schema")
        raw_slice = raw["slice"]
        if not isinstance(raw_slice, Mapping) or set(raw_slice) != {
            "range_field",
            "range_semantics",
            "include_exclude_fields",
        }:
            raise ValueError(f"dataset {dataset_id!r} has an invalid slice schema")
        fields = raw_slice["include_exclude_fields"]
        if not isinstance(fields, Mapping):
            raise ValueError("include_exclude_fields must be an object")
        suffixes = raw["file_suffixes"]
        if not isinstance(suffixes, list):
            raise ValueError("file_suffixes must be an array")
        decoded.append(
            DatasetReleaseConfig(
                dataset_id=dataset_id,
                display_name=raw["display_name"],
                engagement=raw["engagement"],
                producer=raw["producer"],
                parser=raw["parser"],
                schema=raw["schema"],
                namespace=raw["namespace"],
                file_suffixes=tuple(suffixes),
                source_selection=raw["source_selection"],
                range_field=raw_slice["range_field"],
                range_semantics=raw_slice["range_semantics"],
                slice_fields=fields,
            )
        )
    return DatasetReleaseRegistry(tuple(decoded))


def _normalize_filter(
    value: Mapping[str, Sequence[SliceScalar]], name: str
) -> Mapping[str, Tuple[SliceScalar, ...]]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a field-to-values object")
    result: Dict[str, Tuple[SliceScalar, ...]] = {}
    for raw_field, raw_values in value.items():
        field_name = _text(raw_field, f"{name} field")
        if isinstance(raw_values, (str, bytes)) or not isinstance(
            raw_values, Sequence
        ):
            raise ValueError(f"{name}[{field_name!r}] must be an array")
        values = tuple(
            _json_scalar(item, f"{name}[{field_name!r}]") for item in raw_values
        )
        if not values:
            raise ValueError(f"{name}[{field_name!r}] must contain a value")
        encoded = tuple(_canonical_json(item) for item in values)
        if len(encoded) != len(set(encoded)):
            raise ValueError(f"{name}[{field_name!r}] values must be unique")
        result[field_name] = values
    return MappingProxyType(dict(sorted(result.items())))


def _timestamp_key(value: SliceBoundary, name: str) -> Tuple[int, Decimal]:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a numeric or timezone-qualified timestamp")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return (0, Decimal(str(value)))
    text = _text(value, name)
    try:
        numeric = Decimal(text)
    except InvalidOperation:
        pass
    else:
        if not numeric.is_finite():
            raise ValueError(f"{name} must be finite")
        return (0, numeric)
    iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError as error:
        raise ValueError(f"{name} is not a supported timestamp") from error
    if parsed.tzinfo is None:
        raise ValueError(f"{name} ISO timestamp must include a timezone")
    utc = parsed.astimezone(timezone.utc)
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    delta = utc - epoch
    seconds = (
        Decimal(delta.days * 86400 + delta.seconds)
        + Decimal(delta.microseconds) / Decimal(1_000_000)
    )
    return (1, seconds)


@dataclass(frozen=True)
class DatasetSlice:
    """Exact caller-owned event slice; ranges use ``[start, end)``."""

    start: Optional[SliceBoundary] = None
    end: Optional[SliceBoundary] = None
    include: Mapping[str, Sequence[SliceScalar]] = field(default_factory=dict)
    exclude: Mapping[str, Sequence[SliceScalar]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.start is not None:
            _timestamp_key(self.start, "slice start")
        if self.end is not None:
            _timestamp_key(self.end, "slice end")
        include = _normalize_filter(self.include, "include")
        exclude = _normalize_filter(self.exclude, "exclude")
        for field_name in set(include).intersection(exclude):
            left = {_canonical_json(value) for value in include[field_name]}
            right = {_canonical_json(value) for value in exclude[field_name]}
            if left.intersection(right):
                raise ValueError(
                    f"slice value is both included and excluded for {field_name!r}"
                )
        if self.start is not None and self.end is not None:
            start_key = _timestamp_key(self.start, "slice start")
            end_key = _timestamp_key(self.end, "slice end")
            if start_key[0] != end_key[0]:
                raise ValueError("slice start and end use incompatible timestamp kinds")
            if start_key >= end_key:
                raise ValueError("slice start must precede slice end")
        object.__setattr__(self, "include", include)
        object.__setattr__(self, "exclude", exclude)

    def to_dict(self) -> Dict[str, object]:
        return {
            "start": self.start,
            "end": self.end,
            "range_semantics": "start_inclusive_end_exclusive",
            "include": {
                key: list(values) for key, values in sorted(self.include.items())
            },
            "exclude": {
                key: list(values) for key, values in sorted(self.exclude.items())
            },
        }

    @property
    def slice_sha256(self) -> str:
        return _canonical_sha256(self.to_dict())

    def validate_for(self, release: DatasetReleaseConfig) -> None:
        selected = set(self.include).union(self.exclude)
        unsupported = selected.difference(release.slice_fields)
        if unsupported:
            raise ValueError(
                f"slice uses fields outside the release contract: {sorted(unsupported)}"
            )

    def selects(self, context: Mapping[str, SliceScalar]) -> bool:
        timestamp = context.get("timestamp")
        if self.start is not None or self.end is not None:
            if timestamp is None or isinstance(timestamp, bool):
                raise ValueError("range slicing requires a timestamp on every event")
            key = _timestamp_key(timestamp, "event timestamp")
            if self.start is not None:
                start_key = _timestamp_key(self.start, "slice start")
                if key[0] != start_key[0]:
                    raise ValueError("event and slice timestamps use incompatible kinds")
                if key < start_key:
                    return False
            if self.end is not None:
                end_key = _timestamp_key(self.end, "slice end")
                if key[0] != end_key[0]:
                    raise ValueError("event and slice timestamps use incompatible kinds")
                if key >= end_key:
                    return False
        for field_name, allowed in self.include.items():
            if field_name not in context:
                raise ValueError(f"event omits configured slice field {field_name!r}")
            encoded = _canonical_json(context[field_name])
            if encoded not in {_canonical_json(value) for value in allowed}:
                return False
        for field_name, denied in self.exclude.items():
            if field_name not in context:
                raise ValueError(f"event omits configured slice field {field_name!r}")
            encoded = _canonical_json(context[field_name])
            if encoded in {_canonical_json(value) for value in denied}:
                return False
        return True


@dataclass(frozen=True)
class SourceFileDigest:
    path: str
    bytes: int
    sha256: str

    def __post_init__(self) -> None:
        relative = Path(self.path)
        if (
            not isinstance(self.path, str)
            or not self.path
            or relative.is_absolute()
            or ".." in relative.parts
        ):
            raise ValueError("source digest path must be a safe relative path")
        if isinstance(self.bytes, bool) or not isinstance(self.bytes, int) or self.bytes < 0:
            raise ValueError("source digest bytes must be a non-negative integer")
        if not isinstance(self.sha256, str) or not _SHA256.fullmatch(self.sha256):
            raise ValueError("source digest sha256 must be lowercase SHA-256")

    def to_dict(self) -> Dict[str, object]:
        return {"path": self.path, "bytes": self.bytes, "sha256": self.sha256}


@dataclass(frozen=True)
class ReleaseIngestionManifest:
    dataset_id: str
    parser: str
    schema: str
    namespace: str
    registry_sha256: str
    dataset_config_sha256: str
    slice_sha256: str
    source_set_sha256: str
    source_files: Tuple[SourceFileDigest, ...]
    source_record_count: int
    entity_record_count: int
    event_record_count: int
    non_edge_event_count: int
    candidate_event_count: int
    filtered_event_count: int
    event_count: int
    canonical_events_sha256: str

    SCHEMA_VERSION = "attackweaver.release-ingestion.v1"

    def __post_init__(self) -> None:
        for name in ("dataset_id", "parser", "schema", "namespace"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        for name in (
            "registry_sha256",
            "dataset_config_sha256",
            "slice_sha256",
            "source_set_sha256",
            "canonical_events_sha256",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not _SHA256.fullmatch(value):
                raise ValueError(f"{name} must be lowercase SHA-256")
        sources = tuple(self.source_files)
        if not sources or tuple(sorted(item.path for item in sources)) != tuple(
            item.path for item in sources
        ):
            raise ValueError("source_files must be non-empty and path-sorted")
        if len({item.path for item in sources}) != len(sources):
            raise ValueError("source file paths must be unique")
        if _canonical_sha256([item.to_dict() for item in sources]) != (
            self.source_set_sha256
        ):
            raise ValueError("source_set_sha256 does not bind source_files")
        for name in (
            "source_record_count",
            "entity_record_count",
            "event_record_count",
            "non_edge_event_count",
            "candidate_event_count",
            "filtered_event_count",
            "event_count",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.candidate_event_count != self.filtered_event_count + self.event_count:
            raise ValueError("candidate event accounting is inconsistent")
        object.__setattr__(self, "source_files", sources)

    def _unsigned_dict(self) -> Dict[str, object]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "dataset_id": self.dataset_id,
            "parser": self.parser,
            "schema": self.schema,
            "namespace": self.namespace,
            "registry_sha256": self.registry_sha256,
            "dataset_config_sha256": self.dataset_config_sha256,
            "slice_sha256": self.slice_sha256,
            "source_set_sha256": self.source_set_sha256,
            "source_files": [item.to_dict() for item in self.source_files],
            "source_record_count": self.source_record_count,
            "entity_record_count": self.entity_record_count,
            "event_record_count": self.event_record_count,
            "non_edge_event_count": self.non_edge_event_count,
            "candidate_event_count": self.candidate_event_count,
            "filtered_event_count": self.filtered_event_count,
            "event_count": self.event_count,
            "canonical_events_sha256": self.canonical_events_sha256,
        }

    @property
    def manifest_sha256(self) -> str:
        return _canonical_sha256(self._unsigned_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._unsigned_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload


@dataclass(frozen=True)
class ReleaseIngestionArtifact:
    events: Tuple[IdentifiedAuditEvent, ...]
    manifest: ReleaseIngestionManifest

    def __post_init__(self) -> None:
        events = tuple(self.events)
        if len(events) != self.manifest.event_count:
            raise ValueError("artifact event count differs from its manifest")
        event_ids = tuple(item.event_id for item in events)
        if len(event_ids) != len(set(event_ids)):
            raise ValueError("artifact event IDs must be unique")
        if hashlib.sha256(_canonical_event_jsonl(events)).hexdigest() != (
            self.manifest.canonical_events_sha256
        ):
            raise ValueError("artifact events differ from their manifest digest")
        object.__setattr__(self, "events", events)

    def write(self, event_path: PathLike, manifest_path: PathLike) -> None:
        """Atomically write canonical event JSONL and its signed manifest."""

        events = _canonical_event_jsonl(self.events)
        if hashlib.sha256(events).hexdigest() != self.manifest.canonical_events_sha256:
            raise ValueError("canonical event bytes differ from the manifest")
        manifest = json.dumps(
            self.manifest.to_dict(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8") + b"\n"
        _atomic_write(Path(event_path), events)
        _atomic_write(Path(manifest_path), manifest)


@dataclass(frozen=True)
class _ResolvedSource:
    path: Path
    digest: SourceFileDigest


@dataclass
class _ParseResult:
    events: Tuple[IdentifiedAuditEvent, ...]
    source_record_count: int
    entity_record_count: int
    event_record_count: int
    non_edge_event_count: int
    candidate_event_count: int
    filtered_event_count: int


@dataclass(frozen=True)
class _RawRecord:
    source: _ResolvedSource
    physical_number: int
    global_number: int
    value: Mapping[str, Any]


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _event_row(item: IdentifiedAuditEvent) -> Dict[str, object]:
    """Serialize the exact event schema consumed by ``pipeline.py``.

    Physical/global record provenance remains bound by ``event_id`` and the
    ingestion manifest; the event JSONL itself is accepted directly by the
    existing ``build-graph``/``hunt`` loaders.
    """

    event = item.event
    return {
        "event_id": item.event_id,
        "actor_id": event.actor_id,
        "actor_type": canonical_entity_type(event.actor_type).value,
        "object_id": event.object_id,
        "object_type": canonical_entity_type(event.object_type).value,
        "relation": canonical_relation(event.relation),
        "timestamp": event.timestamp,
        "namespace": event.namespace,
    }


def _canonical_event_jsonl(events: Iterable[IdentifiedAuditEvent]) -> bytes:
    return b"".join(_canonical_json(_event_row(item)) + b"\n" for item in events)


def _resolve_sources(
    release: DatasetReleaseConfig,
    source_files: Sequence[PathLike],
    source_root: Optional[PathLike],
) -> Tuple[_ResolvedSource, ...]:
    if isinstance(source_files, (str, bytes, Path)):
        raise TypeError("source_files must be an explicit sequence of paths")
    paths = tuple(Path(item).expanduser().resolve(strict=True) for item in source_files)
    if not paths:
        raise ValueError("source_files must contain at least one exact path")
    if any(not path.is_file() for path in paths):
        raise ValueError("every source path must identify a regular file")
    if len(paths) != len(set(paths)):
        raise ValueError("source_files must not contain duplicates")
    if source_root is None:
        root = Path(os.path.commonpath([str(path.parent) for path in paths]))
    else:
        root = Path(source_root).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ValueError("source_root must be a directory")
    resolved = []
    for path in paths:
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError as error:
            raise ValueError("every source file must be contained by source_root") from error
        if path.suffix.lower() not in release.file_suffixes:
            raise ValueError(
                f"source file {relative!r} does not match release suffixes"
            )
        resolved.append(
            _ResolvedSource(
                path=path,
                digest=SourceFileDigest(
                    path=relative,
                    bytes=path.stat().st_size,
                    sha256=_file_sha256(path),
                ),
            )
        )
    return tuple(sorted(resolved, key=lambda item: item.digest.path))


def _verify_source_bytes(sources: Sequence[_ResolvedSource]) -> None:
    for source in sources:
        if source.path.stat().st_size != source.digest.bytes or _file_sha256(
            source.path
        ) != source.digest.sha256:
            raise RuntimeError(
                f"source file changed during ingestion: {source.digest.path}"
            )


def _iter_jsonl_records(sources: Sequence[_ResolvedSource]) -> Iterator[_RawRecord]:
    global_number = 0
    for source in sources:
        with source.path.open("r", encoding="utf-8-sig", newline="") as handle:
            for physical_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                global_number += 1
                try:
                    value = json.loads(
                        line,
                        object_pairs_hook=_unique_json_object,
                        parse_constant=lambda constant: (_ for _ in ()).throw(
                            ValueError(f"non-finite JSON constant {constant}")
                        ),
                    )
                except (json.JSONDecodeError, ValueError) as error:
                    raise ValueError(
                        f"invalid JSON in {source.digest.path} at line {physical_number}"
                    ) from error
                if not isinstance(value, Mapping):
                    raise ValueError(
                        f"JSONL record in {source.digest.path} at line "
                        f"{physical_number} must be an object"
                    )
                yield _RawRecord(source, physical_number, global_number, value)


def _unwrap_avro_scalar(value: Any, name: str) -> Optional[SliceScalar]:
    current = value
    while isinstance(current, Mapping):
        if len(current) != 1:
            raise ValueError(f"{name} Avro union must contain exactly one branch")
        branch, current = next(iter(current.items()))
        if branch == "null" and current is None:
            return None
    return _json_scalar(current, name)


def _required_scalar(value: Any, name: str) -> Union[bool, int, float, str]:
    scalar = _unwrap_avro_scalar(value, name)
    if scalar is None or isinstance(scalar, str) and not scalar.strip():
        raise ValueError(f"{name} must be a non-empty scalar")
    return scalar


def _uuid_reference(value: Any, name: str) -> Optional[str]:
    scalar = _unwrap_avro_scalar(value, name)
    if scalar is None:
        return None
    if isinstance(scalar, bool) or not isinstance(scalar, (str, int)):
        raise ValueError(f"{name} UUID must be text or integer")
    return _text(str(scalar), name)


def _cdm_datum(
    record: _RawRecord, release: DatasetReleaseConfig
) -> Tuple[str, Mapping[str, Any]]:
    datum = record.value.get("datum")
    if not isinstance(datum, Mapping) or len(datum) != 1:
        raise ValueError(
            f"CDM datum in {record.source.digest.path} at line "
            f"{record.physical_number} must contain exactly one Avro union branch"
        )
    qualified_name, value = next(iter(datum.items()))
    prefix = f"com.bbn.tc.schema.avro.{release.schema}."
    if not isinstance(qualified_name, str) or not qualified_name.startswith(prefix):
        raise ValueError(
            f"CDM datum uses a schema branch outside {release.schema!r}"
        )
    if not isinstance(value, Mapping):
        raise ValueError("CDM Avro record branch must contain an object")
    return qualified_name[len(prefix) :], value


def _cdm_entity_type(record_type: str, value: Mapping[str, Any]) -> Optional[EntityType]:
    if record_type == "Subject":
        return EntityType.PROCESS
    if record_type in {"FileObject", "RegistryKeyObject"}:
        return EntityType.FILE
    if record_type in {
        "NetFlowObject",
        "IpcObject",
        "UnnamedPipeObject",
        "PacketSocketObject",
        "SrcSinkObject",
    }:
        return EntityType.SOCKET
    if record_type.endswith("Object") or record_type in {"Host", "Principal"}:
        raw_type = value.get("type", record_type)
        scalar = _unwrap_avro_scalar(raw_type, f"{record_type}.type")
        result = canonical_entity_type(record_type if scalar is None else scalar)
        return result
    return None


def _stable_event_id(
    release: DatasetReleaseConfig,
    record: _RawRecord,
    object_slot: str,
    native_event_id: Optional[SliceScalar],
    actor_id: str,
    object_id: str,
    action: str,
    timestamp: SliceBoundary,
) -> str:
    identity = {
        "dataset_id": release.dataset_id,
        "source_path": record.source.digest.path,
        "source_record_number": record.physical_number,
        "object_slot": object_slot,
        "native_event_id": native_event_id,
        "actor_id": actor_id,
        "object_id": object_id,
        "action": action,
        "timestamp": timestamp,
    }
    return f"aw:{release.dataset_id}:{_canonical_sha256(identity)}"


def _context(
    record: _RawRecord,
    *,
    timestamp: SliceBoundary,
    action: str,
    actor_id: str,
    actor_type: EntityType,
    object_id: str,
    object_type: EntityType,
    extras: Optional[Mapping[str, SliceScalar]] = None,
) -> Dict[str, SliceScalar]:
    result: Dict[str, SliceScalar] = {
        "source_path": record.source.digest.path,
        "source_record_number": record.physical_number,
        "timestamp": timestamp,
        "action": action,
        "actor_id": actor_id,
        "actor_type": actor_type.value,
        "object_id": object_id,
        "object_type": object_type.value,
    }
    if extras:
        result.update(extras)
    return result


def _append_candidate(
    events: MutableMapping[str, IdentifiedAuditEvent],
    selected_slice: DatasetSlice,
    context: Mapping[str, SliceScalar],
    identified: IdentifiedAuditEvent,
) -> bool:
    if not selected_slice.selects(context):
        return False
    if identified.event_id in events:
        raise ValueError(f"stable event ID collision: {identified.event_id}")
    events[identified.event_id] = identified
    return True


def _parse_cdm(
    release: DatasetReleaseConfig,
    sources: Sequence[_ResolvedSource],
    selected_slice: DatasetSlice,
) -> _ParseResult:
    entity_types: Dict[str, EntityType] = {}
    source_record_count = 0
    entity_record_count = 0
    for record in _iter_jsonl_records(sources):
        source_record_count += 1
        record_type, value = _cdm_datum(record, release)
        entity_type = _cdm_entity_type(record_type, value)
        if entity_type is None:
            continue
        if "uuid" not in value:
            raise ValueError(f"CDM {record_type} record omits uuid")
        uuid = _uuid_reference(value["uuid"], f"{record_type}.uuid")
        if uuid is None:
            raise ValueError(f"CDM {record_type} uuid cannot be null")
        prior = entity_types.get(uuid)
        if prior is not None and prior is not entity_type:
            raise ValueError(f"CDM UUID {uuid!r} has conflicting entity types")
        entity_types[uuid] = entity_type
        entity_record_count += 1
    if not entity_types:
        raise ValueError("CDM source contains no typed UUID entity records")
    _verify_source_bytes(sources)

    events: Dict[str, IdentifiedAuditEvent] = {}
    event_records = 0
    non_edge_records = 0
    candidates = 0
    filtered = 0
    for record in _iter_jsonl_records(sources):
        record_type, value = _cdm_datum(record, release)
        if record_type != "Event":
            continue
        event_records += 1
        if "subject" not in value or "type" not in value or "timestampNanos" not in value:
            raise ValueError("CDM Event omits subject, type, or timestampNanos")
        actor_id = _uuid_reference(value["subject"], "Event.subject")
        if actor_id is None:
            raise ValueError("CDM Event subject cannot be null")
        if actor_id not in entity_types:
            raise ValueError(f"CDM Event references unknown subject UUID {actor_id!r}")
        actor_type = entity_types[actor_id]
        action_value = _required_scalar(value["type"], "Event.type")
        if not isinstance(action_value, str):
            raise ValueError("CDM Event.type must be text")
        action = canonical_relation(action_value)
        raw_timestamp = _required_scalar(value["timestampNanos"], "Event.timestampNanos")
        if isinstance(raw_timestamp, bool) or not isinstance(raw_timestamp, int):
            raise ValueError("CDM timestampNanos must be an integer")
        if raw_timestamp < 0:
            raise ValueError("CDM timestampNanos must be non-negative")
        timestamp: SliceBoundary = raw_timestamp
        native_id = (
            _uuid_reference(value["uuid"], "Event.uuid") if "uuid" in value else None
        )
        host_id = (
            _uuid_reference(value["hostId"], "Event.hostId")
            if "hostId" in value
            else None
        )
        sequence = (
            _unwrap_avro_scalar(value["sequence"], "Event.sequence")
            if "sequence" in value
            else None
        )
        if isinstance(sequence, bool):
            raise ValueError("CDM Event.sequence cannot be boolean")
        targets = []
        for field_name in ("predicateObject", "predicateObject2"):
            if field_name not in value:
                continue
            object_id = _uuid_reference(value[field_name], f"Event.{field_name}")
            if object_id is not None:
                targets.append((field_name, object_id))
        if not targets:
            non_edge_records += 1
            continue
        for object_slot, object_id in targets:
            if object_id not in entity_types:
                raise ValueError(
                    f"CDM Event references unknown object UUID {object_id!r}"
                )
            object_type = entity_types[object_id]
            event_id = _stable_event_id(
                release,
                record,
                object_slot,
                native_id,
                actor_id,
                object_id,
                action,
                timestamp,
            )
            identified = IdentifiedAuditEvent(
                event_id=event_id,
                event=AuditEvent(
                    actor_id=actor_id,
                    actor_type=actor_type,
                    object_id=object_id,
                    object_type=object_type,
                    relation=action,
                    timestamp=timestamp,
                    namespace=release.namespace,
                ),
                source_record_number=record.global_number,
            )
            context = _context(
                record,
                timestamp=timestamp,
                action=action,
                actor_id=actor_id,
                actor_type=actor_type,
                object_id=object_id,
                object_type=object_type,
                extras={
                    "object_slot": object_slot,
                    "native_event_id": native_id,
                    "host_id": host_id,
                    "sequence": sequence,
                },
            )
            candidates += 1
            if not _append_candidate(events, selected_slice, context, identified):
                filtered += 1
    if event_records == 0:
        raise ValueError("CDM source contains no Event records")
    return _ParseResult(
        events=tuple(events.values()),
        source_record_count=source_record_count,
        entity_record_count=entity_record_count,
        event_record_count=event_records,
        non_edge_event_count=non_edge_records,
        candidate_event_count=candidates,
        filtered_event_count=filtered,
    )


def _iter_optc_records(sources: Sequence[_ResolvedSource]) -> Iterator[_RawRecord]:
    global_number = 0
    for source in sources:
        if source.path.suffix.lower() != ".csv":
            for raw in _iter_jsonl_records((source,)):
                global_number += 1
                yield replace(raw, global_number=global_number)
            continue
        with source.path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if reader.fieldnames is None or any(
                name is None or not name.strip() for name in reader.fieldnames
            ):
                raise ValueError("OpTC CSV must contain a non-empty header")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError("OpTC CSV header fields must be unique")
            for physical_number, row in enumerate(reader, start=1):
                if None in row:
                    raise ValueError(
                        f"OpTC CSV record {physical_number} has extra columns"
                    )
                global_number += 1
                yield _RawRecord(source, physical_number, global_number, row)


def _optc_value(record: Mapping[str, Any], key: str) -> Union[bool, int, float, str]:
    if key not in record:
        raise ValueError(f"OpTC record omits {key!r}")
    value = _required_scalar(record[key], f"OpTC.{key}")
    return value


def _optc_identifier(record: Mapping[str, Any], key: str) -> str:
    value = _optc_value(record, key)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"OpTC.{key} identifier must be text or integer")
    return _text(str(value), f"OpTC.{key}")


def _optc_symbol(record: Mapping[str, Any], key: str) -> Union[str, int]:
    value = _optc_value(record, key)
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"OpTC.{key} must be a symbolic or integer value")
    return value


def _parse_optc(
    release: DatasetReleaseConfig,
    sources: Sequence[_ResolvedSource],
    selected_slice: DatasetSlice,
) -> _ParseResult:
    events: Dict[str, IdentifiedAuditEvent] = {}
    candidates = 0
    filtered = 0
    source_records = 0
    for record in _iter_optc_records(sources):
        source_records += 1
        actor_id = _optc_identifier(record.value, "actorID")
        object_id = _optc_identifier(record.value, "objectID")
        actor_type = canonical_entity_type(_optc_symbol(record.value, "actor_type"))
        object_type = canonical_entity_type(_optc_symbol(record.value, "object"))
        action_value = _optc_symbol(record.value, "action")
        if not isinstance(action_value, str):
            raise ValueError("OpTC.action must be text")
        action = canonical_relation(action_value)
        timestamp = _optc_value(record.value, "timestamp")
        if isinstance(timestamp, bool):
            raise ValueError("OpTC timestamp cannot be boolean")
        _timestamp_key(timestamp, "OpTC.timestamp")
        native_id = (
            _unwrap_avro_scalar(record.value["id"], "OpTC.id")
            if "id" in record.value and record.value["id"] not in (None, "")
            else None
        )
        hostname = (
            _unwrap_avro_scalar(record.value["hostname"], "OpTC.hostname")
            if "hostname" in record.value and record.value["hostname"] not in (None, "")
            else None
        )
        event_id = _stable_event_id(
            release,
            record,
            "objectID",
            native_id,
            actor_id,
            object_id,
            action,
            timestamp,
        )
        identified = IdentifiedAuditEvent(
            event_id=event_id,
            event=AuditEvent(
                actor_id=actor_id,
                actor_type=actor_type,
                object_id=object_id,
                object_type=object_type,
                relation=action,
                timestamp=timestamp,
                namespace=release.namespace,
            ),
            source_record_number=record.global_number,
        )
        context = _context(
            record,
            timestamp=timestamp,
            action=action,
            actor_id=actor_id,
            actor_type=actor_type,
            object_id=object_id,
            object_type=object_type,
            extras={"native_event_id": native_id, "hostname": hostname},
        )
        candidates += 1
        if not _append_candidate(events, selected_slice, context, identified):
            filtered += 1
    if source_records == 0:
        raise ValueError("OpTC source contains no audit records")
    return _ParseResult(
        events=tuple(events.values()),
        source_record_count=source_records,
        entity_record_count=0,
        event_record_count=source_records,
        non_edge_event_count=0,
        candidate_event_count=candidates,
        filtered_event_count=filtered,
    )


def _strip_dot_comments(text: str) -> str:
    output = []
    index = 0
    quoted = False
    escaped = False
    line_comment = False
    block_comment = False
    while index < len(text):
        char = text[index]
        following = text[index + 1] if index + 1 < len(text) else ""
        if line_comment:
            if char == "\n":
                line_comment = False
                output.append(char)
            index += 1
            continue
        if block_comment:
            if char == "*" and following == "/":
                block_comment = False
                index += 2
            else:
                index += 1
            continue
        if quoted:
            output.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            index += 1
            continue
        if char == '"':
            quoted = True
            output.append(char)
            index += 1
            continue
        if char == "/" and following == "/":
            line_comment = True
            index += 2
            continue
        if char == "/" and following == "*":
            block_comment = True
            index += 2
            continue
        if char == "#":
            line_comment = True
            index += 1
            continue
        output.append(char)
        index += 1
    if quoted or block_comment:
        raise ValueError("unterminated quoted string or comment in DOT source")
    return "".join(output)


def _split_dot_statements(content: str) -> Tuple[str, ...]:
    stripped = _strip_dot_comments(content)
    header = re.match(
        r"\s*(?:strict\s+)?digraph(?:\s+(?:\"(?:\\.|[^\"])*\"|[^\s{]+))?\s*\{",
        stripped,
        flags=re.IGNORECASE,
    )
    if header is None:
        raise ValueError("ATLAS DOT source must start with a digraph declaration")
    body = stripped[header.end() :]
    closing = body.rfind("}")
    if closing < 0 or body[closing + 1 :].strip():
        raise ValueError("ATLAS DOT source has an invalid closing brace")
    body = body[:closing]
    statements = []
    current = []
    quoted = False
    escaped = False
    bracket_depth = 0
    for char in body:
        if quoted:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
            current.append(char)
        elif char == "[":
            bracket_depth += 1
            current.append(char)
        elif char == "]":
            bracket_depth -= 1
            if bracket_depth < 0:
                raise ValueError("ATLAS DOT source has unmatched brackets")
            current.append(char)
        elif char == ";" and bracket_depth == 0:
            statement = "".join(current).strip()
            if statement:
                statements.append(statement)
            current = []
        else:
            current.append(char)
    remainder = "".join(current).strip()
    if remainder:
        statements.append(remainder)
    if quoted or bracket_depth != 0:
        raise ValueError("ATLAS DOT source has an unterminated string or attribute list")
    return tuple(statements)


# ATLAS uses quoted paths as well as bare UUID/IP/path-like identifiers.  DOT
# permits a narrower formal bare-ID grammar, but accepting its punctuation in
# this position is deterministic and matches the release exporter without
# weakening statement or attribute validation.
_DOT_ID = r'(?:"(?:\\.|[^"\\])*"|[^\s\[\];{}]+)'
_DOT_EDGE = re.compile(
    rf"^\s*(?P<source>{_DOT_ID})\s*->\s*(?P<target>{_DOT_ID})\s*\[(?P<attrs>.*)\]\s*$",
    flags=re.DOTALL,
)
_DOT_NODE = re.compile(
    rf"^\s*(?P<node>{_DOT_ID})\s*\[(?P<attrs>.*)\]\s*$",
    flags=re.DOTALL,
)
_DOT_ATTR = re.compile(
    r"\s*,?\s*(?P<key>[A-Za-z_][A-Za-z0-9_.:-]*)\s*=\s*"
    r'(?P<value>"(?:\\.|[^"\\])*"|[^,\s\]]+)',
    flags=re.DOTALL,
)


def _dot_unquote(token: str) -> str:
    token = token.strip()
    if not token.startswith('"'):
        return _text(token, "DOT identifier/value")
    if len(token) < 2 or not token.endswith('"'):
        raise ValueError("invalid quoted DOT identifier/value")
    # DOT escStrings are not JSON strings: Graphviz accepts sequences such as
    # ``\N`` and ``\l`` and Windows-path backslashes.  Decode only quote and
    # backslash escapes that affect identity, preserve all other sequences,
    # and remove DOT's escaped physical newline continuation.
    inner = token[1:-1]
    output = []
    index = 0
    while index < len(inner):
        char = inner[index]
        if char != "\\":
            output.append(char)
            index += 1
            continue
        if index + 1 >= len(inner):
            raise ValueError("quoted DOT identifier/value ends with a backslash")
        following = inner[index + 1]
        if following in {'"', "\\"}:
            output.append(following)
        elif following == "\n":
            pass
        elif following == "\r" and index + 2 < len(inner) and inner[index + 2] == "\n":
            index += 1
        else:
            output.extend(("\\", following))
        index += 2
    return _text("".join(output), "DOT identifier/value")


def _dot_attributes(text: str) -> Mapping[str, str]:
    position = 0
    result: Dict[str, str] = {}
    while position < len(text):
        match = _DOT_ATTR.match(text, position)
        if match is None:
            if not text[position:].strip(" ,\t\r\n"):
                break
            raise ValueError(f"invalid DOT attribute near {text[position:position + 24]!r}")
        key = match.group("key")
        if key in result:
            raise ValueError(f"duplicate DOT attribute {key!r}")
        result[key] = _dot_unquote(match.group("value"))
        position = match.end()
    return MappingProxyType(result)


@dataclass(frozen=True)
class _DotStatement:
    source: _ResolvedSource
    physical_number: int
    global_number: int
    kind: str
    left: str
    right: Optional[str]
    attributes: Mapping[str, str]


def _iter_dot_statements(sources: Sequence[_ResolvedSource]) -> Iterator[_DotStatement]:
    global_number = 0
    for source in sources:
        try:
            content = source.path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(f"ATLAS DOT source is not UTF-8: {source.digest.path}") from error
        for physical_number, raw in enumerate(_split_dot_statements(content), start=1):
            if re.fullmatch(r"\s*(?:graph|node|edge)\s*\[.*\]\s*", raw, re.DOTALL | re.IGNORECASE):
                continue
            if re.fullmatch(r"\s*[A-Za-z_][A-Za-z0-9_]*\s*=\s*.+", raw, re.DOTALL):
                continue
            edge = _DOT_EDGE.fullmatch(raw)
            if edge is not None:
                global_number += 1
                yield _DotStatement(
                    source,
                    physical_number,
                    global_number,
                    "edge",
                    _dot_unquote(edge.group("source")),
                    _dot_unquote(edge.group("target")),
                    _dot_attributes(edge.group("attrs")),
                )
                continue
            node = _DOT_NODE.fullmatch(raw)
            if node is not None:
                global_number += 1
                yield _DotStatement(
                    source,
                    physical_number,
                    global_number,
                    "node",
                    _dot_unquote(node.group("node")),
                    None,
                    _dot_attributes(node.group("attrs")),
                )
                continue
            raise ValueError(
                f"unsupported ATLAS DOT statement {physical_number} in "
                f"{source.digest.path}"
            )


def _dot_timestamp(value: str) -> SliceBoundary:
    if re.fullmatch(r"-?[0-9]+", value):
        result = int(value)
    else:
        result = value
    _timestamp_key(result, "ATLAS edge timestamp")
    return result


def _parse_atlas(
    release: DatasetReleaseConfig,
    sources: Sequence[_ResolvedSource],
    selected_slice: DatasetSlice,
) -> _ParseResult:
    node_types: Dict[str, EntityType] = {}
    source_record_count = 0
    entity_records = 0
    for statement in _iter_dot_statements(sources):
        source_record_count += 1
        if statement.kind != "node":
            continue
        if "type" not in statement.attributes:
            raise ValueError(f"ATLAS node {statement.left!r} omits type")
        node_type = canonical_entity_type(statement.attributes["type"])
        prior = node_types.get(statement.left)
        if prior is not None and prior is not node_type:
            raise ValueError(f"ATLAS node {statement.left!r} has conflicting types")
        node_types[statement.left] = node_type
        entity_records += 1
    if not node_types:
        raise ValueError("ATLAS source contains no typed nodes")
    _verify_source_bytes(sources)

    events: Dict[str, IdentifiedAuditEvent] = {}
    event_records = 0
    candidates = 0
    filtered = 0
    for statement in _iter_dot_statements(sources):
        if statement.kind != "edge":
            continue
        event_records += 1
        assert statement.right is not None
        if statement.left not in node_types or statement.right not in node_types:
            raise ValueError("ATLAS edge references a node without a typed definition")
        if "type" not in statement.attributes or "timestamp" not in statement.attributes:
            raise ValueError("ATLAS edge omits type or timestamp")
        actor_id = statement.left
        object_id = statement.right
        actor_type = node_types[actor_id]
        object_type = node_types[object_id]
        action = canonical_relation(statement.attributes["type"])
        timestamp = _dot_timestamp(statement.attributes["timestamp"])
        raw_record = _RawRecord(
            statement.source,
            statement.physical_number,
            statement.global_number,
            {},
        )
        event_id = _stable_event_id(
            release,
            raw_record,
            "edge",
            None,
            actor_id,
            object_id,
            action,
            timestamp,
        )
        identified = IdentifiedAuditEvent(
            event_id=event_id,
            event=AuditEvent(
                actor_id=actor_id,
                actor_type=actor_type,
                object_id=object_id,
                object_type=object_type,
                relation=action,
                timestamp=timestamp,
                namespace=release.namespace,
            ),
            source_record_number=statement.global_number,
        )
        context = _context(
            raw_record,
            timestamp=timestamp,
            action=action,
            actor_id=actor_id,
            actor_type=actor_type,
            object_id=object_id,
            object_type=object_type,
        )
        candidates += 1
        if not _append_candidate(events, selected_slice, context, identified):
            filtered += 1
    if event_records == 0:
        raise ValueError("ATLAS source contains no typed timestamped edges")
    return _ParseResult(
        events=tuple(events.values()),
        source_record_count=source_record_count,
        entity_record_count=entity_records,
        event_record_count=event_records,
        non_edge_event_count=0,
        candidate_event_count=candidates,
        filtered_event_count=filtered,
    )


def ingest_dataset_release(
    registry: DatasetReleaseRegistry,
    dataset_id: str,
    source_files: Sequence[PathLike],
    *,
    dataset_slice: Optional[DatasetSlice] = None,
    source_root: Optional[PathLike] = None,
) -> ReleaseIngestionArtifact:
    """Parse exact release files into paper-pipeline ``IdentifiedAuditEvent`` rows."""

    if not isinstance(registry, DatasetReleaseRegistry):
        raise TypeError("registry must be a DatasetReleaseRegistry")
    release = registry.dataset(dataset_id)
    selected_slice = dataset_slice or DatasetSlice()
    if not isinstance(selected_slice, DatasetSlice):
        raise TypeError("dataset_slice must be a DatasetSlice")
    selected_slice.validate_for(release)
    sources = _resolve_sources(release, source_files, source_root)
    if release.parser == "darpa_cdm_avro_jsonl":
        parsed = _parse_cdm(release, sources, selected_slice)
    elif release.parser == "optc_jsonl_csv":
        parsed = _parse_optc(release, sources, selected_slice)
    elif release.parser == "atlas_dot":
        parsed = _parse_atlas(release, sources, selected_slice)
    else:  # guarded by DatasetReleaseConfig
        raise AssertionError("unreachable release parser")
    _verify_source_bytes(sources)
    event_bytes = _canonical_event_jsonl(parsed.events)
    source_digests = tuple(source.digest for source in sources)
    source_set_sha256 = _canonical_sha256(
        [item.to_dict() for item in source_digests]
    )
    manifest = ReleaseIngestionManifest(
        dataset_id=release.dataset_id,
        parser=release.parser,
        schema=release.schema,
        namespace=release.namespace,
        registry_sha256=registry.registry_sha256,
        dataset_config_sha256=release.config_sha256,
        slice_sha256=selected_slice.slice_sha256,
        source_set_sha256=source_set_sha256,
        source_files=source_digests,
        source_record_count=parsed.source_record_count,
        entity_record_count=parsed.entity_record_count,
        event_record_count=parsed.event_record_count,
        non_edge_event_count=parsed.non_edge_event_count,
        candidate_event_count=parsed.candidate_event_count,
        filtered_event_count=parsed.filtered_event_count,
        event_count=len(parsed.events),
        canonical_events_sha256=hashlib.sha256(event_bytes).hexdigest(),
    )
    return ReleaseIngestionArtifact(parsed.events, manifest)


def ingest_dataset_release_to_files(
    registry: DatasetReleaseRegistry,
    dataset_id: str,
    source_files: Sequence[PathLike],
    event_path: PathLike,
    manifest_path: PathLike,
    *,
    dataset_slice: Optional[DatasetSlice] = None,
    source_root: Optional[PathLike] = None,
) -> ReleaseIngestionManifest:
    """Stream a release directly to canonical JSONL and a signed manifest.

    OpTC is the source used by the 10--60 GB RQ5 volume points.  Its parser,
    canonical serializer, digest, accounting, and duplicate-ID registry all
    operate incrementally here.  The ordinary in-memory API remains available
    to callers that need an inspectable ``ReleaseIngestionArtifact``.
    """

    if not isinstance(registry, DatasetReleaseRegistry):
        raise TypeError("registry must be a DatasetReleaseRegistry")
    release = registry.dataset(dataset_id)
    selected_slice = dataset_slice or DatasetSlice()
    if not isinstance(selected_slice, DatasetSlice):
        raise TypeError("dataset_slice must be a DatasetSlice")
    selected_slice.validate_for(release)
    output = Path(event_path)
    manifest_output = Path(manifest_path)
    if output.resolve() == manifest_output.resolve():
        raise ValueError("event and manifest output paths must differ")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    for target in (output, manifest_output):
        if target.is_symlink() or target.exists():
            raise FileExistsError(
                f"release output must be a fresh non-symlink path: {target}"
            )
    sources = _resolve_sources(release, source_files, source_root)
    source_paths = {item.path.resolve() for item in sources}
    if output.resolve() in source_paths or manifest_output.resolve() in source_paths:
        raise ValueError("release outputs cannot overwrite source files")

    # RQ5 uses OpTC.  Other release formats preserve their existing, fully
    # validated public API until a caller explicitly requests their artifact.
    if release.parser != "optc_jsonl_csv":
        artifact = ingest_dataset_release(
            registry,
            dataset_id,
            source_files,
            dataset_slice=selected_slice,
            source_root=source_root,
        )
        event_descriptor, event_stage_name = tempfile.mkstemp(
            prefix=f".{output.name}.", dir=str(output.parent)
        )
        os.close(event_descriptor)
        manifest_descriptor, manifest_stage_name = tempfile.mkstemp(
            prefix=f".{manifest_output.name}.", dir=str(manifest_output.parent)
        )
        os.close(manifest_descriptor)
        event_stage = Path(event_stage_name)
        manifest_stage = Path(manifest_stage_name)
        try:
            artifact.write(event_stage, manifest_stage)
            os.link(event_stage, output)
            try:
                os.link(manifest_stage, manifest_output)
            except BaseException:
                os.unlink(output)
                raise
        finally:
            for stage in (event_stage, manifest_stage):
                try:
                    os.unlink(stage)
                except FileNotFoundError:
                    pass
        return artifact.manifest

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=str(output.parent)
    )
    temporary = Path(temporary_name)
    id_descriptor, id_name = tempfile.mkstemp(
        prefix=f".{output.name}.ids.", dir=str(output.parent)
    )
    os.close(id_descriptor)
    id_path = Path(id_name)
    connection = sqlite3.connect(str(id_path))
    connection.execute("PRAGMA journal_mode=OFF")
    connection.execute("PRAGMA synchronous=OFF")
    connection.execute(
        "CREATE TABLE ids(event_id TEXT PRIMARY KEY) WITHOUT ROWID"
    )
    digest = hashlib.sha256()
    candidates = 0
    filtered = 0
    source_records = 0
    emitted = 0
    try:
        with os.fdopen(descriptor, "wb") as handle, connection:
            for record in _iter_optc_records(sources):
                source_records += 1
                actor_id = _optc_identifier(record.value, "actorID")
                object_id = _optc_identifier(record.value, "objectID")
                actor_type = canonical_entity_type(
                    _optc_symbol(record.value, "actor_type")
                )
                object_type = canonical_entity_type(
                    _optc_symbol(record.value, "object")
                )
                action_value = _optc_symbol(record.value, "action")
                if not isinstance(action_value, str):
                    raise ValueError("OpTC.action must be text")
                action = canonical_relation(action_value)
                timestamp = _optc_value(record.value, "timestamp")
                if isinstance(timestamp, bool):
                    raise ValueError("OpTC timestamp cannot be boolean")
                _timestamp_key(timestamp, "OpTC.timestamp")
                native_id = (
                    _unwrap_avro_scalar(record.value["id"], "OpTC.id")
                    if "id" in record.value
                    and record.value["id"] not in (None, "")
                    else None
                )
                hostname = (
                    _unwrap_avro_scalar(
                        record.value["hostname"], "OpTC.hostname"
                    )
                    if "hostname" in record.value
                    and record.value["hostname"] not in (None, "")
                    else None
                )
                event_id = _stable_event_id(
                    release,
                    record,
                    "objectID",
                    native_id,
                    actor_id,
                    object_id,
                    action,
                    timestamp,
                )
                identified = IdentifiedAuditEvent(
                    event_id=event_id,
                    event=AuditEvent(
                        actor_id=actor_id,
                        actor_type=actor_type,
                        object_id=object_id,
                        object_type=object_type,
                        relation=action,
                        timestamp=timestamp,
                        namespace=release.namespace,
                    ),
                    source_record_number=record.global_number,
                )
                context = _context(
                    record,
                    timestamp=timestamp,
                    action=action,
                    actor_id=actor_id,
                    actor_type=actor_type,
                    object_id=object_id,
                    object_type=object_type,
                    extras={"native_event_id": native_id, "hostname": hostname},
                )
                candidates += 1
                if not selected_slice.selects(context):
                    filtered += 1
                    continue
                try:
                    connection.execute(
                        "INSERT INTO ids(event_id) VALUES (?)", (event_id,)
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValueError(f"stable event ID collision: {event_id}") from exc
                row = _canonical_json(_event_row(identified)) + b"\n"
                handle.write(row)
                digest.update(row)
                emitted += 1
            if source_records == 0:
                raise ValueError("OpTC source contains no audit records")
            if emitted == 0:
                raise ValueError("selected release slice contains no audit events")
            handle.flush()
            os.fsync(handle.fileno())
        _verify_source_bytes(sources)
        source_digests = tuple(source.digest for source in sources)
        manifest = ReleaseIngestionManifest(
            dataset_id=release.dataset_id,
            parser=release.parser,
            schema=release.schema,
            namespace=release.namespace,
            registry_sha256=registry.registry_sha256,
            dataset_config_sha256=release.config_sha256,
            slice_sha256=selected_slice.slice_sha256,
            source_set_sha256=_canonical_sha256(
                [item.to_dict() for item in source_digests]
            ),
            source_files=source_digests,
            source_record_count=source_records,
            entity_record_count=0,
            event_record_count=source_records,
            non_edge_event_count=0,
            candidate_event_count=candidates,
            filtered_event_count=filtered,
            event_count=emitted,
            canonical_events_sha256=digest.hexdigest(),
        )
        manifest_bytes = json.dumps(
            manifest.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ).encode("utf-8") + b"\n"
        manifest_descriptor, manifest_stage_name = tempfile.mkstemp(
            prefix=f".{manifest_output.name}.", dir=str(manifest_output.parent)
        )
        manifest_stage = Path(manifest_stage_name)
        try:
            with os.fdopen(manifest_descriptor, "wb") as handle:
                handle.write(manifest_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.link(temporary, output)
            try:
                os.link(manifest_stage, manifest_output)
            except BaseException:
                os.unlink(output)
                raise
        finally:
            try:
                os.unlink(manifest_stage)
            except FileNotFoundError:
                pass
        os.unlink(temporary)
        return manifest
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    finally:
        connection.close()
        try:
            os.unlink(id_path)
        except FileNotFoundError:
            pass


def verify_release_ingestion_sources(
    artifact: ReleaseIngestionArtifact,
    registry: DatasetReleaseRegistry,
    source_files: Sequence[PathLike],
    *,
    dataset_slice: Optional[DatasetSlice] = None,
    source_root: Optional[PathLike] = None,
) -> None:
    """Re-hash all source/config/slice inputs and compare with an artifact."""

    release = registry.dataset(artifact.manifest.dataset_id)
    selected_slice = dataset_slice or DatasetSlice()
    selected_slice.validate_for(release)
    sources = _resolve_sources(release, source_files, source_root)
    observed = tuple(source.digest for source in sources)
    if observed != artifact.manifest.source_files:
        raise ValueError("release source files differ from the ingestion manifest")
    if _canonical_sha256([item.to_dict() for item in observed]) != (
        artifact.manifest.source_set_sha256
    ):
        raise ValueError("release source-set digest differs from the manifest")
    if registry.registry_sha256 != artifact.manifest.registry_sha256:
        raise ValueError("release registry differs from the ingestion manifest")
    if release.config_sha256 != artifact.manifest.dataset_config_sha256:
        raise ValueError("dataset release contract differs from the manifest")
    if selected_slice.slice_sha256 != artifact.manifest.slice_sha256:
        raise ValueError("dataset slice differs from the ingestion manifest")


def verify_canonical_event_jsonl(
    path: PathLike, manifest: ReleaseIngestionManifest
) -> None:
    """Verify byte-level and canonical-encoding integrity of a written event file."""

    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("canonical event JSONL must be a regular file")
    before = source.stat()
    digest = hashlib.sha256()
    row_count = 0
    validation_error: Optional[ValueError] = None
    with source.open("rb") as handle:
        for line_number, line in enumerate(handle, start=1):
            digest.update(line)
            if validation_error is not None:
                continue
            if line == b"\n" or not line.endswith(b"\n"):
                validation_error = ValueError(
                    "canonical event JSONL records must be non-empty and newline terminated"
                )
                continue
            encoded = line[:-1]
            try:
                value = json.loads(
                    encoded.decode("utf-8"),
                    object_pairs_hook=_unique_json_object,
                    parse_constant=lambda constant: (_ for _ in ()).throw(
                        ValueError(f"non-finite JSON constant {constant}")
                    ),
                )
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
                validation_error = ValueError(
                    f"invalid canonical event JSON at line {line_number}"
                )
                validation_error.__cause__ = error
                continue
            if not isinstance(value, Mapping):
                validation_error = ValueError(
                    "canonical event JSONL records must be objects"
                )
                continue
            if _canonical_json(value) + b"\n" != line:
                validation_error = ValueError(
                    "event JSONL does not use canonical encoding"
                )
                continue
            row_count += 1
    after = source.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise ValueError("canonical event JSONL changed while it was verified")
    if digest.hexdigest() != manifest.canonical_events_sha256:
        raise ValueError("canonical event JSONL digest differs from the manifest")
    if validation_error is not None:
        raise validation_error
    if row_count != manifest.event_count:
        raise ValueError("canonical event JSONL count differs from the manifest")


__all__ = [
    "DatasetReleaseConfig",
    "DatasetReleaseRegistry",
    "DatasetSlice",
    "PAPER_DATASET_IDS",
    "ReleaseIngestionArtifact",
    "ReleaseIngestionManifest",
    "SourceFileDigest",
    "ingest_dataset_release",
    "ingest_dataset_release_to_files",
    "load_dataset_release_registry",
    "verify_canonical_event_jsonl",
    "verify_release_ingestion_sources",
]
