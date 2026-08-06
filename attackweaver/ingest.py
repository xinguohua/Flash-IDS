"""Strict, auditable adapters for provenance audit-event datasets.

Concrete DARPA CDM, ATLAS, and OpTC releases expose several JSON/CSV
layouts.  The adapters therefore separate a dataset *preset* (namespace and
vocabulary) from explicit dotted field bindings supplied by the caller.  No
release-specific field layout is inferred from a filename.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field, fields as dataclass_fields, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Dict, Iterator, Mapping, Optional, Tuple, Union
import unicodedata

from .graph import AuditEvent, EntityType, Timestamp, canonical_entity_type, canonical_relation
from .query import canonical_json_sha256


def _nonempty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text")
    return value.strip()


def _strict_scalar(value: object, field_name: str) -> object:
    if value is None or isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return value
    raise ValueError(f"{field_name} must resolve to a JSON/CSV scalar")


def _field_value(record: Mapping[str, Any], dotted_path: str) -> Any:
    """Resolve a dotted path, preferring an exact flat CSV column name."""

    if dotted_path in record:
        return record[dotted_path]
    current: Any = record
    for component in dotted_path.split("."):
        if not isinstance(current, Mapping) or component not in current:
            raise KeyError(f"missing required dataset field {dotted_path!r}")
        current = current[component]
    return current


def _optional_field_value(
    record: Mapping[str, Any], dotted_path: Optional[str]
) -> Any:
    if dotted_path is None:
        return None
    return _field_value(record, dotted_path)


def _mapping_key(value: object) -> str:
    if value is None or isinstance(value, (dict, list, tuple, set, bool)):
        raise ValueError("mapped dataset values must be non-null scalars")
    return unicodedata.normalize("NFKC", str(value)).strip()


@dataclass(frozen=True)
class DatasetEventSchema:
    """Complete binding from one dataset record to :class:`AuditEvent`.

    Field paths are relative to ``record_path`` when it is set.  Mappings are
    fail-closed by default: every raw type and relation must be listed.  A
    caller can deliberately choose canonical fallbacks with the two
    ``allow_unmapped_*`` flags.
    """

    PRESET_NAMES: ClassVar[Tuple[str, ...]] = ("darpa_cdm", "atlas", "optc")

    event_id_field: str = "event_id"
    actor_id_field: str = "actor_id"
    actor_type_field: str = "actor_type"
    object_id_field: str = "object_id"
    object_type_field: str = "object_type"
    relation_field: str = "relation"
    timestamp_field: Optional[str] = "timestamp"
    namespace_field: Optional[str] = None
    fixed_namespace: Optional[str] = None
    record_path: Optional[str] = None
    type_mapping: Mapping[str, Union[EntityType, str, int]] = field(
        default_factory=dict
    )
    relation_mapping: Mapping[str, str] = field(default_factory=dict)
    allow_unmapped_types: bool = False
    allow_unmapped_relations: bool = False
    preset_name: str = "custom"

    def __post_init__(self) -> None:
        for name in (
            "event_id_field",
            "actor_id_field",
            "actor_type_field",
            "object_id_field",
            "object_type_field",
            "relation_field",
        ):
            object.__setattr__(self, name, _nonempty(getattr(self, name), name))
        for name in ("timestamp_field", "namespace_field", "record_path"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _nonempty(value, name))
        if self.fixed_namespace is not None:
            object.__setattr__(
                self,
                "fixed_namespace",
                _nonempty(self.fixed_namespace, "fixed_namespace"),
            )
        if self.fixed_namespace is not None and self.namespace_field is not None:
            raise ValueError("fixed_namespace and namespace_field are mutually exclusive")
        if not isinstance(self.allow_unmapped_types, bool) or not isinstance(
            self.allow_unmapped_relations, bool
        ):
            raise ValueError("unmapped-value policies must be boolean")

        types: Dict[str, EntityType] = {}
        for raw, target in self.type_mapping.items():
            key = _mapping_key(raw)
            if not key or key in types:
                raise ValueError("type_mapping keys must be non-empty and unique")
            target_type = canonical_entity_type(target)
            if (
                target_type is EntityType.OTHER
                and target is not EntityType.OTHER
                and str(target).strip().lower() != "other"
            ):
                raise ValueError(f"type_mapping target {target!r} is not canonical")
            types[key] = target_type
        relations: Dict[str, str] = {}
        for raw, target in self.relation_mapping.items():
            key = _mapping_key(raw)
            if not key or key in relations:
                raise ValueError("relation_mapping keys must be non-empty and unique")
            relations[key] = canonical_relation(target)
        object.__setattr__(self, "type_mapping", MappingProxyType(types))
        object.__setattr__(self, "relation_mapping", MappingProxyType(relations))
        object.__setattr__(self, "preset_name", _nonempty(self.preset_name, "preset_name"))

    def to_dict(self) -> Dict[str, object]:
        return {
            "actor_id_field": self.actor_id_field,
            "actor_type_field": self.actor_type_field,
            "allow_unmapped_relations": self.allow_unmapped_relations,
            "allow_unmapped_types": self.allow_unmapped_types,
            "event_id_field": self.event_id_field,
            "fixed_namespace": self.fixed_namespace,
            "namespace_field": self.namespace_field,
            "object_id_field": self.object_id_field,
            "object_type_field": self.object_type_field,
            "preset_name": self.preset_name,
            "record_path": self.record_path,
            "relation_field": self.relation_field,
            "relation_mapping": dict(sorted(self.relation_mapping.items())),
            "timestamp_field": self.timestamp_field,
            "type_mapping": {
                key: value.value for key, value in sorted(self.type_mapping.items())
            },
        }

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(self.to_dict())

    @classmethod
    def preset(cls, name: str, **overrides: object) -> "DatasetEventSchema":
        """Create a version-neutral dataset profile with explicit overrides.

        Preset field names describe the normalized exchange view accepted by
        this implementation.  Bind a concrete release by overriding dotted
        paths (and, when necessary, vocabulary mappings).
        """

        key = _nonempty(name, "preset name").lower().replace("-", "_")
        if key == "cdm":
            key = "darpa_cdm"
        if key not in cls.PRESET_NAMES:
            raise ValueError(f"unknown dataset preset {name!r}")
        namespace = {"darpa_cdm": "darpa-cdm", "atlas": "atlas", "optc": "optc"}[key]
        type_mapping = {
            "PROCESS": EntityType.PROCESS,
            "SUBJECT": EntityType.PROCESS,
            "SUBJECT_PROCESS": EntityType.PROCESS,
            "FILE": EntityType.FILE,
            "FILE_OBJECT": EntityType.FILE,
            "FILE_OBJECT_FILE": EntityType.FILE,
            "FLOW": EntityType.SOCKET,
            "NETFLOW": EntityType.SOCKET,
            "NETFLOW_OBJECT": EntityType.SOCKET,
            "SOCKET": EntityType.SOCKET,
            "OTHER": EntityType.OTHER,
        }
        # Relations remain explicit at the record level.  The preset accepts
        # their canonical spelling while concrete aliases are supplied as an
        # override for a particular export/version.
        common_relations = {
            relation: relation
            for relation in (
                "ACCEPT",
                "CLONE",
                "CONNECT",
                "CREATE",
                "DELETE",
                "EXEC",
                "EXECUTE",
                "FORK",
                "LOAD",
                "OPEN",
                "READ",
                "RECEIVE",
                "RECV",
                "SEND",
                "SPAWN",
                "START",
                "UNLINK",
                "WRITE",
            )
        }
        base = cls(
            fixed_namespace=namespace,
            type_mapping=type_mapping,
            relation_mapping=common_relations,
            preset_name=key,
        )
        unknown = set(overrides) - {row.name for row in dataclass_fields(base)}
        if unknown:
            raise TypeError(f"unknown schema override(s): {sorted(unknown)}")
        return replace(base, **overrides)


def darpa_cdm_schema(**overrides: object) -> DatasetEventSchema:
    return DatasetEventSchema.preset("darpa_cdm", **overrides)


def atlas_schema(**overrides: object) -> DatasetEventSchema:
    return DatasetEventSchema.preset("atlas", **overrides)


def optc_schema(**overrides: object) -> DatasetEventSchema:
    return DatasetEventSchema.preset("optc", **overrides)


@dataclass(frozen=True)
class IdentifiedAuditEvent:
    """One source-identified event plus its normalized graph input."""

    event_id: str
    event: AuditEvent
    source_record_number: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "event_id", _nonempty(self.event_id, "event_id"))
        if not isinstance(self.event, AuditEvent):
            raise TypeError("event must be an AuditEvent")
        if (
            isinstance(self.source_record_number, bool)
            or not isinstance(self.source_record_number, int)
            or self.source_record_number < 1
        ):
            raise ValueError("source_record_number must be a positive integer")

    @property
    def audit_event(self) -> AuditEvent:
        return self.event

    @property
    def actor_id(self) -> str:
        return self.event.actor_id

    @property
    def object_id(self) -> str:
        return self.event.object_id

    @property
    def relation(self) -> str:
        return self.event.relation


@dataclass(frozen=True)
class IngestionManifest:
    format_version: str
    source_name: str
    source_format: str
    file_sha256: str
    adapter_config_sha256: str
    source_record_count: int
    event_count: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "adapter_config_sha256": self.adapter_config_sha256,
            "event_count": self.event_count,
            "file_sha256": self.file_sha256,
            "format_version": self.format_version,
            "source_format": self.source_format,
            "source_name": self.source_name,
            "source_record_count": self.source_record_count,
        }


@dataclass(frozen=True)
class IngestionArtifact:
    events: Tuple[IdentifiedAuditEvent, ...]
    manifest: IngestionManifest


def _map_type(raw: object, schema: DatasetEventSchema, field_name: str) -> EntityType:
    key = _mapping_key(raw)
    if key in schema.type_mapping:
        return schema.type_mapping[key]
    upper = key.upper()
    if upper in schema.type_mapping:
        return schema.type_mapping[upper]
    if not schema.allow_unmapped_types:
        raise ValueError(f"unmapped {field_name} value {key!r}")
    result = canonical_entity_type(raw)
    if result is EntityType.OTHER and key.upper() != "OTHER":
        raise ValueError(f"unrecognized {field_name} value {key!r}")
    return result


def _map_relation(raw: object, schema: DatasetEventSchema) -> str:
    key = _mapping_key(raw)
    if key in schema.relation_mapping:
        return schema.relation_mapping[key]
    upper = key.upper()
    if upper in schema.relation_mapping:
        return schema.relation_mapping[upper]
    if not schema.allow_unmapped_relations:
        raise ValueError(f"unmapped relation value {key!r}")
    return canonical_relation(raw)


def _record_datum(record: Mapping[str, Any], schema: DatasetEventSchema) -> Mapping[str, Any]:
    if schema.record_path is None:
        return record
    value = _field_value(record, schema.record_path)
    if not isinstance(value, Mapping):
        raise ValueError("record_path must resolve to a JSON object")
    return value


def adapt_record(
    record: Mapping[str, Any], schema: DatasetEventSchema, source_record_number: int
) -> IdentifiedAuditEvent:
    """Strictly adapt one JSON object or CSV row."""

    if not isinstance(record, Mapping):
        raise TypeError("each dataset record must be an object")
    datum = _record_datum(record, schema)
    event_id_raw = _strict_scalar(
        _field_value(datum, schema.event_id_field), "event_id"
    )
    actor_id_raw = _strict_scalar(
        _field_value(datum, schema.actor_id_field), "actor_id"
    )
    object_id_raw = _strict_scalar(
        _field_value(datum, schema.object_id_field), "object_id"
    )
    if event_id_raw is None or actor_id_raw is None or object_id_raw is None:
        raise ValueError("event and endpoint identifiers cannot be null")
    event_id = _nonempty(str(event_id_raw), "event_id")
    actor_id = _nonempty(str(actor_id_raw), "actor_id")
    object_id = _nonempty(str(object_id_raw), "object_id")
    actor_type = _map_type(
        _field_value(datum, schema.actor_type_field), schema, "actor_type"
    )
    object_type = _map_type(
        _field_value(datum, schema.object_type_field), schema, "object_type"
    )
    relation = _map_relation(_field_value(datum, schema.relation_field), schema)
    timestamp_raw = _optional_field_value(datum, schema.timestamp_field)
    timestamp: Optional[Timestamp]
    if timestamp_raw in (None, ""):
        timestamp = None
    else:
        timestamp = _strict_scalar(timestamp_raw, "timestamp")  # type: ignore[assignment]
    if schema.fixed_namespace is not None:
        namespace = schema.fixed_namespace
    elif schema.namespace_field is not None:
        namespace_raw = _strict_scalar(
            _field_value(datum, schema.namespace_field), "namespace"
        )
        if namespace_raw is None:
            raise ValueError("namespace cannot be null")
        namespace = _nonempty(str(namespace_raw), "namespace")
    else:
        namespace = None
    return IdentifiedAuditEvent(
        event_id=event_id,
        event=AuditEvent(
            actor_id=actor_id,
            actor_type=actor_type,
            object_id=object_id,
            object_type=object_type,
            relation=relation,
            timestamp=timestamp,
            namespace=namespace,
        ),
        source_record_number=source_record_number,
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_format(path: Path, source_format: Optional[str]) -> str:
    if source_format is None:
        source_format = path.suffix.lstrip(".")
    normalized = str(source_format).strip().lower()
    if normalized == "ndjson":
        normalized = "jsonl"
    if normalized not in {"jsonl", "csv"}:
        raise ValueError("source_format must be 'jsonl'/'ndjson' or 'csv'")
    return normalized


class AuditEventStream:
    """Single-use streaming iterator with a manifest available at EOF."""

    def __init__(
        self,
        path: Union[str, Path],
        schema: DatasetEventSchema,
        source_format: Optional[str] = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(str(self.path))
        if not isinstance(schema, DatasetEventSchema):
            raise TypeError("schema must be a DatasetEventSchema")
        self.schema = schema
        self.source_format = _source_format(self.path, source_format)
        self._used = False
        self._manifest: Optional[IngestionManifest] = None

    @property
    def manifest(self) -> IngestionManifest:
        if self._manifest is None:
            raise RuntimeError("manifest is available after the stream reaches EOF")
        return self._manifest

    def __iter__(self) -> Iterator[IdentifiedAuditEvent]:
        if self._used:
            raise RuntimeError("AuditEventStream is single-use")
        self._used = True
        return self._iterate()

    def _iterate(self) -> Iterator[IdentifiedAuditEvent]:
        initial_stat = self.path.stat()
        initial_sha256 = _file_sha256(self.path)
        seen = set()
        source_count = 0
        event_count = 0
        for record_number, record in self._records():
            source_count += 1
            try:
                event = adapt_record(record, self.schema, record_number)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"invalid record {record_number} in {self.path.name}: {error}"
                ) from error
            if event.event_id in seen:
                raise ValueError(
                    f"duplicate event_id {event.event_id!r} at record {record_number}"
                )
            seen.add(event.event_id)
            event_count += 1
            yield event
        final_stat = self.path.stat()
        final_sha256 = _file_sha256(self.path)
        initial_identity = (
            initial_stat.st_dev,
            initial_stat.st_ino,
            initial_stat.st_size,
            initial_stat.st_mtime_ns,
        )
        final_identity = (
            final_stat.st_dev,
            final_stat.st_ino,
            final_stat.st_size,
            final_stat.st_mtime_ns,
        )
        if initial_identity != final_identity or initial_sha256 != final_sha256:
            raise RuntimeError("audit source changed while it was being streamed")
        self._manifest = IngestionManifest(
            format_version="attackweaver-audit-ingestion-v1",
            source_name=self.path.name,
            source_format=self.source_format,
            file_sha256=initial_sha256,
            adapter_config_sha256=self.schema.config_sha256,
            source_record_count=source_count,
            event_count=event_count,
        )

    def _records(self) -> Iterator[Tuple[int, Mapping[str, Any]]]:
        if self.source_format == "jsonl":
            with self.path.open("r", encoding="utf-8-sig", newline="") as handle:
                logical_number = 0
                for physical_line, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    logical_number += 1
                    try:
                        record = json.loads(
                            line,
                            object_pairs_hook=_unique_json_object,
                            parse_constant=lambda value: (_ for _ in ()).throw(
                                ValueError(f"non-finite JSON constant {value}")
                            ),
                        )
                    except (json.JSONDecodeError, ValueError) as error:
                        raise ValueError(
                            f"invalid JSON at physical line {physical_line}"
                        ) from error
                    if not isinstance(record, Mapping):
                        raise ValueError(
                            f"JSONL record {logical_number} must be an object"
                        )
                    yield logical_number, record
            return

        with self.path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle, strict=True)
            if reader.fieldnames is None or any(
                name is None or not name.strip() for name in reader.fieldnames
            ):
                raise ValueError("CSV must contain a non-empty header")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError("CSV header names must be unique")
            for row_number, record in enumerate(reader, start=1):
                if None in record:
                    raise ValueError(f"CSV record {row_number} has extra columns")
                yield row_number, record


def _unique_json_object(pairs: object) -> Dict[str, object]:
    """Reject duplicate JSON keys instead of accepting a last-value overwrite."""

    result: Dict[str, object] = {}
    for key, value in pairs:  # type: ignore[assignment]
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def stream_audit_events(
    path: Union[str, Path],
    schema: DatasetEventSchema,
    source_format: Optional[str] = None,
) -> AuditEventStream:
    return AuditEventStream(path, schema, source_format)


def ingest_audit_file(
    path: Union[str, Path],
    schema: DatasetEventSchema,
    source_format: Optional[str] = None,
) -> IngestionArtifact:
    stream = stream_audit_events(path, schema, source_format)
    events = tuple(stream)
    return IngestionArtifact(events=events, manifest=stream.manifest)


__all__ = [
    "AuditEventStream",
    "DatasetEventSchema",
    "IdentifiedAuditEvent",
    "IngestionArtifact",
    "IngestionManifest",
    "adapt_record",
    "atlas_schema",
    "darpa_cdm_schema",
    "ingest_audit_file",
    "optc_schema",
    "stream_audit_events",
]
