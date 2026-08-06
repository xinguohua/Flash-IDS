import hashlib
import json

import pytest

from attackweaver.graph import EntityType
from attackweaver.ingest import (
    DatasetEventSchema,
    atlas_schema,
    darpa_cdm_schema,
    ingest_audit_file,
    optc_schema,
    stream_audit_events,
)


def _nested_schema(**overrides: object) -> DatasetEventSchema:
    values = {
        "record_path": "envelope.datum",
        "event_id_field": "id",
        "actor_id_field": "actor.uuid",
        "actor_type_field": "actor.kind",
        "object_id_field": "target.uuid",
        "object_type_field": "target.kind",
        "relation_field": "operation.name",
        "timestamp_field": "time.ns",
        "fixed_namespace": "trace-01",
        "type_mapping": {"PROC": "process", "ARTIFACT": "file"},
        "relation_mapping": {"put": "WRITE"},
    }
    values.update(overrides)
    return DatasetEventSchema(**values)


def test_nested_jsonl_stream_is_strict_identified_and_manifested(tmp_path) -> None:
    path = tmp_path / "nested.jsonl"
    rows = [
        {
            "envelope": {
                "datum": {
                    "id": "e-1",
                    "actor": {"uuid": "p-1", "kind": "PROC"},
                    "target": {"uuid": "f-1", "kind": "ARTIFACT"},
                    "operation": {"name": "put"},
                    "time": {"ns": 10},
                }
            }
        },
        {
            "envelope": {
                "datum": {
                    "id": "e-2",
                    "actor": {"uuid": "p-2", "kind": "PROC"},
                    "target": {"uuid": "f-2", "kind": "ARTIFACT"},
                    "operation": {"name": "put"},
                    "time": {"ns": 20},
                }
            }
        },
    ]
    raw = "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n"
    path.write_text(raw, encoding="utf-8")

    stream = stream_audit_events(path, _nested_schema())
    with pytest.raises(RuntimeError, match="after the stream reaches EOF"):
        _ = stream.manifest
    events = tuple(stream)

    assert [row.event_id for row in events] == ["e-1", "e-2"]
    assert events[0].source_record_number == 1
    assert events[0].actor_id == "p-1"
    assert events[0].object_id == "f-1"
    assert events[0].relation == "WRITE"
    assert events[0].event.actor_type is EntityType.PROCESS
    assert events[0].event.object_type is EntityType.FILE
    assert events[0].event.namespace == "trace-01"
    assert stream.manifest.file_sha256 == hashlib.sha256(raw.encode()).hexdigest()
    assert stream.manifest.adapter_config_sha256 == _nested_schema().config_sha256
    assert stream.manifest.source_record_count == 2
    assert stream.manifest.event_count == 2
    with pytest.raises(RuntimeError, match="single-use"):
        tuple(stream)


def test_duplicate_id_and_unmapped_values_fail_closed(tmp_path) -> None:
    path = tmp_path / "duplicate.jsonl"
    base = {
        "envelope": {
            "datum": {
                "id": "same",
                "actor": {"uuid": "p", "kind": "PROC"},
                "target": {"uuid": "f", "kind": "ARTIFACT"},
                "operation": {"name": "put"},
                "time": {"ns": 1},
            }
        }
    }
    path.write_text(json.dumps(base) + "\n" + json.dumps(base) + "\n")
    with pytest.raises(ValueError, match="duplicate event_id"):
        tuple(stream_audit_events(path, _nested_schema()))

    base["envelope"]["datum"]["actor"]["kind"] = "MYSTERY"
    path.write_text(json.dumps(base) + "\n")
    with pytest.raises(ValueError, match="unmapped actor_type"):
        ingest_audit_file(path, _nested_schema())

    base["envelope"]["datum"]["actor"]["kind"] = "PROC"
    base["envelope"]["datum"]["operation"]["name"] = "mystery"
    path.write_text(json.dumps(base) + "\n")
    with pytest.raises(ValueError, match="unmapped relation"):
        ingest_audit_file(path, _nested_schema())


def test_csv_adapter_prefers_exact_dotted_column_names_and_rejects_extra_data(
    tmp_path,
) -> None:
    path = tmp_path / "events.csv"
    path.write_text(
        "event.id,src.id,src.type,dst.id,dst.type,edge,time,tenant\n"
        "c1,p1,PROC,f1,ARTIFACT,put,12,run-a\n",
        encoding="utf-8",
    )
    schema = DatasetEventSchema(
        event_id_field="event.id",
        actor_id_field="src.id",
        actor_type_field="src.type",
        object_id_field="dst.id",
        object_type_field="dst.type",
        relation_field="edge",
        timestamp_field="time",
        namespace_field="tenant",
        type_mapping={"PROC": "process", "ARTIFACT": "file"},
        relation_mapping={"put": "WRITE"},
    )
    artifact = ingest_audit_file(path, schema)
    assert artifact.events[0].event.namespace == "run-a"
    assert artifact.events[0].event.timestamp == "12"
    assert artifact.manifest.source_format == "csv"

    path.write_text(
        "event.id,src.id,src.type,dst.id,dst.type,edge,time,tenant\n"
        "c1,p1,PROC,f1,ARTIFACT,put,12,run-a,unexpected\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="extra columns"):
        ingest_audit_file(path, schema)


def test_version_neutral_presets_are_distinct_and_accept_field_overrides() -> None:
    schemas = (
        darpa_cdm_schema(event_id_field="datum.uuid", record_path="wrapper"),
        atlas_schema(event_id_field="event.uuid"),
        optc_schema(event_id_field="eventId"),
    )
    assert [schema.preset_name for schema in schemas] == [
        "darpa_cdm",
        "atlas",
        "optc",
    ]
    assert [schema.fixed_namespace for schema in schemas] == [
        "darpa-cdm",
        "atlas",
        "optc",
    ]
    assert schemas[0].event_id_field == "datum.uuid"
    assert schemas[0].record_path == "wrapper"
    assert schemas[1].type_mapping["PROCESS"] is EntityType.PROCESS
    assert schemas[2].relation_mapping["WRITE"] == "WRITE"
    assert len({schema.config_sha256 for schema in schemas}) == 3

    with pytest.raises(ValueError, match="unknown dataset preset"):
        DatasetEventSchema.preset("imaginary")
    with pytest.raises(TypeError, match="unknown schema override"):
        atlas_schema(nonexistent_field="x")


def test_schema_rejects_ambiguous_namespace_and_missing_nested_datum(tmp_path) -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        DatasetEventSchema(
            fixed_namespace="fixed",
            namespace_field="tenant",
        )
    path = tmp_path / "event.jsonl"
    path.write_text(json.dumps({"wrong": {}}) + "\n")
    with pytest.raises(ValueError, match="missing required dataset field"):
        ingest_audit_file(path, _nested_schema())

    duplicate_key = (
        '{"envelope":{"datum":{"id":"first","id":"second",'
        '"actor":{"uuid":"p","kind":"PROC"},'
        '"target":{"uuid":"f","kind":"ARTIFACT"},'
        '"operation":{"name":"put"},"time":{"ns":1}}}}\n'
    )
    path.write_text(duplicate_key)
    with pytest.raises(ValueError, match="invalid JSON"):
        ingest_audit_file(path, _nested_schema())
