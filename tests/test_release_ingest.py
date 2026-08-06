import hashlib
import json

import pytest

from attackweaver.cli import main
from attackweaver.graph import EntityType
from attackweaver.pipeline import IdentifiedAuditEvent as PipelineAuditEvent
from attackweaver.release_ingest import (
    DatasetSlice,
    ingest_dataset_release,
    load_dataset_release_registry,
    verify_canonical_event_jsonl,
    verify_release_ingestion_sources,
)


REGISTRY_PATH = "configs/dataset_releases.json"


def _registry():
    return load_dataset_release_registry(REGISTRY_PATH)


def _cdm_branch(schema, record_type, payload):
    return {"datum": {f"com.bbn.tc.schema.avro.{schema}.{record_type}": payload}}


def _uuid(schema, value):
    return {f"com.bbn.tc.schema.avro.{schema}.UUID": value}


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_registry_has_exact_paper_releases_and_auditable_slice_contracts():
    registry = _registry()
    assert {item.dataset_id for item in registry.datasets} == {
        "e3-trace",
        "e3-theia",
        "e3-cadets",
        "e3-clearscope",
        "e5-theia",
        "e5-cadets",
        "optc",
        "atlas",
    }
    assert len(registry.registry_sha256) == 64
    for release in registry.datasets:
        assert release.namespace
        assert release.parser
        assert release.schema
        assert release.source_selection == "caller_supplied_exact_files"
        assert release.range_semantics == "start_inclusive_end_exclusive"
        assert {"timestamp", "source_path", "action"}.issubset(
            release.slice_fields
        )
        contract_text = json.dumps(release.to_dict(), sort_keys=True).lower()
        assert "start_timestamp" not in contract_text
        assert "end_timestamp" not in contract_text


def test_cdm18_two_pass_resolves_forward_entities_and_emits_both_objects(tmp_path):
    path = tmp_path / "trace.jsonl"
    event = _cdm_branch(
        "cdm18",
        "Event",
        {
            "uuid": _uuid("cdm18", "native-event"),
            "subject": _uuid("cdm18", "process-1"),
            "predicateObject": _uuid("cdm18", "file-1"),
            "predicateObject2": _uuid("cdm18", "flow-1"),
            "type": "EVENT_WRITE",
            "timestampNanos": 100,
            "sequence": {"long": 7},
            "hostId": _uuid("cdm18", "host-1"),
        },
    )
    # The event intentionally precedes all entity records: a one-pass parser
    # cannot type these references correctly.
    rows = [
        event,
        _cdm_branch(
            "cdm18",
            "Subject",
            {"uuid": "process-1", "type": "SUBJECT_PROCESS"},
        ),
        _cdm_branch("cdm18", "FileObject", {"uuid": "file-1"}),
        _cdm_branch("cdm18", "NetFlowObject", {"uuid": "flow-1"}),
    ]
    _write_jsonl(path, rows)

    artifact = ingest_dataset_release(
        _registry(),
        "e3-trace",
        [path],
        source_root=tmp_path,
        dataset_slice=DatasetSlice(start=100, end=101),
    )

    assert len(artifact.events) == 2
    assert artifact.events[0].source_record_number == 1
    assert {item.object_id for item in artifact.events} == {"file-1", "flow-1"}
    assert {item.event.object_type for item in artifact.events} == {
        EntityType.FILE,
        EntityType.SOCKET,
    }
    assert all(item.event.actor_type is EntityType.PROCESS for item in artifact.events)
    assert all(item.relation == "WRITE" for item in artifact.events)
    assert all(item.event.namespace == "darpa-e3-trace" for item in artifact.events)
    assert len({item.event_id for item in artifact.events}) == 2
    assert artifact.manifest.source_record_count == 4
    assert artifact.manifest.entity_record_count == 3
    assert artifact.manifest.event_record_count == 1
    assert artifact.manifest.candidate_event_count == 2
    assert artifact.manifest.event_count == 2
    assert artifact.manifest.filtered_event_count == 0
    assert artifact.manifest.source_files[0].sha256 == hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    repeated = ingest_dataset_release(
        _registry(),
        "e3-trace",
        [path],
        source_root=tmp_path,
        dataset_slice=DatasetSlice(start=100, end=101),
    )
    assert [item.event_id for item in repeated.events] == [
        item.event_id for item in artifact.events
    ]
    assert repeated.manifest.to_dict() == artifact.manifest.to_dict()


def test_cdm20_slice_can_select_predicate_object2_and_audits_null_edge(tmp_path):
    path = tmp_path / "theia.json"
    rows = [
        _cdm_branch("cdm20", "Subject", {"uuid": "p"}),
        _cdm_branch("cdm20", "FileObject", {"uuid": "f"}),
        _cdm_branch("cdm20", "NetFlowObject", {"uuid": "n"}),
        _cdm_branch(
            "cdm20",
            "Event",
            {
                "subject": _uuid("cdm20", "p"),
                "predicateObject": _uuid("cdm20", "f"),
                "predicateObject2": _uuid("cdm20", "n"),
                "type": {"com.example.EventType": "EVENT_SEND"},
                "timestampNanos": {"long": 200},
            },
        ),
        _cdm_branch(
            "cdm20",
            "Event",
            {
                "subject": _uuid("cdm20", "p"),
                "predicateObject": {"null": None},
                "predicateObject2": {"null": None},
                "type": "EVENT_CLOSE",
                "timestampNanos": 201,
            },
        ),
    ]
    _write_jsonl(path, rows)
    artifact = ingest_dataset_release(
        _registry(),
        "e5-theia",
        [path],
        dataset_slice=DatasetSlice(
            include={"object_slot": ["predicateObject2"]},
            exclude={"object_type": ["file"]},
        ),
    )
    assert len(artifact.events) == 1
    assert artifact.events[0].object_id == "n"
    assert artifact.manifest.event_record_count == 2
    assert artifact.manifest.non_edge_event_count == 1
    assert artifact.manifest.candidate_event_count == 2
    assert artifact.manifest.filtered_event_count == 1


def test_optc_jsonl_and_csv_are_parsed_with_exact_filters(tmp_path):
    json_path = tmp_path / "a.jsonl"
    _write_jsonl(
        json_path,
        [
            {
                "hostname": "host-a",
                "id": "native-a",
                "actorID": "proc-a",
                "actor_type": "PROCESS",
                "objectID": "file-a",
                "object": "FILE",
                "action": "WRITE",
                "timestamp": "2019-09-23T11:25:26.418-04:00",
            }
        ],
    )
    csv_path = tmp_path / "b.csv"
    csv_path.write_text(
        "hostname,id,actorID,actor_type,objectID,object,action,timestamp\n"
        "host-b,native-b,proc-b,PROCESS,flow-b,FLOW,CONNECT,"
        "2019-09-23T11:26:00.000-04:00\n",
        encoding="utf-8",
    )
    artifact = ingest_dataset_release(
        _registry(),
        "optc",
        [csv_path, json_path],
        source_root=tmp_path,
        dataset_slice=DatasetSlice(
            start="2019-09-23T11:25:00-04:00",
            end="2019-09-23T11:27:00-04:00",
            include={"hostname": ["host-b"]},
        ),
    )
    assert len(artifact.events) == 1
    assert artifact.events[0].actor_id == "proc-b"
    assert artifact.events[0].event.object_type is EntityType.SOCKET
    assert artifact.events[0].relation == "CONNECT"
    assert artifact.manifest.source_record_count == 2
    assert artifact.manifest.candidate_event_count == 2
    assert artifact.manifest.filtered_event_count == 1
    assert [item.path for item in artifact.manifest.source_files] == [
        "a.jsonl",
        "b.csv",
    ]


def test_atlas_dot_reads_node_edge_attributes_and_forward_node_references(tmp_path):
    path = tmp_path / "scenario.dot"
    path.write_text(
        """// ATLAS fixture with the edge before its node declarations.
digraph "scenario" {
  rankdir=LR;
  "proc one" -> "file one" [capacity=1, type="EVENT_READ", timestamp=300];
  "proc one" [label="browser", type="process"];
  /* a block comment */
  "file one" [type="file", label="payload"];
}
""",
        encoding="utf-8",
    )
    artifact = ingest_dataset_release(
        _registry(),
        "atlas",
        [path],
        dataset_slice=DatasetSlice(start=300, end=301),
    )
    assert len(artifact.events) == 1
    event = artifact.events[0]
    assert (event.actor_id, event.object_id, event.relation) == (
        "proc one",
        "file one",
        "READ",
    )
    assert event.event.actor_type is EntityType.PROCESS
    assert event.event.object_type is EntityType.FILE
    assert artifact.manifest.source_record_count == 3
    assert artifact.manifest.entity_record_count == 2
    assert artifact.manifest.event_record_count == 1


def test_artifact_write_and_source_output_tamper_checks(tmp_path):
    source = tmp_path / "events.csv"
    source.write_text(
        "actorID,actor_type,objectID,object,action,timestamp\n"
        "p,PROCESS,f,FILE,WRITE,10\n",
        encoding="utf-8",
    )
    registry = _registry()
    selected_slice = DatasetSlice(start=10, end=11)
    artifact = ingest_dataset_release(
        registry,
        "optc",
        [source],
        source_root=tmp_path,
        dataset_slice=selected_slice,
    )
    event_path = tmp_path / "normalized" / "events.jsonl"
    manifest_path = tmp_path / "normalized" / "manifest.json"
    artifact.write(event_path, manifest_path)
    verify_canonical_event_jsonl(event_path, artifact.manifest)
    event_row = json.loads(event_path.read_text(encoding="utf-8"))
    assert set(event_row) == {
        "event_id",
        "actor_id",
        "actor_type",
        "object_id",
        "object_type",
        "relation",
        "timestamp",
        "namespace",
    }
    assert PipelineAuditEvent(**event_row).event_id == artifact.events[0].event_id
    verify_release_ingestion_sources(
        artifact,
        registry,
        [source],
        source_root=tmp_path,
        dataset_slice=selected_slice,
    )
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_payload["manifest_sha256"] == artifact.manifest.manifest_sha256
    assert manifest_payload["canonical_events_sha256"] == hashlib.sha256(
        event_path.read_bytes()
    ).hexdigest()

    event_path.write_bytes(event_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="digest differs"):
        verify_canonical_event_jsonl(event_path, artifact.manifest)

    source.write_text(source.read_text(encoding="utf-8") + "x", encoding="utf-8")
    with pytest.raises(ValueError, match="source files differ"):
        verify_release_ingestion_sources(
            artifact,
            registry,
            [source],
            source_root=tmp_path,
            dataset_slice=selected_slice,
        )


def test_wrong_schema_unknown_uuid_and_malformed_sources_fail_closed(tmp_path):
    wrong_schema = tmp_path / "wrong.jsonl"
    _write_jsonl(
        wrong_schema,
        [_cdm_branch("cdm20", "Subject", {"uuid": "p"})],
    )
    with pytest.raises(ValueError, match="outside 'cdm18'"):
        ingest_dataset_release(_registry(), "e3-cadets", [wrong_schema])

    unknown = tmp_path / "unknown.jsonl"
    _write_jsonl(
        unknown,
        [
            _cdm_branch("cdm18", "Subject", {"uuid": "p"}),
            _cdm_branch(
                "cdm18",
                "Event",
                {
                    "subject": _uuid("cdm18", "p"),
                    "predicateObject": _uuid("cdm18", "absent"),
                    "type": "EVENT_READ",
                    "timestampNanos": 1,
                },
            ),
        ],
    )
    with pytest.raises(ValueError, match="unknown object UUID"):
        ingest_dataset_release(_registry(), "e3-cadets", [unknown])

    malformed_dot = tmp_path / "broken.dot"
    malformed_dot.write_text(
        'digraph g { "p" [type="process"]; "p" -> "f" [type="READ"]; }',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="without a typed definition|type or timestamp"):
        ingest_dataset_release(_registry(), "atlas", [malformed_dot])

    duplicate_json = tmp_path / "duplicate.jsonl"
    duplicate_json.write_text(
        '{"actorID":"first","actorID":"second","actor_type":"PROCESS",'
        '"objectID":"f","object":"FILE","action":"READ","timestamp":1}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid JSON"):
        ingest_dataset_release(_registry(), "optc", [duplicate_json])


def test_slice_contract_rejects_ambiguous_and_unconfigured_values(tmp_path):
    with pytest.raises(ValueError, match="both included and excluded"):
        DatasetSlice(include={"action": ["READ"]}, exclude={"action": ["READ"]})
    with pytest.raises(ValueError, match="start must precede"):
        DatasetSlice(start=5, end=5)

    source = tmp_path / "events.csv"
    source.write_text(
        "actorID,actor_type,objectID,object,action,timestamp\n"
        "p,PROCESS,f,FILE,WRITE,10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="outside the release contract"):
        ingest_dataset_release(
            _registry(),
            "optc",
            [source],
            dataset_slice=DatasetSlice(include={"implicit_window": ["x"]}),
        )


def test_release_ingest_cli_writes_pipeline_events_and_bound_manifest(
    tmp_path, capsys
):
    source = tmp_path / "events.csv"
    source.write_text(
        "hostname,actorID,actor_type,objectID,object,action,timestamp\n"
        "host-a,p,PROCESS,f,FILE,WRITE,10\n"
        "host-b,p,PROCESS,n,FLOW,CONNECT,20\n",
        encoding="utf-8",
    )
    slice_path = tmp_path / "slice.json"
    slice_path.write_text(
        json.dumps(
            {
                "start": 10,
                "end": 20,
                "include": {"hostname": ["host-a"]},
                "exclude": {},
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "normalized.jsonl"
    assert (
        main(
            [
                "ingest-release",
                "optc",
                "--registry",
                REGISTRY_PATH,
                "--input",
                str(source),
                "--source-root",
                str(tmp_path),
                "--slice",
                str(slice_path),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["event_count"] == 1
    assert summary["candidate_event_count"] == 2
    assert summary["filtered_event_count"] == 1
    assert len(summary["manifest_sha256"]) == 64
    assert PipelineAuditEvent(
        **json.loads(output.read_text(encoding="utf-8"))
    ).relation == "WRITE"
    manifest_path = output.with_suffix(".jsonl.manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["slice_sha256"] == summary["slice_sha256"]
    assert manifest["source_set_sha256"] == summary["source_set_sha256"]
