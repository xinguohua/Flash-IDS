import hashlib
import json
from pathlib import Path

import pytest

from attackweaver.cli import main
from attackweaver.corpus_v2 import (
    BUILD_SPEC_VERSION,
    CONSTRUCTION_RECORD_VERSION,
    EVALUATION_MANIFEST_VERSION,
    NORMALIZED_EVENT_VERSION,
    canonical_edge_id,
    materialize_raw_log_grounded_corpus_v2,
    raw_window_sha256,
    validate_raw_log_grounded_corpus_v2,
)
from attackweaver.graph import CanonicalEdge, CanonicalGraph, CanonicalNode, EntityType
from attackweaver.query import canonical_graph_dict, canonical_graph_sha256


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _write_jsonl(path: Path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _fixture(root: Path, *, noncontiguous: bool = False, leaked: bool = False):
    root.mkdir(parents=True)
    raw_lines = (b'{"event":"e1"}\n', b'{"event":"e2"}\n')
    raw_path = root / "audit.jsonl"
    raw_path.write_bytes(b"".join(raw_lines))
    snapshot_path = root / "snapshot.json"
    _write_json(snapshot_path, {"release": "training-source@commit"})
    report_path = root / "report.txt"
    report_bytes = b"Observed write followed by execute."
    report_path.write_bytes(report_bytes)

    nodes = (
        CanonicalNode("p0", EntityType.PROCESS, "p0", "training"),
        CanonicalNode("f1", EntityType.FILE, "f1", "training"),
        CanonicalNode("p2", EntityType.PROCESS, "p2", "training"),
    )
    edges = (
        CanonicalEdge("p0", "WRITE", "f1", first_timestamp=1, last_timestamp=1),
        CanonicalEdge("f1", "EXEC", "p2", first_timestamp=2, last_timestamp=2),
    )
    graph = CanonicalGraph(nodes=nodes, edges=edges)
    graph_path = root / "graph.json"
    _write_json(graph_path, canonical_graph_dict(graph))
    edge_ids = tuple(canonical_edge_id(edge) for edge in edges)

    window = {
        "byte_start": 0,
        "byte_end": raw_path.stat().st_size,
        "start_timestamp": 1,
        "end_timestamp": 2,
        "timezone": "UTC",
    }
    raw_hash = _sha256_file(raw_path)
    event_rows = []
    offset = 0
    for index, (line, edge_id) in enumerate(zip(raw_lines, edge_ids), start=1):
        event_rows.append(
            {
                "format_version": NORMALIZED_EVENT_VERSION,
                "normalized_event_id": f"e{index}",
                "raw_source_id": "raw-1",
                "raw_record_id": f"line-{index}",
                "byte_span": {"start": offset, "end": offset + len(line)},
                "raw_record_sha256": _sha256_bytes(line),
                "canonical_graph_id": "graph-1",
                "canonical_edge_id": edge_id,
            }
        )
        offset += len(line)
    events_path = root / "normalized-events.jsonl"
    _write_jsonl(events_path, event_rows)

    report_evidence = {
        "report_id": "report-1",
        "byte_span": {"start": 0, "end": len(report_bytes)},
        "span_sha256": _sha256_bytes(report_bytes),
    }
    step_sample = {
        "sample_id": "step-1",
        "task": "step_selection",
        "instruction": "Select the observed provenance triple.",
        "input": "Report plus four candidate triples.",
        "output": "A",
        "source_dataset": "training-source",
    }
    step_candidates = [
        {
            "candidate_id": f"candidate-{label}",
            "canonical_edge_id": edge_ids[index % 2],
            "normalized_event_ids": [f"e{index % 2 + 1}"],
        }
        for index, label in enumerate(("A", "B", "C", "D"))
    ]
    coverage_sample = {
        "sample_id": "coverage-1",
        "task": "coverage_determination",
        "instruction": "Determine whether the observed path covers the report.",
        "input": "Report plus a candidate provenance path.",
        "output": "True",
        "source_dataset": "training-source",
    }
    path_steps = [
        {
            "canonical_edge_id": edge_ids[0],
            "direction": "forward",
            "normalized_event_ids": ["e1"],
        },
        {
            "canonical_edge_id": edge_ids[1],
            "direction": "reverse" if noncontiguous else "forward",
            "normalized_event_ids": ["e2"],
        },
    ]
    construction_rows = [
        {
            "format_version": CONSTRUCTION_RECORD_VERSION,
            "sample": step_sample,
            "report_evidence": report_evidence,
            "canonical_graph_id": "graph-1",
            "technique_ids": ["T1001"],
            "candidate_triples": step_candidates,
            "candidate_paths": [],
            "selection_options": {
                label: f"candidate-{label}" for label in ("A", "B", "C", "D")
            },
        },
        {
            "format_version": CONSTRUCTION_RECORD_VERSION,
            "sample": coverage_sample,
            "report_evidence": report_evidence,
            "canonical_graph_id": "graph-1",
            "technique_ids": ["T1001"],
            "candidate_triples": [],
            "candidate_paths": [
                {"candidate_path_id": "path-1", "steps": path_steps}
            ],
            "selection_options": None,
        },
    ]
    records_path = root / "construction-records.jsonl"
    _write_jsonl(records_path, construction_rows)

    spec = {
        "format_version": BUILD_SPEC_VERSION,
        "raw_sources": [
            {
                "source_id": "raw-1",
                "source_dataset": "training-source",
                "path": raw_path.name,
                "file_sha256": raw_hash,
                "snapshot_manifest_path": snapshot_path.name,
                "raw_log_snapshot_sha256": _sha256_file(snapshot_path),
                "window": window,
                "window_sha256": raw_window_sha256(raw_hash, window),
            }
        ],
        "reports": [
            {
                "report_id": "report-1",
                "source_dataset": "training-source",
                "path": report_path.name,
                "file_sha256": _sha256_file(report_path),
            }
        ],
        "canonical_graphs": [
            {
                "graph_id": "graph-1",
                "source_dataset": "training-source",
                "path": graph_path.name,
                "file_sha256": _sha256_file(graph_path),
                "graph_sha256": canonical_graph_sha256(graph),
            }
        ],
        "normalized_events": {
            "path": events_path.name,
            "file_sha256": _sha256_file(events_path),
        },
        "records": {
            "path": records_path.name,
            "file_sha256": _sha256_file(records_path),
        },
    }
    spec_path = root / "build-spec.json"
    _write_json(spec_path, spec)

    empty_hash_fields = {
        "report_sha256": [],
        "raw_log_snapshot_sha256": [],
        "raw_file_sha256": [],
        "raw_record_sha256": [],
        "raw_window_sha256": [],
        "canonical_graph_sha256": [],
        "query_artifact_sha256": [],
        "instruction_record_sha256": [],
    }
    evaluation = {
        "format_version": EVALUATION_MANIFEST_VERSION,
        "scenarios": [
            {
                "scenario_id": "heldout-1",
                "source_ids": ["training-source" if leaked else "heldout-source"],
                **empty_hash_fields,
            }
        ],
    }
    evaluation_path = root / "evaluation.json"
    _write_json(evaluation_path, evaluation)
    return spec_path, evaluation_path


def test_materializer_binds_raw_records_events_edges_and_contiguous_paths(
    tmp_path: Path,
) -> None:
    spec, evaluation = _fixture(tmp_path / "input")
    result = materialize_raw_log_grounded_corpus_v2(
        spec,
        evaluation,
        tmp_path / "output",
        require_paper_counts=False,
    )
    assert result.manifest["paper_count_claim"] is False
    assert result.manifest["counts"] == {
        "step_selection": 1,
        "coverage_determination": 1,
    }
    provenance = [
        json.loads(line)
        for line in result.provenance_path.read_text(encoding="utf-8").splitlines()
    ]
    triple_binding = provenance[0]["candidate_triples"][0]["evidence"][0]
    assert triple_binding["raw_record_id"] == "line-1"
    assert triple_binding["normalized_event_id"] == "e1"
    assert len(triple_binding["raw_log_snapshot_sha256"]) == 64
    assert len(triple_binding["canonical_edge_id"]) == 64
    path = provenance[1]["candidate_paths"][0]
    assert path["binding_summary"]["normalized_event_ids"] == ["e1", "e2"]
    assert path["steps"][0]["traversal_exit"] == path["steps"][1][
        "traversal_entry"
    ]
    validation = validate_raw_log_grounded_corpus_v2(
        result.corpus_path,
        result.provenance_path,
        result.manifest_path,
        result.manifest_sha256_path,
        evaluation,
        require_paper_counts=False,
    )
    assert validation["evaluation_exclusion"]["overlap_count"] == 0
    assert validation["total"] == 2


def test_materializer_rejects_noncontiguous_canonical_path(tmp_path: Path) -> None:
    spec, evaluation = _fixture(tmp_path / "input", noncontiguous=True)
    with pytest.raises(ValueError, match="not contiguous"):
        materialize_raw_log_grounded_corpus_v2(
            spec,
            evaluation,
            tmp_path / "output",
            require_paper_counts=False,
        )


def test_materializer_rejects_exact_evaluation_overlap(tmp_path: Path) -> None:
    spec, evaluation = _fixture(tmp_path / "input", leaked=True)
    with pytest.raises(ValueError, match="evaluation evidence leakage"):
        materialize_raw_log_grounded_corpus_v2(
            spec,
            evaluation,
            tmp_path / "output",
            require_paper_counts=False,
        )


def test_materializer_rejects_raw_record_hash_mismatch(tmp_path: Path) -> None:
    spec, evaluation = _fixture(tmp_path / "input")
    spec_payload = json.loads(spec.read_text(encoding="utf-8"))
    events_path = spec.parent / spec_payload["normalized_events"]["path"]
    rows = [json.loads(line) for line in events_path.read_text().splitlines()]
    rows[0]["raw_record_sha256"] = "0" * 64
    _write_jsonl(events_path, rows)
    spec_payload["normalized_events"]["file_sha256"] = _sha256_file(events_path)
    _write_json(spec, spec_payload)
    with pytest.raises(ValueError, match="raw-record byte hash mismatch"):
        materialize_raw_log_grounded_corpus_v2(
            spec,
            evaluation,
            tmp_path / "output",
            require_paper_counts=False,
        )


def test_paper_mode_refuses_development_counts_and_manifest(tmp_path: Path) -> None:
    spec, evaluation = _fixture(tmp_path / "input")
    with pytest.raises(ValueError, match="paper manifest requires evidence"):
        materialize_raw_log_grounded_corpus_v2(
            spec,
            evaluation,
            tmp_path / "output",
        )


def test_corpus_v2_cli_materializes_and_revalidates_development_subset(
    tmp_path: Path, capsys
) -> None:
    spec, evaluation = _fixture(tmp_path / "input")
    output = tmp_path / "output"
    assert (
        main(
            [
                "materialize-corpus-v2",
                "--build-spec",
                str(spec),
                "--evaluation-manifest",
                str(evaluation),
                "--output-dir",
                str(output),
                "--allow-nonpaper-counts",
            ]
        )
        == 0
    )
    materialized = json.loads(capsys.readouterr().out)
    assert materialized["materialization_status"] == (
        "development-subset-raw-log-grounded"
    )
    assert (
        main(
            [
                "validate-corpus-v2",
                "--corpus",
                str(output / "attackweaver_instruction_corpus_v2.jsonl"),
                "--provenance",
                str(output / "corpus_v2_provenance.jsonl"),
                "--manifest",
                str(output / "corpus_v2_manifest.json"),
                "--manifest-sha256",
                str(output / "corpus_v2_manifest.sha256"),
                "--evaluation-manifest",
                str(evaluation),
                "--allow-nonpaper-counts",
            ]
        )
        == 0
    )
    validated = json.loads(capsys.readouterr().out)
    assert validated["total"] == 2
