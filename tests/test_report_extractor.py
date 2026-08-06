import json

import pytest

from attackweaver.graph import EntityType
from attackweaver.report_extractor import (
    DeterministicReportExtractor,
    ExtractionArtifact,
    ReportExtractionConfig,
)


def test_explicit_arrows_declarations_and_hints_are_grounded_by_spans() -> None:
    report = (
        "Evidence: process:powershell.exe --[WRITE]-> file:/tmp/dropper.bin\n"
        "Triple: process:cmd.exe CONNECT socket:10.0.0.8\n"
        "Analysts associated evil.example with ATT&CK T1059.001, but the prose "
        "requires review.\n"
    )
    artifact = DeterministicReportExtractor().extract(report)

    assert len(artifact.graph.edges) == 2
    assert {edge.relation for edge in artifact.graph.edges} == {"CONNECT", "WRITE"}
    node_types = {node.raw_id: node.type for node in artifact.graph.nodes}
    assert node_types["powershell.exe"] is EntityType.PROCESS
    assert node_types["/tmp/dropper.bin"] is EntityType.FILE
    assert node_types["10.0.0.8"] is EntityType.SOCKET
    assert node_types["evil.example"] is EntityType.SOCKET
    assert node_types["T1059.001"] is EntityType.OTHER

    for span in artifact.evidence_spans:
        assert report[span.start : span.end].strip() == span.text.strip()
    assert [row.text for row in artifact.pending_review] == [
        "Analysts associated evil.example with ATT&CK T1059.001, but the prose requires review."
    ]
    assert artifact.report_sha256
    assert artifact.extractor_sha256
    assert artifact.extractor_config_sha256
    assert artifact.graph_sha256 == artifact.extracted_query_sha256


def test_uncertain_natural_language_becomes_review_evidence_not_an_edge() -> None:
    report = "The implant may have opened secret.txt and then contacted 192.0.2.4."
    artifact = DeterministicReportExtractor().extract(report)
    assert artifact.graph.edges == ()
    assert artifact.pending_review[0].text == report
    assert artifact.pending_review[0].reason == "natural_language_not_explicit_triple"
    assert any(node.raw_id == "192.0.2.4" for node in artifact.graph.nodes)


class _Backend:
    name = "typed-test-backend"
    version = "model-hash-001"

    def __init__(self, payload):
        self.payload = payload

    def extract(self, report_text):
        return self.payload


def _backend_row(report: str) -> dict:
    return {
        "subject": "powershell.exe",
        "subject_type": "process",
        "relation": "EXEC",
        "object": "payload.dll",
        "object_type": "file",
        "evidence_start": 0,
        "evidence_end": len(report),
    }


def test_backend_strict_typed_json_accepts_only_span_grounded_values() -> None:
    report = "powershell.exe executed payload.dll"
    payload = json.dumps({"triples": [_backend_row(report)]})
    config = ReportExtractionConfig(relation_dictionary={"executed": "EXEC"})
    artifact = DeterministicReportExtractor(
        config=config, backend=_Backend(payload)
    ).extract(report)

    assert artifact.extractor_name == "typed-test-backend"
    assert artifact.extractor_version == "model-hash-001"
    assert artifact.graph.edges[0].relation == "EXEC"
    assert artifact.evidence_spans[0].text == report
    assert artifact.pending_review == ()


@pytest.mark.parametrize(
    "mutation,match",
    [
        ({"subject": "invented.exe"}, "invented subject"),
        ({"object": "invented.dll"}, "invented object"),
        ({"relation": "DELETE"}, "invented relation"),
        ({"evidence_end": 999}, "outside the report"),
    ],
)
def test_backend_invention_and_invalid_spans_are_rejected(mutation, match) -> None:
    report = "powershell.exe executed payload.dll"
    row = _backend_row(report)
    row.update(mutation)
    config = ReportExtractionConfig(relation_dictionary={"executed": "EXEC"})
    with pytest.raises(ValueError, match=match):
        DeterministicReportExtractor(
            config=config, backend=_Backend({"triples": [row]})
        ).extract(report)


def test_backend_schema_is_exact_and_dictionary_is_an_explicit_allowlist() -> None:
    report = "A signed rule identifies an actor and object."
    row = {
        "subject": "known-actor",
        "subject_type": "process",
        "relation": "KNOWN_RELATION",
        "object": "known-object",
        "object_type": "file",
        "evidence_start": 0,
        "evidence_end": len(report),
    }
    config = ReportExtractionConfig(
        entity_dictionary={"known-actor": "process", "known-object": "file"},
        relation_dictionary={"rule relation": "KNOWN_RELATION"},
    )
    artifact = DeterministicReportExtractor(
        config=config, backend=_Backend({"triples": [row]})
    ).extract(report)
    assert len(artifact.graph.edges) == 1

    extra = dict(row)
    extra["confidence"] = 1.0
    with pytest.raises(ValueError, match="extra=.*confidence"):
        DeterministicReportExtractor(
            config=config, backend=_Backend({"triples": [extra]})
        ).extract(report)
    with pytest.raises(ValueError, match="extra=.*comment"):
        DeterministicReportExtractor(
            config=config,
            backend=_Backend({"triples": [row], "comment": "free form"}),
        ).extract(report)


def test_extraction_artifact_is_byte_deterministic() -> None:
    report = "process:a --[CREATE]-> file:b\nNarrative T1105 and 203.0.113.9"
    extractor = DeterministicReportExtractor()
    first = extractor.extract(report)
    second = extractor.extract(report)
    assert first == second
    assert first.to_json() == second.to_json()
    assert json.loads(first.to_json())["artifact_sha256"] == first.artifact_sha256
    assert ExtractionArtifact.from_json(first.to_json()) == first
    assert ExtractionArtifact.from_dict(first.to_dict()) == first


@pytest.mark.parametrize(
    "mutate,match",
    [
        (
            lambda payload: payload["graph"]["edges"][0].update(
                {"relation": "DELETE"}
            ),
            "graph_sha256",
        ),
        (
            lambda payload: payload["evidence_spans"][0].update(
                {"text": "tampered evidence"}
            ),
            "artifact_sha256",
        ),
        (
            lambda payload: payload.update({"extractor_name": "other-extractor"}),
            "extractor_sha256",
        ),
        (
            lambda payload: payload.update({"graph_sha256": "0" * 64}),
            "graph_sha256",
        ),
        (
            lambda payload: payload.update(
                {"extracted_query_sha256": "1" * 64}
            ),
            "extracted_query_sha256",
        ),
    ],
)
def test_extraction_artifact_rejects_tampering(mutate, match) -> None:
    artifact = DeterministicReportExtractor().extract(
        "process:a --[CREATE]-> file:b\nNarrative T1105 and 203.0.113.9"
    )
    payload = json.loads(artifact.to_json())
    mutate(payload)
    with pytest.raises(ValueError, match=match):
        ExtractionArtifact.from_dict(payload)


def test_extraction_artifact_requires_exact_keys_and_canonical_array_order() -> None:
    artifact = DeterministicReportExtractor().extract(
        "process:a --[CREATE]-> file:b\nNarrative T1105 and 203.0.113.9"
    )
    payload = json.loads(artifact.to_json())
    payload["unexpected"] = True
    with pytest.raises(ValueError, match="extra=.*unexpected"):
        ExtractionArtifact.from_dict(payload)

    payload = json.loads(artifact.to_json())
    assert len(payload["evidence_spans"]) > 1
    payload["evidence_spans"].reverse()
    with pytest.raises(ValueError, match="canonical order"):
        ExtractionArtifact.from_dict(payload)

    payload = json.loads(artifact.to_json())
    payload["evidence_spans"][0]["unexpected"] = "field"
    with pytest.raises(ValueError, match="extra=.*unexpected"):
        ExtractionArtifact.from_dict(payload)


def test_extraction_artifact_json_rejects_duplicate_keys_and_non_object_root() -> None:
    with pytest.raises(ValueError, match="invalid extraction artifact JSON"):
        ExtractionArtifact.from_json('{"format_version":"a","format_version":"b"}')
    with pytest.raises(ValueError, match="must contain one object"):
        ExtractionArtifact.from_json("[]")


def test_malformed_explicit_declaration_is_pending_review() -> None:
    report = "Evidence: this declaration has too many ambiguous words"
    artifact = DeterministicReportExtractor().extract(report)
    assert artifact.graph.edges == ()
    assert len(artifact.pending_review) == 1


def test_quoted_entities_in_simple_declarations_remain_one_typed_entity() -> None:
    report = 'Triple: "service host" "created file" file:"drop payload.bin"'
    artifact = DeterministicReportExtractor().extract(report)
    assert len(artifact.graph.edges) == 1
    assert artifact.graph.edges[0].relation == "CREATED_FILE"
    assert {node.raw_id for node in artifact.graph.nodes} == {
        "service host",
        "drop payload.bin",
    }


def test_backend_json_rejects_duplicate_object_keys() -> None:
    report = "powershell.exe executed payload.dll"
    payload = '{"triples":[],"triples":[]}'
    with pytest.raises(ValueError, match="invalid strict JSON"):
        DeterministicReportExtractor(backend=_Backend(payload)).extract(report)
