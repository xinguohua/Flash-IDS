from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from attackweaver.cli import main
from attackweaver.lora import load_jsonl
from attackweaver.training_protocol import (
    RUNTIME_OBSERVATION_FORMAT,
    RUNTIME_PROTOCOL_REVIEW_FORMAT,
    RuntimeProtocolBindingError,
    load_runtime_protocol_jsonl,
    materialize_runtime_protocol,
)


ROOT = Path(__file__).resolve().parents[1]


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_jsonl(path, rows) -> None:
    path.write_text(
        "".join(
            json.dumps(
                row,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )


def _reasoning_config(tmp_path):
    path = tmp_path / "reasoning-config.json"
    path.write_text('{"reasoning":{"max_depth":6,"top_k":7}}\n', encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _runtime_observations(tmp_path, sample, provenance):
    rows = []

    def add(context, canonical_edge_id, binding, index):
        row = {
            "format_version": RUNTIME_OBSERVATION_FORMAT,
            "sample_id": sample.sample_id,
            "evidence_sha256": provenance["evidence_sha256"],
            "context": context,
            "normalized_event_id": binding["normalized_event_id"],
            "canonical_edge_id": canonical_edge_id,
            "event_binding_sha256": _canonical_sha256(binding),
            "timestamp": float(1000 + index),
            "timestamp_status": "observed",
            "path_anchor_score": (
                None if context["kind"] == "candidate" else 0.73
            ),
            "relation_importance_score": 0.51 + index / 1000,
            "source_entity_importance_score": 0.41 + index / 1000,
            "target_entity_importance_score": 0.31 + index / 1000,
            "scoring_run_id": "runtime-observation-fixture-run",
            "scoring_config_sha256": _canonical_sha256("scoring-config"),
            "scoring_artifact_sha256": _canonical_sha256("scoring-artifact"),
        }
        row["observation_sha256"] = _canonical_sha256(row)
        rows.append(row)

    index = 0
    for candidate in provenance["candidate_triples"]:
        for binding in candidate["evidence"]:
            add(
                {
                    "kind": "candidate",
                    "candidate_id": candidate["candidate_id"],
                    "candidate_path_id": None,
                    "step_index": None,
                },
                candidate["canonical_edge_id"],
                binding,
                index,
            )
            index += 1
    for path in provenance["candidate_paths"]:
        for step_index, step in enumerate(path["steps"]):
            for binding in step["evidence"]:
                add(
                    {
                        "kind": "path_step",
                        "candidate_id": None,
                        "candidate_path_id": path["candidate_path_id"],
                        "step_index": step_index,
                    },
                    step["canonical_edge_id"],
                    binding,
                    index,
                )
                index += 1
    path = tmp_path / f"{sample.sample_id}-runtime-observations.jsonl"
    _write_jsonl(path, rows)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _rewrite_observations_and_rebind_review(observations, rows, annotations):
    _write_jsonl(observations, rows)
    annotation = json.loads(annotations.read_text(encoding="utf-8"))
    annotation["runtime_observations_sha256"] = hashlib.sha256(
        observations.read_bytes()
    ).hexdigest()
    del annotation["annotation_sha256"]
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations, [annotation])


def _forward_selection_binding(label: str):
    return {
        "normalized_event_id": f"event-{label.lower()}",
        "traversal": {
            "direction": "forward",
            "from": "root",
            "to": f"entity-{label.lower()}",
        },
        "parent_path": {
            "candidate_path_id": "selection-parent-forward",
            "anchor": "selection-anchor-forward",
            "event_ids": ["event-parent-forward"],
        },
    }


def _selection_inputs(tmp_path, verified_selection_protocol_factory):
    sample, _, _, provenance_path = verified_selection_protocol_factory()
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    corpus_path = tmp_path / "selection-corpus.jsonl"
    annotations_path = tmp_path / "selection-review.jsonl"
    output_path = tmp_path / "selection-materialized.jsonl"
    config_path, config_sha256 = _reasoning_config(tmp_path)
    observations_path, observations_sha256 = _runtime_observations(
        tmp_path, sample, provenance
    )
    _write_jsonl(corpus_path, [asdict(sample)])
    annotation = {
        "format_version": RUNTIME_PROTOCOL_REVIEW_FORMAT,
        "sample_id": sample.sample_id,
        "record_sha256": sample.record_sha256,
        "evidence_sha256": provenance["evidence_sha256"],
        "review_id": "selection-review-1",
        "reviewer_id": "reviewer-1",
        "report_text": "Bound report text.",
        "reasoning_config_sha256": config_sha256,
        "runtime_observations_sha256": observations_sha256,
        "selection_limit": 7,
        "selection_option_bindings": {
            label: _forward_selection_binding(label)
            for label in ("A", "B", "C", "D")
        },
        "coverage_path_event_ids": None,
        "coverage_report_step_ids": None,
        "coverage_support_event_ids_by_step": None,
    }
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations_path, [annotation])
    return (
        sample,
        corpus_path,
        provenance_path,
        annotations_path,
        config_path,
        observations_path,
        output_path,
    )


def _coverage_inputs(tmp_path, verified_coverage_protocol_factory):
    sample, _, _, provenance_path = verified_coverage_protocol_factory()
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    corpus_path = tmp_path / "coverage-corpus.jsonl"
    annotations_path = tmp_path / "coverage-review.jsonl"
    output_path = tmp_path / "coverage-materialized.jsonl"
    config_path, config_sha256 = _reasoning_config(tmp_path)
    observations_path, observations_sha256 = _runtime_observations(
        tmp_path, sample, provenance
    )
    _write_jsonl(corpus_path, [asdict(sample)])
    annotation = {
        "format_version": RUNTIME_PROTOCOL_REVIEW_FORMAT,
        "sample_id": sample.sample_id,
        "record_sha256": sample.record_sha256,
        "evidence_sha256": provenance["evidence_sha256"],
        "review_id": "coverage-review-1",
        "reviewer_id": "reviewer-1",
        "report_text": "A download is followed by execution.",
        "reasoning_config_sha256": config_sha256,
        "runtime_observations_sha256": observations_sha256,
        "selection_limit": None,
        "selection_option_bindings": None,
        "coverage_path_event_ids": {
            "path-1": ["event-download", "event-exec"]
        },
        "coverage_report_step_ids": ["download", "execute"],
        "coverage_support_event_ids_by_step": {
            "download": ["event-download"],
            "execute": ["event-exec"],
        },
    }
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations_path, [annotation])
    return (
        sample,
        corpus_path,
        provenance_path,
        annotations_path,
        config_path,
        observations_path,
        output_path,
    )


def test_checked_in_review_schema_tracks_the_runtime_contract():
    schema = json.loads(
        (ROOT / "schemas/runtime_protocol_review.schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert schema["properties"]["format_version"]["const"] == (
        RUNTIME_PROTOCOL_REVIEW_FORMAT
    )
    assert set(schema["required"]) == {
        "format_version",
        "sample_id",
        "record_sha256",
        "evidence_sha256",
        "review_id",
        "reviewer_id",
        "report_text",
        "reasoning_config_sha256",
        "runtime_observations_sha256",
        "selection_limit",
        "selection_option_bindings",
        "coverage_path_event_ids",
        "coverage_report_step_ids",
        "coverage_support_event_ids_by_step",
        "annotation_sha256",
    }
    observation_schema = json.loads(
        (ROOT / "schemas/runtime_observation.schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert observation_schema["properties"]["format_version"]["const"] == (
        RUNTIME_OBSERVATION_FORMAT
    )


def test_materializes_selection_prompt_and_round_trips_idempotently(
    tmp_path, verified_selection_protocol_factory
):
    (
        sample,
        corpus,
        provenance,
        annotations,
        config,
        observations,
        output,
    ) = _selection_inputs(tmp_path, verified_selection_protocol_factory)

    first = materialize_runtime_protocol(
        corpus,
        provenance,
        annotations,
        output,
        reasoning_config_path=config,
        runtime_observations_path=observations,
    )
    initial_bytes = output.read_bytes()
    second = materialize_runtime_protocol(
        corpus,
        provenance,
        annotations,
        output,
        reasoning_config_path=config,
        runtime_observations_path=observations,
    )

    assert output.read_bytes() == initial_bytes
    assert first["runtime_protocol_sha256"] == second["runtime_protocol_sha256"]
    assert first["counts"] == {
        "step_selection": 1,
        "coverage_determination": 0,
    }
    loaded = load_runtime_protocol_jsonl(
        output,
        corpus_provenance_path=provenance,
        samples=(sample,),
    )
    assert loaded[0].provenance_verified
    prompt = json.loads(loaded[0].messages[1]["content"])
    assert prompt["untrusted_report"] == "Bound report text."
    assert prompt["maximum_unique_edge_selections"] == 7
    assert prompt["current_paths"] == [
        {
            "anchor_id": "selection-anchor-forward",
            "anchor_score": 0.73,
            "current_entity": "root",
            "edge_ids": ["event-parent-forward"],
        }
    ]
    candidates = prompt["untrusted_observed_candidate_triples"]
    assert {row["candidate_edge_id"] for row in candidates} == {
        "event-a",
        "event-b",
        "event-c",
        "event-d",
    }
    assert all(row["timestamp"] is not None for row in candidates)
    assert all(row["relation_importance_score"] > 0.5 for row in candidates)
    assert json.loads(loaded[0].assistant_content) == {
        "selected_edge_ids": ["event-a"]
    }


def test_materializes_reviewed_coverage_paths_and_target(
    tmp_path, verified_coverage_protocol_factory
):
    (
        sample,
        corpus,
        provenance,
        annotations,
        config,
        observations,
        output,
    ) = _coverage_inputs(tmp_path, verified_coverage_protocol_factory)

    result = materialize_runtime_protocol(
        corpus,
        provenance,
        annotations,
        output,
        reasoning_config_path=config,
        runtime_observations_path=observations,
    )
    loaded = load_runtime_protocol_jsonl(
        output,
        corpus_provenance_path=provenance,
        samples=(sample,),
    )

    assert result["counts"] == {
        "step_selection": 0,
        "coverage_determination": 1,
    }
    assert loaded[0].provenance_verified
    assert json.loads(loaded[0].assistant_content) == {
        "covered": True,
        "covered_steps": ["download", "execute"],
        "missing_steps": [],
    }
    prompt = json.loads(loaded[0].messages[1]["content"])
    steps = prompt["untrusted_observed_paths"][0]["steps"]
    assert prompt["untrusted_observed_paths"][0]["anchor_score"] == 0.73
    assert [step["edge_id"] for step in steps] == [
        "event-download",
        "event-exec",
    ]
    assert [step["traversal"] for step in steps] == [
        {"from": "root", "to": "payload"},
        {"from": "payload", "to": "shell"},
    ]
    assert all(step["timestamp"] is not None for step in steps)
    assert all(step["relation_importance_score"] > 0.5 for step in steps)


def test_missing_coverage_semantics_are_rejected_even_with_a_new_hash(
    tmp_path, verified_coverage_protocol_factory
):
    _, corpus, provenance, annotations, config, observations, output = _coverage_inputs(
        tmp_path, verified_coverage_protocol_factory
    )
    annotation = json.loads(annotations.read_text(encoding="utf-8"))
    del annotation["coverage_support_event_ids_by_step"]
    del annotation["annotation_sha256"]
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations, [annotation])

    with pytest.raises(RuntimeProtocolBindingError, match="invalid schema"):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


@pytest.mark.parametrize(
    ("field", "forged_value", "message"),
    (
        (
            "coverage_path_event_ids",
            {"path-1": ["forged-download", "event-exec"]},
            "absent from path",
        ),
        (
            "coverage_support_event_ids_by_step",
            {"download": ["forged-support"], "execute": ["event-exec"]},
            "outside reviewed paths",
        ),
    ),
)
def test_forged_coverage_review_is_rejected_after_rehashing(
    tmp_path,
    verified_coverage_protocol_factory,
    field,
    forged_value,
    message,
):
    _, corpus, provenance, annotations, config, observations, output = _coverage_inputs(
        tmp_path, verified_coverage_protocol_factory
    )
    annotation = json.loads(annotations.read_text(encoding="utf-8"))
    annotation[field] = forged_value
    del annotation["annotation_sha256"]
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations, [annotation])

    with pytest.raises(RuntimeProtocolBindingError, match=message):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


def test_forged_selection_event_is_rejected_after_rehashing(
    tmp_path, verified_selection_protocol_factory
):
    _, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    annotation = json.loads(annotations.read_text(encoding="utf-8"))
    annotation["selection_option_bindings"]["A"][
        "normalized_event_id"
    ] = "forged-event"
    del annotation["annotation_sha256"]
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations, [annotation])

    with pytest.raises(RuntimeProtocolBindingError, match="absent from its candidate"):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


def test_selection_reverse_traversal_uses_reviewed_provenance_parent(
    tmp_path, verified_selection_protocol_factory
):
    sample, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    annotation = json.loads(annotations.read_text(encoding="utf-8"))
    annotation["selection_option_bindings"]["A"] = {
        "normalized_event_id": "event-a",
        "traversal": {
            "direction": "reverse",
            "from": "entity-a",
            "to": "root",
        },
        "parent_path": {
            "candidate_path_id": "selection-parent-reverse-a",
            "anchor": "selection-anchor-reverse-a",
            "event_ids": ["event-parent-reverse-a"],
        },
    }
    del annotation["annotation_sha256"]
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations, [annotation])

    materialize_runtime_protocol(
        corpus,
        provenance,
        annotations,
        output,
        reasoning_config_path=config,
        runtime_observations_path=observations,
    )
    loaded = load_runtime_protocol_jsonl(
        output,
        corpus_provenance_path=provenance,
        samples=(sample,),
    )
    prompt = json.loads(loaded[0].messages[1]["content"])
    candidate = next(
        row
        for row in prompt["untrusted_observed_candidate_triples"]
        if row["candidate_edge_id"] == "event-a"
    )
    assert candidate["grounded_path_extensions"] == [
        {
            "parent_path": {
                "anchor_id": "selection-anchor-reverse-a",
                "anchor_score": 0.73,
                "current_entity": "entity-a",
                "edge_ids": ["event-parent-reverse-a"],
            },
            "traversal": {
                "direction": "backward",
                "from": "entity-a",
                "to": "root",
            },
        }
    ]


def test_forged_selection_parent_is_rejected_after_rehashing(
    tmp_path, verified_selection_protocol_factory
):
    _, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    annotation = json.loads(annotations.read_text(encoding="utf-8"))
    annotation["selection_option_bindings"]["A"]["parent_path"][
        "candidate_path_id"
    ] = "forged-parent-path"
    del annotation["annotation_sha256"]
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations, [annotation])

    with pytest.raises(RuntimeProtocolBindingError, match="absent from provenance"):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


def test_selection_without_a_provenance_parent_path_fails_closed(
    tmp_path, verified_selection_protocol_factory
):
    sample, corpus, provenance_path, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["candidate_paths"] = []
    del provenance["evidence_sha256"]
    provenance["evidence_sha256"] = _canonical_sha256(provenance)
    _write_jsonl(provenance_path, [provenance])
    observations, observations_sha256 = _runtime_observations(
        tmp_path, sample, provenance
    )
    annotation = json.loads(annotations.read_text(encoding="utf-8"))
    annotation["evidence_sha256"] = provenance["evidence_sha256"]
    annotation["runtime_observations_sha256"] = observations_sha256
    del annotation["annotation_sha256"]
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations, [annotation])

    with pytest.raises(RuntimeProtocolBindingError, match="no provenance path"):
        materialize_runtime_protocol(
            corpus,
            provenance_path,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


def test_forged_selection_direction_is_rejected_after_rehashing(
    tmp_path, verified_selection_protocol_factory
):
    _, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    annotation = json.loads(annotations.read_text(encoding="utf-8"))
    annotation["selection_option_bindings"]["A"]["traversal"][
        "direction"
    ] = "reverse"
    del annotation["annotation_sha256"]
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations, [annotation])

    with pytest.raises(
        RuntimeProtocolBindingError, match="differs from the candidate canonical edge"
    ):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


def test_selection_limit_must_match_hash_bound_reasoning_config(
    tmp_path, verified_selection_protocol_factory
):
    _, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    annotation = json.loads(annotations.read_text(encoding="utf-8"))
    annotation["selection_limit"] = 8
    del annotation["annotation_sha256"]
    annotation["annotation_sha256"] = _canonical_sha256(annotation)
    _write_jsonl(annotations, [annotation])

    with pytest.raises(RuntimeProtocolBindingError, match="reasoning configuration"):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


def test_changed_reasoning_config_is_rejected_even_when_top_k_is_unchanged(
    tmp_path, verified_selection_protocol_factory
):
    _, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    config.write_text(
        '{"reasoning":{"max_depth":9,"top_k":7}}\n', encoding="utf-8"
    )

    with pytest.raises(RuntimeProtocolBindingError, match="config SHA-256 differs"):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


def test_missing_runtime_observation_fails_closed(
    tmp_path, verified_selection_protocol_factory
):
    _, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    rows = [
        json.loads(line)
        for line in observations.read_text(encoding="utf-8").splitlines()
    ]
    rows = [
        row
        for row in rows
        if not (
            row["normalized_event_id"] == "event-a"
            and row["context"]["kind"] == "candidate"
        )
    ]
    _rewrite_observations_and_rebind_review(observations, rows, annotations)

    with pytest.raises(RuntimeProtocolBindingError, match="missing runtime observation"):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


@pytest.mark.parametrize(
    ("mutation", "message"),
    (
        ("event", "event/context is absent from provenance"),
        ("context", "event/context is absent from provenance"),
        ("source", "event binding differs from provenance"),
    ),
)
def test_forged_or_unbound_runtime_observation_is_rejected_after_rehashing(
    tmp_path, verified_selection_protocol_factory, mutation, message
):
    _, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    rows = [
        json.loads(line)
        for line in observations.read_text(encoding="utf-8").splitlines()
    ]
    row = next(
        item
        for item in rows
        if item["normalized_event_id"] == "event-a"
        and item["context"]["kind"] == "candidate"
    )
    if mutation == "event":
        row["normalized_event_id"] = "forged-unbound-event"
    elif mutation == "context":
        row["context"]["candidate_id"] = "forged-candidate"
    else:
        row["event_binding_sha256"] = _canonical_sha256("forged-source-binding")
    del row["observation_sha256"]
    row["observation_sha256"] = _canonical_sha256(row)
    _rewrite_observations_and_rebind_review(observations, rows, annotations)

    with pytest.raises(RuntimeProtocolBindingError, match=message):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


def test_modified_runtime_score_is_rejected_by_observation_record_hash(
    tmp_path, verified_selection_protocol_factory
):
    _, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    rows = [
        json.loads(line)
        for line in observations.read_text(encoding="utf-8").splitlines()
    ]
    row = next(
        item
        for item in rows
        if item["normalized_event_id"] == "event-a"
        and item["context"]["kind"] == "candidate"
    )
    row["relation_importance_score"] = 999.0
    _rewrite_observations_and_rebind_review(observations, rows, annotations)

    with pytest.raises(RuntimeProtocolBindingError, match="observation SHA-256 mismatch"):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )


def test_source_declared_null_timestamp_is_preserved_not_defaulted(
    tmp_path, verified_selection_protocol_factory
):
    sample, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    rows = [
        json.loads(line)
        for line in observations.read_text(encoding="utf-8").splitlines()
    ]
    row = next(
        item
        for item in rows
        if item["normalized_event_id"] == "event-a"
        and item["context"]["kind"] == "candidate"
    )
    row["timestamp"] = None
    row["timestamp_status"] = "source-null"
    del row["observation_sha256"]
    row["observation_sha256"] = _canonical_sha256(row)
    _rewrite_observations_and_rebind_review(observations, rows, annotations)

    materialize_runtime_protocol(
        corpus,
        provenance,
        annotations,
        output,
        reasoning_config_path=config,
        runtime_observations_path=observations,
    )
    loaded = load_runtime_protocol_jsonl(
        output,
        corpus_provenance_path=provenance,
        samples=(sample,),
    )
    prompt = json.loads(loaded[0].messages[1]["content"])
    candidate = next(
        item
        for item in prompt["untrusted_observed_candidate_triples"]
        if item["candidate_edge_id"] == "event-a"
    )
    assert candidate["timestamp"] is None
    assert candidate["relation_importance_score"] > 0.5


def test_refuses_to_overwrite_different_existing_bytes(
    tmp_path, verified_selection_protocol_factory
):
    _, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )
    output.write_bytes(b"do-not-overwrite\n")

    with pytest.raises(RuntimeProtocolBindingError, match="refusing to overwrite"):
        materialize_runtime_protocol(
            corpus,
            provenance,
            annotations,
            output,
            reasoning_config_path=config,
            runtime_observations_path=observations,
        )
    assert output.read_bytes() == b"do-not-overwrite\n"


def test_cli_materialize_runtime_protocol_output_is_train_loader_ready(
    tmp_path, verified_selection_protocol_factory, capsys
):
    _, corpus, provenance, annotations, config, observations, output = _selection_inputs(
        tmp_path, verified_selection_protocol_factory
    )

    assert main(
        [
            "materialize-runtime-protocol",
            "--corpus",
            str(corpus),
            "--corpus-provenance",
            str(provenance),
            "--review-annotations",
            str(annotations),
            "--reasoning-config",
            str(config),
            "--runtime-observations",
            str(observations),
            "--output",
            str(output),
        ]
    ) == 0
    manifest = json.loads(capsys.readouterr().out)
    samples = load_jsonl(corpus)
    loaded = load_runtime_protocol_jsonl(
        output,
        corpus_provenance_path=provenance,
        samples=samples,
    )
    assert manifest["records"] == 1
    assert loaded[0].provenance_verified
