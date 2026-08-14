from __future__ import annotations

import json

import pytest

from attackweaver.lora import AlpacaSample
from attackweaver.reasoning import GroundedReasoner, ObservedTriple, ReasoningPath
from attackweaver.training_protocol import (
    RuntimeProtocolBindingError,
    RuntimeProtocolExample,
    adapt_coverage_sample,
    adapt_step_selection_sample,
)


def _selection_sample(output: str = "A") -> AlpacaSample:
    return AlpacaSample(
        sample_id="step-000001",
        task="step_selection",
        instruction="Select the matching option.",
        input="Report and A-D options",
        output=output,
        source_dataset="training-source",
    )


def _coverage_sample(output: str) -> AlpacaSample:
    return AlpacaSample(
        sample_id="coverage-000001",
        task="coverage_determination",
        instruction="Determine coverage.",
        input="Report steps and candidate paths",
        output=output,
        source_dataset="training-source",
    )


def _two_edge_path():
    observed = (
        ObservedTriple("edge-write", "browser", "WRITE", "payload", 1.0, 0.9),
        ObservedTriple("edge-exec", "payload", "EXEC", "shell", 2.0, 0.8),
    )
    reasoner = GroundedReasoner(observed)
    path = ReasoningPath("browser")
    first = reasoner.discover_candidates(path)[0]
    path = path.extend(first)
    second = reasoner.discover_candidates(path)[0]
    return observed, path.extend(second)


def test_selection_adapter_requires_and_preserves_real_candidate_edge_ids():
    triple = ObservedTriple("event-17", "browser", "WRITE", "file", 1.0, 0.9)
    reasoner = GroundedReasoner((triple,))
    path = ReasoningPath("browser")
    candidate = reasoner.discover_path_extensions((path,))[0]

    example = adapt_step_selection_sample(
        _selection_sample(),
        report="The browser writes a file.",
        paths=(path,),
        candidates=(candidate,),
        option_edge_ids={"A": "event-17", "B": None},
        limit=7,
    )

    assert json.loads(example.assistant_content) == {
        "selected_edge_ids": ["event-17"]
    }
    user_payload = json.loads(example.messages[1]["content"])
    assert user_payload["untrusted_observed_candidate_triples"][0][
        "candidate_edge_id"
    ] == "event-17"
    assert example.to_dict()["binding_sha256"] == example.binding_sha256


def test_runtime_protocol_record_persists_and_revalidates_complete_binding():
    triple = ObservedTriple("event-17", "browser", "WRITE", "file", 1.0, 0.9)
    reasoner = GroundedReasoner((triple,))
    path = ReasoningPath("browser")
    candidate = reasoner.discover_path_extensions((path,))[0]
    example = adapt_step_selection_sample(
        _selection_sample(),
        report="report",
        paths=(path,),
        candidates=(candidate,),
        option_edge_ids={"A": "event-17", "B": None},
        limit=7,
    )

    restored = type(example).from_dict(example.to_dict())
    assert restored == example
    assert restored.binding["selected_edge_ids"] == ["event-17"]

    tampered = dict(example.to_dict())
    tampered["binding"] = {**example.binding, "selected_edge_ids": ["invented"]}
    with pytest.raises(RuntimeProtocolBindingError):
        type(example).from_dict(tampered)

    forged = dict(example.to_dict())
    forged["messages"] = [dict(message) for message in forged["messages"]]
    user = json.loads(forged["messages"][1]["content"])
    user["untrusted_observed_candidate_triples"][0]["candidate_edge_id"] = "invented"
    forged["messages"][1]["content"] = json.dumps(user)
    forged["assistant_content"] = '{"selected_edge_ids":["invented"]}'
    forged["binding"] = {
        **example.binding,
        "candidate_edge_ids": ["invented"],
        "option_edge_ids": {"A": "invented", "B": None},
        "selected_edge_ids": ["invented"],
    }
    forged["binding_sha256"] = type(example)(
        sample_id=forged["sample_id"],
        task=forged["task"],
        messages=tuple(forged["messages"]),
        assistant_content=forged["assistant_content"],
        binding=forged["binding"],
    ).binding_sha256
    # The record is self-consistent, but it still cannot be accepted as proof
    # that the edge exists in a source graph. That check happens only in the
    # evidence-aware adapter, not in the JSON loader.
    assert type(example).from_dict(forged).binding["selected_edge_ids"] == [
        "invented"
    ]


def test_selection_adapter_rejects_selected_none_of_the_above_binding():
    triple = ObservedTriple("real-edge", "a", "READ", "b", 1.0, 0.7)
    reasoner = GroundedReasoner((triple,))
    path = ReasoningPath("a")
    candidate = reasoner.discover_path_extensions((path,))[0]
    with pytest.raises(RuntimeProtocolBindingError, match="none-of-the-above"):
        adapt_step_selection_sample(
            _selection_sample("A"),
            report="report",
            paths=(path,),
            candidates=(candidate,),
            option_edge_ids={"A": None, "B": "real-edge"},
            limit=7,
        )


@pytest.mark.parametrize("binding", [{}, {"A": "invented-edge"}])
def test_selection_adapter_refuses_missing_or_invented_edge_bindings(binding):
    triple = ObservedTriple("real-edge", "a", "READ", "b", 1.0, 0.7)
    reasoner = GroundedReasoner((triple,))
    path = ReasoningPath("a")
    candidate = reasoner.discover_path_extensions((path,))[0]

    with pytest.raises(RuntimeProtocolBindingError):
        adapt_step_selection_sample(
            _selection_sample(),
            report="report",
            paths=(path,),
            candidates=(candidate,),
            option_edge_ids=binding,
            limit=7,
        )


def test_coverage_adapter_requires_complete_step_and_path_evidence_binding():
    triples, path = _two_edge_path()
    observed = {triple.edge_id: triple for triple in triples}
    example = adapt_coverage_sample(
        _coverage_sample("True"),
        report="A write is followed by execution.",
        paths=(path,),
        observed=observed,
        report_step_ids=("step-write", "step-exec"),
        support_edge_ids_by_step={
            "step-write": ("edge-write",),
            "step-exec": ("edge-exec",),
        },
    )

    assert json.loads(example.assistant_content) == {
        "covered": True,
        "covered_steps": ["step-write", "step-exec"],
        "missing_steps": [],
    }


def test_coverage_adapter_rejects_fabricated_support_and_boolean_mismatch():
    triples, path = _two_edge_path()
    observed = {triple.edge_id: triple for triple in triples}

    with pytest.raises(RuntimeProtocolBindingError, match="outside supplied paths"):
        adapt_coverage_sample(
            _coverage_sample("True"),
            report="report",
            paths=(path,),
            observed=observed,
            report_step_ids=("step-write",),
            support_edge_ids_by_step={"step-write": ("invented-edge",)},
        )

    with pytest.raises(RuntimeProtocolBindingError, match="disagrees"):
        adapt_coverage_sample(
            _coverage_sample("True"),
            report="report",
            paths=(path,),
            observed=observed,
            report_step_ids=("step-write", "step-exec"),
            support_edge_ids_by_step={"step-write": ("edge-write",)},
        )


def test_loader_cross_validates_and_attests_corpus_v2_provenance(
    verified_selection_protocol_factory,
):
    sample, example, _, _ = verified_selection_protocol_factory()

    assert example.provenance_verified is True
    assert example.binding["source_provenance"]["record_sha256"] == (
        sample.record_sha256
    )
    assert example.binding["source_provenance"]["normalized_event_ids"] == [
        "event-a",
        "event-b",
        "event-c",
        "event-d",
    ]
    assert example.binding["source_provenance"]["prompt_sha256"] == (
        example.prompt_sha256
    )


def test_loader_rejects_prompt_swapping_even_when_binding_sha_still_matches(
    verified_selection_protocol_factory,
):
    def swap_report(payload):
        user = json.loads(payload["messages"][1]["content"])
        user["untrusted_report"] = "A different report with the same sample ID."
        payload["messages"][1]["content"] = json.dumps(user, sort_keys=True)

    with pytest.raises(RuntimeProtocolBindingError, match="report does not match"):
        verified_selection_protocol_factory(protocol_mutator=swap_report)


def test_loader_rejects_self_consistent_forged_event_id(
    verified_selection_protocol_factory,
):
    def forge_event(payload):
        user = json.loads(payload["messages"][1]["content"])
        user["untrusted_observed_candidate_triples"][0][
            "candidate_edge_id"
        ] = "invented-event"
        payload["messages"][1]["content"] = json.dumps(user, sort_keys=True)
        payload["assistant_content"] = '{"selected_edge_ids":["invented-event"]}'
        payload["binding"] = {
            **payload["binding"],
            "candidate_edge_ids": [
                "event-b",
                "event-c",
                "event-d",
                "invented-event",
            ],
            "option_edge_ids": {
                "A": "invented-event",
                "B": "event-b",
                "C": "event-c",
                "D": "event-d",
            },
            "selected_edge_ids": ["invented-event"],
        }
        forged = RuntimeProtocolExample(
            sample_id=payload["sample_id"],
            task=payload["task"],
            messages=tuple(payload["messages"]),
            assistant_content=payload["assistant_content"],
            binding=payload["binding"],
        )
        payload["binding_sha256"] = forged.binding_sha256

    with pytest.raises(RuntimeProtocolBindingError, match="provenance candidate event"):
        verified_selection_protocol_factory(protocol_mutator=forge_event)


def test_loader_rejects_tampered_provenance_hash(
    verified_selection_protocol_factory,
):
    def tamper_graph(provenance):
        provenance["canonical_graph"]["graph_sha256"] = "0" * 64

    with pytest.raises(RuntimeProtocolBindingError, match="evidence_sha256 mismatch"):
        verified_selection_protocol_factory(provenance_mutator=tamper_graph)


def test_coverage_loader_binds_every_runtime_path_event_to_provenance(
    verified_coverage_protocol_factory,
):
    _, example, _, _ = verified_coverage_protocol_factory()

    assert example.provenance_verified is True
    assert example.binding["source_provenance"]["normalized_event_ids"] == [
        "event-download",
        "event-exec",
    ]
    assert example.binding["source_provenance"]["coverage_support_scope"] == (
        "declared-step-map-with-provenance-path-membership"
    )


def test_coverage_loader_rejects_self_consistent_forged_path_event(
    verified_coverage_protocol_factory,
):
    def forge_path_event(payload):
        user = json.loads(payload["messages"][1]["content"])
        user["untrusted_observed_paths"][0]["steps"][0][
            "edge_id"
        ] = "invented-event"
        payload["messages"][1]["content"] = json.dumps(user, sort_keys=True)
        payload["binding"] = {
            **payload["binding"],
            "support_edge_ids_by_step": {
                "download": ["invented-event"],
                "execute": ["event-exec"],
            },
        }
        forged = RuntimeProtocolExample(
            sample_id=payload["sample_id"],
            task=payload["task"],
            messages=tuple(payload["messages"]),
            assistant_content=payload["assistant_content"],
            binding=payload["binding"],
        )
        payload["binding_sha256"] = forged.binding_sha256

    with pytest.raises(RuntimeProtocolBindingError, match="absent from corpus-v2"):
        verified_coverage_protocol_factory(protocol_mutator=forge_path_event)
