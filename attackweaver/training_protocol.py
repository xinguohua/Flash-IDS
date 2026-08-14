"""Bind legacy instruction records to the grounded runtime JSON protocol.

The released instruction corpus uses multiple-choice and boolean labels.  A
letter such as ``A`` is not an observed provenance-edge identity, so converting
it to the runtime protocol requires an explicit corpus-v2 provenance join.
Standalone records are only self-consistent; the loader below is the boundary
that verifies their report, graph, candidate, and event identities.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple, Union

from .corpus_v2 import PROVENANCE_VERSION, _validate_provenance_row
from .coverage_protocol import validate_evidence_bound_coverage
from .json_protocol import StrictJSONObjectError, parse_strict_json_object
from .lora import AlpacaSample
from .prompts import (
    ChatMessage,
    _SYSTEM_BOUNDARY,
    build_coverage_messages,
    build_selection_messages,
)
from .reasoning import (
    ObservedTriple,
    PathExtensionCandidate,
    PathStep,
    ReasoningPath,
    TraversalCandidate,
)


class RuntimeProtocolBindingError(ValueError):
    """Raised when a legacy label lacks a complete grounded binding."""


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _binding_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_PROVENANCE_FORMAT = "attackweaver-runtime-provenance-join-v1"
RUNTIME_PROTOCOL_REVIEW_FORMAT = "attackweaver-runtime-protocol-review-v3"
RUNTIME_OBSERVATION_FORMAT = "attackweaver-runtime-observation-v1"
RUNTIME_PROTOCOL_MATERIALIZATION_FORMAT = (
    "attackweaver-runtime-protocol-materialization-v3"
)
_SOURCE_PROVENANCE_FIELDS = {
    "candidate_ids",
    "canonical_edge_ids",
    "canonical_graph_file_sha256",
    "canonical_graph_sha256",
    "coverage_support_scope",
    "evidence_sha256",
    "format_version",
    "normalized_event_ids",
    "prompt_sha256",
    "provenance_format_version",
    "record_sha256",
    "report_byte_span",
    "report_file_sha256",
    "report_span_sha256",
    "selection_options",
    "source_dataset",
}


def _require_sha256(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise RuntimeProtocolBindingError(
            f"{field_name} must be lowercase SHA-256 hex"
        )
    return value


def _unique_text_array(value: object, *, field_name: str) -> Tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise RuntimeProtocolBindingError(f"{field_name} must be a string array")
    result = tuple(value)
    if len(result) != len(set(result)):
        raise RuntimeProtocolBindingError(f"{field_name} must be unique")
    return result


def _validate_source_provenance_structure(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != _SOURCE_PROVENANCE_FIELDS:
        raise RuntimeProtocolBindingError(
            "source_provenance has an invalid schema"
        )
    if value.get("format_version") != _SOURCE_PROVENANCE_FORMAT:
        raise RuntimeProtocolBindingError("unsupported source_provenance version")
    if value.get("provenance_format_version") != PROVENANCE_VERSION:
        raise RuntimeProtocolBindingError("unsupported corpus-v2 provenance version")
    if not isinstance(value.get("source_dataset"), str) or not str(
        value["source_dataset"]
    ).strip():
        raise RuntimeProtocolBindingError("source_dataset must be non-empty text")
    for field_name in (
        "record_sha256",
        "evidence_sha256",
        "report_file_sha256",
        "report_span_sha256",
        "canonical_graph_file_sha256",
        "canonical_graph_sha256",
        "prompt_sha256",
    ):
        _require_sha256(value[field_name], field_name=field_name)
    span = value.get("report_byte_span")
    if (
        not isinstance(span, Mapping)
        or set(span) != {"start", "end"}
        or isinstance(span.get("start"), bool)
        or not isinstance(span.get("start"), int)
        or isinstance(span.get("end"), bool)
        or not isinstance(span.get("end"), int)
        or span["start"] < 0
        or span["end"] <= span["start"]
    ):
        raise RuntimeProtocolBindingError("report_byte_span is invalid")
    _unique_text_array(value["candidate_ids"], field_name="candidate_ids")
    _unique_text_array(
        value["normalized_event_ids"], field_name="normalized_event_ids"
    )
    _unique_text_array(
        value["canonical_edge_ids"], field_name="canonical_edge_ids"
    )
    selection_options = value.get("selection_options")
    if selection_options is not None and (
        not isinstance(selection_options, Mapping)
        or not all(
            isinstance(label, str)
            and re.fullmatch(r"[A-Z]", label)
            and isinstance(candidate_id, str)
            and candidate_id
            for label, candidate_id in selection_options.items()
        )
    ):
        raise RuntimeProtocolBindingError("selection_options is invalid")
    if value.get("coverage_support_scope") not in {
        "not-applicable",
        "declared-step-map-with-provenance-path-membership",
    }:
        raise RuntimeProtocolBindingError("coverage_support_scope is invalid")
    return value


@dataclass(frozen=True)
class RuntimeProtocolExample:
    """One chat-formatted training example plus its binding identity."""

    sample_id: str
    task: str
    messages: Tuple[ChatMessage, ...]
    assistant_content: str
    binding: Mapping[str, object]
    _verified_join_sha256: Optional[str] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must be non-empty text")
        if self.task not in {"step_selection", "coverage_determination"}:
            raise ValueError("unsupported runtime training task")
        if len(self.messages) != 2 or tuple(
            message.get("role") for message in self.messages
        ) != ("system", "user"):
            raise ValueError("runtime training messages must be system then user")
        parse_strict_json_object(self.assistant_content)
        if not isinstance(self.binding, Mapping):
            raise ValueError("binding must be a JSON object")
        try:
            normalized_binding = json.loads(_canonical_json(self.binding))
        except (TypeError, ValueError) as exc:
            raise ValueError("binding must contain strict JSON values") from exc
        if not isinstance(normalized_binding, dict):
            raise ValueError("binding must be a JSON object")
        if normalized_binding.get("sample_id") != self.sample_id:
            raise ValueError("binding sample_id must match the runtime record")
        if normalized_binding.get("task") != self.task:
            raise ValueError("binding task must match the runtime record")
        user_payload = parse_strict_json_object(self.messages[1]["content"])
        target = parse_strict_json_object(self.assistant_content)
        if self.task == "step_selection":
            required_binding = {
                "candidate_edge_ids",
                "option_edge_ids",
                "sample_id",
                "selected_edge_ids",
                "task",
            }
            if frozenset(normalized_binding) not in {
                frozenset(required_binding),
                frozenset(required_binding | {"source_provenance"}),
            }:
                raise ValueError("selection binding has an invalid schema")
            bound_candidates = normalized_binding.get("candidate_edge_ids")
            bound_selected = normalized_binding.get("selected_edge_ids")
            bound_options = normalized_binding.get("option_edge_ids")
            if (
                not isinstance(bound_candidates, list)
                or not all(isinstance(edge_id, str) and edge_id for edge_id in bound_candidates)
                or len(bound_candidates) != len(set(bound_candidates))
                or not isinstance(bound_selected, list)
                or not all(isinstance(edge_id, str) and edge_id for edge_id in bound_selected)
                or len(bound_selected) != len(set(bound_selected))
                or not set(bound_selected).issubset(bound_candidates)
                or not isinstance(bound_options, Mapping)
                or not all(
                    isinstance(label, str)
                    and re.fullmatch(r"[A-Z]", label)
                    and (
                        edge_id is None
                        or isinstance(edge_id, str) and bool(edge_id)
                    )
                    for label, edge_id in bound_options.items()
                )
            ):
                raise ValueError("selection binding must use unique observed candidate IDs")
            grounded_options = [
                edge_id for edge_id in bound_options.values() if edge_id is not None
            ]
            if (
                len(grounded_options) != len(set(grounded_options))
                or not set(grounded_options).issubset(bound_candidates)
            ):
                raise ValueError(
                    "selection option bindings must be unique candidate edge IDs"
                )
            expected_target = {"selected_edge_ids": bound_selected}
            if target != expected_target:
                raise ValueError("selection target must match the persisted binding")
            candidates = user_payload.get("untrusted_observed_candidate_triples")
            if not isinstance(candidates, list):
                raise ValueError("selection user message lacks observed candidates")
            candidate_ids = {
                row.get("candidate_edge_id")
                for row in candidates
                if isinstance(row, Mapping)
            }
            if candidate_ids != set(bound_candidates):
                raise ValueError("selection candidates must match the persisted binding")
        else:
            required_binding = {
                "report_step_ids",
                "sample_id",
                "support_edge_ids_by_step",
                "task",
            }
            if frozenset(normalized_binding) not in {
                frozenset(required_binding),
                frozenset(required_binding | {"source_provenance"}),
            }:
                raise ValueError("coverage binding has an invalid schema")
            paths = user_payload.get("untrusted_observed_paths")
            if not isinstance(paths, list):
                raise ValueError("coverage user message lacks observed paths")
            allowed_edge_ids = []
            for path in paths:
                if not isinstance(path, Mapping) or not isinstance(path.get("steps"), list):
                    raise ValueError("coverage user message has an invalid observed path")
                for step in path["steps"]:
                    if not isinstance(step, Mapping) or not isinstance(step.get("edge_id"), str):
                        raise ValueError("coverage path step lacks an observed edge ID")
                    allowed_edge_ids.append(step["edge_id"])
            try:
                validate_evidence_bound_coverage(
                    target,
                    report_step_ids=normalized_binding.get("report_step_ids", []),
                    support_edge_ids_by_step=normalized_binding.get(
                        "support_edge_ids_by_step", {}
                    ),
                    allowed_edge_ids=allowed_edge_ids,
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "coverage target must match the persisted evidence binding"
                ) from exc
        if "source_provenance" in normalized_binding:
            _validate_source_provenance_structure(
                normalized_binding["source_provenance"]
            )
        object.__setattr__(self, "binding", normalized_binding)

    @property
    def binding_sha256(self) -> str:
        """Content identity of the complete, persisted evidence binding."""

        return _binding_sha256(self.binding)

    @property
    def prompt_sha256(self) -> str:
        """Identity of the exact system/user messages consumed by training."""

        return _binding_sha256([dict(message) for message in self.messages])

    @property
    def provenance_verified(self) -> bool:
        """Whether a loader verified this record against corpus-v2 provenance."""

        return (
            self._verified_join_sha256 is not None
            and _SHA256_RE.fullmatch(self._verified_join_sha256) is not None
            and "source_provenance" in self.binding
        )

    @property
    def verified_join_sha256(self) -> Optional[str]:
        """In-memory receipt for the verified corpus/protocol/provenance join."""

        return self._verified_join_sha256

    def to_dict(self) -> Mapping[str, object]:
        """Return the explicit chat record consumed by a runtime-aligned trainer."""

        return {
            "sample_id": self.sample_id,
            "task": self.task,
            "messages": [dict(message) for message in self.messages],
            "assistant_content": self.assistant_content,
            "binding": dict(self.binding),
            "binding_sha256": self.binding_sha256,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "RuntimeProtocolExample":
        """Load the exact on-disk runtime-training record schema."""

        expected = {
            "sample_id",
            "task",
            "messages",
            "assistant_content",
            "binding",
            "binding_sha256",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise RuntimeProtocolBindingError(
                "runtime-protocol record has an invalid schema"
            )
        raw_messages = value["messages"]
        if not isinstance(raw_messages, list):
            raise RuntimeProtocolBindingError(
                "runtime-protocol messages must be an array"
            )
        messages = []
        for message in raw_messages:
            if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
                raise RuntimeProtocolBindingError(
                    "runtime-protocol messages require only role and content"
                )
            role = message["role"]
            content = message["content"]
            if role not in {"system", "user"} or not isinstance(content, str):
                raise RuntimeProtocolBindingError(
                    "runtime-protocol message role/content is invalid"
                )
            messages.append({"role": role, "content": content})
        try:
            example = cls(
                sample_id=str(value["sample_id"]),
                task=str(value["task"]),
                messages=tuple(messages),
                assistant_content=str(value["assistant_content"]),
                binding=value["binding"],  # type: ignore[arg-type]
            )
            if value["binding_sha256"] != example.binding_sha256:
                raise RuntimeProtocolBindingError("binding SHA-256 mismatch")
            return example
        except (TypeError, ValueError) as exc:
            raise RuntimeProtocolBindingError(str(exc)) from exc


def _load_strict_jsonl_objects(
    path: Union[str, Path], *, artifact_name: str
) -> Tuple[Mapping[str, object], ...]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise RuntimeProtocolBindingError(
                    f"{artifact_name} JSONL line {line_number} is blank"
                )
            try:
                rows.append(parse_strict_json_object(line))
            except StrictJSONObjectError as exc:
                raise RuntimeProtocolBindingError(
                    f"invalid {artifact_name} record at line {line_number}: {exc}"
                ) from exc
    if not rows:
        raise RuntimeProtocolBindingError(f"{artifact_name} JSONL is empty")
    return tuple(rows)


def _verified_sample_payload(sample: AlpacaSample) -> Mapping[str, object]:
    payload = asdict(sample)
    observed_hash = payload.pop("record_sha256")
    record_sha256 = _require_sha256(
        observed_hash, field_name=f"sample {sample.sample_id!r} record_sha256"
    )
    if _binding_sha256(payload) != record_sha256:
        raise RuntimeProtocolBindingError(
            f"sample {sample.sample_id!r} record_sha256 mismatch"
        )
    payload["record_sha256"] = record_sha256
    return payload


def _prompt_payload(example: RuntimeProtocolExample) -> Mapping[str, object]:
    if example.messages[0].get("content") != _SYSTEM_BOUNDARY:
        raise RuntimeProtocolBindingError(
            f"runtime prompt system boundary differs for {example.sample_id!r}"
        )
    return parse_strict_json_object(example.messages[1]["content"])


def _report_identity(
    payload: Mapping[str, object], provenance: Mapping[str, object]
) -> None:
    report = payload.get("untrusted_report")
    report_evidence = provenance.get("report_evidence")
    if not isinstance(report, str) or not isinstance(report_evidence, Mapping):
        raise RuntimeProtocolBindingError("runtime prompt lacks bound report text")
    expected = _require_sha256(
        report_evidence.get("span_sha256"), field_name="report span SHA-256"
    )
    observed = hashlib.sha256(report.encode("utf-8")).hexdigest()
    if observed != expected:
        raise RuntimeProtocolBindingError(
            "runtime prompt report does not match the corpus-v2 report span"
        )


def _event_ids_for_candidate(candidate: Mapping[str, object]) -> Tuple[str, ...]:
    evidence = candidate.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        raise RuntimeProtocolBindingError("candidate provenance lacks event evidence")
    result = []
    for binding in evidence:
        if not isinstance(binding, Mapping):
            raise RuntimeProtocolBindingError("candidate event binding is invalid")
        event_id = binding.get("normalized_event_id")
        if not isinstance(event_id, str) or not event_id:
            raise RuntimeProtocolBindingError("candidate event ID is invalid")
        result.append(event_id)
    if len(result) != len(set(result)):
        raise RuntimeProtocolBindingError("candidate event IDs must be unique")
    return tuple(result)


def _validate_selection_join(
    example: RuntimeProtocolExample,
    payload: Mapping[str, object],
    provenance: Mapping[str, object],
) -> Tuple[Tuple[str, ...], Tuple[str, ...], Mapping[str, str]]:
    expected_fields = {
        "current_paths",
        "maximum_unique_edge_selections",
        "required_output_schema",
        "selection_rule",
        "task",
        "untrusted_observed_candidate_triples",
        "untrusted_report",
    }
    if set(payload) != expected_fields or payload.get("task") != (
        "select_report_relevant_observed_edges_globally"
    ):
        raise RuntimeProtocolBindingError("selection runtime prompt has an invalid schema")
    if payload.get("required_output_schema") != {
        "selected_edge_ids": ["candidate_edge_id"]
    }:
        raise RuntimeProtocolBindingError("selection output schema differs from runtime")
    limit = payload.get("maximum_unique_edge_selections")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise RuntimeProtocolBindingError("selection runtime limit is invalid")
    if payload.get("selection_rule") != (
        "Select no more than the global maximum from candidate_edge_id values. "
        "A repeated observed triple is listed once with every valid grounded "
        "parent-path extension."
    ):
        raise RuntimeProtocolBindingError("selection rule differs from runtime")

    raw_candidates = provenance.get("candidate_triples")
    raw_options = provenance.get("selection_options")
    if not isinstance(raw_candidates, list) or not isinstance(raw_options, Mapping):
        raise RuntimeProtocolBindingError(
            "selection corpus-v2 provenance lacks candidates/options"
        )
    candidate_by_id: dict[str, Mapping[str, object]] = {}
    for candidate in raw_candidates:
        if not isinstance(candidate, Mapping):
            raise RuntimeProtocolBindingError("candidate provenance is invalid")
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise RuntimeProtocolBindingError("candidate_id is invalid")
        candidate_by_id[candidate_id] = candidate
    selection_options = {
        str(label): str(candidate_id) for label, candidate_id in raw_options.items()
    }
    if set(selection_options.values()) != set(candidate_by_id):
        raise RuntimeProtocolBindingError(
            "selection options do not cover provenance candidates exactly"
        )

    bound_options = example.binding.get("option_edge_ids")
    if not isinstance(bound_options, Mapping) or set(bound_options) != set(
        selection_options
    ):
        raise RuntimeProtocolBindingError(
            "runtime option labels differ from corpus-v2 selection options"
        )
    chosen_event_to_candidate: dict[str, Mapping[str, object]] = {}
    for label, candidate_id in selection_options.items():
        event_id = bound_options.get(label)
        if not isinstance(event_id, str) or not event_id:
            raise RuntimeProtocolBindingError(
                "every corpus-v2 selection option requires an observed event ID"
            )
        candidate = candidate_by_id[candidate_id]
        if event_id not in _event_ids_for_candidate(candidate):
            raise RuntimeProtocolBindingError(
                f"option {label!r} is not bound to its provenance candidate event"
            )
        if event_id in chosen_event_to_candidate:
            raise RuntimeProtocolBindingError(
                "one observed event cannot represent multiple provenance options"
            )
        chosen_event_to_candidate[event_id] = candidate

    prompt_candidates = payload.get("untrusted_observed_candidate_triples")
    if not isinstance(prompt_candidates, list):
        raise RuntimeProtocolBindingError("selection prompt candidates are invalid")
    prompt_by_id: dict[str, Mapping[str, object]] = {}
    for candidate in prompt_candidates:
        if not isinstance(candidate, Mapping):
            raise RuntimeProtocolBindingError("selection prompt candidate is invalid")
        event_id = candidate.get("candidate_edge_id")
        if not isinstance(event_id, str) or not event_id or event_id in prompt_by_id:
            raise RuntimeProtocolBindingError(
                "selection prompt candidate event IDs must be unique"
            )
        prompt_by_id[event_id] = candidate
    if set(prompt_by_id) != set(chosen_event_to_candidate):
        raise RuntimeProtocolBindingError(
            "selection prompt contains candidates not adjudicated by corpus-v2 options"
        )
    for event_id, prompt_candidate in prompt_by_id.items():
        candidate = chosen_event_to_candidate[event_id]
        direction = prompt_candidate.get("observed_direction")
        expected_direction = {
            "source": candidate.get("head"),
            "relation": candidate.get("relation"),
            "target": candidate.get("tail"),
        }
        if direction != expected_direction:
            raise RuntimeProtocolBindingError(
                f"selection event {event_id!r} direction differs from provenance"
            )
    bound_candidate_ids = example.binding.get("candidate_edge_ids")
    if set(bound_candidate_ids) != set(prompt_by_id):  # type: ignore[arg-type]
        raise RuntimeProtocolBindingError(
            "selection binding candidate IDs differ from the verified prompt"
        )
    canonical_edges = tuple(
        sorted(
            {
                str(candidate["canonical_edge_id"])
                for candidate in chosen_event_to_candidate.values()
            }
        )
    )
    return tuple(sorted(prompt_by_id)), canonical_edges, selection_options


def _coverage_path_matches(
    runtime_path: Mapping[str, object], provenance_path: Mapping[str, object]
) -> Tuple[bool, Tuple[str, ...], Tuple[str, ...]]:
    if set(runtime_path) != {
        "anchor_id",
        "anchor_score",
        "current_entity",
        "steps",
    }:
        return False, (), ()
    runtime_steps = runtime_path.get("steps")
    provenance_steps = provenance_path.get("steps")
    if (
        not isinstance(runtime_steps, list)
        or not isinstance(provenance_steps, list)
        or len(runtime_steps) != len(provenance_steps)
    ):
        return False, (), ()
    event_ids = []
    canonical_edges = []
    for runtime_step, provenance_step in zip(runtime_steps, provenance_steps):
        if not isinstance(runtime_step, Mapping) or not isinstance(
            provenance_step, Mapping
        ):
            return False, (), ()
        if set(runtime_step) != {
            "edge_id",
            "observed_direction",
            "relation_importance_score",
            "source_entity_importance_score",
            "target_entity_importance_score",
            "timestamp",
            "traversal",
        }:
            return False, (), ()
        event_id = runtime_step.get("edge_id")
        if not isinstance(event_id, str) or not event_id:
            return False, (), ()
        evidence = provenance_step.get("evidence")
        if not isinstance(evidence, list) or event_id not in {
            binding.get("normalized_event_id")
            for binding in evidence
            if isinstance(binding, Mapping)
        }:
            return False, (), ()
        if runtime_step.get("observed_direction") != {
            "source": provenance_step.get("head"),
            "relation": provenance_step.get("relation"),
            "target": provenance_step.get("tail"),
        }:
            return False, (), ()
        if runtime_step.get("traversal") != {
            "from": provenance_step.get("traversal_entry"),
            "to": provenance_step.get("traversal_exit"),
        }:
            return False, (), ()
        event_ids.append(event_id)
        canonical_edges.append(str(provenance_step.get("canonical_edge_id")))
    return True, tuple(event_ids), tuple(canonical_edges)


def _validate_coverage_join(
    example: RuntimeProtocolExample,
    payload: Mapping[str, object],
    provenance: Mapping[str, object],
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    expected_fields = {
        "decision_rule",
        "required_output_schema",
        "task",
        "untrusted_observed_paths",
        "untrusted_report",
    }
    if set(payload) != expected_fields or payload.get("task") != (
        "assess_collective_attack_step_coverage"
    ):
        raise RuntimeProtocolBindingError("coverage runtime prompt has an invalid schema")
    if payload.get("required_output_schema") != {
        "covered": False,
        "covered_steps": ["report step identifier or short description"],
        "missing_steps": ["report step identifier or short description"],
    }:
        raise RuntimeProtocolBindingError("coverage output schema differs from runtime")
    if payload.get("decision_rule") != (
        "covered may be true only when the supplied observed paths "
        "collectively account for every attack step in the report"
    ):
        raise RuntimeProtocolBindingError("coverage rule differs from runtime")
    runtime_paths = payload.get("untrusted_observed_paths")
    provenance_paths = provenance.get("candidate_paths")
    if not isinstance(runtime_paths, list) or not isinstance(provenance_paths, list):
        raise RuntimeProtocolBindingError("coverage candidate paths are invalid")
    remaining = list(provenance_paths)
    event_ids = []
    canonical_edges = []
    for runtime_path in runtime_paths:
        if not isinstance(runtime_path, Mapping):
            raise RuntimeProtocolBindingError("coverage runtime path is invalid")
        match_index = None
        match_events: Tuple[str, ...] = ()
        match_edges: Tuple[str, ...] = ()
        for index, provenance_path in enumerate(remaining):
            if not isinstance(provenance_path, Mapping):
                continue
            matched, candidate_events, candidate_edges = _coverage_path_matches(
                runtime_path, provenance_path
            )
            if matched:
                match_index = index
                match_events = candidate_events
                match_edges = candidate_edges
                break
        if match_index is None:
            raise RuntimeProtocolBindingError(
                "coverage runtime path is absent from corpus-v2 provenance"
            )
        remaining.pop(match_index)
        event_ids.extend(match_events)
        canonical_edges.extend(match_edges)
    if remaining:
        raise RuntimeProtocolBindingError(
            "coverage runtime prompt omits corpus-v2 candidate paths"
        )
    if len(event_ids) != len(set(event_ids)):
        raise RuntimeProtocolBindingError(
            "coverage runtime paths repeat an observed event ID"
        )
    return tuple(sorted(event_ids)), tuple(sorted(set(canonical_edges)))


def _verified_source_binding(
    example: RuntimeProtocolExample,
    provenance: Mapping[str, object],
    sample_payload: Mapping[str, object],
    *,
    location: str,
) -> Mapping[str, object]:
    try:
        _validate_provenance_row(provenance, sample=sample_payload, location=location)
    except ValueError as exc:
        raise RuntimeProtocolBindingError(str(exc)) from exc
    payload = _prompt_payload(example)
    _report_identity(payload, provenance)
    if example.task == "step_selection":
        event_ids, canonical_edges, selection_options = _validate_selection_join(
            example, payload, provenance
        )
        support_scope = "not-applicable"
    else:
        event_ids, canonical_edges = _validate_coverage_join(
            example, payload, provenance
        )
        selection_options = None
        support_scope = "declared-step-map-with-provenance-path-membership"

    report = provenance["report_evidence"]
    graph = provenance["canonical_graph"]
    assert isinstance(report, Mapping) and isinstance(graph, Mapping)
    candidates = provenance["candidate_triples"]
    assert isinstance(candidates, list)
    source_binding: Mapping[str, object] = {
        "format_version": _SOURCE_PROVENANCE_FORMAT,
        "provenance_format_version": provenance["format_version"],
        "source_dataset": provenance["source_dataset"],
        "record_sha256": provenance["record_sha256"],
        "evidence_sha256": provenance["evidence_sha256"],
        "report_file_sha256": report["report_file_sha256"],
        "report_span_sha256": report["span_sha256"],
        "report_byte_span": dict(report["byte_span"]),  # type: ignore[arg-type]
        "canonical_graph_file_sha256": graph["graph_file_sha256"],
        "canonical_graph_sha256": graph["graph_sha256"],
        "candidate_ids": sorted(str(candidate["candidate_id"]) for candidate in candidates),
        "normalized_event_ids": list(event_ids),
        "canonical_edge_ids": list(canonical_edges),
        "selection_options": selection_options,
        "prompt_sha256": example.prompt_sha256,
        "coverage_support_scope": support_scope,
    }
    _validate_source_provenance_structure(source_binding)
    return source_binding


def load_runtime_protocol_jsonl(
    path: Union[str, Path],
    *,
    corpus_provenance_path: Union[str, Path],
    samples: Iterable[AlpacaSample],
) -> Tuple[RuntimeProtocolExample, ...]:
    """Load runtime records only after a strict corpus-v2 provenance join.

    The per-record SHA in the runtime JSONL proves only self-consistency.  This
    loader additionally verifies the corresponding corpus record and provenance
    row, exact report text, graph identity, and every candidate/path event ID.
    """

    protocol_payloads = _load_strict_jsonl_objects(
        path, artifact_name="runtime-protocol"
    )
    rows = []
    for line_number, payload in enumerate(protocol_payloads, start=1):
        try:
            rows.append(RuntimeProtocolExample.from_dict(payload))
        except RuntimeProtocolBindingError as exc:
            raise RuntimeProtocolBindingError(
                f"invalid runtime-protocol record at line {line_number}: {exc}"
            ) from exc
    sample_ids = [row.sample_id for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeProtocolBindingError(
            "runtime-protocol sample IDs must be unique"
        )

    provenance_rows = _load_strict_jsonl_objects(
        corpus_provenance_path, artifact_name="corpus-v2 provenance"
    )
    provenance_by_id = {}
    for row in provenance_rows:
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise RuntimeProtocolBindingError(
                "corpus-v2 provenance sample_id is invalid"
            )
        if sample_id in provenance_by_id:
            raise RuntimeProtocolBindingError(
                "corpus-v2 provenance sample IDs must be unique"
            )
        provenance_by_id[sample_id] = row
    sample_rows = tuple(samples)
    if not all(isinstance(sample, AlpacaSample) for sample in sample_rows):
        raise TypeError("samples must contain AlpacaSample values")
    sample_by_id = {sample.sample_id: sample for sample in sample_rows}
    if len(sample_by_id) != len(sample_rows):
        raise RuntimeProtocolBindingError("corpus sample IDs must be unique")
    if set(sample_ids) != set(provenance_by_id) or set(sample_ids) != set(sample_by_id):
        raise RuntimeProtocolBindingError(
            "runtime protocol, corpus, and corpus-v2 provenance must cover "
            "the same sample IDs exactly"
        )

    verified = []
    for example in rows:
        sample_payload = _verified_sample_payload(sample_by_id[example.sample_id])
        provenance = provenance_by_id[example.sample_id]
        source_binding = _verified_source_binding(
            example,
            provenance,
            sample_payload,
            location=f"corpus-v2 provenance for {example.sample_id!r}",
        )
        existing = example.binding.get("source_provenance")
        if existing is not None and existing != source_binding:
            raise RuntimeProtocolBindingError(
                f"runtime source_provenance differs for {example.sample_id!r}"
            )
        enriched_binding = dict(example.binding)
        enriched_binding["source_provenance"] = source_binding
        enriched = RuntimeProtocolExample(
            sample_id=example.sample_id,
            task=example.task,
            messages=example.messages,
            assistant_content=example.assistant_content,
            binding=enriched_binding,
        )
        receipt = _binding_sha256(
            {
                "sample": sample_payload,
                "provenance": provenance,
                "runtime_protocol": enriched.to_dict(),
            }
        )
        object.__setattr__(enriched, "_verified_join_sha256", receipt)
        verified.append(enriched)
    return tuple(verified)


def _selection_labels(output: str) -> Tuple[str, ...]:
    text = output.strip()
    if text.casefold() in {"none", "no selection", "none of the above"}:
        return tuple()
    labels = tuple(part.strip().upper() for part in text.split(","))
    if not labels or not all(re.fullmatch(r"[A-Z]", label) for label in labels):
        raise RuntimeProtocolBindingError(
            "step-selection output must be comma-separated option letters or 'none'"
        )
    if len(labels) != len(set(labels)):
        raise RuntimeProtocolBindingError("step-selection labels must be unique")
    return labels


def adapt_step_selection_sample(
    sample: AlpacaSample,
    *,
    report: str,
    paths: Sequence[ReasoningPath],
    candidates: Sequence[PathExtensionCandidate],
    option_edge_ids: Mapping[str, Optional[str]],
    limit: int,
) -> RuntimeProtocolExample:
    """Convert one option-label record using explicit observed-edge bindings.

    ``None`` may be bound to a genuine none-of-the-above option.  Every other
    bound value must already occur in ``candidates``; option text is never
    hashed or otherwise promoted into a synthetic edge identity.
    """

    if not isinstance(sample, AlpacaSample) or sample.task != "step_selection":
        raise RuntimeProtocolBindingError("sample must be a step-selection record")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise RuntimeProtocolBindingError("limit must be a positive integer")
    if not isinstance(option_edge_ids, Mapping) or not option_edge_ids:
        raise RuntimeProtocolBindingError(
            "an explicit option-to-observed-edge binding is required"
        )

    normalized: dict[str, Optional[str]] = {}
    for raw_label, edge_id in option_edge_ids.items():
        if not isinstance(raw_label, str):
            raise RuntimeProtocolBindingError("option labels must be text")
        label = raw_label.strip().upper()
        if not re.fullmatch(r"[A-Z]", label) or label in normalized:
            raise RuntimeProtocolBindingError("option labels must be unique A-Z letters")
        if edge_id is not None and (
            not isinstance(edge_id, str) or not edge_id.strip()
        ):
            raise RuntimeProtocolBindingError(
                "bound observed edge IDs must be non-empty text or null"
            )
        normalized[label] = None if edge_id is None else edge_id.strip()

    candidate_ids = {candidate.edge_id for candidate in candidates}
    grounded_ids = [edge_id for edge_id in normalized.values() if edge_id is not None]
    if len(grounded_ids) != len(set(grounded_ids)):
        raise RuntimeProtocolBindingError(
            "one observed edge ID cannot represent multiple answer options"
        )
    unknown = sorted(set(grounded_ids).difference(candidate_ids))
    if unknown:
        raise RuntimeProtocolBindingError(
            "option binding contains non-candidate observed edge IDs: "
            + ", ".join(unknown)
        )
    unbound = sorted(candidate_ids.difference(grounded_ids))
    if unbound:
        raise RuntimeProtocolBindingError(
            "every displayed candidate requires exactly one option binding: "
            + ", ".join(unbound)
        )

    labels = _selection_labels(sample.output)
    missing_labels = [label for label in labels if label not in normalized]
    if missing_labels:
        raise RuntimeProtocolBindingError(
            "selected option lacks an observed-edge binding: "
            + ", ".join(missing_labels)
        )
    null_selected = [label for label in labels if normalized[label] is None]
    if null_selected:
        raise RuntimeProtocolBindingError(
            "a selected option cannot be bound to none-of-the-above: "
            + ", ".join(null_selected)
        )
    selected_ids = tuple(
        edge_id
        for label in labels
        for edge_id in (normalized[label],)
        if edge_id is not None
    )
    if len(selected_ids) > limit:
        raise RuntimeProtocolBindingError("bound selection exceeds the runtime limit")

    target = _canonical_json({"selected_edge_ids": list(selected_ids)})
    binding = {
        "sample_id": sample.sample_id,
        "task": sample.task,
        "option_edge_ids": normalized,
        "candidate_edge_ids": sorted(candidate_ids),
        "selected_edge_ids": list(selected_ids),
    }
    return RuntimeProtocolExample(
        sample_id=sample.sample_id,
        task=sample.task,
        messages=build_selection_messages(report, paths, candidates, limit),
        assistant_content=target,
        binding=binding,
    )


def adapt_coverage_sample(
    sample: AlpacaSample,
    *,
    report: str,
    paths: Sequence[ReasoningPath],
    observed: Mapping[str, ObservedTriple],
    report_step_ids: Sequence[str],
    support_edge_ids_by_step: Mapping[str, Sequence[str]],
) -> RuntimeProtocolExample:
    """Convert a boolean record using explicit report-step/evidence bindings.

    Each declared covered step must cite at least one observed edge already in
    a supplied grounded path.  Missing steps are computed from the declared
    report-step universe, and the result must agree with the legacy boolean.
    """

    if not isinstance(sample, AlpacaSample) or sample.task != "coverage_determination":
        raise RuntimeProtocolBindingError("sample must be a coverage record")
    steps = tuple(report_step_ids)
    if not steps or not all(isinstance(step, str) and step.strip() for step in steps):
        raise RuntimeProtocolBindingError(
            "explicit non-empty report step IDs are required"
        )
    steps = tuple(step.strip() for step in steps)
    if len(steps) != len(set(steps)):
        raise RuntimeProtocolBindingError("report step IDs must be unique")
    if not isinstance(support_edge_ids_by_step, Mapping):
        raise RuntimeProtocolBindingError("step support must be an explicit mapping")

    unknown_steps = sorted(set(support_edge_ids_by_step).difference(steps))
    if unknown_steps:
        raise RuntimeProtocolBindingError(
            "support mapping contains unknown report step IDs: "
            + ", ".join(unknown_steps)
        )
    path_edge_ids = {
        edge_id for path in paths for edge_id in path.edge_ids
    }
    support: dict[str, Tuple[str, ...]] = {}
    for step in steps:
        if step not in support_edge_ids_by_step:
            continue
        edge_ids = tuple(support_edge_ids_by_step[step])
        if not edge_ids or not all(
            isinstance(edge_id, str) and edge_id for edge_id in edge_ids
        ):
            raise RuntimeProtocolBindingError(
                f"covered report step {step!r} requires observed edge IDs"
            )
        if len(edge_ids) != len(set(edge_ids)):
            raise RuntimeProtocolBindingError(
                f"support edge IDs for report step {step!r} must be unique"
            )
        ungrounded = sorted(set(edge_ids).difference(path_edge_ids))
        if ungrounded:
            raise RuntimeProtocolBindingError(
                f"report step {step!r} cites edges outside supplied paths: "
                + ", ".join(ungrounded)
            )
        absent = sorted(set(edge_ids).difference(observed))
        if absent:
            raise RuntimeProtocolBindingError(
                f"report step {step!r} cites unobserved edges: "
                + ", ".join(absent)
            )
        support[step] = edge_ids

    covered_steps = tuple(step for step in steps if step in support)
    missing_steps = tuple(step for step in steps if step not in support)
    covered = not missing_steps
    legacy_covered = sample.output.strip().casefold() == "true"
    if covered != legacy_covered:
        raise RuntimeProtocolBindingError(
            "explicit step/evidence binding disagrees with the legacy boolean label"
        )

    target = _canonical_json(
        {
            "covered": covered,
            "covered_steps": list(covered_steps),
            "missing_steps": list(missing_steps),
        }
    )
    validate_evidence_bound_coverage(
        parse_strict_json_object(target),
        report_step_ids=steps,
        support_edge_ids_by_step=support,
        allowed_edge_ids=tuple(sorted(path_edge_ids)),
    )
    binding = {
        "sample_id": sample.sample_id,
        "task": sample.task,
        "report_step_ids": list(steps),
        "support_edge_ids_by_step": {
            step: list(support[step]) for step in covered_steps
        },
    }
    return RuntimeProtocolExample(
        sample_id=sample.sample_id,
        task=sample.task,
        messages=build_coverage_messages(report, paths, observed),
        assistant_content=target,
        binding=binding,
    )


_CORPUS_V2_SAMPLE_FIELDS = {
    "sample_id",
    "task",
    "instruction",
    "input",
    "output",
    "source_dataset",
    "record_sha256",
}
_RUNTIME_PROTOCOL_REVIEW_FIELDS = {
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
_RUNTIME_OBSERVATION_FIELDS = {
    "format_version",
    "sample_id",
    "evidence_sha256",
    "context",
    "normalized_event_id",
    "canonical_edge_id",
    "event_binding_sha256",
    "timestamp",
    "timestamp_status",
    "path_anchor_score",
    "relation_importance_score",
    "source_entity_importance_score",
    "target_entity_importance_score",
    "scoring_run_id",
    "scoring_config_sha256",
    "scoring_artifact_sha256",
    "observation_sha256",
}


def _strict_corpus_v2_samples(path: Union[str, Path]) -> Tuple[AlpacaSample, ...]:
    payloads = _load_strict_jsonl_objects(path, artifact_name="corpus-v2")
    samples = []
    seen = set()
    for line_number, payload in enumerate(payloads, start=1):
        if set(payload) != _CORPUS_V2_SAMPLE_FIELDS:
            raise RuntimeProtocolBindingError(
                f"corpus-v2 record at line {line_number} has an invalid schema"
            )
        try:
            sample = AlpacaSample(**payload)  # type: ignore[arg-type]
            _verified_sample_payload(sample)
        except (TypeError, ValueError) as exc:
            raise RuntimeProtocolBindingError(
                f"invalid corpus-v2 record at line {line_number}: {exc}"
            ) from exc
        if sample.sample_id in seen:
            raise RuntimeProtocolBindingError("corpus-v2 sample IDs must be unique")
        seen.add(sample.sample_id)
        samples.append(sample)
    return tuple(samples)


def _rows_by_sample_id(
    rows: Sequence[Mapping[str, object]], *, artifact_name: str
) -> Mapping[str, Mapping[str, object]]:
    result = {}
    for line_number, row in enumerate(rows, start=1):
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise RuntimeProtocolBindingError(
                f"{artifact_name} sample_id at line {line_number} is invalid"
            )
        if sample_id in result:
            raise RuntimeProtocolBindingError(
                f"{artifact_name} sample IDs must be unique"
            )
        result[sample_id] = row
    return result


def _nonempty_exact_text(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise RuntimeProtocolBindingError(
            f"{field_name} must be non-empty text without surrounding whitespace"
        )
    return value


def _review_text_array(value: object, *, field_name: str) -> Tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise RuntimeProtocolBindingError(f"{field_name} must be a non-empty array")
    result = tuple(
        _nonempty_exact_text(item, field_name=f"{field_name} item")
        for item in value
    )
    if len(result) != len(set(result)):
        raise RuntimeProtocolBindingError(f"{field_name} must contain unique values")
    return result


def _review_annotation_identity(annotation: Mapping[str, object]) -> str:
    unhashed = dict(annotation)
    observed = _require_sha256(
        unhashed.pop("annotation_sha256", None),
        field_name="annotation_sha256",
    )
    if _binding_sha256(unhashed) != observed:
        raise RuntimeProtocolBindingError("review annotation SHA-256 mismatch")
    return observed


def _load_reasoning_selection_limit(
    path: Union[str, Path],
) -> Tuple[int, str]:
    config_path = Path(path)
    try:
        encoded = config_path.read_bytes()
        payload = parse_strict_json_object(encoded.decode("utf-8"))
    except (StrictJSONObjectError, UnicodeDecodeError) as exc:
        raise RuntimeProtocolBindingError(
            f"reasoning configuration is not strict JSON: {exc}"
        ) from exc
    reasoning = payload.get("reasoning")
    if not isinstance(reasoning, Mapping):
        raise RuntimeProtocolBindingError(
            "reasoning configuration requires a reasoning object"
        )
    selection_limit = reasoning.get("top_k")
    if (
        isinstance(selection_limit, bool)
        or not isinstance(selection_limit, int)
        or selection_limit <= 0
    ):
        raise RuntimeProtocolBindingError(
            "reasoning configuration reasoning.top_k must be a positive integer"
        )
    return selection_limit, hashlib.sha256(encoded).hexdigest()


def _validate_review_common(
    annotation: Mapping[str, object],
    *,
    sample: AlpacaSample,
    provenance: Mapping[str, object],
    reasoning_config_sha256: str,
    runtime_observations_sha256: str,
) -> None:
    if set(annotation) != _RUNTIME_PROTOCOL_REVIEW_FIELDS:
        raise RuntimeProtocolBindingError(
            f"review annotation for {sample.sample_id!r} has an invalid schema"
        )
    if annotation.get("format_version") != RUNTIME_PROTOCOL_REVIEW_FORMAT:
        raise RuntimeProtocolBindingError(
            f"review annotation for {sample.sample_id!r} has an unsupported version"
        )
    if annotation.get("sample_id") != sample.sample_id:
        raise RuntimeProtocolBindingError("review annotation sample_id mismatch")
    if annotation.get("record_sha256") != sample.record_sha256:
        raise RuntimeProtocolBindingError(
            f"review annotation record SHA-256 differs for {sample.sample_id!r}"
        )
    if annotation.get("evidence_sha256") != provenance.get("evidence_sha256"):
        raise RuntimeProtocolBindingError(
            f"review annotation evidence SHA-256 differs for {sample.sample_id!r}"
        )
    _require_sha256(annotation.get("record_sha256"), field_name="record_sha256")
    _require_sha256(
        annotation.get("evidence_sha256"), field_name="evidence_sha256"
    )
    if annotation.get("reasoning_config_sha256") != reasoning_config_sha256:
        raise RuntimeProtocolBindingError(
            f"review annotation reasoning-config SHA-256 differs for "
            f"{sample.sample_id!r}"
        )
    _require_sha256(
        annotation.get("reasoning_config_sha256"),
        field_name="reasoning_config_sha256",
    )
    if annotation.get("runtime_observations_sha256") != (
        runtime_observations_sha256
    ):
        raise RuntimeProtocolBindingError(
            f"review annotation runtime-observation SHA-256 differs for "
            f"{sample.sample_id!r}"
        )
    _require_sha256(
        annotation.get("runtime_observations_sha256"),
        field_name="runtime_observations_sha256",
    )
    _nonempty_exact_text(annotation.get("review_id"), field_name="review_id")
    _nonempty_exact_text(annotation.get("reviewer_id"), field_name="reviewer_id")
    report_text = annotation.get("report_text")
    if not isinstance(report_text, str) or not report_text:
        raise RuntimeProtocolBindingError("report_text must be non-empty text")
    report_evidence = provenance.get("report_evidence")
    if not isinstance(report_evidence, Mapping):
        raise RuntimeProtocolBindingError("provenance report evidence is invalid")
    expected_report_sha256 = _require_sha256(
        report_evidence.get("span_sha256"), field_name="report span SHA-256"
    )
    if hashlib.sha256(report_text.encode("utf-8")).hexdigest() != (
        expected_report_sha256
    ):
        raise RuntimeProtocolBindingError(
            f"reviewed report text differs from the bound span for {sample.sample_id!r}"
        )
    _review_annotation_identity(annotation)


def _candidate_observation_context(candidate_id: str) -> Mapping[str, object]:
    return {
        "kind": "candidate",
        "candidate_id": candidate_id,
        "candidate_path_id": None,
        "step_index": None,
    }


def _path_observation_context(
    candidate_path_id: str, step_index: int
) -> Mapping[str, object]:
    return {
        "kind": "path_step",
        "candidate_id": None,
        "candidate_path_id": candidate_path_id,
        "step_index": step_index,
    }


def _validate_observation_context(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != {
        "kind",
        "candidate_id",
        "candidate_path_id",
        "step_index",
    }:
        raise RuntimeProtocolBindingError(
            "runtime observation context has an invalid schema"
        )
    if value.get("kind") == "candidate":
        candidate_id = _nonempty_exact_text(
            value.get("candidate_id"), field_name="observation candidate_id"
        )
        if value.get("candidate_path_id") is not None or value.get(
            "step_index"
        ) is not None:
            raise RuntimeProtocolBindingError(
                "candidate observation context contains path fields"
            )
        return _candidate_observation_context(candidate_id)
    if value.get("kind") == "path_step":
        path_id = _nonempty_exact_text(
            value.get("candidate_path_id"),
            field_name="observation candidate_path_id",
        )
        step_index = value.get("step_index")
        if (
            value.get("candidate_id") is not None
            or isinstance(step_index, bool)
            or not isinstance(step_index, int)
            or step_index < 0
        ):
            raise RuntimeProtocolBindingError(
                "path observation context has invalid candidate/step fields"
            )
        return _path_observation_context(path_id, step_index)
    raise RuntimeProtocolBindingError("runtime observation context kind is invalid")


def _finite_observation_number(value: object, *, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise RuntimeProtocolBindingError(f"{field_name} must be a finite number")
    return float(value)


def _provenance_observation_contracts(
    provenance: Mapping[str, object],
) -> Mapping[Tuple[str, str], Tuple[str, Tuple[str, ...]]]:
    contracts = {}
    candidates = provenance.get("candidate_triples")
    paths = provenance.get("candidate_paths")
    if not isinstance(candidates, list) or not isinstance(paths, list):
        raise RuntimeProtocolBindingError("provenance observation contexts are invalid")

    def add_contract(
        *,
        context: Mapping[str, object],
        canonical_edge_id: object,
        evidence: object,
    ) -> None:
        edge_id = _require_sha256(
            canonical_edge_id, field_name="observation canonical_edge_id"
        )
        if not isinstance(evidence, list) or not evidence:
            raise RuntimeProtocolBindingError(
                "provenance observation context lacks event evidence"
            )
        by_event = {}
        for binding in evidence:
            if not isinstance(binding, Mapping):
                raise RuntimeProtocolBindingError(
                    "provenance event binding is invalid"
                )
            event_id = _nonempty_exact_text(
                binding.get("normalized_event_id"),
                field_name="normalized_event_id",
            )
            by_event.setdefault(event_id, set()).add(_binding_sha256(binding))
        context_key = _canonical_json(context)
        for event_id, binding_hashes in by_event.items():
            key = (context_key, event_id)
            if key in contracts:
                raise RuntimeProtocolBindingError(
                    "duplicate provenance runtime-observation context"
                )
            contracts[key] = (edge_id, tuple(sorted(binding_hashes)))

    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise RuntimeProtocolBindingError("candidate provenance is invalid")
        candidate_id = _nonempty_exact_text(
            candidate.get("candidate_id"), field_name="candidate_id"
        )
        add_contract(
            context=_candidate_observation_context(candidate_id),
            canonical_edge_id=candidate.get("canonical_edge_id"),
            evidence=candidate.get("evidence"),
        )
    for path in paths:
        if not isinstance(path, Mapping):
            raise RuntimeProtocolBindingError("candidate-path provenance is invalid")
        path_id = _nonempty_exact_text(
            path.get("candidate_path_id"), field_name="candidate_path_id"
        )
        steps = path.get("steps")
        if not isinstance(steps, list):
            raise RuntimeProtocolBindingError("candidate-path steps are invalid")
        for step_index, step in enumerate(steps):
            if not isinstance(step, Mapping):
                raise RuntimeProtocolBindingError("candidate-path step is invalid")
            add_contract(
                context=_path_observation_context(path_id, step_index),
                canonical_edge_id=step.get("canonical_edge_id"),
                evidence=step.get("evidence"),
            )
    return contracts


def _load_runtime_observations(
    path: Union[str, Path],
    *,
    provenance_by_id: Mapping[str, Mapping[str, object]],
) -> Mapping[Tuple[str, str, str], Mapping[str, object]]:
    rows = _load_strict_jsonl_objects(
        path, artifact_name="runtime observations"
    )
    contracts_by_sample = {
        sample_id: _provenance_observation_contracts(provenance)
        for sample_id, provenance in provenance_by_id.items()
    }
    result = {}
    for line_number, row in enumerate(rows, start=1):
        if set(row) != _RUNTIME_OBSERVATION_FIELDS:
            raise RuntimeProtocolBindingError(
                f"runtime observation at line {line_number} has an invalid schema"
            )
        if row.get("format_version") != RUNTIME_OBSERVATION_FORMAT:
            raise RuntimeProtocolBindingError(
                f"runtime observation at line {line_number} has an unsupported version"
            )
        sample_id = _nonempty_exact_text(
            row.get("sample_id"), field_name="observation sample_id"
        )
        provenance = provenance_by_id.get(sample_id)
        if provenance is None:
            raise RuntimeProtocolBindingError(
                f"runtime observation references unknown sample {sample_id!r}"
            )
        if row.get("evidence_sha256") != provenance.get("evidence_sha256"):
            raise RuntimeProtocolBindingError(
                f"runtime observation evidence SHA-256 differs for {sample_id!r}"
            )
        _require_sha256(row.get("evidence_sha256"), field_name="evidence_sha256")
        context = _validate_observation_context(row.get("context"))
        context_key = _canonical_json(context)
        event_id = _nonempty_exact_text(
            row.get("normalized_event_id"), field_name="normalized_event_id"
        )
        contract = contracts_by_sample[sample_id].get((context_key, event_id))
        if contract is None:
            raise RuntimeProtocolBindingError(
                f"runtime observation event/context is absent from provenance "
                f"for {sample_id!r}"
            )
        canonical_edge_id, allowed_binding_hashes = contract
        if row.get("canonical_edge_id") != canonical_edge_id:
            raise RuntimeProtocolBindingError(
                "runtime observation canonical edge differs from provenance"
            )
        event_binding_sha256 = _require_sha256(
            row.get("event_binding_sha256"), field_name="event_binding_sha256"
        )
        if event_binding_sha256 not in allowed_binding_hashes:
            raise RuntimeProtocolBindingError(
                "runtime observation event binding differs from provenance"
            )
        timestamp = row.get("timestamp")
        timestamp_status = row.get("timestamp_status")
        if timestamp is None:
            if timestamp_status != "source-null":
                raise RuntimeProtocolBindingError(
                    "null timestamp requires timestamp_status='source-null'"
                )
        else:
            _finite_observation_number(timestamp, field_name="timestamp")
            if timestamp_status != "observed":
                raise RuntimeProtocolBindingError(
                    "numeric timestamp requires timestamp_status='observed'"
                )
        path_anchor_score = row.get("path_anchor_score")
        if context.get("kind") == "candidate":
            if path_anchor_score is not None:
                raise RuntimeProtocolBindingError(
                    "candidate runtime observation must use a null path_anchor_score"
                )
        else:
            _finite_observation_number(
                path_anchor_score, field_name="path_anchor_score"
            )
        for field_name in (
            "relation_importance_score",
            "source_entity_importance_score",
            "target_entity_importance_score",
        ):
            _finite_observation_number(row.get(field_name), field_name=field_name)
        _nonempty_exact_text(row.get("scoring_run_id"), field_name="scoring_run_id")
        _require_sha256(
            row.get("scoring_config_sha256"), field_name="scoring_config_sha256"
        )
        _require_sha256(
            row.get("scoring_artifact_sha256"),
            field_name="scoring_artifact_sha256",
        )
        unhashed = dict(row)
        observed_hash = _require_sha256(
            unhashed.pop("observation_sha256", None),
            field_name="observation_sha256",
        )
        if _binding_sha256(unhashed) != observed_hash:
            raise RuntimeProtocolBindingError(
                f"runtime observation SHA-256 mismatch at line {line_number}"
            )
        key = (sample_id, context_key, event_id)
        if key in result:
            raise RuntimeProtocolBindingError(
                "runtime observation event/context rows must be unique"
            )
        result[key] = json.loads(_canonical_json(row))
    return result


def _require_runtime_observation(
    observations: Mapping[Tuple[str, str, str], Mapping[str, object]],
    *,
    sample_id: str,
    context: Mapping[str, object],
    event_id: str,
) -> Mapping[str, object]:
    row = observations.get((sample_id, _canonical_json(context), event_id))
    if row is None:
        raise RuntimeProtocolBindingError(
            f"missing runtime observation for sample {sample_id!r}, "
            f"event {event_id!r}, context {_canonical_json(context)}"
        )
    return row


def _observed_triple_from_runtime_observation(
    *,
    event_id: str,
    source: str,
    relation: str,
    target: str,
    observation: Mapping[str, object],
) -> ObservedTriple:
    timestamp = observation.get("timestamp")
    return ObservedTriple(
        edge_id=event_id,
        source=source,
        relation=relation,
        target=target,
        timestamp=timestamp,  # type: ignore[arg-type]
        relation_importance_score=_finite_observation_number(
            observation.get("relation_importance_score"),
            field_name="relation_importance_score",
        ),
        source_entity_importance_score=_finite_observation_number(
            observation.get("source_entity_importance_score"),
            field_name="source_entity_importance_score",
        ),
        target_entity_importance_score=_finite_observation_number(
            observation.get("target_entity_importance_score"),
            field_name="target_entity_importance_score",
        ),
    )


def _candidate_by_id(
    provenance: Mapping[str, object],
) -> Mapping[str, Mapping[str, object]]:
    candidates = provenance.get("candidate_triples")
    if not isinstance(candidates, list):
        raise RuntimeProtocolBindingError("candidate provenance is invalid")
    result = {}
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise RuntimeProtocolBindingError("candidate provenance is invalid")
        candidate_id = candidate.get("candidate_id")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise RuntimeProtocolBindingError("candidate_id is invalid")
        if candidate_id in result:
            raise RuntimeProtocolBindingError("candidate IDs must be unique")
        result[candidate_id] = candidate
    return result


def _provenance_paths_by_id(
    provenance: Mapping[str, object],
) -> Mapping[str, Mapping[str, object]]:
    paths = provenance.get("candidate_paths")
    if not isinstance(paths, list):
        raise RuntimeProtocolBindingError("candidate-path provenance is invalid")
    result = {}
    for path in paths:
        if not isinstance(path, Mapping):
            raise RuntimeProtocolBindingError("candidate-path provenance is invalid")
        path_id = path.get("candidate_path_id")
        if not isinstance(path_id, str) or not path_id:
            raise RuntimeProtocolBindingError("candidate_path_id is invalid")
        if path_id in result:
            raise RuntimeProtocolBindingError("candidate path IDs must be unique")
        result[path_id] = path
    return result


def _reviewed_parent_path(
    value: object,
    *,
    provenance_paths: Mapping[str, Mapping[str, object]],
    observations: Mapping[Tuple[str, str, str], Mapping[str, object]],
    sample_id: str,
    label: str,
) -> ReasoningPath:
    if not isinstance(value, Mapping) or set(value) != {
        "candidate_path_id",
        "anchor",
        "event_ids",
    }:
        raise RuntimeProtocolBindingError(
            f"selection option {label!r} parent_path has an invalid schema"
        )
    path_id = _nonempty_exact_text(
        value.get("candidate_path_id"), field_name="candidate_path_id"
    )
    provenance_path = provenance_paths.get(path_id)
    if provenance_path is None:
        raise RuntimeProtocolBindingError(
            f"selection option {label!r} parent path is absent from provenance"
        )
    anchor = _nonempty_exact_text(value.get("anchor"), field_name="parent anchor")
    event_ids = _review_text_array(
        value.get("event_ids"), field_name="parent_path.event_ids"
    )
    steps = provenance_path.get("steps")
    if not isinstance(steps, list) or len(event_ids) != len(steps):
        raise RuntimeProtocolBindingError(
            f"selection option {label!r} parent path must bind every "
            "provenance step exactly"
        )
    runtime_steps = []
    anchor_scores = []
    for step_index, (step, event_id) in enumerate(zip(steps, event_ids)):
        if not isinstance(step, Mapping):
            raise RuntimeProtocolBindingError("parent provenance step is invalid")
        evidence = step.get("evidence")
        if not isinstance(evidence, list) or event_id not in {
            binding.get("normalized_event_id")
            for binding in evidence
            if isinstance(binding, Mapping)
        }:
            raise RuntimeProtocolBindingError(
                f"selection option {label!r} parent event {event_id!r} is absent "
                f"from provenance step {step_index}"
            )
        observation = _require_runtime_observation(
            observations,
            sample_id=sample_id,
            context=_path_observation_context(path_id, step_index),
            event_id=event_id,
        )
        anchor_scores.append(
            _finite_observation_number(
                observation.get("path_anchor_score"),
                field_name="path_anchor_score",
            )
        )
        traverse_from = _nonempty_exact_text(
            step.get("traversal_entry"), field_name="parent traversal_entry"
        )
        traverse_to = _nonempty_exact_text(
            step.get("traversal_exit"), field_name="parent traversal_exit"
        )
        runtime_steps.append(PathStep(event_id, traverse_from, traverse_to))
    if not runtime_steps or anchor != runtime_steps[0].traverse_from:
        raise RuntimeProtocolBindingError(
            f"selection option {label!r} parent anchor differs from provenance"
        )
    if len(set(anchor_scores)) != 1:
        raise RuntimeProtocolBindingError(
            f"selection option {label!r} parent path has inconsistent anchor scores"
        )
    try:
        return ReasoningPath(
            anchor_id=anchor,
            anchor_score=anchor_scores[0],
            steps=tuple(runtime_steps),
        )
    except ValueError as exc:
        raise RuntimeProtocolBindingError(
            f"selection option {label!r} parent path is invalid: {exc}"
        ) from exc


def _materialize_selection_example(
    sample: AlpacaSample,
    provenance: Mapping[str, object],
    annotation: Mapping[str, object],
    *,
    selection_limit: int,
    observations: Mapping[Tuple[str, str, str], Mapping[str, object]],
) -> RuntimeProtocolExample:
    if any(
        annotation.get(field_name) is not None
        for field_name in (
            "coverage_path_event_ids",
            "coverage_report_step_ids",
            "coverage_support_event_ids_by_step",
        )
    ):
        raise RuntimeProtocolBindingError(
            f"selection review {sample.sample_id!r} must use null coverage fields"
        )
    annotated_limit = annotation.get("selection_limit")
    if (
        isinstance(annotated_limit, bool)
        or not isinstance(annotated_limit, int)
        or annotated_limit <= 0
        or annotated_limit != selection_limit
    ):
        raise RuntimeProtocolBindingError(
            f"selection limit for {sample.sample_id!r} differs from the bound "
            "reasoning configuration"
        )
    selected_by_label = annotation.get("selection_option_bindings")
    source_options = provenance.get("selection_options")
    if not isinstance(selected_by_label, Mapping) or not isinstance(
        source_options, Mapping
    ):
        raise RuntimeProtocolBindingError(
            f"selection review {sample.sample_id!r} lacks option/event bindings"
        )
    if set(selected_by_label) != set(source_options):
        raise RuntimeProtocolBindingError(
            f"selection review labels differ from provenance for {sample.sample_id!r}"
        )
    candidates_by_id = _candidate_by_id(provenance)
    provenance_paths = _provenance_paths_by_id(provenance)
    if not provenance_paths:
        raise RuntimeProtocolBindingError(
            f"selection sample {sample.sample_id!r} has no provenance path "
            "for a verifiable runtime parent context"
        )
    option_edge_ids = {}
    paths = []
    seen_paths = set()
    extensions = []
    used_event_ids = set()
    for label in sorted(source_options):
        candidate_id = source_options[label]
        if not isinstance(candidate_id, str) or candidate_id not in candidates_by_id:
            raise RuntimeProtocolBindingError(
                f"selection option {label!r} has an invalid candidate binding"
            )
        option_binding = selected_by_label[label]
        if not isinstance(option_binding, Mapping) or set(option_binding) != {
            "normalized_event_id",
            "traversal",
            "parent_path",
        }:
            raise RuntimeProtocolBindingError(
                f"selection option {label!r} binding has an invalid schema"
            )
        event_id = _nonempty_exact_text(
            option_binding.get("normalized_event_id"),
            field_name=f"selection option {label!r} normalized_event_id",
        )
        candidate = candidates_by_id[candidate_id]
        if event_id not in _event_ids_for_candidate(candidate):
            raise RuntimeProtocolBindingError(
                f"reviewed event for option {label!r} is absent from its candidate"
            )
        if event_id in used_event_ids:
            raise RuntimeProtocolBindingError(
                "one reviewed event cannot represent multiple selection options"
            )
        used_event_ids.add(event_id)
        observation = _require_runtime_observation(
            observations,
            sample_id=sample.sample_id,
            context=_candidate_observation_context(candidate_id),
            event_id=event_id,
        )
        triple = _observed_triple_from_runtime_observation(
            event_id=event_id,
            source=_nonempty_exact_text(candidate.get("head"), field_name="head"),
            relation=_nonempty_exact_text(
                candidate.get("relation"), field_name="relation"
            ),
            target=_nonempty_exact_text(candidate.get("tail"), field_name="tail"),
            observation=observation,
        )
        parent = _reviewed_parent_path(
            option_binding.get("parent_path"),
            provenance_paths=provenance_paths,
            observations=observations,
            sample_id=sample.sample_id,
            label=str(label),
        )
        reviewed_traversal = option_binding.get("traversal")
        if not isinstance(reviewed_traversal, Mapping) or set(
            reviewed_traversal
        ) != {"direction", "from", "to"}:
            raise RuntimeProtocolBindingError(
                f"selection option {label!r} traversal has an invalid schema"
            )
        direction = reviewed_traversal.get("direction")
        if direction not in {"forward", "reverse"}:
            raise RuntimeProtocolBindingError(
                f"selection option {label!r} traversal direction is invalid"
            )
        traverse_from = _nonempty_exact_text(
            reviewed_traversal.get("from"), field_name="traversal.from"
        )
        traverse_to = _nonempty_exact_text(
            reviewed_traversal.get("to"), field_name="traversal.to"
        )
        expected_traversal = (
            (triple.source, triple.target)
            if direction == "forward"
            else (triple.target, triple.source)
        )
        if (traverse_from, traverse_to) != expected_traversal:
            raise RuntimeProtocolBindingError(
                f"selection option {label!r} traversal differs from the "
                "candidate canonical edge"
            )
        if parent.current_entity != traverse_from:
            raise RuntimeProtocolBindingError(
                f"selection option {label!r} parent endpoint differs from traversal"
            )
        traversal = TraversalCandidate(
            triple=triple,
            traverse_from=traverse_from,
            traverse_to=traverse_to,
            direction="forward" if direction == "forward" else "backward",
        )
        try:
            extension = PathExtensionCandidate(parent, traversal)
        except ValueError as exc:
            raise RuntimeProtocolBindingError(
                f"selection candidate {candidate_id!r} cannot form a runtime path: {exc}"
            ) from exc
        if parent not in seen_paths:
            seen_paths.add(parent)
            paths.append(parent)
        extensions.append(extension)
        option_edge_ids[str(label)] = event_id
    return adapt_step_selection_sample(
        sample,
        report=str(annotation["report_text"]),
        paths=tuple(paths),
        candidates=tuple(extensions),
        option_edge_ids=option_edge_ids,
        limit=selection_limit,
    )


def _path_event_ids(
    annotation: Mapping[str, object],
    provenance: Mapping[str, object],
    *,
    sample_id: str,
    observations: Mapping[Tuple[str, str, str], Mapping[str, object]],
) -> Tuple[Tuple[ReasoningPath, ...], Mapping[str, ObservedTriple]]:
    selected_paths = annotation.get("coverage_path_event_ids")
    provenance_paths = provenance.get("candidate_paths")
    if not isinstance(selected_paths, Mapping) or not isinstance(
        provenance_paths, list
    ):
        raise RuntimeProtocolBindingError(
            f"coverage review {sample_id!r} lacks path/event bindings"
        )
    path_ids = []
    for path in provenance_paths:
        if not isinstance(path, Mapping):
            raise RuntimeProtocolBindingError("coverage provenance path is invalid")
        path_id = path.get("candidate_path_id")
        if not isinstance(path_id, str) or not path_id:
            raise RuntimeProtocolBindingError("candidate_path_id is invalid")
        path_ids.append(path_id)
    if set(selected_paths) != set(path_ids):
        raise RuntimeProtocolBindingError(
            f"coverage review path IDs differ from provenance for {sample_id!r}"
        )

    runtime_paths = []
    observed = {}
    globally_used_events = set()
    for path in provenance_paths:
        assert isinstance(path, Mapping)
        path_id = str(path["candidate_path_id"])
        steps = path.get("steps")
        event_ids = selected_paths[path_id]
        if not isinstance(steps, list) or not isinstance(event_ids, list):
            raise RuntimeProtocolBindingError(
                f"coverage path {path_id!r} has an invalid event selection"
            )
        if len(event_ids) != len(steps) or not event_ids:
            raise RuntimeProtocolBindingError(
                f"coverage path {path_id!r} requires one event per provenance step"
            )
        runtime_steps = []
        anchor_scores = []
        for step_index, (step, event_id) in enumerate(zip(steps, event_ids)):
            if not isinstance(step, Mapping):
                raise RuntimeProtocolBindingError("coverage provenance step is invalid")
            if not isinstance(event_id, str) or not event_id:
                raise RuntimeProtocolBindingError(
                    f"coverage path {path_id!r} step {step_index} lacks an event ID"
                )
            evidence = step.get("evidence")
            if not isinstance(evidence, list) or event_id not in {
                binding.get("normalized_event_id")
                for binding in evidence
                if isinstance(binding, Mapping)
            }:
                raise RuntimeProtocolBindingError(
                    f"reviewed event {event_id!r} is absent from path {path_id!r} "
                    f"step {step_index}"
                )
            if event_id in globally_used_events:
                raise RuntimeProtocolBindingError(
                    "coverage paths cannot reuse one normalized event ID"
                )
            globally_used_events.add(event_id)
            head = _nonempty_exact_text(step.get("head"), field_name="head")
            relation = _nonempty_exact_text(
                step.get("relation"), field_name="relation"
            )
            tail = _nonempty_exact_text(step.get("tail"), field_name="tail")
            entry = _nonempty_exact_text(
                step.get("traversal_entry"), field_name="traversal_entry"
            )
            exit_node = _nonempty_exact_text(
                step.get("traversal_exit"), field_name="traversal_exit"
            )
            observation = _require_runtime_observation(
                observations,
                sample_id=sample_id,
                context=_path_observation_context(path_id, step_index),
                event_id=event_id,
            )
            anchor_scores.append(
                _finite_observation_number(
                    observation.get("path_anchor_score"),
                    field_name="path_anchor_score",
                )
            )
            observed[event_id] = _observed_triple_from_runtime_observation(
                event_id=event_id,
                source=head,
                relation=relation,
                target=tail,
                observation=observation,
            )
            runtime_steps.append(PathStep(event_id, entry, exit_node))
        if len(set(anchor_scores)) != 1:
            raise RuntimeProtocolBindingError(
                f"coverage path {path_id!r} has inconsistent anchor scores"
            )
        runtime_paths.append(
            ReasoningPath(
                anchor_id=runtime_steps[0].traverse_from,
                anchor_score=anchor_scores[0],
                steps=tuple(runtime_steps),
            )
        )
    return tuple(runtime_paths), observed


def _materialize_coverage_example(
    sample: AlpacaSample,
    provenance: Mapping[str, object],
    annotation: Mapping[str, object],
    *,
    observations: Mapping[Tuple[str, str, str], Mapping[str, object]],
) -> RuntimeProtocolExample:
    if annotation.get("selection_option_bindings") is not None:
        raise RuntimeProtocolBindingError(
            f"coverage review {sample.sample_id!r} must use a null selection field"
        )
    if annotation.get("selection_limit") is not None:
        raise RuntimeProtocolBindingError(
            f"coverage review {sample.sample_id!r} must use a null selection_limit"
        )
    report_steps = _review_text_array(
        annotation.get("coverage_report_step_ids"),
        field_name="coverage_report_step_ids",
    )
    support_raw = annotation.get("coverage_support_event_ids_by_step")
    if not isinstance(support_raw, Mapping):
        raise RuntimeProtocolBindingError(
            "coverage_support_event_ids_by_step must be an explicit object"
        )
    unknown_steps = sorted(set(support_raw).difference(report_steps))
    if unknown_steps:
        raise RuntimeProtocolBindingError(
            "coverage support contains unknown report steps: "
            + ", ".join(unknown_steps)
        )
    support = {
        str(step): _review_text_array(
            edge_ids,
            field_name=f"coverage support for {step!r}",
        )
        for step, edge_ids in support_raw.items()
    }
    paths, observed = _path_event_ids(
        annotation,
        provenance,
        sample_id=sample.sample_id,
        observations=observations,
    )
    chosen_events = {edge_id for path in paths for edge_id in path.edge_ids}
    unsupported = sorted(
        {
            edge_id
            for edge_ids in support.values()
            for edge_id in edge_ids
            if edge_id not in chosen_events
        }
    )
    if unsupported:
        raise RuntimeProtocolBindingError(
            "coverage support cites events outside reviewed paths: "
            + ", ".join(unsupported)
        )
    return adapt_coverage_sample(
        sample,
        report=str(annotation["report_text"]),
        paths=paths,
        observed=observed,
        report_step_ids=report_steps,
        support_edge_ids_by_step=support,
    )


def _enrich_materialized_example(
    example: RuntimeProtocolExample,
    *,
    provenance: Mapping[str, object],
    sample_payload: Mapping[str, object],
) -> RuntimeProtocolExample:
    source_binding = _verified_source_binding(
        example,
        provenance,
        sample_payload,
        location=f"corpus-v2 provenance for {example.sample_id!r}",
    )
    binding = dict(example.binding)
    binding["source_provenance"] = source_binding
    return RuntimeProtocolExample(
        sample_id=example.sample_id,
        task=example.task,
        messages=example.messages,
        assistant_content=example.assistant_content,
        binding=binding,
    )


def _runtime_protocol_jsonl_bytes(
    examples: Sequence[RuntimeProtocolExample],
) -> bytes:
    return b"".join(
        (_canonical_json(example.to_dict()) + "\n").encode("utf-8")
        for example in examples
    )


def _accept_identical_existing_output(path: Path, payload: bytes) -> bool:
    if path.is_symlink():
        raise RuntimeProtocolBindingError(
            f"runtime-protocol output cannot be a symbolic link: {path}"
        )
    if not path.exists():
        return False
    if not path.is_file():
        raise RuntimeProtocolBindingError(
            f"runtime-protocol output must be a regular file: {path}"
        )
    if path.read_bytes() != payload:
        raise RuntimeProtocolBindingError(
            "refusing to overwrite an existing runtime-protocol with different bytes"
        )
    return True


def _publish_runtime_protocol(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if _accept_identical_existing_output(path, payload):
        return
    descriptor, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            # Linking a complete temporary file gives no-observe-partial and
            # no-clobber semantics, including a concurrent creator race.
            os.link(temporary_name, path)
        except FileExistsError:
            _accept_identical_existing_output(path, payload)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def _file_sha256(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def materialize_runtime_protocol(
    corpus_path: Union[str, Path],
    corpus_provenance_path: Union[str, Path],
    review_annotations_path: Union[str, Path],
    output_path: Union[str, Path],
    *,
    reasoning_config_path: Union[str, Path],
    runtime_observations_path: Union[str, Path],
) -> Mapping[str, object]:
    """Build deterministic runtime prompts from source evidence and review.

    Corpus-v2 intentionally does not contain report text or the semantic
    coverage-step annotation.  This materializer therefore requires a strict,
    content-addressed review row for every sample and rejects missing or
    provenance-inconsistent choices instead of deriving them from legacy input
    prose.  Selection parent paths must resolve completely to provenance paths,
    and the selection limit must match the SHA-bound reasoning configuration.
    Every prompt-visible timestamp and score must come from a separately
    hash-bound, event/context/source-bound runtime-observation record.
    """

    corpus_file = Path(corpus_path)
    provenance_file = Path(corpus_provenance_path)
    annotations_file = Path(review_annotations_path)
    observations_file = Path(runtime_observations_path)
    output_file = Path(output_path)
    selection_limit, reasoning_config_sha256 = _load_reasoning_selection_limit(
        reasoning_config_path
    )
    samples = _strict_corpus_v2_samples(corpus_file)
    sample_by_id = {sample.sample_id: sample for sample in samples}
    provenance_rows = _load_strict_jsonl_objects(
        provenance_file, artifact_name="corpus-v2 provenance"
    )
    annotation_rows = _load_strict_jsonl_objects(
        annotations_file, artifact_name="runtime-protocol review annotations"
    )
    provenance_by_id = _rows_by_sample_id(
        provenance_rows, artifact_name="corpus-v2 provenance"
    )
    annotation_by_id = _rows_by_sample_id(
        annotation_rows, artifact_name="runtime-protocol review annotations"
    )
    expected_ids = set(sample_by_id)
    if set(provenance_by_id) != expected_ids or set(annotation_by_id) != expected_ids:
        raise RuntimeProtocolBindingError(
            "corpus, provenance, and review annotations must cover the same "
            "sample IDs exactly"
        )
    sample_payload_by_id = {
        sample.sample_id: _verified_sample_payload(sample) for sample in samples
    }
    for sample in samples:
        try:
            _validate_provenance_row(
                provenance_by_id[sample.sample_id],
                sample=sample_payload_by_id[sample.sample_id],
                location=f"corpus-v2 provenance for {sample.sample_id!r}",
            )
        except ValueError as exc:
            raise RuntimeProtocolBindingError(str(exc)) from exc
    runtime_observations_sha256 = _file_sha256(observations_file)
    runtime_observations = _load_runtime_observations(
        observations_file,
        provenance_by_id=provenance_by_id,
    )
    if _file_sha256(observations_file) != runtime_observations_sha256:
        raise RuntimeProtocolBindingError(
            "runtime-observation artifact changed during materialization"
        )

    review_ids = set()
    examples = []
    counts = {"step_selection": 0, "coverage_determination": 0}
    for sample in samples:
        sample_payload = sample_payload_by_id[sample.sample_id]
        provenance = provenance_by_id[sample.sample_id]
        annotation = annotation_by_id[sample.sample_id]
        _validate_review_common(
            annotation,
            sample=sample,
            provenance=provenance,
            reasoning_config_sha256=reasoning_config_sha256,
            runtime_observations_sha256=runtime_observations_sha256,
        )
        review_id = str(annotation["review_id"])
        if review_id in review_ids:
            raise RuntimeProtocolBindingError("review IDs must be unique")
        review_ids.add(review_id)
        if sample.task == "step_selection":
            example = _materialize_selection_example(
                sample,
                provenance,
                annotation,
                selection_limit=selection_limit,
                observations=runtime_observations,
            )
        else:
            example = _materialize_coverage_example(
                sample,
                provenance,
                annotation,
                observations=runtime_observations,
            )
        examples.append(
            _enrich_materialized_example(
                example,
                provenance=provenance,
                sample_payload=sample_payload,
            )
        )
        counts[sample.task] += 1

    payload = _runtime_protocol_jsonl_bytes(examples)
    _publish_runtime_protocol(output_file, payload)
    # Re-run the public loader against the completed artifact.  This ensures
    # the exact bytes consumed by train-lora satisfy the same three-way join.
    verified = load_runtime_protocol_jsonl(
        output_file,
        corpus_provenance_path=provenance_file,
        samples=samples,
    )
    if len(verified) != len(samples):  # pragma: no cover - defensive invariant
        raise RuntimeProtocolBindingError("materialized runtime-protocol is incomplete")
    return {
        "format_version": RUNTIME_PROTOCOL_MATERIALIZATION_FORMAT,
        "output": str(output_file),
        "records": len(examples),
        "counts": counts,
        "runtime_protocol_sha256": hashlib.sha256(payload).hexdigest(),
        "corpus_sha256": _file_sha256(corpus_file),
        "corpus_provenance_sha256": _file_sha256(provenance_file),
        "review_annotations_sha256": _file_sha256(annotations_file),
        "reasoning_config_sha256": reasoning_config_sha256,
        "runtime_observations_sha256": runtime_observations_sha256,
        "selection_limit": selection_limit,
    }


__all__ = [
    "RUNTIME_OBSERVATION_FORMAT",
    "RUNTIME_PROTOCOL_MATERIALIZATION_FORMAT",
    "RUNTIME_PROTOCOL_REVIEW_FORMAT",
    "RuntimeProtocolBindingError",
    "RuntimeProtocolExample",
    "adapt_coverage_sample",
    "adapt_step_selection_sample",
    "load_runtime_protocol_jsonl",
    "materialize_runtime_protocol",
]
