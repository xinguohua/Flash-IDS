"""Safe reasoning backends with strict, measured response contracts.

The OpenAI-compatible backend is an explicit paper-baseline execution path.
It reads endpoint credentials from environment variables, accepts strict JSON
only, and records the token, latency, and configured-price accounting needed
by the RQ6 artifact.  The deterministic backend supports fully offline
contract and integration verification.
"""

from __future__ import annotations

import os
import hashlib
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

from .json_protocol import StrictJSONObjectError, parse_strict_json_object
from .prompts import build_coverage_messages, build_selection_messages
from .reasoning import (
    CoverageDecision,
    ObservedTriple,
    PathExtensionCandidate,
    ReasoningPath,
)
from .query import canonical_json_sha256
from .usage_tracing import (
    UsageTraceAggregate,
    UsageTraceRecord,
    UsageTraceRecorder,
    aggregate_usage_trace_records,
)


class BackendResponseError(ValueError):
    """Raised when a remote backend violates the structured response contract."""


@dataclass(frozen=True)
class RemoteBackendUsage:
    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float
    estimated_cost_usd: float


class DeterministicScoreBackend:
    """Offline backend that deterministically prioritizes evidence scores.

    ``required_relations`` is a small test/offline coverage contract: each item
    is considered a report step and is covered when at least one returned path
    contains an observed edge with that relation.  With no requirements the
    backend never claims semantic coverage.
    """

    def __init__(self, required_relations: Sequence[str] = ()) -> None:
        relations = tuple(required_relations)
        if not all(isinstance(relation, str) and relation for relation in relations):
            raise ValueError("required_relations must contain non-empty strings")
        if len(set(relations)) != len(relations):
            raise ValueError("required_relations must be unique")
        self.required_relations = relations

    def select_candidates(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        candidates: Sequence[PathExtensionCandidate],
        limit: int,
    ) -> Sequence[str]:
        del report, paths

        def rank(
            candidate: PathExtensionCandidate,
        ) -> Tuple[float, int, float, str, str, Tuple[str, ...], str, str]:
            triple = candidate.traversal.triple
            missing_timestamp = 1 if triple.timestamp is None else 0
            timestamp = 0.0 if triple.timestamp is None else float(triple.timestamp)
            return (
                -float(triple.score),
                missing_timestamp,
                timestamp,
                triple.edge_id,
                candidate.parent_path.anchor_id,
                candidate.parent_path.edge_ids,
                candidate.traversal.traverse_to,
                candidate.traversal.direction,
            )

        selected = []
        seen = set()
        for candidate in sorted(candidates, key=rank):
            if candidate.edge_id in seen:
                continue
            seen.add(candidate.edge_id)
            selected.append(candidate.edge_id)
            if len(selected) == limit:
                break
        return tuple(selected)

    def assess_coverage(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        observed: Mapping[str, ObservedTriple],
    ) -> CoverageDecision:
        del report
        if not self.required_relations:
            return CoverageDecision(False)
        present_relations = {
            observed[edge_id].relation for path in paths for edge_id in path.edge_ids
        }
        covered_steps = tuple(
            relation for relation in self.required_relations if relation in present_relations
        )
        missing_steps = tuple(
            relation for relation in self.required_relations if relation not in present_relations
        )
        return CoverageDecision(
            covered=not missing_steps,
            covered_steps=covered_steps,
            missing_steps=missing_steps,
        )


class OpenAICompatibleBackend:
    """Explicit opt-in backend for an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        seed: int,
        model_env: str = "ATTACKWEAVER_LLM_MODEL",
        api_key_env: str = "ATTACKWEAVER_LLM_API_KEY",
        base_url_env: str = "ATTACKWEAVER_LLM_BASE_URL",
        input_cost_per_million_usd: float = 0.0,
        output_cost_per_million_usd: float = 0.0,
        usage_trace_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        resolved_model = model or os.environ.get(model_env)
        if not resolved_model:
            raise ValueError(
                f"an explicit model or the {model_env} environment variable is required"
            )
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ValueError(f"the {api_key_env} environment variable is required")
        base_url = os.environ.get(base_url_env, "https://api.openai.com/v1")
        if (
            isinstance(seed, bool)
            or not isinstance(seed, int)
            or seed < 0
            or seed > 2**63 - 1
        ):
            raise ValueError("seed must be an integer in [0, 2**63 - 1]")

        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised without the llm extra
            raise RuntimeError("install the project's 'llm' extra to use this backend") from exc

        self.model = resolved_model
        self.seed = seed
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        for name, value in (
            ("input_cost_per_million_usd", input_cost_per_million_usd),
            ("output_cost_per_million_usd", output_cost_per_million_usd),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{name} must be a non-negative number")
        self.input_cost_per_million_usd = float(input_cost_per_million_usd)
        self.output_cost_per_million_usd = float(output_cost_per_million_usd)
        self._lock = threading.Lock()
        self._calls = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._latency_seconds = 0.0
        self._usage_trace_recorder = (
            None if usage_trace_dir is None else UsageTraceRecorder(usage_trace_dir)
        )

    @property
    def usage_trace_records(self) -> Tuple[UsageTraceRecord, ...]:
        recorder = self._usage_trace_recorder
        return tuple() if recorder is None else recorder.records

    @property
    def usage_trace_aggregate(self) -> UsageTraceAggregate:
        """Reopen and independently aggregate every persisted provider source."""

        return aggregate_usage_trace_records(
            self.usage_trace_records, expected_provider_seed=self.seed
        )

    @property
    def usage(self) -> RemoteBackendUsage:
        with self._lock:
            cost = (
                self._prompt_tokens * self.input_cost_per_million_usd
                + self._completion_tokens * self.output_cost_per_million_usd
            ) / 1_000_000.0
            return RemoteBackendUsage(
                calls=self._calls,
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
                total_tokens=self._prompt_tokens + self._completion_tokens,
                latency_seconds=self._latency_seconds,
                estimated_cost_usd=cost,
            )

    def _complete(self, messages: Sequence[Mapping[str, str]]) -> Mapping[str, Any]:
        request_messages = [dict(message) for message in messages]
        request = {
            "model": self.model,
            "messages": request_messages,
            "temperature": 0,
            "top_p": 1,
            "max_tokens": 1024,
            "seed": self.seed,
        }
        messages_sha256 = canonical_json_sha256(request_messages)
        request_sha256 = canonical_json_sha256(request)
        started = time.perf_counter()
        response = self._client.chat.completions.create(**request)
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise BackendResponseError("backend response content must be text")
        raw_response_content_sha256 = hashlib.sha256(
            content.encode("utf-8")
        ).hexdigest()
        try:
            payload = parse_strict_json_object(content)
        except StrictJSONObjectError as exc:
            raise BackendResponseError("backend response is not strict JSON") from exc
        usage = getattr(response, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
        if (
            isinstance(prompt_tokens, bool)
            or not isinstance(prompt_tokens, int)
            or prompt_tokens < 0
            or isinstance(completion_tokens, bool)
            or not isinstance(completion_tokens, int)
            or completion_tokens < 0
        ):
            raise BackendResponseError("backend response must include token usage")
        response_id = getattr(response, "id", None)
        response_model = getattr(response, "model", None)
        created = getattr(response, "created", None)
        system_fingerprint = getattr(response, "system_fingerprint", None)
        if not isinstance(response_id, str) or not response_id.strip():
            raise BackendResponseError("backend response must include response id")
        if not isinstance(response_model, str) or not response_model.strip():
            raise BackendResponseError("backend response must include response model")
        if isinstance(created, bool) or not isinstance(created, int) or created < 0:
            raise BackendResponseError("backend response must include creation time")
        if system_fingerprint is not None and (
            not isinstance(system_fingerprint, str)
            or not system_fingerprint.strip()
        ):
            raise BackendResponseError(
                "backend system_fingerprint must be non-empty text or null"
            )
        if self._usage_trace_recorder is not None:
            self._usage_trace_recorder.record_provider_response(
                model=self.model,
                response_model=response_model,
                response_id=response_id,
                system_fingerprint=system_fingerprint,
                created=created,
                seed=self.seed,
                messages_sha256=messages_sha256,
                request_sha256=request_sha256,
                raw_response_content_sha256=raw_response_content_sha256,
                parsed_response_content_sha256=canonical_json_sha256(payload),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )
        with self._lock:
            self._calls += 1
            self._prompt_tokens += prompt_tokens
            self._completion_tokens += completion_tokens
            self._latency_seconds += time.perf_counter() - started
        return payload

    def select_candidates(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        candidates: Sequence[PathExtensionCandidate],
        limit: int,
    ) -> Sequence[str]:
        payload = self._complete(
            build_selection_messages(report, paths, candidates, limit)
        )
        if set(payload) != {"selected_edge_ids"}:
            raise BackendResponseError("selection response has an invalid schema")
        edge_ids = payload["selected_edge_ids"]
        if not isinstance(edge_ids, list) or not all(
            isinstance(edge_id, str) and edge_id for edge_id in edge_ids
        ):
            raise BackendResponseError("selected_edge_ids must be a JSON string array")
        if len(edge_ids) != len(set(edge_ids)):
            raise BackendResponseError("selected_edge_ids must be unique")
        if len(edge_ids) > limit:
            raise BackendResponseError("selection exceeds the requested global limit")
        allowed = {candidate.edge_id for candidate in candidates}
        if not set(edge_ids).issubset(allowed):
            raise BackendResponseError("selection contains an unknown candidate edge ID")
        return edge_ids

    def assess_coverage(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        observed: Mapping[str, ObservedTriple],
    ) -> CoverageDecision:
        payload = self._complete(build_coverage_messages(report, paths, observed))
        if set(payload) != {"covered", "covered_steps", "missing_steps"}:
            raise BackendResponseError("coverage response has an invalid schema")
        if not isinstance(payload["covered"], bool):
            raise BackendResponseError("covered must be a JSON boolean")
        if not isinstance(payload["covered_steps"], list) or not isinstance(
            payload["missing_steps"], list
        ):
            raise BackendResponseError("coverage step fields must be JSON arrays")
        if not all(
            isinstance(item, str)
            for item in payload["covered_steps"] + payload["missing_steps"]
        ):
            raise BackendResponseError("coverage steps must contain text")
        return CoverageDecision(
            covered=payload["covered"],
            covered_steps=tuple(payload["covered_steps"]),
            missing_steps=tuple(payload["missing_steps"]),
        )


__all__ = [
    "BackendResponseError",
    "DeterministicScoreBackend",
    "OpenAICompatibleBackend",
    "RemoteBackendUsage",
]
