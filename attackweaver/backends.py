"""Safe reasoning backends.

The deterministic backend is the default and performs no I/O.  The optional
OpenAI-compatible backend is constructed explicitly, reads credentials and
endpoint settings from environment variables, and accepts strict JSON only.
"""

from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional, Sequence, Tuple

from .prompts import build_coverage_messages, build_selection_messages
from .reasoning import (
    CoverageDecision,
    ObservedTriple,
    PathExtensionCandidate,
    ReasoningPath,
)


class BackendResponseError(ValueError):
    """Raised when a remote backend violates the structured response contract."""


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
        model_env: str = "ATTACKWEAVER_LLM_MODEL",
        api_key_env: str = "ATTACKWEAVER_LLM_API_KEY",
        base_url_env: str = "ATTACKWEAVER_LLM_BASE_URL",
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

        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised without the llm extra
            raise RuntimeError("install the project's 'llm' extra to use this backend") from exc

        self.model = resolved_model
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def _complete(self, messages: Sequence[Mapping[str, str]]) -> Mapping[str, Any]:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=list(messages),
            temperature=0,
            top_p=1,
            max_tokens=1024,
        )
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise BackendResponseError("backend returned no textual JSON response")
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise BackendResponseError("backend response is not strict JSON") from exc
        if not isinstance(payload, dict):
            raise BackendResponseError("backend response must be a JSON object")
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
        if not isinstance(edge_ids, list):
            raise BackendResponseError("selected_edge_ids must be a JSON array")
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
        return CoverageDecision(
            covered=payload["covered"],
            covered_steps=tuple(payload["covered_steps"]),
            missing_steps=tuple(payload["missing_steps"]),
        )
