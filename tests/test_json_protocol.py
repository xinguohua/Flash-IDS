from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from attackweaver.backends import BackendResponseError, OpenAICompatibleBackend
from attackweaver.json_protocol import (
    StrictJSONObjectError,
    parse_strict_json_object,
)
from attackweaver.reasoning import (
    GroundedReasoner,
    ObservedTriple,
    PathExtensionCandidate,
    ReasoningPath,
)


@pytest.mark.parametrize(
    "content",
    [
        '{"selected_edge_ids":["e1"],"selected_edge_ids":[]}',
        '[{"selected_edge_ids":["e1"]}]',
        '```json\n{"selected_edge_ids":["e1"]}\n```',
        '{"score":NaN}',
        '{"nested":{"score":Infinity}}',
        '{"score":-Infinity}',
    ],
)
def test_shared_strict_json_rejects_ambiguous_or_non_object_payloads(content):
    with pytest.raises(StrictJSONObjectError):
        parse_strict_json_object(content)


def test_remote_backend_rejects_duplicate_json_keys(monkeypatch):
    class FakeCompletions:
        def create(self, **kwargs):
            del kwargs
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                '{"selected_edge_ids":["e1"],'
                                '"selected_edge_ids":[]}'
                            )
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            del kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setenv("ATTACKWEAVER_LLM_API_KEY", "test-only")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    backend = OpenAICompatibleBackend(model="test-model", seed=7)
    triple = ObservedTriple("e1", "process", "WRITE", "file", 1.0, 0.9)
    path = ReasoningPath("process")
    traversal = GroundedReasoner((triple,)).discover_candidates(path)[0]
    candidate = PathExtensionCandidate(path, traversal)

    with pytest.raises(BackendResponseError, match="strict JSON"):
        backend.select_candidates("report", (path,), (candidate,), 7)
