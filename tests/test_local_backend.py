from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from attackweaver.backends import BackendResponseError
import attackweaver.local_backend as local_backend
from attackweaver.local_backend import TransformersLoraBackend
from attackweaver.lora_training import TRAINING_MANIFEST_NAME
from attackweaver.reasoning import GroundedReasoner, ObservedTriple, ReasoningPath


def _adapter(tmp_path: Path) -> Path:
    output = tmp_path / "adapter"
    output.mkdir()
    files = {
        "adapter_config.json": b"{}",
        "adapter_model.safetensors": b"adapter",
        "tokenizer.json": b"tokenizer",
    }
    artifacts = []
    for name, data in files.items():
        (output / name).write_bytes(data)
        artifacts.append(
            {
                "path": name,
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    revision = "0123456789abcdef"
    manifest = {
        "schema_version": 1,
        "status": "complete",
        "base_model": {
            "id": "Qwen/Qwen2.5-14B",
            "revision": revision,
            "revision_sha256": hashlib.sha256(revision.encode()).hexdigest(),
            "coordinate_sha256": hashlib.sha256(
                ("Qwen/Qwen2.5-14B\0" + revision).encode()
            ).hexdigest(),
        },
        "config": {"values": {}, "sha256": "a" * 64},
        "corpus": {"sha256": "b" * 64, "total": 3915},
        "training_contract": {},
        "artifacts": artifacts,
    }
    (output / TRAINING_MANIFEST_NAME).write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    return output


class MockTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    responses = []
    prompts = []
    load_calls = []

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.load_calls.append((args, kwargs))
        return cls()

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is False
        assert add_generation_prompt is True
        self.prompts.append(messages)
        return "QWEN-CHAT-PROMPT"

    def __call__(self, prompt, return_tensors):
        assert prompt == "QWEN-CHAT-PROMPT"
        assert return_tensors == "pt"
        return {
            "input_ids": torch.tensor([[10, 11, 12]]),
            "attention_mask": torch.tensor([[1, 1, 1]]),
        }

    def decode(self, completion_ids, skip_special_tokens):
        assert completion_ids.tolist() == [20, 21]
        assert skip_special_tokens is True
        return type(self).responses.pop(0)


class MockModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.generate_calls = []

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        return torch.tensor([[10, 11, 12, 20, 21]])


class MockAutoModel:
    calls = []
    model = MockModel()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.calls.append((args, kwargs))
        cls.model = MockModel()
        return cls.model


class MockPeftModel:
    calls = []

    @classmethod
    def from_pretrained(cls, model, adapter_path, is_trainable):
        cls.calls.append((model, adapter_path, is_trainable))
        return model


def _stack():
    return local_backend._InferenceStack(MockAutoModel, MockTokenizer, MockPeftModel)


def _candidate():
    triple = ObservedTriple("e1", "process", "write", "file", 1.0, 0.9)
    reasoner = GroundedReasoner((triple,))
    path = ReasoningPath("process")
    return triple, path, reasoner.discover_path_extensions((path,))[0]


def test_local_backend_loads_pinned_base_adapter_and_reuses_json_protocol(
    tmp_path, monkeypatch
):
    adapter = _adapter(tmp_path)
    MockTokenizer.responses = [
        '{"selected_edge_ids":["e1"]}',
        '{"covered":true,"covered_steps":["write"],"missing_steps":[]}',
    ]
    MockTokenizer.prompts = []
    MockAutoModel.calls = []
    MockPeftModel.calls = []
    monkeypatch.setattr(local_backend, "_load_inference_stack", _stack)

    backend = TransformersLoraBackend(adapter)
    triple, path, candidate = _candidate()
    assert backend.select_candidates("report", (path,), (candidate,), 7) == ("e1",)
    coverage = backend.assess_coverage("report", (path,), {"e1": triple})
    assert coverage.covered is True
    assert coverage.covered_steps == ("write",)

    args, kwargs = MockAutoModel.calls[-1]
    assert args == ("Qwen/Qwen2.5-14B",)
    assert kwargs == {
        "revision": "0123456789abcdef",
        "trust_remote_code": False,
    }
    assert MockPeftModel.calls[-1][2] is False
    generation = MockAutoModel.model.generate_calls[-1]
    assert generation["do_sample"] is False
    assert generation["temperature"] == 0.0
    assert generation["top_p"] == 1.0
    assert generation["max_new_tokens"] == 1024
    assert len(MockTokenizer.prompts) == 2
    assert MockTokenizer.prompts[0][0]["role"] == "system"

    usage = backend.usage
    assert usage.calls == 2
    assert usage.prompt_tokens == 6
    assert usage.generated_tokens == 4
    assert usage.total_tokens == 10
    assert usage.latency_seconds >= 0


@pytest.mark.parametrize(
    "response,match",
    [
        ('```json\n{"selected_edge_ids":["e1"]}\n```', "strict JSON"),
        ('{"selected_edge_ids":["e1"],"selected_edge_ids":[]}', "strict JSON"),
        ('{"selected_edge_ids":["unknown"]}', "unknown candidate"),
        ('{"selected_edge_ids":["e1","e1"]}', "unique"),
    ],
)
def test_local_selection_fails_closed_on_non_protocol_output(
    tmp_path, monkeypatch, response, match
):
    adapter = _adapter(tmp_path)
    MockTokenizer.responses = [response]
    monkeypatch.setattr(local_backend, "_load_inference_stack", _stack)
    backend = TransformersLoraBackend(adapter)
    _, path, candidate = _candidate()
    with pytest.raises(BackendResponseError, match=match):
        backend.select_candidates("report", (path,), (candidate,), 7)
    assert backend.usage.calls == 1


def test_adapter_artifact_tampering_is_rejected_before_model_load(tmp_path, monkeypatch):
    adapter = _adapter(tmp_path)
    (adapter / "adapter_model.safetensors").write_bytes(b"tampered")
    monkeypatch.setattr(local_backend, "_load_inference_stack", _stack)
    with pytest.raises(local_backend.LocalBackendError, match="mismatch"):
        TransformersLoraBackend(adapter)

