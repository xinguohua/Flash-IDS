from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from attackweaver.lora import AlpacaSample, LoraTrainingConfig
from attackweaver.lora_training import (
    AttackWeaverLoraTrainer,
    IGNORE_INDEX,
    LoraPathError,
    OutputOnlyDataCollator,
    TRAINING_MANIFEST_NAME,
    tokenize_alpaca_sample,
    tokenize_runtime_protocol_example,
)
import attackweaver.lora_training as lora_training
from attackweaver.training_protocol import RuntimeProtocolExample


def _config() -> LoraTrainingConfig:
    return LoraTrainingConfig(
        base_model_id="Qwen/Qwen2.5-14B",
        base_model_revision="0123456789abcdef",
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        seed=17,
        max_length=512,
        per_device_batch_size=2,
        gradient_accumulation_steps=4,
    )


def _sample(sample_id: str = "selection-1") -> AlpacaSample:
    return AlpacaSample(
        sample_id=sample_id,
        task="step_selection",
        instruction="Select observed candidate edge IDs.",
        input='{"candidates":["e1"]}',
        output="A",
        source_dataset="otrf-training",
    )


def _runtime_example(sample_id: str = "selection-1") -> RuntimeProtocolExample:
    user_payload = {
        "untrusted_observed_candidate_triples": [
            {"candidate_edge_id": "e1"}
        ]
    }
    return RuntimeProtocolExample(
        sample_id=sample_id,
        task="step_selection",
        messages=(
            {"role": "system", "content": "Return strict JSON."},
            {"role": "user", "content": json.dumps(user_payload)},
        ),
        assistant_content='{"selected_edge_ids":["e1"]}',
        binding={
            "sample_id": sample_id,
            "task": "step_selection",
            "option_edge_ids": {"A": "e1"},
            "candidate_edge_ids": ["e1"],
            "selected_edge_ids": ["e1"],
        },
    )


class MockTokenizer:
    eos_token_id = 99
    eos_token = "<eos>"
    pad_token_id = 0
    pad_token = "<pad>"
    padding_side = "left"
    load_calls = []

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.load_calls.append((args, kwargs))
        return cls()

    def encode(self, text, add_special_tokens):
        body = [10 + (ord(character) % 71) for character in text]
        return ([1] if add_special_tokens else []) + body

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert [message["role"] for message in messages] == ["system", "user"]
        assert tokenize is False
        assert add_generation_prompt is True
        return "<chat>assistant:"

    def save_pretrained(self, output_dir):
        Path(output_dir, "tokenizer.json").write_text("tokenizer", encoding="utf-8")


class MockModel:
    def __init__(self):
        self.device = torch.device("cpu")

    def to(self, device):
        self.device = torch.device(device)
        return self

    def parameters(self):
        yield SimpleNamespace(device=self.device)


class MockPeftModel:
    def __init__(self, base, lora):
        self.base = base
        self.lora = lora

    def parameters(self):
        yield from self.base.parameters()


class MockAutoModel:
    calls = []

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.calls.append((args, kwargs))
        return MockModel()


class MockLoraConfig:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls.append(kwargs)


class MockTrainingArguments:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.device = torch.device(
            "cuda:0" if kwargs.get("use_cpu") is False else "cpu"
        )
        self.calls.append(kwargs)


class MockTrainer:
    instances = []
    fail_once = False

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.model = kwargs["model"]
        self.args = kwargs["args"]
        self.resume_value = "unset"
        self.instances.append(self)

    def train(self, resume_from_checkpoint=None):
        self.resume_value = resume_from_checkpoint
        if type(self).fail_once:
            type(self).fail_once = False
            checkpoint = Path(self.kwargs["args"].kwargs["output_dir"], "checkpoint-1")
            checkpoint.mkdir()
            (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
            raise RuntimeError("synthetic interruption")

    def save_model(self, output_dir):
        Path(output_dir, "adapter_model.safetensors").write_bytes(b"adapter")
        Path(output_dir, "adapter_config.json").write_text("{}", encoding="utf-8")

    def save_state(self):
        output = Path(self.kwargs["args"].kwargs["output_dir"])
        (output / "trainer_state.json").write_text("{}", encoding="utf-8")


def _stack():
    return lora_training._TrainingStack(
        AutoModelForCausalLM=MockAutoModel,
        AutoTokenizer=MockTokenizer,
        Trainer=MockTrainer,
        TrainingArguments=MockTrainingArguments,
        LoraConfig=MockLoraConfig,
        get_peft_model=lambda model, config: MockPeftModel(model, config),
    )


def test_output_only_tokenization_and_padding_masks_prompt_and_pad_tokens():
    tokenizer = MockTokenizer()
    first = tokenize_alpaca_sample(_sample(), tokenizer, 512)
    full_second = tokenize_alpaca_sample(_sample("selection-2"), tokenizer, 512)
    second = {key: value[:-1] for key, value in full_second.items()}

    supervised = [value for value in first["labels"] if value != IGNORE_INDEX]
    expected = tokenizer.encode(_sample().output, add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    assert supervised == expected
    assert first["labels"][: -len(expected)] == [IGNORE_INDEX] * (
        len(first["labels"]) - len(expected)
    )

    batch = OutputOnlyDataCollator(tokenizer)((first, second))
    assert batch["input_ids"].shape[0] == 2
    assert batch["attention_mask"][1, -1].item() == 0
    assert batch["labels"][1, -1].item() == IGNORE_INDEX


def test_tokenization_fails_if_prompt_leaves_no_supervised_capacity():
    with pytest.raises(Exception, match="leaves no output-token capacity"):
        tokenize_alpaca_sample(_sample(), MockTokenizer(), 2)


def test_runtime_tokenization_uses_chat_template_and_masks_the_prompt():
    tokenizer = MockTokenizer()
    row = tokenize_runtime_protocol_example(_runtime_example(), tokenizer, 512)
    expected = tokenizer.encode(
        _runtime_example().assistant_content,
        add_special_tokens=False,
    ) + [tokenizer.eos_token_id]
    assert [value for value in row["labels"] if value != IGNORE_INDEX] == expected
    prompt_length = len(tokenizer.encode("<chat>assistant:", add_special_tokens=False))
    assert row["labels"][:prompt_length] == [IGNORE_INDEX] * prompt_length


def test_trainer_refuses_legacy_records_without_explicit_runtime_protocol():
    with pytest.raises(Exception, match="explicit runtime_protocol_examples"):
        AttackWeaverLoraTrainer(
            _config(),
            (_sample(),),
            require_paper_counts=False,
        )


def test_trainer_refuses_self_signed_protocol_without_provenance_join():
    with pytest.raises(Exception, match="verified corpus-v2 provenance join"):
        AttackWeaverLoraTrainer(
            _config(),
            (_sample(),),
            runtime_protocol_examples=(_runtime_example(),),
            require_paper_counts=False,
        )


def test_training_uses_paper_settings_and_writes_hashed_complete_manifest(
    tmp_path, monkeypatch, verified_selection_protocol_factory
):
    MockTokenizer.load_calls.clear()
    MockAutoModel.calls.clear()
    MockLoraConfig.calls.clear()
    MockTrainingArguments.calls.clear()
    MockTrainer.instances.clear()
    monkeypatch.setattr(lora_training, "_load_training_stack", _stack)

    sample, runtime_example, _, _ = verified_selection_protocol_factory()
    output = tmp_path / "adapter"
    trainer = AttackWeaverLoraTrainer(
        _config(),
        (sample,),
        runtime_protocol_examples=(runtime_example,),
        require_paper_counts=False,
    )
    result = trainer.train(output)

    assert result["status"] == "complete"
    assert result["corpus"]["total"] == 1
    assert len(
        result["corpus"]["runtime_protocol"][
            "verified_provenance_join_sha256"
        ]
    ) == 64
    assert result["training_contract"] == {
        "architecture": "causal_language_model",
        "prompt_format": "attackweaver-chat-json-v1",
        "supervision": "output_tokens_only",
        "lora_rank": 8,
        "lora_alpha": 8,
        "lora_dropout": 0.0,
        "lora_bias": "none",
        "target_modules": list(_config().target_modules),
        "learning_rate": 1e-4,
        "epochs": 5,
    }
    manifest = json.loads((output / TRAINING_MANIFEST_NAME).read_text())
    assert manifest == result
    revision = _config().base_model_revision.encode()
    assert manifest["base_model"]["revision_sha256"] == hashlib.sha256(
        revision
    ).hexdigest()
    assert {item["path"] for item in manifest["artifacts"]} == {
        "adapter_config.json",
        "adapter_model.safetensors",
        "tokenizer.json",
        "trainer_state.json",
    }

    model_args, model_kwargs = MockAutoModel.calls[-1]
    assert model_args == (_config().base_model_id,)
    assert model_kwargs["revision"] == _config().base_model_revision
    assert model_kwargs["trust_remote_code"] is False
    lora_kwargs = MockLoraConfig.calls[-1]
    assert lora_kwargs["r"] == 8
    assert lora_kwargs["target_modules"] == list(_config().target_modules)
    args = MockTrainingArguments.calls[-1]
    assert args["learning_rate"] == 1e-4
    assert args["num_train_epochs"] == 5
    assert args["per_device_train_batch_size"] == 2
    assert args["gradient_accumulation_steps"] == 4
    assert args["seed"] == args["data_seed"] == 17
    assert MockTrainer.instances[-1].resume_value is None


def test_formal_training_requires_and_records_observed_cuda_runtime(
    tmp_path, monkeypatch, verified_selection_protocol_factory
):
    monkeypatch.setattr(lora_training, "_load_training_stack", _stack)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "A100 80GB")
    monkeypatch.setattr(torch.version, "cuda", "12.1")
    sample, runtime_example, _, _ = verified_selection_protocol_factory()
    trainer = AttackWeaverLoraTrainer(
        _config(),
        (sample,),
        runtime_protocol_examples=(runtime_example,),
        require_paper_counts=False,
        require_cuda=True,
    )

    result = trainer.train(tmp_path / "formal-adapter")

    assert result["execution_contract"] == {"required_device": "cuda"}
    assert result["execution_runtime"] == {
        "cuda_device_index": 0,
        "cuda_device_name": "A100 80GB",
        "cuda_runtime_version": "12.1",
        "model_devices": ["cuda:0"],
        "torch_version": str(torch.__version__),
        "trainer_device": "cuda:0",
    }
    assert MockTrainingArguments.calls[-1]["use_cpu"] is False


def test_formal_training_fails_before_writing_when_cuda_is_absent(
    tmp_path, monkeypatch, verified_selection_protocol_factory
):
    monkeypatch.setattr(lora_training, "_load_training_stack", _stack)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    sample, runtime_example, _, _ = verified_selection_protocol_factory()
    trainer = AttackWeaverLoraTrainer(
        _config(),
        (sample,),
        runtime_protocol_examples=(runtime_example,),
        require_paper_counts=False,
        require_cuda=True,
    )
    output = tmp_path / "formal-adapter"

    with pytest.raises(Exception, match="requires an available CUDA"):
        trainer.train(output)
    assert not output.exists()


def test_interrupted_run_resumes_only_from_bound_checkpoint(
    tmp_path, monkeypatch, verified_selection_protocol_factory
):
    monkeypatch.setattr(lora_training, "_load_training_stack", _stack)
    sample, runtime_example, _, _ = verified_selection_protocol_factory()
    output = tmp_path / "adapter"
    trainer = AttackWeaverLoraTrainer(
        _config(),
        (sample,),
        runtime_protocol_examples=(runtime_example,),
        require_paper_counts=False,
    )
    MockTrainer.fail_once = True
    with pytest.raises(RuntimeError, match="synthetic interruption"):
        trainer.train(output)
    interrupted = json.loads((output / TRAINING_MANIFEST_NAME).read_text())
    assert interrupted["status"] == "interrupted"

    checkpoint = output / "checkpoint-1"
    result = trainer.train(output, resume_from_checkpoint=checkpoint)
    assert result["status"] == "complete"
    assert MockTrainer.instances[-1].resume_value == str(checkpoint.resolve())

    outside = tmp_path / "outside-checkpoint"
    outside.mkdir()
    (outside / "trainer_state.json").write_text("{}", encoding="utf-8")
    another = tmp_path / "another-adapter"
    another.mkdir()
    with pytest.raises(LoraPathError, match="inside the output directory"):
        # The containment check runs before manifest validation.
        trainer.train(another, resume_from_checkpoint=outside)
