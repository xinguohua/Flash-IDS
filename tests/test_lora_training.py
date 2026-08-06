from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from attackweaver.lora import AlpacaSample, LoraTrainingConfig
from attackweaver.lora_training import (
    AttackWeaverLoraTrainer,
    IGNORE_INDEX,
    LoraPathError,
    OutputOnlyDataCollator,
    TRAINING_MANIFEST_NAME,
    tokenize_alpaca_sample,
)
import attackweaver.lora_training as lora_training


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
        output='{"selected_edge_ids":["e1"]}',
        source_dataset="otrf-training",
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

    def save_pretrained(self, output_dir):
        Path(output_dir, "tokenizer.json").write_text("tokenizer", encoding="utf-8")


class MockAutoModel:
    calls = []

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.calls.append((args, kwargs))
        return SimpleNamespace(name="base")


class MockLoraConfig:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls.append(kwargs)


class MockTrainingArguments:
    calls = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.calls.append(kwargs)


class MockTrainer:
    instances = []
    fail_once = False

    def __init__(self, **kwargs):
        self.kwargs = kwargs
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
        get_peft_model=lambda model, config: SimpleNamespace(base=model, lora=config),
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


def test_training_uses_paper_settings_and_writes_hashed_complete_manifest(
    tmp_path, monkeypatch
):
    MockTokenizer.load_calls.clear()
    MockAutoModel.calls.clear()
    MockLoraConfig.calls.clear()
    MockTrainingArguments.calls.clear()
    MockTrainer.instances.clear()
    monkeypatch.setattr(lora_training, "_load_training_stack", _stack)

    output = tmp_path / "adapter"
    trainer = AttackWeaverLoraTrainer(
        _config(), (_sample(),), require_paper_counts=False
    )
    result = trainer.train(output)

    assert result["status"] == "complete"
    assert result["corpus"]["total"] == 1
    assert result["training_contract"] == {
        "architecture": "causal_language_model",
        "prompt_format": "alpaca",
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


def test_interrupted_run_resumes_only_from_bound_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(lora_training, "_load_training_stack", _stack)
    output = tmp_path / "adapter"
    trainer = AttackWeaverLoraTrainer(
        _config(), (_sample(),), require_paper_counts=False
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
