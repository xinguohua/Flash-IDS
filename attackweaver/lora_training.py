"""Executable, resumable LoRA training for the paper's Qwen reasoner.

The lightweight corpus/configuration contracts live in :mod:`attackweaver.lora`.
This module adds the optional Transformers/PEFT execution layer without making
those packages import-time dependencies of AttackWeaver.  It deliberately
trains only on output tokens: prompt tokens and padding positions receive the
causal-LM ignore label ``-100``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import tempfile
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .lora import (
    AlpacaSample,
    EvaluationManifest,
    LoraTrainingConfig,
    render_alpaca,
    validate_paper_corpus,
)


TRAINING_MANIFEST_NAME = "attackweaver_training_manifest.json"
TRAINING_MANIFEST_SCHEMA_VERSION = 1
IGNORE_INDEX = -100


class LoraTrainingError(RuntimeError):
    """Base class for LoRA execution failures."""


class LoraPathError(LoraTrainingError):
    """Raised when an output or resume path is unsafe or ambiguous."""


class LoraCheckpointError(LoraTrainingError):
    """Raised when a checkpoint does not match the requested training run."""


class LoraDependencyError(LoraTrainingError):
    """Raised when the optional Transformers/PEFT stack is unavailable."""


@dataclass(frozen=True)
class _TrainingStack:
    AutoModelForCausalLM: Any
    AutoTokenizer: Any
    Trainer: Any
    TrainingArguments: Any
    LoraConfig: Any
    get_peft_model: Any


def _load_training_stack() -> _TrainingStack:
    """Load optional training libraries only when training is requested."""

    try:
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:  # pragma: no cover - depends on optional extras
        raise LoraDependencyError(
            "install the project's 'training' extra to train the Qwen LoRA adapter"
        ) from exc
    return _TrainingStack(
        AutoModelForCausalLM=AutoModelForCausalLM,
        AutoTokenizer=AutoTokenizer,
        Trainer=Trainer,
        TrainingArguments=TrainingArguments,
        LoraConfig=LoraConfig,
        get_peft_model=get_peft_model,
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _config_manifest(config: LoraTrainingConfig) -> Mapping[str, object]:
    # Round-trip through canonical JSON so tuples have the same representation
    # in memory, on disk, and after a checkpoint manifest is reloaded.
    values = json.loads(_canonical_json(asdict(config)).decode("utf-8"))
    return {
        "values": values,
        "sha256": _sha256_bytes(_canonical_json(values)),
    }


def _base_model_manifest(config: LoraTrainingConfig) -> Mapping[str, str]:
    revision = config.base_model_revision.encode("utf-8")
    coordinate = (
        config.base_model_id + "\0" + config.base_model_revision
    ).encode("utf-8")
    return {
        "id": config.base_model_id,
        "revision": config.base_model_revision,
        "revision_sha256": _sha256_bytes(revision),
        "coordinate_sha256": _sha256_bytes(coordinate),
    }


def _reject_symlink_components(path: Path) -> None:
    """Reject existing symlinks in a user-supplied filesystem path."""

    absolute = path.absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current = current / component
        if current.exists() and current.is_symlink():
            raise LoraPathError(f"symlink path components are not allowed: {current}")


def _safe_output_directory(path: Union[str, Path]) -> Path:
    if isinstance(path, str) and not path.strip():
        raise LoraPathError("output directory must be explicit")
    candidate = Path(path).expanduser()
    if ".." in candidate.parts:
        raise LoraPathError("output directory cannot contain parent traversal")
    _reject_symlink_components(candidate)
    resolved = candidate.resolve(strict=False)
    filesystem_root = Path(resolved.anchor)
    if resolved == filesystem_root or resolved == Path.home().resolve():
        raise LoraPathError("refusing to use a filesystem root or home directory")
    if resolved.exists() and not resolved.is_dir():
        raise LoraPathError("output path exists and is not a directory")
    return resolved


def _safe_resume_directory(path: Union[str, Path], output_dir: Path) -> Path:
    candidate = Path(path).expanduser()
    if ".." in candidate.parts:
        raise LoraPathError("resume directory cannot contain parent traversal")
    _reject_symlink_components(candidate)
    resolved = candidate.resolve(strict=True)
    if not resolved.is_dir():
        raise LoraCheckpointError("resume checkpoint must be a directory")
    try:
        resolved.relative_to(output_dir)
    except ValueError as exc:
        raise LoraPathError("resume checkpoint must be inside the output directory") from exc
    if not (resolved / "trainer_state.json").is_file():
        raise LoraCheckpointError("resume checkpoint lacks trainer_state.json")
    return resolved


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def _read_json_object(path: Path) -> Mapping[str, object]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise LoraCheckpointError(f"cannot read training manifest: {exc}") from exc
    if not isinstance(payload, dict):
        raise LoraCheckpointError("training manifest must be a JSON object")
    return payload


def _encode(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    try:
        encoded = tokenizer.encode(text, add_special_tokens=add_special_tokens)
    except (AttributeError, TypeError, ValueError) as exc:
        raise LoraTrainingError(f"tokenizer could not encode an Alpaca field: {exc}") from exc
    if isinstance(encoded, Tensor):
        encoded = encoded.detach().cpu().tolist()
    if not isinstance(encoded, list) or not all(
        isinstance(token, int) and not isinstance(token, bool) and token >= 0
        for token in encoded
    ):
        raise LoraTrainingError("tokenizer.encode must return non-negative integer IDs")
    return encoded


def tokenize_alpaca_sample(
    sample: AlpacaSample,
    tokenizer: Any,
    max_length: int,
) -> Mapping[str, list[int]]:
    """Tokenize one validated sample and mask every non-output token.

    Prompt and answer are encoded separately so the exact causal-LM boundary is
    known.  If the prompt consumes the complete context window, training fails
    instead of silently creating a sample with no supervised tokens.
    """

    if not isinstance(sample, AlpacaSample):
        raise TypeError("sample must be an already validated AlpacaSample")
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError("max_length must be a positive integer")

    rendered = render_alpaca(sample)
    prefix = rendered[: -len(sample.output)]
    prefix_ids = _encode(tokenizer, prefix, add_special_tokens=True)
    output_ids = _encode(tokenizer, sample.output, add_special_tokens=False)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    has_eos = False
    if eos_token_id is not None:
        if (
            isinstance(eos_token_id, bool)
            or not isinstance(eos_token_id, int)
            or eos_token_id < 0
        ):
            raise LoraTrainingError("tokenizer eos_token_id must be a non-negative integer")
        if not output_ids or output_ids[-1] != eos_token_id:
            output_ids.append(eos_token_id)
        has_eos = True
    if not output_ids:
        raise LoraTrainingError("the Alpaca output produced no supervised tokens")
    if len(prefix_ids) >= max_length:
        raise LoraTrainingError(
            f"sample {sample.sample_id!r} prompt leaves no output-token capacity"
        )
    available = max_length - len(prefix_ids)
    if len(output_ids) > available:
        output_ids = output_ids[:available]
        # Preserve an explicit sequence terminator when answer truncation is
        # unavoidable; otherwise every long answer teaches a run-on output.
        if has_eos and eos_token_id is not None:
            output_ids[-1] = eos_token_id
    if not output_ids:  # defensive: the capacity check above should guarantee this
        raise LoraTrainingError("truncation removed every supervised output token")

    input_ids = prefix_ids + output_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [IGNORE_INDEX] * len(prefix_ids) + output_ids,
    }


class TokenizedAlpacaDataset(Dataset):
    """Eagerly tokenized immutable corpus used by Transformers Trainer."""

    def __init__(
        self,
        samples: Sequence[AlpacaSample],
        tokenizer: Any,
        max_length: int,
    ) -> None:
        self._rows = tuple(
            tokenize_alpaca_sample(sample, tokenizer, max_length) for sample in samples
        )
        if not self._rows:
            raise ValueError("LoRA training corpus cannot be empty")

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, index: int) -> Mapping[str, list[int]]:
        row = self._rows[index]
        return {key: list(value) for key, value in row.items()}


class OutputOnlyDataCollator:
    """Right-pad a batch while retaining output-only causal-LM labels."""

    def __init__(self, tokenizer: Any) -> None:
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if (
            isinstance(pad_token_id, bool)
            or not isinstance(pad_token_id, int)
            or pad_token_id < 0
        ):
            raise LoraTrainingError("tokenizer must expose a non-negative pad_token_id")
        self.pad_token_id = pad_token_id

    def __call__(self, features: Sequence[Mapping[str, Sequence[int]]]) -> Mapping[str, Tensor]:
        if not features:
            raise ValueError("cannot collate an empty batch")
        maximum = max(len(feature["input_ids"]) for feature in features)
        input_ids = torch.full(
            (len(features), maximum), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((len(features), maximum), dtype=torch.long)
        labels = torch.full(
            (len(features), maximum), IGNORE_INDEX, dtype=torch.long
        )
        for index, feature in enumerate(features):
            ids = tuple(feature["input_ids"])
            mask = tuple(feature["attention_mask"])
            target = tuple(feature["labels"])
            if not ids or len(ids) != len(mask) or len(ids) != len(target):
                raise ValueError("tokenized feature fields must be non-empty and aligned")
            width = len(ids)
            input_ids[index, :width] = torch.tensor(ids, dtype=torch.long)
            attention_mask[index, :width] = torch.tensor(mask, dtype=torch.long)
            labels[index, :width] = torch.tensor(target, dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def _artifact_digests(output_dir: Path) -> Tuple[Mapping[str, object], ...]:
    """Hash final root-level artifacts without traversing large checkpoints."""

    artifacts = []
    for path in sorted(output_dir.iterdir(), key=lambda item: item.name):
        if path.name == TRAINING_MANIFEST_NAME or not path.is_file():
            continue
        if path.is_symlink():
            raise LoraPathError("saved adapter artifacts cannot be symbolic links")
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as handle:
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                size += len(block)
                digest.update(block)
        artifacts.append(
            {"path": path.name, "bytes": size, "sha256": digest.hexdigest()}
        )
    return tuple(artifacts)


class AttackWeaverLoraTrainer:
    """Train and save the paper-aligned Qwen2.5 LoRA adapter."""

    def __init__(
        self,
        config: LoraTrainingConfig,
        samples: Iterable[AlpacaSample],
        *,
        evaluation_manifest: Optional[EvaluationManifest] = None,
        require_paper_counts: bool = True,
    ) -> None:
        if not isinstance(config, LoraTrainingConfig):
            raise TypeError("config must be a LoraTrainingConfig")
        rows = tuple(samples)
        if not all(isinstance(sample, AlpacaSample) for sample in rows):
            raise TypeError("samples must contain already validated AlpacaSample values")
        corpus = validate_paper_corpus(
            rows,
            require_paper_counts=require_paper_counts,
            evaluation_manifest=evaluation_manifest,
        )
        self.config = config
        self.samples = rows
        self.corpus_manifest = corpus

    def _manifest(self, status: str) -> dict[str, object]:
        return {
            "schema_version": TRAINING_MANIFEST_SCHEMA_VERSION,
            "status": status,
            "base_model": dict(_base_model_manifest(self.config)),
            "config": dict(_config_manifest(self.config)),
            "corpus": dict(self.corpus_manifest),
            "training_contract": {
                "architecture": "causal_language_model",
                "prompt_format": "alpaca",
                "supervision": "output_tokens_only",
                "lora_rank": 8,
                "lora_alpha": 8,
                "lora_dropout": 0.0,
                "lora_bias": "none",
                "target_modules": list(self.config.target_modules),
                "learning_rate": 1e-4,
                "epochs": 5,
            },
        }

    @staticmethod
    def _same_run(existing: Mapping[str, object], expected: Mapping[str, object]) -> bool:
        keys = ("schema_version", "base_model", "config", "corpus", "training_contract")
        return all(existing.get(key) == expected.get(key) for key in keys)

    def train(
        self,
        output_dir: Union[str, Path],
        *,
        resume_from_checkpoint: Optional[Union[str, Path]] = None,
    ) -> Mapping[str, object]:
        """Run training, checkpoint with Transformers, and save a hashed manifest.

        A resume checkpoint must be inside ``output_dir`` and must be accompanied
        by an exact run manifest.  This prevents an adapter from silently being
        resumed with a different corpus, base revision, or hyperparameter set.
        """

        destination = _safe_output_directory(output_dir)
        manifest_path = destination / TRAINING_MANIFEST_NAME
        expected = self._manifest("prepared")
        # Resolve the optional execution stack before creating any persistent
        # output, so a missing extra cannot strand a half-created run directory.
        stack = _load_training_stack()

        if resume_from_checkpoint is None:
            if destination.exists() and any(destination.iterdir()):
                entries = tuple(destination.iterdir())
                restartable = len(entries) == 1 and entries[0] == manifest_path
                if restartable:
                    existing = _read_json_object(manifest_path)
                    restartable = (
                        existing.get("status") in {"prepared", "interrupted"}
                        and self._same_run(existing, expected)
                    )
                if not restartable:
                    raise LoraPathError(
                        "fresh training requires a new or empty output directory"
                    )
            destination.mkdir(parents=True, exist_ok=True)
            resume_path = None
            _atomic_write_json(manifest_path, expected)
        else:
            if not destination.is_dir():
                raise LoraCheckpointError("resume output directory does not exist")
            resume_path = _safe_resume_directory(resume_from_checkpoint, destination)
            existing = _read_json_object(manifest_path)
            if not self._same_run(existing, expected):
                raise LoraCheckpointError(
                    "checkpoint corpus, configuration, or base revision does not match"
                )
            if existing.get("status") == "complete":
                raise LoraCheckpointError("completed adapter output cannot be resumed")
            _atomic_write_json(manifest_path, expected)

        try:
            tokenizer = stack.AutoTokenizer.from_pretrained(
                self.config.base_model_id,
                revision=self.config.base_model_revision,
                trust_remote_code=False,
                use_fast=True,
            )
            if getattr(tokenizer, "pad_token_id", None) is None:
                if getattr(tokenizer, "eos_token_id", None) is None:
                    raise LoraTrainingError(
                        "Qwen tokenizer must provide an EOS token for padding"
                    )
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "right"

            dataset = TokenizedAlpacaDataset(
                self.samples, tokenizer, self.config.max_length
            )
            collator = OutputOnlyDataCollator(tokenizer)
            base_model = stack.AutoModelForCausalLM.from_pretrained(
                self.config.base_model_id,
                revision=self.config.base_model_revision,
                trust_remote_code=False,
            )
            adapter_config = stack.LoraConfig(
                r=self.config.rank,
                lora_alpha=self.config.rank,
                lora_dropout=0.0,
                bias="none",
                target_modules=list(self.config.target_modules),
                task_type="CAUSAL_LM",
            )
            model = stack.get_peft_model(base_model, adapter_config)
            arguments = stack.TrainingArguments(
                output_dir=str(destination),
                learning_rate=self.config.learning_rate,
                num_train_epochs=self.config.epochs,
                per_device_train_batch_size=self.config.per_device_batch_size,
                gradient_accumulation_steps=(
                    self.config.gradient_accumulation_steps
                ),
                seed=self.config.seed,
                data_seed=self.config.seed,
                save_strategy="epoch",
                save_only_model=False,
                remove_unused_columns=False,
                report_to=[],
            )
            trainer = stack.Trainer(
                model=model,
                args=arguments,
                train_dataset=dataset,
                data_collator=collator,
                tokenizer=tokenizer,
            )
            trainer.train(
                resume_from_checkpoint=(
                    None if resume_path is None else str(resume_path)
                )
            )
            trainer.save_model(str(destination))
            tokenizer.save_pretrained(str(destination))
            trainer.save_state()
        except Exception as exc:
            interrupted = self._manifest("interrupted")
            interrupted["failure_type"] = type(exc).__name__
            _atomic_write_json(manifest_path, interrupted)
            raise

        completed = self._manifest("complete")
        artifacts = _artifact_digests(destination)
        if not artifacts:
            raise LoraTrainingError("training produced no root-level adapter artifacts")
        completed["artifacts"] = list(artifacts)
        _atomic_write_json(manifest_path, completed)
        return completed


def train_lora_adapter(
    config: LoraTrainingConfig,
    samples: Iterable[AlpacaSample],
    output_dir: Union[str, Path],
    *,
    evaluation_manifest: Optional[EvaluationManifest] = None,
    require_paper_counts: bool = True,
    resume_from_checkpoint: Optional[Union[str, Path]] = None,
) -> Mapping[str, object]:
    """Functional entry point for :class:`AttackWeaverLoraTrainer`."""

    trainer = AttackWeaverLoraTrainer(
        config,
        samples,
        evaluation_manifest=evaluation_manifest,
        require_paper_counts=require_paper_counts,
    )
    return trainer.train(
        output_dir, resume_from_checkpoint=resume_from_checkpoint
    )
