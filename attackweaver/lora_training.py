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
from .json_protocol import parse_strict_json_object
from .training_protocol import RuntimeProtocolExample


TRAINING_MANIFEST_NAME = "attackweaver_training_manifest.json"
TRAINING_MANIFEST_SCHEMA_VERSION = 2
RUNTIME_PROMPT_FORMAT = "attackweaver-chat-json-v1"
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
    return _tokenize_prefix_and_output(
        prefix,
        sample.output,
        tokenizer,
        max_length,
        sample_id=sample.sample_id,
        prefix_add_special_tokens=True,
    )


def _tokenize_prefix_and_output(
    prefix: str,
    output: str,
    tokenizer: Any,
    max_length: int,
    *,
    sample_id: str,
    prefix_add_special_tokens: bool,
) -> Mapping[str, list[int]]:
    prefix_ids = _encode(
        tokenizer,
        prefix,
        add_special_tokens=prefix_add_special_tokens,
    )
    output_ids = _encode(tokenizer, output, add_special_tokens=False)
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
            f"sample {sample_id!r} prompt leaves no output-token capacity"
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


def tokenize_runtime_protocol_example(
    example: RuntimeProtocolExample,
    tokenizer: Any,
    max_length: int,
) -> Mapping[str, list[int]]:
    """Tokenize the same chat contract consumed by local inference."""

    if not isinstance(example, RuntimeProtocolExample):
        raise TypeError("example must be a RuntimeProtocolExample")
    try:
        prefix = tokenizer.apply_chat_template(
            list(example.messages),
            tokenize=False,
            add_generation_prompt=True,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise LoraTrainingError(
            f"tokenizer could not build runtime prompt: {exc}"
        ) from exc
    if not isinstance(prefix, str) or not prefix:
        raise LoraTrainingError("tokenizer chat template must return non-empty text")
    return _tokenize_prefix_and_output(
        prefix,
        example.assistant_content,
        tokenizer,
        max_length,
        sample_id=example.sample_id,
        prefix_add_special_tokens=False,
    )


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


class TokenizedRuntimeProtocolDataset(Dataset):
    """Eagerly tokenize explicit chat/JSON records for runtime-aligned training."""

    def __init__(
        self,
        examples: Sequence[RuntimeProtocolExample],
        tokenizer: Any,
        max_length: int,
    ) -> None:
        self._rows = tuple(
            tokenize_runtime_protocol_example(example, tokenizer, max_length)
            for example in examples
        )
        if not self._rows:
            raise ValueError("runtime-protocol training corpus cannot be empty")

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
        runtime_protocol_examples: Optional[
            Iterable[RuntimeProtocolExample]
        ] = None,
        evaluation_manifest: Optional[EvaluationManifest] = None,
        require_paper_counts: bool = True,
        require_cuda: bool = False,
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
        if runtime_protocol_examples is None:
            raise LoraTrainingError(
                "explicit runtime_protocol_examples are required; legacy "
                "A-D/True-False Alpaca labels do not match the strict JSON "
                "runtime protocol"
            )
        protocol_rows = tuple(runtime_protocol_examples)
        if not protocol_rows or not all(
            isinstance(row, RuntimeProtocolExample) for row in protocol_rows
        ):
            raise TypeError(
                "runtime_protocol_examples must contain RuntimeProtocolExample values"
            )
        protocol_by_id = {row.sample_id: row for row in protocol_rows}
        if len(protocol_by_id) != len(protocol_rows):
            raise LoraTrainingError("runtime-protocol sample IDs must be unique")
        sample_by_id = {row.sample_id: row for row in rows}
        if set(protocol_by_id) != set(sample_by_id):
            raise LoraTrainingError(
                "runtime-protocol records must cover every corpus sample exactly"
            )
        for sample_id, protocol in protocol_by_id.items():
            if protocol.task != sample_by_id[sample_id].task:
                raise LoraTrainingError(
                    f"runtime-protocol task differs for sample {sample_id!r}"
                )
            if not protocol.provenance_verified:
                raise LoraTrainingError(
                    f"runtime protocol lacks a verified corpus-v2 provenance "
                    f"join for {sample_id!r}"
                )
            if protocol.binding.get("sample_id") != sample_id:
                raise LoraTrainingError(
                    f"runtime-protocol binding differs for sample {sample_id!r}"
                )
            source_provenance = protocol.binding.get("source_provenance")
            if not isinstance(source_provenance, Mapping):
                raise LoraTrainingError(
                    f"runtime source provenance is absent for {sample_id!r}"
                )
            sample = sample_by_id[sample_id]
            sample_payload = asdict(sample)
            observed_record_hash = sample_payload.pop("record_sha256")
            expected_record_hash = _sha256_bytes(_canonical_json(sample_payload))
            if (
                not isinstance(observed_record_hash, str)
                or observed_record_hash != expected_record_hash
                or source_provenance.get("record_sha256") != observed_record_hash
            ):
                raise LoraTrainingError(
                    f"runtime protocol record hash differs for {sample_id!r}"
                )
            if source_provenance.get("source_dataset") != sample.source_dataset:
                raise LoraTrainingError(
                    f"runtime protocol source dataset differs for {sample_id!r}"
                )
            if source_provenance.get("prompt_sha256") != protocol.prompt_sha256:
                raise LoraTrainingError(
                    f"runtime prompt identity differs for {sample_id!r}"
                )
            if protocol.task == "step_selection":
                legacy = sample_by_id[sample_id].output.strip().upper()
                option_edges = protocol.binding.get("option_edge_ids")
                if not isinstance(option_edges, Mapping):
                    raise LoraTrainingError(
                        f"runtime-protocol option binding is absent for {sample_id!r}"
                    )
                selected_labels = () if legacy.casefold() in {
                    "none",
                    "no selection",
                    "none of the above",
                } else tuple(part.strip() for part in legacy.split(","))
                try:
                    expected_edges = [
                        option_edges[label]
                        for label in selected_labels
                        if option_edges[label] is not None
                    ]
                except KeyError as exc:
                    raise LoraTrainingError(
                        f"runtime protocol lacks legacy option for {sample_id!r}"
                    ) from exc
                if expected_edges != protocol.binding.get("selected_edge_ids"):
                    raise LoraTrainingError(
                        f"runtime protocol disagrees with the legacy label for {sample_id!r}"
                    )
            else:
                expected_covered = sample_by_id[sample_id].output.strip().casefold() == "true"
                target = parse_strict_json_object(protocol.assistant_content)
                if target.get("covered") != expected_covered:
                    raise LoraTrainingError(
                        f"runtime protocol disagrees with the legacy label for {sample_id!r}"
                    )
        ordered_protocol = tuple(protocol_by_id[row.sample_id] for row in rows)
        protocol_payload = [row.to_dict() for row in ordered_protocol]
        corpus = dict(corpus)
        corpus["runtime_protocol"] = {
            "format": RUNTIME_PROMPT_FORMAT,
            "records": len(ordered_protocol),
            "sha256": _sha256_bytes(_canonical_json(protocol_payload)),
            "verified_provenance_join_sha256": _sha256_bytes(
                _canonical_json(
                    [row.verified_join_sha256 for row in ordered_protocol]
                )
            ),
        }
        self.config = config
        self.samples = rows
        self.runtime_protocol_examples = ordered_protocol
        self.corpus_manifest = corpus
        if not isinstance(require_cuda, bool):
            raise TypeError("require_cuda must be boolean")
        self.require_cuda = require_cuda

    def _manifest(self, status: str) -> dict[str, object]:
        return {
            "schema_version": TRAINING_MANIFEST_SCHEMA_VERSION,
            "status": status,
            "base_model": dict(_base_model_manifest(self.config)),
            "config": dict(_config_manifest(self.config)),
            "corpus": dict(self.corpus_manifest),
            "execution_contract": {
                "required_device": "cuda" if self.require_cuda else "automatic"
            },
            "training_contract": {
                "architecture": "causal_language_model",
                "prompt_format": RUNTIME_PROMPT_FORMAT,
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
        keys = (
            "schema_version",
            "base_model",
            "config",
            "corpus",
            "execution_contract",
            "training_contract",
        )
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
        cuda_index = None
        cuda_coordinate = None
        cuda_name = None
        cuda_runtime_version = None
        if self.require_cuda:
            if not torch.cuda.is_available():
                raise LoraTrainingError(
                    "formal LoRA training requires an available CUDA device"
                )
            cuda_index = int(torch.cuda.current_device())
            cuda_coordinate = torch.device("cuda", cuda_index)
            cuda_name = str(torch.cuda.get_device_name(cuda_index)).strip()
            cuda_runtime_version = torch.version.cuda
            if not cuda_name or not isinstance(cuda_runtime_version, str) or not cuda_runtime_version:
                raise LoraTrainingError(
                    "formal LoRA training requires an identified CUDA runtime/device"
                )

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

            dataset = TokenizedRuntimeProtocolDataset(
                self.runtime_protocol_examples,
                tokenizer,
                self.config.max_length,
            )
            collator = OutputOnlyDataCollator(tokenizer)
            base_model = stack.AutoModelForCausalLM.from_pretrained(
                self.config.base_model_id,
                revision=self.config.base_model_revision,
                trust_remote_code=False,
            )
            if self.require_cuda:
                assert cuda_coordinate is not None
                base_model = base_model.to(cuda_coordinate)
            adapter_config = stack.LoraConfig(
                r=self.config.rank,
                lora_alpha=self.config.rank,
                lora_dropout=0.0,
                bias="none",
                target_modules=list(self.config.target_modules),
                task_type="CAUSAL_LM",
            )
            model = stack.get_peft_model(base_model, adapter_config)
            argument_values = {
                "output_dir": str(destination),
                "learning_rate": self.config.learning_rate,
                "num_train_epochs": self.config.epochs,
                "per_device_train_batch_size": self.config.per_device_batch_size,
                "gradient_accumulation_steps": (
                    self.config.gradient_accumulation_steps
                ),
                "seed": self.config.seed,
                "data_seed": self.config.seed,
                "save_strategy": "epoch",
                "save_only_model": False,
                "remove_unused_columns": False,
                "report_to": [],
            }
            if self.require_cuda:
                argument_values["use_cpu"] = False
            arguments = stack.TrainingArguments(**argument_values)
            observed_cuda_runtime = None
            if self.require_cuda:
                trainer_device = torch.device(str(arguments.device))
                try:
                    model_devices = sorted(
                        {str(parameter.device) for parameter in model.parameters()}
                    )
                except (AttributeError, TypeError) as exc:
                    raise LoraTrainingError(
                        "formal LoRA model does not expose parameter devices"
                    ) from exc
                if (
                    trainer_device.type != "cuda"
                    or not model_devices
                    or any(torch.device(value).type != "cuda" for value in model_devices)
                ):
                    raise LoraTrainingError(
                        "formal LoRA trainer/model was not placed entirely on CUDA"
                    )
                assert cuda_index is not None and cuda_name is not None
                assert cuda_runtime_version is not None
                observed_cuda_runtime = {
                    "cuda_device_index": cuda_index,
                    "cuda_device_name": cuda_name,
                    "cuda_runtime_version": cuda_runtime_version,
                    "model_devices": model_devices,
                    "torch_version": str(torch.__version__),
                    "trainer_device": str(trainer_device),
                }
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
            if self.require_cuda:
                try:
                    final_model_devices = sorted(
                        {
                            str(parameter.device)
                            for parameter in trainer.model.parameters()
                        }
                    )
                    final_trainer_device = torch.device(str(trainer.args.device))
                except (AttributeError, TypeError) as exc:
                    raise LoraTrainingError(
                        "formal LoRA trainer does not expose final CUDA placement"
                    ) from exc
                if (
                    final_trainer_device.type != "cuda"
                    or not final_model_devices
                    or any(
                        torch.device(value).type != "cuda"
                        for value in final_model_devices
                    )
                ):
                    raise LoraTrainingError(
                        "formal LoRA training did not finish entirely on CUDA"
                    )
                assert observed_cuda_runtime is not None
                observed_cuda_runtime["model_devices"] = final_model_devices
                observed_cuda_runtime["trainer_device"] = str(final_trainer_device)
            trainer.save_model(str(destination))
            tokenizer.save_pretrained(str(destination))
            trainer.save_state()
        except Exception as exc:
            interrupted = self._manifest("interrupted")
            interrupted["failure_type"] = type(exc).__name__
            _atomic_write_json(manifest_path, interrupted)
            raise

        completed = self._manifest("complete")
        if self.require_cuda:
            assert observed_cuda_runtime is not None
            completed["execution_runtime"] = observed_cuda_runtime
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
    runtime_protocol_examples: Optional[
        Iterable[RuntimeProtocolExample]
    ] = None,
    evaluation_manifest: Optional[EvaluationManifest] = None,
    require_paper_counts: bool = True,
    resume_from_checkpoint: Optional[Union[str, Path]] = None,
    require_cuda: bool = False,
) -> Mapping[str, object]:
    """Functional entry point for :class:`AttackWeaverLoraTrainer`."""

    trainer = AttackWeaverLoraTrainer(
        config,
        samples,
        runtime_protocol_examples=runtime_protocol_examples,
        evaluation_manifest=evaluation_manifest,
        require_paper_counts=require_paper_counts,
        require_cuda=require_cuda,
    )
    return trainer.train(
        output_dir, resume_from_checkpoint=resume_from_checkpoint
    )
