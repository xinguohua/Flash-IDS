"""Local Qwen2.5 + LoRA backend for grounded AttackWeaver reasoning."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Mapping, Optional, Sequence, Union

import torch

from .backends import BackendResponseError
from .json_protocol import StrictJSONObjectError, parse_strict_json_object
from .lora_training import (
    RUNTIME_PROMPT_FORMAT,
    TRAINING_MANIFEST_NAME,
    TRAINING_MANIFEST_SCHEMA_VERSION,
)
from .prompts import build_coverage_messages, build_selection_messages
from .reasoning import (
    CoverageDecision,
    ObservedTriple,
    PathExtensionCandidate,
    ReasoningPath,
)
from .usage_tracing import UsageTraceRecord, UsageTraceRecorder


PAPER_BASE_MODEL_ID = "Qwen/Qwen2.5-14B"
PAPER_BASE_MODEL_REVISION = "97e1e76335b7017d8f67c08a19d103c0504298c9"


class LocalBackendError(RuntimeError):
    """Raised when local adapter loading or inference cannot proceed safely."""


class LocalBackendDependencyError(LocalBackendError):
    """Raised when the optional local-inference stack is unavailable."""


@dataclass(frozen=True)
class BackendUsage:
    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_seconds: float

    @property
    def generated_tokens(self) -> int:
        """Backward-compatible name for locally generated completion tokens."""

        return self.completion_tokens


@dataclass(frozen=True)
class _InferenceStack:
    AutoModelForCausalLM: Any
    AutoTokenizer: Any
    PeftModel: Any


def _load_inference_stack() -> _InferenceStack:
    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional dependency branch
        raise LocalBackendDependencyError(
            "install the project's 'training' extra for local LoRA inference"
        ) from exc
    return _InferenceStack(AutoModelForCausalLM, AutoTokenizer, PeftModel)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _reject_symlink_components(path: Path) -> None:
    absolute = path.expanduser().absolute()
    current = Path(absolute.anchor)
    for component in absolute.parts[1:]:
        current = current / component
        if current.exists() and current.is_symlink():
            raise LocalBackendError(
                f"adapter path contains a symbolic-link component: {current}"
            )


def _load_verified_manifest(adapter_path: Union[str, Path]) -> tuple[Path, Mapping[str, object]]:
    path = Path(adapter_path).expanduser()
    if ".." in path.parts:
        raise LocalBackendError("adapter path cannot contain parent traversal")
    _reject_symlink_components(path)
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise LocalBackendError(f"adapter path does not exist: {exc}") from exc
    if not resolved.is_dir():
        raise LocalBackendError("adapter path must be a directory")
    manifest_path = resolved / TRAINING_MANIFEST_NAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise LocalBackendError("adapter training manifest is missing or unsafe")
    try:
        with manifest_path.open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise LocalBackendError(f"cannot read adapter manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise LocalBackendError("adapter manifest must be a JSON object")
    if manifest.get("schema_version") != TRAINING_MANIFEST_SCHEMA_VERSION:
        raise LocalBackendError("unsupported adapter manifest schema")
    if manifest.get("status") != "complete":
        raise LocalBackendError("adapter manifest is not marked complete")
    base_model = manifest.get("base_model")
    corpus = manifest.get("corpus")
    training_contract = manifest.get("training_contract")
    artifacts = manifest.get("artifacts")
    if (
        not isinstance(base_model, dict)
        or not isinstance(corpus, dict)
        or not isinstance(training_contract, dict)
        or not isinstance(artifacts, list)
        or not artifacts
    ):
        raise LocalBackendError(
            "adapter manifest lacks base-model, corpus, protocol, or artifact metadata"
        )
    runtime_protocol = corpus.get("runtime_protocol")
    if (
        training_contract.get("prompt_format") != RUNTIME_PROMPT_FORMAT
        or not isinstance(runtime_protocol, dict)
        or runtime_protocol.get("format") != RUNTIME_PROMPT_FORMAT
        or isinstance(runtime_protocol.get("records"), bool)
        or not isinstance(runtime_protocol.get("records"), int)
        or runtime_protocol["records"] <= 0
        or not isinstance(runtime_protocol.get("sha256"), str)
        or len(runtime_protocol["sha256"]) != 64
        or any(
            character not in "0123456789abcdef"
            for character in runtime_protocol["sha256"]
        )
    ):
        raise LocalBackendError(
            "adapter was not trained with the bound AttackWeaver chat/JSON protocol"
        )
    for item in artifacts:
        if not isinstance(item, dict) or set(item) != {"path", "bytes", "sha256"}:
            raise LocalBackendError("adapter artifact manifest has an invalid schema")
        relative = item["path"]
        if not isinstance(relative, str) or Path(relative).name != relative:
            raise LocalBackendError("adapter artifact paths must be root-level filenames")
        artifact = resolved / relative
        if not artifact.is_file() or artifact.is_symlink():
            raise LocalBackendError(f"adapter artifact is missing or unsafe: {relative}")
        size = item["bytes"]
        digest = item["sha256"]
        if (
            isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
            or artifact.stat().st_size != size
        ):
            raise LocalBackendError(f"adapter artifact size mismatch: {relative}")
        if not isinstance(digest, str) or _sha256_file(artifact) != digest:
            raise LocalBackendError(f"adapter artifact SHA-256 mismatch: {relative}")
    return resolved, manifest


def load_verified_adapter_manifest(
    manifest_path: Union[str, Path], *, require_paper_model: bool = True
) -> tuple[Path, Mapping[str, object]]:
    """Verify an adapter through its request-bound training-manifest file.

    Canonical paper recipes bind the manifest as a regular input asset instead
    of passing an unhashable directory.  The signed manifest in turn binds
    every root-level adapter/tokenizer file by size and SHA-256.
    """

    path = Path(manifest_path).expanduser()
    if ".." in path.parts:
        raise LocalBackendError("adapter manifest path cannot contain parent traversal")
    _reject_symlink_components(path)
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise LocalBackendError(f"adapter manifest path does not exist: {exc}") from exc
    if (
        not resolved.is_file()
        or resolved.is_symlink()
        or resolved.name != TRAINING_MANIFEST_NAME
    ):
        raise LocalBackendError(
            f"adapter manifest must be a regular {TRAINING_MANIFEST_NAME} file"
        )
    adapter_root, manifest = _load_verified_manifest(resolved.parent)
    if adapter_root / TRAINING_MANIFEST_NAME != resolved:
        raise LocalBackendError("adapter manifest does not identify its verified root")
    if require_paper_model:
        base_model = manifest.get("base_model")
        if not isinstance(base_model, Mapping) or base_model.get("id") != PAPER_BASE_MODEL_ID:
            raise LocalBackendError("paper adapter is not based on Qwen2.5-14B")
        if base_model.get("revision") != PAPER_BASE_MODEL_REVISION:
            raise LocalBackendError("paper adapter uses an unpinned Qwen2.5-14B revision")
    return adapter_root, manifest


def _strict_json_object(text: str) -> Mapping[str, object]:
    try:
        return parse_strict_json_object(text)
    except StrictJSONObjectError as exc:
        raise BackendResponseError("backend response is not strict JSON") from exc


class TransformersLoraBackend:
    """Run the saved AttackWeaver LoRA adapter entirely through Transformers.

    Generation follows the manuscript configuration exactly: greedy decoding
    with temperature 0, top-p 1, and at most 1,024 newly generated tokens.
    The backend consumes the same strict selection and coverage messages as the
    OpenAI-compatible backend and records local inference usage.
    """

    TEMPERATURE = 0.0
    TOP_P = 1.0
    MAX_NEW_TOKENS = 1024

    def __init__(
        self,
        adapter_path: Union[str, Path],
        *,
        base_model_id: Optional[str] = None,
        base_model_revision: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        torch_dtype: Optional[torch.dtype] = None,
        usage_trace_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        resolved, manifest = _load_verified_manifest(adapter_path)
        base = manifest["base_model"]
        if not isinstance(base, dict):  # guarded by manifest loader
            raise LocalBackendError("adapter base-model manifest is invalid")
        manifest_id = base.get("id")
        manifest_revision = base.get("revision")
        revision_digest = base.get("revision_sha256")
        if not isinstance(manifest_id, str) or not isinstance(manifest_revision, str):
            raise LocalBackendError("adapter base-model coordinates are invalid")
        if hashlib.sha256(manifest_revision.encode("utf-8")).hexdigest() != revision_digest:
            raise LocalBackendError("adapter base revision digest is invalid")
        coordinate_digest = hashlib.sha256(
            (manifest_id + "\0" + manifest_revision).encode("utf-8")
        ).hexdigest()
        if base.get("coordinate_sha256") != coordinate_digest:
            raise LocalBackendError("adapter base-model coordinate digest is invalid")
        if base_model_id is not None and base_model_id != manifest_id:
            raise LocalBackendError("requested base model does not match the adapter")
        if base_model_revision is not None and base_model_revision != manifest_revision:
            raise LocalBackendError("requested base revision does not match the adapter")

        stack = _load_inference_stack()
        tokenizer = stack.AutoTokenizer.from_pretrained(
            str(resolved), local_files_only=True, trust_remote_code=False
        )
        model_kwargs: dict[str, object] = {
            "revision": manifest_revision,
            "trust_remote_code": False,
        }
        if torch_dtype is not None:
            if not isinstance(torch_dtype, torch.dtype):
                raise TypeError("torch_dtype must be a torch.dtype")
            model_kwargs["torch_dtype"] = torch_dtype
        base_model = stack.AutoModelForCausalLM.from_pretrained(
            manifest_id, **model_kwargs
        )
        model = stack.PeftModel.from_pretrained(
            base_model, str(resolved), is_trainable=False
        )
        if device is not None:
            model = model.to(device)
        model.eval()

        self.adapter_path = resolved
        self.base_model_id = manifest_id
        self.base_model_revision = manifest_revision
        self._tokenizer = tokenizer
        self._model = model
        self._lock = threading.Lock()
        self._calls = 0
        self._prompt_tokens = 0
        self._generated_tokens = 0
        self._latency_seconds = 0.0
        self._usage_trace_recorder = (
            None if usage_trace_dir is None else UsageTraceRecorder(usage_trace_dir)
        )

    @property
    def usage_trace_records(self) -> tuple[UsageTraceRecord, ...]:
        recorder = self._usage_trace_recorder
        return tuple() if recorder is None else recorder.records

    @property
    def usage(self) -> BackendUsage:
        with self._lock:
            return BackendUsage(
                calls=self._calls,
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._generated_tokens,
                total_tokens=self._prompt_tokens + self._generated_tokens,
                latency_seconds=self._latency_seconds,
            )

    def _model_device(self) -> torch.device:
        try:
            return next(self._model.parameters()).device
        except (StopIteration, AttributeError) as exc:
            raise LocalBackendError("local model exposes no parameter device") from exc

    def _complete(self, messages: Sequence[Mapping[str, str]]) -> Mapping[str, object]:
        started = time.perf_counter()
        try:
            prompt = self._tokenizer.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True
            )
            encoded = self._tokenizer(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise LocalBackendError(f"Qwen tokenizer could not build the prompt: {exc}") from exc
        if not isinstance(encoded, Mapping) or "input_ids" not in encoded:
            raise LocalBackendError("Qwen tokenizer must return input_ids")
        device = self._model_device()
        model_inputs = {
            key: value.to(device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }
        input_ids = model_inputs["input_ids"]
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            raise LocalBackendError("tokenized input_ids must be a rank-2 tensor")
        prompt_tokens = int(input_ids.shape[-1])

        with torch.inference_mode():
            generated = self._model.generate(
                **model_inputs,
                do_sample=False,
                temperature=self.TEMPERATURE,
                top_p=self.TOP_P,
                max_new_tokens=self.MAX_NEW_TOKENS,
                pad_token_id=getattr(self._tokenizer, "pad_token_id", None),
                eos_token_id=getattr(self._tokenizer, "eos_token_id", None),
            )
        latency = time.perf_counter() - started
        sequences = getattr(generated, "sequences", generated)
        if not isinstance(sequences, torch.Tensor) or sequences.ndim != 2:
            raise LocalBackendError("model.generate must return rank-2 token sequences")
        if sequences.shape[0] != 1 or sequences.shape[1] < prompt_tokens:
            raise LocalBackendError("model.generate returned an invalid sequence shape")
        completion_ids = sequences[0, prompt_tokens:]
        generated_tokens = int(completion_ids.numel())
        try:
            content = self._tokenizer.decode(
                completion_ids, skip_special_tokens=True
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise LocalBackendError(f"Qwen tokenizer could not decode output: {exc}") from exc
        if self._usage_trace_recorder is not None:
            self._usage_trace_recorder.record_tokenizer_ids(
                prompt_token_ids=tuple(
                    int(value) for value in input_ids[0].detach().cpu().tolist()
                ),
                completion_token_ids=tuple(
                    int(value) for value in completion_ids.detach().cpu().tolist()
                ),
            )
        with self._lock:
            self._calls += 1
            self._prompt_tokens += prompt_tokens
            self._generated_tokens += generated_tokens
            self._latency_seconds += latency
        return _strict_json_object(content)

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
        return tuple(edge_ids)

    def assess_coverage(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        observed: Mapping[str, ObservedTriple],
    ) -> CoverageDecision:
        payload = self._complete(build_coverage_messages(report, paths, observed))
        if set(payload) != {"covered", "covered_steps", "missing_steps"}:
            raise BackendResponseError("coverage response has an invalid schema")
        covered = payload["covered"]
        covered_steps = payload["covered_steps"]
        missing_steps = payload["missing_steps"]
        if not isinstance(covered, bool):
            raise BackendResponseError("covered must be a JSON boolean")
        if not isinstance(covered_steps, list) or not all(
            isinstance(item, str) for item in covered_steps
        ):
            raise BackendResponseError("covered_steps must be a JSON string array")
        if not isinstance(missing_steps, list) or not all(
            isinstance(item, str) for item in missing_steps
        ):
            raise BackendResponseError("missing_steps must be a JSON string array")
        try:
            return CoverageDecision(
                covered=covered,
                covered_steps=tuple(covered_steps),
                missing_steps=tuple(missing_steps),
            )
        except ValueError as exc:
            raise BackendResponseError(
                f"coverage response violates the decision contract: {exc}"
            ) from exc


class TransformersBaseBackend(TransformersLoraBackend):
    """Pinned local base-model backend used by the zero-shot Qwen ablation."""

    def __init__(
        self,
        model_id: str,
        model_revision: str,
        *,
        device: Optional[Union[str, torch.device]] = None,
        torch_dtype: Optional[torch.dtype] = None,
        usage_trace_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("base model_id must be non-empty text")
        if not isinstance(model_revision, str) or not model_revision.strip():
            raise ValueError("base model_revision must be non-empty text")
        stack = _load_inference_stack()
        tokenizer = stack.AutoTokenizer.from_pretrained(
            model_id,
            revision=model_revision,
            trust_remote_code=False,
        )
        model_kwargs: dict[str, object] = {
            "revision": model_revision,
            "trust_remote_code": False,
        }
        if torch_dtype is not None:
            if not isinstance(torch_dtype, torch.dtype):
                raise TypeError("torch_dtype must be a torch.dtype")
            model_kwargs["torch_dtype"] = torch_dtype
        model = stack.AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        if device is not None:
            model = model.to(device)
        model.eval()
        self.adapter_path = None
        self.base_model_id = model_id
        self.base_model_revision = model_revision
        self._tokenizer = tokenizer
        self._model = model
        self._lock = threading.Lock()
        self._calls = 0
        self._prompt_tokens = 0
        self._generated_tokens = 0
        self._latency_seconds = 0.0
        self._usage_trace_recorder = (
            None if usage_trace_dir is None else UsageTraceRecorder(usage_trace_dir)
        )
