"""Per-call, content-addressed LLM usage sources for paper execution.

The recorder deliberately stores no prompt text, report text, API key, base
URL, or response content.  Remote calls retain provider usage, non-sensitive
response coordinates, and canonical request/response-content digests; local
calls retain the exact tokenizer IDs needed to recompute token counts.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import threading
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

from .json_protocol import parse_strict_json_object


PROVIDER_USAGE_FORMAT = "attackweaver.provider-usage-payload.v2"
PROVIDER_SEED_SEMANTICS = (
    "provider_best_effort_hint_not_a_determinism_guarantee"
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be non-empty trimmed text")
    return value


def _count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _sha256(name: str, value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _optional_text(name: str, value: object) -> Optional[str]:
    if value is None:
        return None
    return _text(name, value)


def _seed(name: str, value: object) -> int:
    result = _count(name, value)
    if result > 2**63 - 1:
        raise ValueError(f"{name} must not exceed 2**63 - 1")
    return result


def _strict_object(content: bytes, name: str) -> Mapping[str, object]:
    try:
        text_value = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{name} must be UTF-8 JSON") from exc
    try:
        return parse_strict_json_object(text_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be duplicate-free JSON") from exc


def _exact_keys(
    payload: Mapping[str, Any], expected: Sequence[str], name: str
) -> None:
    actual = set(payload)
    required = set(expected)
    if actual != required:
        raise ValueError(
            f"invalid {name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


def _token_ids(name: str, values: Sequence[int]) -> Tuple[int, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of token IDs")
    result = tuple(_count(f"{name} item", value) for value in values)
    return result


@dataclass(frozen=True)
class ProviderUsageTracePayload:
    """Non-sensitive, replay-validated provenance for one provider call.

    Prompt and response text are deliberately not persisted.  Their canonical
    digests bind the exact request and returned content.  ``seed`` is recorded
    as the value sent to the provider; its semantics explicitly do not claim
    deterministic remote execution.
    """

    call_id: str
    model: str
    response_model: str
    response_id: str
    system_fingerprint: Optional[str]
    created: int
    seed: int
    messages_sha256: str
    request_sha256: str
    raw_response_content_sha256: str
    parsed_response_content_sha256: str
    prompt_tokens: int
    completion_tokens: int
    seed_semantics: str = PROVIDER_SEED_SEMANTICS

    def __post_init__(self) -> None:
        for name in ("call_id", "model", "response_model", "response_id"):
            object.__setattr__(self, name, _text(name, getattr(self, name)))
        object.__setattr__(
            self,
            "system_fingerprint",
            _optional_text("system_fingerprint", self.system_fingerprint),
        )
        object.__setattr__(self, "created", _count("created", self.created))
        object.__setattr__(self, "seed", _seed("seed", self.seed))
        for name in (
            "messages_sha256",
            "request_sha256",
            "raw_response_content_sha256",
            "parsed_response_content_sha256",
        ):
            object.__setattr__(self, name, _sha256(name, getattr(self, name)))
        object.__setattr__(
            self, "prompt_tokens", _count("prompt_tokens", self.prompt_tokens)
        )
        object.__setattr__(
            self,
            "completion_tokens",
            _count("completion_tokens", self.completion_tokens),
        )
        if self.seed_semantics != PROVIDER_SEED_SEMANTICS:
            raise ValueError("provider seed_semantics overstates reproducibility")

    def to_dict(self) -> Mapping[str, object]:
        return MappingProxyType(
            {
                "call_id": self.call_id,
                "created": self.created,
                "format_version": PROVIDER_USAGE_FORMAT,
                "messages_sha256": self.messages_sha256,
                "model": self.model,
                "parsed_response_content_sha256": (
                    self.parsed_response_content_sha256
                ),
                "raw_response_content_sha256": self.raw_response_content_sha256,
                "request_sha256": self.request_sha256,
                "response_id": self.response_id,
                "response_model": self.response_model,
                "seed": self.seed,
                "seed_semantics": self.seed_semantics,
                "system_fingerprint": self.system_fingerprint,
                "usage": {
                    "completion_tokens": self.completion_tokens,
                    "prompt_tokens": self.prompt_tokens,
                },
            }
        )

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any]
    ) -> "ProviderUsageTracePayload":
        _exact_keys(
            payload,
            (
                "call_id",
                "created",
                "format_version",
                "messages_sha256",
                "model",
                "parsed_response_content_sha256",
                "raw_response_content_sha256",
                "request_sha256",
                "response_id",
                "response_model",
                "seed",
                "seed_semantics",
                "system_fingerprint",
                "usage",
            ),
            "provider usage payload",
        )
        if payload["format_version"] != PROVIDER_USAGE_FORMAT:
            raise ValueError("unsupported provider usage payload format_version")
        usage = payload["usage"]
        if not isinstance(usage, Mapping):
            raise ValueError("provider usage payload must contain a usage object")
        _exact_keys(
            usage,
            ("completion_tokens", "prompt_tokens"),
            "provider usage counts",
        )
        return cls(
            call_id=payload["call_id"],
            model=payload["model"],
            response_model=payload["response_model"],
            response_id=payload["response_id"],
            system_fingerprint=payload["system_fingerprint"],
            created=payload["created"],
            seed=payload["seed"],
            messages_sha256=payload["messages_sha256"],
            request_sha256=payload["request_sha256"],
            raw_response_content_sha256=payload[
                "raw_response_content_sha256"
            ],
            parsed_response_content_sha256=payload[
                "parsed_response_content_sha256"
            ],
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            seed_semantics=payload["seed_semantics"],
        )


@dataclass(frozen=True)
class TokenizerUsageTracePayload:
    """Exact local tokenizer IDs used to replay per-call token counts."""

    prompt_token_ids: Tuple[int, ...]
    completion_token_ids: Tuple[int, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "prompt_token_ids",
            _token_ids("prompt_token_ids", self.prompt_token_ids),
        )
        object.__setattr__(
            self,
            "completion_token_ids",
            _token_ids("completion_token_ids", self.completion_token_ids),
        )

    @property
    def prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def completion_tokens(self) -> int:
        return len(self.completion_token_ids)

    def to_dict(self) -> Mapping[str, object]:
        return MappingProxyType(
            {
                "completion_token_ids": list(self.completion_token_ids),
                "prompt_token_ids": list(self.prompt_token_ids),
            }
        )

    @classmethod
    def from_dict(
        cls, payload: Mapping[str, Any]
    ) -> "TokenizerUsageTracePayload":
        _exact_keys(
            payload,
            ("completion_token_ids", "prompt_token_ids"),
            "tokenizer usage payload",
        )
        for name in ("prompt_token_ids", "completion_token_ids"):
            if not isinstance(payload[name], list):
                raise ValueError(f"{name} must be an array of token IDs")
        return cls(
            prompt_token_ids=tuple(payload["prompt_token_ids"]),
            completion_token_ids=tuple(payload["completion_token_ids"]),
        )


def _safe_directory(path: Union[str, Path]) -> Path:
    requested = Path(path).expanduser()
    if not requested.is_absolute():
        requested = requested.absolute()
    current = Path(requested.anchor)
    for part in requested.parts[1:]:
        current = current / part
        if current.exists() and current.is_symlink():
            raise ValueError("usage trace directory cannot traverse a symbolic link")
    requested.mkdir(parents=True, exist_ok=True)
    if requested.is_symlink() or not requested.is_dir():
        raise ValueError("usage trace directory must be a real directory")
    resolved = requested.resolve()
    if any(resolved.iterdir()):
        raise ValueError("usage trace directory must be empty for a new execution")
    return resolved


def _create_file(path: Path, payload: Mapping[str, object]) -> str:
    content = _canonical_bytes(payload) + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            path.unlink()
        except OSError:
            pass
        raise
    return hashlib.sha256(content).hexdigest()


@dataclass(frozen=True)
class UsageTraceRecord:
    """One immutable raw source consumed by ``ExecutionTraceRecorder``."""

    call_id: str
    source_kind: str
    path: Path
    file_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "call_id", _text("call_id", self.call_id))
        if self.source_kind not in {"provider_response", "tokenizer"}:
            raise ValueError("source_kind must be provider_response or tokenizer")
        source = Path(self.path)
        if not source.is_absolute() or source.is_symlink() or not source.is_file():
            raise ValueError("usage trace path must be an absolute regular file")
        if not isinstance(self.file_sha256, str) or _SHA256.fullmatch(
            self.file_sha256
        ) is None:
            raise ValueError("file_sha256 must be a lowercase SHA-256 digest")
        if hashlib.sha256(source.read_bytes()).hexdigest() != self.file_sha256:
            raise ValueError("usage trace file SHA-256 mismatch")

    def to_dict(self) -> Mapping[str, str]:
        return MappingProxyType(
            {
                "call_id": self.call_id,
                "file_sha256": self.file_sha256,
                "path": str(self.path),
                "source_kind": self.source_kind,
            }
        )


ParsedUsageTracePayload = Union[
    ProviderUsageTracePayload, TokenizerUsageTracePayload
]


def parse_usage_trace_payload(
    source_kind: str,
    content: bytes,
    *,
    expected_call_id: Optional[str] = None,
    expected_provider_seed: Optional[int] = None,
) -> ParsedUsageTracePayload:
    """Strictly replay one persisted provider/tokenizer usage payload."""

    payload = _strict_object(content, "usage trace payload")
    if source_kind == "provider_response":
        parsed: ParsedUsageTracePayload = ProviderUsageTracePayload.from_dict(
            payload
        )
        assert isinstance(parsed, ProviderUsageTracePayload)
        if expected_call_id is not None and parsed.call_id != _text(
            "expected_call_id", expected_call_id
        ):
            raise ValueError("provider usage payload call_id mismatch")
        if expected_provider_seed is not None and parsed.seed != _seed(
            "expected_provider_seed", expected_provider_seed
        ):
            raise ValueError("provider usage payload seed differs from execution seed")
        return parsed
    if source_kind == "tokenizer":
        if expected_provider_seed is not None:
            # Local tokenizer traces do not make a provider-seed claim.
            _seed("expected_provider_seed", expected_provider_seed)
        return TokenizerUsageTracePayload.from_dict(payload)
    raise ValueError("source_kind must be provider_response or tokenizer")


def load_usage_trace_record(
    record: UsageTraceRecord,
    *,
    expected_provider_seed: Optional[int] = None,
) -> ParsedUsageTracePayload:
    """Reopen a record, verify its byte seal, and replay its strict schema."""

    if not isinstance(record, UsageTraceRecord):
        raise TypeError("record must be a UsageTraceRecord")
    content = record.path.read_bytes()
    if hashlib.sha256(content).hexdigest() != record.file_sha256:
        raise ValueError("usage trace file changed after it was recorded")
    return parse_usage_trace_payload(
        record.source_kind,
        content,
        expected_call_id=(
            record.call_id if record.source_kind == "provider_response" else None
        ),
        expected_provider_seed=expected_provider_seed,
    )


@dataclass(frozen=True)
class UsageTraceAggregate:
    """Replay-derived call/token totals and the exact ordered source closure."""

    calls: int
    provider_calls: int
    tokenizer_calls: int
    prompt_tokens: int
    completion_tokens: int
    source_file_sha256: Tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "calls",
            "provider_calls",
            "tokenizer_calls",
            "prompt_tokens",
            "completion_tokens",
        ):
            object.__setattr__(self, name, _count(name, getattr(self, name)))
        if self.calls != self.provider_calls + self.tokenizer_calls:
            raise ValueError("usage aggregate call-kind counts do not sum")
        hashes = tuple(
            _sha256("source_file_sha256 item", value)
            for value in self.source_file_sha256
        )
        if len(set(hashes)) != len(hashes) or len(hashes) != self.calls:
            raise ValueError(
                "usage aggregate requires one unique source hash per call"
            )
        object.__setattr__(self, "source_file_sha256", hashes)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def _content_dict(self) -> Mapping[str, object]:
        return MappingProxyType(
            {
                "calls": self.calls,
                "completion_tokens": self.completion_tokens,
                "format_version": "attackweaver.usage-trace-aggregate.v1",
                "prompt_tokens": self.prompt_tokens,
                "provider_calls": self.provider_calls,
                "source_file_sha256": list(self.source_file_sha256),
                "tokenizer_calls": self.tokenizer_calls,
                "total_tokens": self.total_tokens,
            }
        )

    @property
    def aggregate_sha256(self) -> str:
        return hashlib.sha256(_canonical_bytes(self._content_dict())).hexdigest()

    def to_dict(self) -> Mapping[str, object]:
        payload = dict(self._content_dict())
        payload["aggregate_sha256"] = self.aggregate_sha256
        return MappingProxyType(payload)


def aggregate_usage_trace_records(
    records: Sequence[UsageTraceRecord],
    *,
    expected_provider_seed: Optional[int] = None,
) -> UsageTraceAggregate:
    """Reopen an ordered, gap-free call sequence and independently sum usage."""

    normalized = tuple(records)
    if not all(isinstance(record, UsageTraceRecord) for record in normalized):
        raise TypeError("records must contain UsageTraceRecord values")
    expected_ids = tuple(
        f"call-{index:06d}" for index in range(1, len(normalized) + 1)
    )
    actual_ids = tuple(record.call_id for record in normalized)
    if actual_ids != expected_ids:
        raise ValueError("usage trace records must be gap-free and ordered")
    if len({record.file_sha256 for record in normalized}) != len(normalized):
        raise ValueError("usage trace records must bind unique source files")
    prompt_tokens = 0
    completion_tokens = 0
    provider_calls = 0
    tokenizer_calls = 0
    for record in normalized:
        payload = load_usage_trace_record(
            record, expected_provider_seed=expected_provider_seed
        )
        prompt_tokens += payload.prompt_tokens
        completion_tokens += payload.completion_tokens
        if isinstance(payload, ProviderUsageTracePayload):
            provider_calls += 1
        else:
            tokenizer_calls += 1
    return UsageTraceAggregate(
        calls=len(normalized),
        provider_calls=provider_calls,
        tokenizer_calls=tokenizer_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        source_file_sha256=tuple(record.file_sha256 for record in normalized),
    )


class UsageTraceRecorder:
    """Atomically record a fresh, gap-free source file for every LLM call."""

    def __init__(self, directory: Union[str, Path]) -> None:
        self.directory = _safe_directory(directory)
        self._lock = threading.Lock()
        self._records = []  # type: ignore[var-annotated]

    @property
    def records(self) -> Tuple[UsageTraceRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def _record(
        self, source_kind: str, suffix: str, payload: Mapping[str, object]
    ) -> UsageTraceRecord:
        with self._lock:
            call_id = f"call-{len(self._records) + 1:06d}"
            path = self.directory / f"{call_id}.{suffix}.json"
            content = dict(payload)
            # The tokenizer payload schema is intentionally exactly two arrays
            # because the raw producer re-counts them independently.
            if source_kind == "provider_response":
                content["call_id"] = call_id
                content = dict(ProviderUsageTracePayload.from_dict(content).to_dict())
            elif source_kind == "tokenizer":
                content = dict(TokenizerUsageTracePayload.from_dict(content).to_dict())
            else:
                raise ValueError(
                    "source_kind must be provider_response or tokenizer"
                )
            digest = _create_file(path, content)
            record = UsageTraceRecord(call_id, source_kind, path, digest)
            self._records.append(record)
            return record

    def record_provider_response(
        self,
        *,
        model: str,
        response_model: str,
        response_id: str,
        system_fingerprint: Optional[str],
        created: int,
        seed: int,
        messages_sha256: str,
        request_sha256: str,
        raw_response_content_sha256: str,
        parsed_response_content_sha256: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> UsageTraceRecord:
        payload = {
            "created": _count("created", created),
            "format_version": PROVIDER_USAGE_FORMAT,
            "messages_sha256": _sha256("messages_sha256", messages_sha256),
            "model": _text("model", model),
            "parsed_response_content_sha256": _sha256(
                "parsed_response_content_sha256",
                parsed_response_content_sha256,
            ),
            "raw_response_content_sha256": _sha256(
                "raw_response_content_sha256", raw_response_content_sha256
            ),
            "request_sha256": _sha256("request_sha256", request_sha256),
            "response_id": _text("response_id", response_id),
            "response_model": _text("response_model", response_model),
            "seed": _seed("seed", seed),
            "seed_semantics": PROVIDER_SEED_SEMANTICS,
            "system_fingerprint": _optional_text(
                "system_fingerprint", system_fingerprint
            ),
            "usage": {
                "completion_tokens": _count(
                    "completion_tokens", completion_tokens
                ),
                "prompt_tokens": _count("prompt_tokens", prompt_tokens),
            },
        }
        return self._record("provider_response", "provider", payload)

    def record_tokenizer_ids(
        self,
        *,
        prompt_token_ids: Sequence[int],
        completion_token_ids: Sequence[int],
    ) -> UsageTraceRecord:
        payload = {
            "completion_token_ids": list(
                _token_ids("completion_token_ids", completion_token_ids)
            ),
            "prompt_token_ids": list(
                _token_ids("prompt_token_ids", prompt_token_ids)
            ),
        }
        return self._record("tokenizer", "tokenizer", payload)


__all__ = [
    "PROVIDER_SEED_SEMANTICS",
    "PROVIDER_USAGE_FORMAT",
    "ProviderUsageTracePayload",
    "TokenizerUsageTracePayload",
    "UsageTraceAggregate",
    "UsageTraceRecord",
    "UsageTraceRecorder",
    "aggregate_usage_trace_records",
    "load_usage_trace_record",
    "parse_usage_trace_payload",
]
