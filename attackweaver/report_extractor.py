"""Evidence-grounded report-to-query-graph extraction.

The deterministic extractor recognizes only explicit triple declarations and
well-defined ATT&CK/IOC tokens.  Free-form prose is retained as pending human
review evidence.  An optional backend can supply strict typed-triple JSON,
but every returned entity and relation is checked against the report span or
an explicit caller-provided dictionary before a graph is constructed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import ipaddress
import json
import re
import shlex
from types import MappingProxyType
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Union
import unicodedata

from .graph import CanonicalEdge, CanonicalGraph, CanonicalNode, EntityType, canonical_relation, stable_entity_id
from .query import (
    ExpertReviewRecord,
    QueryGraphArtifact,
    canonical_graph_dict,
    canonical_graph_from_dict,
    canonical_graph_sha256,
    canonical_json_bytes,
    canonical_json_sha256,
    require_sha256,
)


_ARROW_RE = re.compile(r"^(?P<subject>.+?)\s*--\[(?P<relation>[^\]\r\n]+)\]->\s*(?P<object>.+?)$")
_DECLARATION_RE = re.compile(r"^(?:evidence|triple)\s*:\s*(?P<body>.+)$", re.IGNORECASE)
_ATTACK_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE)
_HASH_RE = re.compile(r"(?<![A-Fa-f0-9])(?:[A-Fa-f0-9]{64}|[A-Fa-f0-9]{40}|[A-Fa-f0-9]{32})(?![A-Fa-f0-9])")
_IPV4_RE = re.compile(r"(?<![A-Za-z0-9])(?:\d{1,3}\.){3}\d{1,3}(?![A-Za-z0-9])")
_DOMAIN_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+[A-Za-z]{2,63}(?![A-Za-z0-9_-])"
)
_POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9])/(?:[^\s/'\"]+/)+[^\s/'\"]+")
_WINDOWS_PATH_RE = re.compile(r"\b[A-Za-z]:\\(?:[^\\\s'\"]+\\)*[^\\\s'\"]+")
_FILELIKE_SUFFIXES = frozenset(
    {
        "bat",
        "bin",
        "class",
        "csv",
        "dat",
        "dll",
        "doc",
        "docx",
        "dylib",
        "exe",
        "gz",
        "jar",
        "js",
        "json",
        "log",
        "pdf",
        "ppt",
        "pptx",
        "ps1",
        "py",
        "sh",
        "so",
        "sys",
        "tar",
        "txt",
        "xls",
        "xlsx",
        "zip",
    }
)


def _nonempty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text")
    return unicodedata.normalize("NFC", value).strip()


def _exact_keys(payload: Mapping[str, Any], expected: Sequence[str], name: str) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    actual = set(payload)
    required = set(expected)
    if actual != required:
        raise ValueError(
            f"invalid {name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


class QueryExtractionBackend(Protocol):
    """Backend contract for strict, evidence-spanned typed triples."""

    name: str
    version: str

    def extract(self, report_text: str) -> Union[str, Mapping[str, object]]:
        """Return ``{"triples": [...]}`` in the schema checked below."""


@dataclass(frozen=True)
class ReportExtractionConfig:
    namespace: str = "report"
    entity_dictionary: Mapping[str, Union[EntityType, str]] = field(default_factory=dict)
    relation_dictionary: Mapping[str, str] = field(default_factory=dict)
    include_attack_hints: bool = True
    include_ioc_hints: bool = True
    retain_unparsed_evidence: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "namespace", _nonempty(self.namespace, "namespace"))
        entities: Dict[str, EntityType] = {}
        for raw, kind in self.entity_dictionary.items():
            entity = _nonempty(raw, "entity_dictionary key")
            try:
                typed = EntityType(kind)
            except ValueError as error:
                raise ValueError(
                    f"entity_dictionary value for {entity!r} must be a canonical type"
                ) from error
            if entity in entities:
                raise ValueError("entity_dictionary contains duplicate normalized keys")
            entities[entity] = typed
        relations: Dict[str, str] = {}
        for raw, target in self.relation_dictionary.items():
            alias = _nonempty(raw, "relation_dictionary key")
            relations[alias] = canonical_relation(target)
        for name in (
            "include_attack_hints",
            "include_ioc_hints",
            "retain_unparsed_evidence",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        object.__setattr__(self, "entity_dictionary", MappingProxyType(entities))
        object.__setattr__(self, "relation_dictionary", MappingProxyType(relations))

    def to_dict(self) -> Dict[str, object]:
        return {
            "entity_dictionary": {
                key: value.value
                for key, value in sorted(self.entity_dictionary.items())
            },
            "include_attack_hints": self.include_attack_hints,
            "include_ioc_hints": self.include_ioc_hints,
            "namespace": self.namespace,
            "relation_dictionary": dict(sorted(self.relation_dictionary.items())),
            "retain_unparsed_evidence": self.retain_unparsed_evidence,
        }

    @property
    def config_sha256(self) -> str:
        return canonical_json_sha256(self.to_dict())


@dataclass(frozen=True, order=True)
class EvidenceSpan:
    start: int
    end: int
    text: str
    kind: str
    subject: Optional[str] = None
    relation: Optional[str] = None
    object: Optional[str] = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.start, bool)
            or isinstance(self.end, bool)
            or not isinstance(self.start, int)
            or not isinstance(self.end, int)
            or self.start < 0
            or self.end <= self.start
        ):
            raise ValueError("evidence span must have valid zero-based offsets")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("evidence text must be non-empty text")
        if self.kind not in {"triple", "attack_hint", "ioc_hint"}:
            raise ValueError("unsupported evidence kind")
        populated = (self.subject, self.relation, self.object)
        if self.kind == "triple":
            if any(value is None for value in populated):
                raise ValueError("triple evidence requires subject/relation/object")
        elif any(value is not None for value in populated):
            raise ValueError("entity-hint evidence cannot contain a triple")

    def to_dict(self) -> Dict[str, object]:
        return {
            "end": self.end,
            "kind": self.kind,
            "object": self.object,
            "relation": self.relation,
            "start": self.start,
            "subject": self.subject,
            "text": self.text,
        }


@dataclass(frozen=True, order=True)
class ReviewEvidence:
    start: int
    end: int
    text: str
    reason: str = "natural_language_not_explicit_triple"

    def __post_init__(self) -> None:
        if (
            isinstance(self.start, bool)
            or isinstance(self.end, bool)
            or not isinstance(self.start, int)
            or not isinstance(self.end, int)
            or self.start < 0
            or self.end <= self.start
        ):
            raise ValueError("review span must have valid zero-based offsets")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("review evidence text must be non-empty text")
        object.__setattr__(self, "reason", _nonempty(self.reason, "review reason"))

    def to_dict(self) -> Dict[str, object]:
        return {
            "end": self.end,
            "reason": self.reason,
            "start": self.start,
            "text": self.text,
        }


@dataclass(frozen=True)
class ExtractionArtifact:
    FORMAT_VERSION: ClassVar[str] = "attackweaver-report-extraction-v1"

    report_sha256: str
    extractor_name: str
    extractor_version: str
    extractor_sha256: str
    extractor_config_sha256: str
    graph: CanonicalGraph
    evidence_spans: Tuple[EvidenceSpan, ...]
    pending_review: Tuple[ReviewEvidence, ...]

    def __post_init__(self) -> None:
        for name in (
            "report_sha256",
            "extractor_sha256",
            "extractor_config_sha256",
        ):
            object.__setattr__(self, name, require_sha256(getattr(self, name), name))
        object.__setattr__(
            self, "extractor_name", _nonempty(self.extractor_name, "extractor_name")
        )
        object.__setattr__(
            self,
            "extractor_version",
            _nonempty(self.extractor_version, "extractor_version"),
        )
        expected_extractor_sha256 = canonical_json_sha256(
            {"name": self.extractor_name, "version": self.extractor_version}
        )
        if self.extractor_sha256 != expected_extractor_sha256:
            raise ValueError("extractor_sha256 does not cover extractor identity")
        if not isinstance(self.graph, CanonicalGraph):
            raise TypeError("graph must be a CanonicalGraph")
        spans = tuple(sorted(self.evidence_spans))
        reviews = tuple(sorted(self.pending_review))
        if len(spans) != len(set(spans)):
            raise ValueError("evidence spans must be unique")
        if len(reviews) != len(set(reviews)):
            raise ValueError("pending-review spans must be unique")
        object.__setattr__(self, "evidence_spans", spans)
        object.__setattr__(self, "pending_review", reviews)

    @property
    def graph_sha256(self) -> str:
        return canonical_graph_sha256(self.graph)

    @property
    def extracted_query_sha256(self) -> str:
        return self.graph_sha256

    def _content_dict(self) -> Dict[str, object]:
        return {
            "evidence_spans": [row.to_dict() for row in self.evidence_spans],
            "extracted_query_sha256": self.extracted_query_sha256,
            "extractor_config_sha256": self.extractor_config_sha256,
            "extractor_name": self.extractor_name,
            "extractor_sha256": self.extractor_sha256,
            "extractor_version": self.extractor_version,
            "format_version": self.FORMAT_VERSION,
            "graph": canonical_graph_dict(self.graph),
            "graph_sha256": self.graph_sha256,
            "pending_review": [row.to_dict() for row in self.pending_review],
            "report_sha256": self.report_sha256,
        }

    @property
    def artifact_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> Dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    def to_json(self) -> str:
        return canonical_json_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExtractionArtifact":
        """Decode and verify one canonical extraction artifact."""

        expected = (
            "artifact_sha256",
            "evidence_spans",
            "extracted_query_sha256",
            "extractor_config_sha256",
            "extractor_name",
            "extractor_sha256",
            "extractor_version",
            "format_version",
            "graph",
            "graph_sha256",
            "pending_review",
            "report_sha256",
        )
        _exact_keys(payload, expected, "extraction artifact")
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported extraction-artifact format_version")
        graph_payload = payload["graph"]
        raw_spans = payload["evidence_spans"]
        raw_reviews = payload["pending_review"]
        if not isinstance(graph_payload, Mapping):
            raise ValueError("extraction artifact graph must be a JSON object")
        if not isinstance(raw_spans, list) or not isinstance(raw_reviews, list):
            raise ValueError("artifact evidence fields must be JSON arrays")

        spans = []
        for raw in raw_spans:
            _exact_keys(
                raw,
                (
                    "end",
                    "kind",
                    "object",
                    "relation",
                    "start",
                    "subject",
                    "text",
                ),
                "evidence span",
            )
            spans.append(
                EvidenceSpan(
                    start=raw["start"],
                    end=raw["end"],
                    text=raw["text"],
                    kind=_nonempty(raw["kind"], "evidence kind"),
                    subject=_optional_nonempty_text(
                        raw["subject"], "evidence subject"
                    ),
                    relation=_optional_nonempty_text(
                        raw["relation"], "evidence relation"
                    ),
                    object=_optional_nonempty_text(
                        raw["object"], "evidence object"
                    ),
                )
            )

        reviews = []
        for raw in raw_reviews:
            _exact_keys(
                raw,
                ("end", "reason", "start", "text"),
                "pending-review evidence",
            )
            reviews.append(
                ReviewEvidence(
                    start=raw["start"],
                    end=raw["end"],
                    text=raw["text"],
                    reason=raw["reason"],
                )
            )

        artifact = cls(
            report_sha256=payload["report_sha256"],
            extractor_name=payload["extractor_name"],
            extractor_version=payload["extractor_version"],
            extractor_sha256=payload["extractor_sha256"],
            extractor_config_sha256=payload["extractor_config_sha256"],
            graph=canonical_graph_from_dict(graph_payload),
            evidence_spans=tuple(spans),
            pending_review=tuple(reviews),
        )
        supplied_graph_sha256 = require_sha256(
            payload["graph_sha256"], "graph_sha256"
        )
        supplied_extracted_sha256 = require_sha256(
            payload["extracted_query_sha256"], "extracted_query_sha256"
        )
        supplied_artifact_sha256 = require_sha256(
            payload["artifact_sha256"], "artifact_sha256"
        )
        if supplied_graph_sha256 != artifact.graph_sha256:
            raise ValueError("graph_sha256 does not match extracted graph")
        if supplied_extracted_sha256 != artifact.extracted_query_sha256:
            raise ValueError(
                "extracted_query_sha256 does not match extracted graph"
            )
        if supplied_artifact_sha256 != artifact.artifact_sha256:
            raise ValueError("artifact_sha256 does not match extraction artifact")
        if artifact.to_dict() != dict(payload):
            raise ValueError("extraction artifact is not in canonical order")
        return artifact

    @classmethod
    def from_json(cls, text: str) -> "ExtractionArtifact":
        if not isinstance(text, str):
            raise TypeError("extraction artifact JSON must be text")
        try:
            payload = json.loads(
                text,
                object_pairs_hook=_unique_json_object,
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ValueError(f"non-finite JSON constant {value}")
                ),
            )
        except (json.JSONDecodeError, ValueError) as error:
            raise ValueError("invalid extraction artifact JSON") from error
        if not isinstance(payload, Mapping):
            raise ValueError("extraction artifact JSON must contain one object")
        return cls.from_dict(payload)

    def to_query_graph_artifact(
        self,
        *,
        artifact_id: str,
        report_source_id: str,
        audit_source_id: str,
        audit_sha256: str,
        graph: CanonicalGraph,
        reviews: Sequence[ExpertReviewRecord],
    ) -> QueryGraphArtifact:
        """Enter the three-expert workflow with caller-supplied review data."""

        return QueryGraphArtifact(
            artifact_id=artifact_id,
            report_source_id=report_source_id,
            report_sha256=self.report_sha256,
            audit_source_id=audit_source_id,
            audit_sha256=audit_sha256,
            extractor_name=self.extractor_name,
            extractor_version=self.extractor_version,
            extractor_config_sha256=self.extractor_config_sha256,
            extracted_query_sha256=self.extracted_query_sha256,
            graph=graph,
            reviews=tuple(reviews),
        )


@dataclass(frozen=True)
class _ExtractedTriple:
    subject: str
    subject_type: EntityType
    relation: str
    object: str
    object_type: EntityType
    start: int
    end: int
    evidence_text: str


def _optional_nonempty_text(value: object, field_name: str) -> Optional[str]:
    if value is None:
        return None
    return _nonempty(value, field_name)


def _strip_wrapping_quotes(value: str, field_name: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1]
    elif any(character.isspace() for character in text):
        raise ValueError(f"{field_name} containing spaces must be quoted")
    return _nonempty(text, field_name)


def _entity_token(
    expression: str,
    config: ReportExtractionConfig,
    *,
    allow_spaces: bool = False,
) -> Tuple[str, EntityType]:
    text = expression.strip()
    declared_type: Optional[EntityType] = None
    match = re.match(r"^(process|file|socket|other):(.*)$", text, re.IGNORECASE)
    if match:
        declared_type = EntityType(match.group(1).lower())
        text = match.group(2)
    if allow_spaces:
        entity = _nonempty(text, "entity")
    else:
        entity = _strip_wrapping_quotes(text, "entity")
    dictionary_type = config.entity_dictionary.get(entity)
    if declared_type is not None and dictionary_type is not None and declared_type != dictionary_type:
        raise ValueError(f"entity type conflicts with dictionary for {entity!r}")
    if declared_type is not None:
        return entity, declared_type
    if dictionary_type is not None:
        return entity, dictionary_type
    return entity, _hint_type(entity)


def _hint_type(value: str) -> EntityType:
    if _ATTACK_RE.fullmatch(value):
        return EntityType.OTHER
    if _HASH_RE.fullmatch(value) or _POSIX_PATH_RE.fullmatch(value) or _WINDOWS_PATH_RE.fullmatch(value):
        return EntityType.FILE
    try:
        ipaddress.ip_address(value)
        return EntityType.SOCKET
    except ValueError:
        pass
    if (
        _DOMAIN_RE.fullmatch(value)
        and value.rsplit(".", 1)[-1].lower() not in _FILELIKE_SUFFIXES
    ):
        return EntityType.SOCKET
    return EntityType.OTHER


def _relation_token(
    expression: str,
    config: ReportExtractionConfig,
    *,
    allow_spaces: bool = False,
) -> str:
    raw = (
        _nonempty(expression, "relation")
        if allow_spaces
        else _strip_wrapping_quotes(expression, "relation")
    )
    if raw in config.relation_dictionary:
        return config.relation_dictionary[raw]
    return canonical_relation(raw)


def _line_offsets(report_text: str) -> List[Tuple[int, int, str]]:
    rows = []
    offset = 0
    for raw_line in report_text.splitlines(keepends=True):
        without_newline = raw_line.rstrip("\r\n")
        start = offset
        end = start + len(without_newline)
        rows.append((start, end, without_newline))
        offset += len(raw_line)
    if report_text and not rows:
        rows.append((0, len(report_text), report_text))
    return rows


def _explicit_line_triple(
    line: str,
    start: int,
    end: int,
    config: ReportExtractionConfig,
) -> Optional[_ExtractedTriple]:
    stripped = line.strip()
    while stripped.startswith(("- ", "* ")):
        stripped = stripped[2:].lstrip()
    declaration = _DECLARATION_RE.fullmatch(stripped)
    body = declaration.group("body").strip() if declaration else stripped
    arrow = _ARROW_RE.fullmatch(body.rstrip(".;"))
    if arrow:
        subject, subject_type = _entity_token(arrow.group("subject"), config)
        object_value, object_type = _entity_token(arrow.group("object"), config)
        relation = _relation_token(
            arrow.group("relation"), config, allow_spaces=True
        )
        return _ExtractedTriple(
            subject,
            subject_type,
            relation,
            object_value,
            object_type,
            start,
            end,
            line,
        )
    if declaration:
        try:
            tokens = shlex.split(body.rstrip(".;"), posix=True)
        except ValueError:
            return None
        if len(tokens) == 3:
            subject, subject_type = _entity_token(
                tokens[0], config, allow_spaces=True
            )
            object_value, object_type = _entity_token(
                tokens[2], config, allow_spaces=True
            )
            return _ExtractedTriple(
                subject,
                subject_type,
                _relation_token(tokens[1], config, allow_spaces=True),
                object_value,
                object_type,
                start,
                end,
                line,
            )
    return None


def _parse_backend_payload(
    payload: Union[str, Mapping[str, object]],
    report_text: str,
    config: ReportExtractionConfig,
) -> List[_ExtractedTriple]:
    if isinstance(payload, str):
        try:
            decoded = json.loads(
                payload,
                object_pairs_hook=_unique_json_object,
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ValueError(f"non-finite JSON constant {value}")
                ),
            )
        except (json.JSONDecodeError, ValueError) as error:
            raise ValueError("backend returned invalid strict JSON") from error
    else:
        decoded = payload
    if not isinstance(decoded, Mapping):
        raise ValueError("backend response must be one JSON object")
    _exact_keys(decoded, ("triples",), "backend response")
    rows = decoded["triples"]
    if not isinstance(rows, list):
        raise ValueError("backend triples must be a JSON array")
    triples: List[_ExtractedTriple] = []
    for index, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise ValueError(f"backend triple {index} must be an object")
        _exact_keys(
            raw,
            (
                "evidence_end",
                "evidence_start",
                "object",
                "object_type",
                "relation",
                "subject",
                "subject_type",
            ),
            "backend triple",
        )
        subject = _nonempty(raw["subject"], "backend subject")
        object_value = _nonempty(raw["object"], "backend object")
        relation_raw = _nonempty(raw["relation"], "backend relation")
        try:
            subject_type = EntityType(raw["subject_type"])
            object_type = EntityType(raw["object_type"])
        except (TypeError, ValueError) as error:
            raise ValueError("backend entity types must use the canonical vocabulary") from error
        start = raw["evidence_start"]
        end = raw["evidence_end"]
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(report_text)
        ):
            raise ValueError("backend evidence span is outside the report")
        evidence = report_text[start:end]
        if not evidence.strip():
            raise ValueError("backend evidence span cannot be blank")
        for entity, kind, field_name in (
            (subject, subject_type, "subject"),
            (object_value, object_type, "object"),
        ):
            dictionary_type = config.entity_dictionary.get(entity)
            if entity not in evidence and dictionary_type is None:
                raise ValueError(
                    f"backend invented {field_name} {entity!r}; it is absent from "
                    "the evidence span and entity dictionary"
                )
            if dictionary_type is not None and dictionary_type != kind:
                raise ValueError(f"backend {field_name} type conflicts with dictionary")
        relation = canonical_relation(relation_raw)
        dictionary_relations = set(config.relation_dictionary.values())
        if relation_raw not in evidence and relation not in dictionary_relations:
            raise ValueError(
                f"backend invented relation {relation_raw!r}; it is absent from "
                "the evidence span and relation dictionary"
            )
        triples.append(
            _ExtractedTriple(
                subject,
                subject_type,
                relation,
                object_value,
                object_type,
                start,
                end,
                evidence,
            )
        )
    return triples


def _unique_json_object(pairs: object) -> Dict[str, object]:
    result: Dict[str, object] = {}
    for key, value in pairs:  # type: ignore[assignment]
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _hint_matches(report_text: str, config: ReportExtractionConfig) -> List[Tuple[int, int, str, str, EntityType]]:
    results: List[Tuple[int, int, str, str, EntityType]] = []
    patterns = []
    if config.include_attack_hints:
        patterns.append(("attack_hint", _ATTACK_RE, EntityType.OTHER))
    if config.include_ioc_hints:
        patterns.extend(
            (
                ("ioc_hint", _HASH_RE, EntityType.FILE),
                ("ioc_hint", _IPV4_RE, EntityType.SOCKET),
                ("ioc_hint", _DOMAIN_RE, EntityType.SOCKET),
                ("ioc_hint", _POSIX_PATH_RE, EntityType.FILE),
                ("ioc_hint", _WINDOWS_PATH_RE, EntityType.FILE),
            )
        )
    occupied = set()
    for kind, pattern, entity_type in patterns:
        for match in pattern.finditer(report_text):
            span = (match.start(), match.end())
            if span in occupied:
                continue
            value = match.group(0)
            if pattern is _IPV4_RE:
                try:
                    ipaddress.ip_address(value)
                except ValueError:
                    continue
            if pattern is _DOMAIN_RE and value.rsplit(".", 1)[-1].lower() in _FILELIKE_SUFFIXES:
                continue
            occupied.add(span)
            results.append((span[0], span[1], value, kind, entity_type))
    return sorted(results)


class DeterministicReportExtractor:
    """Extract grounded query graphs without creating unstated facts."""

    NAME = "attackweaver-deterministic-report-extractor"
    VERSION = "1.0.0"

    def __init__(
        self,
        config: Optional[ReportExtractionConfig] = None,
        backend: Optional[QueryExtractionBackend] = None,
    ) -> None:
        self.config = config or ReportExtractionConfig()
        self.backend = backend

    def extract(self, report_text: str) -> ExtractionArtifact:
        if not isinstance(report_text, str) or not report_text.strip():
            raise ValueError("report_text must be non-empty text")
        report_sha256 = hashlib.sha256(report_text.encode("utf-8")).hexdigest()
        parsed: List[_ExtractedTriple] = []
        consumed_lines = set()

        if self.backend is None:
            extractor_name = self.NAME
            extractor_version = self.VERSION
            for start, end, line in _line_offsets(report_text):
                if not line.strip():
                    continue
                try:
                    triple = _explicit_line_triple(
                        line, start, end, self.config
                    )
                except ValueError:
                    triple = None
                if triple is not None:
                    parsed.append(triple)
                    consumed_lines.add((start, end))
        else:
            extractor_name = _nonempty(getattr(self.backend, "name", None), "backend.name")
            extractor_version = _nonempty(
                getattr(self.backend, "version", None), "backend.version"
            )
            parsed = _parse_backend_payload(
                self.backend.extract(report_text), report_text, self.config
            )
            for row in parsed:
                for start, end, _line in _line_offsets(report_text):
                    line_text = report_text[start:end]
                    leading = len(line_text) - len(line_text.lstrip())
                    trailing = len(line_text.rstrip())
                    if (
                        row.start <= start + leading
                        and row.end >= start + trailing
                    ):
                        consumed_lines.add((start, end))

        nodes: Dict[str, CanonicalNode] = {}
        raw_types: Dict[str, EntityType] = {}
        edge_rows: Dict[Tuple[str, str, str], Dict[str, int]] = {}
        evidence: List[EvidenceSpan] = []

        def add_node(raw_id: str, kind: EntityType) -> str:
            previous = raw_types.get(raw_id)
            if previous is not None and previous is not kind:
                raise ValueError(f"conflicting entity types for {raw_id!r}")
            raw_types[raw_id] = kind
            node_id = stable_entity_id(raw_id, kind, self.config.namespace)
            nodes[node_id] = CanonicalNode(
                id=node_id,
                type=kind,
                raw_id=raw_id,
                namespace=self.config.namespace,
            )
            return node_id

        for row in parsed:
            head = add_node(row.subject, row.subject_type)
            tail = add_node(row.object, row.object_type)
            key = (head, row.relation, tail)
            edge_rows.setdefault(key, {"count": 0})["count"] += 1
            evidence.append(
                EvidenceSpan(
                    start=row.start,
                    end=row.end,
                    text=row.evidence_text,
                    kind="triple",
                    subject=row.subject,
                    relation=row.relation,
                    object=row.object,
                )
            )

        for start, end, value, kind, entity_type in _hint_matches(
            report_text, self.config
        ):
            hint_type = self.config.entity_dictionary.get(value, entity_type)
            # A conservative lexical IOC recognizer may see a process/file
            # name such as ``powershell.exe`` as domain-shaped.  An explicit
            # typed triple or dictionary has stronger evidence, so the hint
            # is omitted instead of creating a contradictory node.
            if value in raw_types and raw_types[value] is not hint_type:
                continue
            add_node(value, hint_type)
            evidence.append(
                EvidenceSpan(
                    start=start,
                    end=end,
                    text=report_text[start:end],
                    kind=kind,
                )
            )

        graph = CanonicalGraph(
            nodes=tuple(sorted(nodes.values(), key=lambda row: row.id)),
            edges=tuple(
                CanonicalEdge(
                    head=head,
                    relation=relation,
                    tail=tail,
                    count=record["count"],
                )
                for (head, relation, tail), record in sorted(edge_rows.items())
            ),
        )
        pending: List[ReviewEvidence] = []
        if self.config.retain_unparsed_evidence:
            for start, end, line in _line_offsets(report_text):
                if not line.strip() or (start, end) in consumed_lines:
                    continue
                leading = len(line) - len(line.lstrip())
                trailing = len(line.rstrip())
                pending.append(
                    ReviewEvidence(
                        start=start + leading,
                        end=start + trailing,
                        text=line.strip(),
                    )
                )

        extractor_sha256 = canonical_json_sha256(
            {"name": extractor_name, "version": extractor_version}
        )
        return ExtractionArtifact(
            report_sha256=report_sha256,
            extractor_name=extractor_name,
            extractor_version=extractor_version,
            extractor_sha256=extractor_sha256,
            extractor_config_sha256=self.config.config_sha256,
            graph=graph,
            evidence_spans=tuple(evidence),
            pending_review=tuple(pending),
        )


__all__ = [
    "DeterministicReportExtractor",
    "EvidenceSpan",
    "ExtractionArtifact",
    "QueryExtractionBackend",
    "ReportExtractionConfig",
    "ReviewEvidence",
]
