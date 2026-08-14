"""Replayable, independently reviewed truth sources for RQ2 edge labels.

An RQ2 edge-label file is not evidence merely because it hashes its own
booleans.  This module defines the two accepted sources of edge truth:

* a three-reviewer :class:`~attackweaver.query.QueryGraphArtifact`, where a
  candidate edge is positive exactly when its canonical triple belongs to the
  consensus attack-edge annotation; or
* a reviewed edge-annotation artifact assembled from three separate canonical
  reviewer files that agree on every edge in one exact graph-pair candidate.

Both source kinds are embedded, file-hash bound, and replayed whenever an edge
label artifact is decoded.  SHA-256 seals provide integrity and provenance;
they do not manufacture reviewer identity or an annotation.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, ClassVar, Iterable, Literal, Mapping, Sequence, Tuple, Union

from .edge_observations import canonical_edge_observation_source_id
from .json_protocol import parse_strict_json_object
from .perturbations import canonical_triple_identifier
from .query import QueryGraphArtifact, canonical_json_bytes, canonical_json_sha256, require_sha256


PathLike = Union[str, Path]
EdgeTruthSourceKind = Literal[
    "query_graph_artifact", "reviewed_edge_annotation"
]

_REVIEWER_ROLE = "doctoral_researcher_in_system_security"
_QUERY_PROTOCOL = {
    "candidate_domain": "all_canonical_candidate_edges",
    "format_version": "attackweaver.rq2-edge-label-protocol.v1",
    "negative_rule": "candidate_edge_absent_from_consensus_attack_edges",
    "positive_rule": "candidate_edge_in_consensus_attack_edges",
    "required_reviewers": 3,
    "source_kind": "query_graph_artifact",
}
_INDEPENDENT_PROTOCOL = {
    "candidate_domain": "all_canonical_candidate_edges",
    "consensus_rule": "three_independent_reviews_exactly_agree",
    "format_version": "attackweaver.rq2-edge-label-protocol.v1",
    "required_reviewers": 3,
    "source_kind": "reviewed_edge_annotation",
}


def edge_label_protocol_sha256(source_kind: EdgeTruthSourceKind) -> str:
    """Return the immutable derivation-protocol hash for one source kind."""

    if source_kind == "query_graph_artifact":
        return canonical_json_sha256(_QUERY_PROTOCOL)
    if source_kind == "reviewed_edge_annotation":
        return canonical_json_sha256(_INDEPENDENT_PROTOCOL)
    raise ValueError("unsupported RQ2 edge-truth source kind")


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field_name} must be trimmed non-empty text")
    return value


def _exact_keys(
    payload: Mapping[str, Any], expected: Iterable[str], artifact_name: str
) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{artifact_name} must be a JSON object")
    actual = set(payload)
    required = set(expected)
    if actual != required:
        raise ValueError(
            f"invalid {artifact_name} keys; missing={sorted(required - actual)}, "
            f"extra={sorted(actual - required)}"
        )


def _canonical_file_bytes(value: object) -> bytes:
    return canonical_json_bytes(value) + b"\n"


def _read_canonical_object(path: PathLike, artifact_name: str) -> tuple[Mapping[str, object], str]:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"{artifact_name} must be a regular non-symlink file")
    try:
        raw = source.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeError) as error:
        raise ValueError(f"cannot read {artifact_name} {source}: {error}") from error
    try:
        payload = parse_strict_json_object(text)
    except ValueError as error:
        raise ValueError(f"invalid {artifact_name}: {error}") from error
    if raw != _canonical_file_bytes(payload):
        raise ValueError(f"{artifact_name} must be canonical JSON plus one newline")
    return payload, hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class IndependentEdgeReviewRecord:
    """One reviewer-supplied, pair-bound, complete candidate-edge verdict."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver.independent-edge-review.v1"

    annotation_id: str
    pair_id: str
    pair_sha256: str
    candidate_graph_sha256: str
    reviewer_id: str
    reviewer_role: str
    protocol_sha256: str
    canonical_edge_ids: Tuple[str, ...]
    labels: Tuple[bool, ...]

    def __post_init__(self) -> None:
        for name in ("annotation_id", "pair_id", "reviewer_id"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        role = _text(self.reviewer_role, "reviewer_role")
        if role != _REVIEWER_ROLE:
            raise ValueError(f"reviewer_role must be {_REVIEWER_ROLE!r}")
        object.__setattr__(self, "reviewer_role", role)
        require_sha256(self.pair_sha256, "pair_sha256")
        require_sha256(self.candidate_graph_sha256, "candidate_graph_sha256")
        expected_protocol = edge_label_protocol_sha256("reviewed_edge_annotation")
        if self.protocol_sha256 != expected_protocol:
            raise ValueError("independent edge review uses a foreign protocol")
        edge_ids = tuple(
            canonical_edge_observation_source_id(value)
            for value in self.canonical_edge_ids
        )
        labels = tuple(self.labels)
        if (
            not edge_ids
            or len(edge_ids) != len(labels)
            or len(set(edge_ids)) != len(edge_ids)
        ):
            raise ValueError("independent edge review must label a unique non-empty domain")
        if any(not isinstance(value, bool) for value in labels):
            raise ValueError("independent edge-review labels must be boolean")
        object.__setattr__(self, "canonical_edge_ids", edge_ids)
        object.__setattr__(self, "labels", labels)

    def _content_dict(self) -> dict[str, object]:
        return {
            "annotation_id": self.annotation_id,
            "candidate_graph_sha256": self.candidate_graph_sha256,
            "canonical_edge_ids": list(self.canonical_edge_ids),
            "format_version": self.FORMAT_VERSION,
            "labels": list(self.labels),
            "pair_id": self.pair_id,
            "pair_sha256": self.pair_sha256,
            "protocol_sha256": self.protocol_sha256,
            "reviewer_id": self.reviewer_id,
            "reviewer_role": self.reviewer_role,
        }

    @property
    def record_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["record_sha256"] = self.record_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "IndependentEdgeReviewRecord":
        _exact_keys(
            payload,
            (
                "annotation_id",
                "candidate_graph_sha256",
                "canonical_edge_ids",
                "format_version",
                "labels",
                "pair_id",
                "pair_sha256",
                "protocol_sha256",
                "record_sha256",
                "reviewer_id",
                "reviewer_role",
            ),
            "independent edge review",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported independent edge-review format_version")
        if not isinstance(payload["canonical_edge_ids"], list) or not isinstance(
            payload["labels"], list
        ):
            raise ValueError("independent edge-review IDs and labels must be arrays")
        record = cls(
            annotation_id=payload["annotation_id"],
            pair_id=payload["pair_id"],
            pair_sha256=payload["pair_sha256"],
            candidate_graph_sha256=payload["candidate_graph_sha256"],
            reviewer_id=payload["reviewer_id"],
            reviewer_role=payload["reviewer_role"],
            protocol_sha256=payload["protocol_sha256"],
            canonical_edge_ids=tuple(payload["canonical_edge_ids"]),
            labels=tuple(payload["labels"]),
        )
        if payload["record_sha256"] != record.record_sha256:
            raise ValueError("independent edge-review record_sha256 mismatch")
        if record.to_dict() != dict(payload):
            raise ValueError("independent edge review is not canonical")
        return record


@dataclass(frozen=True)
class IndependentEdgeReviewFile:
    """An embedded review record bound to its separately supplied file bytes."""

    review_file_sha256: str
    review: IndependentEdgeReviewRecord

    def __post_init__(self) -> None:
        require_sha256(self.review_file_sha256, "review_file_sha256")
        if not isinstance(self.review, IndependentEdgeReviewRecord):
            raise TypeError("review must be an IndependentEdgeReviewRecord")
        expected = hashlib.sha256(_canonical_file_bytes(self.review.to_dict())).hexdigest()
        if self.review_file_sha256 != expected:
            raise ValueError("independent review file hash does not cover its record")

    def to_dict(self) -> dict[str, object]:
        return {
            "review": self.review.to_dict(),
            "review_file_sha256": self.review_file_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "IndependentEdgeReviewFile":
        _exact_keys(payload, ("review", "review_file_sha256"), "edge-review file binding")
        if not isinstance(payload["review"], Mapping):
            raise ValueError("edge-review file binding review must be an object")
        return cls(
            review_file_sha256=payload["review_file_sha256"],
            review=IndependentEdgeReviewRecord.from_dict(payload["review"]),
        )


@dataclass(frozen=True)
class ReviewedEdgeAnnotationArtifact:
    """Three independent files with exact consensus over one candidate graph."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver.reviewed-edge-annotation.v1"

    annotation_id: str
    pair_id: str
    pair_sha256: str
    candidate_graph_sha256: str
    protocol_sha256: str
    reviews: Tuple[IndependentEdgeReviewFile, ...]

    def __post_init__(self) -> None:
        for name in ("annotation_id", "pair_id"):
            object.__setattr__(self, name, _text(getattr(self, name), name))
        require_sha256(self.pair_sha256, "pair_sha256")
        require_sha256(self.candidate_graph_sha256, "candidate_graph_sha256")
        expected_protocol = edge_label_protocol_sha256("reviewed_edge_annotation")
        if self.protocol_sha256 != expected_protocol:
            raise ValueError("reviewed edge annotation uses a foreign protocol")
        supplied = tuple(self.reviews)
        if len(supplied) != 3 or not all(
            isinstance(value, IndependentEdgeReviewFile) for value in supplied
        ):
            raise ValueError("reviewed edge annotation requires exactly three review files")
        reviews = tuple(sorted(supplied, key=lambda value: value.review.reviewer_id))
        object.__setattr__(self, "reviews", reviews)
        reviewer_ids = tuple(value.review.reviewer_id for value in reviews)
        file_hashes = tuple(value.review_file_sha256 for value in reviews)
        record_hashes = tuple(value.review.record_sha256 for value in reviews)
        if len(set(reviewer_ids)) != 3 or len(set(file_hashes)) != 3 or len(set(record_hashes)) != 3:
            raise ValueError("edge annotation reviews must be independently identifiable")
        for binding in reviews:
            review = binding.review
            if (
                review.annotation_id != self.annotation_id
                or review.pair_id != self.pair_id
                or review.pair_sha256 != self.pair_sha256
                or review.candidate_graph_sha256 != self.candidate_graph_sha256
                or review.protocol_sha256 != self.protocol_sha256
            ):
                raise ValueError("independent edge review differs from annotation lineage")
        edge_domains = {value.review.canonical_edge_ids for value in reviews}
        verdicts = {value.review.labels for value in reviews}
        if len(edge_domains) != 1 or len(verdicts) != 1:
            raise ValueError("three independent edge reviews do not reach exact consensus")

    @property
    def canonical_edge_ids(self) -> Tuple[str, ...]:
        return self.reviews[0].review.canonical_edge_ids

    @property
    def labels(self) -> Tuple[bool, ...]:
        return self.reviews[0].review.labels

    def _consensus_content(self) -> dict[str, object]:
        return {
            "annotation_id": self.annotation_id,
            "candidate_graph_sha256": self.candidate_graph_sha256,
            "canonical_edge_ids": list(self.canonical_edge_ids),
            "format_version": "attackweaver.edge-annotation-consensus.v1",
            "labels": list(self.labels),
            "pair_id": self.pair_id,
            "pair_sha256": self.pair_sha256,
            "protocol_sha256": self.protocol_sha256,
            "review_file_sha256": [value.review_file_sha256 for value in self.reviews],
            "review_record_sha256": [value.review.record_sha256 for value in self.reviews],
        }

    @property
    def consensus_sha256(self) -> str:
        return canonical_json_sha256(self._consensus_content())

    def _content_dict(self) -> dict[str, object]:
        return {
            "annotation_id": self.annotation_id,
            "candidate_graph_sha256": self.candidate_graph_sha256,
            "consensus_sha256": self.consensus_sha256,
            "format_version": self.FORMAT_VERSION,
            "pair_id": self.pair_id,
            "pair_sha256": self.pair_sha256,
            "protocol_sha256": self.protocol_sha256,
            "reviews": [value.to_dict() for value in self.reviews],
        }

    @property
    def artifact_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ReviewedEdgeAnnotationArtifact":
        _exact_keys(
            payload,
            (
                "annotation_id",
                "artifact_sha256",
                "candidate_graph_sha256",
                "consensus_sha256",
                "format_version",
                "pair_id",
                "pair_sha256",
                "protocol_sha256",
                "reviews",
            ),
            "reviewed edge annotation",
        )
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported reviewed edge-annotation format_version")
        if not isinstance(payload["reviews"], list):
            raise ValueError("reviewed edge-annotation reviews must be an array")
        artifact = cls(
            annotation_id=payload["annotation_id"],
            pair_id=payload["pair_id"],
            pair_sha256=payload["pair_sha256"],
            candidate_graph_sha256=payload["candidate_graph_sha256"],
            protocol_sha256=payload["protocol_sha256"],
            reviews=tuple(IndependentEdgeReviewFile.from_dict(value) for value in payload["reviews"]),
        )
        if payload["consensus_sha256"] != artifact.consensus_sha256:
            raise ValueError("reviewed edge-annotation consensus_sha256 mismatch")
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("reviewed edge-annotation artifact_sha256 mismatch")
        if artifact.to_dict() != dict(payload):
            raise ValueError("reviewed edge annotation is not canonical")
        return artifact


def build_reviewed_edge_annotation(
    review_paths: Sequence[PathLike],
) -> ReviewedEdgeAnnotationArtifact:
    """Build a consensus artifact from exactly three separate canonical files."""

    paths = tuple(Path(value) for value in review_paths)
    if len(paths) != 3 or len({value.resolve() for value in paths}) != 3:
        raise ValueError("exactly three distinct independent review paths are required")
    bindings = []
    for path in paths:
        payload, file_sha256 = _read_canonical_object(path, "independent edge review")
        bindings.append(
            IndependentEdgeReviewFile(
                review_file_sha256=file_sha256,
                review=IndependentEdgeReviewRecord.from_dict(payload),
            )
        )
    first = bindings[0].review
    return ReviewedEdgeAnnotationArtifact(
        annotation_id=first.annotation_id,
        pair_id=first.pair_id,
        pair_sha256=first.pair_sha256,
        candidate_graph_sha256=first.candidate_graph_sha256,
        protocol_sha256=first.protocol_sha256,
        reviews=tuple(bindings),
    )


TruthSourceArtifact = Union[QueryGraphArtifact, ReviewedEdgeAnnotationArtifact]


@dataclass(frozen=True)
class EdgeLabelSourceBinding:
    """Embedded source with exact file, semantic, consensus, and protocol seals."""

    source_kind: EdgeTruthSourceKind
    source_file_sha256: str
    source_semantic_sha256: str
    consensus_sha256: str
    protocol_sha256: str
    source_artifact: TruthSourceArtifact

    def __post_init__(self) -> None:
        if self.source_kind not in {"query_graph_artifact", "reviewed_edge_annotation"}:
            raise ValueError("unsupported edge-label annotation source kind")
        for name in (
            "source_file_sha256",
            "source_semantic_sha256",
            "consensus_sha256",
            "protocol_sha256",
        ):
            require_sha256(getattr(self, name), name)
        if self.source_kind == "query_graph_artifact":
            if not isinstance(self.source_artifact, QueryGraphArtifact):
                raise TypeError("query source must embed a QueryGraphArtifact")
            semantic = self.source_artifact.artifact_sha256
            consensus = self.source_artifact.consensus_sha256
        else:
            if not isinstance(self.source_artifact, ReviewedEdgeAnnotationArtifact):
                raise TypeError(
                    "reviewed source must embed a ReviewedEdgeAnnotationArtifact"
                )
            semantic = self.source_artifact.artifact_sha256
            consensus = self.source_artifact.consensus_sha256
        protocol = edge_label_protocol_sha256(self.source_kind)
        if (
            self.source_semantic_sha256 != semantic
            or self.consensus_sha256 != consensus
            or self.protocol_sha256 != protocol
        ):
            raise ValueError("edge-label source semantic/consensus/protocol binding mismatch")
        canonical = canonical_json_bytes(self.source_artifact.to_dict())
        accepted_file_hashes = {
            hashlib.sha256(canonical).hexdigest(),
            hashlib.sha256(canonical + b"\n").hexdigest(),
        }
        if self.source_file_sha256 not in accepted_file_hashes:
            raise ValueError("edge-label source file hash cannot be replayed from its artifact")

    @property
    def expected_labels_by_edge_id(self) -> Mapping[str, bool]:
        if self.source_kind == "query_graph_artifact":
            artifact = self.source_artifact
            assert isinstance(artifact, QueryGraphArtifact)
            positive = {
                canonical_triple_identifier(edge)
                for edge in artifact.reviews[0].attack_edges
            }
            return {value: True for value in positive}
        artifact = self.source_artifact
        assert isinstance(artifact, ReviewedEdgeAnnotationArtifact)
        return dict(zip(artifact.canonical_edge_ids, artifact.labels))

    def to_dict(self) -> dict[str, object]:
        return {
            "consensus_sha256": self.consensus_sha256,
            "protocol_sha256": self.protocol_sha256,
            "source_artifact": self.source_artifact.to_dict(),
            "source_file_sha256": self.source_file_sha256,
            "source_kind": self.source_kind,
            "source_semantic_sha256": self.source_semantic_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "EdgeLabelSourceBinding":
        _exact_keys(
            payload,
            (
                "consensus_sha256",
                "protocol_sha256",
                "source_artifact",
                "source_file_sha256",
                "source_kind",
                "source_semantic_sha256",
            ),
            "edge-label source binding",
        )
        raw_artifact = payload["source_artifact"]
        if not isinstance(raw_artifact, Mapping):
            raise ValueError("edge-label source artifact must be an object")
        source_kind = payload["source_kind"]
        if source_kind == "query_graph_artifact":
            artifact: TruthSourceArtifact = QueryGraphArtifact.from_dict(raw_artifact)
        elif source_kind == "reviewed_edge_annotation":
            artifact = ReviewedEdgeAnnotationArtifact.from_dict(raw_artifact)
        else:
            raise ValueError("unsupported edge-label source kind")
        return cls(
            source_kind=source_kind,
            source_file_sha256=payload["source_file_sha256"],
            source_semantic_sha256=payload["source_semantic_sha256"],
            consensus_sha256=payload["consensus_sha256"],
            protocol_sha256=payload["protocol_sha256"],
            source_artifact=artifact,
        )


def load_edge_label_source(path: PathLike) -> EdgeLabelSourceBinding:
    """Load one accepted source file and retain its exact byte identity."""

    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("edge-label truth source must be a regular non-symlink file")
    try:
        raw = source.read_bytes()
        payload = parse_strict_json_object(raw.decode("utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"cannot load edge-label truth source {source}: {error}") from error
    version = payload.get("format_version")
    if version == QueryGraphArtifact.FORMAT_VERSION:
        artifact: TruthSourceArtifact = QueryGraphArtifact.from_dict(payload)
        kind: EdgeTruthSourceKind = "query_graph_artifact"
        semantic = artifact.artifact_sha256
        consensus = artifact.consensus_sha256
    elif version == ReviewedEdgeAnnotationArtifact.FORMAT_VERSION:
        artifact = ReviewedEdgeAnnotationArtifact.from_dict(payload)
        kind = "reviewed_edge_annotation"
        semantic = artifact.artifact_sha256
        consensus = artifact.consensus_sha256
    else:
        raise ValueError("edge-label truth source has an unsupported format_version")
    # SourceBinding accepts canonical JSON with or without exactly one newline;
    # reject alternate whitespace so the embedded artifact can replay file bytes.
    canonical = canonical_json_bytes(artifact.to_dict())
    if raw not in {canonical, canonical + b"\n"}:
        raise ValueError("edge-label truth source must use canonical JSON bytes")
    return EdgeLabelSourceBinding(
        source_kind=kind,
        source_file_sha256=hashlib.sha256(raw).hexdigest(),
        source_semantic_sha256=semantic,
        consensus_sha256=consensus,
        protocol_sha256=edge_label_protocol_sha256(kind),
        source_artifact=artifact,
    )


def write_independent_edge_review(
    review: IndependentEdgeReviewRecord, path: PathLike
) -> None:
    if not isinstance(review, IndependentEdgeReviewRecord):
        raise TypeError("review must be an IndependentEdgeReviewRecord")
    Path(path).write_bytes(_canonical_file_bytes(review.to_dict()))


def write_reviewed_edge_annotation(
    artifact: ReviewedEdgeAnnotationArtifact, path: PathLike
) -> None:
    if not isinstance(artifact, ReviewedEdgeAnnotationArtifact):
        raise TypeError("artifact must be a ReviewedEdgeAnnotationArtifact")
    Path(path).write_bytes(_canonical_file_bytes(artifact.to_dict()))


__all__ = [
    "EdgeLabelSourceBinding",
    "IndependentEdgeReviewFile",
    "IndependentEdgeReviewRecord",
    "ReviewedEdgeAnnotationArtifact",
    "build_reviewed_edge_annotation",
    "edge_label_protocol_sha256",
    "load_edge_label_source",
    "write_independent_edge_review",
    "write_reviewed_edge_annotation",
]
