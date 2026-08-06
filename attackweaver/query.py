"""Integrity-checked report query graphs and expert-review records.

The manuscript obtains a query graph with an external extractor and then has
three doctoral researchers in system security verify both the query and its
audit-log grounding.  This module records that process without pretending to
perform the human review.  In particular, constructing a
``QueryGraphArtifact`` requires three caller-supplied, independently hashed
review records that all attest to the same final consensus.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any, ClassVar, Mapping, Sequence, Tuple

from .graph import (
    CanonicalEdge,
    CanonicalGraph,
    CanonicalNode,
    CanonicalTriple,
    EntityType,
)


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REVIEWER_ROLE = "doctoral_researcher_in_system_security"


def _nonempty_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text")
    return value.strip()


def require_sha256(value: object, field_name: str) -> str:
    """Validate a canonical lower-case SHA-256 digest."""

    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(
            f"{field_name} must be a lower-case 64-character SHA-256 digest"
        )
    return value


def canonical_json_bytes(payload: object) -> bytes:
    """Encode a JSON value canonically and reject NaN/Infinity."""

    try:
        text = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("artifact payload must be strict JSON") from error
    return text.encode("utf-8")


def canonical_json_sha256(payload: object) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _exact_keys(
    payload: Mapping[str, Any], expected: Sequence[str], artifact_name: str
) -> None:
    if not isinstance(payload, Mapping):
        raise TypeError(f"{artifact_name} must be a JSON object")
    actual = set(payload)
    required = set(expected)
    if actual != required:
        missing = sorted(required - actual)
        extra = sorted(actual - required)
        raise ValueError(
            f"invalid {artifact_name} keys; missing={missing}, extra={extra}"
        )


def _json_timestamp(value: object, field_name: str) -> object:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be boolean")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite")
        return value
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError(f"{field_name} must be null, finite numeric, or text")


def canonical_graph_dict(graph: CanonicalGraph) -> dict[str, object]:
    """Return a deterministic, strict-JSON representation of a graph."""

    if not isinstance(graph, CanonicalGraph):
        raise TypeError("graph must be a CanonicalGraph")
    nodes = []
    for node in sorted(graph.nodes, key=lambda row: row.id):
        if not isinstance(node, CanonicalNode):
            raise TypeError("graph nodes must be CanonicalNode values")
        nodes.append(
            {
                "id": _nonempty_text(node.id, "node.id"),
                "namespace": str(node.namespace),
                "raw_id": _nonempty_text(node.raw_id, "node.raw_id"),
                "type": EntityType(node.type).value,
            }
        )
    edges = []
    for edge in sorted(
        graph.edges, key=lambda row: (row.head, row.relation, row.tail)
    ):
        if not isinstance(edge, CanonicalEdge):
            raise TypeError("graph edges must be CanonicalEdge values")
        if isinstance(edge.count, bool) or not isinstance(edge.count, int):
            raise ValueError("edge.count must be a positive integer")
        if edge.count <= 0:
            raise ValueError("edge.count must be a positive integer")
        edges.append(
            {
                "count": edge.count,
                "first_timestamp": _json_timestamp(
                    edge.first_timestamp, "edge.first_timestamp"
                ),
                "head": _nonempty_text(edge.head, "edge.head"),
                "last_timestamp": _json_timestamp(
                    edge.last_timestamp, "edge.last_timestamp"
                ),
                "relation": _nonempty_text(edge.relation, "edge.relation"),
                "tail": _nonempty_text(edge.tail, "edge.tail"),
            }
        )
    # CanonicalGraph validates endpoint membership and duplicate triples.
    canonical_json_bytes({"edges": edges, "nodes": nodes})
    return {"edges": edges, "nodes": nodes}


def canonical_graph_from_dict(payload: Mapping[str, Any]) -> CanonicalGraph:
    """Decode the exact schema emitted by :func:`canonical_graph_dict`."""

    _exact_keys(payload, ("edges", "nodes"), "canonical graph")
    raw_nodes = payload["nodes"]
    raw_edges = payload["edges"]
    if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
        raise ValueError("canonical graph nodes and edges must be JSON arrays")
    nodes = []
    for raw in raw_nodes:
        _exact_keys(raw, ("id", "namespace", "raw_id", "type"), "graph node")
        namespace = raw["namespace"]
        if not isinstance(namespace, str):
            raise ValueError("node.namespace must be text")
        nodes.append(
            CanonicalNode(
                id=_nonempty_text(raw["id"], "node.id"),
                type=EntityType(raw["type"]),
                raw_id=_nonempty_text(raw["raw_id"], "node.raw_id"),
                namespace=namespace,
            )
        )
    edges = []
    for raw in raw_edges:
        _exact_keys(
            raw,
            (
                "count",
                "first_timestamp",
                "head",
                "last_timestamp",
                "relation",
                "tail",
            ),
            "graph edge",
        )
        count = raw["count"]
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("edge.count must be a positive integer")
        edges.append(
            CanonicalEdge(
                head=_nonempty_text(raw["head"], "edge.head"),
                relation=_nonempty_text(raw["relation"], "edge.relation"),
                tail=_nonempty_text(raw["tail"], "edge.tail"),
                count=count,
                first_timestamp=_json_timestamp(
                    raw["first_timestamp"], "edge.first_timestamp"
                ),
                last_timestamp=_json_timestamp(
                    raw["last_timestamp"], "edge.last_timestamp"
                ),
            )
        )
    graph = CanonicalGraph(
        nodes=tuple(sorted(nodes, key=lambda row: row.id)),
        edges=tuple(sorted(edges, key=lambda row: (row.head, row.relation, row.tail))),
    )
    # Reject noncanonical array order instead of silently changing signed data.
    if canonical_graph_dict(graph) != dict(payload):
        raise ValueError("canonical graph arrays must use deterministic order")
    return graph


def canonical_graph_sha256(graph: CanonicalGraph) -> str:
    return canonical_json_sha256(canonical_graph_dict(graph))


def _triple_dict(triple: CanonicalTriple) -> dict[str, str]:
    if not isinstance(triple, CanonicalTriple):
        raise TypeError("attack edges must be CanonicalTriple values")
    return {
        "head": _nonempty_text(triple.head, "attack_edge.head"),
        "relation": _nonempty_text(triple.relation, "attack_edge.relation"),
        "tail": _nonempty_text(triple.tail, "attack_edge.tail"),
    }


def _triple_from_dict(payload: Mapping[str, Any]) -> CanonicalTriple:
    _exact_keys(payload, ("head", "relation", "tail"), "attack edge")
    return CanonicalTriple(
        head=_nonempty_text(payload["head"], "attack_edge.head"),
        relation=_nonempty_text(payload["relation"], "attack_edge.relation"),
        tail=_nonempty_text(payload["tail"], "attack_edge.tail"),
    )


def review_consensus_payload(
    *,
    approved: bool,
    report_source_id: str,
    report_sha256: str,
    audit_source_id: str,
    audit_sha256: str,
    extracted_query_sha256: str,
    verified_query_sha256: str,
    attack_node_ids: Sequence[str],
    attack_edges: Sequence[CanonicalTriple],
) -> dict[str, object]:
    """Build the content covered by all three final consensus attestations."""

    if not isinstance(approved, bool):
        raise ValueError("approved must be boolean")
    nodes = tuple(sorted(_nonempty_text(value, "attack_node_id") for value in attack_node_ids))
    if not nodes or len(nodes) != len(set(nodes)):
        raise ValueError("attack_node_ids must be non-empty and unique")
    triples = tuple(sorted(attack_edges))
    if not triples or len(triples) != len(set(triples)):
        raise ValueError("attack_edges must be non-empty and unique")
    if any(edge.head not in nodes or edge.tail not in nodes for edge in triples):
        raise ValueError("every annotated attack-edge endpoint must be annotated")
    return {
        "approved": approved,
        "attack_edges": [_triple_dict(edge) for edge in triples],
        "attack_node_ids": list(nodes),
        "audit_sha256": require_sha256(audit_sha256, "audit_sha256"),
        "audit_source_id": _nonempty_text(audit_source_id, "audit_source_id"),
        "extracted_query_sha256": require_sha256(
            extracted_query_sha256, "extracted_query_sha256"
        ),
        "format_version": "attackweaver-review-consensus-v1",
        "report_sha256": require_sha256(report_sha256, "report_sha256"),
        "report_source_id": _nonempty_text(report_source_id, "report_source_id"),
        "verified_query_sha256": require_sha256(
            verified_query_sha256, "verified_query_sha256"
        ),
    }


def compute_review_consensus_sha256(**kwargs: object) -> str:
    """Hash the final query/audit annotation on which reviewers agreed."""

    return canonical_json_sha256(review_consensus_payload(**kwargs))  # type: ignore[arg-type]


@dataclass(frozen=True)
class ExpertReviewRecord:
    """One human-supplied final attestation linked to an independent review.

    SHA-256 values provide integrity and provenance, not proof of reviewer
    identity.  The implementation never creates reviewer identities or attack
    annotations on the caller's behalf.
    """

    FORMAT_VERSION: ClassVar[str] = "attackweaver-expert-review-v1"

    reviewer_id: str
    reviewer_role: str
    independent_review_sha256: str
    report_source_id: str
    report_sha256: str
    audit_source_id: str
    audit_sha256: str
    extracted_query_sha256: str
    verified_query_sha256: str
    attack_node_ids: Tuple[str, ...]
    attack_edges: Tuple[CanonicalTriple, ...]
    consensus_approved: bool
    consensus_sha256: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "reviewer_id", _nonempty_text(self.reviewer_id, "reviewer_id"))
        role = _nonempty_text(self.reviewer_role, "reviewer_role")
        if role != _REVIEWER_ROLE:
            raise ValueError(
                f"reviewer_role must be {_REVIEWER_ROLE!r} for the paper protocol"
            )
        object.__setattr__(self, "reviewer_role", role)
        for field_name in (
            "independent_review_sha256",
            "report_sha256",
            "audit_sha256",
            "extracted_query_sha256",
            "verified_query_sha256",
            "consensus_sha256",
        ):
            object.__setattr__(
                self, field_name, require_sha256(getattr(self, field_name), field_name)
            )
        object.__setattr__(
            self,
            "report_source_id",
            _nonempty_text(self.report_source_id, "report_source_id"),
        )
        object.__setattr__(
            self,
            "audit_source_id",
            _nonempty_text(self.audit_source_id, "audit_source_id"),
        )
        if not isinstance(self.consensus_approved, bool):
            raise ValueError("consensus_approved must be boolean")
        nodes = tuple(
            sorted(_nonempty_text(value, "attack_node_id") for value in self.attack_node_ids)
        )
        triples = tuple(sorted(self.attack_edges))
        object.__setattr__(self, "attack_node_ids", nodes)
        object.__setattr__(self, "attack_edges", triples)
        expected = compute_review_consensus_sha256(
            approved=self.consensus_approved,
            report_source_id=self.report_source_id,
            report_sha256=self.report_sha256,
            audit_source_id=self.audit_source_id,
            audit_sha256=self.audit_sha256,
            extracted_query_sha256=self.extracted_query_sha256,
            verified_query_sha256=self.verified_query_sha256,
            attack_node_ids=nodes,
            attack_edges=triples,
        )
        if self.consensus_sha256 != expected:
            raise ValueError("consensus_sha256 does not cover this review verdict")

    def _content_dict(self) -> dict[str, object]:
        return {
            "attack_edges": [_triple_dict(edge) for edge in self.attack_edges],
            "attack_node_ids": list(self.attack_node_ids),
            "audit_sha256": self.audit_sha256,
            "audit_source_id": self.audit_source_id,
            "consensus_approved": self.consensus_approved,
            "consensus_sha256": self.consensus_sha256,
            "extracted_query_sha256": self.extracted_query_sha256,
            "format_version": self.FORMAT_VERSION,
            "independent_review_sha256": self.independent_review_sha256,
            "report_sha256": self.report_sha256,
            "report_source_id": self.report_source_id,
            "reviewer_id": self.reviewer_id,
            "reviewer_role": self.reviewer_role,
            "verified_query_sha256": self.verified_query_sha256,
        }

    @property
    def record_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["record_sha256"] = self.record_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExpertReviewRecord":
        expected = (
            "attack_edges",
            "attack_node_ids",
            "audit_sha256",
            "audit_source_id",
            "consensus_approved",
            "consensus_sha256",
            "extracted_query_sha256",
            "format_version",
            "independent_review_sha256",
            "record_sha256",
            "report_sha256",
            "report_source_id",
            "reviewer_id",
            "reviewer_role",
            "verified_query_sha256",
        )
        _exact_keys(payload, expected, "expert review record")
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported expert-review format_version")
        nodes = payload["attack_node_ids"]
        edges = payload["attack_edges"]
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ValueError("review attack nodes and edges must be JSON arrays")
        record = cls(
            reviewer_id=payload["reviewer_id"],
            reviewer_role=payload["reviewer_role"],
            independent_review_sha256=payload["independent_review_sha256"],
            report_source_id=payload["report_source_id"],
            report_sha256=payload["report_sha256"],
            audit_source_id=payload["audit_source_id"],
            audit_sha256=payload["audit_sha256"],
            extracted_query_sha256=payload["extracted_query_sha256"],
            verified_query_sha256=payload["verified_query_sha256"],
            attack_node_ids=tuple(nodes),
            attack_edges=tuple(_triple_from_dict(value) for value in edges),
            consensus_approved=payload["consensus_approved"],
            consensus_sha256=payload["consensus_sha256"],
        )
        if payload["record_sha256"] != record.record_sha256:
            raise ValueError("record_sha256 does not match expert review record")
        if record.to_dict() != dict(payload):
            raise ValueError("expert review record is not in canonical order")
        return record


@dataclass(frozen=True)
class QueryGraphArtifact:
    """A verified report-derived query graph with three-reviewer consensus."""

    FORMAT_VERSION: ClassVar[str] = "attackweaver-query-graph-v1"

    artifact_id: str
    report_source_id: str
    report_sha256: str
    audit_source_id: str
    audit_sha256: str
    extractor_name: str
    extractor_version: str
    extractor_config_sha256: str
    extracted_query_sha256: str
    graph: CanonicalGraph
    reviews: Tuple[ExpertReviewRecord, ...]

    def __post_init__(self) -> None:
        for field_name in (
            "artifact_id",
            "report_source_id",
            "audit_source_id",
            "extractor_name",
            "extractor_version",
        ):
            object.__setattr__(
                self, field_name, _nonempty_text(getattr(self, field_name), field_name)
            )
        for field_name in (
            "report_sha256",
            "audit_sha256",
            "extractor_config_sha256",
            "extracted_query_sha256",
        ):
            object.__setattr__(
                self, field_name, require_sha256(getattr(self, field_name), field_name)
            )
        if not isinstance(self.graph, CanonicalGraph):
            raise TypeError("graph must be a CanonicalGraph")
        if not self.graph.nodes or not self.graph.edges:
            raise ValueError("a verified query graph must contain nodes and edges")
        supplied_reviews = tuple(self.reviews)
        if len(supplied_reviews) != 3 or not all(
            isinstance(record, ExpertReviewRecord) for record in supplied_reviews
        ):
            raise ValueError("exactly three expert review records are required")
        reviews = tuple(sorted(supplied_reviews, key=lambda record: record.reviewer_id))
        object.__setattr__(self, "reviews", reviews)
        reviewer_ids = [record.reviewer_id for record in reviews]
        independent_hashes = [record.independent_review_sha256 for record in reviews]
        if len(set(reviewer_ids)) != 3:
            raise ValueError("the three expert reviewers must be distinct")
        if len(set(independent_hashes)) != 3:
            raise ValueError("independent review hashes must be distinct")
        verified_hash = canonical_graph_sha256(self.graph)
        for record in reviews:
            if not record.consensus_approved:
                raise ValueError("all three final review records must approve consensus")
            comparisons = {
                "report_source_id": self.report_source_id,
                "report_sha256": self.report_sha256,
                "audit_source_id": self.audit_source_id,
                "audit_sha256": self.audit_sha256,
                "extracted_query_sha256": self.extracted_query_sha256,
                "verified_query_sha256": verified_hash,
            }
            if any(getattr(record, key) != value for key, value in comparisons.items()):
                raise ValueError("expert review does not match query artifact sources")
        consensus_hashes = {record.consensus_sha256 for record in reviews}
        if len(consensus_hashes) != 1:
            raise ValueError("the three expert records do not share one consensus")

    @property
    def graph_sha256(self) -> str:
        return canonical_graph_sha256(self.graph)

    @property
    def consensus_sha256(self) -> str:
        return self.reviews[0].consensus_sha256

    def _content_dict(self) -> dict[str, object]:
        return {
            "artifact_id": self.artifact_id,
            "audit_sha256": self.audit_sha256,
            "audit_source_id": self.audit_source_id,
            "consensus_sha256": self.consensus_sha256,
            "extracted_query_sha256": self.extracted_query_sha256,
            "extractor_config_sha256": self.extractor_config_sha256,
            "extractor_name": self.extractor_name,
            "extractor_version": self.extractor_version,
            "format_version": self.FORMAT_VERSION,
            "graph": canonical_graph_dict(self.graph),
            "graph_sha256": self.graph_sha256,
            "report_sha256": self.report_sha256,
            "report_source_id": self.report_source_id,
            "reviews": [record.to_dict() for record in self.reviews],
        }

    @property
    def artifact_sha256(self) -> str:
        return canonical_json_sha256(self._content_dict())

    def to_dict(self) -> dict[str, object]:
        payload = self._content_dict()
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    def to_json(self) -> str:
        return canonical_json_bytes(self.to_dict()).decode("utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "QueryGraphArtifact":
        expected = (
            "artifact_id",
            "artifact_sha256",
            "audit_sha256",
            "audit_source_id",
            "consensus_sha256",
            "extracted_query_sha256",
            "extractor_config_sha256",
            "extractor_name",
            "extractor_version",
            "format_version",
            "graph",
            "graph_sha256",
            "report_sha256",
            "report_source_id",
            "reviews",
        )
        _exact_keys(payload, expected, "query graph artifact")
        if payload["format_version"] != cls.FORMAT_VERSION:
            raise ValueError("unsupported query-graph format_version")
        reviews = payload["reviews"]
        graph_payload = payload["graph"]
        if not isinstance(reviews, list) or not isinstance(graph_payload, Mapping):
            raise ValueError("query graph and reviews use invalid JSON types")
        artifact = cls(
            artifact_id=payload["artifact_id"],
            report_source_id=payload["report_source_id"],
            report_sha256=payload["report_sha256"],
            audit_source_id=payload["audit_source_id"],
            audit_sha256=payload["audit_sha256"],
            extractor_name=payload["extractor_name"],
            extractor_version=payload["extractor_version"],
            extractor_config_sha256=payload["extractor_config_sha256"],
            extracted_query_sha256=payload["extracted_query_sha256"],
            graph=canonical_graph_from_dict(graph_payload),
            reviews=tuple(ExpertReviewRecord.from_dict(row) for row in reviews),
        )
        if payload["graph_sha256"] != artifact.graph_sha256:
            raise ValueError("graph_sha256 does not match verified query graph")
        if payload["consensus_sha256"] != artifact.consensus_sha256:
            raise ValueError("consensus_sha256 does not match expert reviews")
        if payload["artifact_sha256"] != artifact.artifact_sha256:
            raise ValueError("artifact_sha256 does not match query graph artifact")
        if artifact.to_dict() != dict(payload):
            raise ValueError("query graph artifact is not in canonical order")
        return artifact

    @classmethod
    def from_json(cls, text: str) -> "QueryGraphArtifact":
        if not isinstance(text, str):
            raise TypeError("query artifact JSON must be text")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError("invalid query artifact JSON") from error
        if not isinstance(payload, Mapping):
            raise ValueError("query artifact JSON must contain one object")
        return cls.from_dict(payload)


__all__ = [
    "ExpertReviewRecord",
    "QueryGraphArtifact",
    "canonical_graph_dict",
    "canonical_graph_from_dict",
    "canonical_graph_sha256",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "compute_review_consensus_sha256",
    "require_sha256",
    "review_consensus_payload",
]
