"""Stable identities for repeated canonical edges in graph-pair evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .query import canonical_json_sha256, require_sha256


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field_name} must be trimmed non-empty text")
    return value


def canonical_edge_observation_source_id(value: object) -> str:
    """Validate a canonical triple identifier used as an observation source."""

    identifier = _text(value, "canonical_edge_id")
    prefix = "triple-sha256:"
    if not identifier.startswith(prefix):
        raise ValueError("canonical_edge_id must use the triple-sha256 namespace")
    require_sha256(identifier[len(prefix) :], "canonical_edge_id digest")
    return identifier


def pair_scoped_edge_observation_id(
    pair_id: str,
    pair_sha256: str,
    canonical_edge_id: str,
) -> str:
    """Return a stable global ID for one canonical edge occurrence in one pair.

    The pair hash is included alongside the human-readable pair ID so moving a
    canonical triple between pair artifacts cannot retain an observation ID.
    """

    normalized_pair_id = _text(pair_id, "pair_id")
    normalized_pair_sha256 = require_sha256(pair_sha256, "pair_sha256")
    normalized_edge_id = canonical_edge_observation_source_id(canonical_edge_id)
    digest = canonical_json_sha256(
        {
            "canonical_edge_id": normalized_edge_id,
            "format_version": "attackweaver.pair-edge-observation.v1",
            "pair_id": normalized_pair_id,
            "pair_sha256": normalized_pair_sha256,
        }
    )
    return f"pair-edge-sha256:{digest}"


@dataclass(frozen=True)
class PairEdgeObservation:
    """One pair-scoped edge identity and optional reviewed binary label."""

    pair_id: str
    pair_sha256: str
    canonical_edge_id: str
    observation_edge_id: str
    label: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "pair_id", _text(self.pair_id, "pair_id"))
        require_sha256(self.pair_sha256, "pair_sha256")
        object.__setattr__(
            self,
            "canonical_edge_id",
            canonical_edge_observation_source_id(self.canonical_edge_id),
        )
        expected = pair_scoped_edge_observation_id(
            self.pair_id, self.pair_sha256, self.canonical_edge_id
        )
        if self.observation_edge_id != expected:
            raise ValueError("observation_edge_id does not bind its pair and edge")
        if not isinstance(self.label, bool):
            raise TypeError("pair-edge observation label must be boolean")

    def to_dict(self) -> Dict[str, object]:
        return {
            "canonical_edge_id": self.canonical_edge_id,
            "label": self.label,
            "observation_edge_id": self.observation_edge_id,
            "pair_id": self.pair_id,
            "pair_sha256": self.pair_sha256,
        }


__all__ = [
    "PairEdgeObservation",
    "canonical_edge_observation_source_id",
    "pair_scoped_edge_observation_id",
]
