"""Deterministic, auditable robustness perturbations.

The two paper-aligned stress levels are 30% and 50%.  Selection is independent
of caller input order: identifiers are ranked by a canonical SHA-256 score
derived from the perturbation name, seed, and identifier.  Counts use decimal
round-half-up, which is recorded in every manifest.

Selection manifests can also be applied to real canonical graphs.  The strict
paper camouflage path derives a deterministic benign candidate cohort whose
size equals the reviewed attack-edge population, requires every candidate to
touch an attack node, and copies only observed benign edges absent from the
parent graph.  IOC dilution only removes selected edges that already exist in
the supplied query graph.  Neither operation fabricates graph content.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple, Union

from .graph import CanonicalEdge, CanonicalGraph, CanonicalTriple
from .query import (
    QueryGraphArtifact,
    canonical_graph_dict,
    canonical_graph_sha256,
)


_SCHEMA_VERSION = "attackweaver.perturbation.v1"
_GRAPH_SCHEMA_VERSION = "attackweaver.graph-perturbation.v2"
_ALLOWED_PERCENTAGES = {30, 50}
_ACTIONS = {
    "benign_camouflage": "inject",
    "ioc_dilution": "mask",
}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def _normalize_identifiers(identifiers: Iterable[str]) -> Tuple[str, ...]:
    normalized = []
    for identifier in identifiers:
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("perturbation identifiers must be non-empty strings")
        normalized.append(identifier)
    if not normalized:
        raise ValueError("the perturbation population cannot be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError("perturbation identifiers must be unique")
    return tuple(sorted(normalized))


def _selected_count(population_size: int, percentage: int) -> int:
    raw = Decimal(population_size) * Decimal(percentage) / Decimal(100)
    return int(raw.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _require_sha256(
    value: Optional[str], field_name: str, *, optional: bool = False
) -> None:
    if optional and value is None:
        return
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field_name} must be a lowercase SHA-256 digest")


def _edge_dict(edge: CanonicalEdge) -> Dict[str, Any]:
    """Serialize one real canonical edge using the graph artifact schema."""

    if not isinstance(edge, CanonicalEdge):
        raise TypeError("edge must be a CanonicalEdge")
    if (
        isinstance(edge.count, bool)
        or not isinstance(edge.count, int)
        or edge.count <= 0
    ):
        raise ValueError("edge.count must be a positive integer")
    for field_name, value in (
        ("edge.head", edge.head),
        ("edge.relation", edge.relation),
        ("edge.tail", edge.tail),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be non-empty text")
    payload = {
        "count": edge.count,
        "first_timestamp": edge.first_timestamp,
        "head": edge.head,
        "last_timestamp": edge.last_timestamp,
        "relation": edge.relation,
        "tail": edge.tail,
    }
    for field_name, value in (
        ("edge.first_timestamp", edge.first_timestamp),
        ("edge.last_timestamp", edge.last_timestamp),
    ):
        if value is None:
            continue
        if isinstance(value, bool):
            raise ValueError(f"{field_name} cannot be boolean")
        if isinstance(value, int):
            continue
        if isinstance(value, float) and math.isfinite(value):
            continue
        if isinstance(value, str) and value.strip():
            continue
        raise ValueError(f"{field_name} must be null, finite numeric, or text")
    # This also rejects any remaining non-JSON values.
    _canonical_json(payload)
    return payload


def canonical_triple_identifier(triple: CanonicalTriple) -> str:
    """Return a stable ID for a real canonical ``(head, relation, tail)``."""

    if not isinstance(triple, CanonicalTriple):
        raise TypeError("triple must be a CanonicalTriple")
    payload = {
        "head": triple.head,
        "relation": triple.relation,
        "tail": triple.tail,
    }
    # Validate all fields as canonical edge text without inventing graph data.
    if any(
        not isinstance(value, str) or not value.strip() for value in payload.values()
    ):
        raise ValueError("canonical triple fields must be non-empty strings")
    return "triple-sha256:" + _sha256_json(payload)


def canonical_edge_identifier(edge: CanonicalEdge) -> str:
    """Return the canonical-triple ID of an existing edge."""

    if not isinstance(edge, CanonicalEdge):
        raise TypeError("edge must be a CanonicalEdge")
    return canonical_triple_identifier(edge.triple)


def graph_edge_identifier_map(graph: CanonicalGraph) -> Dict[str, CanonicalEdge]:
    """Map stable triple IDs to the graph's actual ``CanonicalEdge`` values."""

    if not isinstance(graph, CanonicalGraph):
        raise TypeError("graph must be a CanonicalGraph")
    canonical_graph_dict(graph)  # strict schema validation
    mapping: Dict[str, CanonicalEdge] = {}
    for edge in graph.edges:
        identifier = canonical_edge_identifier(edge)
        if identifier in mapping:
            raise ValueError("canonical edge identifier collision")
        mapping[identifier] = edge
    return dict(sorted(mapping.items()))


def graph_edge_identifiers(graph: CanonicalGraph) -> Tuple[str, ...]:
    """Return the graph's canonical triple IDs in deterministic order."""

    return tuple(graph_edge_identifier_map(graph))


def derive_attack_neighborhood_camouflage_pool(
    provenance_graph: CanonicalGraph,
    benign_graph: CanonicalGraph,
    *,
    attack_node_ids: Iterable[str],
    reference_attack_edge_ids: Iterable[str],
    seed: int,
    eligible_edge_ids: Optional[Iterable[str]] = None,
    community_by_node: Optional[Mapping[str, int]] = None,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Return ``(all_candidates, reference_sized_cohort)`` for paper RQ7.

    The percentage in the manuscript is relative to the number of original
    attack-related edges, not to an arbitrary benign source pool.  We therefore
    first restrict real benign edges to novel interactions incident to reviewed
    attack nodes, then deterministically choose a cohort with exactly the same
    cardinality as the reviewed attack-edge population.  Applying the existing
    30/50-percent manifest to that cohort yields the stated injection count and
    makes the paired conditions nested for a fixed seed.
    """

    if not isinstance(provenance_graph, CanonicalGraph):
        raise TypeError("provenance_graph must be a CanonicalGraph")
    if not isinstance(benign_graph, CanonicalGraph):
        raise TypeError("benign_graph must be a CanonicalGraph")
    _validate_seed(seed)
    canonical_graph_dict(provenance_graph)
    canonical_graph_dict(benign_graph)

    attack_nodes = set(_normalize_identifiers(attack_node_ids))
    parent_nodes = provenance_graph.node_map
    unknown_attack_nodes = sorted(attack_nodes - set(parent_nodes))
    if unknown_attack_nodes:
        raise ValueError(
            "reviewed attack nodes are absent from the provenance graph: "
            + ", ".join(unknown_attack_nodes)
        )

    parent_edges = graph_edge_identifier_map(provenance_graph)
    reference = _normalize_identifiers(reference_attack_edge_ids)
    unknown_reference = sorted(set(reference) - set(parent_edges))
    if unknown_reference:
        raise ValueError(
            "reviewed attack edges are absent from the provenance graph: "
            + ", ".join(unknown_reference)
        )
    unrelated_reference = sorted(
        identifier
        for identifier in reference
        if not attack_nodes.intersection(
            (parent_edges[identifier].head, parent_edges[identifier].tail)
        )
    )
    if unrelated_reference:
        raise ValueError("reviewed attack edges must be incident to attack nodes")

    if community_by_node is not None and not isinstance(community_by_node, Mapping):
        raise TypeError("community_by_node must be a mapping or None")

    source_edges = graph_edge_identifier_map(benign_graph)
    if eligible_edge_ids is None:
        candidates = tuple(
            identifier
            for identifier, edge in source_edges.items()
            if identifier not in parent_edges
            and attack_nodes.intersection((edge.head, edge.tail))
        )
        if not candidates:
            raise ValueError(
                "benign source has no novel edge incident to a reviewed attack node"
            )
    else:
        candidates = _normalize_identifiers(eligible_edge_ids)
        unknown = sorted(set(candidates) - set(source_edges))
        if unknown:
            raise ValueError(
                "eligible benign edges are absent from the benign graph: "
                + ", ".join(unknown)
            )
        duplicate_parent = sorted(set(candidates).intersection(parent_edges))
        if duplicate_parent:
            raise ValueError("eligible benign edges must be novel to the parent graph")
        unrelated = sorted(
            identifier
            for identifier in candidates
            if not attack_nodes.intersection(
                (source_edges[identifier].head, source_edges[identifier].tail)
            )
        )
        if unrelated:
            raise ValueError(
                "eligible benign edges must be incident to reviewed attack nodes"
            )
    source_nodes = benign_graph.node_map
    for identifier in candidates:
        edge = source_edges[identifier]
        for node_id in (edge.head, edge.tail):
            if node_id in parent_nodes and source_nodes[node_id] != parent_nodes[node_id]:
                raise ValueError(
                    "overlapping benign/provenance node identities have different "
                    "canonical definitions"
                )

    if len(candidates) < len(reference):
        raise ValueError(
            "benign attack-neighborhood pool is smaller than the reviewed "
            "attack-edge population"
        )

    def rank(identifier: str) -> Tuple[str, str]:
        return (
            _sha256_json(
                {
                    "schema_version": _SCHEMA_VERSION,
                    "kind": "benign_camouflage_reference_cohort",
                    "seed": seed,
                    "identifier": identifier,
                }
            ),
            identifier,
        )

    cohort = tuple(
        sorted(sorted(candidates, key=rank)[: len(reference)])
    )
    return tuple(sorted(candidates)), cohort


@dataclass(frozen=True)
class PerturbationManifest:
    """Auditable selection of identifiers for one robustness condition."""

    kind: str
    action: str
    percentage: int
    seed: int
    population_size: int
    selected_ids: Tuple[str, ...]
    population_sha256: str
    count_rounding: str = "decimal round-half-up"

    def __post_init__(self) -> None:
        if self.kind not in _ACTIONS:
            raise ValueError(f"unsupported perturbation kind: {self.kind!r}")
        if self.action != _ACTIONS[self.kind]:
            raise ValueError("manifest action does not match perturbation kind")
        if (
            isinstance(self.percentage, bool)
            or not isinstance(self.percentage, int)
            or self.percentage not in _ALLOWED_PERCENTAGES
        ):
            raise ValueError("paper-aligned perturbation percentage must be 30 or 50")
        _validate_seed(self.seed)
        if (
            isinstance(self.population_size, bool)
            or not isinstance(self.population_size, int)
            or self.population_size <= 0
        ):
            raise ValueError("population_size must be a positive integer")
        selected_ids = tuple(self.selected_ids)
        if len(set(selected_ids)) != len(selected_ids):
            raise ValueError("selected_ids must be unique")
        if any(
            not isinstance(value, str) or not value.strip() for value in selected_ids
        ):
            raise ValueError("selected_ids must contain non-empty strings")
        expected_count = _selected_count(self.population_size, self.percentage)
        if len(selected_ids) != expected_count:
            raise ValueError(
                "selected_ids count does not match population size and percentage"
            )
        if (
            not isinstance(self.population_sha256, str)
            or len(self.population_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in self.population_sha256
            )
        ):
            raise ValueError("population_sha256 must be a lowercase SHA-256 digest")
        if self.count_rounding != "decimal round-half-up":
            raise ValueError("unsupported count-rounding policy")
        object.__setattr__(self, "selected_ids", tuple(sorted(selected_ids)))

    def _unsigned_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "kind": self.kind,
            "action": self.action,
            "percentage": self.percentage,
            "seed": self.seed,
            "population_size": self.population_size,
            "selected_count": len(self.selected_ids),
            "selected_ids": list(self.selected_ids),
            "population_sha256": self.population_sha256,
            "selection_algorithm": "sha256 canonical rank",
            "count_rounding": self.count_rounding,
        }

    @property
    def manifest_sha256(self) -> str:
        return _sha256_json(self._unsigned_dict())

    def to_dict(self) -> Dict[str, Any]:
        payload = self._unsigned_dict()
        payload["manifest_sha256"] = self.manifest_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PerturbationManifest":
        """Load and verify the complete signed selection manifest."""

        expected = {
            "action",
            "count_rounding",
            "kind",
            "manifest_sha256",
            "percentage",
            "population_sha256",
            "population_size",
            "schema_version",
            "selected_count",
            "selected_ids",
            "selection_algorithm",
            "seed",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ValueError("invalid perturbation-manifest schema")
        if payload["schema_version"] != _SCHEMA_VERSION:
            raise ValueError("unsupported perturbation-manifest schema")
        if payload["selection_algorithm"] != "sha256 canonical rank":
            raise ValueError("unsupported perturbation selection algorithm")
        selected = payload["selected_ids"]
        if not isinstance(selected, list):
            raise TypeError("perturbation selected_ids must be an array")
        manifest = cls(
            kind=payload["kind"],
            action=payload["action"],
            percentage=payload["percentage"],
            seed=payload["seed"],
            population_size=payload["population_size"],
            selected_ids=tuple(selected),
            population_sha256=payload["population_sha256"],
            count_rounding=payload["count_rounding"],
        )
        if payload["selected_count"] != len(manifest.selected_ids):
            raise ValueError("perturbation selected_count mismatch")
        if payload["manifest_sha256"] != manifest.manifest_sha256:
            raise ValueError("perturbation manifest_sha256 mismatch")
        return manifest


@dataclass(frozen=True)
class GraphPerturbationResult:
    """A signed graph result and its exact, evidence-preserving edge mapping."""

    manifest: PerturbationManifest
    result_graph: CanonicalGraph
    parent_graph_sha256: str
    selected_edge_id_mapping: Tuple[Tuple[str, CanonicalEdge], ...]
    actual_nodes_added: int
    actual_nodes_removed: int
    actual_edges_added: int
    actual_edges_removed: int
    removed_node_ids: Tuple[str, ...] = ()
    source_graph_sha256: Optional[str] = None
    parent_artifact_sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.manifest, PerturbationManifest):
            raise TypeError("manifest must be a PerturbationManifest")
        if not isinstance(self.result_graph, CanonicalGraph):
            raise TypeError("result_graph must be a CanonicalGraph")
        canonical_graph_dict(self.result_graph)
        _require_sha256(self.parent_graph_sha256, "parent_graph_sha256")
        _require_sha256(self.source_graph_sha256, "source_graph_sha256", optional=True)
        _require_sha256(
            self.parent_artifact_sha256,
            "parent_artifact_sha256",
            optional=True,
        )

        normalized_mapping = []
        for item in self.selected_edge_id_mapping:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError(
                    "selected_edge_id_mapping must contain (identifier, edge) tuples"
                )
            identifier, edge = item
            if not isinstance(identifier, str) or not identifier.strip():
                raise ValueError("selected edge identifiers must be non-empty strings")
            if not isinstance(edge, CanonicalEdge):
                raise TypeError(
                    "selected edge mappings must contain CanonicalEdge values"
                )
            if canonical_edge_identifier(edge) != identifier:
                raise ValueError(
                    "selected edge identifier does not match its canonical triple"
                )
            _edge_dict(edge)
            normalized_mapping.append((identifier, edge))
        normalized_mapping.sort(key=lambda item: item[0])
        identifiers = tuple(identifier for identifier, _ in normalized_mapping)
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("selected edge identifiers must be unique")
        if identifiers != self.manifest.selected_ids:
            raise ValueError(
                "selected edge mapping does not match manifest.selected_ids"
            )
        object.__setattr__(self, "selected_edge_id_mapping", tuple(normalized_mapping))

        removed_nodes = tuple(self.removed_node_ids)
        if any(
            not isinstance(node_id, str) or not node_id.strip()
            for node_id in removed_nodes
        ):
            raise ValueError("removed_node_ids must contain non-empty text")
        if removed_nodes != tuple(sorted(removed_nodes)) or len(removed_nodes) != len(
            set(removed_nodes)
        ):
            raise ValueError("removed_node_ids must be a sorted unique tuple")
        object.__setattr__(self, "removed_node_ids", removed_nodes)

        count_fields = (
            "actual_nodes_added",
            "actual_nodes_removed",
            "actual_edges_added",
            "actual_edges_removed",
        )
        for field_name in count_fields:
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")

        selected_count = len(self.manifest.selected_ids)
        result_edge_ids = set(graph_edge_identifiers(self.result_graph))
        if self.manifest.kind == "benign_camouflage":
            if self.source_graph_sha256 is None:
                raise ValueError("benign camouflage must preserve source_graph_sha256")
            if self.parent_artifact_sha256 is not None:
                raise ValueError("benign camouflage does not use a query artifact")
            if (
                self.actual_edges_added != selected_count
                or self.actual_edges_removed != 0
                or self.actual_nodes_removed != 0
                or removed_nodes
            ):
                raise ValueError("benign camouflage actual counts are inconsistent")
            if any(identifier not in result_edge_ids for identifier in identifiers):
                raise ValueError("a selected benign edge is missing from result_graph")
            result_edge_map = graph_edge_identifier_map(self.result_graph)
            if any(
                result_edge_map[identifier] != edge
                for identifier, edge in normalized_mapping
            ):
                raise ValueError("result_graph changed a selected benign CanonicalEdge")
        else:
            if self.source_graph_sha256 is not None:
                raise ValueError("IOC dilution does not use a benign source graph")
            if (
                self.actual_edges_removed != selected_count
                or self.actual_edges_added != 0
                or self.actual_nodes_added != 0
                or self.actual_nodes_removed != len(removed_nodes)
            ):
                raise ValueError("IOC dilution actual counts are inconsistent")
            if any(identifier in result_edge_ids for identifier in identifiers):
                raise ValueError("a selected IOC edge remains in result_graph")
            result_node_ids = {node.id for node in self.result_graph.nodes}
            incident_node_ids = {
                endpoint
                for edge in self.result_graph.edges
                for endpoint in (edge.head, edge.tail)
            }
            selected_endpoint_ids = {
                endpoint
                for _, edge in normalized_mapping
                for endpoint in (edge.head, edge.tail)
            }
            if result_node_ids != incident_node_ids:
                raise ValueError(
                    "IOC dilution result_graph must prune every isolated node"
                )
            if set(removed_nodes).intersection(result_node_ids) or set(
                removed_nodes
            ) != selected_endpoint_ids - result_node_ids:
                raise ValueError(
                    "removed_node_ids do not exactly identify selected-edge-isolated "
                    "nodes"
                )

    @property
    def result_graph_sha256(self) -> str:
        return canonical_graph_sha256(self.result_graph)

    @property
    def result_sha256(self) -> str:
        """Compatibility alias for the signed result graph digest."""

        return self.result_graph_sha256

    @property
    def edge_id_map(self) -> Mapping[str, CanonicalEdge]:
        return dict(self.selected_edge_id_mapping)

    def _unsigned_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": _GRAPH_SCHEMA_VERSION,
            "manifest": self.manifest.to_dict(),
            "parent_graph_sha256": self.parent_graph_sha256,
            "parent_artifact_sha256": self.parent_artifact_sha256,
            "source_graph_sha256": self.source_graph_sha256,
            "result_graph_sha256": self.result_graph_sha256,
            "actual_nodes_added": self.actual_nodes_added,
            "actual_nodes_removed": self.actual_nodes_removed,
            "actual_edges_added": self.actual_edges_added,
            "actual_edges_removed": self.actual_edges_removed,
            "removed_node_ids": list(self.removed_node_ids),
            "selected_edge_id_mapping": {
                identifier: _edge_dict(edge)
                for identifier, edge in self.selected_edge_id_mapping
            },
            "result_graph": canonical_graph_dict(self.result_graph),
        }

    @property
    def application_sha256(self) -> str:
        return _sha256_json(self._unsigned_dict())

    def to_dict(self) -> Dict[str, Any]:
        payload = self._unsigned_dict()
        payload["application_sha256"] = self.application_sha256
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "GraphPerturbationResult":
        """Load a graph application without trusting any supplied digest."""

        expected = {
            "actual_edges_added",
            "actual_edges_removed",
            "actual_nodes_added",
            "actual_nodes_removed",
            "application_sha256",
            "manifest",
            "parent_artifact_sha256",
            "parent_graph_sha256",
            "result_graph",
            "result_graph_sha256",
            "removed_node_ids",
            "schema_version",
            "selected_edge_id_mapping",
            "source_graph_sha256",
        }
        if not isinstance(payload, Mapping) or set(payload) != expected:
            raise ValueError("invalid graph-perturbation schema")
        if payload["schema_version"] != _GRAPH_SCHEMA_VERSION:
            raise ValueError("unsupported graph-perturbation schema")
        raw_mapping = payload["selected_edge_id_mapping"]
        if not isinstance(raw_mapping, Mapping):
            raise TypeError("selected_edge_id_mapping must be an object")
        if not isinstance(payload["removed_node_ids"], list) or any(
            not isinstance(node_id, str) for node_id in payload["removed_node_ids"]
        ):
            raise TypeError("removed_node_ids must be an array of strings")

        def edge_from_dict(value: object) -> CanonicalEdge:
            if not isinstance(value, Mapping) or set(value) != {
                "count",
                "first_timestamp",
                "head",
                "last_timestamp",
                "relation",
                "tail",
            }:
                raise ValueError("selected edge mapping has an invalid edge schema")
            return CanonicalEdge(
                head=value["head"],
                relation=value["relation"],
                tail=value["tail"],
                count=value["count"],
                first_timestamp=value["first_timestamp"],
                last_timestamp=value["last_timestamp"],
            )

        from .query import canonical_graph_from_dict

        result = cls(
            manifest=PerturbationManifest.from_dict(payload["manifest"]),
            result_graph=canonical_graph_from_dict(payload["result_graph"]),
            parent_graph_sha256=payload["parent_graph_sha256"],
            source_graph_sha256=payload["source_graph_sha256"],
            parent_artifact_sha256=payload["parent_artifact_sha256"],
            selected_edge_id_mapping=tuple(
                (identifier, edge_from_dict(edge))
                for identifier, edge in raw_mapping.items()
            ),
            actual_nodes_added=payload["actual_nodes_added"],
            actual_nodes_removed=payload["actual_nodes_removed"],
            actual_edges_added=payload["actual_edges_added"],
            actual_edges_removed=payload["actual_edges_removed"],
            removed_node_ids=tuple(payload["removed_node_ids"]),
        )
        if payload["result_graph_sha256"] != result.result_graph_sha256:
            raise ValueError("graph perturbation result_graph_sha256 mismatch")
        if payload["application_sha256"] != result.application_sha256:
            raise ValueError("graph perturbation application_sha256 mismatch")
        return result


def build_manifest(
    kind: str,
    identifiers: Iterable[str],
    *,
    percentage: int,
    seed: int,
) -> PerturbationManifest:
    """Build one deterministic, order-independent perturbation manifest."""

    if kind not in _ACTIONS:
        raise ValueError(f"unsupported perturbation kind: {kind!r}")
    if (
        isinstance(percentage, bool)
        or not isinstance(percentage, int)
        or percentage not in _ALLOWED_PERCENTAGES
    ):
        raise ValueError("paper-aligned perturbation percentage must be 30 or 50")
    _validate_seed(seed)
    population = _normalize_identifiers(identifiers)
    count = _selected_count(len(population), percentage)

    def rank(identifier: str) -> Tuple[str, str]:
        score = _sha256_json(
            {
                "schema_version": _SCHEMA_VERSION,
                "kind": kind,
                "seed": seed,
                "identifier": identifier,
            }
        )
        return score, identifier

    selected = tuple(sorted(sorted(population, key=rank)[:count]))
    return PerturbationManifest(
        kind=kind,
        action=_ACTIONS[kind],
        percentage=percentage,
        seed=seed,
        population_size=len(population),
        selected_ids=selected,
        population_sha256=_sha256_json(list(population)),
    )


def benign_camouflage_manifest(
    eligible_benign_ids: Iterable[str], *, percentage: int, seed: int
) -> PerturbationManifest:
    """Select the benign events injected as camouflage."""

    return build_manifest(
        "benign_camouflage",
        eligible_benign_ids,
        percentage=percentage,
        seed=seed,
    )


def ioc_dilution_manifest(
    eligible_ioc_ids: Iterable[str], *, percentage: int, seed: int
) -> PerturbationManifest:
    """Select the IOC observations masked by dilution."""

    population = tuple(eligible_ioc_ids)
    population_size = len(_normalize_identifiers(population))
    count_30 = _selected_count(population_size, 30)
    count_50 = _selected_count(population_size, 50)
    if count_30 == 0 or count_30 >= count_50:
        raise ValueError(
            "IOC population is too small for non-empty nested 30%/50% conditions"
        )
    return build_manifest(
        "ioc_dilution", population, percentage=percentage, seed=seed
    )


def standard_benign_camouflage_manifests(
    eligible_benign_ids: Iterable[str], *, seed: int
) -> Tuple[PerturbationManifest, PerturbationManifest]:
    """Return the paired 30% and 50% benign-camouflage conditions."""

    population = tuple(eligible_benign_ids)
    return (
        benign_camouflage_manifest(population, percentage=30, seed=seed),
        benign_camouflage_manifest(population, percentage=50, seed=seed),
    )


def standard_ioc_dilution_manifests(
    eligible_ioc_ids: Iterable[str], *, seed: int
) -> Tuple[PerturbationManifest, PerturbationManifest]:
    """Return the paired 30% and 50% IOC-dilution conditions."""

    population = tuple(eligible_ioc_ids)
    manifests = (
        ioc_dilution_manifest(population, percentage=30, seed=seed),
        ioc_dilution_manifest(population, percentage=50, seed=seed),
    )
    if not set(manifests[0].selected_ids) < set(manifests[1].selected_ids):
        raise ValueError(
            "IOC 30% selection must be a strict proper subset of the 50% selection"
        )
    return manifests


def verify_manifest(manifest: PerturbationManifest, identifiers: Iterable[str]) -> bool:
    """Regenerate a manifest and verify population, selection, and signature."""

    regenerated = build_manifest(
        manifest.kind,
        identifiers,
        percentage=manifest.percentage,
        seed=manifest.seed,
    )
    return regenerated.to_dict() == manifest.to_dict()


def _manifest_edge_population(
    graph: CanonicalGraph,
    eligible_edge_ids: Optional[Iterable[str]],
) -> Tuple[Dict[str, CanonicalEdge], Tuple[str, ...]]:
    edge_map = graph_edge_identifier_map(graph)
    population = _normalize_identifiers(
        edge_map if eligible_edge_ids is None else eligible_edge_ids
    )
    unknown = sorted(set(population) - set(edge_map))
    if unknown:
        raise ValueError(
            "eligible edge identifiers are not present in the supplied graph: "
            + ", ".join(unknown)
        )
    return edge_map, population


def _require_application_manifest(
    manifest: PerturbationManifest,
    kind: str,
    population: Iterable[str],
) -> None:
    if not isinstance(manifest, PerturbationManifest):
        raise TypeError("manifest must be a PerturbationManifest")
    if manifest.kind != kind:
        raise ValueError(f"{kind} requires a matching selection manifest")
    if not verify_manifest(manifest, population):
        raise ValueError("manifest does not verify against the graph edge population")


def apply_benign_camouflage(
    provenance_graph: CanonicalGraph,
    benign_graph: CanonicalGraph,
    manifest: PerturbationManifest,
    *,
    eligible_edge_ids: Optional[Iterable[str]] = None,
    attack_node_ids: Optional[Iterable[str]] = None,
    reference_attack_edge_ids: Optional[Iterable[str]] = None,
) -> GraphPerturbationResult:
    """Merge selected *real* benign edges into a provenance graph.

    When ``attack_node_ids`` and ``reference_attack_edge_ids`` are supplied,
    this is the strict paper path: the manifest population must be the
    deterministic reference-sized cohort returned by
    :func:`derive_attack_neighborhood_camouflage_pool`.  Overlapping nodes are
    then required (and permitted) only when their full canonical definitions
    agree, so copied observed benign edges can actually alter attack
    neighborhoods.  Without those two arguments the legacy generic graph API
    retains its disjoint-source contract.
    """

    if not isinstance(provenance_graph, CanonicalGraph):
        raise TypeError("provenance_graph must be a CanonicalGraph")
    if not isinstance(benign_graph, CanonicalGraph):
        raise TypeError("benign_graph must be a CanonicalGraph")
    canonical_graph_dict(provenance_graph)
    canonical_graph_dict(benign_graph)

    strict_neighborhood = attack_node_ids is not None or reference_attack_edge_ids is not None
    if (attack_node_ids is None) != (reference_attack_edge_ids is None):
        raise ValueError(
            "attack_node_ids and reference_attack_edge_ids must be supplied together"
        )
    provenance_node_map = provenance_graph.node_map
    benign_node_map = benign_graph.node_map
    node_overlap = sorted(set(provenance_node_map).intersection(benign_node_map))
    if not strict_neighborhood and node_overlap:
        raise ValueError(
            "benign graph entity IDs must be disjoint from provenance graph: "
            + ", ".join(node_overlap)
        )
    if strict_neighborhood:
        assert attack_node_ids is not None
        assert reference_attack_edge_ids is not None
        attack_nodes = tuple(attack_node_ids)
        reference_edges = tuple(reference_attack_edge_ids)
        _, expected_population = derive_attack_neighborhood_camouflage_pool(
            provenance_graph,
            benign_graph,
            attack_node_ids=attack_nodes,
            reference_attack_edge_ids=reference_edges,
            seed=manifest.seed,
            eligible_edge_ids=eligible_edge_ids,
        )
        if manifest.population_size != len(reference_edges):
            raise ValueError(
                "camouflage manifest population must equal the attack-edge population"
            )
        eligible_edge_ids = expected_population
    provenance_edge_ids = set(graph_edge_identifiers(provenance_graph))
    benign_edge_ids = set(graph_edge_identifiers(benign_graph))
    if not strict_neighborhood and provenance_edge_ids & benign_edge_ids:
        raise ValueError("benign graph relation triples must be disjoint")

    benign_edge_map, population = _manifest_edge_population(
        benign_graph, eligible_edge_ids
    )
    _require_application_manifest(manifest, "benign_camouflage", population)
    selected_mapping = tuple(
        (identifier, benign_edge_map[identifier])
        for identifier in manifest.selected_ids
    )
    selected_node_ids = {
        endpoint for _, edge in selected_mapping for endpoint in (edge.head, edge.tail)
    }
    selected_nodes = tuple(
        benign_node_map[node_id]
        for node_id in selected_node_ids
        if node_id not in provenance_node_map
    )
    selected_edges = tuple(edge for _, edge in selected_mapping)
    result_graph = CanonicalGraph(
        nodes=tuple(
            sorted(
                provenance_graph.nodes + selected_nodes,
                key=lambda node: node.id,
            )
        ),
        edges=tuple(
            sorted(
                provenance_graph.edges + selected_edges,
                key=lambda edge: (edge.head, edge.relation, edge.tail),
            )
        ),
    )
    return GraphPerturbationResult(
        manifest=manifest,
        result_graph=result_graph,
        parent_graph_sha256=canonical_graph_sha256(provenance_graph),
        source_graph_sha256=canonical_graph_sha256(benign_graph),
        parent_artifact_sha256=None,
        selected_edge_id_mapping=selected_mapping,
        actual_nodes_added=len(selected_nodes),
        actual_nodes_removed=0,
        actual_edges_added=len(selected_edges),
        actual_edges_removed=0,
    )


def apply_ioc_dilution(
    query_source: Union[QueryGraphArtifact, CanonicalGraph],
    manifest: PerturbationManifest,
    *,
    eligible_edge_ids: Optional[Iterable[str]] = None,
) -> GraphPerturbationResult:
    """Remove the manifest-selected existing edges from a query graph.

    A ``QueryGraphArtifact`` remains immutable: its graph and three expert
    attestations are treated as the parent evidence.  The returned result is a
    new graph-level artifact linked by both parent graph and parent artifact
    hashes.  After masking, nodes with no remaining incident evidence are
    pruned and their exact identifiers are signed in the result.
    """

    if isinstance(query_source, QueryGraphArtifact):
        parent_graph = query_source.graph
        parent_artifact_sha256 = query_source.artifact_sha256
    elif isinstance(query_source, CanonicalGraph):
        parent_graph = query_source
        parent_artifact_sha256 = None
    else:
        raise TypeError("query_source must be a QueryGraphArtifact or CanonicalGraph")
    canonical_graph_dict(parent_graph)
    parent_incident_node_ids = {
        endpoint
        for edge in parent_graph.edges
        for endpoint in (edge.head, edge.tail)
    }
    if parent_incident_node_ids != {node.id for node in parent_graph.nodes}:
        raise ValueError(
            "IOC dilution parent query must not contain pre-existing isolated nodes"
        )
    edge_map, population = _manifest_edge_population(parent_graph, eligible_edge_ids)
    _require_application_manifest(manifest, "ioc_dilution", population)
    selected_mapping = tuple(
        (identifier, edge_map[identifier]) for identifier in manifest.selected_ids
    )
    selected_ids = set(manifest.selected_ids)
    remaining_edges = tuple(
        sorted(
            (
                edge
                for identifier, edge in edge_map.items()
                if identifier not in selected_ids
            ),
            key=lambda edge: (edge.head, edge.relation, edge.tail),
        )
    )
    remaining_node_ids = {
        endpoint
        for edge in remaining_edges
        for endpoint in (edge.head, edge.tail)
    }
    removed_node_ids = tuple(
        sorted(
            node.id
            for node in parent_graph.nodes
            if node.id not in remaining_node_ids
        )
    )
    result_graph = CanonicalGraph(
        nodes=tuple(
            sorted(
                (
                    node
                    for node in parent_graph.nodes
                    if node.id in remaining_node_ids
                ),
                key=lambda node: node.id,
            )
        ),
        edges=remaining_edges,
    )
    return GraphPerturbationResult(
        manifest=manifest,
        result_graph=result_graph,
        parent_graph_sha256=canonical_graph_sha256(parent_graph),
        source_graph_sha256=None,
        parent_artifact_sha256=parent_artifact_sha256,
        selected_edge_id_mapping=selected_mapping,
        actual_nodes_added=0,
        actual_nodes_removed=len(removed_node_ids),
        actual_edges_added=0,
        actual_edges_removed=len(selected_mapping),
        removed_node_ids=removed_node_ids,
    )


def verify_graph_perturbation(
    result: GraphPerturbationResult,
    parent: Union[QueryGraphArtifact, CanonicalGraph],
    *,
    benign_graph: Optional[CanonicalGraph] = None,
    eligible_edge_ids: Optional[Iterable[str]] = None,
    attack_node_ids: Optional[Iterable[str]] = None,
    reference_attack_edge_ids: Optional[Iterable[str]] = None,
) -> bool:
    """Reapply a graph perturbation and compare its complete signed payload."""

    if not isinstance(result, GraphPerturbationResult):
        return False
    try:
        if result.manifest.kind == "benign_camouflage":
            if not isinstance(parent, CanonicalGraph) or benign_graph is None:
                return False
            regenerated = apply_benign_camouflage(
                parent,
                benign_graph,
                result.manifest,
                eligible_edge_ids=eligible_edge_ids,
                attack_node_ids=attack_node_ids,
                reference_attack_edge_ids=reference_attack_edge_ids,
            )
        else:
            if benign_graph is not None:
                return False
            regenerated = apply_ioc_dilution(
                parent,
                result.manifest,
                eligible_edge_ids=eligible_edge_ids,
            )
    except (TypeError, ValueError):
        return False
    return regenerated.to_dict() == result.to_dict()


def write_manifest(manifest: PerturbationManifest, path: Union[str, Path]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            manifest.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return destination
