"""Grounded, bounded attack-chain reasoning over observed provenance edges.

The reasoning layer deliberately knows nothing about a particular LLM SDK.  A
backend may rank observed candidates and assess report coverage, but it can
only refer to candidates by their stable edge IDs.  Every returned path is
therefore reconstructible from the input provenance evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

from .config import ReasoningConfig


def _require_text(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_finite(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    if not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be a finite number")


@dataclass(frozen=True)
class ObservedTriple:
    """One immutable, directed provenance event.

    ``edge_id`` identifies the concrete event, so parallel edges between the
    same entities remain distinct.  ``source`` and ``target`` always retain
    their observed direction even if search discovers the edge backwards.
    """

    edge_id: str
    source: str
    relation: str
    target: str
    timestamp: Optional[float] = None
    relation_importance_score: float = 0.0
    source_entity_importance_score: float = 0.0
    target_entity_importance_score: float = 0.0

    def __post_init__(self) -> None:
        _require_text(self.edge_id, "edge_id")
        _require_text(self.source, "source")
        _require_text(self.relation, "relation")
        _require_text(self.target, "target")
        if self.timestamp is not None:
            _require_finite(self.timestamp, "timestamp")
        _require_finite(
            self.relation_importance_score, "relation_importance_score"
        )
        _require_finite(
            self.source_entity_importance_score,
            "source_entity_importance_score",
        )
        _require_finite(
            self.target_entity_importance_score,
            "target_entity_importance_score",
        )

    @property
    def score(self) -> float:
        """Compatibility alias used by deterministic ranking code."""

        return self.relation_importance_score


@dataclass(frozen=True)
class AnchorEntity:
    """An evidence-graph entity proposed as a reasoning start point."""

    entity_id: str
    score: float = 0.0

    def __post_init__(self) -> None:
        _require_text(self.entity_id, "entity_id")
        _require_finite(self.score, "score")


@dataclass(frozen=True)
class TraversalCandidate:
    """An observed triple viewed from the current search endpoint."""

    triple: ObservedTriple
    traverse_from: str
    traverse_to: str
    direction: str

    def __post_init__(self) -> None:
        _require_text(self.traverse_from, "traverse_from")
        _require_text(self.traverse_to, "traverse_to")
        if self.direction not in ("forward", "backward"):
            raise ValueError("direction must be 'forward' or 'backward'")
        if self.direction == "forward":
            endpoints = (self.triple.source, self.triple.target)
        else:
            endpoints = (self.triple.target, self.triple.source)
        if endpoints != (self.traverse_from, self.traverse_to):
            raise ValueError("traversal endpoints do not match the observed triple")

    @property
    def edge_id(self) -> str:
        return self.triple.edge_id


@dataclass(frozen=True)
class PathStep:
    """A traversal step that refers to exactly one observed edge ID."""

    edge_id: str
    traverse_from: str
    traverse_to: str

    def __post_init__(self) -> None:
        _require_text(self.edge_id, "edge_id")
        _require_text(self.traverse_from, "traverse_from")
        _require_text(self.traverse_to, "traverse_to")


@dataclass(frozen=True)
class ReasoningPath:
    """An immutable path through observed evidence."""

    anchor_id: str
    anchor_score: float = 0.0
    steps: Tuple[PathStep, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.anchor_id, "anchor_id")
        _require_finite(self.anchor_score, "anchor_score")
        object.__setattr__(self, "steps", tuple(self.steps))
        previous = self.anchor_id
        for step in self.steps:
            if not isinstance(step, PathStep):
                raise ValueError("steps must contain PathStep values")
            if step.traverse_from != previous:
                raise ValueError("path steps must form a continuous traversal")
            previous = step.traverse_to

    @property
    def current_entity(self) -> str:
        return self.steps[-1].traverse_to if self.steps else self.anchor_id

    @property
    def depth(self) -> int:
        return len(self.steps)

    @property
    def edge_ids(self) -> Tuple[str, ...]:
        return tuple(step.edge_id for step in self.steps)

    @property
    def entity_ids(self) -> Tuple[str, ...]:
        return (self.anchor_id,) + tuple(step.traverse_to for step in self.steps)

    def extend(self, candidate: TraversalCandidate) -> "ReasoningPath":
        if candidate.traverse_from != self.current_entity:
            raise ValueError("candidate does not start at the path endpoint")
        return ReasoningPath(
            anchor_id=self.anchor_id,
            anchor_score=self.anchor_score,
            steps=self.steps
            + (
                PathStep(
                    edge_id=candidate.edge_id,
                    traverse_from=candidate.traverse_from,
                    traverse_to=candidate.traverse_to,
                ),
            ),
        )


@dataclass(frozen=True)
class PathExtensionCandidate:
    """One grounded way to extend a particular retained path by one triple."""

    parent_path: ReasoningPath
    traversal: TraversalCandidate

    def __post_init__(self) -> None:
        if not isinstance(self.parent_path, ReasoningPath):
            raise ValueError("parent_path must be a ReasoningPath")
        if not isinstance(self.traversal, TraversalCandidate):
            raise ValueError("traversal must be a TraversalCandidate")
        if self.traversal.traverse_from != self.parent_path.current_entity:
            raise ValueError("path extension must start at the parent path endpoint")
        if self.traversal.edge_id in self.parent_path.edge_ids:
            raise ValueError("path extension cannot reuse an observed event")
        if self.traversal.traverse_to in self.parent_path.entity_ids:
            raise ValueError("path extension cannot revisit a path-local entity")

    @property
    def edge_id(self) -> str:
        return self.traversal.edge_id

    def extend(self) -> ReasoningPath:
        return self.parent_path.extend(self.traversal)


@dataclass(frozen=True)
class CoverageDecision:
    """Structured backend judgement about report-step coverage."""

    covered: bool
    covered_steps: Tuple[str, ...] = ()
    missing_steps: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.covered, bool):
            raise ValueError("covered must be a boolean")
        covered_steps = tuple(self.covered_steps)
        missing_steps = tuple(self.missing_steps)
        if not all(isinstance(item, str) for item in covered_steps + missing_steps):
            raise ValueError("coverage steps must be strings")
        if len(set(covered_steps)) != len(covered_steps):
            raise ValueError("covered_steps must be unique")
        if len(set(missing_steps)) != len(missing_steps):
            raise ValueError("missing_steps must be unique")
        if set(covered_steps).intersection(missing_steps):
            raise ValueError("covered and missing steps must be disjoint")
        if self.covered and missing_steps:
            raise ValueError("a covered decision cannot contain missing steps")
        object.__setattr__(self, "covered_steps", covered_steps)
        object.__setattr__(self, "missing_steps", missing_steps)


class ReasoningBackend(Protocol):
    """The only capabilities a reasoning backend may exercise."""

    def select_candidates(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        candidates: Sequence[PathExtensionCandidate],
        limit: int,
    ) -> Sequence[str]:
        """Return at most ``limit`` unique observed edge IDs globally."""

    def assess_coverage(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
        observed: Mapping[str, ObservedTriple],
    ) -> CoverageDecision:
        """Return a structured report-coverage decision."""


@dataclass(frozen=True)
class ReasoningResult:
    paths: Tuple[ReasoningPath, ...]
    coverage: CoverageDecision
    termination: str
    rounds: int
    backend_rejections: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "paths", tuple(self.paths))
        object.__setattr__(self, "backend_rejections", tuple(self.backend_rejections))
        if self.termination not in ("covered", "exhausted", "depth_limit"):
            raise ValueError("invalid termination reason")
        if self.rounds < 0:
            raise ValueError("rounds cannot be negative")


class GroundedReasoner:
    """Bounded global-edge beam search over paths of observed edge IDs."""

    def __init__(
        self,
        triples: Iterable[ObservedTriple],
        backend: Optional[ReasoningBackend] = None,
        config: Optional[ReasoningConfig] = None,
    ) -> None:
        self.config = config or ReasoningConfig()
        if backend is None:
            # Local import avoids a module cycle while keeping the safe,
            # deterministic implementation as the no-network default.
            from .backends import DeterministicScoreBackend

            backend = DeterministicScoreBackend()
        self.backend = backend

        observed: Dict[str, ObservedTriple] = {}
        adjacency: Dict[str, List[str]] = {}
        for triple in triples:
            if not isinstance(triple, ObservedTriple):
                raise ValueError("triples must contain ObservedTriple values")
            if triple.edge_id in observed:
                raise ValueError(f"duplicate observed edge ID: {triple.edge_id}")
            observed[triple.edge_id] = triple
            adjacency.setdefault(triple.source, []).append(triple.edge_id)
            if triple.target != triple.source:
                adjacency.setdefault(triple.target, []).append(triple.edge_id)

        if not observed:
            raise ValueError("at least one observed triple is required")
        self._observed = observed
        self._adjacency = {
            entity_id: tuple(sorted(edge_ids, key=self._edge_sort_key))
            for entity_id, edge_ids in adjacency.items()
        }

    @property
    def observed(self) -> Mapping[str, ObservedTriple]:
        return MappingProxyType(self._observed)

    def _edge_sort_key(self, edge_id: str) -> Tuple[float, int, float, str]:
        triple = self._observed[edge_id]
        timestamp_missing = 1 if triple.timestamp is None else 0
        timestamp = 0.0 if triple.timestamp is None else float(triple.timestamp)
        return (-float(triple.score), timestamp_missing, timestamp, triple.edge_id)

    def _validate_grounded_path(self, path: ReasoningPath) -> None:
        previous = path.anchor_id
        used_edges = set()
        for step in path.steps:
            if step.edge_id in used_edges:
                raise ValueError("a grounded path cannot reuse an observed event")
            used_edges.add(step.edge_id)
            triple = self._observed.get(step.edge_id)
            if triple is None:
                raise ValueError(f"path refers to unknown edge ID: {step.edge_id}")
            if step.traverse_from != previous:
                raise ValueError("path is not continuous")
            endpoints = {triple.source, triple.target}
            if {step.traverse_from, step.traverse_to} != endpoints:
                raise ValueError("path traversal does not match its observed edge")
            previous = step.traverse_to

    def discover_candidates(self, path: ReasoningPath) -> Tuple[TraversalCandidate, ...]:
        """Discover incident events in both directions without rewriting them."""

        self._validate_grounded_path(path)
        current = path.current_entity
        used_edges = set(path.edge_ids)
        visited_entities = set(path.entity_ids)
        last_timestamp: Optional[float] = None
        for edge_id in path.edge_ids:
            timestamp = self._observed[edge_id].timestamp
            if timestamp is not None:
                last_timestamp = float(timestamp)
        candidates: List[TraversalCandidate] = []

        for edge_id in self._adjacency.get(current, ()):
            if edge_id in used_edges:
                continue
            triple = self._observed[edge_id]
            if triple.source == current:
                traverse_to = triple.target
                direction = "forward"
            elif triple.target == current:
                traverse_to = triple.source
                direction = "backward"
            else:  # pragma: no cover - protected by the adjacency construction
                continue

            # Missing timestamps remain eligible and are ordered stably by
            # ``_edge_sort_key``.  Once time is known, however, a path cannot
            # append an observed event that predates its latest timestamped
            # event.
            if (
                last_timestamp is not None
                and triple.timestamp is not None
                and float(triple.timestamp) < last_timestamp
            ):
                continue

            # Cycle control is path-local.  Two different paths may still reach
            # the same entity, preserving alternate and converging evidence.
            if traverse_to in visited_entities:
                continue
            candidates.append(
                TraversalCandidate(
                    triple=triple,
                    traverse_from=current,
                    traverse_to=traverse_to,
                    direction=direction,
                )
            )

        candidates.sort(
            key=lambda candidate: (
                self._edge_sort_key(candidate.edge_id),
                candidate.traverse_to,
                candidate.direction,
            )
        )
        return tuple(candidates)

    def discover_path_extensions(
        self, paths: Sequence[ReasoningPath]
    ) -> Tuple[PathExtensionCandidate, ...]:
        """Collect the grounded one-hop extension pool for the whole beam.

        One observed edge may occur under multiple parent paths.  It remains a
        single global selection unit, while every valid grounded extension is
        retained for construction of the next path beam.
        """

        if not all(isinstance(path, ReasoningPath) for path in paths):
            raise ValueError("paths must contain ReasoningPath values")
        extensions = [
            PathExtensionCandidate(path, candidate)
            for path in paths
            for candidate in self.discover_candidates(path)
        ]
        extensions.sort(
            key=lambda extension: (
                self._edge_sort_key(extension.edge_id),
                self._path_rank_key(extension.parent_path),
                extension.traversal.traverse_to,
                extension.traversal.direction,
            )
        )
        return tuple(extensions)

    def _validate_selection(
        self,
        selected: object,
        candidates: Sequence[PathExtensionCandidate],
    ) -> Tuple[Tuple[str, ...], Optional[str]]:
        if isinstance(selected, (str, bytes)):
            return (), "backend selection must be a sequence of edge IDs"
        try:
            edge_ids = tuple(selected)  # type: ignore[arg-type]
        except TypeError:
            return (), "backend selection is not iterable"

        if not all(isinstance(edge_id, str) for edge_id in edge_ids):
            return (), "backend selection contains a non-string edge ID"
        if len(edge_ids) > self.config.top_k:
            return (), f"backend selected more than K={self.config.top_k} edges"
        if len(set(edge_ids)) != len(edge_ids):
            return (), "backend selection contains duplicate edge IDs"

        candidate_ids = {candidate.edge_id for candidate in candidates}
        unknown = tuple(edge_id for edge_id in edge_ids if edge_id not in candidate_ids)
        if unknown:
            return (), "backend selected unknown/non-candidate edge IDs: " + ", ".join(unknown)
        return edge_ids, None

    def _safe_coverage(
        self,
        report: str,
        paths: Sequence[ReasoningPath],
    ) -> Tuple[CoverageDecision, Optional[str]]:
        try:
            decision = self.backend.assess_coverage(report, paths, self.observed)
        except Exception as exc:  # backend failure must not produce a positive result
            return CoverageDecision(False), f"coverage backend failed: {exc}"
        if not isinstance(decision, CoverageDecision):
            return CoverageDecision(False), "coverage backend returned an invalid type"
        if decision.covered and not any(path.steps for path in paths):
            return (
                CoverageDecision(False),
                "coverage backend claimed coverage without any observed path evidence",
            )
        return decision, None

    def _path_rank_key(
        self, path: ReasoningPath
    ) -> Tuple[float, str, Tuple[Tuple[str, str, str], ...]]:
        score = path.anchor_score + sum(self._observed[edge_id].score for edge_id in path.edge_ids)
        signature = tuple(
            (step.edge_id, step.traverse_from, step.traverse_to) for step in path.steps
        )
        return (-float(score), path.anchor_id, signature)

    def _retain_top_paths(self, paths: Iterable[ReasoningPath]) -> Tuple[ReasoningPath, ...]:
        unique: Dict[Tuple[str, Tuple[PathStep, ...]], ReasoningPath] = {}
        for path in paths:
            unique[(path.anchor_id, path.steps)] = path
        return tuple(sorted(unique.values(), key=self._path_rank_key)[: self.config.top_k])

    def reason(self, report: str, anchors: Sequence[AnchorEntity]) -> ReasoningResult:
        """Reconstruct grounded candidate chains under the paper's K/D budget."""

        _require_text(report, "report")
        if not anchors:
            raise ValueError("at least one anchor is required")
        if not all(isinstance(anchor, AnchorEntity) for anchor in anchors):
            raise ValueError("anchors must contain AnchorEntity values")

        by_entity: Dict[str, AnchorEntity] = {}
        for anchor in anchors:
            if anchor.entity_id not in self._adjacency:
                raise ValueError(f"anchor is not present in observed evidence: {anchor.entity_id}")
            previous = by_entity.get(anchor.entity_id)
            if previous is None or anchor.score > previous.score:
                by_entity[anchor.entity_id] = anchor
        selected_anchors = sorted(
            by_entity.values(), key=lambda anchor: (-anchor.score, anchor.entity_id)
        )[: self.config.top_k]
        paths = tuple(
            ReasoningPath(anchor.entity_id, anchor.score) for anchor in selected_anchors
        )

        rejections: List[str] = []
        coverage, rejection = self._safe_coverage(report, paths)
        if rejection:
            rejections.append(rejection)
        if coverage.covered:
            return ReasoningResult(paths, coverage, "covered", 0, tuple(rejections))

        for round_number in range(1, self.config.max_depth + 1):
            grew = False
            selection_contract_failed = False

            candidates = self.discover_path_extensions(paths)
            raw_selection: object = ()
            if candidates:
                try:
                    raw_selection = self.backend.select_candidates(
                        report, paths, candidates, self.config.top_k
                    )
                except Exception as exc:
                    rejections.append(
                        f"global selection backend failed in round {round_number}: {exc}"
                    )
                    selection_contract_failed = True
            selected_ids: Tuple[str, ...] = ()
            if not selection_contract_failed:
                selected_ids, rejection = self._validate_selection(
                    raw_selection, candidates
                )
                if rejection:
                    rejections.append(
                        f"global selection rejected in round {round_number}: {rejection}"
                    )
                    selection_contract_failed = True

            selected_set = set(selected_ids)
            extensions_by_path: Dict[ReasoningPath, List[PathExtensionCandidate]] = {}
            for candidate in candidates:
                if candidate.edge_id in selected_set:
                    extensions_by_path.setdefault(candidate.parent_path, []).append(candidate)

            next_paths: List[ReasoningPath] = []
            for path in paths:
                selected_extensions = extensions_by_path.get(path, ())
                if selected_extensions:
                    next_paths.extend(candidate.extend() for candidate in selected_extensions)
                    grew = True
                else:
                    next_paths.append(path)

            paths = self._retain_top_paths(next_paths)
            coverage, rejection = self._safe_coverage(report, paths)
            if rejection:
                rejections.append(rejection)
            if coverage.covered and selection_contract_failed:
                coverage = CoverageDecision(False)
                rejections.append(
                    "positive coverage ignored after a selection contract failure"
                )
            if coverage.covered:
                return ReasoningResult(
                    paths, coverage, "covered", round_number, tuple(rejections)
                )
            if not grew:
                return ReasoningResult(
                    paths, coverage, "exhausted", round_number, tuple(rejections)
                )

        return ReasoningResult(
            paths,
            coverage,
            "depth_limit",
            self.config.max_depth,
            tuple(rejections),
        )
