"""Disk-backed audit-event ingestion and grounded reasoning.

The scalability experiments operate on release slices that are much larger
than RAM.  This module keeps concrete event identity in SQLite while exposing
the complete, aggregated canonical graph to the existing graph partition and
matcher.  Event rows are fetched only for a selected community or for the
bounded reasoning frontier.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
from types import MappingProxyType
from typing import Dict, Iterable, Iterator, Mapping, Optional, Sequence, Tuple
import weakref

from .config import ReasoningConfig
from .graph import (
    CanonicalEdge,
    CanonicalGraph,
    CanonicalNode,
    CanonicalTriple,
    EntityType,
    GraphBuildConfig,
    _timestamp_key,
    build_canonical_graph,
)
from .reasoning import (
    AnchorEntity,
    CoverageDecision,
    ObservedTriple,
    PathExtensionCandidate,
    ReasoningBackend,
    ReasoningPath,
    ReasoningResult,
    TraversalCandidate,
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _parse_event_line(line: str, line_number: int):
    try:
        payload = json.loads(
            line,
            object_pairs_hook=_unique_object,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant {value}")
            ),
        )
        if not isinstance(payload, dict):
            raise ValueError("event row must be a JSON object")
        # Lazy import prevents a pipeline -> external_events -> pipeline cycle.
        from .pipeline import IdentifiedAuditEvent

        return IdentifiedAuditEvent(**payload)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid event at line {line_number}: {exc}") from exc


class StrictJsonlEventSource:
    """Re-iterable, line-oriented event source with disk-backed ID checks."""

    def __init__(self, path: Path) -> None:
        source = Path(path)
        if source.is_symlink() or not source.is_file():
            raise ValueError("audit-event JSONL must be a regular file")
        self.path = source

    def _iter(self, *, check_duplicates: bool) -> Iterator[object]:
        directory: Optional[str] = None
        connection: Optional[sqlite3.Connection] = None
        if check_duplicates:
            directory = tempfile.mkdtemp(prefix="attackweaver-event-ids-")
            connection = sqlite3.connect(str(Path(directory) / "ids.sqlite3"))
            connection.execute(
                "CREATE TABLE ids(event_id TEXT PRIMARY KEY) WITHOUT ROWID"
            )
        count = 0
        try:
            with self.path.open("r", encoding="utf-8", newline="") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    event = _parse_event_line(line, line_number)
                    if connection is not None:
                        try:
                            connection.execute(
                                "INSERT INTO ids(event_id) VALUES (?)",
                                (event.event_id,),
                            )
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(
                                "duplicate event_id at line "
                                f"{line_number}: {event.event_id}"
                            ) from exc
                    count += 1
                    yield event
            if count == 0:
                raise ValueError("audit-event JSONL must contain at least one event")
        finally:
            if connection is not None:
                connection.close()
            if directory is not None:
                shutil.rmtree(directory, ignore_errors=True)

    def __iter__(self) -> Iterator[object]:
        return self._iter(check_duplicates=True)

    def iter_for_external_store(self) -> Iterator[object]:
        """Yield rows without a second ID index; the store PK checks IDs."""

        return self._iter(check_duplicates=False)


def ordered_event_id_sha256(event_ids: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for event_id in event_ids:
        digest.update(
            json.dumps(event_id, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
        )
        digest.update(b"\n")
    return digest.hexdigest()


def ordered_relation_score_sha256(
    rows: Iterable[Tuple[str, float]],
) -> str:
    digest = hashlib.sha256()
    for event_id, score in rows:
        digest.update(
            json.dumps(
                [event_id, float(score)],
                allow_nan=False,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _reasoning_timestamp(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("boolean is not a valid event timestamp")
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        text = str(value).strip()
        if not text:
            raise ValueError("event timestamp must not be blank")
        try:
            result = float(text)
        except ValueError:
            iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
            try:
                parsed = datetime.fromisoformat(iso)
            except ValueError as exc:
                raise ValueError(
                    "grounded reasoning requires a numeric or ISO-8601 timestamp"
                ) from exc
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            result = parsed.astimezone(timezone.utc).timestamp()
    if not math.isfinite(result):
        raise ValueError("event timestamp must be finite")
    return result


class _TimestampExtreme:
    def __init__(self, maximum: bool) -> None:
        self.maximum = maximum
        self.value = None
        self.key = None

    def step(self, encoded: Optional[str]) -> None:
        if encoded is None:
            return
        value = json.loads(encoded)
        key = _timestamp_key(value)
        if self.key is None or (key > self.key if self.maximum else key < self.key):
            self.key = key
            self.value = encoded

    def finalize(self) -> Optional[str]:
        return self.value


@dataclass(frozen=True)
class EventLineage:
    event_count: int
    ordered_event_ids_sha256: str
    ordered_relation_scores_sha256: str


class ExternalGroundedEventStore:
    """SQLite-backed canonical aggregation and event-to-edge grounding."""

    def __init__(self) -> None:
        directory = tempfile.mkdtemp(prefix="attackweaver-grounding-")
        self._directory = Path(directory)
        self.path = self._directory / "events.sqlite3"
        self._connection = sqlite3.connect(str(self.path))
        self._connection.execute("PRAGMA journal_mode=OFF")
        self._connection.execute("PRAGMA synchronous=OFF")
        self._connection.execute("PRAGMA temp_store=FILE")
        self._connection.create_aggregate(
            "timestamp_min", 1, lambda: _TimestampExtreme(False)
        )
        self._connection.create_aggregate(
            "timestamp_max", 1, lambda: _TimestampExtreme(True)
        )
        self._connection.executescript(
            """
            CREATE TABLE nodes(
                id TEXT PRIMARY KEY,
                type TEXT NOT NULL,
                raw_id TEXT NOT NULL,
                namespace TEXT NOT NULL
            ) WITHOUT ROWID;
            CREATE TABLE events(
                event_id TEXT PRIMARY KEY,
                source TEXT,
                relation TEXT,
                target TEXT,
                timestamp_json TEXT,
                reasoning_timestamp REAL,
                active INTEGER NOT NULL CHECK(active IN (0, 1))
            ) WITHOUT ROWID;
            CREATE INDEX events_edge
                ON events(active, source, relation, target, event_id);
            CREATE INDEX events_source ON events(active, source, event_id);
            CREATE INDEX events_target ON events(active, target, event_id);
            CREATE TEMP TABLE selected_edges(
                source TEXT NOT NULL,
                relation TEXT NOT NULL,
                target TEXT NOT NULL,
                PRIMARY KEY(source, relation, target)
            ) WITHOUT ROWID;
            """
        )
        self._closed = False
        self._finalizer = weakref.finalize(
            self, shutil.rmtree, self._directory, True
        )

    @classmethod
    def from_source(
        cls,
        source: StrictJsonlEventSource,
        config: Optional[GraphBuildConfig] = None,
    ) -> Tuple["ExternalGroundedEventStore", CanonicalGraph]:
        if not isinstance(source, StrictJsonlEventSource):
            raise TypeError("source must be a StrictJsonlEventSource")
        store = cls()
        cfg = config or GraphBuildConfig()
        count = 0
        try:
            with store._connection:
                for record in source.iter_for_external_store():
                    count += 1
                    single = build_canonical_graph(
                        (record.as_audit_event(),), config=cfg
                    )
                    for node in single.nodes:
                        previous = store._connection.execute(
                            "SELECT type, raw_id, namespace FROM nodes WHERE id = ?",
                            (node.id,),
                        ).fetchone()
                        values = (node.type.value, node.raw_id, node.namespace)
                        if previous is not None and tuple(previous) != values:
                            raise ValueError(
                                f"canonical node {node.id!r} has conflicting identity"
                            )
                        store._connection.execute(
                            "INSERT OR IGNORE INTO nodes(id, type, raw_id, namespace) "
                            "VALUES (?, ?, ?, ?)",
                            (node.id, *values),
                        )
                    active = bool(single.edges)
                    edge = single.edges[0] if active else None
                    timestamp_json = (
                        None
                        if record.timestamp is None
                        else json.dumps(
                            record.timestamp,
                            allow_nan=False,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    )
                    reasoning_timestamp = (
                        _reasoning_timestamp(record.timestamp) if active else None
                    )
                    try:
                        store._connection.execute(
                            "INSERT INTO events(event_id, source, relation, target, "
                            "timestamp_json, reasoning_timestamp, active) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?)",
                            (
                                record.event_id,
                                None if edge is None else edge.head,
                                None if edge is None else edge.relation,
                                None if edge is None else edge.tail,
                                timestamp_json,
                                reasoning_timestamp,
                                int(active),
                            ),
                        )
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(
                            f"duplicate event_id: {record.event_id}"
                        ) from exc
            if count == 0:
                raise ValueError("at least one identified audit event is required")
            graph = store.canonical_graph()
            store.validate_graph(graph)
            return store, graph
        except BaseException:
            store.close()
            raise

    @property
    def event_count(self) -> int:
        row = self._connection.execute(
            "SELECT COUNT(*) FROM events WHERE active = 1"
        ).fetchone()
        assert row is not None
        return int(row[0])

    @property
    def input_event_count(self) -> int:
        row = self._connection.execute("SELECT COUNT(*) FROM events").fetchone()
        assert row is not None
        return int(row[0])

    def canonical_graph(self) -> CanonicalGraph:
        nodes = tuple(
            CanonicalNode(node_id, EntityType(kind), raw_id, namespace)
            for node_id, kind, raw_id, namespace in self._connection.execute(
                "SELECT id, type, raw_id, namespace FROM nodes ORDER BY id"
            )
        )
        edges = []
        query = """
            SELECT source, relation, target, COUNT(*),
                   timestamp_min(timestamp_json), timestamp_max(timestamp_json)
            FROM events
            WHERE active = 1
            GROUP BY source, relation, target
            ORDER BY source, relation, target
        """
        for source, relation, target, count, first, last in self._connection.execute(
            query
        ):
            edges.append(
                CanonicalEdge(
                    source,
                    relation,
                    target,
                    int(count),
                    None if first is None else json.loads(first),
                    None if last is None else json.loads(last),
                )
            )
        return CanonicalGraph(nodes=nodes, edges=tuple(edges))

    def _select_graph(self, graph: CanonicalGraph) -> None:
        self._connection.execute("DELETE FROM selected_edges")
        self._connection.executemany(
            "INSERT INTO selected_edges(source, relation, target) VALUES (?, ?, ?)",
            ((edge.head, edge.relation, edge.tail) for edge in graph.edges),
        )

    def validate_graph(self, graph: CanonicalGraph) -> None:
        self._select_graph(graph)
        rows = tuple(
            self._connection.execute(
                """
                SELECT e.source, e.relation, e.target, COUNT(*),
                       timestamp_min(e.timestamp_json), timestamp_max(e.timestamp_json)
                FROM events AS e
                JOIN selected_edges AS s
                  ON s.source=e.source AND s.relation=e.relation AND s.target=e.target
                WHERE e.active=1
                GROUP BY e.source, e.relation, e.target
                ORDER BY e.source, e.relation, e.target
                """
            )
        )
        expected = tuple(
            (
                edge.head,
                edge.relation,
                edge.tail,
                edge.count,
                edge.first_timestamp,
                edge.last_timestamp,
            )
            for edge in graph.edges
        )
        observed = tuple(
            (
                source,
                relation,
                target,
                int(count),
                None if first is None else json.loads(first),
                None if last is None else json.loads(last),
            )
            for source, relation, target, count, first, last in rows
        )
        if observed != expected:
            raise ValueError("external event grounding differs from canonical graph")

    def rewrite_for_simplification(
        self,
        graph: CanonicalGraph,
        representative_by_node: Mapping[str, str],
    ) -> None:
        with self._connection:
            self._connection.execute(
                "CREATE TEMP TABLE IF NOT EXISTS representatives("
                "original TEXT PRIMARY KEY, representative TEXT NOT NULL) WITHOUT ROWID"
            )
            self._connection.execute("DELETE FROM representatives")
            self._connection.executemany(
                "INSERT INTO representatives(original, representative) VALUES (?, ?)",
                tuple(sorted(representative_by_node.items())),
            )
            self._connection.execute(
                "UPDATE events SET active=0 WHERE active=1 AND "
                "(source NOT IN (SELECT original FROM representatives) OR "
                " target NOT IN (SELECT original FROM representatives))"
            )
            self._connection.execute(
                "UPDATE events SET source=(SELECT representative FROM representatives "
                "WHERE original=events.source), target=(SELECT representative FROM "
                "representatives WHERE original=events.target) WHERE active=1"
            )
            self._select_graph(graph)
            self._connection.execute(
                "UPDATE events SET active=0 WHERE active=1 AND NOT EXISTS ("
                "SELECT 1 FROM selected_edges AS s WHERE s.source=events.source "
                "AND s.relation=events.relation AND s.target=events.target)"
            )
        self.validate_graph(graph)

    def event_count_for_graph(self, graph: CanonicalGraph) -> int:
        if not graph.edges:
            return 0
        self._select_graph(graph)
        row = self._connection.execute(
            """
            SELECT COUNT(*) FROM events AS e JOIN selected_edges AS s
              ON s.source=e.source AND s.relation=e.relation AND s.target=e.target
            WHERE e.active=1
            """
        ).fetchone()
        assert row is not None
        return int(row[0])

    def iter_graph_events(
        self, graph: CanonicalGraph
    ) -> Iterator[ObservedTriple]:
        if not graph.edges:
            return
        self._select_graph(graph)
        cursor = self._connection.execute(
            """
            SELECT e.event_id, e.source, e.relation, e.target,
                   e.reasoning_timestamp
            FROM events AS e JOIN selected_edges AS s
              ON s.source=e.source AND s.relation=e.relation AND s.target=e.target
            WHERE e.active=1 ORDER BY e.event_id
            """
        )
        for event_id, source, relation, target, timestamp in cursor:
            yield ObservedTriple(event_id, source, relation, target, timestamp)

    def edge_event_ids(self, graph: CanonicalGraph) -> Tuple[Tuple[str, ...], ...]:
        result = []
        for edge in graph.edges:
            result.append(
                tuple(
                    row[0]
                    for row in self._connection.execute(
                        "SELECT event_id FROM events WHERE active=1 AND source=? "
                        "AND relation=? AND target=? ORDER BY event_id",
                        (edge.head, edge.relation, edge.tail),
                    )
                )
            )
        return tuple(result)

    def materialize(self, graph: CanonicalGraph):
        from .pipeline import GroundedCanonicalGraph

        observed = tuple(self.iter_graph_events(graph))
        return GroundedCanonicalGraph(
            graph=graph,
            observed_triples=observed,
            edge_event_ids=self.edge_event_ids(graph),
            dropped_event_ids=(),
        )

    def lineage(
        self,
        graph: CanonicalGraph,
        edge_scores: Mapping[CanonicalTriple, float],
    ) -> EventLineage:
        if not graph.edges:
            empty = hashlib.sha256().hexdigest()
            return EventLineage(0, empty, empty)
        self._select_graph(graph)
        event_digest = hashlib.sha256()
        score_digest = hashlib.sha256()
        count = 0
        cursor = self._connection.execute(
            """
            SELECT e.event_id, e.source, e.relation, e.target
            FROM events AS e JOIN selected_edges AS s
              ON s.source=e.source AND s.relation=e.relation AND s.target=e.target
            WHERE e.active=1 ORDER BY e.event_id
            """
        )
        for event_id, source, relation, target in cursor:
            encoded_id = json.dumps(
                event_id, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            event_digest.update(encoded_id + b"\n")
            score = float(edge_scores[CanonicalTriple(source, relation, target)])
            score_digest.update(
                json.dumps(
                    [event_id, score],
                    allow_nan=False,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ).encode("utf-8")
                + b"\n"
            )
            count += 1
        return EventLineage(count, event_digest.hexdigest(), score_digest.hexdigest())

    def selected_event_rows(
        self,
        graph: CanonicalGraph,
        event_ids: Iterable[str],
        edge_scores: Mapping[CanonicalTriple, float],
    ) -> Tuple[Tuple[str, ...], Tuple[Tuple[str, float], ...]]:
        selected = tuple(sorted(set(event_ids)))
        if not selected or not graph.edges:
            return (), ()
        self._select_graph(graph)
        self._connection.execute(
            "CREATE TEMP TABLE IF NOT EXISTS selected_ids("
            "event_id TEXT PRIMARY KEY) WITHOUT ROWID"
        )
        self._connection.execute("DELETE FROM selected_ids")
        self._connection.executemany(
            "INSERT INTO selected_ids(event_id) VALUES (?)",
            ((event_id,) for event_id in selected),
        )
        rows = tuple(
            self._connection.execute(
                """
                SELECT e.event_id, e.source, e.relation, e.target
                FROM events AS e
                JOIN selected_edges AS s ON s.source=e.source
                  AND s.relation=e.relation AND s.target=e.target
                JOIN selected_ids AS i ON i.event_id=e.event_id
                WHERE e.active=1 ORDER BY e.event_id
                """
            )
        )
        ids = tuple(row[0] for row in rows)
        scores = tuple(
            (
                event_id,
                float(edge_scores[CanonicalTriple(source, relation, target)]),
            )
            for event_id, source, relation, target in rows
        )
        return ids, scores

    def iter_incident(
        self,
        entity_id: str,
        edge_scores: Mapping[CanonicalTriple, float],
        node_scores: Mapping[str, float],
        *,
        used_edge_ids: frozenset[str],
        visited_entities: frozenset[str],
        minimum_timestamp: Optional[float],
        limit: int,
    ) -> Tuple[TraversalCandidate, ...]:
        def candidates() -> Iterator[TraversalCandidate]:
            cursor = self._connection.execute(
                """
                SELECT event_id, source, relation, target, reasoning_timestamp
                FROM events WHERE active=1 AND (source=? OR target=?)
                ORDER BY event_id
                """,
                (entity_id, entity_id),
            )
            for event_id, source, relation, target, timestamp in cursor:
                if event_id in used_edge_ids:
                    continue
                if source == entity_id:
                    traverse_to, direction = target, "forward"
                else:
                    traverse_to, direction = source, "backward"
                if traverse_to in visited_entities:
                    continue
                if (
                    minimum_timestamp is not None
                    and timestamp is not None
                    and float(timestamp) < minimum_timestamp
                ):
                    continue
                score = float(edge_scores.get(CanonicalTriple(source, relation, target), 0.0))
                triple = ObservedTriple(
                    event_id,
                    source,
                    relation,
                    target,
                    timestamp,
                    relation_importance_score=score,
                    source_entity_importance_score=float(
                        node_scores.get(source, 0.0)
                    ),
                    target_entity_importance_score=float(
                        node_scores.get(target, 0.0)
                    ),
                )
                yield TraversalCandidate(triple, entity_id, traverse_to, direction)

        def key(candidate: TraversalCandidate):
            triple = candidate.triple
            return (
                -float(triple.score),
                1 if triple.timestamp is None else 0,
                0.0 if triple.timestamp is None else float(triple.timestamp),
                triple.edge_id,
                candidate.traverse_to,
                candidate.direction,
            )

        return tuple(heapq.nsmallest(limit, candidates(), key=key))

    def has_incident(self, entity_id: str) -> bool:
        return self._connection.execute(
            "SELECT 1 FROM events WHERE active=1 AND (source=? OR target=?) LIMIT 1",
            (entity_id, entity_id),
        ).fetchone() is not None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._connection.close()
        self._finalizer()


class ExternalGroundedReasoner:
    """Bounded beam search whose adjacency is fetched from SQLite on demand."""

    def __init__(
        self,
        store: ExternalGroundedEventStore,
        edge_scores: Mapping[CanonicalTriple, float],
        node_scores: Mapping[str, float],
        backend: ReasoningBackend,
        config: ReasoningConfig,
        *,
        candidate_limit: int,
    ) -> None:
        if candidate_limit < config.top_k:
            raise ValueError("external candidate_limit must be at least top_k")
        self.store = store
        self.edge_scores = edge_scores
        self.node_scores = node_scores
        self.backend = backend
        self.config = config
        self.candidate_limit = candidate_limit
        self._observed: Dict[str, ObservedTriple] = {}

    @property
    def observed(self) -> Mapping[str, ObservedTriple]:
        return MappingProxyType(self._observed)

    def _path_rank_key(self, path: ReasoningPath):
        score = path.anchor_score + sum(
            self._observed[edge_id].score for edge_id in path.edge_ids
        )
        signature = tuple(
            (step.edge_id, step.traverse_from, step.traverse_to)
            for step in path.steps
        )
        return (-float(score), path.anchor_id, signature)

    def _retain_top_paths(self, paths: Iterable[ReasoningPath]):
        unique = {(path.anchor_id, path.steps): path for path in paths}
        return tuple(
            sorted(unique.values(), key=self._path_rank_key)[: self.config.top_k]
        )

    def _coverage(self, report: str, paths: Sequence[ReasoningPath]):
        try:
            decision = self.backend.assess_coverage(report, paths, self.observed)
        except Exception as exc:
            return CoverageDecision(False), f"coverage backend failed: {exc}"
        if not isinstance(decision, CoverageDecision):
            return CoverageDecision(False), "coverage backend returned an invalid type"
        if decision.covered and not any(path.steps for path in paths):
            return CoverageDecision(False), (
                "coverage backend claimed coverage without any observed path evidence"
            )
        return decision, None

    def _extensions(self, paths: Sequence[ReasoningPath]):
        extensions = []
        for path in paths:
            minimum_timestamp = None
            for edge_id in path.edge_ids:
                timestamp = self._observed[edge_id].timestamp
                if timestamp is not None:
                    minimum_timestamp = float(timestamp)
            for traversal in self.store.iter_incident(
                path.current_entity,
                self.edge_scores,
                self.node_scores,
                used_edge_ids=frozenset(path.edge_ids),
                visited_entities=frozenset(path.entity_ids),
                minimum_timestamp=minimum_timestamp,
                limit=self.candidate_limit,
            ):
                self._observed.setdefault(traversal.edge_id, traversal.triple)
                extensions.append(PathExtensionCandidate(path, traversal))
        extensions.sort(
            key=lambda extension: (
                -float(extension.traversal.triple.score),
                1 if extension.traversal.triple.timestamp is None else 0,
                0.0
                if extension.traversal.triple.timestamp is None
                else float(extension.traversal.triple.timestamp),
                extension.edge_id,
                self._path_rank_key(extension.parent_path),
                extension.traversal.traverse_to,
                extension.traversal.direction,
            )
        )
        return tuple(extensions)

    def reason(
        self, report: str, anchors: Sequence[AnchorEntity]
    ) -> ReasoningResult:
        if not isinstance(report, str) or not report.strip():
            raise ValueError("report must be non-empty text")
        by_entity: Dict[str, AnchorEntity] = {}
        for anchor in anchors:
            if not self.store.has_incident(anchor.entity_id):
                raise ValueError(
                    f"anchor is not present in observed evidence: {anchor.entity_id}"
                )
            previous = by_entity.get(anchor.entity_id)
            if previous is None or anchor.score > previous.score:
                by_entity[anchor.entity_id] = anchor
        selected_anchors = sorted(
            by_entity.values(), key=lambda item: (-item.score, item.entity_id)
        )[: self.config.top_k]
        if not selected_anchors:
            raise ValueError("at least one anchor is required")
        paths = tuple(ReasoningPath(item.entity_id, item.score) for item in selected_anchors)
        rejections = []
        coverage, rejection = self._coverage(report, paths)
        if rejection:
            rejections.append(rejection)
        if coverage.covered:
            return ReasoningResult(paths, coverage, "covered", 0, tuple(rejections))
        for round_number in range(1, self.config.max_depth + 1):
            extensions = self._extensions(paths)
            failed = False
            raw_selection = ()
            if extensions:
                try:
                    raw_selection = self.backend.select_candidates(
                        report, paths, extensions, self.config.top_k
                    )
                except Exception as exc:
                    rejections.append(
                        f"global selection backend failed in round {round_number}: {exc}"
                    )
                    failed = True
            selected_ids: Tuple[str, ...] = ()
            if not failed:
                try:
                    selected_ids = tuple(raw_selection)
                except TypeError:
                    selected_ids = ()
                    failed = True
                    rejections.append("backend selection is not iterable")
                candidate_ids = {item.edge_id for item in extensions}
                if (
                    not all(isinstance(item, str) for item in selected_ids)
                    or len(selected_ids) > self.config.top_k
                    or len(selected_ids) != len(set(selected_ids))
                    or not set(selected_ids).issubset(candidate_ids)
                ):
                    selected_ids = ()
                    failed = True
                    rejections.append(
                        f"global selection rejected in round {round_number}: invalid IDs"
                    )
            selected = set(selected_ids)
            by_path: Dict[ReasoningPath, list[PathExtensionCandidate]] = {}
            for extension in extensions:
                if extension.edge_id in selected:
                    by_path.setdefault(extension.parent_path, []).append(extension)
            next_paths = []
            grew = False
            for path in paths:
                choices = by_path.get(path, ())
                if choices:
                    next_paths.extend(item.extend() for item in choices)
                    grew = True
                else:
                    next_paths.append(path)
            paths = self._retain_top_paths(next_paths)
            coverage, rejection = self._coverage(report, paths)
            if rejection:
                rejections.append(rejection)
            if coverage.covered and failed:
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


__all__ = [
    "EventLineage",
    "ExternalGroundedEventStore",
    "ExternalGroundedReasoner",
    "StrictJsonlEventSource",
    "ordered_event_id_sha256",
    "ordered_relation_score_sha256",
]
