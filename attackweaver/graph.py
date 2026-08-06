"""Canonical audit-event graph construction.

The paper models every observed interaction as a directed scalar-relation
triple ``(entity, relation, entity)``.  This module keeps that contract small
and explicit: it normalizes only identifiers, entity types, relation names,
and causal direction.  It deliberately does *not* guess functional node
equivalence or apply an undocumented similarity threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import Enum
from types import MappingProxyType
from typing import Any, FrozenSet, Iterable, Mapping, Optional, Tuple, Union
from urllib.parse import quote
import re
import unicodedata


Timestamp = Union[int, float, str]


class EntityType(str, Enum):
    """Dataset-independent entity types used by the paper-level graph."""

    PROCESS = "process"
    FILE = "file"
    SOCKET = "socket"
    OTHER = "other"


class CausalDirection(str, Enum):
    """Direction of information or control flow for an audit action."""

    ACTOR_TO_OBJECT = "actor_to_object"
    OBJECT_TO_ACTOR = "object_to_actor"


_PROCESS_TYPES = {
    "PROCESS",
    "SUBJECT",
    "SUBJECT_PROCESS",
    "THREAD",
    "TASK",
    "SHELL",
}
_FILE_TYPES = {
    "FILE",
    "FILE_OBJECT",
    "FILE_OBJECT_BLOCK",
    "FILE_OBJECT_FILE",
    "FILE_OBJECT_DIR",
    "DIRECTORY",
    "MODULE",
    "REGISTRY",
    "REGISTRY_KEY",
}
_SOCKET_TYPES = {
    "SOCKET",
    "FLOW",
    "NETFLOW",
    "NETFLOWOBJECT",
    "NETFLOW_OBJECT",
    "NET_FLOW_OBJECT",
    "RECORD_NET_FLOW_OBJECT",
    "CONNECTION",
    "SESSION",
    "WEB_OBJECT",
    "DOMAIN_NAME",
    "IP_ADDRESS",
    "FILE_OBJECT_UNIX_SOCKET",
    "SRCSINK_IPC",
    "IPC_OBJECT_PIPE_UNNAMED",
    "IPC_OBJECT_SOCKET_PAIR",
    "UNNAMED_PIPE_OBJECT",
    "UNNAMEDPIPEOBJECT",
}


def _symbol(value: Any) -> str:
    if isinstance(value, Enum):
        value = value.name
    text = unicodedata.normalize("NFKC", str(value)).strip()
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").upper()


def canonical_entity_type(raw_type: Any) -> EntityType:
    """Map DARPA, ATLAS, and OpTC type labels to one stable vocabulary.

    Integer support is intentionally limited to the common legacy encoding
    (process=0, file=2, network=3/6).  New parsers should pass symbolic type
    names, which are unambiguous across datasets.
    """

    if isinstance(raw_type, EntityType):
        return raw_type
    if isinstance(raw_type, int) and not isinstance(raw_type, bool):
        if raw_type == 0:
            return EntityType.PROCESS
        if raw_type == 2:
            return EntityType.FILE
        if raw_type in {3, 6}:
            return EntityType.SOCKET
        return EntityType.OTHER
    symbol = _symbol(raw_type)
    if symbol in _PROCESS_TYPES:
        return EntityType.PROCESS
    if symbol in _FILE_TYPES:
        return EntityType.FILE
    if symbol in _SOCKET_TYPES:
        return EntityType.SOCKET
    return EntityType.OTHER


def canonical_relation(raw_relation: Any) -> str:
    """Return a non-empty, scalar, dataset-independent relation label."""

    if isinstance(raw_relation, (list, tuple, set, frozenset, dict)):
        raise TypeError("an audit event must have exactly one scalar relation")
    relation = _symbol(raw_relation)
    for prefix in ("EVENT_", "ACTION_", "OPERATION_", "OP_"):
        if relation.startswith(prefix):
            relation = relation[len(prefix) :]
            break
    if not relation:
        raise ValueError("relation must be non-empty")
    return relation


def stable_entity_id(
    raw_id: Any,
    entity_type: Union[EntityType, str],
    namespace: str = "",
) -> str:
    """Create a readable collision-safe ID without content-dependent hashing."""

    kind = canonical_entity_type(entity_type)
    raw_text = unicodedata.normalize("NFC", str(raw_id)).strip()
    if not raw_text:
        raise ValueError("entity ID must be non-empty")
    namespace_text = unicodedata.normalize("NFC", str(namespace)).strip()
    parts = []
    if namespace_text:
        parts.append(quote(namespace_text, safe=""))
    parts.extend((kind.value, quote(raw_text, safe="")))
    return ":".join(parts)


_ACTOR_TO_OBJECT = {
    "BIND",
    "CHMOD",
    "CLONE",
    "CLOSE",
    "CONNECT",
    "CREATE",
    "DELETE",
    "FORK",
    "LINK",
    "MODIFY",
    "OPEN",
    "RENAME",
    "SEND",
    "SENDMSG",
    "SENDTO",
    "SPAWN",
    "START",
    "TRUNCATE",
    "UNLINK",
    "WRITE",
    "WRITEV",
    "PWRITE",
}
_OBJECT_TO_ACTOR = {
    "ACCEPT",
    "EXEC",
    "EXECUTE",
    "LOAD",
    "MMAP",
    "PREAD",
    "READ",
    "READV",
    "RECEIVE",
    "RECV",
    "RECVFROM",
    "RECVMSG",
}


def default_relation_directions() -> Mapping[str, CausalDirection]:
    directions = {
        relation: CausalDirection.ACTOR_TO_OBJECT
        for relation in _ACTOR_TO_OBJECT
    }
    directions.update(
        {
            relation: CausalDirection.OBJECT_TO_ACTOR
            for relation in _OBJECT_TO_ACTOR
        }
    )
    return MappingProxyType(directions)


@dataclass(frozen=True)
class GraphBuildConfig:
    """Explicit graph simplification and direction settings.

    The default maintenance set is empty because the manuscript does not list
    a reproducible relation allow/deny list.  Unknown relation directions are
    rejected unless the caller explicitly supplies ``default_direction`` or a
    per-relation override.
    """

    namespace: str = ""
    prune_self_loops: bool = True
    maintenance_relations: FrozenSet[str] = field(default_factory=frozenset)
    relation_directions: Mapping[str, CausalDirection] = field(
        default_factory=default_relation_directions
    )
    default_direction: Optional[CausalDirection] = None

    def __post_init__(self) -> None:
        maintenance = frozenset(
            canonical_relation(relation) for relation in self.maintenance_relations
        )
        directions = {
            canonical_relation(relation): CausalDirection(direction)
            for relation, direction in self.relation_directions.items()
        }
        default = (
            None
            if self.default_direction is None
            else CausalDirection(self.default_direction)
        )
        object.__setattr__(self, "maintenance_relations", maintenance)
        object.__setattr__(self, "relation_directions", MappingProxyType(directions))
        object.__setattr__(self, "default_direction", default)

    def direction_for(self, relation: str) -> CausalDirection:
        normalized = canonical_relation(relation)
        direction = self.relation_directions.get(normalized, self.default_direction)
        if direction is None:
            raise ValueError(
                f"no causal direction configured for relation {normalized!r}"
            )
        return direction


@dataclass(frozen=True)
class AuditEvent:
    """One raw actor/action/object audit event."""

    actor_id: str
    actor_type: Union[EntityType, str, int]
    object_id: str
    object_type: Union[EntityType, str, int]
    relation: str
    timestamp: Optional[Timestamp] = None
    namespace: Optional[str] = None


@dataclass(frozen=True, order=True)
class CanonicalNode:
    id: str
    type: EntityType
    raw_id: str
    namespace: str = ""


@dataclass(frozen=True, order=True)
class CanonicalTriple:
    head: str
    relation: str
    tail: str

    @property
    def head_id(self) -> str:
        return self.head

    @property
    def tail_id(self) -> str:
        return self.tail


@dataclass(frozen=True)
class CanonicalEdge:
    head: str
    relation: str
    tail: str
    count: int = 1
    first_timestamp: Optional[Timestamp] = None
    last_timestamp: Optional[Timestamp] = None

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError("edge count must be positive")
        if not isinstance(self.relation, str):
            raise TypeError("edge relation must be scalar text")

    @property
    def triple(self) -> CanonicalTriple:
        return CanonicalTriple(self.head, self.relation, self.tail)

    @property
    def head_id(self) -> str:
        return self.head

    @property
    def tail_id(self) -> str:
        return self.tail


@dataclass(frozen=True)
class CanonicalGraph:
    """An immutable, deterministically ordered directed multirelation graph."""

    nodes: Tuple[CanonicalNode, ...]
    edges: Tuple[CanonicalEdge, ...]

    def __post_init__(self) -> None:
        node_ids = [node.id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("canonical node IDs must be unique")
        known = set(node_ids)
        edge_keys = []
        for edge in self.edges:
            if edge.head not in known or edge.tail not in known:
                raise ValueError("every edge endpoint must be a canonical node")
            edge_keys.append((edge.head, edge.relation, edge.tail))
        if len(edge_keys) != len(set(edge_keys)):
            raise ValueError("duplicate canonical edges must be merged")

    @classmethod
    def from_events(
        cls,
        events: Iterable[Union[AuditEvent, Mapping[str, Any]]],
        config: Optional[GraphBuildConfig] = None,
    ) -> "CanonicalGraph":
        return build_canonical_graph(events, config=config)

    @property
    def triples(self) -> Tuple[CanonicalTriple, ...]:
        return tuple(edge.triple for edge in self.edges)

    @property
    def node_map(self) -> Mapping[str, CanonicalNode]:
        return MappingProxyType({node.id: node for node in self.nodes})


_EVENT_KEYS = {
    "actor_id": ("actor_id", "actorID", "Source_ID", "source_id"),
    "actor_type": ("actor_type", "Source_Type", "source_type"),
    "object_id": ("object_id", "objectID", "Destination_ID", "target_id"),
    "object_type": ("object_type", "object", "Destination_Type", "target_type"),
    "relation": ("relation", "action", "Edge_Type", "edge_type"),
    "timestamp": ("timestamp", "Timestamp"),
    "namespace": ("namespace", "scene"),
}


def _mapping_value(
    record: Mapping[str, Any], canonical_key: str, *, required: bool
) -> Any:
    for key in _EVENT_KEYS[canonical_key]:
        if key in record:
            return record[key]
    if required:
        raise KeyError(f"missing audit-event field {canonical_key!r}")
    return None


def _coerce_event(event: Union[AuditEvent, Mapping[str, Any]]) -> AuditEvent:
    if isinstance(event, AuditEvent):
        return event
    if not isinstance(event, Mapping):
        raise TypeError("events must be AuditEvent instances or mappings")
    return AuditEvent(
        actor_id=_mapping_value(event, "actor_id", required=True),
        actor_type=_mapping_value(event, "actor_type", required=True),
        object_id=_mapping_value(event, "object_id", required=True),
        object_type=_mapping_value(event, "object_type", required=True),
        relation=_mapping_value(event, "relation", required=True),
        timestamp=_mapping_value(event, "timestamp", required=False),
        namespace=_mapping_value(event, "namespace", required=False),
    )


def _timestamp_key(value: Timestamp) -> Tuple[int, Any, str]:
    if isinstance(value, bool):
        raise TypeError("boolean is not a valid timestamp")
    if isinstance(value, (int, float)):
        return (0, Decimal(str(value)), str(value))
    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text:
        raise ValueError("timestamp must not be blank")
    try:
        return (0, Decimal(text), text)
    except InvalidOperation:
        pass
    iso_text = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(iso_text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return (1, parsed.astimezone(timezone.utc).timestamp(), text)
    except ValueError:
        return (2, text, text)


def build_canonical_graph(
    events: Iterable[Union[AuditEvent, Mapping[str, Any]]],
    config: Optional[GraphBuildConfig] = None,
) -> CanonicalGraph:
    """Normalize events and deterministically merge exact duplicate triples."""

    cfg = config or GraphBuildConfig()
    nodes = {}
    accumulated = {}

    for raw_event in events:
        event = _coerce_event(raw_event)
        relation = canonical_relation(event.relation)
        actor_type = canonical_entity_type(event.actor_type)
        object_type = canonical_entity_type(event.object_type)
        namespace = cfg.namespace if event.namespace is None else str(event.namespace)
        actor_raw_id = unicodedata.normalize("NFC", str(event.actor_id)).strip()
        object_raw_id = unicodedata.normalize("NFC", str(event.object_id)).strip()
        actor_id = stable_entity_id(actor_raw_id, actor_type, namespace)
        object_id = stable_entity_id(object_raw_id, object_type, namespace)
        nodes[actor_id] = CanonicalNode(
            actor_id, actor_type, actor_raw_id, namespace
        )
        nodes[object_id] = CanonicalNode(
            object_id, object_type, object_raw_id, namespace
        )

        if relation in cfg.maintenance_relations:
            continue
        direction = cfg.direction_for(relation)
        if direction is CausalDirection.ACTOR_TO_OBJECT:
            head, tail = actor_id, object_id
        else:
            head, tail = object_id, actor_id
        if cfg.prune_self_loops and head == tail:
            continue

        key = (head, relation, tail)
        record = accumulated.setdefault(key, {"count": 0, "timestamps": []})
        record["count"] += 1
        if event.timestamp is not None:
            _timestamp_key(event.timestamp)  # validate before retaining it
            record["timestamps"].append(event.timestamp)

    canonical_edges = []
    for (head, relation, tail), record in sorted(accumulated.items()):
        timestamps = sorted(record["timestamps"], key=_timestamp_key)
        canonical_edges.append(
            CanonicalEdge(
                head=head,
                relation=relation,
                tail=tail,
                count=record["count"],
                first_timestamp=timestamps[0] if timestamps else None,
                last_timestamp=timestamps[-1] if timestamps else None,
            )
        )

    return CanonicalGraph(
        nodes=tuple(sorted(nodes.values(), key=lambda node: node.id)),
        edges=tuple(canonical_edges),
    )


__all__ = [
    "AuditEvent",
    "CanonicalEdge",
    "CanonicalGraph",
    "CanonicalNode",
    "CanonicalTriple",
    "CausalDirection",
    "EntityType",
    "GraphBuildConfig",
    "build_canonical_graph",
    "canonical_entity_type",
    "canonical_relation",
    "default_relation_directions",
    "stable_entity_id",
]
