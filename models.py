from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple


def parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, (int, float)):
        v = float(value)
        if v > 10_000_000_000:
            v /= 1000.0
        dt = datetime.fromtimestamp(v, tz=timezone.utc)
    elif isinstance(value, str):
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        dt = datetime.fromisoformat(normalized)
    else:
        raise TypeError(f"Unsupported timestamp value: {value!r}")

    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class NormalizedEvent:
    event_id: str
    timestamp: datetime
    event_type: str
    result: str
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    ip_address: Optional[str] = None
    client_id: Optional[str] = None
    realm: Optional[str] = None
    target_user_id: Optional[str] = None
    target_session_id: Optional[str] = None
    target_client_id: Optional[str] = None
    target_resource: Optional[str] = None
    resource: Optional[str] = None
    role: Optional[str] = None
    assigned_role: Optional[str] = None
    target_role: Optional[str] = None
    error: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    new_ip: Optional[bool] = None
    attack_id: Optional[str] = None
    chain_step: Optional[int] = None
    source_events: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def type_upper(self) -> str:
        return (self.event_type or "").upper()

    def to_json(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "timestamp": self.timestamp.isoformat().replace("+00:00", "Z"),
            "event_type": self.event_type,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "ip_address": self.ip_address,
            "client_id": self.client_id,
            "realm": self.realm,
            "target_user_id": self.target_user_id,
            "target_session_id": self.target_session_id,
            "target_client_id": self.target_client_id,
            "target_resource": self.target_resource,
            "resource": self.resource,
            "role": self.role,
            "assigned_role": self.assigned_role,
            "target_role": self.target_role,
            "result": self.result,
            "error": self.error,
            "details": self.details,
            "new_ip": self.new_ip,
            "attack_id": self.attack_id,
            "chain_step": self.chain_step,
            "source_events": list(self.source_events),
        }


@dataclass(frozen=True)
class Edge:
    source: str
    target: str
    weight: float
    w_time: float
    w_context: float
    w_semantic: float
    relations: Tuple[str, ...] = field(default_factory=tuple)
    bridge_info: Tuple[str, ...] = field(default_factory=tuple)
    model: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "weight": round(self.weight, 6),
            "w_time": round(self.w_time, 6),
            "w_context": round(self.w_context, 6),
            "w_semantic": round(self.w_semantic, 6),
            "relations": list(self.relations),
            "bridge_info": list(self.bridge_info),
            "model": self.model,
        }


@dataclass
class EventGraph:
    model_name: str
    events: Dict[str, NormalizedEvent] = field(default_factory=dict)
    adjacency: Dict[str, List[Edge]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_event(self, event: NormalizedEvent) -> None:
        self.events[event.event_id] = event
        self.adjacency.setdefault(event.event_id, [])

    def add_edge(self, edge: Edge) -> None:
        if edge.source not in self.events:
            raise KeyError(f"Unknown edge source: {edge.source}")
        if edge.target not in self.events:
            raise KeyError(f"Unknown edge target: {edge.target}")
        self.adjacency.setdefault(edge.source, []).append(edge)

    def edges(self) -> List[Edge]:
        result: List[Edge] = []
        for out_edges in self.adjacency.values():
            result.extend(out_edges)
        return result

    def sorted_events(self) -> List[NormalizedEvent]:
        return sorted(self.events.values(), key=lambda e: (e.timestamp, e.event_id))


@dataclass(frozen=True)
class Chain:
    event_ids: Tuple[str, ...]
    score: float
    edge_weights: Tuple[float, ...]
    edge_relations: Tuple[Tuple[str, ...], ...] = field(default_factory=tuple)
    bridge_info: Tuple[Tuple[str, ...], ...] = field(default_factory=tuple)

    def to_json(self, graph: EventGraph) -> Dict[str, Any]:
        return {
            "score": round(self.score, 6),
            "event_ids": list(self.event_ids),
            "event_types": [graph.events[event_id].event_type for event_id in self.event_ids],
            "timestamps": [
                graph.events[event_id].timestamp.isoformat().replace("+00:00", "Z")
                for event_id in self.event_ids
            ],
            "edge_weights": [round(w, 6) for w in self.edge_weights],
            "edge_relations": [list(relations) for relations in self.edge_relations],
            "bridge_info": [list(info) for info in self.bridge_info],
            "expanded_event_ids": expand_event_ids(self.event_ids, graph.events),
        }


def expand_event_ids(event_ids: Iterable[str], events: Dict[str, NormalizedEvent]) -> List[str]:
    expanded: List[str] = []
    for event_id in event_ids:
        event = events[event_id]
        if event.source_events:
            expanded.extend(event.source_events)
        else:
            expanded.append(event_id)
    return expanded
