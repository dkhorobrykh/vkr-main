from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .models import EventGraph, NormalizedEvent
from .weights import WeightConfig, detect_context_relations, edge_weight

SEQUENCE_RELATIONS = {"SAME_USER"}
EVENT_GRAPH_RELATIONS = {
    "SAME_USER",
    "SAME_TARGET_USER",
    "SAME_SESSION",
    "SAME_IP",
    "SAME_ROLE",
    "SAME_RESOURCE",
    "SAME_CLIENT",
    "SAME_REALM",
    "SAME_AGGREGATE",
}
HETEROGENEOUS_RELATIONS = {
    *EVENT_GRAPH_RELATIONS,
    "CROSS_USER_ENTITY",
}

STRONG_EVENT_GRAPH_RELATIONS = {
    "SAME_SESSION",
    "SAME_AGGREGATE",
    "SAME_USER",
    "SAME_TARGET_USER",
    "SAME_IP",
    "SAME_ROLE",
}

HETEROGENEOUS_CONTEXT_PROFILES: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "user": (
        ("User", "user_id"),
    ),
    "user_session": (
        ("User", "user_id"),
        ("Session", "session_id"),
    ),
    "user_session_ip": (
        ("User", "user_id"),
        ("Session", "session_id"),
        ("IP", "ip_address"),
    ),
    "identity": (
        ("User", "user_id"),
        ("User", "target_user_id"),
        ("Session", "session_id"),
        ("Session", "target_session_id"),
        ("IP", "ip_address"),
    ),
    "access": (
        ("User", "user_id"),
        ("User", "target_user_id"),
        ("Session", "session_id"),
        ("Session", "target_session_id"),
        ("IP", "ip_address"),
        ("Role", "role"),
        ("Role", "assigned_role"),
        ("Role", "target_role"),
        ("Resource", "resource"),
        ("Resource", "target_resource"),
    ),
    "full": (
        ("User", "user_id"),
        ("User", "target_user_id"),
        ("Session", "session_id"),
        ("Session", "target_session_id"),
        ("IP", "ip_address"),
        ("Client", "client_id"),
        ("Client", "target_client_id"),
        ("Role", "role"),
        ("Role", "assigned_role"),
        ("Role", "target_role"),
        ("Resource", "resource"),
        ("Resource", "target_resource"),
    ),
}
DEFAULT_HETEROGENEOUS_CONTEXT_PROFILE = "full"


def build_sequence_graph(events: Sequence[NormalizedEvent], config: WeightConfig) -> EventGraph:
    graph = EventGraph(model_name="sequence")
    for event in events:
        graph.add_event(event)

    grouped: Dict[str, List[NormalizedEvent]] = defaultdict(list)
    for event in events:
        if event.user_id:
            grouped[event.user_id].append(event)

    for user_events in grouped.values():
        _add_pairwise_edges(
            graph,
            sorted(user_events, key=lambda e: (e.timestamp, e.event_id)),
            config,
            allowed_relations=SEQUENCE_RELATIONS,
            require_context=True,
        )
    return graph


def build_event_graph(events: Sequence[NormalizedEvent], config: WeightConfig) -> EventGraph:
    graph = EventGraph(model_name="event_graph")
    for event in events:
        graph.add_event(event)
    _add_pairwise_edges(
        graph,
        sorted(events, key=lambda e: (e.timestamp, e.event_id)),
        config,
        allowed_relations=EVENT_GRAPH_RELATIONS,
        require_context=True,
    )
    return graph


def build_heterogeneous_projection_graph(
    events: Sequence[NormalizedEvent],
    config: WeightConfig,
    context_profile: str = DEFAULT_HETEROGENEOUS_CONTEXT_PROFILE,
) -> EventGraph:
    if context_profile not in HETEROGENEOUS_CONTEXT_PROFILES:
        raise ValueError(
            f"Unknown heterogeneous context profile: {context_profile!r}. "
            f"Available: {', '.join(sorted(HETEROGENEOUS_CONTEXT_PROFILES))}"
        )
    allowed_entity_fields = set(HETEROGENEOUS_CONTEXT_PROFILES[context_profile])

    graph = EventGraph(model_name="heterogeneous")
    for event in events:
        graph.add_event(event)

    entity_index: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
    event_entities: Dict[str, List[str]] = defaultdict(list)

    def add_entity(event: NormalizedEvent, entity_type: str, field_name: str, value: Optional[str]) -> None:
        if not value:
            return
        key = (entity_type, value)
        entity_index[key].append((event.event_id, field_name))
        event_entities[event.event_id].append(f"{entity_type}:{value}({field_name})")

    def maybe_add_entity(event: NormalizedEvent, entity_type: str, field_name: str) -> None:
        if (entity_type, field_name) not in allowed_entity_fields:
            return
        add_entity(event, entity_type, field_name, getattr(event, field_name, None))

    for event in events:
        maybe_add_entity(event, "User", "user_id")
        maybe_add_entity(event, "User", "target_user_id")
        maybe_add_entity(event, "Session", "session_id")
        maybe_add_entity(event, "Session", "target_session_id")
        maybe_add_entity(event, "IP", "ip_address")
        maybe_add_entity(event, "Client", "client_id")
        maybe_add_entity(event, "Client", "target_client_id")
        maybe_add_entity(event, "Role", "role")
        maybe_add_entity(event, "Role", "assigned_role")
        maybe_add_entity(event, "Role", "target_role")
        maybe_add_entity(event, "Resource", "resource")
        maybe_add_entity(event, "Resource", "target_resource")

    event_map = {event.event_id: event for event in events}
    pair_bridges: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    pair_relations: Dict[Tuple[str, str], Set[str]] = defaultdict(set)

    for (entity_type, value), occurrences in entity_index.items():
        ordered = sorted(
            occurrences,
            key=lambda item: (event_map[item[0]].timestamp, item[0], item[1]),
        )
        for i, (left_id, left_field) in enumerate(ordered):
            left = event_map[left_id]
            for right_id, right_field in ordered[i + 1 :]:
                if left_id == right_id:
                    continue
                right = event_map[right_id]
                if right.timestamp <= left.timestamp:
                    continue
                if right.timestamp - left.timestamp > config.delta_t:
                    break
                pair = (left_id, right_id)
                pair_bridges[pair].append(f"{entity_type}({value}): {left_field} -> {right_field}")
                relation = _relation_for_entity(entity_type, left_field, right_field)
                if relation:
                    pair_relations[pair].add(relation)

    ordered_events = sorted(events, key=lambda e: (e.timestamp, e.event_id))
    for i, left in enumerate(ordered_events):
        for right in ordered_events[i + 1 :]:
            if right.timestamp - left.timestamp > config.delta_t:
                break
            if set(left.source_events or ()).intersection(right.source_events or ()):
                pair = (left.event_id, right.event_id)
                pair_relations[pair].add("SAME_AGGREGATE")
                pair_bridges[pair].append("Aggregate: shared source_events")

    for (source, target), relation_set in sorted(pair_relations.items(), key=lambda p: (event_map[p[0][0]].timestamp, event_map[p[0][1]].timestamp, p[0])):
        relations = tuple(relation for relation in _relation_order() if relation in relation_set and relation in HETEROGENEOUS_RELATIONS)
        if not relations:
            continue
        graph.add_edge(
            edge_weight(
                event_map[source],
                event_map[target],
                relations,
                graph.model_name,
                config,
                bridge_info=tuple(sorted(set(pair_bridges[(source, target)]))),
            )
        )

    graph.metadata["context_profile"] = context_profile
    graph.metadata["context_entity_fields"] = [
        {"entity_type": entity_type, "field": field_name}
        for entity_type, field_name in HETEROGENEOUS_CONTEXT_PROFILES[context_profile]
    ]
    graph.metadata["heterogeneous_entities"] = {
        f"{entity_type}:{value}": sorted(f"{event_id}.{field}" for event_id, field in occurrences)
        for (entity_type, value), occurrences in entity_index.items()
    }
    graph.metadata["event_entities"] = {
        event_id: sorted(values) for event_id, values in event_entities.items()
    }
    entity_type_counts: Dict[str, int] = defaultdict(int)
    for entity_type, _value in entity_index:
        entity_type_counts[entity_type] += 1

    graph.metadata["event_node_count"] = len(events)
    graph.metadata["entity_node_count"] = len(entity_index)
    graph.metadata["heterogeneous_node_count"] = len(events) + len(entity_index)
    graph.metadata["event_entity_edge_count"] = sum(len(occurrences) for occurrences in entity_index.values())
    graph.metadata["projection_edge_count"] = len(graph.edges())
    graph.metadata["entity_type_counts"] = dict(sorted(entity_type_counts.items()))
    return graph


def build_aggregated_graph(events: Sequence[NormalizedEvent], config: WeightConfig, aggregation_config=None) -> EventGraph:
    from .aggregation import AggregationConfig, aggregate_events

    cfg = aggregation_config or AggregationConfig()
    aggregated_events = aggregate_events(events, cfg)
    graph = build_event_graph(aggregated_events, config)
    graph.model_name = "aggregated_events"
    for source, edges in graph.adjacency.items():
        graph.adjacency[source] = [replace(edge, model="aggregated_events") for edge in edges]
    graph.metadata["aggregated_event_count"] = sum(1 for event in aggregated_events if event.source_events)
    graph.metadata["input_event_count"] = len(events)
    return graph


def _relation_for_entity(entity_type: str, left_field: str, right_field: str) -> Optional[str]:
    if entity_type == "User":
        if left_field == right_field == "user_id":
            return "SAME_USER"
        if left_field == right_field == "target_user_id":
            return "SAME_TARGET_USER"
        return "CROSS_USER_ENTITY"
    return {
        "Session": "SAME_SESSION",
        "IP": "SAME_IP",
        "Client": "SAME_CLIENT",
        "Realm": None,
        "Role": "SAME_ROLE",
        "Resource": "SAME_RESOURCE",
    }.get(entity_type)


def _relation_order() -> Tuple[str, ...]:
    return (
        "SAME_SESSION",
        "SAME_AGGREGATE",
        "CROSS_USER_ENTITY",
        "SAME_USER",
        "SAME_TARGET_USER",
        "SAME_ROLE",
        "SAME_RESOURCE",
        "SAME_IP",
        "SAME_CLIENT",
    )


def _add_pairwise_edges(
    graph: EventGraph,
    sorted_events: Sequence[NormalizedEvent],
    config: WeightConfig,
    allowed_relations: Optional[Set[str]],
    require_context: bool,
) -> None:
    for i, left in enumerate(sorted_events):
        for right in sorted_events[i + 1 :]:
            if right.timestamp <= left.timestamp:
                continue
            if right.timestamp - left.timestamp > config.delta_t:
                break
            relations = detect_context_relations(left, right, allowed_relations)
            relations = tuple(relation for relation in relations if relation != "SAME_REALM")
            if require_context and not relations:
                continue
            if graph.model_name == "event_graph" and not any(
                relation in STRONG_EVENT_GRAPH_RELATIONS for relation in relations
            ):
                continue
            graph.add_edge(edge_weight(left, right, relations, graph.model_name, config, bridge_info=relations))
