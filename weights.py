from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Dict, Optional, Sequence, Set, Tuple

from .models import Edge, NormalizedEvent


CONTEXT_WEIGHTS: Dict[str, float] = {
    "SAME_SESSION": 1.0,
    "SAME_AGGREGATE": 1.0,
    "CROSS_USER_ENTITY": 0.9,
    "SAME_USER": 0.8,
    "SAME_TARGET_USER": 0.8,
    "SAME_ROLE": 0.7,
    "SAME_RESOURCE": 0.6,
    "SAME_IP": 0.5,
    "SAME_CLIENT": 0.4,
    "SAME_REALM": 0.0,
}

AGGREGATED_TYPES = {
    "BRUTE_FORCE_SUCCESS",
    "SUSPICIOUS_ACCOUNT_USE",
    "ACCOUNT_MANIPULATION",
    "ACCOUNT_MANIPULATION_CHAIN",
    "PRIVILEGE_USE_AFTER_CHANGE",
    "ADMIN_CHAIN_STEP",
}

EVENT_CLASSES: Dict[str, str] = {
    "LOGIN_ERROR": "AUTH_FAIL",
    "LOGIN_SUCCESS": "AUTH_SUCCESS",
    "REFRESH_TOKEN": "SESSION_ACTIVITY",
    "SESSION_CREATE": "SESSION_ACTIVITY",
    "USER_CREATE": "ACCOUNT_CHANGE",
    "USER_UPDATE": "ACCOUNT_CHANGE",
    "UPDATE_CREDENTIAL": "ACCOUNT_CHANGE",
    "ROLE_ASSIGN": "PRIVILEGE_CHANGE",
    "ROLE_REMOVE": "PRIVILEGE_CHANGE",
    "RESOURCE_ACCESS": "RESOURCE_USE",
    "ADMIN_ACTION": "ADMIN_ACTIVITY",
    **{event_type: "AGGREGATED_STEP" for event_type in AGGREGATED_TYPES},
}

START_EVENT_TYPES = {
    "LOGIN_ERROR",
    "LOGIN_SUCCESS",
    "BRUTE_FORCE_SUCCESS",
    "UPDATE_CREDENTIAL",
    "USER_CREATE",
    "ROLE_ASSIGN",
    "SUSPICIOUS_ACCOUNT_USE",
    "ACCOUNT_MANIPULATION_CHAIN",
    "ACCOUNT_MANIPULATION",
}


@dataclass(frozen=True)
class WeightConfig:
    delta_t: timedelta = timedelta(minutes=60)
    alpha: float = 0.3
    beta: float = 0.4
    gamma: float = 0.3
    mu: float = 0.7
    context_weights: Dict[str, float] = field(default_factory=lambda: dict(CONTEXT_WEIGHTS))


def _field_values(event: NormalizedEvent, fields: Sequence[str]) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for field in fields:
        value = getattr(event, field, None)
        if value:
            values[field] = value
    return values


def _role_values(event: NormalizedEvent) -> Dict[str, str]:
    return _field_values(event, ("role", "assigned_role", "target_role"))


def _resource_values(event: NormalizedEvent) -> Dict[str, str]:
    return _field_values(event, ("resource", "target_resource"))


def _user_values(event: NormalizedEvent) -> Dict[str, str]:
    return _field_values(event, ("user_id", "target_user_id"))


def _common_value(left_values: Dict[str, str], right_values: Dict[str, str]) -> Optional[Tuple[str, str, str]]:
    for lf, lv in left_values.items():
        for rf, rv in right_values.items():
            if lv == rv:
                return lf, rf, lv
    return None


def detect_context_relations(
    left: NormalizedEvent,
    right: NormalizedEvent,
    allowed_relations: Optional[Set[str]] = None,
) -> Tuple[str, ...]:
    relations = []

    def add(name: str, condition: bool) -> None:
        if condition and (allowed_relations is None or name in allowed_relations):
            relations.append(name)

    add("SAME_SESSION", bool(left.session_id and left.session_id == right.session_id))
    add(
        "SAME_AGGREGATE",
        bool(set(left.source_events or ()).intersection(right.source_events or ())),
    )

    user_match = _common_value(_user_values(left), _user_values(right))
    add("SAME_USER", bool(left.user_id and left.user_id == right.user_id))
    add("SAME_TARGET_USER", bool(left.target_user_id and left.target_user_id == right.target_user_id))
    add(
        "CROSS_USER_ENTITY",
        bool(user_match and not (user_match[0] == "user_id" and user_match[1] == "user_id")),
    )

    add("SAME_ROLE", bool(_common_value(_role_values(left), _role_values(right))))
    add("SAME_RESOURCE", bool(_common_value(_resource_values(left), _resource_values(right))))
    add("SAME_IP", bool(left.ip_address and left.ip_address == right.ip_address))
    add("SAME_CLIENT", bool(left.client_id and left.client_id == right.client_id))
    add("SAME_REALM", bool(left.realm and left.realm == right.realm))
    return tuple(relations)


def time_score(left: NormalizedEvent, right: NormalizedEvent, delta_t: timedelta) -> float:
    delta_seconds = (right.timestamp - left.timestamp).total_seconds()
    max_seconds = delta_t.total_seconds()
    if delta_seconds <= 0 or max_seconds <= 0 or delta_seconds > max_seconds:
        return 0.0
    return max(0.0, min(1.0, 1.0 - delta_seconds / max_seconds))


def context_score(relations: Sequence[str], config: WeightConfig) -> float:
    return min(1.0, sum(config.context_weights.get(relation, 0.0) for relation in relations))


def event_class(event: NormalizedEvent) -> str:
    return EVENT_CLASSES.get(event.type_upper, "OTHER")


def semantic_score(left: NormalizedEvent, right: NormalizedEvent) -> float:
    src = event_class(left)
    dst = event_class(right)
    pair = (src, dst)

    key_transitions = {
        ("AUTH_FAIL", "AUTH_SUCCESS"),
        ("PRIVILEGE_CHANGE", "RESOURCE_USE"),
        ("ACCOUNT_CHANGE", "AUTH_SUCCESS"),
    }
    strong_continuations = {
        ("AUTH_SUCCESS", "RESOURCE_USE"),
        ("AUTH_SUCCESS", "ADMIN_ACTIVITY"),
        ("ADMIN_ACTIVITY", "PRIVILEGE_CHANGE"),
        ("AGGREGATED_STEP", "RESOURCE_USE"),
    }
    accumulation = {("AUTH_FAIL", "AUTH_FAIL")}
    technical = {
        ("AUTH_SUCCESS", "SESSION_ACTIVITY"),
        ("SESSION_ACTIVITY", "RESOURCE_USE"),
    }

    if pair in key_transitions:
        return 0.8
    if pair in strong_continuations:
        return 0.6
    if pair in accumulation:
        return 0.4
    if pair in technical:
        return 0.2
    return 0.1


def edge_weight(
    left: NormalizedEvent,
    right: NormalizedEvent,
    relations: Sequence[str],
    model_name: str,
    config: WeightConfig,
    bridge_info: Optional[Sequence[str]] = None,
) -> Edge:
    wt = time_score(left, right, config.delta_t)
    wc = context_score(relations, config)
    ws = semantic_score(left, right)
    total = config.alpha * wt + config.beta * wc + config.gamma * ws
    return Edge(
        source=left.event_id,
        target=right.event_id,
        weight=max(0.0, min(1.0, total)),
        w_time=wt,
        w_context=wc,
        w_semantic=ws,
        relations=tuple(relations),
        bridge_info=tuple(bridge_info or ()),
        model=model_name,
    )


def event_significance(event: NormalizedEvent) -> float:
    event_type = event.type_upper
    if event_type in AGGREGATED_TYPES:
        return 1.0
    if event_type in {"ROLE_ASSIGN", "UPDATE_CREDENTIAL"}:
        return 0.8
    if event_type in {"RESOURCE_ACCESS", "ADMIN_ACTION"}:
        return 0.6
    if event_type in {"LOGIN_SUCCESS", "LOGIN_ERROR", "REFRESH_TOKEN"}:
        return 0.4
    return 0.2
