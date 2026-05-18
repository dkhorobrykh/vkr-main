from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Callable, Iterable, List, Optional, Sequence, Set

from .models import NormalizedEvent


@dataclass(frozen=True)
class AggregationConfig:
    brute_force_min_errors: int = 3
    delta_bf: timedelta = timedelta(minutes=10)
    delta_valid: timedelta = timedelta(minutes=60)
    delta_account: timedelta = timedelta(minutes=60)
    delta_privilege: timedelta = timedelta(minutes=60)
    delta_admin: timedelta = timedelta(minutes=60)


def aggregate_events(events: Sequence[NormalizedEvent], config: AggregationConfig) -> List[NormalizedEvent]:
    ordered = sorted(events, key=lambda e: (e.timestamp, e.event_id))
    event_by_id = {event.event_id: event for event in ordered}
    consumed: Set[str] = set()
    meta: List[NormalizedEvent] = []

    def available() -> List[NormalizedEvent]:
        return [event for event in ordered if event.event_id not in consumed]

    for source_events, event_type in _rule_brute_force_success(available(), config):
        meta.append(_make_meta_event(source_events, event_type, "R1"))
        consumed.update(event.event_id for event in source_events)

    for source_events, event_type in _rule_suspicious_account_use(available(), config):
        meta.append(_make_meta_event(source_events, event_type, "R2"))
        consumed.update(event.event_id for event in source_events)

    for source_events, event_type in _rule_account_manipulation(available(), config):
        meta.append(_make_meta_event(source_events, event_type, "R3"))
        consumed.update(event.event_id for event in source_events)

    for source_events, event_type in _rule_privilege_use_after_change(available(), config):
        meta.append(_make_meta_event(source_events, event_type, "R4"))
        consumed.update(event.event_id for event in source_events)

    for source_events, event_type in _rule_admin_chain_step(available(), config):
        meta.append(_make_meta_event(source_events, event_type, "R5"))
        consumed.update(event.event_id for event in source_events)

    remaining = [event for event in ordered if event.event_id not in consumed]
    return sorted(remaining + meta, key=lambda e: (e.timestamp, e.event_id))


def _rule_brute_force_success(events: Sequence[NormalizedEvent], config: AggregationConfig):
    for success in events:
        if success.type_upper != "LOGIN_SUCCESS":
            continue
        prev_errors = [
            event
            for event in events
            if event.type_upper == "LOGIN_ERROR"
            and event.timestamp < success.timestamp
            and success.timestamp - event.timestamp <= config.delta_bf
            and (
                bool(success.user_id and event.user_id == success.user_id)
                or bool(success.ip_address and event.ip_address == success.ip_address)
            )
        ]
        if len(prev_errors) >= config.brute_force_min_errors:
            yield (prev_errors + [success], "BRUTE_FORCE_SUCCESS")


def _rule_suspicious_account_use(events: Sequence[NormalizedEvent], config: AggregationConfig):
    for login in events:
        if login.type_upper != "LOGIN_SUCCESS" or login.new_ip is not True:
            continue
        follow = [
            event
            for event in events
            if event.timestamp > login.timestamp
            and event.timestamp - login.timestamp <= config.delta_valid
            and event.type_upper in {"RESOURCE_ACCESS", "ADMIN_ACTION"}
            and bool(login.user_id and event.user_id == login.user_id)
        ]
        if follow:
            yield ([login, follow[0]], "SUSPICIOUS_ACCOUNT_USE")


def _rule_account_manipulation(events: Sequence[NormalizedEvent], config: AggregationConfig):
    for change in events:
        if change.type_upper not in {"UPDATE_CREDENTIAL", "USER_UPDATE"}:
            continue
        if not change.target_user_id:
            continue
        candidates = [
            event
            for event in events
            if event.type_upper == "LOGIN_SUCCESS"
            and event.timestamp > change.timestamp
            and event.timestamp - change.timestamp <= config.delta_account
            and event.user_id == change.target_user_id
        ]
        if candidates:
            yield ([change, candidates[0]], "ACCOUNT_MANIPULATION")


def _rule_privilege_use_after_change(events: Sequence[NormalizedEvent], config: AggregationConfig):
    for role_event in events:
        if role_event.type_upper != "ROLE_ASSIGN" or not role_event.target_user_id:
            continue
        follow = [
            event
            for event in events
            if event.type_upper in {"RESOURCE_ACCESS", "ADMIN_ACTION"}
            and event.timestamp > role_event.timestamp
            and event.timestamp - role_event.timestamp <= config.delta_privilege
            and event.user_id == role_event.target_user_id
        ]
        if follow:
            yield ([role_event, follow[0]], "PRIVILEGE_USE_AFTER_CHANGE")


def _rule_admin_chain_step(events: Sequence[NormalizedEvent], config: AggregationConfig):
    admin_types = {"ADMIN_ACTION", "ROLE_ASSIGN", "RESOURCE_ACCESS"}
    used: Set[str] = set()
    candidates = [event for event in events if event.type_upper in admin_types]
    for i, left in enumerate(candidates):
        if left.event_id in used:
            continue
        group = [left]
        for right in candidates[i + 1 :]:
            if right.event_id in used:
                continue
            if right.timestamp <= left.timestamp:
                continue
            if right.timestamp - left.timestamp > config.delta_admin:
                break
            if _admin_related(left, right):
                group.append(right)
        if len(group) >= 2:
            used.update(event.event_id for event in group)
            yield (group, "ADMIN_CHAIN_STEP")


def _admin_related(left: NormalizedEvent, right: NormalizedEvent) -> bool:
    return any(
        [
            bool(left.target_user_id and left.target_user_id == right.target_user_id),
            bool(left.target_user_id and left.target_user_id == right.user_id),
            bool(right.target_user_id and right.target_user_id == left.user_id),
            bool(left.role and left.role == right.role),
            bool(left.resource and left.resource == right.resource),
        ]
    )


def _make_meta_event(source_events: Sequence[NormalizedEvent], event_type: str, rule_id: str) -> NormalizedEvent:
    ordered = sorted(source_events, key=lambda e: (e.timestamp, e.event_id))
    first = ordered[0]
    last = ordered[-1]
    event_id = f"agg-{rule_id.lower()}-" + "-".join(event.event_id for event in ordered)

    def first_value(attr: str) -> Optional[str]:
        for event in ordered:
            value = getattr(event, attr)
            if value:
                return value
        return None

    return NormalizedEvent(
        event_id=event_id,
        timestamp=first.timestamp,
        event_type=event_type,
        user_id=first_value("user_id"),
        session_id=first_value("session_id"),
        ip_address=first_value("ip_address"),
        client_id=first_value("client_id"),
        realm=first_value("realm"),
        target_user_id=first_value("target_user_id"),
        target_session_id=first_value("target_session_id"),
        target_client_id=first_value("target_client_id"),
        target_resource=first_value("target_resource"),
        resource=first_value("resource"),
        role=first_value("role"),
        assigned_role=first_value("assigned_role"),
        target_role=first_value("target_role"),
        result="success" if any(event.result == "success" for event in ordered) else first.result,
        error=None,
        details={
            "aggregation_rule": rule_id,
            "t_start": first.timestamp.isoformat().replace("+00:00", "Z"),
            "t_end": last.timestamp.isoformat().replace("+00:00", "Z"),
            "source_event_types": [event.event_type for event in ordered],
        },
        new_ip=any(event.new_ip is True for event in ordered),
        attack_id=_common_attack_id(ordered),
        chain_step=min((event.chain_step for event in ordered if event.chain_step is not None), default=None),
        source_events=tuple(event.event_id for event in ordered),
    )


def _common_attack_id(events: Sequence[NormalizedEvent]) -> Optional[str]:
    ids = {event.attack_id for event in events if event.attack_id}
    if len(ids) == 1:
        return next(iter(ids))
    return None
