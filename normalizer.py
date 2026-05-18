from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from .models import NormalizedEvent, parse_timestamp


FIELD_ALIASES = {
    "event_id": ("event_id", "id", "eventId"),
    "timestamp": ("timestamp", "time", "ts", "event_time"),
    "event_type": ("event_type", "type", "eventType", "operation"),
    "user_id": ("user_id", "userId", "subject", "subject_id", "authDetails.userId"),
    "session_id": ("session_id", "sessionId", "session"),
    "ip_address": ("ip_address", "ipAddress", "ip", "source_ip", "sourceIp"),
    "client_id": ("client_id", "clientId", "client"),
    "realm": ("realm", "realmId"),
    "target_user_id": ("target_user_id", "targetUserId", "target", "target_user", "resourcePath.user"),
    "target_session_id": ("target_session_id", "targetSessionId", "target_session"),
    "target_client_id": ("target_client_id", "targetClientId", "target_client"),
    "target_resource": ("target_resource", "targetResource", "targetResourcePath", "target_resource_path"),
    "resource": ("resource", "resourcePath", "resource_type"),
    "role": ("role", "roleName"),
    "assigned_role": ("assigned_role", "assignedRole", "assignedRoleName"),
    "target_role": ("target_role", "targetRole", "targetRoleName"),
    "result": ("result", "outcome", "status"),
    "error": ("error", "error_code", "errorCode"),
    "details": ("details",),
    "new_ip": ("new_ip", "newIp"),
    "attack_id": ("attack_id", "attackId"),
    "chain_step": ("chain_step", "chainStep"),
}


def _get_nested(raw: Dict[str, Any], path: str) -> Optional[Any]:
    current: Any = raw
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _first(raw: Dict[str, Any], field: str) -> Optional[Any]:
    for alias in FIELD_ALIASES[field]:
        value = _get_nested(raw, alias) if "." in alias else raw.get(alias)
        if value is not None:
            return value
    return None


def normalize_event(raw: Dict[str, Any], fallback_index: int = 0) -> NormalizedEvent:
    event_id = _first(raw, "event_id") or f"e-{fallback_index:06d}"
    timestamp = _first(raw, "timestamp")
    if timestamp is None:
        raise ValueError(f"Event {event_id!r} has no timestamp")
    event_type = _first(raw, "event_type")
    if not event_type:
        raise ValueError(f"Event {event_id!r} has no event_type/type")

    details = _first(raw, "details")
    if not isinstance(details, dict):
        details = {}

    chain_step = _first(raw, "chain_step")
    if chain_step is not None:
        chain_step = int(chain_step)

    result = _first(raw, "result")
    if result is None:
        result = "success" if str(event_type).upper() not in {"LOGIN_ERROR"} else "failure"

    source_events = raw.get("source_events") or raw.get("sourceEvents") or ()
    if isinstance(source_events, str):
        source_events = (source_events,)
    else:
        source_events = tuple(source_events)

    return NormalizedEvent(
        event_id=str(event_id),
        timestamp=parse_timestamp(timestamp),
        event_type=str(event_type).upper(),
        user_id=_to_optional_str(_first(raw, "user_id")),
        session_id=_to_optional_str(_first(raw, "session_id")),
        ip_address=_to_optional_str(_first(raw, "ip_address")),
        client_id=_to_optional_str(_first(raw, "client_id")),
        realm=_to_optional_str(_first(raw, "realm")),
        target_user_id=_to_optional_str(_first(raw, "target_user_id")),
        target_session_id=_to_optional_str(_first(raw, "target_session_id")),
        target_client_id=_to_optional_str(_first(raw, "target_client_id")),
        target_resource=_to_optional_str(_first(raw, "target_resource")),
        resource=_to_optional_str(_first(raw, "resource")),
        role=_to_optional_str(_first(raw, "role")),
        assigned_role=_to_optional_str(_first(raw, "assigned_role")),
        target_role=_to_optional_str(_first(raw, "target_role")),
        result=str(result).lower(),
        error=_to_optional_str(_first(raw, "error")),
        details=details,
        new_ip=_to_optional_bool(_first(raw, "new_ip")),
        attack_id=_to_optional_str(_first(raw, "attack_id")),
        chain_step=chain_step,
        source_events=source_events,
    )


def normalize_events(raw_events: Iterable[Dict[str, Any]]) -> List[NormalizedEvent]:
    events = [normalize_event(raw, idx) for idx, raw in enumerate(raw_events, start=1)]
    return sorted(events, key=lambda event: (event.timestamp, event.event_id))


def _to_optional_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _to_optional_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None
