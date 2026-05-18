from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence

from .io_utils import write_json


@dataclass(frozen=True)
class GeneratorConfig:
    normal_events: int = 200
    attacks: int = 3
    users: int = 50
    admins: int = 5
    start_time: datetime = datetime(2026, 4, 1, 0, 0, 0, tzinfo=timezone.utc)
    duration_hours: float = 24.0
    seed: int = 42
    realm: str = "demo"
    clients: Sequence[str] = ("web-app", "admin-console", "mobile-app", "api-gateway")
    resources: Sequence[str] = ("profile", "orders", "payments", "admin-panel", "reports", "user-management")
    roles: Sequence[str] = ("user", "auditor", "manager", "realm-admin")


SCENARIO_CATALOG: Dict[str, Dict[str, Any]] = {
    "credential_stuffing_privilege_escalation": {
        "name": "Подбор учетных данных с последующим повышением привилегий",
        "description": (
            "Несколько LOGIN_ERROR по одному пользователю и IP, затем LOGIN_SUCCESS, "
            "создание активности в сессии, назначение роли и обращение к административному ресурсу."
        ),
        "event_sequence": [
            "LOGIN_ERROR",
            "LOGIN_ERROR",
            "LOGIN_ERROR",
            "LOGIN_SUCCESS",
            "REFRESH_TOKEN",
            "ROLE_ASSIGN",
            "RESOURCE_ACCESS",
        ],
        "expected_context": ["SAME_USER", "SAME_IP", "SAME_SESSION", "SAME_ROLE", "SAME_RESOURCE"],
    },
    "account_takeover_credential_change": {
        "name": "Захват учетной записи с изменением учетных данных",
        "description": (
            "Успешный вход с нового IP, изменение учетных данных, активность в той же сессии "
            "и доступ к чувствительному ресурсу."
        ),
        "event_sequence": [
            "LOGIN_SUCCESS",
            "UPDATE_CREDENTIAL",
            "REFRESH_TOKEN",
            "RESOURCE_ACCESS",
        ],
        "expected_context": ["SAME_USER", "SAME_IP", "SAME_SESSION", "SAME_RESOURCE"],
    },
    "admin_role_abuse": {
        "name": "Злоупотребление административными правами через назначение роли",
        "description": (
            "Административное действие и ROLE_ASSIGN целевому пользователю, после чего целевой "
            "пользователь входит в систему и обращается к административному ресурсу."
        ),
        "event_sequence": [
            "ADMIN_ACTION",
            "ROLE_ASSIGN",
            "LOGIN_SUCCESS",
            "RESOURCE_ACCESS",
        ],
        "expected_context": ["CROSS_USER_ENTITY", "SAME_ROLE", "SAME_RESOURCE", "SAME_REALM"],
    },
    "distributed_password_spray": {
        "name": "Password spray по нескольким учетным записям с успешным входом",
        "description": (
            "Серия неуспешных входов с одного IP по нескольким пользователям, затем успешный вход "
            "под одним из них и обращение к ресурсу."
        ),
        "event_sequence": [
            "LOGIN_ERROR",
            "LOGIN_ERROR",
            "LOGIN_ERROR",
            "LOGIN_ERROR",
            "LOGIN_SUCCESS",
            "RESOURCE_ACCESS",
        ],
        "expected_context": ["SAME_IP", "SAME_USER", "SAME_SESSION", "SAME_RESOURCE"],
    },
}


def scenario_catalog_json() -> Dict[str, Any]:
    return {
        "description": "Каталог сценариев атак, используемых генератором синтетического IAM-датасета.",
        "scenarios": SCENARIO_CATALOG,
    }


def save_scenario_catalog(path: str | Path) -> None:
    write_json(path, scenario_catalog_json())


def generate_dataset(
    config: GeneratorConfig,
    scenario_names: Sequence[str] | None = None,
    include_metadata: bool = True,
) -> Dict[str, Any] | List[Dict[str, Any]]:
    rng = random.Random(config.seed)
    scenario_names = list(scenario_names or SCENARIO_CATALOG.keys())
    unknown = [name for name in scenario_names if name not in SCENARIO_CATALOG]
    if unknown:
        raise ValueError(f"Unknown attack scenarios: {', '.join(unknown)}")

    users = [f"user_{idx:03d}" for idx in range(1, config.users + 1)]
    admins = [f"admin_{idx:02d}" for idx in range(1, max(1, config.admins) + 1)]
    normal_ips = [f"10.{rng.randint(1, 20)}.{rng.randint(0, 255)}.{rng.randint(2, 254)}" for _ in range(max(20, config.users * 2))]
    malicious_ips = [f"203.0.113.{idx}" for idx in range(10, 10 + max(10, config.attacks * 3))]

    events: List[Dict[str, Any]] = []
    event_counter = 1

    def next_id(prefix: str = "e") -> str:
        nonlocal event_counter
        value = f"{prefix}-{event_counter:06d}"
        event_counter += 1
        return value

    total_seconds = max(1, int(config.duration_hours * 3600))
    user_sessions: Dict[str, str] = {}
    for _ in range(config.normal_events):
        ts = config.start_time + timedelta(seconds=rng.randint(0, total_seconds))
        user = rng.choice(users)
        ip = rng.choice(normal_ips)
        client = rng.choice(config.clients)
        resource = rng.choice(config.resources)
        event_type = _weighted_choice(
            rng,
            [
                ("LOGIN_SUCCESS", 0.28),
                ("REFRESH_TOKEN", 0.20),
                ("RESOURCE_ACCESS", 0.30),
                ("LOGIN_ERROR", 0.12),
                ("SESSION_CREATE", 0.05),
                ("ADMIN_ACTION", 0.025),
                ("ROLE_ASSIGN", 0.015),
                ("USER_UPDATE", 0.01),
            ],
        )
        if event_type in {"LOGIN_SUCCESS", "SESSION_CREATE"} or user not in user_sessions or rng.random() < 0.08:
            user_sessions[user] = f"s-{user}-{rng.randint(1000, 9999)}"
        session = user_sessions.get(user)
        is_failure = event_type == "LOGIN_ERROR"
        actor = rng.choice(admins) if event_type in {"ADMIN_ACTION", "ROLE_ASSIGN", "USER_UPDATE"} else user
        target = rng.choice(users) if event_type in {"ROLE_ASSIGN", "USER_UPDATE"} else None
        role = rng.choice(["user", "auditor", "manager"]) if event_type == "ROLE_ASSIGN" else None
        if event_type == "ADMIN_ACTION":
            resource = rng.choice(["admin-panel", "user-management", "reports"])
        events.append(
            _event(
                event_id=next_id(),
                timestamp=ts,
                event_type=event_type,
                user_id=actor,
                session_id=session if actor == user else f"s-{actor}-{rng.randint(1000, 9999)}",
                ip_address=ip,
                client_id=client,
                realm=config.realm,
                target_user_id=target,
                resource=resource,
                role=role,
                result="failure" if is_failure else "success",
                error="invalid_user_credentials" if is_failure else None,
                new_ip=False,
                details={"synthetic": True, "background": True},
            )
        )

    attack_summaries: List[Dict[str, Any]] = []
    used_scenarios: List[str] = []
    for attack_index in range(1, config.attacks + 1):
        scenario = scenario_names[(attack_index - 1) % len(scenario_names)]
        used_scenarios.append(scenario)
        injector = _SCENARIO_INJECTORS[scenario]
        chain_start = config.start_time + timedelta(seconds=rng.randint(0, max(1, total_seconds - 1800)))
        attack_id = f"attack_{attack_index:03d}_{scenario}"
        attack_events = injector(
            rng=rng,
            config=config,
            users=users,
            admins=admins,
            malicious_ip=rng.choice(malicious_ips),
            start_time=chain_start,
            attack_id=attack_id,
            next_id=next_id,
        )
        events.extend(attack_events)
        attack_summaries.append(
            {
                "attack_id": attack_id,
                "scenario": scenario,
                "name": SCENARIO_CATALOG[scenario]["name"],
                "event_ids": [event["event_id"] for event in sorted(attack_events, key=lambda e: e["chain_step"])],
                "event_types": [event["event_type"] for event in sorted(attack_events, key=lambda e: e["chain_step"])],
            }
        )

    events.sort(key=lambda item: (item["timestamp"], item["event_id"]))
    if not include_metadata:
        return events
    return {
        "metadata": {
            "generated_by": "attack_chain.dataset_generator",
            "seed": config.seed,
            "normal_events_requested": config.normal_events,
            "attack_count_requested": config.attacks,
            "total_events": len(events),
            "users": config.users,
            "admins": config.admins,
            "duration_hours": config.duration_hours,
            "scenario_catalog": "data/attack_scenarios.json",
            "scenarios_used": used_scenarios,
            "attacks": attack_summaries,
        },
        "attack_scenarios": {name: SCENARIO_CATALOG[name] for name in sorted(set(used_scenarios))},
        "events": events,
    }


def generate_dataset_file(
    output_path: str | Path,
    config: GeneratorConfig,
    scenario_names: Sequence[str] | None = None,
    catalog_path: str | Path | None = None,
) -> Dict[str, Any] | List[Dict[str, Any]]:
    payload = generate_dataset(config, scenario_names=scenario_names, include_metadata=True)
    write_json(output_path, payload)
    if catalog_path:
        save_scenario_catalog(catalog_path)
    return payload


def _event(
    *,
    event_id: str,
    timestamp: datetime,
    event_type: str,
    user_id: str | None,
    session_id: str | None,
    ip_address: str | None,
    client_id: str | None,
    realm: str,
    result: str,
    target_user_id: str | None = None,
    resource: str | None = None,
    role: str | None = None,
    error: str | None = None,
    new_ip: bool | None = None,
    details: Dict[str, Any] | None = None,
    attack_id: str | None = None,
    chain_step: int | None = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "event_id": event_id,
        "timestamp": timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "event_type": event_type,
        "user_id": user_id,
        "session_id": session_id,
        "ip_address": ip_address,
        "client_id": client_id,
        "realm": realm,
        "target_user_id": target_user_id,
        "resource": resource,
        "role": role,
        "result": result,
        "error": error,
        "new_ip": new_ip,
        "details": details or {"synthetic": True},
    }
    if attack_id:
        payload["attack_id"] = attack_id
    if chain_step is not None:
        payload["chain_step"] = chain_step
    return payload


def _credential_stuffing_privilege_escalation(
    *,
    rng: random.Random,
    config: GeneratorConfig,
    users: Sequence[str],
    admins: Sequence[str],
    malicious_ip: str,
    start_time: datetime,
    attack_id: str,
    next_id: Callable[[], str],
) -> List[Dict[str, Any]]:
    user = rng.choice(users)
    session = f"atk-s-{attack_id}-main"
    role = "realm-admin"
    events: List[Dict[str, Any]] = []
    offsets = [0, 60, 120, 240, 300, 480, 600]
    types = ["LOGIN_ERROR", "LOGIN_ERROR", "LOGIN_ERROR", "LOGIN_SUCCESS", "REFRESH_TOKEN", "ROLE_ASSIGN", "RESOURCE_ACCESS"]
    for idx, (offset, event_type) in enumerate(zip(offsets, types), start=1):
        is_failure = event_type == "LOGIN_ERROR"
        events.append(
            _event(
                event_id=next_id(),
                timestamp=start_time + timedelta(seconds=offset),
                event_type=event_type,
                user_id=user,
                session_id=None if is_failure else session,
                ip_address=malicious_ip,
                client_id="web-app" if idx < 6 else "admin-console",
                realm=config.realm,
                target_user_id=user if event_type == "ROLE_ASSIGN" else None,
                resource="admin-panel" if event_type == "RESOURCE_ACCESS" else None,
                role=role if event_type in {"ROLE_ASSIGN", "RESOURCE_ACCESS"} else None,
                result="failure" if is_failure else "success",
                error="invalid_user_credentials" if is_failure else None,
                new_ip=(event_type == "LOGIN_SUCCESS"),
                details={"synthetic": True, "scenario": "credential_stuffing_privilege_escalation"},
                attack_id=attack_id,
                chain_step=idx,
            )
        )
    return events


def _account_takeover_credential_change(
    *,
    rng: random.Random,
    config: GeneratorConfig,
    users: Sequence[str],
    admins: Sequence[str],
    malicious_ip: str,
    start_time: datetime,
    attack_id: str,
    next_id: Callable[[], str],
) -> List[Dict[str, Any]]:
    user = rng.choice(users)
    session = f"atk-s-{attack_id}-takeover"
    offsets = [0, 180, 300, 420]
    types = ["LOGIN_SUCCESS", "UPDATE_CREDENTIAL", "REFRESH_TOKEN", "RESOURCE_ACCESS"]
    resources = [None, "account", None, "payments"]
    events = []
    for idx, (offset, event_type, resource) in enumerate(zip(offsets, types, resources), start=1):
        events.append(
            _event(
                event_id=next_id(),
                timestamp=start_time + timedelta(seconds=offset),
                event_type=event_type,
                user_id=user,
                session_id=session,
                ip_address=malicious_ip,
                client_id="web-app",
                realm=config.realm,
                resource=resource,
                result="success",
                new_ip=(idx == 1),
                details={"synthetic": True, "scenario": "account_takeover_credential_change"},
                attack_id=attack_id,
                chain_step=idx,
            )
        )
    return events


def _admin_role_abuse(
    *,
    rng: random.Random,
    config: GeneratorConfig,
    users: Sequence[str],
    admins: Sequence[str],
    malicious_ip: str,
    start_time: datetime,
    attack_id: str,
    next_id: Callable[[], str],
) -> List[Dict[str, Any]]:
    admin = rng.choice(admins)
    target = rng.choice(users)
    admin_session = f"atk-s-{attack_id}-admin"
    target_session = f"atk-s-{attack_id}-target"
    role = "realm-admin"
    specs = [
        (0, "ADMIN_ACTION", admin, admin_session, target, "user-management", None),
        (90, "ROLE_ASSIGN", admin, admin_session, target, "user-management", role),
        (240, "LOGIN_SUCCESS", target, target_session, None, None, None),
        (360, "RESOURCE_ACCESS", target, target_session, None, "admin-panel", role),
    ]
    events = []
    for idx, (offset, event_type, actor, session, target_user, resource, role_value) in enumerate(specs, start=1):
        events.append(
            _event(
                event_id=next_id(),
                timestamp=start_time + timedelta(seconds=offset),
                event_type=event_type,
                user_id=actor,
                session_id=session,
                ip_address=malicious_ip,
                client_id="admin-console",
                realm=config.realm,
                target_user_id=target_user,
                resource=resource,
                role=role_value,
                result="success",
                new_ip=(event_type == "LOGIN_SUCCESS"),
                details={"synthetic": True, "scenario": "admin_role_abuse"},
                attack_id=attack_id,
                chain_step=idx,
            )
        )
    return events


def _distributed_password_spray(
    *,
    rng: random.Random,
    config: GeneratorConfig,
    users: Sequence[str],
    admins: Sequence[str],
    malicious_ip: str,
    start_time: datetime,
    attack_id: str,
    next_id: Callable[[], str],
) -> List[Dict[str, Any]]:
    sampled = rng.sample(list(users), k=min(4, len(users)))
    compromised = rng.choice(sampled)
    session = f"atk-s-{attack_id}-spray"
    events: List[Dict[str, Any]] = []
    step = 1
    for idx, user in enumerate(sampled):
        events.append(
            _event(
                event_id=next_id(),
                timestamp=start_time + timedelta(seconds=idx * 45),
                event_type="LOGIN_ERROR",
                user_id=user,
                session_id=None,
                ip_address=malicious_ip,
                client_id="web-app",
                realm=config.realm,
                result="failure",
                error="invalid_user_credentials",
                new_ip=False,
                details={"synthetic": True, "scenario": "distributed_password_spray"},
                attack_id=attack_id,
                chain_step=step,
            )
        )
        step += 1
    events.append(
        _event(
            event_id=next_id(),
            timestamp=start_time + timedelta(seconds=240),
            event_type="LOGIN_SUCCESS",
            user_id=compromised,
            session_id=session,
            ip_address=malicious_ip,
            client_id="web-app",
            realm=config.realm,
            result="success",
            new_ip=True,
            details={"synthetic": True, "scenario": "distributed_password_spray"},
            attack_id=attack_id,
            chain_step=step,
        )
    )
    step += 1
    events.append(
        _event(
            event_id=next_id(),
            timestamp=start_time + timedelta(seconds=360),
            event_type="RESOURCE_ACCESS",
            user_id=compromised,
            session_id=session,
            ip_address=malicious_ip,
            client_id="web-app",
            realm=config.realm,
            resource="reports",
            result="success",
            new_ip=None,
            details={"synthetic": True, "scenario": "distributed_password_spray"},
            attack_id=attack_id,
            chain_step=step,
        )
    )
    return events


_SCENARIO_INJECTORS: Dict[str, Callable[..., List[Dict[str, Any]]]] = {
    "credential_stuffing_privilege_escalation": _credential_stuffing_privilege_escalation,
    "account_takeover_credential_change": _account_takeover_credential_change,
    "admin_role_abuse": _admin_role_abuse,
    "distributed_password_spray": _distributed_password_spray,
}


def _weighted_choice(rng: random.Random, weighted_values: Sequence[tuple[str, float]]) -> str:
    total = sum(weight for _, weight in weighted_values)
    threshold = rng.random() * total
    cumulative = 0.0
    for value, weight in weighted_values:
        cumulative += weight
        if cumulative >= threshold:
            return value
    return weighted_values[-1][0]
