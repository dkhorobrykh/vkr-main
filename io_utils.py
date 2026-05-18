from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .normalizer import normalize_events


def load_raw_events(path: str | Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if isinstance(payload, dict):
        if "events" in payload and isinstance(payload["events"], list):
            return payload["events"]
        raise ValueError("JSON object must contain an 'events' list")
    if isinstance(payload, list):
        return payload
    raise ValueError("Input JSON must be a list of events or an object with an 'events' list")


def load_events(path: str | Path):
    return normalize_events(load_raw_events(path))


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    if path.parent and str(path.parent) != ".":
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
