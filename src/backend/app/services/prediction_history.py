from __future__ import annotations

from datetime import datetime
from typing import Any

from app.utils.json_store import JsonStore


class PredictionHistory:
    def __init__(self, store: JsonStore) -> None:
        self._store = store

    def add_entry(self, payload: dict[str, Any]) -> None:
        data = self._store.all()
        entries = data.get("entries", [])
        entries.append({"timestamp": datetime.utcnow().isoformat() + "Z", **payload})
        self._store.set("entries", entries[-100:])

    def list_entries(self) -> list[dict[str, Any]]:
        data = self._store.all()
        return data.get("entries", [])

