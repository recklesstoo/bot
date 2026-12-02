"""Calendario económico cargado desde un archivo. Si el archivo no cubre la fecha, el veredicto es None (no verificado)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Event:
    ts: datetime
    name: str
    impact: str   # "high" | "medium" | "low"


def _dt(s: str) -> datetime:
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError(f"fecha sin zona horaria: {s}")
    return d.astimezone(timezone.utc)


class EconomicCalendar:
    def __init__(self, events: list[Event], covered_from: datetime, covered_to: datetime):
        self.events, self.covered_from, self.covered_to = sorted(events, key=lambda e: e.ts), covered_from, covered_to

    @classmethod
    def load(cls, path: str | Path) -> "EconomicCalendar":
        d = json.loads(Path(path).read_text())
        ev = [Event(_dt(e["ts"]), e["name"], e["impact"]) for e in d["events"]]
        return cls(ev, _dt(d["covered_from"]), _dt(d["covered_to"]))

    def covers(self, ts: datetime) -> bool:
        return self.covered_from <= ts <= self.covered_to

    def blocking_event(self, ts: datetime, before_min: float = 30, after_min: float = 15) -> Optional[Event]:
        for e in self.events:
            if e.impact == "high" and e.ts - timedelta(minutes=before_min) <= ts <= e.ts + timedelta(minutes=after_min):
                return e
        return None

    def verdict(self, ts: datetime) -> Optional[bool]:
        """True = despejado, False = evento de alto impacto cerca, None = el calendario no cubre esa fecha."""
        if not self.covers(ts):
            return None
        return self.blocking_event(ts) is None
