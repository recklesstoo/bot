"""Conciliación de posiciones y latido. Ante la duda, se suspenden las entradas."""
from __future__ import annotations

from typing import Optional


def reconcile(local: dict[str, int], broker: dict[str, int]) -> list[str]:
    """Posiciones netas con signo por símbolo (+largo, -corto). Devuelve las discrepancias."""
    out = []
    for sym in sorted(set(local) | set(broker)):
        a, b = local.get(sym, 0), broker.get(sym, 0)
        if a != b:
            out.append(f"{sym}: local {a:+d} vs broker {b:+d}")
    return out


class Heartbeat:
    def __init__(self, timeout_s: float = 10.0):
        self.timeout_s, self.last = timeout_s, None   # type: float, Optional[float]

    def beat(self, now: float) -> None:
        self.last = now

    def alive(self, now: float) -> bool:
        return self.last is not None and now - self.last <= self.timeout_s
