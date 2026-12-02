"""Ventanas operativas. Índices en hora de Nueva York (con horario de verano automático); oro en hora de Panamá (UTC-5, sin DST)."""
from __future__ import annotations

from datetime import datetime, time, timezone
from typing import Optional
from zoneinfo import ZoneInfo

NY, PA = ZoneInfo("America/New_York"), ZoneInfo("America/Panama")
EQUITY = {"MNQ", "NQ", "MES", "ES"}
GOLD = {"MGC", "GC"}
_WINDOWS = {"equity": (NY, [(time(9, 30), time(11, 0)), (time(14, 0), time(16, 0))]),
            "gold": (PA, [(time(19, 0), time(20, 30))])}


def _group(symbol: str) -> str:
    if symbol in EQUITY:
        return "equity"
    if symbol in GOLD:
        return "gold"
    raise ValueError(f"instrumento no autorizado: {symbol}")


def window_end(symbol: str, ts: datetime) -> Optional[datetime]:
    """Fin (UTC) de la ventana que contiene ts, o None si ts está fuera de toda ventana."""
    if ts.tzinfo is None:
        raise ValueError("ts debe llevar zona horaria")
    tz, wins = _WINDOWS[_group(symbol)]
    loc = ts.astimezone(tz)
    for a, b in wins:
        if a <= loc.time() < b:
            return datetime.combine(loc.date(), b, tzinfo=tz).astimezone(timezone.utc)
    return None


def in_window(symbol: str, ts: datetime) -> bool:
    return window_end(symbol, ts) is not None


def minutes_left(symbol: str, ts: datetime) -> float:
    end = window_end(symbol, ts)
    return 0.0 if end is None else (end - ts.astimezone(timezone.utc)).total_seconds() / 60.0
