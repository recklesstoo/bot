"""Alerta entrante (webhook de TradingView). Se valida todo antes de que nada llegue al motor de riesgo."""
from __future__ import annotations

import hmac
import json
import time
from dataclasses import dataclass
from typing import Optional

from lab import POINT_VALUE

MAX_AGE_S = 60.0


class BadSignal(Exception):
    pass


@dataclass(frozen=True)
class Signal:
    alert_id: str
    symbol: str
    side: str            # "long" | "short"
    entry: float         # precio de referencia de la señal (la ejecución real puede diferir)
    stop: float          # obligatorio
    target: Optional[float]
    strategy: str
    ts: float            # epoch segundos

    @property
    def r_pts(self) -> float:
        return abs(self.entry - self.stop)


def parse(raw: bytes | str, secret: str, *, now: Optional[float] = None, max_age_s: float = MAX_AGE_S) -> Signal:
    if not secret:
        raise BadSignal("el puente no tiene secreto configurado")
    try:
        d = json.loads(raw)
    except Exception as e:
        raise BadSignal(f"JSON inválido: {e}")
    if not isinstance(d, dict):
        raise BadSignal("la alerta debe ser un objeto JSON")
    if not hmac.compare_digest(str(d.get("secret", "")), secret):
        raise BadSignal("secreto incorrecto")
    try:
        sym = str(d["symbol"]).upper().lstrip("/")
        side = str(d["side"]).lower()
        entry, stop = float(d["entry"]), float(d["stop"])
        ts = float(d["ts"])
        alert_id = str(d["id"])
    except (KeyError, ValueError, TypeError) as e:
        raise BadSignal(f"campo ausente o inválido: {e}")
    target = d.get("target")
    target = float(target) if target not in (None, "") else None
    if sym not in POINT_VALUE:
        raise BadSignal(f"instrumento no autorizado: {sym}")
    if side not in ("long", "short"):
        raise BadSignal("side debe ser long o short")
    if not alert_id:
        raise BadSignal("id vacío")
    if (side == "long" and stop >= entry) or (side == "short" and stop <= entry):
        raise BadSignal("el stop debe estar del lado de la pérdida")
    if target is not None and ((side == "long" and target <= entry) or (side == "short" and target >= entry)):
        raise BadSignal("el objetivo debe estar del lado del beneficio")
    t = time.time() if now is None else now
    if abs(t - ts) > max_age_s:
        raise BadSignal("alerta obsoleta")
    return Signal(alert_id, sym, side, entry, stop, target, str(d.get("strategy", "")), ts)
