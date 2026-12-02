"""Bucle de decisión: ventana -> régimen -> estrategias elegibles -> nota -> riesgo -> puente. Registra TODO.

Por construcción, hoy no puede abrir operaciones: la nota solo dispone de 45 de 100 puntos de información (faltan
order flow real, liquidez y contexto multitemporal, aún sin implementar), y el umbral exige al menos 60.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Callable, Optional

import pandas as pd

from bridge.engine import Bridge
from fund.modes import Mode, ModeMachine

from .econ import EconomicCalendar
from .orderflow import approx_from_ohlcv, is_real
from .regime import Regime, classify
from .registry import Registry
from .score import score
from .sessions import in_window, minutes_left
from .store import Store

Detector = Callable[[pd.DataFrame], Optional[dict]]   # -> {"side","entry","stop","target"} o None


class Agent:
    def __init__(self, registry: Registry, calendar: Optional[EconomicCalendar], bridge: Bridge, store: Store,
                 machine: ModeMachine, secret: str, detectors: Optional[dict[str, Detector]] = None):
        self.registry, self.calendar, self.bridge, self.store = registry, calendar, bridge, store
        self.machine, self.secret, self.detectors = machine, secret, detectors or {}

    def _log(self, now: datetime, symbol: str, regime: str, strategy: str, sc: Optional[float], verdict: str, why: list[str]) -> dict:
        self.store.decision(now.isoformat(), symbol, regime, strategy, sc, verdict, why)
        return {"symbol": symbol, "regime": regime, "strategy": strategy, "score": sc, "verdict": verdict, "reasons": why}

    def on_bar(self, symbol: str, df: pd.DataFrame, now: datetime) -> list[dict]:
        now = now.astimezone(timezone.utc)
        if not in_window(symbol, now):
            return [self._log(now, symbol, "-", "-", None, "descartada", ["fuera de la ventana operativa"])]
        regime, feat = classify(df)
        if regime in (Regime.UNKNOWN, Regime.ERRATIC):
            return [self._log(now, symbol, regime.value, "-", None, "descartada", [f"régimen {regime.value}: no se opera"])]
        cal = self.calendar.verdict(now) if self.calendar else None
        self.bridge.calendar_checked = cal is True
        flow_real = is_real(approx_from_ohlcv(df.iloc[-5:]))      # siempre False: solo hay aproximaciones
        out = []
        elig = self.registry.eligible(symbol=symbol, regime=regime.value, mode=self.machine.mode, order_flow_real=flow_real)
        if not elig:
            return [self._log(now, symbol, regime.value, "-", None, "descartada", ["ninguna estrategia elegible para este modo y régimen"])]
        for e in elig:
            det = self.detectors.get(e.key)
            sig = det(df) if det else None
            if sig is None:
                out.append(self._log(now, symbol, regime.value, e.key, None, "sin_señal", ["sin condiciones de entrada"]))
                continue
            r = abs(sig["entry"] - sig["stop"])
            rr = abs(sig["target"] - sig["entry"]) / r if sig.get("target") and r > 0 else None
            comps = {
                "structure": 1.0 if (sig["side"] == "long") == (regime == Regime.TREND_UP) and regime in (Regime.TREND_UP, Regime.TREND_DOWN) else 0.3,
                "order_flow": None, "liquidity": None, "mtf_context": None,   # sin implementar / sin datos reales
                "volatility": 1.0 if 0.8 <= feat["atr_ratio"] <= 1.3 else 0.4,
                "risk_reward": None if rr is None else min(rr / 3.0, 1.0),
                "session_macro": None if cal is None else (1.0 if cal and minutes_left(symbol, now) > 10 else 0.0),
            }
            sc = score(comps)
            if not sc.passes:
                out.append(self._log(now, symbol, regime.value, e.key, sc.normalized, "descartada", [sc.reason]))
                continue
            if self.machine.mode != Mode.PAPER:
                out.append(self._log(now, symbol, regime.value, e.key, sc.normalized, "observada", ["modo sin ejecución"]))
                continue
            raw = json.dumps({"secret": self.secret, "id": f"{symbol}-{e.key}-{int(now.timestamp())}", "symbol": symbol,
                              "side": sig["side"], "entry": sig["entry"], "stop": sig["stop"], "target": sig.get("target"),
                              "ts": now.timestamp(), "strategy": e.key})
            res = self.bridge.handle(raw, now=now.timestamp())
            out.append(self._log(now, symbol, regime.value, e.key, sc.normalized, "orden" if res.accepted else "rechazada", res.reasons))
        return out
