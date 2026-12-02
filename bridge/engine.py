"""Orquesta: modo -> señal válida -> riesgo -> tamaño -> broker -> auditoría. El riesgo manda sobre la señal."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from fund.modes import Mode, ModeMachine
from fund.risk import AccountState, AuditLog, DuplicateOrder, OrderGuard, SafetyChecks, can_trade, size_contracts

from .alert import BadSignal, Signal, parse


@dataclass
class Result:
    accepted: bool
    reasons: list[str]
    contracts: int = 0
    order_id: Optional[str] = None


class Bridge:
    def __init__(self, machine: ModeMachine, state: AccountState, broker, audit: AuditLog, secret: str,
                 *, calendar_checked: bool = False, max_age_s: float = 60.0):
        self.machine, self.state, self.broker, self.audit, self.secret = machine, state, broker, audit, secret
        self.guard = OrderGuard()
        self.calendar_checked = calendar_checked      # False = sin calendario económico verificado
        self.max_age_s = max_age_s

    def _checks(self, sig: Signal, now: float) -> SafetyChecks:
        # Solo se marca True lo que este proceso puede verificar. El calendario económico no existe aún.
        return SafetyChecks(
            connection_ok=getattr(self.broker, "is_paper", False) or None,
            data_fresh=(abs(now - sig.ts) <= self.max_age_s),
            positions_reconciled=getattr(self.broker, "is_paper", False) or None,  # el simulador ES el estado
            drawdown_known=True,                                                   # viene de AccountState local
            stop_attached=True,                                                    # parse() exige stop
            no_high_impact_event=True if self.calendar_checked else None,
        )

    def handle(self, raw: bytes | str, *, now: Optional[float] = None) -> Result:
        now = time.time() if now is None else now
        if self.machine.mode != Mode.PAPER:
            self.audit.write("rejected", why="modo distinto de PAPER", mode=self.machine.mode.value)
            return Result(False, [f"el puente solo opera en PAPER (modo actual: {self.machine.mode.value})"])
        if not getattr(self.broker, "is_paper", False):
            self.audit.write("rejected", why="broker no simulado")
            return Result(False, ["broker real no implementado: no se envían órdenes"])
        try:
            sig = parse(raw, self.secret, now=now, max_age_s=self.max_age_s)
        except BadSignal as e:
            self.audit.write("rejected", why=str(e))
            return Result(False, [str(e)])
        try:
            self.guard.register(sig.alert_id)
        except DuplicateOrder:
            self.audit.write("rejected", why="alerta duplicada", id=sig.alert_id)
            return Result(False, ["alerta duplicada"])
        d = can_trade(self.state, checks=self._checks(sig, now))
        if not d.ok:
            self.audit.write("rejected", why=d.reasons, id=sig.alert_id)
            return Result(False, d.reasons)
        n = size_contracts(self.state, sig.r_pts, sig.symbol)
        if n < 1:
            self.audit.write("rejected", why="tamaño 0: el stop no cabe en el riesgo permitido",
                             id=sig.alert_id, r_pts=sig.r_pts)
            return Result(False, ["tamaño 0: el stop no cabe en el riesgo permitido"])
        pos = self.broker.submit_bracket(sig.alert_id, sig.symbol, sig.side, n, sig.entry, sig.stop, sig.target)
        self.audit.write("order", id=sig.alert_id, symbol=sig.symbol, side=sig.side, contracts=n,
                         entry=pos.entry, stop=sig.stop, target=sig.target, strategy=sig.strategy)
        return Result(True, [], n, sig.alert_id)

    def on_bar(self, symbol: str, high: float, low: float) -> list[dict]:
        done = self.broker.on_price(symbol, high, low)
        for r in done:
            self.state.record_trade(r["pnl"], r["contracts"])
            self.audit.write("closed", **r, day_pnl=self.state.day_pnl)
        return done
