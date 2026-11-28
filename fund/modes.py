"""Máquina de estados operativos con compuertas de promoción.

Subir de modo exige evidencia explícita; entrar en modos con dinero (EVALUATION, FUNDED, PAYOUT)
exige además una autorización expresa de una persona y un perfil de reglas verificado.
Bajar de modo siempre está permitido. Nada aquí envía órdenes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .rules import FirmProfile, execution_blockers


class Mode(str, Enum):
    RESEARCH = "research"
    SIMULATION = "simulation"
    PAPER = "paper"
    EVALUATION = "evaluation"
    FUNDED = "funded"
    PAYOUT = "payout"
    PROTECTION = "protection"


ORDER = [Mode.RESEARCH, Mode.SIMULATION, Mode.PAPER, Mode.EVALUATION, Mode.FUNDED, Mode.PAYOUT]
LIVE = {Mode.EVALUATION, Mode.FUNDED, Mode.PAYOUT}
MIN_PAPER_SESSIONS = 30


class TransitionDenied(Exception):
    pass


@dataclass
class Authorization:
    granted_by: str
    scope: str            # "evaluation" | "funded" | "payout"
    account_id: str


def live_orders_allowed(mode: Mode) -> bool:
    """Solo estos modos pueden ABRIR posiciones con dinero real. En PROTECTION solo se reduce o se cierra."""
    return mode in LIVE


@dataclass
class ModeMachine:
    mode: Mode = Mode.RESEARCH
    previous: Optional[Mode] = None
    history: list = field(default_factory=list)

    def _missing(self, keys, ev) -> list[str]:
        return [k for k in keys if not ev.get(k)]

    def transition(self, to: Mode, *, evidence: Optional[dict] = None, authorization: Optional[Authorization] = None,
                   profile: Optional[FirmProfile] = None, account_id: Optional[str] = None) -> Mode:
        ev = evidence or {}
        cur = self.mode
        if to == cur:
            return cur
        if to == Mode.PROTECTION:
            if cur not in LIVE and cur != Mode.PAPER:
                raise TransitionDenied("PROTECTION solo aplica a modos con operación (paper o reales)")
            self.previous, self.mode = cur, to
            self.history.append((cur, to))
            return to
        if cur == Mode.PROTECTION:
            if to not in (self.previous, Mode.SIMULATION, Mode.RESEARCH):
                raise TransitionDenied(f"desde PROTECTION solo se vuelve a {self.previous} tras revisión")
            if to == self.previous and not ev.get("review_ok"):
                raise TransitionDenied("falta revisión (review_ok) para salir de PROTECTION")
            self.mode = to
            self.history.append((cur, to))
            return to
        if ORDER.index(to) < ORDER.index(cur):          # bajar siempre se permite
            self.mode = to
            self.history.append((cur, to))
            return to
        if ORDER.index(to) != ORDER.index(cur) + 1:
            raise TransitionDenied(f"no se puede saltar de {cur.value} a {to.value}")

        need = {
            Mode.SIMULATION: ["backtest_independent"],
            Mode.PAPER: ["walk_forward", "monte_carlo", "eval_simulation"],
            Mode.EVALUATION: ["execution_tests", "disconnect_recovery_tests", "results_reviewed"],
            Mode.FUNDED: ["evaluation_passed"],
            Mode.PAYOUT: ["payout_conditions_met"],
        }[to]
        missing = self._missing(need, ev)
        if to == Mode.EVALUATION and int(ev.get("paper_sessions", 0)) < MIN_PAPER_SESSIONS:
            missing.append(f"paper_sessions>={MIN_PAPER_SESSIONS}")
        if to in LIVE:
            scope = {Mode.EVALUATION: "evaluation", Mode.FUNDED: "funded", Mode.PAYOUT: "payout"}[to]
            if authorization is None or authorization.scope != scope or not authorization.granted_by \
                    or (account_id is not None and authorization.account_id != account_id):
                missing.append(f"autorización expresa ({scope}) para la cuenta")
            if profile is None:
                missing.append("perfil de reglas")
            else:
                missing += execution_blockers(profile)
        if missing:
            raise TransitionDenied(f"{cur.value} -> {to.value} denegado: " + "; ".join(missing))
        self.mode = to
        self.history.append((cur, to))
        return to


@dataclass
class ProtectionMonitor:
    """Detecta cuándo conviene pasar a PROTECTION. Devuelve la lista de motivos (vacía = todo bien)."""
    max_consecutive_losses: int = 3
    min_buffer_fraction: float = 0.25      # colchón / drawdown máximo
    window: int = 20
    z_threshold: float = 2.0

    def check(self, *, consecutive_losses: int, buffer: float, max_drawdown: float,
              recent_r: Optional[list[float]] = None, expected_mean_r: Optional[float] = None,
              expected_std_r: Optional[float] = None, connected: bool = True, data_consistent: bool = True,
              unprotected_position: bool = False) -> list[str]:
        why = []
        if consecutive_losses >= self.max_consecutive_losses:
            why.append(f"{consecutive_losses} pérdidas consecutivas")
        if max_drawdown > 0 and buffer / max_drawdown < self.min_buffer_fraction:
            why.append("colchón de drawdown por debajo del mínimo")
        if recent_r is not None and expected_mean_r is not None and expected_std_r and len(recent_r) >= self.window:
            w = recent_r[-self.window:]
            se = expected_std_r / (len(w) ** 0.5)
            if (sum(w) / len(w) - expected_mean_r) / se < -self.z_threshold:
                why.append("deterioro estadístico: R medio reciente muy por debajo del esperado")
        if not connected:
            why.append("desconexión")
        if not data_consistent:
            why.append("datos inconsistentes")
        if unprotected_position:
            why.append("posición sin orden protectora")
        return why
