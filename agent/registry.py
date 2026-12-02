"""Registro de estrategias con estado de validación. Solo las VALIDADAS pueden operar con dinero real."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from fund.modes import Mode


class Status(str, Enum):
    RESEARCH = "research"
    CANDIDATE = "candidate"
    VALIDATED = "validated"
    REJECTED = "rejected"


GATES = {"min_trades": 200, "min_expectancy_r": 0.0, "min_positive_year_fraction": 0.6}


def validation_failures(ev: dict) -> list[str]:
    f = []
    if ev.get("n_trades", 0) < GATES["min_trades"]:
        f.append(f"menos de {GATES['min_trades']} operaciones")
    if ev.get("expectancy_r", -1) <= GATES["min_expectancy_r"]:
        f.append("expectativa después de costos no positiva")
    if not (ev.get("positive_first_half") and ev.get("positive_second_half")):
        f.append("no es positiva en las dos mitades de tiempo")
    if ev.get("positive_year_fraction", 0) < GATES["min_positive_year_fraction"]:
        f.append("menos del 60% de los años positivos")
    if not ev.get("deflated_sharpe_ok"):
        f.append("no supera el Sharpe deflactado")
    if not ev.get("costs_realistic"):
        f.append("costos no verificados como los reales (tick por lado + comisión)")
    return f


@dataclass
class Entry:
    key: str
    name: str
    status: Status = Status.RESEARCH
    instruments: list[str] = field(default_factory=list)
    regimes: list[str] = field(default_factory=list)       # vacío = sin restricción declarada
    requires_order_flow: bool = False
    evidence: dict = field(default_factory=dict)


class Registry:
    def __init__(self, entries: list[Entry] | None = None):
        self.entries = {e.key: e for e in (entries or [])}

    def promote(self, key: str, evidence: dict) -> Status:
        e = self.entries[key]
        e.evidence = evidence
        fails = validation_failures(evidence)
        e.status = Status.VALIDATED if not fails else (Status.CANDIDATE if evidence.get("n_trades", 0) >= 100 and
                                                         evidence.get("expectancy_r", -1) > 0 else Status.REJECTED
                                                         if evidence.get("expectancy_r", 0) < 0 else Status.RESEARCH)
        if fails:
            e.evidence["failures"] = fails
        return e.status

    def eligible(self, *, symbol: str, regime: str, mode: Mode, order_flow_real: bool) -> list[Entry]:
        """RESEARCH (observación): todo lo no rechazado, solo para registrar. PAPER: candidatas o validadas.
        Cualquier modo con dinero: solo validadas."""
        out = []
        for e in self.entries.values():
            if e.status == Status.REJECTED:
                continue
            if e.instruments and symbol not in e.instruments:
                continue
            if e.regimes and regime not in e.regimes:
                continue
            if e.requires_order_flow and not order_flow_real:
                continue
            if mode == Mode.PAPER and e.status not in (Status.CANDIDATE, Status.VALIDATED):
                continue
            if mode in (Mode.EVALUATION, Mode.FUNDED, Mode.PAYOUT) and e.status != Status.VALIDATED:
                continue
            if mode in (Mode.SIMULATION, Mode.PROTECTION):
                continue
            out.append(e)
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps([{**asdict(e), "status": e.status.value} for e in self.entries.values()],
                                         indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "Registry":
        return cls([Entry(**{**d, "status": Status(d["status"])}) for d in json.loads(Path(path).read_text())])


def default_registry() -> Registry:
    """Familias del prompt. Ninguna está validada; la evidencia medida hasta hoy queda anotada."""
    E = Entry
    return Registry([
        E("A", "Barrido de liquidez y reversión confirmada", requires_order_flow=False),
        E("B", "Continuación de tendencia mediante pullback", evidence={"nota": "MGC pullback VWAP 2R: -0.025R con años de datos (FAIL)"}),
        E("C", "Opening Range Breakout", evidence={"nota": "MNQ ORB 15m solo cortos 1R, 2019-2026: 1034 op, PF 0.96, -$5216. Falta el lado largo."}),
        E("D", "First Candle Range"),
        E("E", "Reversión hacia VWAP", evidence={"nota": "MNQ VWAP 1R solo cortos: -0.39R en 14 meses (FAIL)"}),
        E("F", "Ruptura y retesteo de estructura"),
        E("G", "Absorción y divergencia de delta", requires_order_flow=True),
        E("H", "Fair Value Gap e Inverse FVG"),
        E("I", "Reversión por desviaciones estadísticas de VWAP"),
        E("J", "Wyckoff: acumulación/distribución"),
    ])
