"""Perfiles de reglas de fondeo.

NINGÚN valor de este módulo es oficial hasta que `verified=True` (lo marca una persona tras
contrastar las reglas vigentes de la firma). Un perfil sin verificar sirve para SIMULAR, nunca
para operar: `assert_can_execute` bloquea la ejecución.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Optional


class DDType(str, Enum):
    TRAILING_INTRADAY = "trailing_intraday"   # el umbral sube con el máximo, incluso no realizado
    TRAILING_EOD = "trailing_eod"             # el umbral sube con el máximo de cierres diarios
    TRAILING_EOD_LIVE = "trailing_eod_live"   # el umbral sube SOLO con cierres diarios, pero se vigila durante la sesión
    STATIC = "static"                         # umbral fijo respecto al saldo inicial


class RulesBlocked(Exception):
    """La ejecución está bloqueada por reglas sin verificar o no compatibles."""


@dataclass(frozen=True)
class PhaseRules:
    start_balance: float
    profit_target: float                    # beneficio a alcanzar en la fase (USD)
    max_drawdown: float                     # USD
    dd_type: DDType
    dd_locks_at_start: bool = True          # el trailing deja de subir cuando el umbral llega al saldo inicial
    daily_loss_limit: Optional[float] = None
    daily_loss_fails: bool = False          # True: superarlo hace fallar; False: solo detiene el día
    min_trading_days: int = 0
    max_days: Optional[int] = None
    consistency_pct: Optional[float] = None  # el mejor día no puede superar este % del beneficio total
    max_contracts: Optional[int] = None


@dataclass(frozen=True)
class FirmProfile:
    firm: str
    name: str
    evaluation: PhaseRules
    funded: Optional[PhaseRules] = None     # su profit_target = beneficio mínimo para solicitar retiro
    eval_fee: Optional[float] = None        # None = costo no cargado
    activation_fee: Optional[float] = None
    monthly_fee: Optional[float] = None
    automation_allowed: Optional[bool] = None   # None = desconocido
    copier_allowed: Optional[bool] = None
    news_restricted: Optional[bool] = None
    verified: bool = False
    verified_on: Optional[str] = None
    source_url: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self)))

    @classmethod
    def from_dict(cls, d: dict) -> "FirmProfile":
        d = dict(d)

        def phase(x):
            x = dict(x)
            x["dd_type"] = DDType(x["dd_type"])
            return PhaseRules(**x)

        ev, fu = d.pop("evaluation"), d.pop("funded", None)
        return cls(evaluation=phase(ev), funded=phase(fu) if fu else None, **d)


def load_profile(path: str | Path) -> FirmProfile:
    return FirmProfile.from_dict(json.loads(Path(path).read_text()))


def execution_blockers(profile: FirmProfile, *, need_copier: bool = False) -> list[str]:
    """Motivos por los que NO se puede operar con este perfil. Lista vacía = sin bloqueos."""
    out = []
    if not profile.verified:
        out.append("reglas sin verificar contra la fuente oficial")
    if profile.automation_allowed is not True:
        out.append("automatización no confirmada como permitida" if profile.automation_allowed is None
                   else "la firma no permite automatización")
    if need_copier and profile.copier_allowed is not True:
        out.append("copiador no confirmado como permitido" if profile.copier_allowed is None
                   else "la firma no permite copiar operaciones entre cuentas")
    return out


def assert_can_execute(profile: FirmProfile, *, need_copier: bool = False) -> None:
    blockers = execution_blockers(profile, need_copier=need_copier)
    if blockers:
        raise RulesBlocked(f"{profile.firm}/{profile.name}: " + "; ".join(blockers))


# Plantilla para SIMULAR. Los números son SUPUESTOS genéricos, no reglas de ninguna firma.
TEMPLATE_UNVERIFIED = FirmProfile(
    firm="TEMPLATE", name="supuestos genéricos 50K (no oficial)",
    evaluation=PhaseRules(start_balance=50_000, profit_target=3_000, max_drawdown=2_500,
                          dd_type=DDType.TRAILING_INTRADAY, min_trading_days=5, max_days=None),
    funded=PhaseRules(start_balance=50_000, profit_target=2_000, max_drawdown=2_500,
                      dd_type=DDType.TRAILING_INTRADAY, min_trading_days=5),
    notes="Valores de ejemplo. Sustituir por las reglas oficiales verificadas de la firma elegida.",
)
