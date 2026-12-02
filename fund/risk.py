"""Riesgo por cuenta: estado, límites, tamaño de posición, kill switch, auditoría y guardia de órdenes."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from lab import POINT_VALUE, TICK

from .rules import FirmProfile, PhaseRules, execution_blockers
from .rules import DDType


@dataclass
class RiskLimits:
    risk_per_trade: float = 100.0      # USD máximo por operación (prompt de misión, cuentas de $50k)
    daily_loss_cap: float = 300.0      # límite interno diario; se usa el menor entre este y el 80% del de la firma
    max_trades_per_day: int = 3
    buffer_fraction: float = 0.4       # una operación no arriesga más de esta fracción del colchón de drawdown
    max_consecutive_losses: int = 2
    max_contracts: int = 10
    slippage_ticks: float = 1.0        # por lado
    comm_side: float = 0.5             # USD por contrato y lado


@dataclass
class AccountState:
    account_id: str
    profile: FirmProfile
    rules: PhaseRules
    balance: float
    limits: RiskLimits = field(default_factory=RiskLimits)
    peak: float = 0.0
    day_pnl: float = 0.0
    trades_today: int = 0
    consecutive_losses: int = 0
    last_pnl: Optional[float] = None
    last_contracts: int = 0
    killed: bool = False
    kill_reason: Optional[str] = None

    def __post_init__(self):
        self.peak = max(self.peak, self.balance)

    def threshold(self) -> float:
        r = self.rules
        if r.dd_type == DDType.STATIC:
            return r.start_balance - r.max_drawdown
        t = self.peak - r.max_drawdown
        return min(t, r.start_balance) if r.dd_locks_at_start else t

    def buffer(self) -> float:
        return self.balance - self.threshold()

    def new_day(self) -> None:
        self.day_pnl, self.trades_today = 0.0, 0

    def record_trade(self, pnl: float, contracts: int) -> None:
        self.balance += pnl
        self.peak = max(self.peak, self.balance)
        self.day_pnl += pnl
        self.trades_today += 1
        self.consecutive_losses = self.consecutive_losses + 1 if pnl < 0 else 0
        self.last_pnl, self.last_contracts = pnl, contracts

    def kill(self, reason: str) -> None:
        self.killed, self.kill_reason = True, reason


@dataclass
class Decision:
    ok: bool
    reasons: list[str]


def daily_cap(s: AccountState) -> float:
    cap = s.limits.daily_loss_cap
    if s.rules.daily_loss_limit is not None:
        cap = min(cap, 0.8 * s.rules.daily_loss_limit)
    return cap


@dataclass
class SafetyChecks:
    """Condiciones de seguridad que alguien debe haber VERIFICADO. None o False = no verificada = no operar."""
    connection_ok: Optional[bool] = None        # latido del broker reciente
    data_fresh: Optional[bool] = None           # precios no obsoletos
    positions_reconciled: Optional[bool] = None # posiciones locales == broker
    drawdown_known: Optional[bool] = None       # el drawdown disponible viene del broker, no de una suposición
    stop_attached: Optional[bool] = None        # toda posición abierta tiene stop en el broker
    no_high_impact_event: Optional[bool] = None # calendario económico consultado y limpio

    def failures(self) -> list[str]:
        return [f"condición de seguridad no verificada: {name}" for name, v in vars(self).items() if v is not True]


def can_trade(s: AccountState, *, live: bool = False, global_kill: bool = False,
              checks: Optional[SafetyChecks] = None) -> Decision:
    """live=True exige además que el perfil esté verificado y permita automatización, y que TODAS las
    condiciones de seguridad estén verificadas (si no se pueden verificar, no se opera)."""
    why = []
    if global_kill:
        why.append("kill switch global")
    if s.killed:
        why.append(f"kill switch de la cuenta: {s.kill_reason}")
    if live:
        why += execution_blockers(s.profile)
        why += (checks or SafetyChecks()).failures()
    elif checks is not None:
        why += checks.failures()
    if -s.day_pnl >= daily_cap(s):
        why.append("límite de pérdida diaria alcanzado")
    if s.trades_today >= s.limits.max_trades_per_day:
        why.append("máximo de operaciones del día")
    if s.consecutive_losses >= s.limits.max_consecutive_losses:
        why.append("pérdidas consecutivas: modo protección")
    if s.buffer() <= 0:
        why.append("sin colchón de drawdown")
    return Decision(not why, why)


def size_contracts(s: AccountState, R_pts: float, symbol: str, taper: Optional[Callable] = None) -> int:
    """Contratos enteros. 0 = no operar. Nunca sube el tamaño tras una pérdida (sin martingala)."""
    pv, tick, L = POINT_VALUE[symbol], TICK[symbol], s.limits
    per_contract = R_pts * pv + 2 * L.slippage_ticks * tick * pv + 2 * L.comm_side
    remaining_day = daily_cap(s) + s.day_pnl
    budget = min(L.risk_per_trade, L.buffer_fraction * s.buffer(), remaining_day)
    if taper is not None:
        remaining_target = max(s.rules.profit_target - (s.balance - s.rules.start_balance), 0.0)
        budget *= taper(s.buffer(), remaining_target)
    if budget <= 0 or per_contract <= 0:
        return 0
    n = int(budget // per_contract)
    n = min(n, L.max_contracts, s.rules.max_contracts or L.max_contracts)
    if s.last_pnl is not None and s.last_pnl < 0 and s.last_contracts > 0:
        n = min(n, s.last_contracts)
    return max(n, 0)


class DuplicateOrder(Exception):
    pass


class OrderGuard:
    """Rechaza ids de orden repetidos (protección contra duplicados tras reintentos o reinicios)."""

    def __init__(self, seen: Optional[set] = None):
        self.seen = set(seen or [])

    def register(self, client_order_id: str) -> None:
        if client_order_id in self.seen:
            raise DuplicateOrder(client_order_id)
        self.seen.add(client_order_id)


class AuditLog:
    """Registro append-only en JSONL con encadenado de hashes: cualquier edición posterior se detecta."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.prev = "0" * 64
        if self.path.exists() and self.path.stat().st_size:
            self.prev = json.loads(self.path.read_text().strip().splitlines()[-1])["hash"]

    def write(self, event: str, **data) -> dict:
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "event": event, "data": data, "prev": self.prev}
        rec["hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()
        with self.path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        self.prev = rec["hash"]
        return rec

    @staticmethod
    def verify(path: str | Path) -> bool:
        prev = "0" * 64
        for line in Path(path).read_text().splitlines():
            rec = json.loads(line)
            h = rec.pop("hash")
            if rec["prev"] != prev or hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest() != h:
                return False
            prev = h
        return True
