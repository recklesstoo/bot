"""Simulador Monte Carlo de evaluaciones de fondeo.

La fuente es un `DayPool`: un día por elemento con resultado, peor y mejor excursión intradía (USD),
construido SOLO con operaciones reales de un backtest. Las secuencias se arman con bootstrap por bloques
(longitud geométrica) para conservar la dependencia temporal.

Orden intradía supuesto (la excursión real no se conoce): si el día cierra en positivo, primero va la
excursión adversa y luego la favorable; si cierra en negativo, primero la favorable (sube el umbral trailing)
y luego la adversa, que es el caso conservador.
Límite: la incertidumbre del intervalo de confianza es la del Monte Carlo; NO incluye la
incertidumbre de que el pool venga de una muestra finita de días (ver `pool_days` en el resultado).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .rules import DDType, FirmProfile, PhaseRules

PASS, FAIL, TIMEOUT = 0, 1, 2
HARD_CAP_DAYS = 250


@dataclass
class DayPool:
    pnl: np.ndarray
    mae: np.ndarray       # <= 0
    mfe: np.ndarray       # >= 0
    traded: np.ndarray    # bool

    def __len__(self) -> int:
        return len(self.pnl)


def pool_from_trades(trades, all_days) -> DayPool:
    """trades: DataFrame con day, pnl_usd, mae_usd, mfe_usd; en orden cronológico dentro del día.
    Varias operaciones el mismo día se encadenan: la 2ª parte del saldo que dejó la 1ª, así que el peor y el
    mejor punto del día se miden sobre el recorrido completo. all_days: todas las sesiones (sin operación = 0)."""
    import pandas as pd
    idx = pd.Index(sorted(set(all_days)))
    pnl, mae, mfe, traded = (np.zeros(len(idx)) for _ in range(3)), None, None, None
    pnl, mae, mfe, traded = np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(len(idx)), np.zeros(len(idx), bool)
    pos = {d: i for i, d in enumerate(idx)}
    for day, g in trades.groupby("day", sort=False):
        if day not in pos:
            continue
        bal = lo = hi = 0.0
        for row in g.itertuples():
            lo, hi = min(lo, bal + row.mae_usd), max(hi, bal + row.mfe_usd)
            bal += row.pnl_usd
        i = pos[day]
        pnl[i], mae[i], mfe[i], traded[i] = bal, min(lo, 0.0), max(hi, 0.0), True
    return DayPool(pnl, mae, mfe, traded)


def _threshold(r: PhaseRules, peak: float) -> float:
    if r.dd_type == DDType.STATIC:
        return r.start_balance - r.max_drawdown
    t = peak - r.max_drawdown
    return min(t, r.start_balance) if r.dd_locks_at_start else t


def taper_policy(day_risk: float) -> Callable[[float, float], float]:
    """Reduce el riesgo cuando el colchón de drawdown es corto o falta poco para el objetivo.
    Idealización: escala el resultado de forma continua (en la práctica son contratos enteros)."""
    def f(buffer: float, remaining: float) -> float:
        s = 1.0
        if buffer < 1.5 * day_risk:
            s = min(s, max(0.25, buffer / (1.5 * day_risk)))
        if remaining < day_risk:
            s = min(s, 0.5)
        return s
    return f


def run_sequence(pnls, maes, mfes, traded, r: PhaseRules,
                 policy: Optional[Callable[[float, float], float]] = None):
    """Una fase completa sobre una secuencia de días. Devuelve (resultado, días, saldo final)."""
    bal, peak, best, ndays, tdays = r.start_balance, r.start_balance, 0.0, 0, 0
    for p, m, f, t in zip(pnls, maes, mfes, traded):
        ndays += 1
        thr = _threshold(r, peak)
        if policy:
            k = policy(bal - thr, max(r.profit_target - (bal - r.start_balance), 0.0))
            p, m, f = p * k, m * k, f * k
        lim = r.daily_loss_limit
        if lim is not None and -m >= lim:
            if r.daily_loss_fails:
                return FAIL, ndays, bal + m
            p, m, f = -lim, -lim, 0.0           # el día se detiene en el límite
        if r.dd_type != DDType.TRAILING_EOD:
            # orden de camino: día ganador = primero la excursión adversa y luego la favorable (el umbral sube
            # después); día perdedor = primero la favorable y luego la adversa (caso conservador).
            raised = r.dd_type == DDType.TRAILING_INTRADAY and p < 0
            pk = max(peak, bal + f) if raised else peak
            if bal + m <= _threshold(r, pk):
                return FAIL, ndays, bal + m
        before = bal
        bal += p
        peak = max(peak, bal, before + f if r.dd_type == DDType.TRAILING_INTRADAY else bal)
        if r.dd_type == DDType.TRAILING_EOD and bal <= _threshold(r, peak):
            return FAIL, ndays, bal
        if t:
            tdays += 1
            best = max(best, p)
        profit = bal - r.start_balance
        if (profit >= r.profit_target and tdays >= r.min_trading_days
                and (r.consistency_pct is None or best <= r.consistency_pct / 100.0 * profit)):
            return PASS, ndays, bal
        if (r.max_days and ndays >= r.max_days) or ndays >= HARD_CAP_DAYS:
            return TIMEOUT, ndays, bal
    return TIMEOUT, ndays, bal


def _block_indices(rng, n: int, length: int, mean_block: float) -> np.ndarray:
    out, total = [], 0
    while total < length:
        s, ln = int(rng.integers(0, n)), int(rng.geometric(1.0 / mean_block))
        out.append((s + np.arange(ln)) % n)
        total += ln
    return np.concatenate(out)[:length]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


@dataclass
class PhaseResult:
    outcome: np.ndarray
    days: np.ndarray
    final: np.ndarray
    pool_days: int
    n_sims: int

    def p(self, code: int) -> float:
        return float((self.outcome == code).mean())

    @property
    def p_pass(self): return self.p(PASS)
    @property
    def p_fail(self): return self.p(FAIL)
    @property
    def p_timeout(self): return self.p(TIMEOUT)

    def p_pass_within(self, d: int) -> float:
        return float(((self.outcome == PASS) & (self.days <= d)).mean())

    def days_to_pass(self) -> np.ndarray:
        return self.days[self.outcome == PASS]

    def ci_pass(self) -> tuple[float, float]:
        return wilson(int((self.outcome == PASS).sum()), self.n_sims)

    def summary(self) -> dict:
        d = self.days_to_pass()
        return dict(n_sims=self.n_sims, pool_days=self.pool_days, p_pass=self.p_pass, ci95_pass_mc=self.ci_pass(),
                    p_fail=self.p_fail, p_timeout=self.p_timeout,
                    mean_days_pass=float(d.mean()) if len(d) else None,
                    median_days_pass=float(np.median(d)) if len(d) else None,
                    p_pass_within={k: self.p_pass_within(k) for k in (5, 10, 15, 20)})


def simulate_phase(pool: DayPool, rules: PhaseRules, n_sims: int = 10_000, mean_block: float = 5.0,
                   seed: int = 0, policy=None, horizon: int = 120) -> PhaseResult:
    rng = np.random.default_rng(seed)
    h = min(horizon, rules.max_days or horizon, HARD_CAP_DAYS)
    out, days, fin = np.empty(n_sims, int), np.empty(n_sims, int), np.empty(n_sims, float)
    for i in range(n_sims):
        ix = _block_indices(rng, len(pool), h, mean_block)
        out[i], days[i], fin[i] = run_sequence(pool.pnl[ix], pool.mae[ix], pool.mfe[ix], pool.traded[ix], rules, policy)
    return PhaseResult(out, days, fin, len(pool), n_sims)


def business_summary(profile: FirmProfile, ev: PhaseResult, funded: Optional[PhaseResult] = None,
                     payout_value: Optional[float] = None) -> dict:
    """Costos y beneficio esperados. Si faltan costos o el valor del retiro, esos campos quedan en None
    (no se inventan)."""
    out = dict(p_pass=ev.p_pass, p_first_payout=None, cost_per_attempt=None, cost_per_approved=None,
               expected_net_per_attempt=None)
    if funded is not None:
        out["p_first_payout"] = ev.p_pass * funded.p_pass
    if profile.eval_fee is None:
        return out
    months = np.ceil(ev.days / 21.0)
    per_attempt = profile.eval_fee + (profile.monthly_fee or 0.0) * float(months.mean())
    out["cost_per_attempt"] = per_attempt
    if ev.p_pass > 0:
        out["cost_per_approved"] = per_attempt / ev.p_pass + (profile.activation_fee or 0.0)
    if payout_value is not None and out["p_first_payout"] is not None:
        out["expected_net_per_attempt"] = (out["p_first_payout"] * payout_value
                                           - per_attempt - ev.p_pass * (profile.activation_fee or 0.0))
    return out


def pass_prob_uncertainty(pool: DayPool, rules: PhaseRules, n_outer: int = 100, n_inner: int = 100,
                          policy=None, seed: int = 0) -> dict:
    """Incertidumbre por muestra finita: remuestrea el POOL de días (con reemplazo), y para cada pool
    nuevo corre un Monte Carlo. La dispersión de P(aprobar) entre pools dice cuánto depende el resultado
    de los pocos días observados (el IC de `PhaseResult` no lo captura)."""
    rng = np.random.default_rng(seed)
    n = len(pool)
    out = np.empty(n_outer)
    for i in range(n_outer):
        ix = rng.integers(0, n, n)
        sub = DayPool(pool.pnl[ix], pool.mae[ix], pool.mfe[ix], pool.traded[ix])
        out[i] = simulate_phase(sub, rules, n_sims=n_inner, seed=int(rng.integers(0, 2**31)), policy=policy).p_pass
    q = np.percentile(out, [5, 50, 95])
    return dict(p05=float(q[0]), median=float(q[1]), p95=float(q[2]), mean=float(out.mean()))
