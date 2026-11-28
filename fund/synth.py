"""Pools SINTÉTICOS paramétricos para preguntar "qué ventaja haría falta". No son resultados de ninguna estrategia."""
import numpy as np

from . import evalsim as ev


def day_pool(p, risk=400.0, rr=2.0, trades=1, rule="always", n=3000, seed=21, cost=4.0) -> ev.DayPool:
    """Un elemento por día con `trades` operaciones independientes (acierto p, ganancia rr*risk, pérdida risk).
    rule: 'always' toma siempre las siguientes; 'after_win' corta el día tras una pérdida."""
    rng = np.random.default_rng(seed)
    win, loss = rr * risk, risk
    pnl, mae, mfe = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        bal = lo = hi = 0.0
        for _ in range(trades):
            w = rng.random() < p
            tp = (win - cost) if w else (-loss - cost)
            tm = -0.5 * loss if w else -loss
            tf = win if w else 0.5 * loss
            hi, lo = max(hi, bal + tf), min(lo, bal + tm)
            bal += tp
            if rule == "after_win" and not w:
                break
        pnl[i], mae[i], mfe[i] = bal, lo, hi
    return ev.DayPool(pnl, mae, mfe, np.ones(n, bool))
