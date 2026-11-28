"""Apex 50K EOD (SIN VERIFICAR), 1 mes (21 sesiones), riesgo $400 por operación y hasta 2 operaciones al día.

Pools SINTÉTICOS paramétricos y trades independientes: responde "qué ventaja haría falta", no "qué estrategia la tiene".
Dos operaciones el mismo día suelen estar correlacionadas (mismo régimen); aquí no lo están: es optimista.
"""
import numpy as np

from fund import evalsim as ev
from fund.apex import apex_50k_eod

SESSIONS, N, COST = 21, 5000, 4.0
prof = apex_50k_eod(dd=2000, min_days=1, max_days=SESSIONS)


def day_pool(p, risk=400.0, rr=2.0, trades=2, rule="always", n=3000, seed=21):
    """Un elemento por día. rule: 'always' toma siempre la 2ª; 'after_win' solo si la 1ª ganó."""
    rng = np.random.default_rng(seed)
    win, loss = rr * risk, risk
    pnl, mae, mfe = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        bal = lo = hi = 0.0
        for k in range(trades):
            w = rng.random() < p
            tp = (win - COST) if w else (-loss - COST)
            tm = -0.5 * loss if w else -loss
            tf = win if w else 0.5 * loss
            hi, lo = max(hi, bal + tf), min(lo, bal + tm)
            bal += tp
            if rule == "after_win" and not w:
                break
        pnl[i], mae[i], mfe[i] = bal, lo, hi
    return ev.DayPool(pnl, mae, mfe, np.ones(n, bool))


def run(pool):
    r = ev.simulate_phase(pool, prof.evaluation, n_sims=N, seed=4)
    return r.p_pass, r.p_fail, r.p_timeout, r.days_to_pass()


print(f"Apex 50K EOD [SIN VERIFICAR] DD $2.000, objetivo $3.000, {SESSIONS} sesiones, riesgo $400, objetivo 2R, {N} simulaciones\n")
print("Operaciones ganadoras necesarias para $3.000 sin contar costos (2R, $400):")
for t in (1, 2):
    n = t * SESSIONS
    need = next(w for w in range(n + 1) if w * 800 - (n - w) * 400 >= 3000)
    print(f"  {t} op/día = {n} operaciones: {need} ganadoras = {need / n:.0%} de aciertos")
print("\n  aciertos  exp/op   |  1 op/día        |  2 op/día (siempre)   |  2 op/día (2ª solo si ganó la 1ª)")
print("                      |  aprob  perder   |  aprob  perder  vence |  aprob  perder  vence")
for p in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60):
    exp = p * (800 - COST) - (1 - p) * (400 + COST)
    a = run(day_pool(p, trades=1))
    b = run(day_pool(p, trades=2, rule="always"))
    c = run(day_pool(p, trades=2, rule="after_win"))
    print(f"  {p:6.0%}   ${exp:+6.0f}   | {a[0]:6.1%} {a[1]:6.1%}   | {b[0]:6.1%} {b[1]:6.1%} {b[2]:6.1%}   | {c[0]:6.1%} {c[1]:6.1%} {c[2]:6.1%}")
b = run(day_pool(0.45, trades=2, rule="always"))
print(f"\nCon 45% y 2 op/día: días a aprobar, mediana {int(np.median(b[3]))}, p10-p90 {int(np.percentile(b[3],10))}-{int(np.percentile(b[3],90))}.")
