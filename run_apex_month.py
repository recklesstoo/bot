"""Apex 50K EOD con límite de 1 mes (~21 sesiones, 1 operación al día). Perfil SIN VERIFICAR.

Pools SINTÉTICOS paramétricos (acierto, ganancia media, pérdida media): responden "qué ventaja haría falta",
no "qué estrategia la tiene".
"""
import numpy as np

from fund import evalsim as ev
from fund.apex import apex_50k_eod

SESSIONS = 21
N = 5000
prof = apex_50k_eod(dd=2000, min_days=1, max_days=SESSIONS)


def pool(p, win, loss, n=2000, seed=11, cost=2.0):
    rng = np.random.default_rng(seed)
    w = rng.random(n) < p
    pnl = np.where(w, win - cost, -loss - cost)
    mae = np.where(w, -0.5 * loss, -loss)
    mfe = np.where(w, win, 0.5 * loss)
    return ev.DayPool(pnl, mae, mfe, np.ones(n, bool))


def row(label, p, win, loss):
    pl = pool(p, win, loss)
    exp = p * (win - 2) - (1 - p) * (loss + 2)
    pf = (p * win) / ((1 - p) * loss)
    r = ev.simulate_phase(pl, prof.evaluation, n_sims=N, seed=2)
    rt = ev.simulate_phase(pl, prof.evaluation, n_sims=N, seed=2, policy=ev.taper_policy(loss))
    print(f"  {label:34s} {p:4.0%}  ${exp:+6.0f}  PF {pf:4.2f}   {r.p_pass:6.1%}  {r.p_fail:6.1%}  {r.p_timeout:6.1%}   {rt.p_pass:6.1%}")


print(f"Apex 50K EOD [SIN VERIFICAR], DD $2.000, límite {SESSIONS} sesiones, 1 operación al día, {N} simulaciones.")
print(f"  {'caso':34s} acierto  exp/op  PF     P(aprobar) P(perder) P(vence)  P(aprobar, con reducción de riesgo)")
print("A) Riesgo $200 por operación:")
row("objetivo 2R (+$400 / -$200)", 0.50, 400, 200)
row("objetivo 2R (+$400 / -$200)", 0.55, 400, 200)
row("objetivo 2R (+$400 / -$200)", 0.60, 400, 200)
row("objetivo 2R (+$400 / -$200)", 0.65, 400, 200)
row("objetivo 1R (+$200 / -$200)", 0.75, 200, 200)
row("objetivo 1R (+$200 / -$200)", 0.85, 200, 200)
print("B) Objetivos del prompt: 73% de aciertos y PF 2.0 (ganancia media $148 con pérdida $200):")
row("73% y PF 2.0", 0.73, 148, 200)
print("C) Mismo 55% a 2R con más riesgo (SOLO sensibilidad: rompe tu regla de $200):")
for risk in (300, 400, 500):
    row(f"2R con riesgo ${risk}", 0.55, 2 * risk, risk)
print("\nOperaciones ganadoras necesarias de 21 (sin contar costos), objetivo $3.000:")
for label, win, loss in (("2R", 400, 200), ("1R", 200, 200), ("PF 2.0 @73% (148/200)", 148, 200)):
    need = next((w for w in range(0, 22) if w * win - (21 - w) * loss >= 3000), None)
    print(f"  {label:26s}: {'imposible en 21 operaciones' if need is None else f'{need} de 21 = {need / 21:.0%} de aciertos'}")
