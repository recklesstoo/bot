"""Apex 50K EOD (SIN VERIFICAR), 21 sesiones, 1 operación al día: efecto del riesgo por operación.
Pools SINTÉTICOS: responde "qué ventaja haría falta", no "qué estrategia la tiene"."""
import numpy as np

from fund import evalsim as ev
from fund.apex import apex_50k_eod
from fund.synth import day_pool

N = 5000
prof = apex_50k_eod(dd=2000, min_days=1, max_days=21)


def run(p, risk, rr):
    r = ev.simulate_phase(day_pool(p, risk=risk, rr=rr, trades=1), prof.evaluation, n_sims=N, seed=4)
    d = r.days_to_pass()
    return r.p_pass, r.p_fail, r.p_timeout, (int(np.median(d)) if len(d) else None)


print("Apex 50K EOD [SIN VERIFICAR] DD $2.000, objetivo $3.000, 21 sesiones, 1 op/día, 5.000 simulaciones\n")
print("A) Objetivo 2R. P(aprobar) / P(perder) según el riesgo por operación:")
print("  aciertos |   $200          |   $400          |   $500           | $500: vence  días mediana")
for p in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65):
    a, b, c = run(p, 200, 2), run(p, 400, 2), run(p, 500, 2)
    print(f"   {p:5.0%}   | {a[0]:6.1%} /{a[1]:6.1%} | {b[0]:6.1%} /{b[1]:6.1%} | {c[0]:6.1%} /{c[1]:6.1%}  |  {c[2]:6.1%}   {c[3] if c[3] else '-'}")
print("\nB) Riesgo $500, distinto objetivo (R:R):")
print("  R:R   gana  pierde  ganadoras necesarias de 21 | aciertos: P(aprobar)/P(perder)")
for rr in (1.5, 2.0, 3.0):
    need = next(w for w in range(22) if w * rr * 500 - (21 - w) * 500 >= 3000)
    cells = []
    for p in (0.35, 0.45, 0.55):
        r = run(p, 500, rr)
        cells.append(f"{p:.0%}: {r[0]:5.1%}/{r[1]:5.1%}")
    print(f"  {rr:3.1f}R  ${rr*500:5.0f}  ${500}   {need:2d} ({need/21:.0%})                     | " + "   ".join(cells))
print("\nRachas de pérdidas que rompen la cuenta (DD $2.000):")
for risk in (200, 400, 500):
    print(f"  riesgo ${risk}: {int(np.ceil(2000 / (risk + 4)))} pérdidas seguidas = cuenta perdida")
