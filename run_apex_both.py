"""Apex 50K EOD (SIN VERIFICAR): llegar a $3.000 en evaluación Y luego $3.000 en fondeada. Pools SINTÉTICOS.

Fase fondeada: drawdown $2.000 (supuesto), consistencia 50% (una sola fuente, sin verificar), sin límite de tiempo.
Costo esperado = $189 / (P(evaluación) x P(fondeada)): cada fondeada que falla obliga a repetir la evaluación.
Activación y cobros mensuales NO están cargados: es un piso.
"""
from fund import evalsim as ev
from fund.apex import apex_50k_eod
from fund.synth import day_pool

N = 4000
with_cons, no_cons = apex_50k_eod(), apex_50k_eod(funded_consistency=None)
print("Eval: $3.000, DD $2.000, 21 sesiones.  Fondeada: $3.000, DD $2.000, sin límite de tiempo.  $400 de riesgo, 2 op/día.\n")
print("  objetivo aciertos | P(eval)  P(fondeada: con 50% consist. / sin)  P(ambas, con consist.)   costo esperado ambas")
for rr in (2.0, 3.0):
    for p in (0.35, 0.40, 0.45, 0.50, 0.55):
        pool = day_pool(p, risk=400, rr=rr, trades=2)
        pe = ev.simulate_phase(pool, with_cons.evaluation, n_sims=N, seed=8).p_pass
        pf1 = ev.simulate_phase(pool, with_cons.funded, n_sims=N, seed=9, horizon=150).p_pass
        pf0 = ev.simulate_phase(pool, no_cons.funded, n_sims=N, seed=9, horizon=150).p_pass
        both = pe * pf1
        cost = "—" if both == 0 else f"${189 / both:,.0f}"
        print(f"   {rr:.0f}R     {p:4.0%}    | {pe:6.1%}   {pf1:6.1%} / {pf0:6.1%}                {both:6.1%}                 {cost:>8s}")
    print()
