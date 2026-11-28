"""Apex 50K EOD (SIN VERIFICAR), evaluación de $189, 1 mes: costo esperado por cuenta aprobada.
Pools SINTÉTICOS (qué ventaja haría falta). Activación, cobros mensuales y retiros NO están cargados:
el costo por aprobada es un PISO (solo evaluaciones), y el valor de los retiros no se estima."""
from fund import evalsim as ev
from fund.apex import apex_50k_eod
from fund.synth import day_pool

N = 5000
prof = apex_50k_eod()          # DD 2.000, objetivo 3.000, 21 sesiones, $189
CONFIGS = [("$400 x 2 op/día, 2R", dict(risk=400, rr=2.0, trades=2)),
           ("$400 x 1 op/día, 2R", dict(risk=400, rr=2.0, trades=1)),
           ("$400 x 2 op/día, 3R", dict(risk=400, rr=3.0, trades=2))]
print(f"Evaluación ${prof.eval_fee:.0f} por intento (1 mes). Costo por aprobada = precio / P(aprobar) (+ activación, no cargada).\n")
print("  configuración          aciertos  P(aprobar)  P(perder)  intentos esperados  costo esperado por aprobada  P(aprobar en 3 intentos)")
for label, kw in CONFIGS:
    for p in (0.35, 0.40, 0.45, 0.50, 0.55):
        r = ev.simulate_phase(day_pool(p, **kw), prof.evaluation, n_sims=N, seed=6)
        b = ev.business_summary(prof, r)
        pp = r.p_pass
        cost = "—" if not b["cost_per_approved"] else f"${b['cost_per_approved']:,.0f}"
        att = "—" if pp == 0 else f"{1 / pp:.1f}"
        print(f"  {label:22s} {p:6.0%}    {pp:8.1%}   {r.p_fail:8.1%}   {att:>10s}          {cost:>12s}               {1 - (1 - pp) ** 3:8.1%}")
    print()
print("Un 'intento' que vence o se pierde cuesta $189 igual. Para no perder dinero, cada cuenta aprobada debe devolver en")
print("retiros netos al menos el costo por aprobada (más activación). Las reglas de retiro de Apex no están cargadas.")
