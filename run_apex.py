"""Apex 50K EOD (perfil SIN VERIFICAR): sensibilidad a las reglas en conflicto y ventaja mínima necesaria.

Los pools son SINTÉTICOS y paramétricos (acierto p, objetivo 2R, riesgo $200, 1 operación al día); no son
resultados de ninguna estrategia. Sirven para saber qué ventaja haría falta, no para decir que existe.
"""
from fund import evalsim as ev
from fund.apex import apex_50k_eod
from run_fund_sim import control_pool

N = 5000
print("Perfil: Apex 50K EOD [SIN VERIFICAR: solo simulación]\n")
print("A) Sensibilidad a reglas en conflicto, con ventaja CERO (acierto 1/3, objetivo 2R, riesgo $200, 1 op/día):")
for label, prof in [("DD $2.000, mín 1 día, sin límite", apex_50k_eod(2000, 1, None)),
                    ("DD $2.500, mín 1 día, sin límite", apex_50k_eod(2500, 1, None)),
                    ("DD $2.000, mín 7 días, sin límite", apex_50k_eod(2000, 7, None)),
                    ("DD $2.000, mín 1 día, 21 sesiones", apex_50k_eod(2000, 1, 21))]:
    r = ev.simulate_phase(control_pool(), prof.evaluation, n_sims=N, seed=3, policy=ev.taper_policy(200.0))
    print(f"  {label:36s} P(aprobar)={r.p_pass:6.1%}  P(perder)={r.p_fail:6.1%}  P(sin resolver)={r.p_timeout:5.1%}  "
          f"días mediana={'-' if not len(r.days_to_pass()) else int(__import__('numpy').median(r.days_to_pass()))}")

print("\nB) Ventaja necesaria (DD $2.000, mín 1 día, sin límite; objetivo 2R, riesgo $200, 1 op/día, costo $2/op):")
print("   acierto  expectativa/op   P(aprobar)  P(perder)  días mediana  en 20 sesiones")
prof = apex_50k_eod(2000, 1, None)
for w in (0.33, 0.38, 0.42, 0.46, 0.50, 0.55, 0.60):
    pool = control_pool(win=w)
    exp = float(pool.pnl.mean())
    r = ev.simulate_phase(pool, prof.evaluation, n_sims=N, seed=5, policy=ev.taper_policy(200.0))
    d = r.days_to_pass()
    print(f"   {w:5.0%}   ${exp:+8.0f}       {r.p_pass:8.1%}   {r.p_fail:8.1%}   {'-' if not len(d) else int(__import__('numpy').median(d)):>8}      {r.p_pass_within(20):6.1%}")
