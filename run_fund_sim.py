"""Simulación de evaluaciones de fondeo (10.000 Monte Carlo por defecto).

Uso:
  python run_fund_sim.py control                 # control SINTÉTICO sin ventaja: ancla de expectativas
  python run_fund_sim.py yahoo MGC|MNQ           # pools reales del laboratorio (Yahoo 5m, ~60 días: muestra chica)
  python run_fund_sim.py csv ruta.csv            # trades reales exportados (columnas day,pnl_usd,mae_usd,mfe_usd)
Opcional: --profile ruta.json (perfil de firma). Sin perfil se usa la PLANTILLA SIN VERIFICAR (supuestos).
"""
import sys

import numpy as np
import pandas as pd

from fund import evalsim as ev
from fund.rules import TEMPLATE_UNVERIFIED, load_profile


def control_pool(n=1000, win=1 / 3, risk=200.0, rr=2.0, cost=2.0, seed=7) -> ev.DayPool:
    """Control SINTÉTICO (no es historia de mercado): una operación por día, 2R, ventaja cero antes de costos."""
    rng = np.random.default_rng(seed)
    w = rng.random(n) < win
    pnl = np.where(w, rr * risk - cost, -risk - cost)
    mae = np.where(w, -0.5 * risk, -risk)
    mfe = np.where(w, rr * risk, 0.5 * risk)
    return ev.DayPool(pnl, mae, mfe, np.ones(n, bool))


def show(label, pool, profile, n_sims, taper=True):
    for pol_name, pol in (("sin reducción", None), ("con reducción de riesgo", ev.taper_policy(200.0) if taper else None)):
        if pol_name != "sin reducción" and not taper:
            continue
        r = ev.simulate_phase(pool, profile.evaluation, n_sims=n_sims, policy=pol)
        s = r.summary()
        lo, hi = s["ci95_pass_mc"]
        md = s["median_days_pass"]
        print(f"{label:34s} {pol_name:24s} P(aprobar)={s['p_pass']:6.1%} [{lo:5.1%}-{hi:5.1%}]  "
              f"P(perder)={s['p_fail']:6.1%}  P(sin resolver)={s['p_timeout']:5.1%}  "
              f"días mediana={'-' if md is None else int(md)}  "
              f"en 5/10/15/20={s['p_pass_within'][5]:.0%}/{s['p_pass_within'][10]:.0%}/{s['p_pass_within'][15]:.0%}/{s['p_pass_within'][20]:.0%}")


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    profile = TEMPLATE_UNVERIFIED
    if "--profile" in argv:
        profile = load_profile(argv[argv.index("--profile") + 1])
        args = [a for a in args if a != argv[argv.index("--profile") + 1]]
    n_sims = 10_000
    print(f"Perfil: {profile.firm} / {profile.name}  [{'VERIFICADO' if profile.verified else 'SIN VERIFICAR: solo simulación'}]")
    mode = args[0] if args else "control"
    if mode == "control":
        print("CONTROL SINTÉTICO sin ventaja (1/3 de aciertos, objetivo 2R, riesgo $200, 1 operación por día):")
        show("control sin ventaja", control_pool(), profile, n_sims)
        print("\nCon ventaja cero y costos, la probabilidad de aprobar es el piso con el que hay que comparar cualquier estrategia.")
    elif mode == "yahoo":
        import yfinance as yf
        import lab
        sym = args[1]
        raw = yf.download(f"{sym}=F", interval="5m", period="60d", progress=False, auto_adjust=False)
        raw.columns = [c[0].lower() for c in raw.columns]
        d = lab.prepare(raw.dropna().iloc[:-1], sym)
        tr = lab.shadow_trades(d, sym, max_risk_usd=200.0)
        days = d.loc[d["rth"], "rday"].dropna().unique()
        print(f"{sym}: {len(days)} sesiones, {tr['spec'].nunique()} variantes. MUESTRA CHICA: no concluir.")
        rows = []
        for (spec, exit_), g in tr.groupby(["spec", "exit"]):
            pool = ev.pool_from_trades(g, days)
            r = ev.simulate_phase(pool, profile.evaluation, n_sims=2000, seed=1)
            rows.append((spec, exit_, int(pool.traded.sum()), r.p_pass, r.p_fail))
        df = pd.DataFrame(rows, columns=["spec", "exit", "dias_con_op", "p_pass", "p_fail"])
        top = df.sort_values("p_pass", ascending=False)
        print(top.head(8).to_string(index=False))
        b = top.iloc[0]
        gb = tr[(tr["spec"] == b["spec"]) & (tr["exit"] == b["exit"])]
        u = ev.pass_prob_uncertainty(ev.pool_from_trades(gb, days), profile.evaluation)
        print(f"\nIncertidumbre por muestra finita de la mejor ({b['spec']}/{b['exit']}): "
              f"P(aprobar) entre {u['p05']:.0%} y {u['p95']:.0%} (percentiles 5-95 al remuestrear los {len(days)} días).")
        print(f"\nMediana de P(aprobar) entre las {len(df)} variantes: {df['p_pass'].median():.1%} "
              f"(la mejor es la mejor de {len(df)} y está sesgada al alza).")
    elif mode == "csv":
        t = pd.read_csv(args[1], parse_dates=["day"])
        pool = ev.pool_from_trades(t, t["day"].unique())
        show(args[1], pool, profile, n_sims)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
