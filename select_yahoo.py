"""Selección de estrategias con Yahoo (5m, ~60 días) para el plan Apex 50K EOD: $400 de riesgo, hasta 2 op/día.

Qué hace: simula todas las variantes x salidas (sombra), las ordena con t-stat, consistencia entre mitades y
bootstrap, y evalúa contra el plan de evaluación + fondeada. Con ~50 sesiones esto ORDENA y DESCARTA; no demuestra.
Uso: python select_yahoo.py MNQ|MGC
"""
import sys

import numpy as np
import pandas as pd
import yfinance as yf

import lab
from fund import evalsim as ev
from fund.apex import apex_50k_eod

sym = sys.argv[1] if len(sys.argv) > 1 else "MNQ"
RISK = 400.0
raw = yf.download(f"{sym}=F", interval="5m", period="60d", progress=False, auto_adjust=False)
raw.columns = [c[0].lower() for c in raw.columns]
d = lab.prepare(raw.dropna().iloc[:-1], sym)
days = d.loc[d["rth"], "rday"].dropna().unique()
tr = lab.shadow_trades(d, sym, max_risk_usd=RISK)
K = tr.groupby(["spec", "exit"]).ngroups
print(f"{sym}: {len(days)} sesiones, {len(tr)} operaciones sombra, {K} combinaciones variante x salida (riesgo ${RISK:.0f}, tope 10 contratos)")

mid = np.sort(days)[len(days) // 2]
rng = np.random.default_rng(0)
rows = []
for (spec, ex), g in tr.groupby(["spec", "exit"]):
    r = g["r"].to_numpy()
    n = len(r)
    if n < 10:
        continue
    t = r.mean() / (r.std(ddof=1) / np.sqrt(n)) if r.std() > 0 else 0.0
    a, b = g[g["day"] < mid]["r"], g[g["day"] >= mid]["r"]
    boot = np.array([rng.choice(r, n).mean() for _ in range(1000)])
    rows.append(dict(spec=spec, exit=ex, n=n, win=(r > 0).mean(), mean_R=r.mean(), t=t, h1=a.mean() if len(a) else np.nan,
                     h2=b.mean() if len(b) else np.nan, p05=np.percentile(boot, 5), pnl=g["pnl_usd"].sum()))
df = pd.DataFrame(rows)
df["ambas_mitades"] = (df["h1"] > 0) & (df["h2"] > 0)
t_bonf = 3.3  # ~Bonferroni para ~70 pruebas (p < 0.05/70, bilateral)
print(f"Umbral de |t| con corrección por {K} pruebas: ~{t_bonf}")
pd.set_option("display.width", 160)
top = df.sort_values("t", ascending=False).head(12)
print(top.round(3).to_string(index=False))
print(f"\nCombinaciones con n>=10: {len(df)} | mean_R>0: {(df['mean_R'] > 0).sum()} | positivas en ambas mitades: {df['ambas_mitades'].sum()}"
      f" | |t|>={t_bonf}: {(df['t'].abs() >= t_bonf).sum()}")
short = df[df["ambas_mitades"] & (df["n"] >= 12)].sort_values("t", ascending=False)
print("\nPRESELECCIÓN (n>=12 y positiva en las dos mitades; son HIPÓTESIS a validar en TraderOS):")
print(short[["spec", "exit", "n", "win", "mean_R", "t", "h1", "h2"]].round(3).head(10).to_string(index=False) if len(short) else "  ninguna")
by_spec = (short.groupby("spec")["mean_R"].agg(["count", "mean"]).sort_values("count", ascending=False))
if len(by_spec):
    print("\nVariantes que aparecen en la preselección (nº de salidas que la acompañan):")
    print(by_spec.round(3).to_string())

# --- selector walk-forward, hasta 2 operaciones por día, y plan Apex
prof = apex_50k_eod()
picks = lab.select_walk_forward(tr, k_shrink=30, min_n=15, max_per_day=2)
print(f"\nSelector walk-forward (solo pasado, hasta 2 op/día): {len(picks)} operaciones en {picks['day'].nunique() if len(picks) else 0} días")
if len(picks) >= 8:
    pool = ev.pool_from_trades(picks, days)
    print(f"  resultado de las elegidas: R medio {picks['r'].mean():+.2f}, aciertos {(picks['r'] > 0).mean():.0%}, P&L ${picks['pnl_usd'].sum():,.0f}")
    print(f"  composición: {picks.groupby(['spec', 'exit']).size().sort_values(ascending=False).head(5).to_dict()}")
    r = ev.simulate_phase(pool, prof.evaluation, n_sims=3000, seed=1)
    u = ev.pass_prob_uncertainty(pool, prof.evaluation, n_outer=60, n_inner=60)
    print(f"  evaluación Apex: P(aprobar)={r.p_pass:.0%}, P(perder)={r.p_fail:.0%}; por muestra finita {u['p05']:.0%}-{u['p95']:.0%}")
else:
    print("  muy pocas operaciones elegidas: el historial de Yahoo no alcanza para que el selector aprenda.")
