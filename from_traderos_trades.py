"""Convierte las operaciones de un backtest de TraderOS (get_backtest_trades, JSON) en el pool del simulador de fondeo
y simula la evaluación de Apex 50K EOD con datos REALES.

Uso: python from_traderos_trades.py archivo.json [valor_punto]   (MGC 10, MNQ 2)
MAE/MFE en USD = pct del precio de entrada x entrada x contratos x valor del punto.
"""
import json
import sys

import numpy as np
import pandas as pd

from fund import evalsim as ev
from fund.apex import apex_50k_eod

path = sys.argv[1]
pv = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
tr = pd.DataFrame(json.load(open(path))["trades"])
tr["day"] = pd.to_datetime(tr["entry_ts"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
tr["mae_usd"] = -tr["mae_pct"].abs() / 100 * tr["entry_price"] * tr["qty"] * pv
tr["mfe_usd"] = tr["mfe_pct"].abs() / 100 * tr["entry_price"] * tr["qty"] * pv
tr["pnl_usd"] = tr["pnl"]
tr = tr.sort_values("entry_ts")
days = pd.bdate_range(tr["day"].min(), tr["day"].max())
print(f"{len(tr)} operaciones, {tr['day'].nunique()} días con operación de {len(days)} sesiones; "
      f"lados: {tr['side'].value_counts().to_dict()}")
print(f"expectativa ${tr['pnl_usd'].mean():+.1f}/op, R medio {tr['r_multiple'].mean():+.3f}, aciertos {(tr['pnl_usd'] > 0).mean():.1%}, "
      f"contratos medianos {int(tr['qty'].median())} (máx {int(tr['qty'].max())})")
pool = ev.pool_from_trades(tr[["day", "pnl_usd", "mae_usd", "mfe_usd"]], days)
prof = apex_50k_eod()
print(f"\nApex 50K EOD (SIN VERIFICAR): DD $2.000, objetivo $3.000, 21 sesiones, pool de {len(pool)} sesiones reales")
for label, pol in (("sin reducción de riesgo", None), ("con reducción de riesgo", ev.taper_policy(400.0))):
    r = ev.simulate_phase(pool, prof.evaluation, n_sims=10_000, seed=3, policy=pol)
    s = r.summary()
    b = ev.business_summary(prof, r)
    print(f"  {label:26s} P(aprobar)={s['p_pass']:5.1%} (MC {s['ci95_pass_mc'][0]:.1%}-{s['ci95_pass_mc'][1]:.1%})  P(perder)={s['p_fail']:5.1%}  "
          f"P(vence)={s['p_timeout']:5.1%}  costo por aprobada={'-' if not b['cost_per_approved'] else '$%.0f' % b['cost_per_approved']}")
u = ev.pass_prob_uncertainty(pool, prof.evaluation, n_outer=120, n_inner=120)
print(f"  incertidumbre por muestra finita: P(aprobar) entre {u['p05']:.0%} y {u['p95']:.0%} (percentiles 5-95)")
print("\nPor año (exit): ", tr.groupby(tr["day"].dt.year)["pnl_usd"].agg(['count', 'sum']).round(0).to_dict('index'))
