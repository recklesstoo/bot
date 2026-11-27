"""Corre el laboratorio sobre Yahoo 5m (60 días). Solo humo: la muestra es chica.

Uso: python run_lab.py [MNQ|MGC]
"""
import sys
import pandas as pd
import yfinance as yf
import lab

sym = sys.argv[1] if len(sys.argv) > 1 else "MNQ"
raw = yf.download(f"{sym}=F", interval="5m", period="60d", progress=False, auto_adjust=False)
raw.columns = [c[0].lower() for c in raw.columns]
d = lab.prepare(raw.dropna().iloc[:-1], sym)
tr = lab.shadow_trades(d, sym)
print(f"{sym}: {d['rday'].nunique()} sesiones, {len(tr)} operaciones sombra "
      f"({tr['day'].nunique() if len(tr) else 0} días con señal)")
if tr.empty:
    sys.exit()
tab = (tr.groupby(["spec", "exit"])["r"].agg(n="count", mean_R="mean", win=lambda s: (s > 0).mean(), sum_R="sum")
         .round(3).sort_values("mean_R", ascending=False))
pd.set_option("display.width", 120)
print(tab.to_string())
print("\nPor salida (todas las variantes):")
print(tr.groupby("exit")["r"].agg(n="count", mean_R="mean", win=lambda s: (s > 0).mean()).round(3).to_string())
print("\nR en puntos del stop (mediana):", round(tr["R_pts"].median(), 2),
      "| costo medio por operación en R:", round(((2 * lab.TICK[sym] + 2 * lab.COMM_SIDE / lab.POINT_VALUE[sym]) / tr["R_pts"]).mean(), 3))
