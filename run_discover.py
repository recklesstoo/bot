"""Descubre qué patrones de precio tienen ventaja. Uso:
  python run_discover.py yahoo MGC|MNQ            (Yahoo 5m, ~60 días)
  python run_discover.py duka XAUUSD|USATECHIDXUSD [inicio fin]   (caché de Dukascopy; XAU->sesión MGC, Nasdaq->sesión MNQ)
"""
import sys
from datetime import date

import pandas as pd

import discover
import lab

src, sym = sys.argv[1], sys.argv[2]
if src == "yahoo":
    import yfinance as yf
    raw = yf.download(f"{sym}=F", interval="5m", period="60d", progress=False, auto_adjust=False)
    raw.columns = [c[0].lower() for c in raw.columns]
    raw, lab_sym = raw.dropna().iloc[:-1], sym
else:
    import dukascopy as dk
    a = date.fromisoformat(sys.argv[3]) if len(sys.argv) > 3 else date(2024, 1, 1)
    b = date.fromisoformat(sys.argv[4]) if len(sys.argv) > 4 else date(2025, 11, 27)
    raw = dk.resample(dk.load_cached(sym, a, b), "5min")
    lab_sym = {"XAUUSD": "MGC", "USATECHIDXUSD": "MNQ"}[sym]
if len(raw) < 500:
    sys.exit(f"muy pocos datos ({len(raw)} barras)")
d = lab.prepare(raw, lab_sym)
ds = discover.build_dataset(d, lab_sym)
days = d.loc[d["rth"], "rday"].nunique()
print(f"{sym} ({src}) sesiones={days} eventos={len(ds)} patrones={ds['pattern'].nunique()}")
pd.set_option("display.width", 150)
for col in ("r_fixed2R", "r_fixed3R"):
    st = discover.pattern_stats(ds, col, min_n=30)
    print(f"\n{col}  (exceso = R del patrón menos R de entradas al azar del mismo sentido; umbral |t_excess| con ~{ds['pattern'].nunique() * 2} pruebas: ~3.0)")
    print(st.round(3).to_string(index=False))
