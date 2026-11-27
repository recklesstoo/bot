"""Prueba de la estrategia con datos de Yahoo Finance.

Uso: python check_yahoo.py [TICKER] [INTERVALO] [PERIODO]
Ej.: python check_yahoo.py BTC-USD 15m 60d
"""
import sys
import pandas as pd
import yfinance as yf
from strategy import add_signals, drop_open_candle, simulate

ticker = sys.argv[1] if len(sys.argv) > 1 else "BTC-USD"
interval = sys.argv[2] if len(sys.argv) > 2 else "15m"
period = sys.argv[3] if len(sys.argv) > 3 else "60d"
tf_sec = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "1d": 86400}[interval]

raw = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
if raw.empty:
    sys.exit("Yahoo no devolvió datos")
raw.columns = [c[0].lower() for c in raw.columns]  # MultiIndex -> nombres planos
df = raw[["open", "high", "low", "close", "volume"]].dropna()
df = drop_open_candle(df, tf_sec)

sig = add_signals(df).dropna()
print(f"{ticker} {interval}: {len(df)} velas cerradas, {df.index[0]} -> {df.index[-1]}")
print(f"Señales entry={int(sig['entry'].sum())} exit={int(sig['exit'].sum())}")

tr = simulate(df)
if tr.empty:
    print("Sin operaciones en el período")
else:
    wins = (tr["ret"] > 0).mean()
    print(f"Operaciones={len(tr)} win_rate={wins:.1%} "
          f"ret_medio={tr['ret'].mean():.3%} total={((1 + tr['ret']).prod() - 1):.2%}")
    print(tr["why"].value_counts().to_string())
