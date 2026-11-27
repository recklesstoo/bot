"""Prueba limpia (sin solapamiento) de si una ventana predice la siguiente. Yahoo 1h.

Cada par usa ventanas disjuntas: la señal se conoce ANTES de abrir la ventana a predecir.
Se reporta P(misma dirección), t del retorno siguiente condicionado al signo previo,
y consistencia en dos mitades.

Uso: python explore_sessions.py TICKER
"""
import sys
import numpy as np
import pandas as pd
import yfinance as yf

ticker = sys.argv[1] if len(sys.argv) > 1 else "MNQ=F"
raw = yf.download(ticker, interval="1h", period="730d", progress=False, auto_adjust=False)
raw.columns = [c[0].lower() for c in raw.columns]
df = raw[["open", "close"]].dropna().iloc[:-1].copy()
df.index = df.index.tz_convert("America/New_York")
df["ret"] = df["close"] / df["open"] - 1
# fecha de sesión: las velas de 18:00 en adelante pertenecen al día siguiente
df["sday"] = (df.index + pd.Timedelta(hours=6)).date
h = df.index.hour


def window(start, end):
    """Suma de retornos de velas con hora en [start,end) respetando el cruce de medianoche."""
    m = (h >= start) | (h < end) if start > end else (h >= start) & (h < end)
    return df[m].groupby("sday")["ret"].sum()


PAIRS = {
    "18-04 (Asia) -> 04-11 (Londres/preNY)": ((18, 4), (4, 11)),
    "18-09 (overnight) -> 09-16 (RTH)": ((18, 9), (9, 16)),
    "18-11 (overnight+mañana) -> 11-16 (tarde)": ((18, 11), (11, 16)),
    "09-10 (1ª hora) -> 10-16 (resto RTH)": ((9, 10), (10, 16)),
    "09-12 (mañana RTH) -> 12-16 (tarde RTH)": ((9, 12), (12, 16)),
}
mid = df["sday"].iloc[len(df) // 2]
print(f"== {ticker} 1h, {df.index[0].date()} -> {df.index[-1].date()}")
print(f"{'par':45s} {'n':>4s} {'P(mismo)':>8s} {'corr':>6s} {'t':>5s} {'t_h1':>5s} {'t_h2':>5s}")
for name, (a, b) in PAIRS.items():
    x, y = window(*a), window(*b)
    m = pd.concat([x, y], axis=1, keys=["x", "y"]).dropna()
    m = m[(m["x"] != 0) & (m["y"] != 0)]

    def tt(mm):
        c = mm.corr().iloc[0, 1]
        return c * np.sqrt((len(mm) - 2) / (1 - c ** 2)) if len(mm) > 10 else np.nan
    same = (np.sign(m["x"]) == np.sign(m["y"])).mean()
    h1, h2 = m[m.index < mid], m[m.index >= mid]
    print(f"{name:45s} {len(m):4d} {same:8.1%} {m.corr().iloc[0,1]:6.3f} {tt(m):5.2f} {tt(h1):5.2f} {tt(h2):5.2f}")
