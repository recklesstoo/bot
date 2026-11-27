"""Busca movimientos predecibles por hora del día en datos de Yahoo (1h).

Para cada hora (ET): retorno medio de la vela, t-stat, % alcista, y si el signo
se mantiene en ambas mitades de la muestra (descubrimiento vs. confirmación).
Corrección de Bonferroni sobre las horas probadas.

Uso: python explore_hours.py [TICKER] [PERIODO]
"""
import sys
import numpy as np
import pandas as pd
import yfinance as yf

ticker = sys.argv[1] if len(sys.argv) > 1 else "MNQ=F"
period = sys.argv[2] if len(sys.argv) > 2 else "730d"

raw = yf.download(ticker, interval="1h", period=period, progress=False, auto_adjust=False)
raw.columns = [c[0].lower() for c in raw.columns]
df = raw[["open", "high", "low", "close", "volume"]].dropna().copy()
df.index = df.index.tz_convert("America/New_York")
df = df.iloc[:-1]  # última vela puede estar abierta
df["ret"] = df["close"] / df["open"] - 1
df["hour"] = df.index.hour
df["date"] = df.index.date
mid = df.index[len(df) // 2]


def tstat(x):
    x = x.dropna()
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


rows = []
for h, g in df.groupby("hour"):
    a, b = g[g.index < mid]["ret"], g[g.index >= mid]["ret"]
    rows.append(dict(hour=h, n=len(g), mean_bp=g["ret"].mean() * 1e4, t=tstat(g["ret"]),
                     up_pct=(g["ret"] > 0).mean(), t_h1=tstat(a), t_h2=tstat(b),
                     same_sign=np.sign(a.mean()) == np.sign(b.mean())))
res = pd.DataFrame(rows).set_index("hour")
k = len(res)
bonf_t = 3.0  # |t| ~ 3 ≈ p<0.003; umbral aprox. de Bonferroni para ~24 pruebas
res["robust"] = (res["t"].abs() > bonf_t) & res["same_sign"] & (res["t_h1"].abs() > 1.5) & (res["t_h2"].abs() > 1.5)
pd.set_option("display.width", 140)
print(f"== {ticker} 1h, {df.index[0].date()} -> {df.index[-1].date()}, {len(df)} velas | mitades cortan en {mid.date()}")
print(res.round(3).to_string())
print("\nHoras robustas:", list(res.index[res["robust"]]) or "ninguna")

# Patrón entre sesiones: retorno overnight (cierre 17h -> abre 9h) vs retorno 9h-16h
d = df.groupby("date")
ov = d.apply(lambda g: g[g["hour"] < 9]["ret"].sum() if (g["hour"] < 9).any() else np.nan)
rth = d.apply(lambda g: g[(g["hour"] >= 9) & (g["hour"] < 16)]["ret"].sum())
first = d.apply(lambda g: g[g["hour"] == 9]["ret"].sum() if (g["hour"] == 9).any() else np.nan)
rest = d.apply(lambda g: g[(g["hour"] >= 10) & (g["hour"] < 16)]["ret"].sum())
for name, x, y in [("overnight -> RTH", ov, rth), ("primera hora -> resto RTH", first, rest)]:
    m = pd.concat([x, y], axis=1).dropna()
    c = m.corr().iloc[0, 1]
    print(f"{name}: n={len(m)} corr={c:.3f} t≈{c * np.sqrt((len(m) - 2) / (1 - c ** 2)):.2f}")
