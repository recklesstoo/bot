"""Patrones diarios con historia larga de Yahoo (NQ=F / GC=F como proxies de MNQ / MGC).

Prueba: día de la semana, gap -> open-to-close, retorno previo -> siguiente día,
y mes. Mitad 1 = descubrimiento, mitad 2 = confirmación. Umbral |t|>3 en el total
y |t|>1.5 con el mismo signo en ambas mitades.

Uso: python explore_daily.py [TICKER]
"""
import sys
import numpy as np
import pandas as pd
import yfinance as yf

ticker = sys.argv[1] if len(sys.argv) > 1 else "NQ=F"
raw = yf.download(ticker, interval="1d", period="max", progress=False, auto_adjust=False)
raw.columns = [c[0].lower() for c in raw.columns]
d = raw[["open", "high", "low", "close"]].dropna().copy()
d["oc"] = d["close"] / d["open"] - 1                 # open -> close (sesión)
d["cc"] = d["close"].pct_change()                    # close -> close
d["gap"] = d["open"] / d["close"].shift(1) - 1       # cierre previo -> apertura
d["prev_cc"] = d["cc"].shift(1)
d = d.dropna()
mid = d.index[len(d) // 2]


def t(x):
    x = x.dropna()
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 5 and x.std() > 0 else np.nan


def report(name, series):
    a, b = series[series.index < mid], series[series.index >= mid]
    tt = t(series)
    ok = abs(tt) > 3 and abs(t(a)) > 1.5 and abs(t(b)) > 1.5 and np.sign(a.mean()) == np.sign(b.mean())
    return dict(patron=name, n=len(series), mean_bp=series.mean() * 1e4, t=tt,
                t_h1=t(a), t_h2=t(b), robusto=ok)


rows = []
for wd, g in d.groupby(d.index.dayofweek):
    rows.append(report(f"dow={wd} cc", g["cc"]))
for m, g in d.groupby(d.index.month):
    rows.append(report(f"mes={m} cc", g["cc"]))

# Gap: tras gap grande arriba/abajo, ¿la sesión continúa o revierte?
thr = d["gap"].abs().quantile(0.75)
up, dn = d[d["gap"] > thr], d[d["gap"] < -thr]
rows.append(report("gap grande ARRIBA -> oc", up["oc"]))
rows.append(report("gap grande ABAJO -> oc", dn["oc"]))
# Gap-fade: signo opuesto al gap
rows.append(report("fade gap (ret=-sign(gap)*oc)", (-np.sign(d["gap"]) * d["oc"])[d["gap"].abs() > thr]))

# Retorno previo
thr2 = d["prev_cc"].abs().quantile(0.75)
rows.append(report("ayer fuerte alza -> hoy cc", d[d["prev_cc"] > thr2]["cc"]))
rows.append(report("ayer fuerte baja -> hoy cc", d[d["prev_cc"] < -thr2]["cc"]))
rows.append(report("reversión (-sign(ayer)*hoy)", (-np.sign(d["prev_cc"]) * d["cc"])[d["prev_cc"].abs() > thr2]))

res = pd.DataFrame(rows).set_index("patron")
pd.set_option("display.width", 140)
print(f"== {ticker} diario {d.index[0].date()} -> {d.index[-1].date()} ({len(d)} días), mitades en {mid.date()}")
print(res.round(3).to_string())
print("\nRobustos:", list(res.index[res["robusto"]]) or "ninguno")
