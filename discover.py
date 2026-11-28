"""Descubrimiento de patrones de precio: dataset de eventos con resultado en R y estadísticas honestas.

Para cada patrón de `patterns.EVENTS` toma TODAS las señales de la sesión (con enfriamiento), entra en la apertura de la
barra siguiente, y mide el resultado con las mismas salidas y costos del laboratorio (`fixed2R`, `fixed3R`).
Las señales solapadas no son independientes: el t-stat es optimista. Mitades, control aleatorio del mismo sentido y umbral de Bonferroni, para no engañarse.
"""
import numpy as np
import pandas as pd

import lab
import patterns as P


def build_dataset(d: pd.DataFrame, symbol: str, events=None, cooldown: int = 6, end_buffer_min: int = 60,
                  exits=("fixed2R", "fixed3R"), n_null: int = 4, seed: int = 0) -> pd.DataFrame:
    events = events or P.EVENTS
    rng = np.random.default_rng(seed)
    tick = lab.TICK[symbol]
    pf = P.pattern_frame(d)
    (oh, om), (ch, cm) = lab.SESSION[symbol]
    sess_min = (ch * 60 + cm) - (oh * 60 + om)
    last_ok = (sess_min - end_buffer_min) // lab.BAR_MIN
    H, L = d["high"].to_numpy(float), d["low"].to_numpy(float)
    rows = []
    for day, g in d[d["rth"]].groupby("rday"):
        if len(g) < 0.9 * (sess_min // lab.BAR_MIN):
            continue
        g0 = int(d.index.get_indexer([g.index[0]])[0])
        gp = pf.iloc[g0:g0 + len(g)]
        for name, (col, side, stopfn) in events.items():
            flag = gp[col].to_numpy(bool)
            last = -10**9
            for k in np.flatnonzero(flag):
                if k < 2 or k > min(last_ok, len(g) - 3) or k - last < cooldown:
                    continue
                stop = stopfn(H, L, g0 + k, tick, 3)
                feat = dict(day=day, t=g.index[k], pattern=name, side=side,
                            tod=int((g.index[k].hour * 60 + g.index[k].minute) - (oh * 60 + om)),
                            rvol=float(g["rvol"].iloc[k]), atr_pct=float(g["atr"].iloc[k] / g["close"].iloc[k]),
                            vwap_dist=float((g["close"].iloc[k] - g["vwap"].iloc[k]) / g["atr"].iloc[k]),
                            hh=bool(gp["hh"].iloc[k]), hl=bool(gp["hl"].iloc[k]), lh=bool(gp["lh"].iloc[k]), ll=bool(gp["ll"].iloc[k]),
                            eq_high=bool(gp["eq_high"].iloc[k]), eq_low=bool(gp["eq_low"].iloc[k]), dow=g.index[k].dayofweek)
                # control: entradas ALEATORIAS DEL MISMO SENTIDO en la misma sesión, con la misma distancia de stop.
                # Resta la deriva del mercado (un espejo no la quita: la duplica).
                dist = abs(float(g["close"].iloc[k]) - stop)
                ks = rng.integers(2, max(3, min(last_ok, len(g) - 3)), n_null)
                ok = False
                for ex in exits:
                    res = lab.simulate_trade(g, k, side, stop, ex, symbol)
                    nulls = []
                    for kk in ks:
                        c0 = float(g["close"].iloc[kk])
                        rn = lab.simulate_trade(g, int(kk), side, c0 - side * dist, ex, symbol)
                        if rn:
                            nulls.append(rn[0])
                    feat[f"r_{ex}"] = res[0] if res else np.nan
                    feat[f"rn_{ex}"] = float(np.mean(nulls)) if nulls else np.nan
                    ok |= res is not None
                if ok:
                    rows.append(feat)
                    last = k
    return pd.DataFrame(rows)


def pattern_stats(ds: pd.DataFrame, exit_col: str = "r_fixed2R", min_n: int = 30) -> pd.DataFrame:
    """Por patrón: n, % ganadoras, R medio, t, mitades, y EXCESO sobre entradas aleatorias del mismo sentido (paired).
    El exceso es lo que importa: si el patrón no gana a una entrada al azar, solo hay deriva de mercado."""
    mid = ds["day"].sort_values().iloc[len(ds) // 2]
    mirror = exit_col.replace("r_", "rn_", 1)
    out = []
    for name, g in ds.groupby("pattern"):
        r = g[exit_col].dropna()
        if len(r) < min_n:
            continue
        a, b = g[g["day"] < mid][exit_col].dropna(), g[g["day"] >= mid][exit_col].dropna()
        t = r.mean() / (r.std(ddof=1) / np.sqrt(len(r))) if r.std() > 0 else 0.0
        diff = (g[exit_col] - g[mirror]).dropna() if mirror in g else pd.Series(dtype=float)
        t_ex = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 2 and diff.std() > 0 else np.nan
        da = (a - g.loc[a.index, mirror]).dropna() if mirror in g else pd.Series(dtype=float)
        db = (b - g.loc[b.index, mirror]).dropna() if mirror in g else pd.Series(dtype=float)
        out.append(dict(pattern=name, n=len(r), win=(r > 0).mean(), mean_R=r.mean(), t=t,
                        excess_R=diff.mean() if len(diff) else np.nan, t_excess=t_ex,
                        ex_h1=da.mean() if len(da) else np.nan, ex_h2=db.mean() if len(db) else np.nan,
                        dias=g["day"].nunique()))
    return pd.DataFrame(out).sort_values("t_excess", ascending=False)
