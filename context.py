"""Contexto de premercado (conocido ANTES de operar la sesión) y etiqueta por día.

Para cada sesión calcula, con datos anteriores a la apertura: posición del precio de apertura frente al VWAP de la sesión NY
(anclado 8:00 ET) y frente al rango de Londres (3:00-7:00 ET), y el ancho del rango 9:00-9:30 frente a su mediana de los 60 días
anteriores (causal). La etiqueta combina alineación (up / dn / mix) y ancho (wide / narrow).
Se usa como llave del enrutador: solo se ejecuta la estrategia que ESE contexto ha demostrado funcionar (ver lab.select_walk_forward).
"""
import numpy as np
import pandas as pd

import lab


def premarket_context(d: pd.DataFrame, symbol: str, width_window: int = 60, min_hist: int = 10) -> pd.DataFrame:
    ctx = lab._day_context(d, symbol)
    rows, prev_close = {}, np.nan
    for day, g in d[d["rth"]].groupby("rday"):
        i0 = int(d.index.get_indexer([g.index[0]])[0])
        c = ctx.get(day, {})
        vw = d["vwap_ny"].iloc[i0 - 1] if i0 > 0 else np.nan
        o = g["open"].iloc[0]
        lon_hi, lon_lo, or_hi, or_lo = (c.get(k, np.nan) for k in ("lon_hi", "lon_lo", "or_hi", "or_lo"))
        rows[day] = dict(open=o, vwap_pos=0 if not np.isfinite(vw) else int(np.sign(o - vw)),
                         lon_pos=0 if not np.isfinite(lon_hi) else (1 if o > lon_hi else (-1 if o < lon_lo else 0)),
                         or_width=(or_hi - or_lo) / o if np.isfinite(or_hi) else np.nan,
                         gap=(o - prev_close) / prev_close if np.isfinite(prev_close) else np.nan)
        prev_close = g["close"].iloc[-1]
    df = pd.DataFrame.from_dict(rows, orient="index")
    past_med = df["or_width"].shift(1).rolling(width_window, min_periods=min_hist).median()      # causal: solo días anteriores
    df["width_bucket"] = np.where(past_med.isna() | df["or_width"].isna(), "na", np.where(df["or_width"] > past_med, "wide", "narrow"))
    align = np.where((df["vwap_pos"] > 0) & (df["lon_pos"] > 0), "up", np.where((df["vwap_pos"] < 0) & (df["lon_pos"] < 0), "dn", "mix"))
    df["label"] = [f"{a}_{w}" for a, w in zip(align, df["width_bucket"])]
    return df


def context_map(df: pd.DataFrame) -> dict:
    return df["label"].to_dict()
