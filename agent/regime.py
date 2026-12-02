"""Clasificador de régimen con reglas fijas y simples. NO está validado estadísticamente: es una etiqueta, no una señal."""
from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd


class Regime(str, Enum):
    TREND_UP = "tendencia_alcista"
    TREND_DOWN = "tendencia_bajista"
    CONSOLIDATION = "consolidacion"
    EXPANSION = "expansion_volatilidad"
    COMPRESSION = "compresion"
    ERRATIC = "erratico_alto_riesgo"
    UNKNOWN = "desconocido"          # historia insuficiente


# Acumulación, distribución y reversión requieren estructura y volumen real: no se clasifican todavía.
MIN_BARS = 120


def features(df: pd.DataFrame) -> dict:
    """df: barras 5m con open/high/low/close/volume, ordenadas. Solo usa información hasta la última barra."""
    h, l, c, v = df["high"], df["low"], df["close"], df["volume"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    atr_ratio = float(atr.iloc[-1] / atr.iloc[-100:].median())
    ema = c.ewm(span=20, adjust=False).mean()
    slope = float((ema.iloc[-1] - ema.iloc[-11]) / atr.iloc[-1])
    tp = (h + l + c) / 3
    vwap = float((tp * v).iloc[-60:].sum() / max(v.iloc[-60:].sum(), 1))
    box = float((h.iloc[-20:].max() - l.iloc[-20:].min()) / atr.iloc[-1])
    spike = float(tr.iloc[-1] / atr.iloc[-1])
    return {"atr": float(atr.iloc[-1]), "atr_ratio": atr_ratio, "slope": slope, "vwap": vwap,
            "above_vwap": bool(c.iloc[-1] > vwap), "box_atr": box, "bar_spike": spike}


def classify(df: pd.DataFrame) -> tuple[Regime, dict]:
    if len(df) < MIN_BARS:
        return Regime.UNKNOWN, {}
    f = features(df)
    if f["atr_ratio"] > 1.8 or f["bar_spike"] > 3.5:
        return Regime.ERRATIC, f
    if f["atr_ratio"] > 1.3:
        return Regime.EXPANSION, f
    if f["atr_ratio"] < 0.7:
        return Regime.COMPRESSION, f
    if f["slope"] > 0.6 and f["above_vwap"]:
        return Regime.TREND_UP, f
    if f["slope"] < -0.6 and not f["above_vwap"]:
        return Regime.TREND_DOWN, f
    return Regime.CONSOLIDATION, f
