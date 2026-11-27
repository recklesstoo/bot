"""Estrategia 'EMA SmartFlow' como funciones puras (sin exchange, sin red).

Entrada: DataFrame con columnas open, high, low, close, volume (velas CERRADAS).
Se usa igual en la prueba con Yahoo, en TraderOS y en el bot en vivo.
"""
import numpy as np
import pandas as pd

EMA_FAST, EMA_SLOW = 20, 50
RSI_PERIOD, ATR_PERIOD, VOL_PERIOD = 14, 14, 20
RSI_LO, RSI_HI, RSI_EXIT = 45, 60, 70
VOL_MULT = 1.2
SL_ATR, TP_ATR = 1.0, 2.0


def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def rsi(s: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0.0).ewm(span=period, adjust=False).mean()
    dn = (-d.clip(upper=0.0)).ewm(span=period, adjust=False).mean()
    return 100 - 100 / (1 + up / (dn + 1e-9))


def atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema20"] = ema(out["close"], EMA_FAST)
    out["ema50"] = ema(out["close"], EMA_SLOW)
    out["rsi14"] = rsi(out["close"])
    out["atr14"] = atr(out)
    out["vol_ma20"] = out["volume"].rolling(VOL_PERIOD).mean()
    return out


def add_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega columnas booleanas `entry` y `exit` por vela (vectorizado)."""
    d = add_indicators(df)
    cross_up = (d["ema20"].shift(1) <= d["ema50"].shift(1)) & (d["ema20"] > d["ema50"])
    d["entry"] = (cross_up
                  & (d["rsi14"] > RSI_LO) & (d["rsi14"] < RSI_HI)
                  & (d["volume"] > VOL_MULT * d["vol_ma20"])
                  & (d["close"] > d["ema20"]))
    d["exit"] = (d["ema20"] < d["ema50"]) | (d["rsi14"] > RSI_EXIT)
    return d


def drop_open_candle(df: pd.DataFrame, timeframe_seconds: int, now=None) -> pd.DataFrame:
    """Quita la última vela si todavía no cerró (evita señales falsas)."""
    if df.empty:
        return df
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    last_open = df.index[-1]
    if last_open + pd.Timedelta(seconds=timeframe_seconds) > now:
        return df.iloc[:-1]
    return df


def simulate(df: pd.DataFrame, fee: float = 0.001, slippage: float = 0.0005) -> pd.DataFrame:
    """Simulación mínima de un solo activo, long-only, SL/TP por ATR.

    Solo para verificar que la lógica opera de forma coherente; el backtest
    serio se hace en TraderOS. Entra en el open de la vela siguiente a la señal.
    """
    d = add_signals(df).dropna()
    trades, pos = [], None
    for i in range(len(d) - 1):
        row, nxt = d.iloc[i], d.iloc[i + 1]
        if pos is None:
            if row["entry"]:
                px = nxt["open"] * (1 + slippage)
                a = row["atr14"]
                pos = dict(t_in=d.index[i + 1], px_in=px, sl=px - SL_ATR * a, tp=px + TP_ATR * a)
            continue
        exit_px = None
        if nxt["low"] <= pos["sl"]:
            exit_px, why = pos["sl"], "SL"
        elif nxt["high"] >= pos["tp"]:
            exit_px, why = pos["tp"], "TP"
        elif row["exit"]:
            exit_px, why = nxt["open"], "SIGNAL"
        if exit_px is not None:
            exit_px *= (1 - slippage)
            ret = exit_px / pos["px_in"] - 1 - 2 * fee
            trades.append(dict(t_in=pos["t_in"], t_out=d.index[i + 1], px_in=pos["px_in"],
                               px_out=exit_px, why=why, ret=ret))
            pos = None
    return pd.DataFrame(trades)
