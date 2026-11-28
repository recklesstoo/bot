"""Descarga de velas de 1 minuto desde el datafeed público de Dukascopy (BID), sin librerías externas.

OJO: son datos de CFD/spot (XAU/USD, Nasdaq-100 CFD), NO de los futuros MGC/MNQ: sin volumen real de bolsa
(el volumen es de ticks cotizados), sin roll de contratos y con otro horario de apertura.
Formato diario: https://datafeed.dukascopy.com/datafeed/{SIMBOLO}/{AAAA}/{MM-1}/{DD}/BID_candles_min_1.bi5
(LZMA; registros de 24 bytes big-endian: segundos desde 00:00 UTC, open, close, low, high, volumen float).
"""
import lzma
import struct
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

import pandas as pd

SCALE = {"XAUUSD": 1000.0, "USATECHIDXUSD": 1000.0, "USA500IDXUSD": 1000.0}
URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m:02d}/{d:02d}/BID_candles_min_1.bi5"


def day_url(sym: str, day: date) -> str:
    return URL.format(sym=sym, y=day.year, m=day.month - 1, d=day.day)   # el mes va en base 0


def parse_candles(raw: bytes, day: date, scale: float) -> pd.DataFrame:
    data = lzma.decompress(raw) if raw else b""
    n = len(data) // 24
    rows = [struct.unpack(">IIIIIf", data[i * 24:(i + 1) * 24]) for i in range(n)]
    base = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    idx = [base + timedelta(seconds=r[0]) for r in rows]
    df = pd.DataFrame({"open": [r[1] / scale for r in rows], "close": [r[2] / scale for r in rows],
                       "low": [r[3] / scale for r in rows], "high": [r[4] / scale for r in rows],
                       "volume": [float(r[5]) for r in rows]}, index=pd.DatetimeIndex(idx))
    return df[["open", "high", "low", "close", "volume"]]


def fetch_day(sym: str, day: date, timeout: int = 30) -> pd.DataFrame:
    req = urllib.request.Request(day_url(sym, day), headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        raise
    return parse_candles(raw, day, SCALE[sym])


def resample(df1m: pd.DataFrame, rule: str = "5min") -> pd.DataFrame:
    return df1m.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                    "volume": "sum"}).dropna(subset=["open"])
