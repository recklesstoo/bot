"""Descarga de velas de 1 minuto desde el datafeed público de Dukascopy (BID), sin librerías externas.

OJO: son datos de CFD/spot (XAU/USD, Nasdaq-100 CFD), NO de los futuros MGC/MNQ: sin volumen real de bolsa
(el volumen es de ticks cotizados), sin roll de contratos y con otro horario de apertura.
Formato diario: https://datafeed.dukascopy.com/datafeed/{SIMBOLO}/{AAAA}/{MM-1}/{DD}/BID_candles_min_1.bi5
(LZMA; registros de 24 bytes big-endian: segundos desde 00:00 UTC, open, close, low, high, volumen float).
"""
import lzma
import struct
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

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


def _download(sym: str, day: date, timeout: int = 30) -> bytes | None:
    """Bytes crudos del día; b'' si no hay datos (404); lanza si hay error de red."""
    req = urllib.request.Request(day_url(sym, day), headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return b""
        raise


def download_with_retry(sym: str, day: date, tries: int = 8, sleep=time.sleep) -> bytes:
    """Dukascopy limita la frecuencia (429) y el proxy a veces corta la conexión: reintenta con espera creciente."""
    for k in range(tries):
        try:
            return _download(sym, day)
        except urllib.error.HTTPError as e:
            wait = min(20.0 * (k + 1), 90.0) if e.code == 429 else min(10.0 * (k + 1), 60.0)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            wait = min(10.0 * (k + 1), 60.0)
        if k == tries - 1:
            raise RuntimeError(f"{sym} {day}: sin respuesta tras {tries} intentos")
        sleep(wait)


def fetch_range(sym: str, start: date, end: date, cache_dir: str | Path = "data/dukascopy", pause: float = 1.2,
                sleep=time.sleep, log=None) -> pd.DataFrame:
    """Velas de 1 min entre start y end (incluidos). Guarda los bytes crudos de cada día en caché (vacío = sin datos)
    y no vuelve a pedir lo ya descargado. Salta los sábados."""
    cdir = Path(cache_dir) / sym
    cdir.mkdir(parents=True, exist_ok=True)
    frames, d = [], start
    while d <= end:
        if d.weekday() != 5:
            f = cdir / f"{d.isoformat()}.bi5"
            if not f.exists():
                f.write_bytes(download_with_retry(sym, d, sleep=sleep))
                sleep(pause)
                if log and d.day == 1:
                    log(f"{sym} {d}")
            raw = f.read_bytes()
            if raw:
                frames.append(parse_candles(raw, d, SCALE[sym]))
        d += timedelta(days=1)
    return pd.concat(frames) if frames else pd.DataFrame(columns=["open", "high", "low", "close", "volume"])


def fetch_day(sym: str, day: date) -> pd.DataFrame:
    raw = download_with_retry(sym, day)
    return parse_candles(raw, day, SCALE[sym]) if raw else pd.DataFrame(columns=["open", "high", "low", "close", "volume"])


def resample(df1m: pd.DataFrame, rule: str = "5min") -> pd.DataFrame:
    return df1m.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last",
                                    "volume": "sum"}).dropna(subset=["open"])


def load_cached(sym: str, start: date, end: date, cache_dir: str | Path = "data/dukascopy") -> pd.DataFrame:
    """Lee SOLO lo ya descargado (no toca la red)."""
    frames, d = [], start
    while d <= end:
        f = Path(cache_dir) / sym / f"{d.isoformat()}.bi5"
        if d.weekday() != 5 and f.exists() and f.stat().st_size:
            frames.append(parse_candles(f.read_bytes(), d, SCALE[sym]))
        d += timedelta(days=1)
    return pd.concat(frames) if frames else pd.DataFrame(columns=["open", "high", "low", "close", "volume"])


# ----------------------------------------------------------------------------- velas de 1 hora (un archivo por mes)
HOUR_URL = "https://datafeed.dukascopy.com/datafeed/{sym}/{y}/{m:02d}/BID_candles_hour_1.bi5"


def hour_url(sym: str, year: int, month: int) -> str:
    return HOUR_URL.format(sym=sym, y=year, m=month - 1)          # el mes va en base 0


def parse_hour_month(raw: bytes, year: int, month: int, scale: float) -> pd.DataFrame:
    """Un archivo = un mes de velas de 1 hora; el offset está en segundos desde el inicio del mes (UTC)."""
    data = lzma.decompress(raw) if raw else b""
    rows = [struct.unpack(">IIIIIf", data[i * 24:(i + 1) * 24]) for i in range(len(data) // 24)]
    base = datetime(year, month, 1, tzinfo=timezone.utc)
    idx = [base + timedelta(seconds=r[0]) for r in rows]
    df = pd.DataFrame({"open": [r[1] / scale for r in rows], "close": [r[2] / scale for r in rows],
                       "low": [r[3] / scale for r in rows], "high": [r[4] / scale for r in rows],
                       "volume": [float(r[5]) for r in rows]}, index=pd.DatetimeIndex(idx))
    return df[["open", "high", "low", "close", "volume"]]


def download_hour_month(sym: str, year: int, month: int, tries: int = 15, sleep=time.sleep, timeout: int = 30) -> bytes:
    req = urllib.request.Request(hour_url(sym, year, month), headers={"User-Agent": "Mozilla/5.0"})
    for k in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b""
            wait = min(20.0 * (k + 1), 90.0) if e.code == 429 else min(10.0 * (k + 1), 60.0)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            wait = min(10.0 * (k + 1), 60.0)
        if k == tries - 1:
            raise RuntimeError(f"{sym} {year}-{month:02d}: sin respuesta tras {tries} intentos")
        sleep(wait)


def fetch_hourly(sym: str, start: tuple[int, int], end: tuple[int, int], cache_dir: str | Path = "data/dukascopy",
                 sleep=time.sleep, log=None, download_missing: bool = True) -> pd.DataFrame:
    """Velas de 1 h entre (año, mes) inicial y final, ambos incluidos. Caché por mes; reanuda donde se quedó."""
    cdir = Path(cache_dir) / sym
    cdir.mkdir(parents=True, exist_ok=True)
    frames, (y, m) = [], start
    while (y, m) <= end:
        f = cdir / f"hour_{y}-{m:02d}.bi5"
        if not f.exists() and download_missing:
            f.write_bytes(download_hour_month(sym, y, m, sleep=sleep))
            if log:
                log(f"{sym} {y}-{m:02d} listo")
        if f.exists() and f.stat().st_size:
            frames.append(parse_hour_month(f.read_bytes(), y, m, SCALE[sym]))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return pd.concat(frames) if frames else pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
