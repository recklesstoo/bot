"""Order flow con procedencia explícita: 'real' (ticks con lado agresor) o 'approx' (calculado desde velas)."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FlowBar:
    ts: pd.Timestamp
    bid_vol: float      # volumen ejecutado contra el bid (vendedor agresor)
    ask_vol: float      # volumen ejecutado contra el ask (comprador agresor)
    source: str         # "real" | "approx"

    @property
    def delta(self) -> float:
        return self.ask_vol - self.bid_vol


def approx_from_ohlcv(df: pd.DataFrame) -> list[FlowBar]:
    """APROXIMACIÓN: reparte el volumen según dónde cerró la vela. No es delta real; nunca se marca como 'real'."""
    out = []
    for ts, r in df.iterrows():
        rng = r["high"] - r["low"]
        up = 0.5 if rng <= 0 else (r["close"] - r["low"]) / rng
        out.append(FlowBar(ts, r["volume"] * (1 - up), r["volume"] * up, "approx"))
    return out


def is_real(bars: list[FlowBar]) -> bool:
    return bool(bars) and all(b.source == "real" for b in bars)


def cvd(bars: list[FlowBar]) -> list[float]:
    s, out = 0.0, []
    for b in bars:
        s += b.delta
        out.append(s)
    return out


def divergence(prices: list[float], cum_delta: list[float], lookback: int = 10) -> str | None:
    """'bajista': el precio hace un máximo nuevo y el CVD no. 'alcista': mínimo nuevo en precio y no en CVD."""
    if len(prices) < lookback + 1:
        return None
    p, d = prices[-1], cum_delta[-1]
    if p > max(prices[-lookback - 1:-1]) and d <= max(cum_delta[-lookback - 1:-1]):
        return "bajista"
    if p < min(prices[-lookback - 1:-1]) and d >= min(cum_delta[-lookback - 1:-1]):
        return "alcista"
    return None
