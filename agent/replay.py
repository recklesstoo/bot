"""Repaso: pasa barras históricas por el agente, barra a barra y sin mirar el futuro. Sirve para OBSERVER/ensayos."""
from __future__ import annotations

import pandas as pd

from .orchestrator import Agent
from .regime import MIN_BARS


def replay(df: pd.DataFrame, symbol: str, agent: Agent, bar_minutes: int = 5) -> int:
    """df con índice de tiempo UTC y columnas open/high/low/close/volume. Devuelve barras evaluadas."""
    n = 0
    for i in range(MIN_BARS, len(df)):
        now = (df.index[i] + pd.Timedelta(minutes=bar_minutes)).to_pydatetime()   # decide al cierre de la barra
        agent.on_bar(symbol, df.iloc[: i + 1], now)
        n += 1
    return n
