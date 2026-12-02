"""Broker simulado. Aplica costos y resuelve el bracket con precios que se le entregan; no toca ningún mercado."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from lab import POINT_VALUE, TICK


@dataclass
class Position:
    order_id: str
    symbol: str
    side: str
    contracts: int
    entry: float
    stop: float
    target: Optional[float]


class PaperBroker:
    is_paper = True

    def __init__(self, slippage_ticks: float = 1.0, comm_side: float = 0.5):
        self.slip, self.comm = slippage_ticks, comm_side
        self.positions: dict[str, Position] = {}
        self.closed: list[dict] = []

    def submit_bracket(self, order_id: str, symbol: str, side: str, contracts: int, entry: float,
                       stop: float, target: Optional[float]) -> Position:
        if stop is None:
            raise ValueError("stop obligatorio")
        sl = self.slip * TICK[symbol]
        fill = entry + sl if side == "long" else entry - sl     # deslizamiento en contra
        pos = Position(order_id, symbol, side, contracts, fill, stop, target)
        self.positions[order_id] = pos
        return pos

    def on_price(self, symbol: str, high: float, low: float) -> list[dict]:
        """Resuelve posiciones con una barra. Si stop y objetivo caen en la misma barra, cuenta el stop."""
        out = []
        for oid, p in list(self.positions.items()):
            if p.symbol != symbol:
                continue
            hit_stop = low <= p.stop if p.side == "long" else high >= p.stop
            hit_tgt = p.target is not None and (high >= p.target if p.side == "long" else low <= p.target)
            if not (hit_stop or hit_tgt):
                continue
            exit_px = p.stop if hit_stop else p.target
            sl = self.slip * TICK[symbol] if hit_stop else 0.0
            exit_px = exit_px - sl if p.side == "long" else exit_px + sl
            pts = (exit_px - p.entry) if p.side == "long" else (p.entry - exit_px)
            pnl = pts * POINT_VALUE[symbol] * p.contracts - 2 * self.comm * p.contracts
            rec = {"order_id": oid, "symbol": symbol, "side": p.side, "contracts": p.contracts,
                   "entry": p.entry, "exit": exit_px, "pnl": round(pnl, 2), "reason": "stop" if hit_stop else "target"}
            del self.positions[oid]
            self.closed.append(rec)
            out.append(rec)
        return out

    def flatten_all(self) -> int:
        n = len(self.positions)
        self.positions.clear()
        return n
