"""Base de datos de operaciones, decisiones e incidentes, y reporte de sesión."""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades(id INTEGER PRIMARY KEY, ts TEXT, day TEXT, account TEXT, symbol TEXT, side TEXT,
  strategy TEXT, regime TEXT, score REAL, contracts INTEGER, entry REAL, exit REAL, pnl REAL, mae REAL, mfe REAL,
  slippage REAL, exit_reason TEXT, mode TEXT);
CREATE TABLE IF NOT EXISTS decisions(id INTEGER PRIMARY KEY, ts TEXT, day TEXT, symbol TEXT, regime TEXT,
  strategy TEXT, score REAL, verdict TEXT, reasons TEXT);
CREATE TABLE IF NOT EXISTS incidents(id INTEGER PRIMARY KEY, ts TEXT, day TEXT, kind TEXT, detail TEXT);
"""


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self.db = sqlite3.connect(str(path))
        self.db.executescript(SCHEMA)

    def trade(self, **k) -> None:
        cols = ["ts", "day", "account", "symbol", "side", "strategy", "regime", "score", "contracts", "entry", "exit",
                "pnl", "mae", "mfe", "slippage", "exit_reason", "mode"]
        self.db.execute(f"INSERT INTO trades({','.join(cols)}) VALUES({','.join('?' * len(cols))})", [k.get(c) for c in cols])
        self.db.commit()

    def decision(self, ts: str, symbol: str, regime: str, strategy: str, score: float | None, verdict: str, reasons: list[str]) -> None:
        self.db.execute("INSERT INTO decisions(ts,day,symbol,regime,strategy,score,verdict,reasons) VALUES(?,?,?,?,?,?,?,?)",
                        (ts, ts[:10], symbol, regime, strategy, score, verdict, "; ".join(reasons)))
        self.db.commit()

    def incident(self, ts: str, kind: str, detail: str) -> None:
        self.db.execute("INSERT INTO incidents(ts,day,kind,detail) VALUES(?,?,?,?)", (ts, ts[:10], kind, detail))
        self.db.commit()

    def report(self, day: str) -> dict:
        pnls = [r[0] for r in self.db.execute("SELECT pnl FROM trades WHERE day=? ORDER BY id", (day,))]
        wins, losses = [p for p in pnls if p > 0], [p for p in pnls if p < 0]
        peak = cum = dd = 0.0
        for p in pnls:
            cum += p
            peak = max(peak, cum)
            dd = max(dd, peak - cum)
        q = lambda sql: [r[0] for r in self.db.execute(sql, (day,))]  # noqa: E731
        return {"day": day, "pnl": round(sum(pnls), 2), "trades": len(pnls),
                "win_rate": round(len(wins) / len(pnls), 4) if pnls else None,
                "profit_factor": round(sum(wins) / -sum(losses), 3) if losses else None,
                "drawdown": round(dd, 2),
                "strategies": q("SELECT DISTINCT strategy FROM trades WHERE day=?"),
                "discarded": self.db.execute("SELECT COUNT(*) FROM decisions WHERE day=? AND verdict!='orden'", (day,)).fetchone()[0],
                "incidents": q("SELECT kind||': '||detail FROM incidents WHERE day=?")}


def render_report(r: dict) -> str:
    pct = lambda x: "—" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    return "\n".join([
        f"Reporte de sesión {r['day']}",
        f"  Beneficio/pérdida: ${r['pnl']:,.2f}   Operaciones: {r['trades']}   Win rate: {pct(r['win_rate'])}",
        f"  Profit factor: {r['profit_factor'] if r['profit_factor'] is not None else '—'}   Drawdown de la sesión: ${r['drawdown']:,.2f}",
        f"  Estrategias usadas: {', '.join(r['strategies']) or 'ninguna'}",
        f"  Oportunidades descartadas: {r['discarded']}",
        f"  Incidentes técnicos: {'; '.join(r['incidents']) or 'ninguno'}",
    ])
