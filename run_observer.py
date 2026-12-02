"""Uso: python run_observer.py barras.csv MNQ   (CSV con time,open,high,low,close,volume; time en UTC). Modo OBSERVER: no envía nada."""
import sys

import pandas as pd

from agent.orchestrator import Agent
from agent.registry import default_registry
from agent.replay import replay
from agent.store import Store, render_report
from bridge.engine import Bridge
from bridge.paper import PaperBroker
from fund.apex import apex_50k_eod
from fund.modes import Mode, ModeMachine
from fund.risk import AccountState, AuditLog

if __name__ == "__main__":
    path, symbol = sys.argv[1], sys.argv[2]
    df = pd.read_csv(path, parse_dates=["time"]).set_index("time").sort_index()
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    p = apex_50k_eod()
    machine = ModeMachine(mode=Mode.RESEARCH)          # OBSERVER: el puente rechazaría cualquier orden
    bridge = Bridge(machine, AccountState("OBS", p, p.evaluation, p.evaluation.start_balance), PaperBroker(),
                    AuditLog("observer_audit.jsonl"), "observer")
    store = Store("observer.db")
    n = replay(df, symbol, Agent(default_registry(), None, bridge, store, machine, "observer"))
    print(f"{n} barras evaluadas")
    for (day,) in store.db.execute("SELECT DISTINCT day FROM decisions ORDER BY day LIMIT 3"):
        print(render_report(store.report(day)))
