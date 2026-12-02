import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from agent.econ import EconomicCalendar, Event
from agent.orchestrator import Agent
from agent.orderflow import FlowBar, approx_from_ohlcv, cvd, divergence, is_real
from agent.regime import Regime, classify
from agent.registry import Entry, Registry, Status, default_registry, validation_failures
from agent.score import score
from agent.sessions import in_window, minutes_left, window_end
from agent.store import Store
from bridge import ninjatrader
from bridge.engine import Bridge
from bridge.paper import PaperBroker
from bridge.reconcile import Heartbeat, reconcile
from fund.apex import apex_50k_eod
from fund.modes import Mode, ModeMachine
from fund.risk import AccountState, AuditLog

U = timezone.utc


def test_session_windows_follow_dst():
    assert in_window("MNQ", datetime(2027, 1, 5, 14, 30, tzinfo=U))        # 09:30 ET invierno
    assert not in_window("MNQ", datetime(2027, 1, 5, 13, 30, tzinfo=U))
    assert in_window("MNQ", datetime(2027, 7, 6, 13, 30, tzinfo=U))        # 09:30 ET verano
    assert in_window("MNQ", datetime(2027, 7, 6, 14, 59, tzinfo=U))        # 10:59 ET
    assert not in_window("MNQ", datetime(2027, 7, 6, 15, 0, tzinfo=U))      # 11:00 ET: cerrada
    assert in_window("MGC", datetime(2027, 7, 7, 0, 0, tzinfo=U))          # 19:00 Panamá = 00:00 UTC
    assert not in_window("MGC", datetime(2027, 7, 7, 1, 31, tzinfo=U))
    assert minutes_left("MNQ", datetime(2027, 1, 5, 15, 30, tzinfo=U)) == 30
    assert window_end("MNQ", datetime(2027, 1, 5, 12, 0, tzinfo=U)) is None
    with pytest.raises(ValueError):
        in_window("XYZ", datetime(2027, 1, 5, 15, 0, tzinfo=U))


def test_calendar_verdicts():
    ev = [Event(datetime(2027, 1, 5, 15, 0, tzinfo=U), "NFP", "high"), Event(datetime(2027, 1, 5, 17, 0, tzinfo=U), "x", "low")]
    c = EconomicCalendar(ev, datetime(2027, 1, 1, tzinfo=U), datetime(2027, 1, 31, tzinfo=U))
    assert c.verdict(datetime(2027, 1, 5, 14, 45, tzinfo=U)) is False
    assert c.verdict(datetime(2027, 1, 5, 16, 0, tzinfo=U)) is True
    assert c.verdict(datetime(2027, 1, 5, 17, 0, tzinfo=U)) is True        # evento bajo: no bloquea
    assert c.verdict(datetime(2027, 3, 1, tzinfo=U)) is None               # fuera de cobertura: no verificado


def bars(n=200, drift=1.0, spike=False):
    idx = pd.date_range("2027-01-05 11:00", periods=n, freq="5min", tz="UTC")
    c = 20000 + drift * np.arange(n) + np.random.default_rng(1).normal(0, 0.1, n)
    h, l = c + 0.5, c - 0.5
    if spike:
        h[-1], l[-1] = c[-1] + 40, c[-1] - 40
    return pd.DataFrame({"open": c, "high": h, "low": l, "close": c, "volume": 100.0}, index=idx)


def test_regime_labels():
    assert classify(bars(50))[0] == Regime.UNKNOWN
    assert classify(bars())[0] == Regime.TREND_UP
    assert classify(bars(drift=-1.0))[0] == Regime.TREND_DOWN
    assert classify(bars(spike=True))[0] == Regime.ERRATIC


def test_orderflow_provenance_and_divergence():
    fb = approx_from_ohlcv(bars(10))
    assert all(b.source == "approx" for b in fb) and not is_real(fb)
    assert is_real([FlowBar(pd.Timestamp("2027-01-05"), 5, 7, "real")])
    assert cvd([FlowBar(pd.Timestamp("2027-01-05"), 5, 7, "real")] * 3) == [2, 4, 6]
    assert divergence([1, 2, 3, 4, 5, 6], [1, 3, 5, 6, 5, 4], lookback=4) == "bajista"


def test_score_weights_and_missing_data():
    full = {k: 1.0 for k in ("structure", "order_flow", "liquidity", "mtf_context", "volatility", "risk_reward", "session_macro")}
    assert score(full).normalized == 100 and score(full).passes
    partial = dict(full, order_flow=None, liquidity=None, mtf_context=None)
    s = score(partial)
    assert s.available_weight == 45 and not s.passes and "insuficiente" in s.reason
    with pytest.raises(ValueError):
        score(dict(full, structure=1.5))


def test_registry_gates_and_modes():
    good = {"n_trades": 400, "expectancy_r": 0.1, "positive_first_half": True, "positive_second_half": True,
            "positive_year_fraction": 0.75, "deflated_sharpe_ok": True, "costs_realistic": True}
    assert validation_failures(good) == []
    assert "no es positiva en las dos mitades de tiempo" in validation_failures(dict(good, positive_second_half=False))
    r = Registry([Entry("X", "x"), Entry("Y", "y"), Entry("G", "g", requires_order_flow=True)])
    assert r.promote("X", good) == Status.VALIDATED
    assert r.promote("Y", dict(good, positive_second_half=False)) == Status.CANDIDATE
    keys = lambda m: sorted(e.key for e in r.eligible(symbol="MNQ", regime="x", mode=m, order_flow_real=False))  # noqa: E731
    assert keys(Mode.EVALUATION) == ["X"] and keys(Mode.PAPER) == ["X", "Y"] and keys(Mode.RESEARCH) == ["X", "Y"]
    assert keys(Mode.FUNDED) == ["X"] and "G" not in keys(Mode.RESEARCH)    # G exige order flow real
    assert all(e.status == Status.RESEARCH for e in default_registry().entries.values())


def test_store_report(tmp_path):
    s = Store(tmp_path / "t.db")
    for pnl in (100, -50, -50, 120):
        s.trade(ts="2027-01-05T15:00:00", day="2027-01-05", account="A", symbol="MNQ", side="long", strategy="C", pnl=pnl)
    s.decision("2027-01-05T15:00:00", "MNQ", "r", "C", 50, "descartada", ["x"])
    s.incident("2027-01-05T15:01:00", "desconexión", "10 s")
    r = s.report("2027-01-05")
    assert r["pnl"] == 120 and r["trades"] == 4 and r["win_rate"] == 0.5 and r["drawdown"] == 100
    assert r["profit_factor"] == 2.2 and r["discarded"] == 1 and r["incidents"] == ["desconexión: 10 s"]


def make_bridge(tmp_path):
    p = apex_50k_eod()
    st = AccountState("P", p, p.evaluation, p.evaluation.start_balance)
    return Bridge(ModeMachine(mode=Mode.PAPER), st, PaperBroker(), AuditLog(tmp_path / "a.jsonl"), "k", calendar_checked=True), st


def test_reconcile_suspends_and_kill_flattens(tmp_path):
    assert reconcile({"MNQ": 2}, {"MNQ": 2}) == [] and reconcile({"MNQ": 2}, {}) == ["MNQ: local +2 vs broker +0"]
    hb = Heartbeat(10)
    assert not hb.alive(100) and (hb.beat(100), hb.alive(105))[1] and not hb.alive(120)
    b, st = make_bridge(tmp_path)
    a = json.dumps({"secret": "k", "id": "1", "symbol": "MNQ", "side": "long", "entry": 20000, "stop": 19980, "target": 20020, "ts": 5.0})
    assert b.handle(a, now=5.0).accepted
    assert b.reconcile({"MNQ": 0})                                         # el broker no ve la posición
    r = b.handle(a.replace('"id": "1"', '"id": "2"'), now=5.0)
    assert not r.accepted and "sin conciliar" in r.reasons[0]
    assert b.reconcile({"MNQ": 2}) == [] and b.suspended == []             # conciliado: se reanuda
    assert b.kill("prueba") == 1 and st.killed
    assert not b.handle(a.replace('"id": "1"', '"id": "3"'), now=5.0).accepted


def test_ninjatrader_oif_format_unverified():
    assert ninjatrader.VERIFIED is False
    e = ninjatrader.entry_order("Sim101", "MNQ 03-27", "long", 2, "o1")
    assert e.startswith("PLACE;Sim101;MNQ 03-27;BUY;2;MARKET") and len(e.split(";")) == 13
    sl, tp = ninjatrader.protective_orders("Sim101", "MNQ 03-27", "long", 2, 19980.0, 20020.0, "oco1")
    assert "SELL;2;STOPMARKET;;19980.0;GTC;oco1" in sl and "SELL;2;LIMIT;20020.0;;GTC;oco1" in tp
    with pytest.raises(ValueError):
        ninjatrader.protective_orders("Sim101", "MNQ", "long", 1, None, None, "o")


def test_agent_logs_everything_and_cannot_trade_today(tmp_path):
    b, st = make_bridge(tmp_path)
    reg = Registry([Entry("C", "orb", status=Status.CANDIDATE, instruments=["MNQ"])])
    det = {"C": lambda df: {"side": "long", "entry": 20199.0, "stop": 20179.0, "target": 20239.0}}
    store = Store()
    agent = Agent(reg, None, b, store, b.machine, "k", det)
    now = datetime(2027, 1, 5, 15, 0, tzinfo=U)                            # 10:00 ET, dentro de ventana
    out = agent.on_bar("MNQ", bars(), now)
    assert out and all(o["verdict"] != "orden" for o in out)               # 45/100 de información: no entra
    assert "insuficiente" in out[0]["reasons"][0] and b.broker.positions == {}
    assert agent.on_bar("MNQ", bars(), datetime(2027, 1, 5, 22, 0, tzinfo=U))[0]["reasons"] == ["fuera de la ventana operativa"]
    assert store.report("2027-01-05")["discarded"] == 2


def test_replay_in_observer_mode_never_orders(tmp_path):
    from agent.replay import replay
    from agent.store import render_report
    b, _ = make_bridge(tmp_path)
    machine = ModeMachine(mode=Mode.RESEARCH)
    b.machine = machine
    store = Store()
    n = replay(bars(260), "MNQ", Agent(default_registry(), None, b, store, machine, "k"))
    assert n == 140 and b.broker.positions == {} and b.broker.closed == []
    day = store.db.execute("SELECT day FROM decisions LIMIT 1").fetchone()[0]
    txt = render_report(store.report(day))
    assert "Operaciones: 0" in txt and "Incidentes técnicos: ninguno" in txt
