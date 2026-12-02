import json
import time

import pytest

from bridge.alert import BadSignal, parse
from bridge.engine import Bridge
from bridge.paper import PaperBroker
from fund.apex import apex_50k_eod
from fund.modes import Mode, ModeMachine
from fund.risk import AccountState, AuditLog

SECRET = "s3cret"


def alert(**kw):
    d = {"secret": SECRET, "id": "a1", "symbol": "MNQ", "side": "long", "entry": 20000.0, "stop": 19980.0,
         "target": 20020.0, "ts": 1_000_000.0, "strategy": "t"}
    d.update(kw)
    return json.dumps(d)


def make(tmp_path, mode=Mode.PAPER, calendar=True):
    p = apex_50k_eod()
    st = AccountState("P", p, p.evaluation, p.evaluation.start_balance)
    return Bridge(ModeMachine(mode=mode), st, PaperBroker(), AuditLog(tmp_path / "a.jsonl"), SECRET,
                  calendar_checked=calendar), st


def test_parse_rejects_bad_input():
    now = 1_000_000.0
    assert parse(alert(), SECRET, now=now).r_pts == 20.0
    for bad in (alert(secret="x"), alert(symbol="XYZ"), alert(side="up"), alert(stop=20010.0),
                alert(target=19990.0), alert(ts=now - 600), "no es json", alert(stop="")):
        with pytest.raises(BadSignal):
            parse(bad, SECRET, now=now)
    with pytest.raises(BadSignal):
        parse(alert(), "", now=now)


def test_order_flows_through_risk_and_audit(tmp_path):
    b, st = make(tmp_path)
    r = b.handle(alert(), now=1_000_001.0)
    assert r.accepted and r.contracts == 2          # 20 pts*$2 + costos ~ $42 -> 100//42
    assert b.handle(alert(), now=1_000_001.0).reasons == ["alerta duplicada"]
    done = b.on_bar("MNQ", high=20025.0, low=19999.0)
    assert done and done[0]["reason"] == "target" and st.trades_today == 1
    assert AuditLog.verify(tmp_path / "a.jsonl")


def test_stop_and_target_same_bar_counts_stop(tmp_path):
    b, _ = make(tmp_path)
    b.handle(alert(), now=1_000_001.0)
    assert b.on_bar("MNQ", high=20030.0, low=19970.0)[0]["reason"] == "stop"


def test_stop_too_wide_is_rejected_by_size(tmp_path):
    b, _ = make(tmp_path)
    r = b.handle(alert(id="w", stop=19945.0), now=1_000_001.0)   # 55 pts = $110 > $100
    assert not r.accepted and "tamaño 0" in r.reasons[0]


def test_only_paper_mode_and_calendar_gate(tmp_path):
    b, _ = make(tmp_path, mode=Mode.RESEARCH)
    assert not b.handle(alert(), now=1_000_001.0).accepted
    b2, _ = make(tmp_path, calendar=False)                       # calendario no verificado
    r = b2.handle(alert(id="c"), now=1_000_001.0)
    assert not r.accepted and any("no_high_impact_event" in x for x in r.reasons)


def test_stale_data_and_loss_streak_block(tmp_path):
    b, st = make(tmp_path)
    assert not b.handle(alert(), now=1_000_100.0).accepted       # 100 s: obsoleta
    st.record_trade(-60, 1)
    st.record_trade(-60, 1)                                      # 2 pérdidas seguidas
    r = b.handle(alert(id="n"), now=1_000_001.0)
    assert not r.accepted and any("consecutivas" in x for x in r.reasons)
