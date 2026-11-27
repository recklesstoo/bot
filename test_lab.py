import numpy as np
import pandas as pd
import lab


def make_session(path, symbol="MNQ", day="2026-03-02"):
    """Construye una sesión de 5 min (9:30-16:00 ET) con el recorrido de cierres `path`."""
    idx = pd.date_range(f"{day} 09:30", periods=len(path), freq="5min", tz="America/New_York")
    c = np.array(path, float)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.25, "low": np.minimum(o, c) - 0.25,
                         "close": c, "volume": 100.0}, index=idx)


def cost_r(R, symbol="MNQ"):
    return (2 * lab.TICK[symbol] + 2 * lab.COMM_SIDE / lab.POINT_VALUE[symbol]) / R


def with_atr(g, atr=2.0):
    g = g.copy()
    g["atr"] = atr
    g["rvol"] = 1.0
    g["vwap"] = g["close"].expanding().mean()
    return g


def test_fixed2R_target_and_stop():
    up = with_atr(make_session([100] * 3 + [101, 103, 106, 108, 109] + [110] * 10))
    r, why, entry, R = lab.simulate_trade(up, 2, 1, 98.0, "fixed2R", "MNQ")
    assert why == "target" and abs(r - (2.0 - cost_r(R))) < 1e-9

    dn = with_atr(make_session([100] * 3 + [99, 97, 95, 94] + [93] * 10))
    r, why, _, R = lab.simulate_trade(dn, 2, 1, 98.0, "fixed2R", "MNQ")
    assert why == "stop" and abs(r - (-1.0 - cost_r(R))) < 1e-9


def test_scale_takes_half_then_breakeven():
    # sube a 1R, luego vuelve a la entrada: 0.5R realizado + resto en breakeven
    g = with_atr(make_session([100, 100, 100, 100, 102.5, 100, 99, 99, 99, 99]), atr=0.5)
    r, why, entry, R = lab.simulate_trade(g, 2, 1, 98.0, "scale", "MNQ")
    assert abs(r - (0.5 - cost_r(R))) < 1e-9 and why == "be/trail"


def test_same_bar_stop_wins():
    g = with_atr(make_session([100, 100, 100, 100, 100, 100]))
    g.iloc[3, g.columns.get_loc("high")] = 110.0
    g.iloc[3, g.columns.get_loc("low")] = 90.0
    r, why, *_ = lab.simulate_trade(g, 2, 1, 98.0, "fixed2R", "MNQ")
    assert why == "stop"


def test_contracts_whole_only():
    assert lab.contracts(100, 10, "MNQ") == 5      # $20 por contrato
    assert lab.contracts(100, 30, "MGC") == 0      # $300 por contrato > riesgo


def test_selector_uses_only_past():
    rows = []
    for i in range(80):
        day = pd.Timestamp("2026-01-01", tz="America/New_York") + pd.Timedelta(days=i)
        rows.append(dict(day=day, t_entry=day, spec="A", exit="scale", r=0.5))
        rows.append(dict(day=day, t_entry=day, spec="B", exit="scale", r=-0.5))
    picks = lab.select_walk_forward(pd.DataFrame(rows), k_shrink=10, min_n=20)
    assert picks["day"].min() > pd.Timestamp("2026-01-20", tz="America/New_York")  # warm-up sin lookahead
    assert set(picks["spec"]) == {"A"}


def test_orb_break_signal():
    path = [100, 101, 100, 101] + [100] * 2 + [103] + [104] * 20      # ORB15 = 3 barras; ruptura en la barra 6
    g = with_atr(make_session(path))
    sig = lab.orb(g, dict(tick=0.25), 15, "break")
    assert sig and sig["side"] == 1 and sig["stop"] < 101


def test_size_trade_respects_risk_cap_and_scale_needs_two():
    assert lab.size_trade(98.0, "MNQ", "fixed2R", 200) == 1     # $196 cabe
    assert lab.size_trade(98.0, "MNQ", "scale", 200) == 0       # 1 contrato no se puede escalar
    assert lab.size_trade(101.0, "MNQ", "fixed2R", 200) == 0    # $202 > $200
    assert lab.size_trade(20.0, "MNQ", "scale", 200) == 5       # $40 por contrato
    assert lab.size_trade(21.0, "MGC", "fixed2R", 200) == 0     # $210 por contrato
    assert lab.size_trade(9.0, "MGC", "fixed2R", 200) == 2      # $90 por contrato
