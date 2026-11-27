import numpy as np
import pandas as pd
from strategy import add_signals, drop_open_candle, simulate


def make_df(n=300, seed=1):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    idx = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"open": close, "high": close + 0.3, "low": close - 0.3,
                         "close": close, "volume": rng.uniform(50, 150, n)}, index=idx)


def test_signals_are_boolean_and_no_lookahead():
    df = make_df()
    full = add_signals(df)
    cut = add_signals(df.iloc[:200])
    # La señal de una vela no cambia al agregar velas futuras.
    pd.testing.assert_series_equal(full["entry"].iloc[:200], cut["entry"], check_names=False)
    assert full["entry"].dtype == bool


def test_drop_open_candle():
    df = make_df(10)
    last = df.index[-1]
    assert len(drop_open_candle(df, 900, now=last + pd.Timedelta(minutes=5))) == 9
    assert len(drop_open_candle(df, 900, now=last + pd.Timedelta(minutes=15))) == 10


def test_simulate_returns_consistent_trades():
    tr = simulate(make_df(2000, seed=3))
    if not tr.empty:
        assert (tr["t_out"] > tr["t_in"]).all()
        assert set(tr["why"]) <= {"SL", "TP", "SIGNAL"}
