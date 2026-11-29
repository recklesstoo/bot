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


def test_liq_pullback_edge_signal_and_2R_of_pullback():
    path = [100, 101, 100, 101, 101, 101,      # rango 30 min, sesgo alcista (4/6 cierres sobre la mitad)
            103,                               # ruptura: NO se entra aquí
            106, 104, 102, 101, 102.5] + [103] * 20
    g = with_atr(make_session(path))
    sig = lab.liq_pullback(g, dict(tick=0.25, end_min=390), "edge")
    assert sig and sig["side"] == 1 and sig["k"] == 11
    assert abs(sig["stop"] - 100.5) < 1e-9                 # mínimo del retroceso (100.75) - 1 tick
    assert abs(sig["target"] - (102.5 + 2 * 5.5)) < 1e-9   # R = retroceso = 106.25 - 100.75


def test_liq_pullback_no_bias_or_counter_break_gives_none():
    flat = [100, 100, 100, 100, 100, 100] + [100] * 20
    assert lab.liq_pullback(with_atr(make_session(flat)), dict(tick=0.25, end_min=390)) is None


def test_abs_target_exit():
    g = with_atr(make_session([100, 100, 100, 100, 103, 105, 106, 106, 106, 106]))
    r, why, entry, R = lab.simulate_trade(g, 2, 1, 98.0, "abs_target", "MNQ", target=105.0)
    assert why == "target" and abs(r - (2.5 - cost_r(R))) < 1e-9


def test_liq_pullback_premarket_accumulation():
    path = [103, 106, 104, 102, 101, 102.5] + [103] * 20     # ya rompió al abrir; retesteo del borde
    g = with_atr(make_session(path))
    c = dict(tick=0.25, end_min=390, pre_hi=101.25, pre_lo=99.75, pre_w=1.5, pre_med=3.0, pre_up=0.67)
    sig = lab.liq_pullback(g, c, "edge", src="pre")
    assert sig and sig["side"] == 1 and sig["k"] == 5
    assert abs(sig["stop"] - 100.5) < 1e-9 and abs(sig["target"] - 113.5) < 1e-9
    # sin compresión (ancho > 0.8 x mediana) no hay acumulación -> no se opera
    assert lab.liq_pullback(g, dict(c, pre_w=2.9), "edge", src="pre") is None
    # sin datos premarket -> no se opera
    assert lab.liq_pullback(g, dict(tick=0.25, end_min=390), "edge", src="pre") is None


def balance_df():
    """60 barras de acumulación (toques en ambos extremos, volumen bajo, nodo en el medio) + sesión con ruptura."""
    cyc = [("T", 101.2, 102.25, 101.9), ("M", 100.6, 101.5, 101.1), ("M", 100.6, 101.5, 101.1),
           ("B", 99.75, 100.8, 100.5), ("M", 100.6, 101.5, 101.1), ("M", 100.6, 101.5, 101.1)] * 10
    sess = [(101.5, 103.25, 101.4, 103.0), (103.0, 104.25, 102.9, 104.0), (104.0, 107.25, 103.9, 107.0),
            (107.0, 107.2, 104.75, 105.0), (105.0, 105.2, 103.3, 103.5), (103.5, 103.6, 102.0, 102.4),
            (102.4, 103.2, 102.2, 103.0)] + [(103.0, 103.5, 102.8, 103.2)] * 20
    rows = [(c[3], c[2], c[1], c[3]) if False else (c[3], c[2], c[1], c[3]) for c in cyc]  # placeholder
    o = [101.0] + [r[3] for r in cyc[:-1]]
    pre = pd.DataFrame({"open": o, "high": [c[2] for c in cyc], "low": [c[1] for c in cyc],
                        "close": [c[3] for c in cyc], "volume": 100.0})
    rt = pd.DataFrame(sess, columns=["open", "high", "low", "close"])
    rt["volume"] = 100.0
    df = pd.concat([pre, rt], ignore_index=True)
    df.index = pd.date_range("2026-03-02 07:00", periods=len(df), freq="5min", tz="America/New_York")
    df["rvol"], df["atr"], df["vwap"] = 0.5, 1.0, df["close"].expanding().mean()
    df.iloc[3, df.columns.get_loc("rvol")] = 1.5      # esfuerzo en el extremo inferior, el precio rechaza
    df.iloc[9, df.columns.get_loc("rvol")] = 1.5
    df.iloc[60, df.columns.get_loc("rvol")] = 1.6     # la barra de ruptura trae volumen
    return df


def test_find_balance_detects_accumulation_without_fixed_duration():
    df = balance_df()
    full = {k: df[k].values for k in ("high", "low", "close", "volume", "rvol")}
    z = lab.find_balance(full, 59, cap=3.5)
    assert z and abs(z["hi"] - 102.25) < 1e-9 and abs(z["lo"] - 99.75) < 1e-9
    assert z["start"] == 0 and z["touches"][0] >= 5 and z["touches"][1] >= 5 and z["share_up"] > 0.6
    # volumen alto -> no es acumulación en este modelo
    full2 = dict(full, rvol=np.full(len(df), 1.5))
    assert lab.find_balance(full2, 59, cap=3.5) is None
    # zona demasiado ancha para el cap -> la ventana queda muy corta y no califica
    assert lab.find_balance(full, 59, cap=1.0) is None


def test_liq_balance_end_to_end():
    df = balance_df()
    full = {k: df[k].values for k in ("high", "low", "close", "volume", "rvol")}
    g = df.iloc[60:]
    c = dict(tick=0.25, end_min=390, full=full, g0=60, day_rng_med=10.0)
    sig = lab.liq_balance(g, c, "edge")
    assert sig and sig["side"] == 1 and sig["k"] == 6
    assert abs(sig["stop"] - 101.75) < 1e-9 and abs(sig["target"] - 113.5) < 1e-9


def test_intent_and_absorption_filters():
    df = balance_df()
    full = {k: df[k].values for k in ("open", "high", "low", "close", "volume", "rvol")}
    c = dict(tick=0.25, end_min=390, full=full, g0=60, day_rng_med=10.0)
    g = df.iloc[60:]
    assert lab.liq_balance(g, c, "edge", intent=True)                         # ruptura con intención
    assert lab.liq_balance(g, c, "edge", intent=True, absorption=True)        # y con absorción previa abajo
    # ruptura sin volumen -> sin intención
    g2 = g.copy()
    g2.iloc[0, g2.columns.get_loc("rvol")] = 0.5
    assert lab.liq_balance(g2, c, "edge", intent=True) is None
    # sin barras de esfuerzo en los extremos -> sin absorción
    df3 = balance_df()
    for i in (3, 9):
        df3.iloc[i, df3.columns.get_loc("rvol")] = 0.5
    full3 = {k: df3[k].values for k in ("open", "high", "low", "close", "volume", "rvol")}
    assert lab.liq_balance(df3.iloc[60:], dict(c, full=full3), "edge", intent=True, absorption=True) is None


# ---------------------------------------------------------------- patrones (price action)
import patterns as PT


def ohlc_frame(rows, atr=2.0):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df.index = pd.date_range("2026-03-02 09:30", periods=len(df), freq="5min", tz="America/New_York")
    df["atr"] = atr
    return df


def test_swings_are_confirmed_only_after_right_bars():
    h = np.array([1, 2, 3, 9, 3, 2, 1, 2, 3, 4, 5, 6.0])
    l = h - 0.5
    sh1, sh2, sl1, sl2 = PT.swings(h, l, left=3, right=3)
    assert np.isnan(sh1[:6]).all() and sh1[6] == 9          # el pivote de la barra 3 se conoce en la barra 6
    assert sh1[5] != 9                                       # nada de mirar al futuro


def test_engulfing_and_pin_detection():
    rows = [(10, 10.5, 9, 9.2), (9.1, 10.8, 9.0, 10.6)] + [(10.6, 10.7, 10.5, 10.6)] * 5
    f = PT.pattern_frame(ohlc_frame(rows))
    assert bool(f["eng_bull"].iloc[1]) and not bool(f["eng_bear"].iloc[1])
    pin = [(10, 10.1, 7.0, 9.9)] + [(9.9, 10.0, 9.8, 9.9)] * 6                  # mecha inferior larga, cierre arriba
    f2 = PT.pattern_frame(ohlc_frame(pin))
    assert bool(f2["pin_bull"].iloc[0]) and not bool(f2["pin_bear"].iloc[0])


def test_sweep_and_false_break_use_only_known_pivots():
    # pivote bajo en la barra 3 (mínimo 5), confirmado en la 6; luego barrido en la barra 8 (low 4.5, cierre 6)
    rows = [(8, 8.5, 7.5, 8), (7, 7.5, 6, 6.2), (6, 6.5, 5.2, 5.4), (5.5, 5.8, 5.0, 5.6), (6, 6.8, 5.8, 6.6),
            (6.6, 7.2, 6.4, 7.0), (7, 7.5, 6.8, 7.2), (7.2, 7.4, 6.5, 6.6), (6.6, 6.9, 4.5, 6.0), (6.0, 6.5, 5.9, 6.4)]
    f = PT.pattern_frame(ohlc_frame(rows, atr=2.0))
    assert f["sl1"].iloc[6] == 5.0 and np.isnan(f["sl1"].iloc[5])
    assert bool(f["sweep_bull"].iloc[8]) and not f["sweep_bull"].iloc[:8].any()
    # falso rompimiento: cierra por debajo del pivote (5.0) en la 8? aquí no cierra fuera -> sin falso rompimiento bajista/alcista
    assert not f["fb_bull"].iloc[8]
    rows2 = rows[:8] + [(6.6, 6.7, 4.4, 4.8), (4.8, 5.8, 4.6, 5.6), (5.6, 6.0, 5.4, 5.9)]   # cierra fuera (4.8) y vuelve (5.6 > 5.0)
    f2 = PT.pattern_frame(ohlc_frame(rows2, atr=2.0))
    assert bool(f2["fb_bull"].iloc[9])


def test_event_dataset_end_to_end_runs_and_is_causal():
    import discover
    rng = np.random.default_rng(5)
    days = []
    for k in range(6):                                           # 6 sesiones sintéticas de 78 barras
        c = 100 + np.cumsum(rng.normal(0, 0.4, 78))
        o = np.r_[c[0], c[:-1]]
        idx = pd.date_range(f"2026-03-{2 + k:02d} 09:30", periods=78, freq="5min", tz="America/New_York")
        days.append(pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.3, "low": np.minimum(o, c) - 0.3,
                                  "close": c, "volume": rng.uniform(50, 150, 78)}, index=idx))
    raw = pd.concat(days)
    d = lab.prepare(raw, "MNQ")
    ds = discover.build_dataset(d, "MNQ")
    assert {"pattern", "side", "r_fixed2R", "r_fixed3R", "tod"} <= set(ds.columns)
    if len(ds):
        assert ds["side"].isin([-1, 1]).all() and (ds["tod"] >= 0).all()
        stats = discover.pattern_stats(ds, min_n=1)
        assert {"pattern", "n", "mean_R", "t", "excess_R", "t_excess"} <= set(stats.columns)
        assert "rn_fixed2R" in ds.columns


def video_frame(opens, closes, vwap_ny=100.0):
    n = len(closes)
    idx = pd.date_range("2026-03-02 09:30", periods=n, freq="5min", tz="America/New_York")
    o, c = np.array(opens, float), np.array(closes, float)
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.25, "low": np.minimum(o, c) - 0.25, "close": c}, index=idx)
    df["vwap_ny"], df["atr"], df["rvol"] = vwap_ny, 2.0, 1.0
    return df


CTX_V = dict(symbol="MNQ", or_hi=101.0, or_lo=99.0, m15_hi=100.5, m15_lo=99.5, lon_hi=100.2, lon_lo=98.0, pdh=105.0, pdl=95.0)


def test_video_strategy_levels_body_break_and_bias_modes():
    g = video_frame([100.0, 100.3] + [101.2] * 13, [100.0, 101.2] + [101.2] * 13)
    s_all = lab.video_nq(g, CTX_V, 0.5, "all")                 # el cuerpo cruza el máx de la vela M15 (100.5)
    assert s_all and s_all["side"] == 1 and s_all["k"] == 1 and abs(s_all["stop"] - 100.7) < 1e-9
    # OR por encima del precio: solo 'vwap' opera
    c2 = dict(CTX_V, or_hi=102.0)
    assert lab.video_nq(g, c2, 0.5, "vwap") and lab.video_nq(g, c2, 0.5, "vwap_or") is None and lab.video_nq(g, c2, 0.5, "all") is None
    # Londres por encima del precio: 'vwap' y 'vwap_or' operan, 'all' no
    c3 = dict(CTX_V, lon_hi=101.5)
    assert lab.video_nq(g, c3, 0.5, "vwap_or") and lab.video_nq(g, c3, 0.5, "all") is None
    # solo mecha por encima del nivel (la apertura ya estaba encima): sin señal
    gw = video_frame([100.0, 100.6] + [100.8] * 13, [100.0, 100.9] + [100.8] * 13)
    assert lab.video_nq(gw, dict(CTX_V, lon_hi=200.0, pdh=200.0), 0.5, "vwap") is None
    # otro instrumento o contexto incompleto: no opera
    assert lab.video_nq(g, dict(CTX_V, symbol="MGC"), 0.5) is None
    assert lab.video_nq(g, dict(symbol="MNQ"), 0.5) is None
    # corto simétrico
    gs = video_frame([100.0, 99.7] + [98.8] * 13, [100.0, 98.8] + [98.8] * 13)
    sh = lab.video_nq(gs, dict(CTX_V, lon_lo=99.0), 0.5, "all")
    assert sh and sh["side"] == -1 and abs(sh["stop"] - 99.3) < 1e-9


def test_vwap_ny_and_context_windows():
    # 2 días de 24 h en barras de 5 min: el VWAP NY se ancla a las 8:00 y el rango de apertura es 9:00-9:30
    idx = pd.date_range("2026-03-02 00:00", "2026-03-03 23:55", freq="5min", tz="America/New_York")
    n = len(idx)
    base = np.linspace(100, 110, n)
    raw = pd.DataFrame({"open": base, "high": base + 1, "low": base - 1, "close": base + 0.5, "volume": 100.0}, index=idx)
    d = lab.prepare(raw, "MNQ")
    t8 = d.loc["2026-03-03 08:00"]
    assert abs(t8["vwap_ny"] - (t8["high"] + t8["low"] + t8["close"]) / 3) < 1e-9          # primera barra: VWAP = precio típico
    assert d.loc["2026-03-03 07:55", "vwap_ny"] != d.loc["2026-03-03 07:55", "vwap_ny"]    # fuera de 8-12: NaN
    ctx = lab._day_context(d, "MNQ")
    day = pd.Timestamp("2026-03-03", tz="America/New_York")
    win = d.loc["2026-03-03 09:00":"2026-03-03 09:25"]
    assert ctx[day]["or_hi"] == win["high"].max() and ctx[day]["or_lo"] == win["low"].min()
    lon = d.loc["2026-03-03 03:00":"2026-03-03 06:55"]
    assert ctx[day]["lon_hi"] == lon["high"].max()
    m15 = d.loc["2026-03-03 09:15":"2026-03-03 09:25"]
    assert ctx[day]["m15_hi"] == m15["high"].max()


def test_fixed_1R_and_1_5R_exits():
    g = with_atr(make_session([100, 100, 100, 100, 102.5, 105, 106, 106, 106, 106]), atr=0.5)
    r1, why1, _, R = lab.simulate_trade(g, 2, 1, 98.0, "fixed1R", "MNQ")
    r15, why15, *_ = lab.simulate_trade(g, 2, 1, 98.0, "fixed1_5R", "MNQ")
    assert why1 == "target" and abs(r1 - (1.0 - cost_r(R))) < 1e-9
    assert why15 == "target" and abs(r15 - (1.5 - cost_r(R))) < 1e-9


def test_router_selects_per_context_and_learns_only_from_the_past():
    rows, ctxmap = [], {}
    base = pd.Timestamp("2026-01-01", tz="America/New_York")
    for i in range(120):
        day = base + pd.Timedelta(days=i)
        label = "up_wide" if i % 2 == 0 else "dn_narrow"
        ctxmap[day] = label
        # la estrategia A gana en up_wide y pierde en dn_narrow; B al revés
        ra, rb = (0.6, -0.6) if label == "up_wide" else (-0.6, 0.6)
        rows += [dict(day=day, t_entry=day, spec="A", exit="trail", r=ra), dict(day=day, t_entry=day, spec="B", exit="trail", r=rb)]
    tr = pd.DataFrame(rows)
    picks = lab.select_walk_forward(tr, k_shrink=10, min_n=10, context=ctxmap)
    assert len(picks) > 0 and (picks["day"] >= base + pd.Timedelta(days=20)).all()     # 10 días de historia por contexto antes de operar
    for _, p in picks.iterrows():
        assert (p["context"] == "up_wide") == (p["spec"] == "A")                        # cada contexto solo activa su estrategia
    # sin contexto, el selector mezcla y no distingue: no elige sistemáticamente la ganadora de cada día
    plain = lab.select_walk_forward(tr, k_shrink=10, min_n=10)
    assert plain["r"].mean() < picks["r"].mean()


def test_premarket_context_labels_and_causality():
    import context as CX
    idx = pd.date_range("2026-03-02 00:00", "2026-03-06 23:55", freq="5min", tz="America/New_York")
    n = len(idx)
    base = np.linspace(100, 300, n)                      # tendencia alcista fuerte: la apertura queda sobre el VWAP y sobre Londres
    raw = pd.DataFrame({"open": base, "high": base + 1, "low": base - 1, "close": base, "volume": 100.0}, index=idx)
    d = lab.prepare(raw, "MNQ")
    df = CX.premarket_context(d, "MNQ", min_hist=2)
    assert {"vwap_pos", "lon_pos", "or_width", "gap", "width_bucket", "label"} <= set(df.columns)
    # mercado siempre al alza: la apertura queda sobre el VWAP y sobre Londres
    assert (df["vwap_pos"] > 0).all() and (df["lon_pos"] > 0).all()
    assert df["label"].str.startswith("up").all()
    # causalidad: los primeros días no tienen historial de ancho -> 'na'
    assert df["width_bucket"].iloc[0] == "na"
    assert np.isnan(df["gap"].iloc[0]) and np.isfinite(df["gap"].iloc[1])
