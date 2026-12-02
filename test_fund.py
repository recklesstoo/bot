import json

import numpy as np
import pandas as pd
import pytest

from fund import evalsim as ev
from fund.accounts import AccountManager
from fund.dashboard import render_dashboard
from fund.modes import Authorization, Mode, ModeMachine, ProtectionMonitor, TransitionDenied, live_orders_allowed
from fund.risk import (AccountState, AuditLog, DuplicateOrder, OrderGuard, RiskLimits, SafetyChecks, can_trade, size_contracts)
from fund.rules import (DDType, FirmProfile, PhaseRules, RulesBlocked, TEMPLATE_UNVERIFIED, assert_can_execute,
                        execution_blockers)


def rules(**kw):
    base = dict(start_balance=50_000, profit_target=3_000, max_drawdown=2_500, dd_type=DDType.TRAILING_INTRADAY)
    base.update(kw)
    return PhaseRules(**base)


def run(days, r, policy=None):
    p = np.array([d[0] for d in days], float)
    m = np.array([d[1] if len(d) > 1 else min(d[0], 0) for d in days], float)
    f = np.array([d[2] if len(d) > 2 else max(d[0], 0) for d in days], float)
    return ev.run_sequence(p, m, f, np.ones(len(p), bool), r, policy)


# ---------------------------------------------------------------- reglas
def test_unverified_profile_blocks_execution():
    assert execution_blockers(TEMPLATE_UNVERIFIED)
    with pytest.raises(RulesBlocked):
        assert_can_execute(TEMPLATE_UNVERIFIED)
    ok = FirmProfile(firm="X", name="y", evaluation=rules(), verified=True, automation_allowed=True)
    assert_can_execute(ok)
    assert execution_blockers(FirmProfile(firm="X", name="y", evaluation=rules(), verified=True,
                                          automation_allowed=False))
    assert execution_blockers(ok, need_copier=True)       # copiador no confirmado


def test_profile_roundtrip_json():
    d = json.loads(json.dumps(TEMPLATE_UNVERIFIED.to_dict()))
    assert FirmProfile.from_dict(d) == TEMPLATE_UNVERIFIED


# ------------------------------------------------------------ evaluación
def test_pass_after_target_and_min_days():
    assert run([(1000,)] * 3, rules(min_trading_days=0))[0] == ev.PASS
    res, days, _ = run([(1000,)] * 3, rules(min_trading_days=5))
    assert res == ev.TIMEOUT                                      # no hay más días en la secuencia
    res, days, _ = run([(1000,)] * 6, rules(min_trading_days=5))
    assert res == ev.PASS and days == 5


def test_trailing_intraday_uses_unrealized_peak_and_locks():
    # día 1: +1000 al cierre pero llegó a +1800 intradía; el umbral sube a 51800-2500=49300 -> sin lock sería 49300.
    # día 2: cae -1600 desde 51000: 49400 > 49300, sobrevive; con peak 51800 y mae -2000 -> 49000 < 49300: falla
    r = rules(dd_locks_at_start=False)
    assert run([(1000, -50, 1800), (-1000, -1600, 0)], r)[0] == ev.TIMEOUT
    assert run([(1000, -50, 1800), (-1000, -2000, 0)], r)[0] == ev.FAIL
    # con lock: el umbral nunca pasa del saldo inicial (50000); desde 53000 la caída permitida llega a 50000
    r2 = rules(dd_locks_at_start=True, profit_target=99_999)
    seq = [(2000, 0, 2000), (2000, 0, 2000), (-2900, -2900, 0)]         # peak 54000 -> umbral 50000; cierra 51100
    assert run(seq, r2)[0] == ev.TIMEOUT
    assert run([(2000, 0, 2000), (2000, 0, 2000), (-4100, -4100, 0)], r2)[0] == ev.FAIL   # 49900 < 50000


def test_static_and_eod_drawdown():
    st = rules(dd_type=DDType.STATIC, profit_target=99_999)
    assert run([(3000, 0, 3000), (-5400, -5400, 0)], st)[0] == ev.TIMEOUT   # 47600 > 47500: sobrevive
    assert run([(3000, 0, 3000), (-5600, -5600, 0)], st)[0] == ev.FAIL
    eod = rules(dd_type=DDType.TRAILING_EOD, profit_target=99_999)
    # una caída intradía profunda que recupera al cierre NO falla en EOD
    assert run([(100, -3000, 100)], eod)[0] == ev.TIMEOUT
    assert run([(-2600, -2600, 0)], eod)[0] == ev.FAIL


def test_daily_loss_limit_modes():
    stop_day = rules(daily_loss_limit=500, profit_target=99_999)
    res, _, bal = run([(300, -900, 300)], stop_day)
    assert res == ev.TIMEOUT and bal == 50_000 - 500                       # el día se corta en el límite
    fails = rules(daily_loss_limit=500, daily_loss_fails=True)
    assert run([(300, -900, 300)], fails)[0] == ev.FAIL


def test_consistency_rule_delays_pass():
    r = rules(profit_target=3_000, consistency_pct=40)
    # +2500 y +1000: beneficio 3500, mejor día 2500 > 40% de 3500 -> no cumple consistencia, sigue
    assert run([(2500,), (1000,)], r)[0] == ev.TIMEOUT
    # con 3 días más de +1000: beneficio 6500, 40% = 2600 >= 2500 -> aprueba el día 5
    res, days, _ = run([(2500,), (1000,), (1000,), (1000,), (1000,)], r)
    assert res == ev.PASS and days == 5


def test_taper_reduces_risk_near_limits():
    pol = ev.taper_policy(day_risk=200)
    assert pol(5000, 3000) == 1.0
    assert pol(150, 3000) == 0.5                 # colchón 150 < 300 -> 150/300
    assert pol(5000, 100) == 0.5                 # falta menos que un día de riesgo
    assert pol(0, 3000) == 0.25                  # piso


def test_monte_carlo_known_answers():
    always_up = ev.DayPool(np.full(30, 500.0), np.zeros(30), np.full(30, 500.0), np.ones(30, bool))
    res = ev.simulate_phase(always_up, rules(), n_sims=200, seed=1)
    assert res.p_pass == 1.0 and set(res.days_to_pass()) == {6}
    assert res.p_pass_within(5) == 0.0 and res.p_pass_within(10) == 1.0
    always_down = ev.DayPool(np.full(30, -1000.0), np.full(30, -1000.0), np.zeros(30), np.ones(30, bool))
    res = ev.simulate_phase(always_down, rules(), n_sims=200, seed=1)
    assert res.p_fail == 1.0
    lo, hi = res.ci_pass()
    assert lo == 0.0 and hi < 0.05


def test_block_bootstrap_preserves_streaks():
    # pool con rachas largas: los bloques deben conservar algo de la autocorrelación del orden
    pnl = np.r_[np.full(50, 100.0), np.full(50, -100.0)]
    rng = np.random.default_rng(0)
    ix = ev._block_indices(rng, 100, 2000, mean_block=20)
    s = pnl[ix]
    same_sign = (np.sign(s[1:]) == np.sign(s[:-1])).mean()
    iid = pnl[rng.integers(0, 100, 2000)]
    assert same_sign > (np.sign(iid[1:]) == np.sign(iid[:-1])).mean() + 0.2


def test_business_summary_does_not_invent_costs():
    pool = ev.DayPool(np.full(30, 500.0), np.zeros(30), np.full(30, 500.0), np.ones(30, bool))
    res = ev.simulate_phase(pool, rules(), n_sims=100, seed=0)
    nofee = ev.business_summary(TEMPLATE_UNVERIFIED, res)
    assert nofee["cost_per_attempt"] is None and nofee["expected_net_per_attempt"] is None
    p = FirmProfile(firm="X", name="y", evaluation=rules(), funded=rules(profit_target=1000),
                    eval_fee=100, activation_fee=50, monthly_fee=0)
    fr = ev.simulate_phase(pool, p.funded, n_sims=100, seed=0)
    b = ev.business_summary(p, res, fr, payout_value=800)
    assert b["cost_per_approved"] == pytest.approx(100 / 1.0 + 50)
    assert b["expected_net_per_attempt"] == pytest.approx(800 - 100 - 50)


# ----------------------------------------------------------------- riesgo
def state(**kw):
    p = FirmProfile(firm="X", name="y", evaluation=rules(), verified=True, automation_allowed=True)
    return AccountState("A1", p, p.evaluation, 50_000, **kw)


def test_sizing_respects_budget_buffer_and_no_martingale():
    s = state()
    assert size_contracts(s, 10.0, "MNQ") == 4          # 10 pts = $20 + $1 slippage + $1 comisiones = $22 -> 100//22
    s.balance, s.peak = 47_700, 50_000                  # colchón 200
    assert size_contracts(s, 10.0, "MNQ") == 3          # 0.4*200=80 -> 80//22
    s2 = state()
    s2.record_trade(-150, 5)                            # tras pérdida no sube de 5
    assert size_contracts(s2, 4.0, "MNQ") <= 5
    assert size_contracts(state(), 120.0, "MNQ") == 0   # 1 contrato ya arriesga más de $100
    assert size_contracts(state(), 55.0, "MNQ") == 0    # stop de 55 pts = $110 + costos > $100: se descarta por tamaño
    assert size_contracts(state(), 45.0, "MNQ") == 1


def test_can_trade_blocks():
    s = state()
    assert can_trade(s).ok
    assert not can_trade(s, global_kill=True).ok
    s.record_trade(-310, 1)
    d = can_trade(s)
    assert not d.ok and any("diaria" in r for r in d.reasons)
    s2 = state()
    s2.kill("prueba")
    assert not can_trade(s2).ok
    unverified = AccountState("B", TEMPLATE_UNVERIFIED, TEMPLATE_UNVERIFIED.evaluation, 50_000)
    assert can_trade(unverified).ok and not can_trade(unverified, live=True).ok


def test_live_requires_every_safety_check_verified():
    s = state()
    assert not can_trade(s, live=True).ok                      # sin comprobaciones: no se opera
    ok = SafetyChecks(True, True, True, True, True, True)
    assert can_trade(s, live=True, checks=ok).ok
    for name in vars(ok):
        bad = SafetyChecks(True, True, True, True, True, True)
        setattr(bad, name, None)                               # no verificada
        d = can_trade(s, live=True, checks=bad)
        assert not d.ok and any(name in r for r in d.reasons)
        setattr(bad, name, False)                              # verificada y fallida
        assert not can_trade(s, live=True, checks=bad).ok


def test_default_limits_follow_mission_prompt():
    L = RiskLimits()
    assert (L.risk_per_trade, L.daily_loss_cap, L.max_trades_per_day, L.max_consecutive_losses) == (100.0, 300.0, 3, 2)
    s = state()
    s.record_trade(-50, 1)
    s.record_trade(-50, 1)
    d = can_trade(s)
    assert not d.ok and any("consecutivas" in r for r in d.reasons)


def test_order_guard_and_audit_chain(tmp_path):
    g = OrderGuard()
    g.register("o1")
    with pytest.raises(DuplicateOrder):
        g.register("o1")
    log = AuditLog(tmp_path / "audit.jsonl")
    log.write("a", x=1)
    log.write("b", y=2)
    assert AuditLog.verify(tmp_path / "audit.jsonl")
    lines = (tmp_path / "audit.jsonl").read_text().splitlines()
    lines[0] = lines[0].replace('"x": 1', '"x": 9')
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n")
    assert not AuditLog.verify(tmp_path / "audit.jsonl")
    assert AuditLog(tmp_path / "audit.jsonl").prev != "0" * 64      # reanuda la cadena tras reinicio


# ----------------------------------------------------------------- modos
EV_PAPER = dict(walk_forward=1, monte_carlo=1, eval_simulation=1)


def test_mode_promotion_gates():
    m = ModeMachine()
    with pytest.raises(TransitionDenied):
        m.transition(Mode.SIMULATION)
    m.transition(Mode.SIMULATION, evidence={"backtest_independent": 1})
    with pytest.raises(TransitionDenied):
        m.transition(Mode.EVALUATION)                                # no se salta PAPER
    m.transition(Mode.PAPER, evidence=EV_PAPER)
    good = FirmProfile(firm="X", name="y", evaluation=rules(), verified=True, automation_allowed=True)
    full = dict(execution_tests=1, disconnect_recovery_tests=1, results_reviewed=1, paper_sessions=30)
    auth = Authorization("dueño", "evaluation", "A1")
    with pytest.raises(TransitionDenied):
        m.transition(Mode.EVALUATION, evidence=dict(full, paper_sessions=29), authorization=auth, profile=good)
    with pytest.raises(TransitionDenied):
        m.transition(Mode.EVALUATION, evidence=full, profile=good)               # sin autorización
    with pytest.raises(TransitionDenied):
        m.transition(Mode.EVALUATION, evidence=full, authorization=auth, profile=TEMPLATE_UNVERIFIED)
    with pytest.raises(TransitionDenied):
        m.transition(Mode.EVALUATION, evidence=full, authorization=Authorization("dueño", "evaluation", "OTRA"),
                     profile=good, account_id="A1")
    assert m.transition(Mode.EVALUATION, evidence=full, authorization=auth, profile=good, account_id="A1") == Mode.EVALUATION
    assert live_orders_allowed(m.mode)


def test_protection_overlay_and_downgrade():
    m = ModeMachine(mode=Mode.EVALUATION)
    m.transition(Mode.PROTECTION)
    assert not live_orders_allowed(m.mode)
    with pytest.raises(TransitionDenied):
        m.transition(Mode.EVALUATION)
    assert m.transition(Mode.EVALUATION, evidence={"review_ok": 1}) == Mode.EVALUATION
    assert m.transition(Mode.SIMULATION) == Mode.SIMULATION                    # bajar siempre se permite
    with pytest.raises(TransitionDenied):
        ModeMachine().transition(Mode.PROTECTION)                              # RESEARCH no tiene operaciones


def test_protection_monitor():
    pm = ProtectionMonitor()
    assert pm.check(consecutive_losses=0, buffer=2000, max_drawdown=2500) == []
    assert pm.check(consecutive_losses=3, buffer=2000, max_drawdown=2500)
    assert pm.check(consecutive_losses=0, buffer=400, max_drawdown=2500)
    bad = pm.check(consecutive_losses=0, buffer=2000, max_drawdown=2500, recent_r=[-1.0] * 20,
                   expected_mean_r=0.3, expected_std_r=1.0)
    assert any("deterioro" in w for w in bad)
    ok = pm.check(consecutive_losses=0, buffer=2000, max_drawdown=2500, recent_r=[0.3] * 20,
                  expected_mean_r=0.3, expected_std_r=1.0)
    assert ok == []
    assert pm.check(consecutive_losses=0, buffer=2000, max_drawdown=2500, connected=False, unprotected_position=True)


# ------------------------------------------------------------- cuentas
def test_manager_isolation_limit_and_copier(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl")
    m = AccountManager(audit=log)
    good = FirmProfile(firm="X", name="y", evaluation=rules(), verified=True, automation_allowed=True,
                       copier_allowed=True)
    for i in range(20):
        m.add(AccountState(f"A{i}", good, good.evaluation, 50_000))
    with pytest.raises(ValueError):
        m.add(AccountState("A20", good, good.evaluation, 50_000))
    with pytest.raises(ValueError):
        m.add(AccountState("A0", good, good.evaluation, 50_000))

    def boom(st):
        if st.account_id == "A3":
            raise RuntimeError("fallo")
        return "ok"
    res = m.run_isolated(boom)
    assert m.accounts["A3"].killed and not any(s.killed for k, s in m.accounts.items() if k != "A3")
    assert res["A4"] == "ok"
    assert m.copier_targets("A0") == []                      # nadie en modo con dinero real aún
    for aid in ("A0", "A1", "A2"):
        m.modes[aid].mode = Mode.EVALUATION
    assert m.copier_targets("A0") == ["A1", "A2"]
    nocopy = FirmProfile(firm="Y", name="z", evaluation=rules(), verified=True, automation_allowed=True)
    m.accounts["A2"] = AccountState("A2", nocopy, nocopy.evaluation, 50_000)
    assert m.copier_targets("A0") == ["A1"]
    m.kill_global("prueba")
    assert not m.trade_allowed("A1").ok
    assert AuditLog.verify(tmp_path / "a.jsonl")


def test_dashboard_renders_blocks_and_escapes():
    m = AccountManager()
    bad = FirmProfile(firm="<b>X</b>", name="y", evaluation=rules())
    m.add(AccountState("A<1>", bad, bad.evaluation, 50_500))
    page = render_dashboard(m, sims={"A<1>": {"p_pass": 0.42}})
    assert "reglas sin verificar" in page and "42.0%" in page
    assert "<b>X</b>" not in page and "&lt;b&gt;X&lt;/b&gt;" in page
    m.kill_global("manual")
    assert "KILL SWITCH GLOBAL" in render_dashboard(m)


def test_pool_from_trades_fills_zero_days():
    t = pd.DataFrame({"day": pd.to_datetime(["2026-01-02", "2026-01-05"]), "pnl_usd": [150.0, -80.0],
                      "mae_usd": [-40.0, -90.0], "mfe_usd": [200.0, 10.0]})
    days = pd.to_datetime(["2026-01-02", "2026-01-03", "2026-01-05"])
    p = ev.pool_from_trades(t, days)
    assert list(p.traded) == [True, False, True] and list(p.pnl) == [150.0, 0.0, -80.0]


def test_winning_day_without_pullback_does_not_breach_trailing():
    # día +2500 sin ningún retroceso: no debe contarse como caída hasta el umbral
    r = rules(profit_target=99_999)
    assert run([(2500, 0, 2500)], r)[0] == ev.TIMEOUT
    # un día perdedor que antes subió +2500 sí queda medido desde ese pico: 52500 - 2500 = 50000 (lock) -> -100 rompe
    assert run([(-50, -100, 2500)], r)[0] == ev.FAIL


def test_pool_uncertainty_degenerate_and_wide():
    same = ev.DayPool(np.full(40, 500.0), np.zeros(40), np.full(40, 500.0), np.ones(40, bool))
    u = ev.pass_prob_uncertainty(same, rules(), n_outer=20, n_inner=20)
    assert u["p05"] == u["p95"] == 1.0
    rng = np.random.default_rng(3)
    noisy = ev.DayPool(rng.normal(20, 400, 40), np.minimum(rng.normal(-200, 100, 40), 0), np.maximum(rng.normal(200, 100, 40), 0), np.ones(40, bool))
    u2 = ev.pass_prob_uncertainty(noisy, rules(), n_outer=40, n_inner=60)
    assert u2["p95"] - u2["p05"] > 0.1                      # con 40 días, la muestra pesa mucho


def test_eod_live_checks_intraday_but_trails_only_on_closes():
    r = rules(dd_type=DDType.TRAILING_EOD_LIVE, profit_target=99_999)
    assert run([(100, -3000, 100)], r)[0] == ev.FAIL                  # el umbral de cierre se vigila durante la sesión
    seq = [(100, 0, 2500), (-1000, -2400, 0)]                         # día 1 subió +2500 intradía y cerró +100
    assert run(seq, r)[0] == ev.TIMEOUT                               # umbral día 2 = 50100-2500 = 47600; mínimo 47700
    assert run(seq, rules(dd_type=DDType.TRAILING_INTRADAY, profit_target=99_999))[0] == ev.FAIL   # el intradía sí sube con el pico


def test_apex_profile_is_blocked_and_unverified():
    from fund.apex import apex_50k_eod
    p = apex_50k_eod()
    assert not p.verified and execution_blockers(p)
    assert p.evaluation.dd_type == DDType.TRAILING_EOD_LIVE and p.copier_allowed is False
    assert (p.evaluation.max_drawdown, p.evaluation.profit_target, p.evaluation.max_days) == (2000.0, 3000.0, 21)
    assert p.eval_fee == 189.0 and p.activation_fee is None
    assert apex_50k_eod(dd=2500, min_days=7, max_days=21).evaluation.max_drawdown == 2500


def test_synth_day_pool_shapes_and_expectancy():
    from fund.synth import day_pool
    p = day_pool(0.5, risk=400, rr=2.0, trades=2, n=4000, seed=1)
    assert len(p) == 4000 and (p.mae <= 0).all() and (p.mfe >= 0).all()
    assert p.pnl.mean() == pytest.approx(2 * (0.5 * 796 - 0.5 * 404), abs=40)       # 2 operaciones por día
    stop = day_pool(0.4, trades=2, rule="after_win", n=4000, seed=2)
    assert stop.pnl.min() >= -2 * 404 and stop.pnl.min() <= -404                      # tras perder, el día termina


def test_dukascopy_parser_and_resample():
    import lzma
    import struct
    from datetime import date
    import dukascopy as dk
    # 3 velas de 1 min (open, close, low, high escalados por 1000), a las 00:00, 00:01 y 00:07 UTC
    recs = [(0, 2900000, 2900500, 2899800, 2900700, 10.0), (60, 2900500, 2901000, 2900400, 2901200, 20.0),
            (420, 2901000, 2900000, 2899900, 2901100, 5.0)]
    raw = lzma.compress(b"".join(struct.pack(">IIIIIf", *r) for r in recs))
    df = dk.parse_candles(raw, date(2025, 2, 5), 1000.0)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"] and len(df) == 3
    assert df.iloc[0].open == 2900.0 and df.iloc[0].close == 2900.5 and df.iloc[0].high == 2900.7 and df.iloc[0].low == 2899.8
    assert str(df.index[0]) == "2025-02-05 00:00:00+00:00"
    m5 = dk.resample(df, "5min")
    assert len(m5) == 2 and m5.iloc[0].open == 2900.0 and m5.iloc[0].close == 2901.0 and m5.iloc[0].volume == 30.0
    assert dk.day_url("XAUUSD", date(2025, 2, 5)).endswith("/XAUUSD/2025/01/05/BID_candles_min_1.bi5")   # mes base 0
    assert dk.parse_candles(b"", date(2025, 2, 5), 1000.0).empty


def test_dukascopy_cache_retry_and_saturday_skip(tmp_path, monkeypatch):
    import lzma
    import struct
    import urllib.error
    from datetime import date
    import dukascopy as dk
    calls = []
    good = lzma.compress(struct.pack(">IIIIIf", 0, 2900000, 2900500, 2899800, 2900700, 1.0))

    def fake(sym, day, timeout=30):
        calls.append(day)
        if len(calls) == 1:
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)
        return good if day.weekday() != 6 else b""
    monkeypatch.setattr(dk, "_download", fake)
    sleeps = []
    df = dk.fetch_range("XAUUSD", date(2025, 2, 5), date(2025, 2, 10), cache_dir=tmp_path, pause=0, sleep=sleeps.append)
    assert 20.0 in sleeps                                              # esperó tras el 429
    assert date(2025, 2, 8) not in calls                                # sábado: no se pide
    assert len(df) == 4                                                 # mié, jue, vie, lun (domingo vacío)
    n = len(calls)
    dk.fetch_range("XAUUSD", date(2025, 2, 5), date(2025, 2, 10), cache_dir=tmp_path, pause=0, sleep=sleeps.append)
    assert len(calls) == n                                              # todo salió de la caché


def test_dukascopy_hourly_month_parse_and_cache(tmp_path, monkeypatch):
    import lzma
    import struct
    import dukascopy as dk
    recs = [(0, 2062688, 2062688, 2062688, 2062688, 0.0), (3600, 2062700, 2063000, 2062500, 2063100, 1.5)]
    raw = lzma.compress(b"".join(struct.pack(">IIIIIf", *r) for r in recs))
    df = dk.parse_hour_month(raw, 2024, 1, 1000.0)
    assert len(df) == 2 and str(df.index[1]) == "2024-01-01 01:00:00+00:00" and df.iloc[1].high == 2063.1
    assert dk.hour_url("XAUUSD", 2024, 1).endswith("/XAUUSD/2024/00/BID_candles_hour_1.bi5")      # mes base 0
    calls = []
    monkeypatch.setattr(dk, "download_hour_month", lambda sym, y, m, sleep=None: calls.append((y, m)) or raw)
    out = dk.fetch_hourly("XAUUSD", (2024, 1), (2024, 3), cache_dir=tmp_path)
    assert calls == [(2024, 1), (2024, 2), (2024, 3)] and len(out) == 6
    dk.fetch_hourly("XAUUSD", (2024, 1), (2024, 3), cache_dir=tmp_path)
    assert len(calls) == 3                                                                           # segunda vez, todo de caché
    assert len(dk.fetch_hourly("XAUUSD", (2024, 1), (2024, 4), cache_dir=tmp_path, download_missing=False)) == 6
