"""Laboratorio intradía para MNQ / MGC (barras de 5 min).

Piezas:
  prepare()        features por barra y niveles diarios (VWAP, rvol, PDH/PDL, rango overnight)
  SPECS            4 estrategias x 3 variantes -> una señal por sesión como máximo
  simulate_trade() 3 modelos de salida (fixed2R, scale, trail) con reglas fijas
  shadow_trades()  simula TODAS las señales (sombra), para poder medir cada variante
  select_walk_forward() elige qué variante tomar usando solo el pasado
  contracts()      tamaño por riesgo en contratos enteros

Nada aquí toca un exchange. El backtest serio se hace en TraderOS con esta misma lógica.
"""
import numpy as np
import pandas as pd

POINT_VALUE = {"MNQ": 2.0, "MGC": 10.0}
TICK = {"MNQ": 0.25, "MGC": 0.10}
SESSION = {"MNQ": ((9, 30), (16, 0)), "MGC": ((8, 20), (13, 30))}  # hora ET
COMM_SIDE = 0.5   # USD por contrato y lado (ajustar al broker)
BAR_MIN = 5


# ------------------------------------------------------------------ features
def prepare(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    d = df[["open", "high", "low", "close", "volume"]].copy()
    if d.index.tz is None:
        d.index = d.index.tz_localize("UTC")
    d.index = d.index.tz_convert("America/New_York")
    (oh, om), (ch, cm) = SESSION[symbol]
    t = d.index.hour * 60 + d.index.minute
    rth = (t >= oh * 60 + om) & (t < ch * 60 + cm)
    d["rth"] = rth
    day = pd.Series(d.index.normalize(), index=d.index).where(rth)
    d["rday"] = day
    d["oday"] = day.bfill()          # las barras fuera de sesión pertenecen a la sesión siguiente

    pc = d["close"].shift(1)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - pc).abs(), (d["low"] - pc).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()

    base = d.groupby(t)["volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    d["rvol"] = (d["volume"] / base).replace([np.inf, -np.inf], np.nan)

    tp = (d["high"] + d["low"] + d["close"]) / 3
    pv = (tp * d["volume"]).where(rth)
    vv = d["volume"].where(rth)
    d["vwap"] = (pv.groupby(d["rday"]).cumsum() / vv.groupby(d["rday"]).cumsum()).fillna(d["close"])
    return d



PRE_MIN = 90   # ventana de acumulación previa a la apertura (minutos)


def _premarket_stats(d: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Rango de la ventana premarket de cada sesión: extremos, ancho, sesgo y ancho mediano previo."""
    (oh, om), _ = SESSION[symbol]
    o = oh * 60 + om
    t = d.index.hour * 60 + d.index.minute
    p = d[(~d["rth"]) & (t >= o - PRE_MIN) & (t < o)]
    rows = {}
    for day, g in p.groupby("oday"):
        if len(g) < 0.8 * PRE_MIN // BAR_MIN:
            continue
        hi, lo = g["high"].max(), g["low"].min()
        rows[day] = dict(pre_hi=hi, pre_lo=lo, pre_w=hi - lo, pre_up=(g["close"] > (hi + lo) / 2).mean())
    out = pd.DataFrame.from_dict(rows, orient="index")
    if not out.empty:
        out["pre_med"] = out["pre_w"].shift(1).rolling(20, min_periods=5).median()
    return out

def _day_context(d: pd.DataFrame, symbol: str) -> dict:
    sess = d[d["rth"]].groupby("rday").agg(high=("high", "max"), low=("low", "min"))
    on = d[~d["rth"]].groupby("oday").agg(onh=("high", "max"), onl=("low", "min"))
    on["on_rng"] = on["onh"] - on["onl"]
    on["on_med"] = on["on_rng"].shift(1).rolling(20, min_periods=5).median()
    ctx = pd.DataFrame(index=sess.index)
    ctx["pdh"], ctx["pdl"] = sess["high"].shift(1), sess["low"].shift(1)
    ctx = ctx.join(on[["onh", "onl", "on_med"]])
    pm = _premarket_stats(d, symbol)
    if not pm.empty:
        ctx = ctx.join(pm)
    return ctx.to_dict("index")


# ----------------------------------------------------------------- señales
def _level_break(g, hi, lo, k0, kmax, mode, tick, rvol_min=None, stop_long=None, stop_short=None):
    cl, lw, hg, rv = g["close"].values, g["low"].values, g["high"].values, g["rvol"].values
    pend = 0
    for k in range(k0, min(kmax, len(g) - 1)):
        ok = rvol_min is None or (np.isfinite(rv[k]) and rv[k] >= rvol_min)
        if mode == "break":
            if ok and cl[k] > hi:
                return dict(k=k, side=1, stop=stop_long)
            if ok and cl[k] < lo:
                return dict(k=k, side=-1, stop=stop_short)
        else:  # retest: rompe, vuelve a tocar el nivel y rechaza
            if pend == 0:
                pend = 1 if cl[k] > hi else (-1 if cl[k] < lo else 0)
            elif pend == 1:
                if cl[k] <= hi:
                    pend = 0
                elif lw[k] <= hi:
                    return dict(k=k, side=1, stop=lw[k] - tick)
            else:
                if cl[k] >= lo:
                    pend = 0
                elif hg[k] >= lo:
                    return dict(k=k, side=-1, stop=hg[k] + tick)
    return None


def _kmax(g, minutes_after_open):
    return minutes_after_open // BAR_MIN


def orb(g, c, n_min, mode, rvol_min=None):
    nb = n_min // BAR_MIN
    if len(g) <= nb + 2:
        return None
    hi, lo = g["high"].iloc[:nb].max(), g["low"].iloc[:nb].min()
    if hi <= lo:
        return None
    return _level_break(g, hi, lo, nb, _kmax(g, 120), mode, c["tick"], rvol_min, stop_long=lo, stop_short=hi)


def on_break(g, c, mode, compressed=False):
    onh, onl = c.get("onh"), c.get("onl")
    if onh is None or onl is None or not np.isfinite(onh) or not np.isfinite(onl) or onh <= onl:
        return None
    if compressed and not (np.isfinite(c.get("on_med", np.nan)) and (onh - onl) <= 0.8 * c["on_med"]):
        return None
    mid = (onh + onl) / 2
    return _level_break(g, onh, onl, 0, _kmax(g, 60), mode, c["tick"], None, stop_long=mid, stop_short=mid)


def vwap_pullback(g, c, band_atr=0.0, dry=False):
    cl, op, lo, hi = g["close"].values, g["open"].values, g["low"].values, g["high"].values
    vw, vol, atr = g["vwap"].values, g["volume"].values, g["atr"].values
    for k in range(12, min(len(g) - 1, c["end_min"] // BAR_MIN - 12)):
        if not np.isfinite(atr[k]) or atr[k] <= 0:
            continue
        up = vw[k] > vw[k - 6] and (cl[k - 6:k] > vw[k - 6:k]).mean() >= 0.7
        dn = vw[k] < vw[k - 6] and (cl[k - 6:k] < vw[k - 6:k]).mean() >= 0.7
        quiet = (not dry) or vol[k] < vol[k - 10:k].mean()
        if up and quiet and lo[k] <= vw[k] + band_atr * atr[k] and cl[k] > vw[k] and cl[k] > op[k]:
            return dict(k=k, side=1, stop=min(lo[k], vw[k]) - 0.5 * atr[k])
        if dn and quiet and hi[k] >= vw[k] - band_atr * atr[k] and cl[k] < vw[k] and cl[k] < op[k]:
            return dict(k=k, side=-1, stop=max(hi[k], vw[k]) + 0.5 * atr[k])
    return None


def sweep(g, c, min_depth_atr=0.0, rvol_min=None):
    pdh, pdl = c.get("pdh"), c.get("pdl")
    if pdh is None or pdl is None or not np.isfinite(pdh) or not np.isfinite(pdl):
        return None
    cl, lo, hi, atr, rv = g["close"].values, g["low"].values, g["high"].values, g["atr"].values, g["rvol"].values
    for k in range(0, min(len(g) - 1, c["end_min"] // BAR_MIN - 12)):
        if not np.isfinite(atr[k]):
            continue
        ok = rvol_min is None or (np.isfinite(rv[k]) and rv[k] >= rvol_min)
        if ok and hi[k] > pdh and cl[k] < pdh and hi[k] - pdh >= min_depth_atr * atr[k]:
            return dict(k=k, side=-1, stop=hi[k] + c["tick"])
        if ok and lo[k] < pdl and cl[k] > pdl and pdl - lo[k] >= min_depth_atr * atr[k]:
            return dict(k=k, side=1, stop=lo[k] - c["tick"])
    return None



def liq_pullback(g, c, level="edge", range_min=30, src="open30"):
    """Rango/acumulación -> sesgo -> ruptura (no se entra) -> retroceso a un nivel -> entrada.

    rango : src='pre'    acumulación de los 90 min previos a la apertura (ancho <= 0.8 x mediana 20d)
            src='open30' primeros 30 min de la sesión (referencia).

    sesgo : >=60% de los cierres del rango en la mitad superior (largo) o inferior (corto).
    ruptura: primera barra que cierra fuera del rango A FAVOR del sesgo; si cierra primero
             en contra, no hay operación.
    nivel : 'edge' borde roto del rango | 'half' 50% del impulso | 'vwap'.
    gatillo: la barra toca el nivel, cierra del lado de la tendencia y a favor de su apertura.
    R     : tamaño del retroceso (extremo del impulso - mínimo del retroceso).
    Stop  : mínimo del retroceso - 1 tick.  Objetivo: cierre de la señal + 2R.
    """
    if src == "pre":      # acumulación premarket, válida solo si está comprimida
        hi, lo, w, med, share_up = (c.get(k, np.nan) for k in ("pre_hi", "pre_lo", "pre_w", "pre_med", "pre_up"))
        if not np.all(np.isfinite([hi, lo, w, med, share_up])) or hi <= lo or w > 0.8 * med:
            return None
        nb = 0
    else:                 # rango de los primeros range_min minutos de la sesión
        nb = range_min // BAR_MIN
        if len(g) <= nb + 4:
            return None
        hi, lo = g["high"].iloc[:nb].max(), g["low"].iloc[:nb].min()
        if hi <= lo:
            return None
        share_up = (g["close"].iloc[:nb] > (hi + lo) / 2).mean()
    s = 1 if share_up >= 0.6 else (-1 if share_up <= 0.4 else 0)
    if s == 0:
        return None
    tick = c["tick"]
    O, C = s * g["open"].values, s * g["close"].values
    Hs = g["high"].values if s > 0 else -g["low"].values
    Ls = g["low"].values if s > 0 else -g["high"].values
    vw, atr = s * g["vwap"].values, g["atr"].values
    edge, opp = (s * hi, s * lo) if s > 0 else (-lo, -hi)   # borde a favor / en contra, en espacio s
    last = min(len(g) - 1, c["end_min"] // BAR_MIN - 12)
    kb = None
    for k in range(nb, min(len(g) - 1, nb + 18)):            # ruptura en los primeros 90 min tras el rango
        if C[k] > edge:
            kb = k
            break
        if C[k] < opp:
            return None
    if kb is None:
        return None
    ext, pb = Hs[kb], np.inf
    for k in range(kb + 1, last):
        if Hs[k] > ext:
            ext, pb = Hs[k], np.inf
            continue
        pb = min(pb, Ls[k])
        if not np.isfinite(pb) or not np.isfinite(atr[k]):
            continue
        d = ext - pb
        if d < max(2 * tick, 0.3 * atr[k]):
            continue
        lvl = {"edge": edge, "half": ext - 0.5 * (ext - edge), "vwap": vw[k]}[level]
        if Ls[k] <= lvl and C[k] > lvl and C[k] > O[k]:
            return dict(k=k, side=s, stop=s * (pb - tick), target=s * (C[k] + 2 * d))
    return None

SPECS = {
    "ORB15_break":       lambda g, c: orb(g, c, 15, "break"),
    "ORB30_break_rvol":  lambda g, c: orb(g, c, 30, "break", rvol_min=1.3),
    "ORB15_retest":      lambda g, c: orb(g, c, 15, "retest"),
    "VWAP_touch":        lambda g, c: vwap_pullback(g, c, 0.0, False),
    "VWAP_band":         lambda g, c: vwap_pullback(g, c, 0.5, False),
    "VWAP_dry":          lambda g, c: vwap_pullback(g, c, 0.0, True),
    "SWEEP_any":         lambda g, c: sweep(g, c, 0.0, None),
    "SWEEP_deep":        lambda g, c: sweep(g, c, 0.1, None),
    "SWEEP_deep_rvol":   lambda g, c: sweep(g, c, 0.1, 1.2),
    "ON_break":          lambda g, c: on_break(g, c, "break"),
    "ON_compressed":     lambda g, c: on_break(g, c, "break", compressed=True),
    "ON_retest":         lambda g, c: on_break(g, c, "retest"),
    "LIQ_pre_edge":      lambda g, c: liq_pullback(g, c, "edge", src="pre"),
    "LIQ_pre_half":      lambda g, c: liq_pullback(g, c, "half", src="pre"),
    "LIQ_pre_vwap":      lambda g, c: liq_pullback(g, c, "vwap", src="pre"),
    "LIQ_edge":          lambda g, c: liq_pullback(g, c, "edge"),
    "LIQ_half":          lambda g, c: liq_pullback(g, c, "half"),
    "LIQ_vwap":          lambda g, c: liq_pullback(g, c, "vwap"),
}
EXITS = ("fixed2R", "scale", "trail")


# ------------------------------------------------------------------ salidas
def simulate_trade(g, k, side, stop, mode, symbol, target=None):
    """Entra en la apertura de la barra k+1. Devuelve (r_neto, motivo, entry, R_puntos) o None.

    Reglas (sin discrecionalidad):
      fixed2R : stop inicial, objetivo 2R.
      scale   : 50% a 1R, stop del resto a breakeven, el resto sigue con trailing 2 ATR.
      trail   : stop inicial; tras +1R, trailing de 2 ATR desde el máximo favorable.
      abs_target : stop inicial y objetivo absoluto `target` (precio) dado por la estrategia.
    Siempre cierra al final de la sesión. Si stop y objetivo caen en la misma barra, gana el stop.
    """
    e = k + 1
    if e >= len(g):
        return None
    s = float(side)
    O, C = s * g["open"].values, s * g["close"].values
    H = g["high"].values if s > 0 else -g["low"].values
    L = g["low"].values if s > 0 else -g["high"].values
    atr = g["atr"].shift(1).values
    entry, st = O[e], s * stop
    R = entry - st
    tick = TICK[symbol]
    if R < 2 * tick:
        return None

    tgt = None if target is None else s * float(target)
    cur, best, rem, acc, hit1, reason = st, entry, 1.0, 0.0, False, "eod"
    for j in range(e, len(g)):
        if L[j] <= cur:
            px = min(O[j], cur)
            acc += rem * (px - entry) / R
            rem, reason = 0.0, ("stop" if not hit1 and cur == st else "be/trail")
            break
        if mode == "abs_target" and tgt is not None and H[j] >= tgt:
            acc += rem * (tgt - entry) / R
            rem, reason = 0.0, "target"
            break
        if mode == "fixed2R" and H[j] >= entry + 2 * R:
            acc += rem * 2.0
            rem, reason = 0.0, "target"
            break
        if mode == "scale" and not hit1 and H[j] >= entry + R:
            acc += 0.5 * 1.0
            rem, hit1, cur = 0.5, True, max(cur, entry)
        if mode in ("scale", "trail") and (hit1 or best >= entry + R) and np.isfinite(atr[j]):
            cur = max(cur, best - 2 * atr[j])
        best = max(best, H[j])
    if rem > 0:
        acc += rem * (C[-1] - entry) / R
    cost_pts = 2 * tick + 2 * COMM_SIDE / POINT_VALUE[symbol]
    return acc - cost_pts / R, reason, s * entry, R


def size_trade(R_pts: float, symbol: str, mode: str, max_risk_usd: float) -> int:
    """Contratos para esta operación, o 0 si no se puede operar.

    - Riesgo = contratos x R x valor del punto, sin superar max_risk_usd.
    - 'scale' cierra el 50% a 1R: exige al menos 2 contratos.
    """
    n = contracts(max_risk_usd, R_pts, symbol)
    if mode == "scale" and n < 2:
        return 0
    return n


def shadow_trades(d: pd.DataFrame, symbol: str, specs=None, exits=EXITS,
                  max_risk_usd: float = 200.0) -> pd.DataFrame:
    """Simula todas las señales de todas las variantes y salidas (operaciones 'sombra').

    Aplica el tope de riesgo por operación: si 1 contrato ya supera max_risk_usd
    (o 'scale' no tiene 2 contratos) la operación se descarta y se cuenta en `skipped`.
    """
    specs = specs or SPECS
    ctx_all = _day_context(d, symbol)
    (_, _), (ch, cm) = SESSION[symbol]
    (oh, om), _ = SESSION[symbol]
    exp_bars = ((ch * 60 + cm) - (oh * 60 + om)) // BAR_MIN
    rows, skipped = [], {}
    for day, g in d[d["rth"]].groupby("rday"):
        if len(g) < 0.9 * exp_bars or day not in ctx_all:
            continue
        c = dict(ctx_all[day], tick=TICK[symbol], end_min=(ch * 60 + cm) - (oh * 60 + om))
        for name, fn in specs.items():
            sig = fn(g, c)
            if not sig:
                continue
            for ex in (("abs_target",) if sig.get("target") is not None else exits):
                res = simulate_trade(g, sig["k"], sig["side"], sig["stop"], ex, symbol, sig.get("target"))
                if res:
                    r, why, entry, R = res
                    n = size_trade(R, symbol, ex, max_risk_usd)
                    if n == 0:
                        skipped[(name, ex)] = skipped.get((name, ex), 0) + 1
                        continue
                    rows.append(dict(day=day, t_entry=g.index[sig["k"] + 1], spec=name, exit=ex,
                                     side=sig["side"], entry=entry, R_pts=R, r=r, reason=why,
                                     contracts=n, risk_usd=n * R * POINT_VALUE[symbol],
                                     pnl_usd=r * n * R * POINT_VALUE[symbol]))
    out = pd.DataFrame(rows)
    out.attrs["skipped"] = skipped
    return out


# ---------------------------------------------------------------- selección
def select_walk_forward(trades: pd.DataFrame, k_shrink=30, min_n=20, min_score=0.0) -> pd.DataFrame:
    """Cada día toma (a lo sumo) UNA operación: la variante×salida con mejor R esperado
    encogido hacia 0, calculado SOLO con días anteriores. Aprende de todas las operaciones sombra."""
    hist, picks = {}, []
    for day, grp in trades.sort_values(["day", "t_entry"]).groupby("day"):
        best = None
        for row in grp.itertuples():
            s, n = hist.get((row.spec, row.exit), (0.0, 0))
            if n >= min_n:
                score = s / (n + k_shrink)
                if score > min_score and (best is None or score > best[0]):
                    best = (score, row)
        if best:
            picks.append(dict(day=day, spec=best[1].spec, exit=best[1].exit, score=best[0], r=best[1].r))
        for row in grp.itertuples():          # recién después se aprende del día
            s, n = hist.get((row.spec, row.exit), (0.0, 0))
            hist[(row.spec, row.exit)] = (s + row.r, n + 1)
    return pd.DataFrame(picks)


def contracts(risk_usd: float, R_pts: float, symbol: str) -> int:
    """Contratos enteros que caben en el riesgo. 0 = no operar (el stop es demasiado ancho)."""
    return int(risk_usd // (R_pts * POINT_VALUE[symbol]))
