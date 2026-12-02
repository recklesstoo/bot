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

POINT_VALUE = {"MNQ": 2.0, "MGC": 10.0, "NQ": 20.0, "MES": 5.0, "ES": 50.0, "GC": 100.0}
TICK = {"MNQ": 0.25, "MGC": 0.10, "NQ": 0.25, "MES": 0.25, "ES": 0.25, "GC": 0.10}
SESSION = {"MNQ": ((9, 30), (16, 0)), "MGC": ((8, 20), (13, 30)), "NQ": ((9, 30), (16, 0)),
           "MES": ((9, 30), (16, 0)), "ES": ((9, 30), (16, 0)), "GC": ((8, 20), (13, 30))}  # hora ET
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
    pv2 = (tp * tp * d["volume"]).where(rth)
    var = pv2.groupby(d["rday"]).cumsum() / vv.groupby(d["rday"]).cumsum() - d["vwap"] ** 2
    d["vwap_sd"] = np.sqrt(var.clip(lower=0)).fillna(0.0)
    tm_all = d.index.hour * 60 + d.index.minute
    ny = (tm_all >= 480) & (tm_all < 720)                     # sesión NY del indicador: 8:00-12:00 ET
    dkey = pd.Series(d.index.normalize(), index=d.index)
    d["vwap_ny"] = (tp * d["volume"]).where(ny).groupby(dkey).cumsum() / d["volume"].where(ny).groupby(dkey).cumsum()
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
    sess["day_rng_med"] = (sess["high"] - sess["low"]).shift(1).rolling(20, min_periods=5).median()
    on = d[~d["rth"]].groupby("oday").agg(onh=("high", "max"), onl=("low", "min"))
    on["on_rng"] = on["onh"] - on["onl"]
    on["on_med"] = on["on_rng"].shift(1).rolling(20, min_periods=5).median()
    ctx = pd.DataFrame(index=sess.index)
    ctx["pdh"], ctx["pdl"] = sess["high"].shift(1), sess["low"].shift(1)
    ctx["day_rng_med"] = sess["day_rng_med"]
    ctx = ctx.join(on[["onh", "onl", "on_med"]])
    (oh_, om_), _ = SESSION[symbol]
    tm = d.index.hour * 60 + d.index.minute
    om_min = oh_ * 60 + om_
    pre = ~d["rth"]
    lon = d[pre & (tm >= 180) & (tm < 420)].groupby("oday").agg(lon_hi=("high", "max"), lon_lo=("low", "min"))
    orw = d[pre & (tm >= om_min - 30) & (tm < om_min)].groupby("oday").agg(or_hi=("high", "max"), or_lo=("low", "min"))
    m15 = d[pre & (tm >= om_min - 15) & (tm < om_min)].groupby("oday").agg(m15_hi=("high", "max"), m15_lo=("low", "min"))
    ctx = ctx.join(lon).join(orw).join(m15)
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
    return _pullback(g, c, s, hi if s > 0 else lo, kb, level)


def _pullback(g, c, s, edge_price, kb, level):
    """Desde la ruptura aceptada (barra kb): sigue el impulso, mide el retroceso y da la señal."""
    tick = c["tick"]
    O, C = s * g["open"].values, s * g["close"].values
    Hs = g["high"].values if s > 0 else -g["low"].values
    Ls = g["low"].values if s > 0 else -g["high"].values
    vw, atr = s * g["vwap"].values, g["atr"].values
    edge = s * edge_price
    last = min(len(g) - 1, c["end_min"] // BAR_MIN - 12)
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


def find_balance(full, i_end, cap, min_bars=18, max_bars=300, edge_frac=0.15,
                 min_touch=2, min_total=6, max_rvol=0.9, hvn_ratio=1.5):
    """Zona de acumulación que termina en la barra i_end, SIN duración fija.

    Toma la ventana más larga hacia atrás (hasta max_bars) cuya altura no supera `cap`, y exige:
      - al menos min_bars barras;
      - 'muchos toques a los extremos': episodios de toque en la franja superior e inferior
        (edge_frac de la altura) >= min_touch por lado y >= min_total en total;
      - volumen bajo: rvol medio de la zona <= max_rvol;
      - nodo de alto volumen: en el perfil de volumen (20 niveles), el POC >= hvn_ratio x el nivel medio.
    Devuelve dict(hi, lo, poc, share_up, start, end, touches) o None.
    """
    H, L, C, V, RV = full["high"], full["low"], full["close"], full["volume"], full["rvol"]
    if i_end < min_bars:
        return None
    hi_v, lo_v, start = H[i_end], L[i_end], i_end
    for j in range(i_end - 1, max(i_end - max_bars, 0) - 1, -1):
        nh, nl = max(hi_v, H[j]), min(lo_v, L[j])
        if nh - nl > cap:
            break
        hi_v, lo_v, start = nh, nl, j
    n = i_end - start + 1
    h = hi_v - lo_v
    if n < min_bars or h <= 0:
        return None

    def episodes(m):
        return int((m[1:] & ~m[:-1]).sum() + m[0])

    top = H[start:i_end + 1] >= hi_v - edge_frac * h
    bot = L[start:i_end + 1] <= lo_v + edge_frac * h
    t_top, t_bot = episodes(top), episodes(bot)
    if t_top < min_touch or t_bot < min_touch or t_top + t_bot < min_total:
        return None
    rv = RV[start:i_end + 1]
    rv = rv[np.isfinite(rv)]
    if len(rv) < 0.5 * n or rv.mean() > max_rvol:
        return None
    tp = (H[start:i_end + 1] + L[start:i_end + 1] + C[start:i_end + 1]) / 3
    bins = np.linspace(lo_v, hi_v, 21)
    vb = np.bincount(np.clip(np.digitize(tp, bins) - 1, 0, 19), weights=V[start:i_end + 1], minlength=20)
    poc = int(vb.argmax())
    if vb.mean() <= 0 or vb[poc] < hvn_ratio * vb.mean():
        return None
    # absorción = esfuerzo (volumen alto) sin resultado (el precio no avanza): en el extremo inferior,
    # barra con rvol >= 1.2 que rechaza (cierra en el 40% superior de su rango) = venta absorbida (alcista);
    # en el superior, cierre en el 40% inferior = compra absorbida (bajista).
    z_h, z_l, z_c = H[start:i_end + 1], L[start:i_end + 1], C[start:i_end + 1]
    rng = z_h - z_l
    cp = np.where(rng > 0, (z_c - z_l) / np.where(rng > 0, rng, 1), 0.5)
    effort = np.nan_to_num(RV[start:i_end + 1], nan=0.0) >= 1.2
    abs_bottom, abs_top = int((bot & effort & (cp >= 0.6)).sum()), int((top & effort & (cp <= 0.4)).sum())
    return dict(hi=hi_v, lo=lo_v, poc=(bins[poc] + bins[poc + 1]) / 2, start=start, end=i_end,
                share_up=float((z_c > (hi_v + lo_v) / 2).mean()), touches=(t_top, t_bot),
                abs_bottom=abs_bottom, abs_top=abs_top)


def _intent(g, k, s, atr_min=1.2, body_min=0.6, close_loc=0.7, rvol_min=1.3):
    """La barra que rompe debe mostrar INTENCIÓN: desplazamiento, cuerpo grande, cierre en el extremo y volumen en expansión."""
    o, h, l, cl = g["open"].values[k], g["high"].values[k], g["low"].values[k], g["close"].values[k]
    atr, rv = g["atr"].values[k], g["rvol"].values[k]
    rng = h - l
    if rng <= 0 or not np.isfinite(atr) or not np.isfinite(rv):
        return False
    loc = (cl - l) / rng if s > 0 else (h - cl) / rng
    return rng >= atr_min * atr and abs(cl - o) / rng >= body_min and loc >= close_loc and rv >= rvol_min


def liq_balance(g, c, level="edge", cap_frac=0.35, break_bars=24, intent=False, absorption=False):
    """Acumulación detectada por perfil (find_balance) -> aceptación fuera -> retroceso -> entrada.

    Aceptación: dos cierres consecutivos fuera de la zona, en el sentido del sesgo.
    Sesgo     : >=60% de los cierres de la zona en su mitad superior (largos) o <=40% (cortos).
                Con absorption=True el sesgo lo da la absorción: venta absorbida abajo (largo) o compra
                absorbida arriba (corto), y debe haber más absorción a favor que en contra.
    intent    : la barra que rompe debe pasar _intent (desplazamiento + cuerpo + cierre + volumen).
    Una ruptura aceptada contra el sesgo anula el día. La zona se recalcula en cada barra de los
    primeros break_bars de la sesión, usando solo barras ya cerradas.
    """
    full, g0, med = c.get("full"), c.get("g0"), c.get("day_rng_med", np.nan)
    if full is None or g0 is None or not np.isfinite(med):
        return None
    cl = g["close"].values
    for k in range(0, min(len(g) - 2, break_bars)):
        z = find_balance(full, g0 + k - 1, cap_frac * med)
        if z is None:
            continue
        up = cl[k] > z["hi"] and cl[k + 1] > z["hi"]
        dn = cl[k] < z["lo"] and cl[k + 1] < z["lo"]
        if not (up or dn):
            continue
        s = 1 if up else -1
        if intent and not _intent(g, k, s):
            continue
        if absorption:
            mine, other = (z["abs_bottom"], z["abs_top"]) if s > 0 else (z["abs_top"], z["abs_bottom"])
            if mine < 1 or mine <= other:
                return None
        elif (s > 0 and z["share_up"] < 0.6) or (s < 0 and z["share_up"] > 0.4):
            return None
        return _pullback(g, c, s, z["hi"] if s > 0 else z["lo"], k + 1, level)
    return None



def video_nq(g, c, stop_pts, bias="all", window_bars=12):
    """Estrategia de un coach (NAS100 -> MNQ), según su explicación y diapositivas. Barras de 5 min, ventana 9:30-10:30 ET.

    Rango de apertura (OR) = 9:00-9:30 ET. Londres = 3:00-7:00 ET. VWAP = el de la sesión NY del indicador (anclado 8:00 ET),
    sin bandas. Niveles de posicionamiento: máx/mín de la vela M15 previa a la apertura (9:15-9:30), de Londres y de la sesión
    regular previa. Dirección (en el cierre de la vela de señal), tres versiones porque el coach dice que los tres alineados son
    "preferiblemente" y que basta el VWAP:
        'vwap'    : por encima (debajo) del VWAP.
        'vwap_or' : además por encima del máx (debajo del mín) del OR.
        'all'     : además por encima del máx (debajo del mín) de Londres.
    Ejecución: el CUERPO de la vela rompe un nivel a favor de la dirección (largo: apertura <= nivel < cierre).
    Stop fijo de stop_pts puntos desde el cierre de la señal. Primera señal de la ventana.
    """
    if c.get("symbol") != "MNQ":
        return None
    keys = ("or_hi", "or_lo", "m15_hi", "m15_lo", "lon_hi", "lon_lo", "pdh", "pdl")
    v = {k: c.get(k) for k in keys}
    if any(x is None or not np.isfinite(x) for x in v.values()) or len(g) < window_bars + 1 or "vwap_ny" not in g:
        return None
    op, cl, vw = g["open"].values, g["close"].values, g["vwap_ny"].values
    for k in range(0, min(window_bars, len(g) - 1)):
        if not np.isfinite(vw[k]):
            continue
        up = cl[k] > vw[k] and (bias == "vwap" or cl[k] > v["or_hi"]) and (bias != "all" or cl[k] > v["lon_hi"])
        dn = cl[k] < vw[k] and (bias == "vwap" or cl[k] < v["or_lo"]) and (bias != "all" or cl[k] < v["lon_lo"])
        if up and any(op[k] <= L < cl[k] for L in (v["m15_hi"], v["lon_hi"], v["pdh"])):
            return dict(k=k, side=1, stop=cl[k] - stop_pts)
        if dn and any(cl[k] < L <= op[k] for L in (v["m15_lo"], v["lon_lo"], v["pdl"])):
            return dict(k=k, side=-1, stop=cl[k] + stop_pts)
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
    "VIDEO_vwap_sl50": lambda g, c: video_nq(g, c, 50.0, "vwap"),
    "VIDEO_vwap_sl55": lambda g, c: video_nq(g, c, 55.0, "vwap"),
    "VIDEO_vwap_sl75": lambda g, c: video_nq(g, c, 75.0, "vwap"),
    "VIDEO_vwap_sl100": lambda g, c: video_nq(g, c, 100.0, "vwap"),
    "VIDEO_vwapor_sl50": lambda g, c: video_nq(g, c, 50.0, "vwap_or"),
    "VIDEO_vwapor_sl55": lambda g, c: video_nq(g, c, 55.0, "vwap_or"),
    "VIDEO_vwapor_sl75": lambda g, c: video_nq(g, c, 75.0, "vwap_or"),
    "VIDEO_vwapor_sl100": lambda g, c: video_nq(g, c, 100.0, "vwap_or"),
    "VIDEO_all_sl50": lambda g, c: video_nq(g, c, 50.0, "all"),
    "VIDEO_all_sl55": lambda g, c: video_nq(g, c, 55.0, "all"),
    "VIDEO_all_sl75": lambda g, c: video_nq(g, c, 75.0, "all"),
    "VIDEO_all_sl100": lambda g, c: video_nq(g, c, 100.0, "all"),
    "LIQ_bal_edge":      lambda g, c: liq_balance(g, c, "edge"),
    "LIQ_bal_half":      lambda g, c: liq_balance(g, c, "half"),
    "LIQ_bal_vwap":      lambda g, c: liq_balance(g, c, "vwap"),
    "LIQ_int_edge":      lambda g, c: liq_balance(g, c, "edge", intent=True),
    "LIQ_abs_edge":      lambda g, c: liq_balance(g, c, "edge", intent=True, absorption=True),
    "LIQ_pre_edge":      lambda g, c: liq_pullback(g, c, "edge", src="pre"),
    "LIQ_pre_half":      lambda g, c: liq_pullback(g, c, "half", src="pre"),
    "LIQ_pre_vwap":      lambda g, c: liq_pullback(g, c, "vwap", src="pre"),
    "LIQ_edge":          lambda g, c: liq_pullback(g, c, "edge"),
    "LIQ_half":          lambda g, c: liq_pullback(g, c, "half"),
    "LIQ_vwap":          lambda g, c: liq_pullback(g, c, "vwap"),
}
EXITS = ("fixed1R", "fixed1_5R", "fixed2R", "fixed3R", "scale", "trail")


# ------------------------------------------------------------------ salidas
def simulate_trade(g, k, side, stop, mode, symbol, target=None, detail=False):
    """Entra en la apertura de la barra k+1. Devuelve (r_neto, motivo, entry, R_puntos) o None.

    Reglas (sin discrecionalidad):
      fixed1R / fixed1_5R / fixed2R / fixed3R : stop inicial, objetivo de 1R, 1.5R, 2R o 3R.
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
    mae, mfe = 0.0, 0.0
    exit_j = len(g) - 1
    for j in range(e, len(g)):
        mae, mfe = min(mae, (L[j] - entry) / R), max(mfe, (H[j] - entry) / R)
        if L[j] <= cur:
            px = min(O[j], cur)
            acc += rem * (px - entry) / R
            rem, reason = 0.0, ("stop" if not hit1 and cur == st else "be/trail")
            exit_j = j
            break
        if mode == "abs_target" and tgt is not None and H[j] >= tgt:
            acc += rem * (tgt - entry) / R
            rem, reason = 0.0, "target"
            exit_j = j
            break
        fixed = {"fixed1R": 1.0, "fixed1_5R": 1.5, "fixed2R": 2.0, "fixed3R": 3.0}.get(mode)
        if fixed and H[j] >= entry + fixed * R:
            acc += rem * fixed
            rem, reason = 0.0, "target"
            exit_j = j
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
    out = (acc - cost_pts / R, reason, s * entry, R)
    return out + (mae, mfe, exit_j) if detail else out


def size_trade(R_pts: float, symbol: str, mode: str, max_risk_usd: float, max_contracts: int = 10) -> int:
    """Contratos para esta operación, o 0 si no se puede operar.

    - Riesgo = contratos x R x valor del punto, sin superar max_risk_usd.
    - 'scale' cierra el 50% a 1R: exige al menos 2 contratos.
    """
    n = min(contracts(max_risk_usd, R_pts, symbol), max_contracts)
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
    full = {k: d[k].values for k in ("open", "high", "low", "close", "volume", "rvol")}
    for day, g in d[d["rth"]].groupby("rday"):
        if len(g) < 0.9 * exp_bars or day not in ctx_all:
            continue
        c = dict(ctx_all[day], tick=TICK[symbol], end_min=(ch * 60 + cm) - (oh * 60 + om), symbol=symbol)
        c["full"], c["g0"] = full, int(d.index.get_indexer([g.index[0]])[0])
        for name, fn in specs.items():
            sig = fn(g, c)
            if not sig:
                continue
            for ex in (("abs_target",) if sig.get("target") is not None else exits):
                res = simulate_trade(g, sig["k"], sig["side"], sig["stop"], ex, symbol, sig.get("target"), detail=True)
                if res:
                    r, why, entry, R, mae_r, mfe_r, xj = res
                    n = size_trade(R, symbol, ex, max_risk_usd)
                    if n == 0:
                        skipped[(name, ex)] = skipped.get((name, ex), 0) + 1
                        continue
                    rows.append(dict(day=day, t_entry=g.index[sig["k"] + 1], t_exit=g.index[xj], spec=name, exit=ex,
                                     side=sig["side"], entry=entry, R_pts=R, r=r, reason=why,
                                     contracts=n, risk_usd=n * R * POINT_VALUE[symbol],
                                     pnl_usd=r * n * R * POINT_VALUE[symbol],
                                     mae_usd=mae_r * n * R * POINT_VALUE[symbol],
                                     mfe_usd=mfe_r * n * R * POINT_VALUE[symbol]))
    out = pd.DataFrame(rows)
    out.attrs["skipped"] = skipped
    return out


# ---------------------------------------------------------------- selección
def select_walk_forward(trades: pd.DataFrame, k_shrink=30, min_n=20, min_score=0.0,
                        max_per_day=1, second_rule="always", context=None) -> pd.DataFrame:
    """Cada día toma hasta `max_per_day` operaciones, de variantes distintas y sin solaparse en el tiempo,
    ordenadas por R esperado encogido hacia 0 calculado SOLO con días anteriores. Aprende de todas las
    operaciones sombra. second_rule='after_win': las siguientes solo si la anterior ganó.
    context: dict {día: etiqueta de contexto de premercado}. Con contexto, el aprendizaje y la elección se hacen POR contexto:
    solo se ejecuta la variante que ese contexto ha demostrado funcionar; sin historial suficiente en ese contexto, no se opera."""
    hist, picks = {}, []
    has_exit = "t_exit" in trades.columns
    key = (lambda day, row: (context.get(day), row.spec, row.exit)) if context is not None else (lambda day, row: (row.spec, row.exit))
    for day, grp in trades.sort_values(["day", "t_entry"]).groupby("day"):
        cands = []
        for row in grp.itertuples():
            s, n = hist.get(key(day, row), (0.0, 0))
            if n >= min_n and s / (n + k_shrink) > min_score:
                cands.append((s / (n + k_shrink), row))
        cands.sort(key=lambda x: -x[0])
        chosen, specs_used, free_at = [], set(), None
        for score, row in cands:
            if len(chosen) >= max_per_day:
                break
            if row.spec in specs_used:
                continue
            if chosen and has_exit and (free_at is None or row.t_entry < free_at):
                continue
            if chosen and second_rule == "after_win" and chosen[-1][1].r <= 0:
                break
            chosen.append((score, row))
            specs_used.add(row.spec)
            free_at = row.t_exit if has_exit else None
        for k, (score, row) in enumerate(sorted(chosen, key=lambda x: x[1].t_entry)):
            picks.append(dict(day=day, order=k, context=(context.get(day) if context is not None else None),
                              spec=row.spec, exit=row.exit, score=score, r=row.r,
                              pnl_usd=getattr(row, "pnl_usd", float("nan")),
                              mae_usd=getattr(row, "mae_usd", float("nan")),
                              mfe_usd=getattr(row, "mfe_usd", float("nan"))))
        for row in grp.itertuples():          # recién después se aprende del día
            s, n = hist.get(key(day, row), (0.0, 0))
            hist[key(day, row)] = (s + row.r, n + 1)
    return pd.DataFrame(picks)


def contracts(risk_usd: float, R_pts: float, symbol: str) -> int:
    """Contratos enteros que caben en el riesgo. 0 = no operar (el stop es demasiado ancho)."""
    return int(risk_usd // (R_pts * POINT_VALUE[symbol]))
