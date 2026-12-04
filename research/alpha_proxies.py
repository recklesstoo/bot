"""Humo de los 3 prompts AlphaClub (Terminator, F1, RBI) en datos de 1 minuto. SOLO comprueba mecánica
(horarios, causalidad, conteos, costos); con ~semanas de datos NO mide ventaja.
Reglas congeladas (variante primaria de cada prompt), ET con DST, barras completas, entrada en la apertura de la barra siguiente."""
import numpy as np, pandas as pd

TICK, PV = 0.25, 2.0          # MNQ
COST_RT = 2 * (TICK * PV) + 2 * 0.5   # 1 tick por lado + $0.50 comisión por lado, por contrato

def load(df):
    d = df[["open","high","low","close","volume"]].copy()
    if d.index.tz is None: d.index = d.index.tz_localize("UTC")
    d.index = d.index.tz_convert("America/New_York")
    return d

def resample(d, rule):
    return d.resample(rule, label="left", closed="left").agg(
        {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}).dropna(subset=["open"])

def engulf(b, i, side):
    """Envolvente de cuerpo real completo, sin dojis; igualdad NO cuenta."""
    if i < 1: return False
    po, pc, o, c = b.open.iloc[i-1], b.close.iloc[i-1], b.open.iloc[i], b.close.iloc[i]
    if side == "long":  return pc < po and c > o and o < pc and c > po
    return pc > po and c < o and o > pc and c < po

def sim(b1, i_fill, side, stop, tgt_r, end_ts):
    """Simula con barras de 1m desde i_fill. Empate stop/objetivo en la misma barra -> stop."""
    e = b1.open.iloc[i_fill]
    e = e + TICK if side == "long" else e - TICK            # 1 tick en contra
    R = abs(e - stop)
    if R < 2 * TICK: return None
    tgt = e + tgt_r * R if side == "long" else e - tgt_r * R
    for j in range(i_fill, len(b1)):
        h, l = b1.high.iloc[j], b1.low.iloc[j]
        hit_s = l <= stop if side == "long" else h >= stop
        hit_t = h >= tgt if side == "long" else l <= tgt
        if hit_s: return -1.0 - COST_RT / (R * PV), "stop", j
        if hit_t: return tgt_r - COST_RT / (R * PV), "target", j
        if b1.index[j] >= end_ts:
            x = b1.close.iloc[j]; r = (x - e) / R if side == "long" else (e - x) / R
            return r - COST_RT / (R * PV), "time", j
    return None

def days(d):
    return sorted(set(d.index.normalize()))

def levels(d, day):
    g = lambda a, b: d.loc[day.replace(hour=a[0], minute=a[1]):day.replace(hour=b[0], minute=b[1]) - pd.Timedelta(minutes=1)]
    lon = g((3,0),(7,0)); pre = g((9,0),(9,30))
    rth = d.loc[day.replace(hour=9, minute=30):day.replace(hour=15, minute=59)]
    return lon, pre, rth

def vwap_at(d, day, until):
    s = d.loc[day.replace(hour=8, minute=0):until - pd.Timedelta(minutes=1)]
    tp = (s.high + s.low + s.close) / 3
    return (tp * s.volume).sum() / s.volume.sum() if s.volume.sum() > 0 else np.nan

def run_terminator(d1, tf="5min", tgt_r=1.0):
    """TERMINATOR_SHORT_PROXY: bajo el mínimo del rango 09:00-09:30, VWAP<mínimo Londres, envolvente bajista que cierra
    bajo ese mínimo, señal y relleno antes de 10:00. Stop 1 tick sobre el máximo de la envolvente. Máx. 1 op/día."""
    out = []
    for day in days(d1):
        lon, pre, rth = levels(d1, day)
        if len(lon) < 20 or len(pre) < 4 or len(rth) < 12: continue
        watched = pre.low.min(); v = vwap_at(d1, day, day.replace(hour=9, minute=30))
        if not (v < lon.low.min()): continue
        b = resample(d1.loc[day.replace(hour=9, minute=30):day.replace(hour=10, minute=0)], tf)
        for i in range(1, len(b)):
            t_close = b.index[i] + pd.Timedelta(tf)
            if t_close > day.replace(hour=10, minute=0): break          # señal completa antes de 10:00
            if engulf(b, i, "short") and b.close.iloc[i] < watched and b.close.iloc[i-1] >= watched:
                k = d1.index.get_indexer([t_close])[0]
                if k < 0 or d1.index[k] >= day.replace(hour=10, minute=0): break
                r = sim(d1, k, "short", b.high.iloc[i] + TICK, tgt_r, day.replace(hour=15, minute=55))
                if r: out.append((day.date(), "terminator_short", tf, *r[:2]))
                break
    return out

def run_f1(d1, ref="OR", tgt_r=1.0, tf="1min"):
    """F1_ENGULF_PROXY en 09:30-10:15: envolvente cuyo cierre queda del lado correcto de la línea de prueba
    (OR = rango 09:30-09:45 ya completo; VWAP = VWAP desde 08:00), sesgo M15 causal por pivotes confirmados, 1 op/día."""
    out = []
    for day in days(d1):
        lon, pre, rth = levels(d1, day)
        if len(rth) < 12: continue
        orr = d1.loc[day.replace(hour=9, minute=30):day.replace(hour=9, minute=44)]
        if len(orr) < 3: continue
        oh, ol = orr.high.max(), orr.low.min()
        b = resample(d1.loc[day.replace(hour=9, minute=45):day.replace(hour=10, minute=15)], tf)
        m15 = resample(d1.loc[day.replace(hour=8, minute=0):day.replace(hour=10, minute=15)], "15min")
        for i in range(1, len(b)):
            t_close = b.index[i] + pd.Timedelta(tf)
            if t_close > day.replace(hour=10, minute=15): break
            vw = vwap_at(d1, day, b.index[i]) if ref == "VWAP" else None
            done = m15[m15.index + pd.Timedelta("15min") <= t_close]       # solo M15 ya completas
            if len(done) < 5: continue
            hi, lo = done.high.values, done.low.values
            piv_h = [hi[j] for j in range(1, len(hi) - 1) if hi[j] > hi[j-1] and hi[j] > hi[j+1]]
            piv_l = [lo[j] for j in range(1, len(lo) - 1) if lo[j] < lo[j-1] and lo[j] < lo[j+1]]
            if len(piv_h) < 2 or len(piv_l) < 2: continue
            up = piv_h[-1] > piv_h[-2] and piv_l[-1] > piv_l[-2]; dn = piv_h[-1] < piv_h[-2] and piv_l[-1] < piv_l[-2]
            c = b.close.iloc[i]
            for side, ok in (("long", up), ("short", dn)):
                if not ok or not engulf(b, i, side): continue
                line_ok = (c > (oh if ref == "OR" else vw)) if side == "long" else (c < (ol if ref == "OR" else vw))
                if not line_ok: continue
                k = d1.index.get_indexer([t_close])[0]
                if k < 0: continue
                stop = b.low.iloc[i] - TICK if side == "long" else b.high.iloc[i] + TICK
                r = sim(d1, k, side, stop, tgt_r, day.replace(hour=10, minute=15))
                if r: out.append((day.date(), f"f1_{ref}_{side}", tf, *r[:2]))
                break
            else: continue
            break
    return out

def run_rbi_ny(d1, tgt_r=1.0, tf="5min"):
    """NY_RBI_SWEEP_RECLAIM: balance 09:30-09:45 congelado; barrido >=1 tick más allá de un borde y cierre de vuelta dentro,
    entrada 09:45-10:15, stop 1 tick tras el extremo barrido, 1 op/día."""
    out = []
    for day in days(d1):
        _, _, rth = levels(d1, day)
        if len(rth) < 12: continue
        bal = d1.loc[day.replace(hour=9, minute=30):day.replace(hour=9, minute=44)]
        if len(bal) < 3: continue
        bh, bl = bal.high.max(), bal.low.min()
        b = resample(d1.loc[day.replace(hour=9, minute=45):day.replace(hour=10, minute=15)], tf)
        for i in range(len(b)):
            t_close = b.index[i] + pd.Timedelta(tf)
            if t_close > day.replace(hour=10, minute=15): break
            sw_lo = b.low.iloc[i] <= bl - TICK and b.close.iloc[i] > bl
            sw_hi = b.high.iloc[i] >= bh + TICK and b.close.iloc[i] < bh
            side = "long" if sw_lo and not sw_hi else "short" if sw_hi and not sw_lo else None
            if not side: continue
            k = d1.index.get_indexer([t_close])[0]
            if k < 0: continue
            stop = b.low.iloc[i] - TICK if side == "long" else b.high.iloc[i] + TICK
            r = sim(d1, k, side, stop, tgt_r, day.replace(hour=15, minute=55))
            if r: out.append((day.date(), f"rbi_ny_{side}", tf, *r[:2]))
            break
    return out

def summarize(rows):
    df = pd.DataFrame(rows, columns=["day", "variant", "tf", "r", "exit"])
    if df.empty: return df
    g = df.groupby(["variant", "tf"]).agg(n=("r", "size"), mean_r=("r", "mean"), win=("r", lambda s: (s > 0).mean()))
    return g
