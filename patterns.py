"""Detectores de patrones de precio, CAUSALES (la señal de la barra t solo usa barras <= t).

Patrones: vela envolvente, pin bar (martillo / estrella), estructura (máximos y mínimos más altos o más bajos),
soportes/resistencias por pivotes (con niveles iguales = piscina de liquidez), barrido de liquidez y falso rompimiento.

Los pivotes se confirman `right` barras después de formarse: el pivote de la barra i se conoce en i+right.
Entrada: DataFrame con open, high, low, close y atr (de lab.prepare). Salida: DataFrame de banderas y niveles.
"""
import numpy as np
import pandas as pd


def swings(h, l, left: int = 3, right: int = 3):
    """Últimos dos máximos y mínimos de pivote YA CONFIRMADOS en cada barra: (sh1, sh2, sl1, sl2)."""
    n = len(h)
    sh1, sh2, sl1, sl2 = (np.full(n, np.nan) for _ in range(4))
    ch, cl = [np.nan, np.nan], [np.nan, np.nan]
    for t in range(n):
        i = t - right
        if i >= left:
            if h[i] > h[i - left:i].max() and h[i] >= h[i + 1:t + 1].max():
                ch = [h[i], ch[0]]
            if l[i] < l[i - left:i].min() and l[i] <= l[i + 1:t + 1].min():
                cl = [l[i], cl[0]]
        sh1[t], sh2[t], sl1[t], sl2[t] = ch[0], ch[1], cl[0], cl[1]
    return sh1, sh2, sl1, sl2


def _prev(a, k=1):
    out = np.full(len(a), np.nan)
    out[k:] = a[:-k]
    return out


def pattern_frame(df: pd.DataFrame, left: int = 3, right: int = 3, eq_tol: float = 0.25,
                  fb_window: int = 3, min_body_atr: float = 0.5, min_sweep_atr: float = 0.05) -> pd.DataFrame:
    o, h, l, c, atr = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "atr"))
    sh1, sh2, sl1, sl2 = swings(h, l, left, right)
    body, rng = np.abs(c - o), h - l
    po, pc = _prev(o), _prev(c)
    out = pd.DataFrame(index=df.index)

    # velas envolventes
    out["eng_bull"] = (pc < po) & (c > o) & (o <= pc) & (c >= po) & (body >= min_body_atr * atr)
    out["eng_bear"] = (pc > po) & (c < o) & (o >= pc) & (c <= po) & (body >= min_body_atr * atr)

    # pin bars
    lw, uw = np.minimum(o, c) - l, h - np.maximum(o, c)
    with np.errstate(invalid="ignore"):
        out["pin_bull"] = (rng > 0) & (lw >= 2 * body) & (lw >= 0.6 * rng) & (c >= l + 0.66 * rng)
        out["pin_bear"] = (rng > 0) & (uw >= 2 * body) & (uw >= 0.6 * rng) & (c <= h - 0.66 * rng)

    # estructura (contexto, conocido en t)
    out["hh"], out["hl"] = sh1 > sh2, sl1 > sl2
    out["lh"], out["ll"] = sh1 < sh2, sl1 < sl2
    out["eq_high"] = np.abs(sh1 - sh2) <= eq_tol * atr          # máximos iguales = liquidez arriba
    out["eq_low"] = np.abs(sl1 - sl2) <= eq_tol * atr

    # barrido de liquidez: pincha el último pivote conocido antes de la barra y cierra de vuelta
    sh_p, sl_p = _prev(sh1), _prev(sl1)
    with np.errstate(invalid="ignore"):
        out["sweep_bull"] = (l < sl_p) & (c > sl_p) & ((sl_p - l) >= min_sweep_atr * atr)
        out["sweep_bear"] = (h > sh_p) & (c < sh_p) & ((h - sh_p) >= min_sweep_atr * atr)
    prev_eq_low = np.nan_to_num(_prev(out["eq_low"].to_numpy(float)), nan=0.0).astype(bool)
    prev_eq_high = np.nan_to_num(_prev(out["eq_high"].to_numpy(float)), nan=0.0).astype(bool)
    out["sweep_eq_bull"] = out["sweep_bull"] & prev_eq_low
    out["sweep_eq_bear"] = out["sweep_bear"] & prev_eq_high

    # falso rompimiento: cierra fuera del pivote y en las siguientes fb_window barras vuelve a cerrar dentro
    fb_bear, fb_bull = np.zeros(len(c), bool), np.zeros(len(c), bool)
    with np.errstate(invalid="ignore"):
        broke_up, broke_dn = c > sh_p, c < sl_p
        for j in range(1, fb_window + 1):
            lv_up, lv_dn = _prev(sh_p, j), _prev(sl_p, j)
            bu = _prev(broke_up.astype(float), j) == 1
            bd = _prev(broke_dn.astype(float), j) == 1
            fb_bear |= bu & (c < lv_up)
            fb_bull |= bd & (c > lv_dn)
    out["fb_bear"], out["fb_bull"] = fb_bear, fb_bull
    out["sh1"], out["sl1"] = sh1, sl1
    return out


# nombre -> (columna, sentido, función de stop(h, l, t, tick, window))
def _stop_two_bars(side):
    return (lambda h, l, t, tick, w: min(l[t], l[t - 1]) - tick) if side > 0 else \
           (lambda h, l, t, tick, w: max(h[t], h[t - 1]) + tick)


def _stop_bar(side):
    return (lambda h, l, t, tick, w: l[t] - tick) if side > 0 else (lambda h, l, t, tick, w: h[t] + tick)


def _stop_window(side):
    return (lambda h, l, t, tick, w: l[max(t - w, 0):t + 1].min() - tick) if side > 0 else \
           (lambda h, l, t, tick, w: h[max(t - w, 0):t + 1].max() + tick)


EVENTS = {
    "engulfing_bull": ("eng_bull", 1, _stop_two_bars(1)), "engulfing_bear": ("eng_bear", -1, _stop_two_bars(-1)),
    "pin_bull": ("pin_bull", 1, _stop_bar(1)), "pin_bear": ("pin_bear", -1, _stop_bar(-1)),
    "sweep_bull": ("sweep_bull", 1, _stop_bar(1)), "sweep_bear": ("sweep_bear", -1, _stop_bar(-1)),
    "sweep_eq_bull": ("sweep_eq_bull", 1, _stop_bar(1)), "sweep_eq_bear": ("sweep_eq_bear", -1, _stop_bar(-1)),
    "false_break_bull": ("fb_bull", 1, _stop_window(1)), "false_break_bear": ("fb_bear", -1, _stop_window(-1)),
}
