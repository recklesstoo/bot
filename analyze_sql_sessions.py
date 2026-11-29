"""Patrones en 15 min por sesión (apertura de Londres 3-5 ET y de Nueva York 9:30-11 ET), 2025, calculado dentro de TraderOS.
edge = sentido * (media del patrón - media de todas las barras de la misma celda), en ATR a 6 barras; t = edge / (s/sqrt(n))."""
import math

COLS = ["eb", "er", "sb", "sr", "fb", "fr"]
NAMES = {"eb": "envolvente alcista", "er": "envolvente bajista", "sb": "barrido alcista", "sr": "barrido bajista",
         "fb": "falso rompimiento alcista", "fr": "falso rompimiento bajista"}
SIDE = {"eb": 1, "er": -1, "sb": 1, "sr": -1, "fb": 1, "fr": -1}
# (ses, hv): n_all, m_all, then por patrón (n, m, s)
DATA = {
 "MNQ": {("LON", 0): (2043, -0.003973, {"eb": (68, -0.111118, 0.86024), "er": (64, 0.153436, 0.97533), "sb": (67, -0.008550, 1.37181), "sr": (94, -0.205868, 0.99178), "fb": (20, 0.286701, 0.89475), "fr": (30, 0.112182, 0.98467)}),
         ("NY", 1): (1493, -0.004007, {"eb": (104, 0.245587, 2.94275), "er": (110, 0.147213, 3.45419), "sb": (179, -0.549988, 3.59240), "sr": (196, -0.086793, 4.55640), "fb": (47, 0.425495, 3.14020), "fr": (55, -0.173904, 3.81872)})},
 "MGC": {("LON", 0): (1981, 0.089481, {"eb": (77, 0.228230, 1.29139), "er": (68, 0.030086, 1.30914), "sb": (60, 0.229390, 1.48893), "sr": (130, 0.238239, 1.09983), "fb": (19, 0.004755, 1.39994), "fr": (25, 0.317068, 1.17375)}),
         ("NY", 1): (939, 0.275986, {"eb": (62, 0.212577, 2.08261), "er": (58, -0.245864, 2.48206), "sb": (100, 0.061672, 2.53311), "sr": (108, 0.226201, 2.55347), "fb": (23, 0.440028, 1.57816), "fr": (36, -0.337156, 2.90105)}),
         ("NY", 0): (605, 0.394491, {"eb": (25, 0.321726, 3.29160), "er": (22, -0.470811, 2.52910), "sb": (7, 0.287981, 5.48463), "sr": (35, 0.391149, 3.40384), "fb": (3, -0.101215, 2.82227), "fr": (12, -0.549724, 3.03301)})},
}
print("Edge (ATR, avance 6 barras de 15 min) sobre la deriva de la misma sesión, solo celdas con n>=30; t entre paréntesis\n")
rows = []
for inst, cells in DATA.items():
    for (ses, hv), (n_all, m_all, pats) in cells.items():
        for p in COLS:
            n, m, s = pats[p]
            if n < 30:
                continue
            e = SIDE[p] * (m - m_all)
            t = e / (s / math.sqrt(n))
            rows.append((inst, ses, p, n, e, t))
print(f"{'inst':4s} {'ses':4s} {'patrón':26s} {'n':>5s} {'edge':>8s} {'t':>6s}")
for r in sorted(rows, key=lambda x: -abs(x[5])):
    print(f"{r[0]:4s} {r[1]:4s} {NAMES[r[2]]:26s} {r[3]:5d} {r[4]:+8.3f} {r[5]:+6.1f}")
print(f"\nPruebas con n>=30: {len(rows)} -> umbral |t| de Bonferroni ~{3.0 if len(rows) > 10 else 2.5}; mayores |t|:", [round(abs(r[5]), 1) for r in sorted(rows, key=lambda x: -abs(x[5]))[:3]])
