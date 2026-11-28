"""Resume los estudios de patrones calculados dentro de TraderOS (query_data, velas de 1 h, avance de 6 barras en ATR).
Edge = (media del patrón - media de TODAS las barras) con el signo del patrón (bajista: se invierte). t = edge / (s/sqrt(n)).
Los números de entrada son los devueltos por query_data (n, m, s)."""
import math

D = {  # (n, m, s)
 "MNQ 2019-05..2022": {"todas": (21653, .025060, 2.36900), "eng_bull": (899, .077931, 2.78022), "eng_bear": (959, .150452, 2.82304),
   "pin_bull": (1650, .124339, 2.33635), "pin_bear": (1172, -.109074, 2.24092), "sweep_bull": (1002, -.032963, 2.61298),
   "sweep_bear": (1302, .023870, 2.60119), "fb_bull": (278, -.148709, 2.31700), "fb_bear": (410, .115679, 2.61137)},
 "MNQ 2023..2026": {"todas": (23076, .077667, 2.47693), "eng_bull": (915, .070383, 3.11498), "eng_bear": (963, .107235, 3.03010),
   "pin_bull": (1799, .155359, 2.57505), "pin_bear": (1339, .141348, 2.47819), "sweep_bull": (1127, .127698, 2.58384),
   "sweep_bear": (1543, .131585, 2.88336), "fb_bull": (315, .130375, 2.27236), "fb_bear": (433, -.008335, 2.90017)},
 "MGC 2016..2021-06": {"todas": (32180, .064130, 2.16465), "eng_bull": (1310, -.012119, 2.39720), "eng_bear": (1252, .163233, 2.49380),
   "pin_bull": (2645, .034131, 2.14210), "pin_bear": (2207, .101595, 2.15436), "sweep_bull": (1294, .187937, 2.46679),
   "sweep_bear": (1605, .172358, 2.44813), "fb_bull": (352, .161265, 2.45523), "fb_bear": (457, -.013886, 2.01474)},
 "MGC 2021-07..2026": {"todas": (31980, .092089, 2.29573), "eng_bull": (1489, .095443, 3.04430), "eng_bear": (1284, .070222, 2.43734),
   "pin_bull": (2264, .075357, 2.07265), "pin_bear": (1995, .145998, 2.05501), "sweep_bull": (1577, -.114264, 2.49526),
   "sweep_bear": (1807, .118191, 2.34499), "fb_bull": (379, .051178, 2.21255), "fb_bear": (518, .011520, 2.01413)},
}
SIDE = {"eng_bull": 1, "eng_bear": -1, "pin_bull": 1, "pin_bear": -1, "sweep_bull": 1, "sweep_bear": -1, "fb_bull": 1, "fb_bear": -1}


def edge(block, pat):
    n, m, s = block[pat]
    base = block["todas"][1]
    e = SIDE[pat] * (m - base)
    return e, e / (s / math.sqrt(n)), n


print("Edge en unidades de ATR (avance 6 barras de 1 h), sobre la deriva; t de cada mitad y combinado por instrumento\n")
print(f"{'patrón':12s} | {'MNQ mitad1':>16s} {'MNQ mitad2':>16s} {'MNQ total':>16s} | {'MGC mitad1':>16s} {'MGC mitad2':>16s} {'MGC total':>16s}")
bonf = 3.0
res = []
for pat in SIDE:
    cells, tots = [], {}
    for inst in ("MNQ", "MGC"):
        blocks = [b for k, b in D.items() if k.startswith(inst)]
        es = [edge(b, pat) for b in blocks]
        for e, t, n in es:
            cells.append(f"{e:+.3f} (t{t:+.1f})")
        # combinado: media ponderada por n, varianza por bloque
        num = sum(e * n for e, t, n in es); den = sum(n for e, t, n in es)
        se = math.sqrt(sum((n * (D[k][pat][2] / math.sqrt(D[k][pat][0]))) ** 2 for (e, t, n), k in zip(es, [k for k in D if k.startswith(inst)]))) / den
        tot = num / den
        cells.append(f"{tot:+.3f} (t{tot / se:+.1f})")
        tots[inst] = (tot, tot / se, es)
    res.append((pat, tots))
    print(f"{pat:12s} | " + " ".join(f"{c:>16s}" for c in cells[:3]) + " | " + " ".join(f"{c:>16s}" for c in cells[3:]))
print(f"\nUmbral con 16 pruebas (8 patrones x 2 instrumentos): |t| >= ~{bonf}")
hits = [(p, i, v[0], v[1]) for p, t in res for i, v in t.items() if abs(v[1]) >= bonf]
print("Superan el umbral:", hits or "ninguno")
same = [(p, i) for p, t in res for i, v in t.items() if all(e > 0 for e, _, _ in v[2]) and v[1] > 1.5]
print("Positivos en las dos mitades y t total > 1.5:", same or "ninguno")
