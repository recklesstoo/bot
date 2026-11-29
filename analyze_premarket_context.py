"""¿Predice el contexto de PREMERCADO (apertura 9:30 frente a VWAP desde las 8:00 y frente a Londres 3-7) la dirección de la primera hora?
Calculado dentro de TraderOS (barras de 15 min, MNQ 2019-2026). r = % de 9:30 a 10:30. Ventaja = signo * (media del contexto - media de todos los días del tramo).
Los números (n, m, s) son los devueltos por query_data; 3 tramos de tiempo para ver consistencia."""
import math

CH = {  # tramo: {contexto: (n, media %, desv)}
 "2019-05..2021-08": {"todos": (600, .049714, .603658), "lu": (141, .044210, .579064), "luv": (113, .054223, .602449), "ld": (113, .099660, .729493), "ldv": (78, .083739, .794591), "vu": (325, .066351, .611040), "vd": (275, .030052, .595325)},
 "2021-09..2023-12": {"todos": (602, .003747, .665393), "lu": (138, -.077267, .673051), "luv": (110, -.017773, .686041), "ld": (142, .019746, .702181), "ldv": (118, .016657, .704110), "vu": (277, .020924, .642869), "vd": (325, -.010894, .684652)},
 "2024-01..2026-11": {"todos": (750, -.010556, .572040), "lu": (206, -.022038, .546460), "luv": (169, -.004640, .555608), "ld": (160, .026606, .648139), "ldv": (123, .016645, .659442), "vu": (391, .006648, .538189), "vd": (359, -.029294, .606967)},
}
NAMES = {"vu": "COMPRA: abre sobre el VWAP (8:00)", "luv": "COMPRA: sobre VWAP y sobre máx de Londres", "lu": "COMPRA: sobre máx de Londres",
         "vd": "VENTA: abre bajo el VWAP", "ldv": "VENTA: bajo VWAP y bajo mín de Londres", "ld": "VENTA: bajo mín de Londres"}
SIDE = {"vu": 1, "luv": 1, "lu": 1, "vd": -1, "ldv": -1, "ld": -1}
print(f"{'contexto':44s} {'n':>5s} " + " ".join(f"{k:>15s}" for k in CH) + f" {'TOTAL edge%':>12s} {'t':>6s}")
for c in ("vu", "luv", "lu", "vd", "ldv", "ld"):
    cells, num, den, var = [], 0.0, 0, 0.0
    for k, blk in CH.items():
        n, m, s = blk[c]
        e = SIDE[c] * (m - blk["todos"][1])
        se = s / math.sqrt(n)
        cells.append(f"{e:+.3f}(t{e / se:+.1f})")
        num += e * n; den += n; var += (n * se) ** 2
    tot = num / den
    se_t = math.sqrt(var) / den
    print(f"{NAMES[c]:44s} {den:5d} " + " ".join(f"{x:>15s}" for x in cells) + f" {tot:+12.4f} {tot / se_t:+6.1f}")
print("\nEdge en % del precio a favor de la dirección del contexto, en la primera hora (9:30-10:30). 0.01% ~ 2.7 puntos de MNQ a 27.000.")
