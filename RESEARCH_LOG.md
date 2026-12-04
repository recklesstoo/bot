# Registro de investigación (resultados medidos, con fecha)

Todos los números salen de backtests de TraderOS (motor con costos en bps y orden propio de empates) y de análisis
propios sobre las operaciones exportadas. Nada de esto es ventaja demostrada.

## Descartado o sin ventaja
- Patrones simples, horas y contexto de premercado estático (Yahoo y Dukascopy): sin ventaja robusta.
- MGC pullback a VWAP 2R (años de datos): -0.025R, FAIL.
- MNQ VWAP 1R solo cortos (14 meses): -0.39R, FAIL.
- MNQ ORB 15 min solo cortos 1R, versión 1 (1.034 op): PF 0.96, -$5.216 (versión sin lado largo).
- ORB SHORT 1R (874 op): INVÁLIDA (stop mediano 21 pts en vez de ~84; hasta 114 contratos). No usar.

## ORB MNQ 2019-05-06 a 2026-11-30, OR 15 min, ventana 09:45-11:25, stop en el lado opuesto, riesgo $400
| Corrida | Op | Aciertos | R medio | PF | Resultado | H1 / H2 (R medio) | Años + |
|---|---|---|---|---|---|---|---|
| LONG 1R | 1.068 | 54.6% | +0.054 | 1.09 | +$12.782 | +0.047 / +0.061 | 6/8 |
| LONG 2R | 1.077 | 48.6% | +0.065 | 1.11 | +$15.736 | +0.066 / +0.063 | 7/8 |
| SHORT 2R | 1.036 | 44.7% | +0.095 | 1.17 | +$25.422 (tope 10 contratos) | +0.133 / +0.057 | 7/8 |

- Veredicto del informe: MARGINAL. Falla el Sharpe deflactado (prob. de que la mejor de 8 variantes sea azar ~20%).
- Apex 50K EOD, 21 sesiones, riesgo $400: aprobar LONG 1R 1.9%, LONG 2R 4.3%, SHORT 2R 10.2%. Sin límite de tiempo: sin medir.
- Stop mediano ~82 pts: con riesgo $100 solo caben 14-16% de las operaciones largas (stop <= 45 pts).
- Incumple el tope de 10 contratos en LONG 2R (14 op, máx 27) y SHORT 2R (7 op, máx 38).

## Hipótesis H* (ancho del rango 47.5-77.25 pts)
- Hallada explorando LONG (38 celdas miradas): +0.178R dentro vs ~-0.015 fuera, t=3.75. En % del precio desaparece.
- Prueba independiente en SHORT 2R: +0.119 dentro vs +0.083 fuera, Welch t=0.43. NO CONFIRMADA.

## Pendiente
- Controles de deriva (entrada sin señal a las 09:50) y muestra independiente en MGC.
- Filtro RVOL_OPEN > 1.0 y ATR_PCT >= 67 (definido, no medido).
- SHORT 1R corregido.
- Plan de 7 corridas (~35 créditos) y etiquetado de contexto con tablas diarias: pendiente de créditos.

## Filtro VWAP (anclado 08:00 ET) + rango de Londres (03:00-07:00 ET) sobre el ORB (2019-05 a 2026-11, MNQ)
Contexto calculado por día desde ohlcv_15m (VWAP 08:00-09:45; apertura 09:30 vs máx/mín de Londres) y cruzado con las
operaciones. Tres reglas fijadas antes de mirar: V (a favor del VWAP), L (a favor de Londres), VL (ambas). 9 celdas.
Largo: precio > VWAP / apertura > máx. Londres. Corto: al revés.
| Muestra | Regla | Dentro (n, R) | Fuera (n, R) | t dif |
|---|---|---|---|---|
| LONG 1R | V | 708, +0.083 | 359, -0.005 | +1.48 |
| LONG 1R | L | 248, +0.032 | 819, +0.060 | -0.42 |
| LONG 1R | VL | 179, +0.049 | 888, +0.054 | -0.07 |
| LONG 2R | V | 716, +0.095 | 360, +0.003 | +1.30 |
| SHORT 2R (independiente) | V | 603, +0.094 | 433, +0.096 | -0.02 |
| SHORT 2R | L | 192, +0.080 | 844, +0.098 | -0.18 |
| SHORT 2R | VL | 133, +0.093 | 903, +0.095 | -0.02 |
Veredicto: NO CONFIRMADO. El VWAP mejora algo los largos (t~1.4) pero no los cortos; Londres no aporta. Ninguna pasa t>3.
Nota: el SHORT 1R del motor es inválido, así que 1R solo tiene muestra válida en largos.

## Regla del usuario: VWAP (08:00 ET, a las 09:45) respecto al rango de Londres (03:00-07:00 ET)
Largo si VWAP > máximo de Londres; corto si VWAP < mínimo de Londres. Calculado por día desde ohlcv_15m (1.958 sesiones).
| Muestra | A favor (n, R) | Resto (n, R) | t dif | 
|---|---|---|---|
| LONG 1R | 290, +0.072 | 777, +0.046 | +0.43 |
| LONG 2R | 295, +0.131 | 781, +0.039 | +1.24 |
| SHORT 2R | 229, +0.137 | 807, +0.082 | +0.57 |
| 2R largos+cortos | 524, +0.134 (H1 +0.126 / H2 +0.141) | 1588, +0.061 | +1.23 |
Mismo signo en las dos mitades y en los dos lados, pero NO significativo (t<3). Apex 21 sesiones con solo "a favor": 8.9%.
Hallazgo exploratorio (post hoc, NO aceptado): por estado del VWAP en la dirección del trade (largos+cortos 2R):
a favor +0.134 (n=524, t vs 0 = 2.6) | dentro del rango de Londres +0.015 (n=1126, t=0.4) | en contra +0.172 (n=462, t=3.1).
Es decir, la ventaja del ORB aparece cuando el VWAP está FUERA del rango de Londres (en cualquier sentido), no dentro.
Pendiente de confirmar en muestra independiente (MGC o datos futuros) antes de usarlo.

## MGC (oro) ORB, OR 15 min (08:20-08:35 ET), ventana 08:35-10:55, stop lado opuesto, riesgo $400 (motor TraderOS, 2026-12-03)
| Corrida | Periodo | Op | Aciertos | PF | Neto motor | Nota |
|---|---|---|---|---|---|---|
| LONG 2R | 2021-01 a 2026-12 | 926 | 40.4% | 0.99 | -$1.262 | bruto antes de costos +$10.898; costos del motor $12.160 |
| LONG 1R | 2016-01 a 2026-12 | 1.846 | 47.9% | 0.81 | -$55.216 (DD -56%) | bruto -$13.333 (negativo ANTES de costos) |
LONG 1R: stop mediano 5.1 pts, máx 66 contratos, 518 operaciones por encima del tope de 10 (el motor no lo aplica).
Costos exactos ($3 por contrato ida y vuelta) casi iguales a los del motor: -$61.660. Negativo en ambas mitades (R medio -0.119 / -0.049).
Veredicto: el ORB de oro NO replica la ventaja pequeña de MNQ. Rechazado. Sin muestra independiente que apoye el filtro VWAP/Londres.
SHORT de oro no corrido (5 créditos): probable mismo resultado.

## NQ ORB LONG 2R, muestra independiente 2016-01-19 a 2019-05-03 (motor TraderOS, 1 contrato fijo, 2026-12-03)
Stop = mínimo del rango de apertura (codificado como nivel, aceptado por el motor). 501 operaciones, todas largas.
Aciertos 44.7%, PF 0.962, neto -$4.498 (bruto +$1.795; costos del motor $6.293), expectativa +0.012 R (bruta de ~0), DD -18%.
Por año (fecha de salida): 2016 +$208 (153) | 2017 +$2.544 (147) | 2018 -$14.222 (151) | 2019 +$6.972 (50). Muy inestable.
Stop medio 26.9 pts (rango 2-86 en las primeras 200 del libro). NO es un fallo del stop: NQ valía ~4.500-7.000 entonces
(vs ~18.000+ ahora), así que el rango de 15 min es mucho más estrecho. El criterio "mediana 70-90 pts" era de MNQ 2019-2026 y no aplica aquí.
Veredicto: la ventaja pequeña de MNQ (+0.05 a +0.10 R) NO se replica en 2016-2019 (≈0 R, PF<1 tras costos). Sin confirmación independiente.
Corridas NQ 2-4 (corto 2R, 1R) no ejecutadas. Prueba VWAP/Londres en este periodo: pendiente (SQL propio).

### Regla VWAP/Londres sobre las 501 operaciones de NQ 2016-2019 (SQL propio sobre ohlcv_1m, sin créditos)
VWAP 08:00-09:45 ET (típico x volumen) vs rango de Londres 03:00-07:00 ET; muestra independiente de MNQ 2019-2026. Solo largos.
| VWAP respecto a Londres | n | R medio 2R (neto motor) | t | H1 | H2 |
|---|---|---|---|---|---|
| Encima del máximo (regla del usuario) | 132 | +0.133 | 1.41 | +0.109 (n72) | +0.161 (n60) |
| Dentro del rango | 282 | -0.028 | -0.43 | -0.014 | -0.044 |
| Debajo del mínimo (en contra) | 87 | -0.041 | -0.36 | +0.131 (n32) | -0.142 (n55) |
| Fuera por cualquier lado | 219 | +0.064 | 0.87 | +0.116 | +0.016 |
Dirección igual que en MNQ (+0.131 para largos a favor, 2R) y mismo signo en las dos mitades, pero t<3 y diferencia a favor-vs-dentro t~1.3: NO significativo.
La hipótesis exploratoria "ventaja fuera del rango en cualquier sentido" NO se replica (en contra: -0.041, MNQ daba +0.172) -> descartada.
Aproximación 1R (cierres de 5 min, no del motor): a favor +0.080 (t 1.10), total -0.013. Solo orientativo.
Con ~132 operaciones en 3.3 años (~0.8/semana) y +0.13 R, no alcanza para una evaluación de 1 mes.

## Prompts AlphaClub (Terminator, F1, RBI): humo mecánico con Yahoo NQ=F (60 sesiones de 5m, 2026-09 a 2026-12) — research/alpha_proxies.py
SOLO comprueba que las reglas se pueden implementar y cuántas señales dan; n demasiado pequeña para medir ventaja.
Señales en ~48 sesiones útiles: Terminator corto 1 | F1 (línea OR) 0 | F1 (línea VWAP) 2 | RBI NY barrido-recuperación 36 (15 largos, 21 cortos; R medio +0.1, sin significado).
Condiciones: VWAP<mínimo de Londres en 9/48 sesiones; sesgo M15 con >=2 pivotes desde 08:00 en 25/48; 31 envolventes en 09:45-10:15.
Conclusión: Terminator y F1 tal como están escritos dan ~1 señal cada 60 sesiones (unas 30 en 7 años): no validables. Dukascopy no pudo descargarse (límite de red).
