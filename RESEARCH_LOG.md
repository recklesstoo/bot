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
