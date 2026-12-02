# Sistema: qué está hecho, qué no, y qué falta para operar

Estado general: **OBSERVER/PAPER simulado.** Ninguna estrategia está validada, así que el agente no puede abrir
operaciones ni siquiera en simulación (ver "Por qué hoy no opera"). No hay conexión con ningún broker.

| § del prompt | Estado | Dónde |
|---|---|---|
| 2 Instrumentos (MNQ, NQ, MES, ES, MGC, GC) | Hecho (valor de punto, tick y sesión) | `lab.py` |
| 3 Conectividad TradingView/broker | **No hay.** Webhook de alertas con PAPER; generador OIF de NinjaTrader **no verificado** | `bridge/server.py`, `bridge/ninjatrader.py` |
| 4 Análisis multitemporal (MSS, BOS, FVG, OB, perfil de volumen...) | **Parcial.** Hay VWAP, ATR, rango de apertura, niveles del día previo/Londres, barridos y falsas rupturas (`lab.py`, `patterns.py`). Faltan FVG, order blocks, volume profile, multi-temporal en vivo | |
| 5 Order flow | Interfaz con procedencia real/aproximada. **Sin datos reales**: lo aproximado nunca cuenta como real | `agent/orderflow.py` |
| 6 Régimen | Reglas fijas para 6 etiquetas; acumulación/distribución/reversión **no clasificadas**; sin validar | `agent/regime.py` |
| 7 Motor de estrategias | Registro A–J con estado de validación y compuertas (200 operaciones, expectativa > 0 en las dos mitades, Sharpe deflactado, costos reales). Detectores en vivo: solo los del laboratorio por lotes | `agent/registry.py` |
| 8 Puntuación 0-100 | Hecho con los pesos del prompt; componente no medido = ausente, no 0 | `agent/score.py` |
| 9 Riesgo | Hecho: $100/op, $300/día, 3 op/día, parar tras 2 pérdidas, stop obligatorio, sin martingala, límite más restrictivo | `fund/risk.py` |
| 10 Horarios | Hecho con DST. Calendario: solo si le das un archivo; sin cobertura = no se opera | `agent/sessions.py`, `agent/econ.py` |
| 11 Ejecución | Bracket simulado; sin broker real; sin confirmación de ejecución real | `bridge/` |
| 12 Varias cuentas | Gestor con fallos aislados y copiador bloqueado hasta verificar reglas | `fund/accounts.py` |
| 13 Validación cuantitativa | Herramientas hechas (walk-forward, Monte Carlo, sensibilidad). **Resultados: ninguna estrategia pasa** | `lab.py`, `fund/evalsim.py` |
| 14 Aprendizaje | Base SQLite de operaciones/decisiones/incidentes. Propuestas automáticas de mejora: **no** | `agent/store.py` |
| 15 Modos | Máquina de modos con compuertas y autorización explícita para dinero real | `fund/modes.py` |
| 16 Seguridad | Kill switch con cierre total, conciliación, latido, auditoría con hashes, ids anti-duplicado. **Protección que sobrevive si el bot cae: no existe** (debe vivir en NinjaTrader) | `bridge/` |
| 17 Reporte de sesión | Hecho | `agent/store.py` |

## Por qué hoy no opera
La nota solo tiene 45/100 puntos de información (faltan order flow real, liquidez y contexto multitemporal) y el
mínimo es 60. Además ninguna estrategia está en estado VALIDATED. Se resuelve con datos y con backtests, no con código.

## Falta para pasar a EVALUATION (todo lo siguiente lo debes hacer o autorizar tú)
1. Una estrategia VALIDATED con la historia larga y costos reales (resultados de TraderOS pendientes).
2. Reglas oficiales verificadas de la firma (automatización permitida) en el perfil.
3. Adaptador de broker probado en simulación de NinjaTrader, con stop gestionado dentro de NinjaTrader.
4. Fuente de order flow real y calendario económico cargado.
5. 30 sesiones de forward test en PAPER sin incidentes.
