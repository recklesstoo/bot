# Estrategia NinjaTrader 8: OrbLondonVwap

Archivo: `OrbLondonVwap.cs` (NinjaScript C#). **Escrita pero no compilada ni probada**: puede necesitar retoques.

## Instalar
1. Copiar `OrbLondonVwap.cs` a `Documentos\NinjaTrader 8\bin\Custom\Strategies\`.
2. En NinjaTrader: Nueva > NinjaScript Editor > abrir el archivo > compilar (F5). Corregir errores si salen.
3. Gráfico de **5 minutos** con sesión de **24 horas** (plantilla ETH). Sin las barras de 03:00 a 07:00 ET el filtro bloquea el día.
4. Propiedad `ChartTimeZoneId`: zona en que se muestran las barras (vacío = zona del PC; Panamá = `SA Pacific Standard Time`).

## Primera prueba (obligatoria antes de confiar)
En Strategy Analyzer, MNQ, 2019-05 a 2026-11, 5 min, 1 tick de deslizamiento y $0.50 por contrato y lado,
`RiskUsd=400`, `TargetR=2`, `MaxContracts=10`, filtro `VwapAlignedWithLondon`. Debe parecerse a la investigación:
unas 520 operaciones, R medio ~ +0.13, positivas en las dos mitades. Si el número de operaciones o el signo no se
parecen, hay un error de implementación (horas, zona horaria, barras de Londres) y no se avanza.
Después `Filter=None` debe parecerse a LONG 2R + SHORT 2R de `RESEARCH_LOG.md` (~1.077 y ~1.036 operaciones por lado).

## Qué NO está verificado
- Compilación, nombres de la API de NinjaTrader y el comportamiento de las órdenes no gestionadas (unmanaged).
- Protección si NinjaTrader se cierra con una posición abierta.
- El filtro VWAP/Londres es una hipótesis (t~1.2, no significativa). Ver `RESEARCH_LOG.md`.
- Con `RiskUsd=100` casi no hay operaciones (stop mediano ~82 pts en MNQ).

---
# Estrategia NinjaTrader 8: RbiNySweepReclaim

Archivo: `RbiNySweepReclaim.cs`. **Escrita pero no compilada ni probada.** Misma instalación que arriba, pero solo hace falta
gráfico de **5 minutos** con sesión RTH (no usa Londres). Es el proxy NY_RBI_SWEEP_RECLAIM (variante primaria), NO una regla verificada de AlphaClub.

Reglas: balance 09:30-09:45 ET congelado; barrido de >=1 tick más allá de un borde con cierre de vuelta dentro, en barras que cierran 09:50-10:15;
una señal por día; entrada a mercado en la barra siguiente; stop 1 tick más allá del extremo barrido; objetivo `TargetR` (1R por defecto);
cierre forzado 15:55 ET; `RiskUsd=100`, `DailyLossLimitUsd=300`, 1 operación al día. Solo simulación.

Primera prueba (obligatoria): Strategy Analyzer, MNQ, mismos días que `research/alpha_proxies.py::run_rbi_ny`. El número de señales por día
y su lado deben coincidir (el script dio ~0.75 señales/sesión en 60 sesiones de NQ=F). Si no, hay un error de horas o de zona horaria.
Salida por línea `RBITRADE,...` en la ventana de salida de NinjaScript.
