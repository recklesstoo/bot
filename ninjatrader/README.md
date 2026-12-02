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
