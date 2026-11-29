# Prompts para el chat de TraderOS (pegar tal cual, uno por conversación)

Orden: P1 a P4 crean y miden cada estrategia. P5 valida. P6 simula la evaluación de Apex.
Después de cada backtest, pídele a TraderOS que exporte las operaciones (CSV) y tráelas: con
`python run_fund_sim.py csv trades.csv` se calcula la probabilidad de aprobar con los números reales.

## Bloque común (ya incluido en cada prompt)

- Barras de 5 minutos. Hora de Nueva York (ET). Señal al CIERRE de la barra; entrada a mercado en la apertura de la barra siguiente.
- Costos: 1 tick de deslizamiento por lado y $0.50 de comisión por contrato y por lado.
- Tamaño: riesgo de $400 por operación. contratos = floor(400 / (distancia del stop en puntos × valor del punto)), máximo 10.
  Valor del punto: MNQ $2, MGC $10. Si da 0 contratos, se omite la operación.
- Máximo una operación por día por estrategia. Cierre forzado al final de la sesión.
- Si el stop y el objetivo caen en la misma barra, cuenta el stop.
- Probar cuatro salidas por separado (sin optimizar ningún parámetro):
  1. Objetivo fijo 2R. 2. Objetivo fijo 3R. 3. Escalar: cerrar 50% a 1R, mover el resto a breakeven y trailing de 2 ATR (requiere al menos 2 contratos).
  4. Trailing de 2 ATR desde +1R, sin objetivo. R = distancia entre la entrada y el stop. ATR de 14 barras.
- Historia completa disponible (MGC desde 2016, MNQ desde 2019). No ajustar ni optimizar parámetros: usar exactamente estos valores.

---

## P1. MGC: pullback al VWAP en tendencia

```
Crea una estrategia para MGC en barras de 5 minutos, sesión 08:20 a 13:30 ET, y haz un backtest con toda la historia disponible.

Definiciones: VWAP de sesión con precio típico (máximo + mínimo + cierre)/3 ponderado por volumen, reiniciado cada sesión. ATR de 14 barras.
Ventana de señales: desde la barra 12 de la sesión (60 minutos después de la apertura) hasta 60 minutos antes del cierre.
Tendencia alcista: el VWAP actual es mayor que el VWAP de hace 6 barras Y al menos el 70% de los 6 cierres anteriores están por encima de su VWAP.
Tendencia bajista: la inversa.
Señal larga (solo en tendencia alcista): una barra con mínimo <= VWAP + 0.5*ATR, que cierra por encima del VWAP y por encima de su apertura.
Stop largo = mínimo entre (mínimo de la barra, VWAP) menos 0.5*ATR. Señal corta y stop corto: simétricos (stop = máximo entre máximo de la barra y VWAP, más 0.5*ATR).
Solo la primera señal de cada día.

Riesgo $400 por operación: contratos = floor(400 / (stop en puntos x $10)), máximo 10, omitir si da 0. Costos: 1 tick de deslizamiento por lado y $0.50 de comisión por contrato y lado.
Entrada en la apertura de la barra siguiente a la señal. Cierre forzado al final de la sesión. Si stop y objetivo caen en la misma barra, cuenta el stop.
Prueba por separado cuatro salidas: (1) objetivo fijo 2R, (2) objetivo fijo 3R, (3) cerrar 50% a 1R, resto a breakeven con trailing de 2 ATR (solo con 2 o más contratos), (4) trailing de 2 ATR desde +1R sin objetivo.
No optimices ningún parámetro.

Para cada salida dame: número de operaciones, % de aciertos, R medio, factor de beneficio, drawdown máximo, resultado por año, y el walk-forward con 70% de entrenamiento y 4 tramos.
Exporta las operaciones en CSV con: fecha, hora de entrada, hora de salida, sentido, contratos, pnl en dólares, peor punto (MAE) y mejor punto (MFE) en dólares.
```

## P2. MGC: ruptura del rango de apertura de 15 minutos

```
Crea una estrategia para MGC en barras de 5 minutos, sesión 08:20 a 13:30 ET, y haz un backtest con toda la historia disponible.

Rango de apertura = máximo y mínimo de las primeras 3 barras de 5 minutos de la sesión (15 minutos).
Solo se aceptan señales en los primeros 120 minutos de la sesión, después del rango.
Señal larga: una barra cierra por encima del máximo del rango. Stop = mínimo del rango.
Señal corta: una barra cierra por debajo del mínimo del rango. Stop = máximo del rango.
Solo la primera señal de cada día.

Riesgo $400 por operación: contratos = floor(400 / (stop en puntos x $10)), máximo 10, omitir si da 0. Costos: 1 tick de deslizamiento por lado y $0.50 de comisión por contrato y lado.
Entrada en la apertura de la barra siguiente. Cierre forzado al final de la sesión. Si stop y objetivo caen en la misma barra, cuenta el stop.
Prueba por separado cuatro salidas: (1) objetivo fijo 2R, (2) objetivo fijo 3R, (3) cerrar 50% a 1R, resto a breakeven con trailing de 2 ATR (solo con 2 o más contratos), (4) trailing de 2 ATR desde +1R sin objetivo.
No optimices ningún parámetro.

Dame por salida: operaciones, % de aciertos, R medio, factor de beneficio, drawdown máximo, resultado por año y walk-forward (70% entrenamiento, 4 tramos).
Exporta las operaciones en CSV con: fecha, hora de entrada, hora de salida, sentido, contratos, pnl en dólares, MAE y MFE en dólares.
```

## P3. MNQ: ruptura del rango de apertura con retesteo

```
Crea una estrategia para MNQ en barras de 5 minutos, sesión regular 09:30 a 16:00 ET, y haz un backtest con toda la historia disponible.

Rango de apertura = máximo y mínimo de los primeros 15 minutos (3 barras).
Solo se aceptan señales en los primeros 120 minutos de la sesión, después del rango.
Paso 1: una barra cierra fuera del rango (queda pendiente ese lado).
Paso 2: si una barra posterior cierra de nuevo dentro del rango, se cancela.
Paso 3: si una barra posterior toca el nivel roto (largo: su mínimo <= máximo del rango; corto: su máximo >= mínimo del rango) y cierra fuera del rango, hay señal.
Stop largo = mínimo de la barra de retesteo menos 1 tick. Stop corto = máximo de la barra de retesteo más 1 tick.
Solo la primera señal de cada día.

Riesgo $400 por operación: contratos = floor(400 / (stop en puntos x $2)), máximo 10, omitir si da 0. Costos: 1 tick de deslizamiento por lado y $0.50 de comisión por contrato y lado.
Entrada en la apertura de la barra siguiente. Cierre forzado al final de la sesión. Si stop y objetivo caen en la misma barra, cuenta el stop.
Prueba por separado cuatro salidas: (1) objetivo fijo 2R, (2) objetivo fijo 3R, (3) cerrar 50% a 1R, resto a breakeven con trailing de 2 ATR (solo con 2 o más contratos), (4) trailing de 2 ATR desde +1R sin objetivo.
No optimices ningún parámetro.

Dame por salida: operaciones, % de aciertos, R medio, factor de beneficio, drawdown máximo, resultado por año y walk-forward (70% entrenamiento, 4 tramos).
Exporta las operaciones en CSV con: fecha, hora de entrada, hora de salida, sentido, contratos, pnl en dólares, MAE y MFE en dólares.
```

## P4. MGC y MNQ: liquidez, retroceso al borde del rango y objetivo de 2 veces el retroceso

```
Crea una estrategia en barras de 5 minutos y pruébala por separado en MGC (sesión 08:20 a 13:30 ET) y en MNQ (sesión 09:30 a 16:00 ET), con toda la historia disponible.

Rango = máximo y mínimo de los primeros 30 minutos de la sesión (6 barras).
Sesgo: largo si al menos el 60% de los cierres del rango están por encima de su punto medio; corto si como máximo el 40%. Si no, ese día no se opera.
Ruptura (NO se entra aquí): la primera barra, en los 90 minutos siguientes al rango, que cierra fuera del rango a favor del sesgo. Si antes cierra fuera del lado contrario, ese día no se opera.
Impulso: tras la ruptura se sigue el extremo (máximo en largos, mínimo en cortos). Cada nuevo extremo reinicia el retroceso.
Retroceso = extremo del impulso menos el mínimo del retroceso (máximo en cortos). Debe ser al menos max(2 ticks, 0.3*ATR de 14 barras).
Señal: una barra que toca el borde roto del rango (largo: su mínimo <= máximo del rango), cierra por encima de ese borde y cierra por encima de su apertura (en cortos, al revés). Hasta 60 minutos antes del cierre.
Stop = mínimo del retroceso menos 1 tick (máximo más 1 tick en cortos).
Objetivo = cierre de la barra de señal + 2 x el tamaño del retroceso (en cortos, resta). Sin trailing ni escalado.
Solo la primera señal de cada día.

Riesgo $400 por operación: contratos = floor(400 / (stop en puntos x valor del punto)), máximo 10, omitir si da 0 (valor del punto: MNQ $2, MGC $10).
Costos: 1 tick de deslizamiento por lado y $0.50 de comisión por contrato y lado. Entrada en la apertura de la barra siguiente. Cierre forzado al final de la sesión. Si stop y objetivo caen en la misma barra, cuenta el stop.
No optimices ningún parámetro.

Dame por instrumento: operaciones, % de aciertos, R medio, factor de beneficio, drawdown máximo, resultado por año y walk-forward (70% entrenamiento, 4 tramos).
Exporta las operaciones en CSV con: fecha, hora de entrada, hora de salida, sentido, contratos, pnl en dólares, MAE y MFE en dólares.
```

## P5. Validación (después de P1 a P4)

```
Con los backtests que acabas de correr, valida de forma conservadora:
1. Walk-forward fuera de muestra por tramos, y qué parte del beneficio viene de cada año.
2. Deflated Sharpe contando TODAS las variantes y salidas que probaste en esta conversación como número de pruebas.
3. Estabilidad de parámetros alrededor de los valores usados (sin cambiarlos): qué pasa con +/-20% en el umbral de 0.5 ATR y en la ventana de señales.
4. Descomposición por régimen y por sesión.
5. Cuántas operaciones hay por año. Si una combinación tiene menos de 200 operaciones en total, dilo claramente.
Dime con honestidad qué combinaciones sobreviven y cuáles no. No ajustes nada para que salgan mejor.
```

## P6. Simulación de la evaluación de Apex (después de P5, con las operaciones que sobrevivan)

```
Simula una evaluación de fondeo con las operaciones de la estrategia que sobrevivió a la validación:
- Cuenta de $50.000, objetivo de beneficio +$3.000, drawdown máximo de $2.000 con trailing de fin de día (el umbral sube solo con los cierres diarios, se vigila durante la sesión y deja de subir al llegar al saldo inicial).
- Plazo de 21 sesiones. Riesgo de $400 por operación y hasta 2 operaciones al día.
- Mínimo 10.000 simulaciones Monte Carlo conservando la dependencia temporal (bloques).
Dame: probabilidad de aprobar, de perder la cuenta y de que venza el plazo; días promedio y mediana para aprobar; probabilidad de aprobar en 5, 10, 15 y 20 sesiones.
Después repite para la fase fondeada: +$3.000 con el mismo drawdown y sin límite de tiempo.
Indica cuánta incertidumbre viene de tener pocas operaciones históricas.
```
