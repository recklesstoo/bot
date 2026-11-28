# Estrategias para TraderOS (especificación exacta)

Cada bloque está escrito para pegarlo tal cual en el chat de TraderOS ("crea esta estrategia: …").
La lógica es la misma de `lab.py`. Todas las horas son **America/New_York (ET)**.

## Configuración para Apex 50K EOD (reemplaza la regla anterior de $200 y 1 operación al día)

Objetivo del plan: **$3.000 en la evaluación y luego $3.000 en la cuenta fondeada**. Datos dados por el dueño: drawdown
$2.000, evaluación de 1 mes (~21 sesiones), precio $189, 1 o 2 operaciones al día permitidas. Reglas sin verificar contra Apex.

- **Riesgo por operación $400, hasta 2 operaciones al día** (de variantes distintas y sin solaparse en el tiempo).
  `contratos = floor(400 / (R_puntos × valor_punto))`, tope 10 contratos; si da 0, no se opera (MNQ: stop ≤ 200 pts; MGC: ≤ 40 pts).
  `scale` exige al menos 2 contratos.
- **Salidas a probar sobre cada estrategia:** `fixed2R`, **`fixed3R`** (objetivo 3R), `scale` y `trail`.
  El listón (simulación sintética): con 2 op/día y objetivo 3R bastan ~40% de aciertos para aprobar con ~75%.
- **Drawdown EOD de Apex:** el umbral sube solo con los cierres diarios y se vigila durante la sesión.
  Hace falta registrar de cada operación el **peor y el mejor punto (MAE y MFE) en dólares**.
- **Qué pedir a TraderOS por estrategia:** exportar las operaciones con `day, entry_time, exit_time, pnl_usd, mae_usd, mfe_usd`
  (con el tamaño de $400). El plan de `setups` de TraderOS toma una sola operación por día; para 2 al día, exportar cada
  estrategia por separado y combinarlas con nuestro simulador (`run_fund_sim.py csv`).

### Preselección con Yahoo (60 días, ~50 sesiones; son HIPÓTESIS, no resultados)

Ninguna combinación supera la corrección por ~52 pruebas (|t| ≥ 3.3). Se eligieron por ser positivas en las dos mitades de la muestra.
El selector que solo usa el pasado obtuvo R medio +0.16 (MNQ) y +0.01 (MGC): lo que parece mejor en la muestra completa no se sostiene.

| Prioridad | Instrumento | Estrategia | Salidas | Muestra (Yahoo) |
|---|---|---|---|---|
| 1 | MGC | B2 `VWAP_band` | fixed2R, fixed3R, scale, trail | n=43, +0.45R, t=2.1, ambas mitades > 0 |
| 2 | MGC | A1 `ORB15_break` | scale, trail | n=33-41, +0.31R, t=1.6 |
| 3 | MNQ | A3 `ORB15_retest` | trail, fixed3R | n=31, +0.84R (trail), t=1.2 |
| 4 | MGC | E `LIQ_edge` (liquidez, retroceso al borde) | objetivo 2 × retroceso | n=18, +0.60R, t=1.2 |

**Descartar por ahora en MNQ:** `VWAP_touch`, `VWAP_dry` y `SWEEP_*` (R medio negativo, algunos con |t| ≥ 3.3 en contra).
En MGC casi todas las variantes salieron positivas en este tramo: puede ser el régimen alcista del oro y no ventaja propia,
así que lo decisivo es la historia larga (2016 en adelante) y el walk-forward en TraderOS.

## Parámetros comunes (pegar con cada estrategia)

- **Instrumento y barras:** MNQ o MGC, barras de **5 minutos**. Una estrategia por instrumento.
- **Ventana de la sesión:** MNQ 09:30–16:00 ET. MGC 08:20–13:30 ET. Solo operar dentro de la ventana.
- **Una operación por sesión como máximo**, en la primera señal. Sin reentradas.
- **Señal:** se evalúa al **cierre** de la barra. La entrada es a **mercado en la apertura de la barra siguiente**.
- **Costos:** 1 tick de slippage por lado y comisión de $0.50 por contrato y lado. MNQ: 1 tick = 0.25 pt ($0.50). MGC: 1 tick = 0.10 pt ($1.00).
- **Cierre forzado:** posición abierta se cierra al cierre de la última barra de la sesión.
- **Si stop y objetivo caen en la misma barra, cuenta el stop.**
- **Operaciones largas y cortas** (simétricas), salvo que se indique lo contrario.
- **Se descarta la operación** si el stop queda a menos de 2 ticks de la entrada.
- **Ventana de backtest:** MNQ 2019-05-05 a hoy. MGC 2016-01-03 a hoy. Validación walk-forward con 70% de entrenamiento y 4 folds, y reportar Deflated Sharpe.
- **(Sustituida por la configuración Apex de arriba: $400 y hasta 2 op/día.)** Regla anterior: máximo 1 operación por día y $200 por operación, en micros.
  - `contratos = floor(200 / (R_puntos × valor_punto))`, valor del punto MNQ $2 y MGC $10, **tope de 10 contratos**.
  - Si da **0 contratos** (1 contrato ya arriesga más de $200), **la operación se descarta**: MNQ con R > 100 pts, MGC con R > 20 pts.
  - La salida **`scale` exige al menos 2 contratos** (cierra el 50% a +1R). Con 1 contrato se descarta; las otras salidas sí valen con 1.
  - Pérdida máxima diaria = una sola operación ≈ $200 (más el slippage de un gap contra el stop).
  - Si se combinan varias estrategias, que **tome solo la primera que dispare cada día** (`backtest_run` con `setups`, de 2 a 4 estrategias en orden de prioridad).
- **Backtest:** reportar P&L en dólares con este dimensionamiento y también cuántas señales se descartaron por el tope.

## Definiciones de indicadores

- **ATR(14):** media simple de 14 barras del rango verdadero (max de high−low, |high−cierre previo|, |low−cierre previo|).
- **VWAP de sesión:** acumulado de (high+low+close)/3 × volumen dividido entre el volumen acumulado, reiniciado cada sesión.
- **Volumen relativo (rvol) de una barra:** su volumen dividido entre la media del volumen de la **misma hora del día** en los 20 días anteriores (mínimo 5 días).
- **PDH / PDL:** máximo y mínimo de la sesión regular del día anterior.
- **Rango overnight (ONH / ONL):** máximo y mínimo de todas las barras entre el cierre de la sesión anterior y la apertura de hoy.
- **Rango de apertura (OR):** máximo y mínimo de las primeras N minutos de la sesión.

## Modelos de salida (se prueban los tres sobre cada estrategia)

Sea **R = |entrada − stop|** en puntos.

1. **fixed2R / fixed3R:** stop inicial, objetivo en entrada ± 2R (o ± 3R).
2. **scale:** al llegar a +1R cierra el **50%**, mueve el stop del resto a la entrada (breakeven) y lo deja correr con trailing de **2 ATR** desde el máximo favorable.
3. **trail:** stop inicial. Cuando el precio llega a +1R, activa un trailing de **2 ATR** desde el máximo favorable. Sin objetivo fijo.

El ATR del trailing es el de la barra anterior.

---

## Familia A: ruptura del rango de apertura (ORB)

Las señales solo se aceptan hasta **120 minutos** después de la apertura.

**A1 `ORB15_break`:** OR = primeras 15 min (3 barras). Largo si una barra **cierra por encima del máximo del OR**; corto si **cierra por debajo del mínimo**. Stop largo = mínimo del OR. Stop corto = máximo del OR.

**A2 `ORB30_break_rvol`:** OR = primeras 30 min (6 barras). Igual que A1, pero la barra de ruptura debe tener **rvol ≥ 1.3**.

**A3 `ORB15_retest`:** OR = primeras 15 min. Paso 1: una barra cierra fuera del OR (queda "pendiente" ese lado). Paso 2: si una barra posterior cierra de vuelta dentro del OR, se cancela. Paso 3: si una barra posterior **toca el nivel roto** (largo: low ≤ máximo del OR; corto: high ≥ mínimo del OR) y **cierra fuera del OR**, hay señal. Stop largo = low de la barra de retesteo − 1 tick. Stop corto = high de la barra de retesteo + 1 tick.

## Familia B: pullback al VWAP en tendencia

Se evalúa desde la barra 12 de la sesión (60 min después de la apertura) y hasta 60 minutos antes del cierre.

**Tendencia alcista:** VWAP actual > VWAP de hace 6 barras **y** al menos el 70% de los 6 cierres previos están por encima de su VWAP. Tendencia bajista: lo inverso.

**B1 `VWAP_touch`:** en tendencia alcista, señal larga si la barra tiene **low ≤ VWAP**, **cierra por encima del VWAP** y **cierra por encima de su apertura**. Stop = mín(low de la barra, VWAP) − 0.5 ATR. Corto: simétrico, stop = máx(high de la barra, VWAP) + 0.5 ATR.

**B2 `VWAP_band`:** igual que B1, pero el toque se amplía: largo si **low ≤ VWAP + 0.5 ATR**. Corto: high ≥ VWAP − 0.5 ATR.

**B3 `VWAP_dry`:** igual que B1, y además el volumen de la barra debe ser **menor que la media del volumen de las 10 barras anteriores** (retroceso con volumen seco).

## Familia C: barrido de liquidez sobre PDH/PDL

Se evalúa desde la apertura y hasta 60 minutos antes del cierre. **Contra-tendencia:** corto tras barrer el máximo, largo tras barrer el mínimo.

**C1 `SWEEP_any`:** corto si una barra tiene **high > PDH** y **cierra por debajo de PDH**. Stop = high de la barra + 1 tick. Largo si **low < PDL** y **cierra por encima de PDL**. Stop = low de la barra − 1 tick.

**C2 `SWEEP_deep`:** igual que C1, y la penetración debe ser **≥ 0.1 ATR** (high − PDH, o PDL − low).

**C3 `SWEEP_deep_rvol`:** igual que C2, y la barra de barrido debe tener **rvol ≥ 1.2**.

## Familia D: ruptura del rango overnight

Solo se evalúa en los **primeros 60 minutos** de la sesión. Stop de ambos lados = punto medio del rango overnight, (ONH + ONL) / 2.

**D1 `ON_break`:** largo si una barra **cierra por encima de ONH**; corto si **cierra por debajo de ONL**.

**D2 `ON_compressed`:** igual que D1, pero solo en días en que **(ONH − ONL) ≤ 0.8 × la mediana del rango overnight de los 20 días anteriores** (mínimo 5 días).

**D3 `ON_retest`:** misma mecánica de retesteo que A3, pero con ONH/ONL como niveles. Stop largo = low de la barra de retesteo − 1 tick. Stop corto = high de la barra de retesteo + 1 tick.

---

## Familia E: tendencia por liquidez (acumulación, ruptura sin entrada, retroceso y objetivo 2 × retroceso)

**Rango = acumulación premarket.** Ventana de los **90 minutos previos a la apertura de la sesión** (MNQ 08:00–09:30 ET, MGC 06:50–08:20 ET). Alto = máximo de la ventana, bajo = mínimo. **Solo es una acumulación válida si su ancho ≤ 0.8 × la mediana del ancho de esa misma ventana en los 20 días anteriores** (mínimo 5 días). Si no está comprimida, ese día no se opera.

**Salida propia (no usa los 3 modelos):** stop = mínimo del retroceso − 1 tick (máximo + 1 tick en cortos) y objetivo = cierre de la barra de señal + **2 × tamaño del retroceso**. Sin trailing ni escalado. Cierre forzado al final de la sesión.

1. **Sesgo de la acumulación:** largo si al menos el **60%** de los cierres de la ventana están por encima de su punto medio, corto si como mucho el **40%**. En otro caso, ese día no se opera.
2. **Ruptura (no se entra):** la primera barra de la sesión regular, dentro de los **90 min** siguientes a la apertura, que **cierra fuera de la acumulación a favor del sesgo**. Si antes cierra fuera del lado contrario, ese día no se opera.
3. **Impulso y retroceso:** tras la ruptura se sigue el extremo del impulso (máximo para largos, mínimo para cortos). Cada vez que hace un nuevo extremo, el retroceso se reinicia. **R_ret** = extremo del impulso − mínimo del retroceso (máximo, en cortos).
4. **Retroceso mínimo:** R_ret ≥ máx(2 ticks, 0.3 ATR).
5. **Gatillo:** una barra que **toca el nivel**, **cierra del lado de la tendencia del nivel** y **cierra en el sentido de la tendencia respecto a su apertura**. Hasta 60 min antes del cierre.

**E1 `LIQ_pre_edge`:** nivel = **borde roto de la acumulación** (alto en largos, bajo en cortos). Es el retesteo del nivel de liquidez que se tomó.

**E2 `LIQ_pre_half`:** nivel = **50% del impulso**, donde el impulso va del borde roto al extremo.

**E3 `LIQ_pre_vwap`:** nivel = **VWAP de sesión** de la barra de señal.

**Referencia (misma lógica, rango distinto):** `LIQ_edge`, `LIQ_half` y `LIQ_vwap` usan como rango los **primeros 30 minutos de la sesión** en vez de la acumulación premarket (sin filtro de compresión). Sirven para comparar si la acumulación premarket aporta algo.

**Aviso de muestra:** en 60 días de Yahoo, la acumulación premarket generó solo 1 o 2 señales por variante. Se necesita la historia larga de TraderOS, y aun así puede quedar por debajo de 200 operaciones. Si pasa, no se concluye nada y se estudia si aflojar la compresión (por ejemplo ≤ 1.0 × la mediana), contando eso como una prueba más.

## Familia F: acumulación por perfil de volumen, ruptura con intención y absorción

Es la versión de la familia E con la **acumulación definida por sus propiedades y sin duración fija**. Misma salida propia que E: stop bajo el mínimo del retroceso (sobre el máximo en cortos) − 1 tick, objetivo = cierre de la señal + **2 × retroceso**, sin trailing, cierre forzado al final de la sesión. Mismo retroceso mínimo (R_ret ≥ máx(2 ticks, 0.3 ATR)) y mismo gatillo de E.

**Detección de la acumulación** (se evalúa en cada barra de los primeros 24 barras = 120 min de la sesión, solo con barras ya cerradas, incluyendo las del premarket y de la sesión anterior):

1. **Ventana:** la más larga hacia atrás, hasta 300 barras, cuya altura (máximo − mínimo) sea ≤ **0.35 × la mediana del rango de la sesión regular de los 20 días anteriores**. Debe tener al menos **18 barras** (90 min); no hay máximo de tiempo dentro de las 300.
2. **Muchos toques a los extremos:** episodios de toque (barras consecutivas cuentan como uno) en la franja del **15% superior** y del **15% inferior** de la zona: al menos **2 por lado** y **6 en total**.
3. **Volumen bajo:** rvol medio de la zona ≤ **0.9**.
4. **Nodo de alto volumen:** perfil de volumen de la zona con 20 niveles de precio, usando (high + low + close)/3 de cada barra. El nivel con más volumen (POC) debe ser ≥ **1.5 × el volumen medio por nivel**.
5. **Absorción** (esfuerzo sin resultado): barras en un extremo con **rvol ≥ 1.2** que **rechazan**: en el extremo inferior, cierre en el 40% superior de su rango (venta absorbida, alcista); en el superior, cierre en el 40% inferior (compra absorbida, bajista).

**Ruptura aceptada:** dos barras consecutivas que **cierran fuera de la zona del mismo lado**.

**Intención de la barra que rompe (la primera de las dos):** rango ≥ **1.2 ATR**, cuerpo ≥ **60%** de su rango, cierre en el **30% extremo** de su rango en el sentido de la ruptura y **rvol ≥ 1.3**. Es lo contrario de la acumulación: volumen y desplazamiento.

**F1 `LIQ_bal_edge`:** sesgo = ≥ 60% de los cierres de la zona en su mitad superior (largos) o ≤ 40% (cortos). Una ruptura aceptada contra el sesgo anula el día. Nivel = **borde roto**. Sin intención ni absorción (base).
**F2 `LIQ_int_edge`:** como F1 pero la barra que rompe debe tener **intención**. Si no la tiene, se sigue esperando otra ruptura.
**F3 `LIQ_abs_edge`:** intención **y absorción**: el sesgo lo da la absorción (venta absorbida abajo para largos, compra absorbida arriba para cortos), con al menos 1 barra de absorción a favor y más que en contra.
**Extras:** `LIQ_bal_half` (nivel = 50% del impulso) y `LIQ_bal_vwap` (nivel = VWAP), con las reglas de F1.

**Aviso de muestra y de método:**
- En 60 días de Yahoo estas variantes dieron **0 operaciones**. En la ventana previa a la apertura, la zona pasa todos los filtros en solo 1 de 45 días (MNQ) y 4 de 45 (MGC). El filtro que más descarta es el de toques a los extremos, luego el de volumen bajo.
- Cada filtro es una condición más, así que con 10 años puede quedar por debajo de 200 operaciones. En ese caso **no se afloja un umbral para que salgan señales**; se mide el **efecto de cada filtro sobre eventos** (ruptura aceptada con y sin intención, con y sin absorción) comparando continuación y retroceso posterior, que tiene mucho más poder estadístico que contar operaciones.
- Absorción aquí es una **aproximación con volumen y precio**. Con datos de order flow (delta, trades y order book, que TraderOS tiene) se puede medir mejor.

## Qué pedir a TraderOS

1. Backtest de cada variante × cada salida (familias A-D: 12 × 3 = 36; familia E: 6 y familia F: 5 con su salida propia; 53 en total por instrumento) en toda la ventana, con los costos indicados.
2. Para cada resultado: número de operaciones, R medio, % de aciertos, drawdown máximo, resultado walk-forward y Deflated Sharpe, **contando 53 pruebas por instrumento**.
3. Descomposición por régimen, por sesión y por MFE/MAE (para validar dónde conviene el objetivo).
4. Descartar toda combinación con **menos de 200 operaciones** o que no mantenga el signo en la segunda mitad.

## Efecto del tope de $200 (prueba de 60 días con Yahoo, no es edge)

- MNQ: el tope descartó el 57% de las señales (957 → 408). Las más afectadas son las de ruptura con stop al otro lado del rango (ORB y overnight).
- MGC: descartó el 27% (930 → 675).
- Con stops muy chicos el tamaño sube mucho (hasta ~7 contratos de media en una variante de MGC). Por eso el tope de 10 contratos y el cuidado con el slippage.

## Pendiente de definir por el dueño del bot

- **Comisiones reales** del broker (NinjaTrader), en lugar de los $0.50 por lado supuestos.
- **Si se acepta el tope de contratos** (10) o se prefiere otro.

## Solapamiento con estrategias que ya existen en TraderOS

Antes de crear, conviene comparar con las que ya tienes guardadas:
`NQ-02 ORB 5m objetivo 3R`, `NQ-03 VWAP Trend`, `NQ 18:00 ET range breakout`, `MGC sweep reclaim A (sin filtro)`, `MNQ liquidity sweep with trend score`, `NY open VWAP reversal MNQ`, `NY open VWAP momentum continuation`, `MNQ small gap fade`, `MGC Bogota 7pm running-range breakout`.
Las familias A, B, C y D de arriba se parecen a varias de ellas. Si ya tienen resultados, no hace falta rehacerlas.
