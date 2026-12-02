# Sistema de fondeo (todo lo que se prueba fuera de NinjaTrader)

Paquete `fund/`. Nada aquí envía órdenes ni toca cuentas reales.

| Módulo | Qué hace |
|---|---|
| `rules.py` | Perfiles de firma (`FirmProfile`, `PhaseRules`). **`verified=False` por defecto: bloquea la ejecución.** También bloquea si la automatización o el copiador no están confirmados como permitidos. |
| `evalsim.py` | Simulador Monte Carlo de evaluaciones (bootstrap por bloques). P(aprobar/perder/sin resolver), días a aprobar, P(aprobar en 5/10/15/20), costos, y **incertidumbre por muestra finita** (`pass_prob_uncertainty`). |
| `risk.py` | Estado por cuenta, límites ($100 por operación, 3 operaciones al día, tope diario $300, parada tras 2 pérdidas seguidas, condiciones de seguridad que deben estar verificadas para operar), tamaño en contratos enteros, sin martingala, guardia de órdenes duplicadas, auditoría con hashes encadenados. |
| `modes.py` | Máquina de estados RESEARCH → SIMULATION → PAPER → EVALUATION → FUNDED → PAYOUT, más PROTECTION. Subir exige evidencia; los modos con dinero exigen autorización expresa, ≥30 sesiones de paper y perfil verificado. |
| `accounts.py` | Hasta 20 cuentas con estado independiente, kill switch global y por cuenta, fallos aislados, copiador solo si todos los perfiles lo permiten. |
| `dashboard.py` | Página HTML con cuentas, modo, reglas verificadas, colchón, riesgo diario y motivos de bloqueo. |

## Cómo usar

```
python -m pytest -q                       # 39 tests
python run_fund_sim.py control            # ancla: evaluación con ventaja cero (SINTÉTICO)
python run_fund_sim.py yahoo MGC          # operaciones del laboratorio (Yahoo 5m, ~60 días: muestra chica)
python run_fund_sim.py csv trades.csv --profile profiles/mi_firma.json   # trades reales de TraderOS
```

CSV de trades: columnas `day, pnl_usd, mae_usd, mfe_usd` (una operación por día; `mae` ≤ 0, `mfe` ≥ 0).

## Qué falta (no se puede hacer fuera de NinjaTrader o sin datos)

- **Reglas oficiales:** cargar y verificar el perfil de la firma elegida (`profiles/*.json`, `verified=true`).
- **Operaciones reales de largo plazo:** exportar de TraderOS los trades con historia larga (1 minuto) para el pool.
- **Ejecución:** puente con NinjaTrader 8, reconciliación en vivo, pruebas de desconexión, 30 sesiones de paper.
- **Order flow:** medir la absorción con delta real en vez de la aproximación con volumen.

## Supuestos del simulador

- Orden intradía: día ganador = primero la excursión adversa y luego la favorable; día perdedor = primero la favorable
  y luego la adversa (conservador para el trailing).
- La reducción de riesgo escala el resultado de forma continua; en la práctica son contratos enteros.
- El IC95 de `PhaseResult` cubre solo el ruido del Monte Carlo. Con pools pequeños usar `pass_prob_uncertainty`.
