"""Apex Trader Funding 50K EOD: perfil PARA SIMULAR, SIN VERIFICAR.

Las fuentes consultadas (2026) se contradicen y la página oficial no devolvió el detalle de las reglas.
Por eso `verified=False`: el perfil bloquea la ejecución real. Puntos en conflicto:
  - Drawdown máximo EOD de 50K: $2.000 (fuentes 2026) vs $2.500 (fuentes antiguas).
  - Días mínimos: 1 (desde marzo 2026 según varias guías; el centro de ayuda dice "en cuanto se alcance el objetivo")
    vs 7 (guías antiguas).
  - Límite de tiempo: 30 días calendario (una guía 2026) vs sin límite (otra).
  - Automatización: prohibida / solo semiautomatizada / permitida en evaluaciones (según la fuente). Sin confirmar.
  - Copiadores y bots de terceros: las fuentes coinciden en que no se permiten.
Coinciden: objetivo de $3.000; umbral EOD que se actualiza una vez al día al cierre; sin regla de consistencia en la evaluación.
Dados por el dueño de la cuenta (no contrastados con Apex por este código): drawdown $2.000, objetivo $3.000 y
plazo de 1 mes (se modela como 21 sesiones; 30 días calendario son ~21-22 sesiones), precio de la evaluación $189,
y que se permiten 1 o 2 operaciones diarias.
Antes de operar hay que leer el centro de ayuda oficial de Apex y poner verified=True con la fecha.
"""
from .rules import DDType, FirmProfile, PhaseRules

SOURCES = [
    "https://apextraderfunding.com/help-center/eod-accounts/eod-evaluations/",
    "https://apextraderfunding.com/help-center/getting-started/prohibited-activities/",
]


def apex_50k_eod(dd: float = 2000.0, min_days: int = 1, max_days: int | None = 21,
                 funded_target: float = 3000.0, funded_consistency: float | None = 50.0) -> FirmProfile:
    ev = PhaseRules(start_balance=50_000, profit_target=3_000, max_drawdown=dd, dd_type=DDType.TRAILING_EOD_LIVE,
                    dd_locks_at_start=True, min_trading_days=min_days, max_days=max_days)
    # Fase fondeada: objetivo de $3.000 dado por el dueño. Drawdown igual al de la evaluación (SUPUESTO) y consistencia
    # del 50% (de una sola guía; sin verificar). Sin límite de tiempo.
    fu = PhaseRules(start_balance=50_000, profit_target=funded_target, max_drawdown=dd, dd_type=DDType.TRAILING_EOD_LIVE,
                    dd_locks_at_start=True, min_trading_days=1, max_days=None, consistency_pct=funded_consistency)
    return FirmProfile(
        firm="Apex Trader Funding", name=f"50K EOD (DD ${dd:,.0f}, mín {min_days} día(s), límite {max_days or 'ninguno'})",
        evaluation=ev, funded=fu, eval_fee=189.0, activation_fee=None, monthly_fee=None,
        automation_allowed=None, copier_allowed=False, news_restricted=None,
        verified=False, source_url="; ".join(SOURCES),
        notes="SIN VERIFICAR. Ver docstring de fund/apex.py: las fuentes se contradicen. eval_fee=$189 dado por el dueño "
              "(un intento de hasta 1 mes). Activación, cobros mensuales y fase fondeada no cargados.")
