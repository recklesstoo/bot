"""Puntuación 0-100 con los pesos del prompt. Un componente no disponible vale None, no 0 ni un valor inventado."""
from __future__ import annotations

from dataclasses import dataclass

WEIGHTS = {"structure": 20, "order_flow": 25, "liquidity": 15, "mtf_context": 15,
           "volatility": 10, "risk_reward": 10, "session_macro": 5}
THRESHOLD = 80.0          # experimental (a calibrar con validación fuera de muestra)
MIN_AVAILABLE_WEIGHT = 60  # no se confía en una nota construida con menos del 60% de la información


@dataclass(frozen=True)
class Score:
    raw: float               # puntos obtenidos
    available_weight: int    # puntos posibles con la información que hay
    normalized: float        # 0-100 sobre lo disponible
    missing: tuple[str, ...]
    passes: bool

    @property
    def reason(self) -> str:
        if self.available_weight < MIN_AVAILABLE_WEIGHT:
            return f"información insuficiente ({self.available_weight}/100 puntos disponibles; faltan {', '.join(self.missing)})"
        return "" if self.passes else f"nota {self.normalized:.0f} < umbral {THRESHOLD:.0f}"


def score(components: dict[str, float | None], threshold: float = THRESHOLD) -> Score:
    """components[k] en [0, 1] o None si no se pudo medir. La nota NO es una probabilidad de éxito."""
    raw, avail, missing = 0.0, 0, []
    for k, w in WEIGHTS.items():
        v = components.get(k)
        if v is None:
            missing.append(k)
            continue
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"{k} fuera de [0,1]: {v}")
        raw += w * v
        avail += w
    norm = 100.0 * raw / avail if avail else 0.0
    return Score(raw, avail, norm, tuple(missing), avail >= MIN_AVAILABLE_WEIGHT and norm >= threshold)
