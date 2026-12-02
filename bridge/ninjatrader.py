"""Generador de archivos OIF para NinjaTrader 8 (carpeta 'incoming'). NO VERIFICADO contra una instalación real.

Limitación importante: una orden de stop enviada ANTES de que la de entrada se ejecute puede abrir una posición
contraria. Por eso `protective_orders` debe enviarse solo después de confirmar el fill, y la protección que sobrevive
a una caída del bot debe vivir en NinjaTrader (estrategia NinjaScript con stop gestionado), no en este proceso.
"""
from __future__ import annotations

from pathlib import Path

VERIFIED = False


def _line(action: str, account: str, instrument: str, side: str, qty: int, otype: str,
          limit: float | str = "", stop: float | str = "", tif: str = "DAY", oco: str = "", oid: str = "") -> str:
    return f"{action};{account};{instrument};{side};{qty};{otype};{limit};{stop};{tif};{oco};{oid};;"


def entry_order(account: str, instrument: str, side: str, qty: int, oid: str) -> str:
    return _line("PLACE", account, instrument, "BUY" if side == "long" else "SELL", qty, "MARKET", oid=oid)


def protective_orders(account: str, instrument: str, side: str, qty: int, stop: float,
                      target: float | None, oco: str) -> list[str]:
    """Stop (y objetivo) del lado de salida, enlazados por OCO. Enviar solo tras confirmar el fill de la entrada."""
    if stop is None:
        raise ValueError("stop obligatorio")
    exit_side = "SELL" if side == "long" else "BUY"
    out = [_line("PLACE", account, instrument, exit_side, qty, "STOPMARKET", stop=stop, tif="GTC", oco=oco, oid=f"{oco}-sl")]
    if target is not None:
        out.append(_line("PLACE", account, instrument, exit_side, qty, "LIMIT", limit=target, tif="GTC", oco=oco, oid=f"{oco}-tp"))
    return out


def flatten(account: str, instrument: str) -> str:
    return f"CLOSEPOSITION;{account};{instrument};;;;;;;;;;"


def write(folder: str | Path, name: str, lines: list[str]) -> Path:
    """Escribe un OIF. NinjaTrader solo lee archivos 'oif*.txt' en su carpeta incoming."""
    p = Path(folder) / f"oif{name}.txt"
    p.write_text("\n".join(lines) + "\n")
    return p
