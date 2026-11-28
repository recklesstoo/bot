"""Descarga (con caché y límite de frecuencia) de velas de 1 minuto de Dukascopy.
Uso: python download_dukascopy.py XAUUSD|USATECHIDXUSD AAAA-MM-DD AAAA-MM-DD"""
import sys
from datetime import date

import dukascopy as dk

sym, a, b = sys.argv[1], date.fromisoformat(sys.argv[2]), date.fromisoformat(sys.argv[3])
df = dk.fetch_range(sym, a, b, log=lambda m: print(m, flush=True))
print(f"{sym}: {len(df)} velas de 1m, {df.index[0]} -> {df.index[-1]}" if len(df) else f"{sym}: sin datos", flush=True)
