"""Velas de 1 hora de Dukascopy, un archivo por mes (con caché). Uso: python download_hourly.py SIMBOLO AAAA-MM AAAA-MM"""
import sys

import dukascopy as dk

sym = sys.argv[1]
a = tuple(int(x) for x in sys.argv[2].split("-"))
b = tuple(int(x) for x in sys.argv[3].split("-"))
df = dk.fetch_hourly(sym, a, b, log=lambda m: print(m, flush=True))
print(f"{sym}: {len(df)} velas de 1h, {df.index[0]} -> {df.index[-1]}" if len(df) else f"{sym}: sin datos", flush=True)
