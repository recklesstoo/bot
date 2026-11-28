#!/usr/bin/env bash
# Velas de 1 hora (24 meses por símbolo). Reanuda desde la caché si se corta.
cd "$(dirname "$0")"
for sym in XAUUSD USATECHIDXUSD; do
  for i in $(seq 1 30); do
    if python3 download_hourly.py "$sym" 2024-01 2025-11; then break; fi
    echo "reintento $i de $sym; esperando 60 s"; sleep 60
  done
done
echo "DESCARGA HORARIA TERMINADA"
