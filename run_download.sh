#!/usr/bin/env bash
# Relanza la descarga hasta que termine: cada pasada reanuda desde la caché.
cd "$(dirname "$0")"
for sym in XAUUSD USATECHIDXUSD; do
  for i in $(seq 1 40); do
    if python3 download_dukascopy.py "$sym" 2024-01-01 2025-11-27; then break; fi
    echo "reintento $i de $sym; esperando 45 s"; sleep 45
  done
done
echo "DESCARGA TERMINADA"
