"""Receptor HTTP mínimo. Solo escucha en 127.0.0.1; para recibir de TradingView hace falta un túnel que ponga el usuario."""
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

from fund.modes import Mode, ModeMachine
from fund.risk import AccountState, AuditLog
from fund.apex import apex_50k_eod

from .engine import Bridge
from .paper import PaperBroker


def make_handler(bridge: Bridge):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/alert":
                self.send_response(404); self.end_headers(); return
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > 10_000:
                self.send_response(413); self.end_headers(); return
            res = bridge.handle(self.rfile.read(n))
            self.send_response(200 if res.accepted else 422)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"accepted": res.accepted, "reasons": res.reasons,
                                         "contracts": res.contracts}).encode())

        def log_message(self, *a):  # sin ruido ni datos sensibles en consola
            pass
    return H


def main(port: int = 8765) -> None:
    secret = os.environ.get("BRIDGE_SECRET", "")
    if not secret:
        raise SystemExit("Define BRIDGE_SECRET en el entorno (no en el código) antes de arrancar.")
    machine = ModeMachine(mode=Mode.PAPER)   # PAPER explícito: aquí nunca se abre una cuenta real
    profile = apex_50k_eod()
    state = AccountState("PAPER-1", profile, profile.evaluation, profile.evaluation.start_balance)
    bridge = Bridge(machine, state, PaperBroker(), AuditLog("bridge_audit.jsonl"), secret)
    print(f"Puente PAPER en 127.0.0.1:{port} (POST /alert). No envía órdenes reales.")
    HTTPServer(("127.0.0.1", port), make_handler(bridge)).serve_forever()


if __name__ == "__main__":
    main()
