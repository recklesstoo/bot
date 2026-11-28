"""Centro de control de fondeo: genera una página HTML estática desde el estado real del administrador."""
from __future__ import annotations

import html
from typing import Optional

from .accounts import AccountManager
from .risk import daily_cap
from .rules import execution_blockers


def _pct(x: Optional[float]) -> str:
    return "—" if x is None else f"{100 * x:.1f}%"


def render_dashboard(m: AccountManager, sims: Optional[dict[str, dict]] = None, title: str = "Centro de control de fondeo") -> str:
    rows = []
    for aid, s in m.accounts.items():
        mode = m.modes[aid].mode.value
        dec = m.trade_allowed(aid, live=True)
        profit = s.balance - s.rules.start_balance
        to_target = max(s.rules.profit_target - profit, 0.0)
        block = "; ".join(dec.reasons) or "ninguno"
        sim = (sims or {}).get(aid, {})
        rows.append(
            f"<tr><td>{html.escape(aid)}</td><td>{html.escape(s.profile.firm)}</td><td>{mode}</td>"
            f"<td>{'sí' if s.profile.verified else 'NO'}</td>"
            f"<td>${s.balance:,.0f}</td><td>${profit:,.0f}</td><td>${to_target:,.0f}</td>"
            f"<td>${s.buffer():,.0f}</td><td>${max(daily_cap(s) + s.day_pnl, 0):,.0f}</td>"
            f"<td>{_pct(sim.get('p_pass'))}</td><td class='{'bad' if not dec.ok else 'ok'}'>{html.escape(block)}</td></tr>")
    kill = (f"<p class='bad'>KILL SWITCH GLOBAL: {html.escape(m.global_kill_reason or '')}</p>" if m.global_kill else "")
    n_ver = sum(1 for s in m.accounts.values() if s.profile.verified)
    return f"""<!doctype html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root{{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--bad:#b00020;--ok:#0b7a3b}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111;--fg:#eee;--mut:#999;--line:#333;--bad:#ff6b6b;--ok:#5fd68a}}}}
body{{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:0;padding:16px}}
h1{{font-size:18px}} .mut{{color:var(--mut)}} .bad{{color:var(--bad)}} .ok{{color:var(--ok)}}
.wrap{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;min-width:900px}}
th,td{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;white-space:nowrap}}
</style><h1>{html.escape(title)}</h1>
<p class="mut">Cuentas: {len(m.accounts)} · con reglas verificadas: {n_ver} · Probabilidades: solo de simulaciones; no son promesas.</p>
{kill}
<div class="wrap"><table><tr><th>Cuenta</th><th>Firma</th><th>Modo</th><th>Reglas verificadas</th><th>Saldo</th><th>Beneficio</th>
<th>Falta p/ objetivo</th><th>Colchón DD</th><th>Riesgo diario disp.</th><th>P(aprobar) sim.</th><th>Motivos de bloqueo (modo real)</th></tr>
{''.join(rows) or '<tr><td colspan="11" class="mut">Sin cuentas</td></tr>'}</table></div>
<p class="mut">Retiros, costos acumulados y rentabilidad neta se muestran cuando existan datos reales de cuentas; no se inventan.</p>
</html>"""
