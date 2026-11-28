"""Administrador de hasta 20 cuentas con estado independiente y fallos aislados."""
from __future__ import annotations

from typing import Callable, Optional

from .modes import Mode, ModeMachine
from .risk import AccountState, AuditLog, can_trade
from .rules import execution_blockers

MAX_ACCOUNTS = 20


class AccountManager:
    def __init__(self, audit: Optional[AuditLog] = None):
        self.accounts: dict[str, AccountState] = {}
        self.modes: dict[str, ModeMachine] = {}
        self.global_kill = False
        self.global_kill_reason: Optional[str] = None
        self.audit = audit

    def _log(self, event: str, **data):
        if self.audit:
            self.audit.write(event, **data)

    def add(self, state: AccountState) -> None:
        if len(self.accounts) >= MAX_ACCOUNTS:
            raise ValueError(f"máximo {MAX_ACCOUNTS} cuentas")
        if state.account_id in self.accounts:
            raise ValueError(f"cuenta duplicada: {state.account_id}")
        self.accounts[state.account_id] = state
        self.modes[state.account_id] = ModeMachine()
        self._log("account_added", account=state.account_id, firm=state.profile.firm)

    def kill_global(self, reason: str) -> None:
        self.global_kill, self.global_kill_reason = True, reason
        self._log("kill_global", reason=reason)

    def kill_account(self, account_id: str, reason: str) -> None:
        self.accounts[account_id].kill(reason)
        self._log("kill_account", account=account_id, reason=reason)

    def trade_allowed(self, account_id: str, *, live: bool = False):
        return can_trade(self.accounts[account_id], live=live, global_kill=self.global_kill)

    def copier_targets(self, source_id: str) -> list[str]:
        """Cuentas a las que se puede copiar una operación de `source_id`. Vacío si algún perfil no lo permite
        o no está verificado: replicar multiplica la exposición y puede violar las reglas de la firma."""
        src = self.accounts[source_id]
        if execution_blockers(src.profile, need_copier=True):
            return []
        out = []
        for aid, st in self.accounts.items():
            if aid == source_id or st.killed:
                continue
            if not execution_blockers(st.profile, need_copier=True) and self.modes[aid].mode in (Mode.EVALUATION, Mode.FUNDED, Mode.PAYOUT):
                out.append(aid)
        return out

    def run_isolated(self, fn: Callable[[AccountState], object]) -> dict[str, object]:
        """Ejecuta fn por cuenta. Si una falla, solo esa cuenta queda bloqueada; las demás siguen."""
        res: dict[str, object] = {}
        for aid, st in self.accounts.items():
            try:
                res[aid] = fn(st)
            except Exception as e:           # noqa: BLE001 - el aislamiento es el objetivo
                self.kill_account(aid, f"excepción: {type(e).__name__}: {e}")
                res[aid] = e
        return res
