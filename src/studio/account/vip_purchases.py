"""Submit and recover VIP1 purchases in the account session that owns them."""

from __future__ import annotations

from functools import partial
from math import inf
from pathlib import Path
from threading import Thread
from time import monotonic
from typing import TYPE_CHECKING, Callable, Literal
from uuid import uuid4

from .credential import Credential
from .session_scope import SessionScope
from .vip_api import Vip1Plan, VipOrder, VipPurchaseRejected, fetch_vip_order, list_vip1_plans, purchase_vip1
from .vip_order_store import PendingVipOrder, VipOrderStore
from ..config import release_features
from ..core.exception import AuthFailedException, StudioException, ToeknExpiredException, TranslatableNotice
from ...logger import logger
from ...timer import Timer

if TYPE_CHECKING:
    from .core import Account


VIP_ORDER_POLL_SECONDS = 5.0
_RETRY_QUERY_SECONDS = 15.0
_Operation = Literal["plans", "purchase", "lookup"]
_Result = VipOrder | tuple[Vip1Plan, ...]


class VipPurchases:
    """Main-thread state for a signed plan catalog and at most one unresolved order."""

    def __init__(self, account: Account, account_path: Callable[[], Path]) -> None:
        self._account = account
        self._account_path = account_path
        self.reset()

    def reset(self) -> None:
        self.plans: tuple[Vip1Plan, ...] | None = None
        self.pending: PendingVipOrder | None = None
        self.order: VipOrder | None = None
        self.busy: _Operation | None = None
        self.error = ""
        self._scope: SessionScope | None = None
        self._revision = -1
        self._store: VipOrderStore | None = None
        self._ready = False
        self._check_at = inf
        self._refresh_pending = False

    @property
    def blocks_redemption(self) -> bool:
        return self.pending is not None or (self._store is not None and not self._ready)

    @property
    def can_retry(self) -> bool:
        return (self.pending is not None and self.pending.status == "UNKNOWN"
                and self.order is None and self.busy is None and self._check_at == inf)

    def sync_session(self) -> None:
        """Restore the saved request once the stable account and VIP API are available."""
        account = self._account
        scope = account.session_scope if account.logged_in and account.vip_state is not None else None
        if self._revision == account._session_revision and self._scope == scope:
            return
        self.reset()
        self._revision, self._scope = account._session_revision, scope
        if scope is not None:
            self._store = VipOrderStore(self._account_path().with_name(f"pending_vip_order_{scope.cache_key}.json"))
            self._restore_order()

    def _restore_order(self) -> None:
        assert self._store is not None
        try:
            self.pending = self._store.load()
        except (OSError, ValueError) as error:
            logger.warning("[VIP] cannot read saved order (%s)", type(error).__name__)
            self.error = "Could not read the saved PRO order"
            return
        self._ready = True
        self._check_at = monotonic() if self.pending is not None else inf

    def _credential(self) -> Credential | None:
        if self.busy is not None or not self._ready:
            return None
        credential = self._account.backend_credential
        return credential if credential else None

    def refresh(self) -> bool:
        """Look up an existing order or refresh the available VIP1 plans."""
        with self._account._session_lock:
            self.sync_session()
            if self._store is not None and not self._ready:
                self._restore_order()
            credential = self._credential()
            if credential is None or self._scope is None:
                return False
            if self.pending is not None:
                return self._lookup(credential)
            self.plans = None
            return self._start("plans", partial(list_vip1_plans, self._scope.backend_origin, credential))

    def submit(self, plan_code: str) -> bool:
        account = self._account
        with account._session_lock:
            self.sync_session()
            credential = self._credential()
            if credential is None or self._scope is None or self.pending is not None or not self.can_submit:
                return False
            if not any(plan.code == plan_code and plan.purchase_enabled for plan in (self.plans or ())):
                return False
            pending = PendingVipOrder(str(uuid4()), plan_code)
            if not self._save(pending):
                return False
            self.pending, self.order = pending, None
            return self._submit(credential, fresh=True)

    def retry(self) -> bool:
        with self._account._session_lock:
            self.sync_session()
            credential = self._credential()
            if credential is None or not self.can_retry or not self.can_submit:
                return False
            return self._submit(credential)

    @property
    def can_submit(self) -> bool:
        vip = self._account.vip_state
        return vip is not None and vip.allows_vip1 and self._account.vip_redeem_status != "PENDING"

    def tick(self) -> None:
        with self._account._session_lock:
            self.sync_session()
            self._refresh_balances()
            if self.pending is not None and monotonic() >= self._check_at:
                credential = self._credential()
                if credential is not None:
                    self._lookup(credential)

    def _submit(self, credential: Credential, *, fresh: bool = False) -> bool:
        assert self._scope is not None and self.pending is not None
        return self._start("purchase", partial(purchase_vip1, self._scope.backend_origin, credential,
                                                self.pending.plan_code, self.pending.req_id), fresh=fresh)

    def _lookup(self, credential: Credential) -> bool:
        assert self._scope is not None and self.pending is not None
        self._check_at = inf
        return self._start("lookup", partial(fetch_vip_order, self._scope.backend_origin, credential,
                                            self.pending.plan_code, self.pending.req_id))

    def _start(self, operation: _Operation, work: Callable[[], _Result], *, fresh: bool = False) -> bool:
        account = self._account
        revision, scope, store = self._revision, self._scope, self._store
        self.busy = operation
        self.error = ""

        def finish(result: _Result | None, error: Exception | None = None) -> None:
            with account._session_lock:
                if revision != account._session_revision or scope != account.session_scope or store is not self._store:
                    return
                self.busy = None
                if error is not None:
                    self._failed(operation, error, fresh=fresh)
                elif isinstance(result, VipOrder):
                    self._accept_order(result)
                else:
                    self.plans = result

        def worker() -> None:
            try:
                result = work()
            except Exception as error:
                Timer.put(partial(finish, None, error))
            else:
                Timer.put(partial(finish, result))

        try:
            Thread(target=worker, name=f"InfHeartOS-vip-{operation}", daemon=True).start()
        except RuntimeError as error:
            finish(None, error)
            return False
        return True

    def _failed(self, operation: _Operation, error: Exception, *, fresh: bool) -> None:
        if isinstance(error, (AuthFailedException, ToeknExpiredException)):
            self._account.on_session_rejected(error)
            return
        logger.warning("[VIP] %s failed (%s)", operation, type(error).__name__)
        if isinstance(error, VipPurchaseRejected):
            if fresh:
                self._clear_pending()
            error = error.error
        self.error = str(error) if isinstance(error, StudioException) else "Could not reach the PRO service"
        if self.pending is not None:
            if operation == "purchase":
                self._check_at = monotonic()
            elif self.pending.status == "PENDING":
                self._check_at = monotonic() + _RETRY_QUERY_SECONDS

    def _accept_order(self, order: VipOrder) -> None:
        self.order = order
        self._check_at = inf
        if order.status in ("PENDING", "REVIEW"):
            pending = PendingVipOrder(order.req_id, order.plan_code, order.status)
            if self.pending != pending:
                self.pending = pending
                self._save(pending)
            if order.status == "PENDING":
                self._check_at = monotonic() + VIP_ORDER_POLL_SECONDS
            return
        self._clear_pending()
        if order.status == "SUCCESS":
            self._account._profile_revision += 1
            self._refresh_pending = True
            if release_features.PRO_MEMBERSHIP_UI_ENABLED:
                self._account.push_notification("info", TranslatableNotice("PRO purchase completed"))
            self._refresh_balances()

    def _refresh_balances(self) -> None:
        if self._refresh_pending and self._account.refresh_account_balances():
            self._refresh_pending = False

    def _save(self, order: PendingVipOrder) -> bool:
        assert self._store is not None
        try:
            self._store.save(order)
        except OSError as error:
            logger.warning("[VIP] cannot save order (%s)", type(error).__name__)
            self.error = "Could not save the PRO order"
            return False
        return True

    def _clear_pending(self) -> None:
        assert self._store is not None
        try:
            self._store.clear()
        except OSError as error:
            logger.warning("[VIP] cannot clear order (%s)", type(error).__name__)
            self.error = "Could not save the PRO order"
        else:
            self.pending = None
