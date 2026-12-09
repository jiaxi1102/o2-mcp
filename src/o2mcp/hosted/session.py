"""Owner-only control of the one O2 login session on the hosted server.

Every method here runs in the server process. :meth:`O2SessionController.connect`
is the **only** code path in the hosted server that can cause a Duo call, and it
is reachable only from the passphrase-protected owner console. It reuses the
workstation primitives unchanged: a one-attempt, off-VPN-scoped login grant
(the host is never on the HMS VPN) is consumed by exactly one broker start, the
broker never reconnects, and the policy's five-minute login cooldown applies.

Pausing is a policy ``disable``: it blocks new commands but keeps the session
open, so resuming costs no Duo. Disconnecting stops the broker, so the next
connect costs one Duo.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any, Callable

from o2mcp import O2Connection
from o2mcp.policy import O2PolicyError

ConnectionFactory = Callable[[], O2Connection]


def _iso(value: Any) -> str | None:
    if not isinstance(value, (int, float)):
        return None
    return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat(timespec="seconds")


class O2SessionController:
    """Connect, pause, resume and disconnect the single login broker."""

    def __init__(self, connection_factory: ConnectionFactory = O2Connection, clock: Callable[[], float] = time.time):
        self._factory = connection_factory
        self._clock = clock
        self._lock = threading.Lock()
        self._connect_thread: threading.Thread | None = None
        self._last_connect: dict[str, Any] | None = None

    # -- read -------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        """Local-only summary; never contacts O2."""

        conn = self._factory()
        snapshot = conn.policy.snapshot()
        state = snapshot.state or {}
        broker = conn.broker_local_status()
        attempt = state.get("login_attempt") if isinstance(state.get("login_attempt"), dict) else None
        connected = broker.get("responsive") is True or (broker.get("status") == "ready" and broker.get("busy") is True)
        cooldown = 0.0
        if attempt:
            cooldown = max(0.0, float(attempt.get("blocked_until") or 0.0) - self._clock())
        with self._lock:
            connecting = self._connect_thread is not None and self._connect_thread.is_alive()
            last = dict(self._last_connect) if self._last_connect else None
        if connected:
            session = "paused" if snapshot.effective_mode != "reuse_only" else "connected"
        else:
            session = "connecting" if connecting else "disconnected"
        return {
            "session": session,
            "policy_mode": snapshot.effective_mode,
            "policy_valid": snapshot.valid,
            "policy_error": snapshot.error,
            "broker_status": broker.get("status"),
            "busy": bool(broker.get("busy")),
            "connected_since": _iso(broker.get("ready_at")) if connected else None,
            "commands_completed": broker.get("commands_completed") if connected else None,
            "last_login_attempt": (
                {
                    "started_at": _iso(attempt.get("started_at")),
                    "finished_at": _iso(attempt.get("finished_at")),
                    "outcome": attempt.get("outcome"),
                }
                if attempt
                else None
            ),
            "login_cooldown_seconds": round(cooldown),
            "last_connect": last,
        }

    # -- owner actions ------------------------------------------------------------
    def connect(self, *, approval_reference: str, override_cooldown: bool = False) -> dict[str, Any]:
        """Start the one Duo-approved login in the background, at most once.

        Returns at once; the owner approves Duo on their phone while the broker
        waits. Refuses (without touching O2) when a session is already open or
        connecting, or when the policy's login cooldown is still running.
        """

        with self._lock:
            if self._connect_thread is not None and self._connect_thread.is_alive():
                return {"ok": False, "message": "A login is already in progress. Approve the Duo call on your phone."}
            conn = self._factory()
            broker = conn.broker_local_status()
            if broker.get("responsive") is True:
                return {"ok": True, "message": "Already connected. No Duo call was made."}
            if conn.broker_launch_in_progress():
                return {"ok": False, "message": "A broker is still starting or busy. Check status again shortly."}
            try:
                if override_cooldown:
                    # Owner-only: the console is the sole caller that passes this.
                    conn.policy.override_login_cooldown(approval_reference=approval_reference)
                grant = self._issue_grant(conn, approval_reference)
            except O2PolicyError as exc:
                return {"ok": False, "message": str(exc)}
            self._last_connect = {"requested_at": _iso(self._clock()), "outcome": "waiting for Duo", "error": None}
            thread = threading.Thread(target=self._run_connect, args=(conn, grant.id), name="o2-connect", daemon=True)
            self._connect_thread = thread
            thread.start()
        return {"ok": True, "message": "Login started. Approve the Duo call on your phone within about 90 seconds."}

    def _issue_grant(self, conn: O2Connection, approval_reference: str):
        policy = conn.policy
        snapshot = policy.snapshot()
        if not snapshot.valid:
            # Missing or repaired policy: materialize a valid disabled state first.
            policy.disable(reason="owner console: initialize policy before connect")
            snapshot = policy.snapshot()
        if snapshot.effective_mode != "reuse_only":
            policy.enable_reuse(
                expected_revision=snapshot.revision,
                expected_generation=snapshot.generation or "",
                approval_reference=approval_reference,
            )
            snapshot = policy.snapshot()
        # The hosted machine is never on the HMS VPN, so the grant is off-VPN
        # scoped. The owner pressing Connect is the explicit approval.
        return policy.authorize_login(
            expected_revision=snapshot.revision,
            expected_generation=snapshot.generation or "",
            target="login",
            allow_offvpn=True,
            approval_reference=approval_reference,
        )

    def _run_connect(self, conn: O2Connection, grant_id: str) -> None:
        try:
            status = conn.start_broker(grant_id=grant_id)
            outcome = "connected" if status.get("responsive") is True else str(status.get("status") or "unknown")
            error = None
        except Exception as exc:  # noqa: BLE001 - reported to the owner, never retried
            outcome, error = "failed", f"{type(exc).__name__}: {exc}"
        with self._lock:
            if self._last_connect is not None:
                self._last_connect.update({"finished_at": _iso(self._clock()), "outcome": outcome, "error": error})

    def pause(self, *, reason: str) -> dict[str, Any]:
        state = self._factory().policy.disable(reason=reason)
        return {
            "ok": True,
            "message": "Paused. Agents are refused until you resume; the O2 session stays open.",
            "policy_mode": state.get("mode"),
        }

    def resume(self, *, approval_reference: str) -> dict[str, Any]:
        policy = self._factory().policy
        snapshot = policy.snapshot()
        if not snapshot.valid:
            policy.disable(reason="owner console: initialize policy before resume")
            snapshot = policy.snapshot()
        if snapshot.effective_mode == "reuse_only":
            return {"ok": True, "message": "Already active."}
        policy.enable_reuse(
            expected_revision=snapshot.revision,
            expected_generation=snapshot.generation or "",
            approval_reference=approval_reference,
        )
        return {"ok": True, "message": "Resumed. Agents can use the open session again. No Duo call was made."}

    def disconnect(self, *, reason: str) -> dict[str, Any]:
        conn = self._factory()
        if conn.broker_local_status().get("responsive") is not True and not conn.broker_launch_in_progress():
            return {"ok": True, "message": "No session was open."}
        conn.stop_broker(reason=reason, force=True)
        return {"ok": True, "message": "Disconnected. The next Connect will make one Duo call."}
