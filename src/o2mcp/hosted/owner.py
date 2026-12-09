"""Owner console: the only place a hosted O2 login (and so a Duo call) can start.

``GET /owner`` asks for the owner passphrase, then shows the session status
with Connect, Pause, Resume and Disconnect buttons. A sign-in lasts 30 minutes
in an HttpOnly, SameSite=Strict cookie held only in memory (a restart signs the
owner out), and every action also carries a per-sign-in CSRF token. Wrong
passphrases are counted per client address, separately from the OAuth consent
page: five failures in five minutes lock only the address that made them, so a
stranger cannot lock the owner out of Connect, Pause or Disconnect.
"""

from __future__ import annotations

import html
import secrets
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

import anyio
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Route

from o2mcp.hosted.oauth import PassphraseLimiter, client_key, secret_equal, sha256_hex
from o2mcp.hosted.session import O2SessionController

COOKIE = "o2_owner"
SESSION_TTL_SECONDS = 30 * 60
ACTIONS = ("connect", "connect_now", "pause", "resume", "disconnect", "signout")


@dataclass
class _OwnerSession:
    csrf: str
    expires_at: float
    flash: list[str] = field(default_factory=list)


class OwnerConsole:
    def __init__(
        self,
        *,
        controller: O2SessionController,
        passphrase: str,
        limiter: PassphraseLimiter | None = None,
        secure_cookie: bool = True,
        now: Callable[[], float] = time.time,
    ) -> None:
        self._controller = controller
        self._passphrase = passphrase
        self._limiter = limiter or PassphraseLimiter(now)
        self._secure = secure_cookie
        self._now = now
        self._sessions: dict[str, _OwnerSession] = {}
        self._lock = threading.Lock()

    def routes(self) -> list[Route]:
        return [
            Route("/owner", self.page, methods=["GET"]),
            Route("/owner/login", self.login, methods=["POST"]),
            Route("/owner/action", self.action, methods=["POST"]),
        ]

    # -- sessions ---------------------------------------------------------------
    def _session(self, request: Request) -> tuple[str, _OwnerSession] | None:
        token = request.cookies.get(COOKIE, "")
        if not token or len(token) > 128:
            return None
        key = sha256_hex(token)
        with self._lock:
            now = self._now()
            for stale in [k for k, s in self._sessions.items() if s.expires_at <= now]:
                del self._sessions[stale]
            session = self._sessions.get(key)
        return (key, session) if session else None

    def _redirect(self) -> RedirectResponse:
        return RedirectResponse("/owner", status_code=303, headers={"Cache-Control": "no-store"})

    # -- handlers -----------------------------------------------------------------
    async def page(self, request: Request) -> Response:
        found = self._session(request)
        if found is None:
            return self._login_page(200)
        _, session = found
        status = await anyio.to_thread.run_sync(self._controller.status)
        flash, session.flash = session.flash, []
        return self._status_page(status, session.csrf, flash)

    async def login(self, request: Request) -> Response:
        form = await request.form()
        supplied = str(form.get("passphrase") or "")
        client = client_key(request)
        if self._limiter.blocked(client):
            return self._login_page(429, "Too many failed attempts. Wait a few minutes and try again.")
        if not supplied or not secret_equal(supplied, self._passphrase):
            self._limiter.record(client)
            return self._login_page(401, "That passphrase is not correct.")
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._sessions[sha256_hex(token)] = _OwnerSession(
                csrf=secrets.token_urlsafe(24), expires_at=self._now() + SESSION_TTL_SECONDS
            )
        response = self._redirect()
        response.set_cookie(
            COOKIE,
            token,
            max_age=SESSION_TTL_SECONDS,
            path="/owner",
            httponly=True,
            secure=self._secure,
            samesite="strict",
        )
        return response

    async def action(self, request: Request) -> Response:
        found = self._session(request)
        if found is None:
            return self._redirect()
        key, session = found
        form = await request.form()
        if not secrets.compare_digest(str(form.get("csrf") or ""), session.csrf):
            return HTMLResponse("Stale form. Reload the page and try again.", status_code=403)
        name = str(form.get("action") or "")
        if name not in ACTIONS:
            return HTMLResponse("Unknown action.", status_code=400)
        if name == "signout":
            with self._lock:
                self._sessions.pop(key, None)
            response = self._redirect()
            response.delete_cookie(COOKIE, path="/owner")
            return response
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        reference = f"owner console {name} at {stamp}"
        result = await anyio.to_thread.run_sync(self._run_action, name, reference)
        session.flash.append(str(result.get("message") or result))
        return self._redirect()

    def _run_action(self, name: str, reference: str) -> dict[str, Any]:
        try:
            if name == "connect":
                return self._controller.connect(approval_reference=reference)
            if name == "connect_now":
                return self._controller.connect(approval_reference=reference, override_cooldown=True)
            if name == "pause":
                return self._controller.pause(reason=reference)
            if name == "resume":
                return self._controller.resume(approval_reference=reference)
            return self._controller.disconnect(reason=reference)
        except Exception as exc:  # noqa: BLE001 - shown to the owner, never retried
            return {"ok": False, "message": f"{name} failed: {type(exc).__name__}: {exc}"}

    # -- pages ----------------------------------------------------------------------
    @staticmethod
    def _html(body: str, status: int, refresh: bool = False) -> HTMLResponse:
        meta = '<meta http-equiv="refresh" content="5">' if refresh else ""
        page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
{meta}<title>O2 owner console</title>
<style>body{{font:16px system-ui,sans-serif;max-width:32rem;margin:2rem auto;padding:0 1rem;color:#222}}
input{{font:inherit;width:100%;padding:.5rem;box-sizing:border-box;margin:.5rem 0 1rem}}
button{{font:inherit;padding:.6rem 1rem;margin:.25rem .25rem .25rem 0}}.error{{color:#b00020}}
.flash{{background:#eef5ff;padding:.6rem;border-radius:6px}}dt{{font-weight:600;margin-top:.5rem}}
dd{{margin:0}}.state{{font-size:1.4rem;font-weight:700}}</style></head><body>{body}</body></html>"""
        return HTMLResponse(
            page,
            status_code=status,
            headers={
                "Cache-Control": "no-store",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'",
            },
        )

    def _login_page(self, status: int, error: str | None = None) -> HTMLResponse:
        error_html = f'<p class="error">{html.escape(error)}</p>' if error else ""
        return self._html(
            f"""<h1>O2 owner console</h1>{error_html}
<form method="post" action="/owner/login"><label for="passphrase">Owner passphrase</label>
<input type="password" id="passphrase" name="passphrase" autocomplete="current-password" autofocus required>
<button type="submit">Sign in</button></form>""",
            status,
        )

    def _status_page(self, status: dict[str, Any], csrf: str, flash: list[str]) -> HTMLResponse:
        session = status["session"]
        labels = {
            "connected": "Connected",
            "paused": "Paused (session open)",
            "connecting": "Connecting: approve Duo on your phone",
            "disconnected": "Not connected",
        }
        buttons = {
            "connected": [("pause", "Pause agents"), ("disconnect", "Disconnect")],
            "paused": [("resume", "Resume"), ("disconnect", "Disconnect")],
            "connecting": [],
            "disconnected": [("connect", "Connect (one Duo call)")],
        }[session]
        if session == "disconnected" and status.get("login_cooldown_seconds"):
            buttons = [*buttons, ("connect_now", "Skip cooldown and connect (one Duo call)")]
        forms = "".join(
            f'<form method="post" action="/owner/action" style="display:inline">'
            f'<input type="hidden" name="csrf" value="{html.escape(csrf)}">'
            f'<button name="action" value="{name}">{label}</button></form>'
            for name, label in [*buttons, ("signout", "Sign out")]
        )
        attempt = status.get("last_login_attempt") or {}
        last = status.get("last_connect") or {}
        rows = [
            ("Connected since", status.get("connected_since")),
            ("Commands run", status.get("commands_completed")),
            ("Policy", status.get("policy_mode")),
            ("Last login", f"{attempt.get('started_at')} ({attempt.get('outcome')})" if attempt else None),
            (
                "Login cooldown",
                f"{status['login_cooldown_seconds']} s" if status.get("login_cooldown_seconds") else None,
            ),
            ("Last connect result", last.get("error") or last.get("outcome")),
        ]
        details = "".join(
            f"<dt>{html.escape(k)}</dt><dd>{html.escape(str(v))}</dd>" for k, v in rows if v not in (None, "")
        )
        flash_html = "".join(f'<p class="flash">{html.escape(m)}</p>' for m in flash)
        return self._html(
            f"""<h1>O2 owner console</h1>{flash_html}
<p class="state">{html.escape(labels[session])}</p><dl>{details}</dl>{forms}
<p><small>Agents can never start a login. Connect makes exactly one Duo call;
Pause and Resume make none.</small></p>""",
            200,
            refresh=session == "connecting",
        )
