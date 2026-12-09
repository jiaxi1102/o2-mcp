"""Single-owner OAuth 2.1 authorization server for the hosted O2 MCP.

A Python port of the OmniFocus Fly connector's owner OAuth design
(``omnifocus-linux-mcp/src/fly/oauth.ts``), on the ``mcp`` SDK provider protocol:

- Consent is one passphrase. Five failures in five minutes from one client
  address lock consent for that address for the rest of the window; other
  addresses (the owner's) are unaffected until a much larger all-clients
  backstop trips. The owner console keeps its own, separate counts.
- Dynamic client registration is open, because Claude and ChatGPT connectors
  self-register, but every redirect URI must be HTTPS on an allow-listed host or
  a loopback URI, and registrations are rate limited.
- Clients, codes and tokens persist in SQLite on the state volume, so connector
  sign-ins survive deploys. Tokens are opaque and stored only as SHA-256 hashes.
  Refresh tokens rotate on use; revoking any token revokes its whole family.
- An optional static bearer keeps header-capable clients (Claude Code, curl)
  working without the browser flow.
"""

from __future__ import annotations

import hashlib
import hmac
import html
import ipaddress
import json
import secrets
import sqlite3
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Callable
from urllib.parse import urlencode, urlsplit

from mcp.server.auth.provider import (
    AccessToken,
    AuthorizationCode,
    AuthorizationParams,
    RefreshToken,
    RegistrationError,
    TokenError,
    construct_redirect_uri,
)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from starlette.requests import Request
from starlette.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response

SCOPE = "o2"
CONSENT_PATH = "/consent"
DEFAULT_REDIRECT_HOSTS = ("claude.ai", "claude.com", "chatgpt.com")
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
SUPPORTED_TOKEN_AUTH_METHODS = frozenset({"none", "client_secret_post", "client_secret_basic"})
CODE_TTL_SECONDS = 10 * 60
TXN_TTL_SECONDS = 10 * 60
ACCESS_TOKEN_TTL_SECONDS = 60 * 60
REFRESH_TOKEN_TTL_SECONDS = 90 * 24 * 60 * 60
PASSPHRASE_MAX_FAILURES, PASSPHRASE_WINDOW_SECONDS = 5, 5 * 60
# All-clients backstop against guessing spread over many addresses. High enough
# that a stranger cannot cheaply lock the owner out, low enough that a 12+
# character passphrase stays far out of reach (~29k guesses a day at most).
PASSPHRASE_GLOBAL_MAX_FAILURES = 100
MAX_TRACKED_CLIENTS = 10_000
REGISTRATION_MAX, REGISTRATION_WINDOW_SECONDS = 20, 60 * 60


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def secret_equal(supplied: str, configured: str) -> bool:
    """Constant-time comparison that does not leak the configured length."""

    return hmac.compare_digest(sha256_hex(supplied), sha256_hex(configured))


def redirect_uri_allowed(uri: str, extra_hosts: tuple[str, ...] = ()) -> bool:
    try:
        parsed = urlsplit(uri)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    if not host or parsed.username or parsed.password or parsed.fragment:
        return False
    if parsed.scheme == "http":
        return host in LOOPBACK_HOSTS
    if parsed.scheme != "https":
        return False
    allowed = [*DEFAULT_REDIRECT_HOSTS, *(h.lower() for h in extra_hosts)]
    return any(host == base or host.endswith("." + base) for base in allowed)


class SlidingWindow:
    """Process-wide event counter used for passphrase and registration limits."""

    def __init__(self, maximum: int, window_seconds: float, now: Callable[[], float]) -> None:
        self._max = maximum
        self._window = window_seconds
        self._now = now
        self._events: deque[float] = deque()
        self._lock = threading.Lock()

    def _prune(self) -> None:
        cutoff = self._now() - self._window
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

    def blocked(self) -> bool:
        with self._lock:
            self._prune()
            return len(self._events) >= self._max

    def record(self) -> None:
        with self._lock:
            self._prune()
            self._events.append(self._now())


def client_key(request: Request) -> str:
    """The address a passphrase failure is counted against.

    On Fly, ``Fly-Client-IP`` is set by Fly's proxy to the address it accepted
    the connection from, and the app port cannot be reached around that proxy.
    IPv6 clients are counted per /64, since one host usually controls a whole
    /64 and could otherwise rotate through it.
    """

    raw = (request.headers.get("fly-client-ip") or (request.client.host if request.client else "") or "").strip()
    try:
        address = ipaddress.ip_address(raw)
    except ValueError:
        return raw[:64] or "unknown"
    if address.version == 6:
        return str(ipaddress.ip_network(f"{address}/64", strict=False))
    return str(address)


class PassphraseLimiter:
    """Per-client failure counts with an all-clients backstop.

    One shared counter let anyone lock the owner out with five junk attempts
    every five minutes. Here a client is locked only by its own failures; the
    backstop trips only on a broad, many-address attack.
    """

    def __init__(
        self,
        now: Callable[[], float],
        *,
        per_client: int = PASSPHRASE_MAX_FAILURES,
        global_max: int = PASSPHRASE_GLOBAL_MAX_FAILURES,
        window_seconds: float = PASSPHRASE_WINDOW_SECONDS,
    ) -> None:
        self._now = now
        self._per_client = per_client
        self._window = window_seconds
        self._global = SlidingWindow(global_max, window_seconds, now)
        self._clients: dict[str, SlidingWindow] = {}
        self._lock = threading.Lock()

    def _window_for(self, key: str, *, create: bool) -> SlidingWindow | None:
        with self._lock:
            window = self._clients.get(key)
            if window is None and create:
                if len(self._clients) >= MAX_TRACKED_CLIENTS:
                    for stale in [k for k, w in self._clients.items() if not w.blocked()]:
                        del self._clients[stale]
                    if len(self._clients) >= MAX_TRACKED_CLIENTS:
                        self._clients.pop(next(iter(self._clients)))
                window = SlidingWindow(self._per_client, self._window, self._now)
                self._clients[key] = window
            return window

    def blocked(self, key: str) -> bool:
        window = self._window_for(key, create=False)
        return self._global.blocked() or (window is not None and window.blocked())

    def record(self, key: str) -> None:
        self._global.record()
        window = self._window_for(key, create=True)
        assert window is not None
        window.record()


class OwnerOAuthProvider:
    """``OAuthAuthorizationServerProvider`` with a passphrase consent page."""

    def __init__(
        self,
        *,
        database_path: Path,
        public_url: str,
        resource_url: str,
        passphrase: str | None,
        static_bearer: str | None = None,
        extra_redirect_hosts: tuple[str, ...] = (),
        passphrase_limiter: PassphraseLimiter | None = None,
        now: Callable[[], float] = time.time,
    ) -> None:
        if not passphrase and not static_bearer:
            raise ValueError("Set a consent passphrase or a static bearer; the server refuses to run unauthenticated")
        self._passphrase = passphrase
        self._static_bearer = static_bearer
        self._public_url = public_url.rstrip("/")
        self._resource_url = resource_url
        self._extra_hosts = extra_redirect_hosts
        self._now = now
        self.passphrase_failures = passphrase_limiter or PassphraseLimiter(now)
        self._registrations = SlidingWindow(REGISTRATION_MAX, REGISTRATION_WINDOW_SECONDS, now)
        database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(database_path), check_same_thread=False, isolation_level=None)
        self._db.executescript(
            """
            PRAGMA journal_mode = WAL; PRAGMA synchronous = FULL; PRAGMA busy_timeout = 5000;
            CREATE TABLE IF NOT EXISTS oauth_clients (client_id TEXT PRIMARY KEY, info TEXT NOT NULL,
              created_at INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS oauth_pending (id_hash TEXT PRIMARY KEY, body TEXT NOT NULL,
              expires_at INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS oauth_codes (code_hash TEXT PRIMARY KEY, body TEXT NOT NULL,
              expires_at INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS oauth_tokens (token_hash TEXT PRIMARY KEY, kind TEXT NOT NULL,
              family TEXT NOT NULL, client_id TEXT NOT NULL, scopes TEXT NOT NULL, resource TEXT,
              expires_at INTEGER NOT NULL, revoked INTEGER NOT NULL DEFAULT 0);
            CREATE INDEX IF NOT EXISTS oauth_tokens_family ON oauth_tokens(family);
            """
        )

    # -- storage helpers --------------------------------------------------------
    def _execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, params)

    def _purge(self) -> None:
        now = int(self._now())
        self._execute("DELETE FROM oauth_pending WHERE expires_at <= ?", (now,))
        self._execute("DELETE FROM oauth_codes WHERE expires_at <= ?", (now,))
        self._execute("DELETE FROM oauth_tokens WHERE expires_at <= ?", (now,))
        # A client older than a refresh lifetime with no live grant is abandoned (or spam).
        self._execute(
            "DELETE FROM oauth_clients WHERE created_at <= ? AND client_id NOT IN "
            "(SELECT client_id FROM oauth_tokens WHERE revoked = 0)",
            (now - REFRESH_TOKEN_TTL_SECONDS,),
        )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # -- clients ------------------------------------------------------------------
    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        row = self._execute("SELECT info FROM oauth_clients WHERE client_id = ?", (client_id,)).fetchone()
        return OAuthClientInformationFull.model_validate_json(row[0]) if row else None

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        uris = [str(uri) for uri in (client_info.redirect_uris or [])]
        if not uris or not all(redirect_uri_allowed(uri, self._extra_hosts) for uri in uris):
            allowed = ", ".join([*DEFAULT_REDIRECT_HOSTS, *self._extra_hosts])
            raise RegistrationError("invalid_redirect_uri", f"Redirect URIs must be HTTPS on {allowed} or loopback")
        method = client_info.token_endpoint_auth_method
        if method and method not in SUPPORTED_TOKEN_AUTH_METHODS:
            raise RegistrationError("invalid_client_metadata", "Unsupported token endpoint auth method")
        if self._registrations.blocked():
            raise RegistrationError("invalid_client_metadata", "Too many client registrations; try again later")
        self._registrations.record()
        self._purge()
        self._execute(
            "INSERT INTO oauth_clients (client_id, info, created_at) VALUES (?, ?, ?)",
            (client_info.client_id, client_info.model_dump_json(), int(self._now())),
        )

    # -- authorization + consent --------------------------------------------------
    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        txn = secrets.token_urlsafe(24)
        pending = {
            "client_id": client.client_id,
            "client_name": client.client_name or client.client_id,
            "redirect_uri": str(params.redirect_uri),
            "redirect_uri_provided_explicitly": params.redirect_uri_provided_explicitly,
            "code_challenge": params.code_challenge,
            "state": params.state,
            "scopes": [SCOPE],
            "resource": params.resource,
        }
        self._purge()
        self._execute(
            "INSERT INTO oauth_pending (id_hash, body, expires_at) VALUES (?, ?, ?)",
            (sha256_hex(txn), json.dumps(pending), int(self._now()) + TXN_TTL_SECONDS),
        )
        return f"{self._public_url}{CONSENT_PATH}?{urlencode({'txn': txn})}"

    def _pending(self, txn: str) -> dict | None:
        if not txn or len(txn) > 256:
            return None
        row = self._execute(
            "SELECT body FROM oauth_pending WHERE id_hash = ? AND expires_at > ?", (sha256_hex(txn), int(self._now()))
        ).fetchone()
        return json.loads(row[0]) if row else None

    def _consent_page(self, status: int, txn: str, pending: dict, error: str | None = None) -> HTMLResponse:
        redirect = urlsplit(pending["redirect_uri"])
        origin = f"{redirect.scheme}://{redirect.netloc}"
        error_html = f'<p class="error">{html.escape(error)}</p>' if error else ""
        body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Authorize O2 access</title>
<style>body{{font:16px system-ui,sans-serif;max-width:28rem;margin:3rem auto;padding:0 1rem;color:#222}}
input{{font:inherit;width:100%;padding:.5rem;box-sizing:border-box;margin:.5rem 0 1rem}}
button{{font:inherit;padding:.5rem 1rem}}.error{{color:#b00020}}</style></head>
<body><h1>Authorize O2 access</h1>
<p><strong>{html.escape(pending["client_name"])}</strong> is asking to run commands and Slurm jobs on HMS O2 as you,
through the O2 session you open from the owner console. It can never start an O2 login or a Duo call.</p>
<p>It will return to <code>{html.escape(redirect.netloc)}</code>.</p>
{error_html}
<form method="post" action="{CONSENT_PATH}"><input type="hidden" name="txn" value="{html.escape(txn)}">
<label for="passphrase">Owner passphrase</label>
<input type="password" id="passphrase" name="passphrase" autocomplete="current-password" autofocus required>
<button type="submit">Authorize</button></form></body></html>"""
        return HTMLResponse(
            body,
            status_code=status,
            headers={
                "Cache-Control": "no-store",
                "X-Frame-Options": "DENY",
                # Browsers apply form-action to the redirect after the POST too.
                "Content-Security-Policy": (
                    f"default-src 'none'; style-src 'unsafe-inline'; form-action 'self' {origin}"
                ),
            },
        )

    async def consent_get(self, request: Request) -> Response:
        txn = request.query_params.get("txn", "")
        pending = self._pending(txn)
        if pending is None:
            return PlainTextResponse("This authorization request expired. Start again from your client.", 400)
        return self._consent_page(200, txn, pending)

    async def consent_post(self, request: Request) -> Response:
        form = await request.form()
        txn = str(form.get("txn") or "")
        supplied = str(form.get("passphrase") or "")
        pending = self._pending(txn)
        if pending is None:
            return PlainTextResponse("This authorization request expired. Start again from your client.", 400)
        client = client_key(request)
        if self.passphrase_failures.blocked(client):
            return self._consent_page(429, txn, pending, "Too many failed attempts. Wait a few minutes and try again.")
        if not self._passphrase or not supplied or not secret_equal(supplied, self._passphrase):
            self.passphrase_failures.record(client)
            return self._consent_page(401, txn, pending, "That passphrase is not correct.")
        code = "o2c_" + secrets.token_urlsafe(32)
        self._execute("DELETE FROM oauth_pending WHERE id_hash = ?", (sha256_hex(txn),))
        self._execute(
            "INSERT INTO oauth_codes (code_hash, body, expires_at) VALUES (?, ?, ?)",
            (sha256_hex(code), json.dumps(pending), int(self._now()) + CODE_TTL_SECONDS),
        )
        target = construct_redirect_uri(pending["redirect_uri"], code=code, state=pending.get("state"))
        return RedirectResponse(target, status_code=302)

    # -- codes and tokens -----------------------------------------------------------
    async def load_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: str
    ) -> AuthorizationCode | None:
        row = self._execute(
            "SELECT body, expires_at FROM oauth_codes WHERE code_hash = ? AND expires_at > ?",
            (sha256_hex(authorization_code), int(self._now())),
        ).fetchone()
        if not row:
            return None
        pending = json.loads(row[0])
        if pending["client_id"] != client.client_id:
            return None
        return AuthorizationCode(
            code=authorization_code,
            scopes=pending["scopes"],
            expires_at=float(row[1]),
            client_id=pending["client_id"],
            code_challenge=pending["code_challenge"],
            redirect_uri=pending["redirect_uri"],
            redirect_uri_provided_explicitly=pending["redirect_uri_provided_explicitly"],
            resource=pending.get("resource"),
        )

    def _issue(self, client_id: str, scopes: list[str], resource: str | None, family: str | None = None) -> OAuthToken:
        family = family or str(uuid.uuid4())
        access, refresh, now = "o2a_" + secrets.token_urlsafe(32), "o2r_" + secrets.token_urlsafe(32), int(self._now())
        sql = (
            "INSERT INTO oauth_tokens (token_hash, kind, family, client_id, scopes, resource, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)"
        )
        scope_text = " ".join(scopes)
        self._execute(
            sql, (sha256_hex(access), "access", family, client_id, scope_text, resource, now + ACCESS_TOKEN_TTL_SECONDS)
        )
        self._execute(
            sql,
            (sha256_hex(refresh), "refresh", family, client_id, scope_text, resource, now + REFRESH_TOKEN_TTL_SECONDS),
        )
        return OAuthToken(
            access_token=access, expires_in=ACCESS_TOKEN_TTL_SECONDS, refresh_token=refresh, scope=scope_text
        )

    async def exchange_authorization_code(
        self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode
    ) -> OAuthToken:
        # Single use: a replayed code finds nothing to delete.
        deleted = self._execute("DELETE FROM oauth_codes WHERE code_hash = ?", (sha256_hex(authorization_code.code),))
        if deleted.rowcount != 1 or authorization_code.client_id != client.client_id:
            raise TokenError("invalid_grant", "Invalid or expired authorization code")
        return self._issue(client.client_id or "", authorization_code.scopes, authorization_code.resource)

    async def load_refresh_token(self, client: OAuthClientInformationFull, refresh_token: str) -> RefreshToken | None:
        row = self._execute(
            "SELECT client_id, scopes, resource, expires_at FROM oauth_tokens WHERE token_hash = ? "
            "AND kind = 'refresh' AND revoked = 0 AND expires_at > ?",
            (sha256_hex(refresh_token), int(self._now())),
        ).fetchone()
        if not row or row[0] != client.client_id:
            return None
        return RefreshToken(
            token=refresh_token, client_id=row[0], scopes=row[1].split(), resource=row[2], expires_at=row[3]
        )

    async def exchange_refresh_token(
        self, client: OAuthClientInformationFull, refresh_token: RefreshToken, scopes: list[str]
    ) -> OAuthToken:
        row = self._execute(
            "SELECT family FROM oauth_tokens WHERE token_hash = ? AND kind = 'refresh' AND revoked = 0",
            (sha256_hex(refresh_token.token),),
        ).fetchone()
        if not row:
            raise TokenError("invalid_grant", "Invalid or expired refresh token")
        # Rotate: the presented refresh token and the family's old access tokens stop working.
        self._execute("UPDATE oauth_tokens SET revoked = 1 WHERE family = ?", (row[0],))
        return self._issue(client.client_id or "", scopes or refresh_token.scopes, refresh_token.resource, row[0])

    async def load_access_token(self, token: str) -> AccessToken | None:
        now = int(self._now())
        if self._static_bearer and secret_equal(token, self._static_bearer):
            return AccessToken(token=token, client_id="static-bearer", scopes=[SCOPE], expires_at=now + 3600)
        row = self._execute(
            "SELECT client_id, scopes, resource, expires_at FROM oauth_tokens WHERE token_hash = ? "
            "AND kind = 'access' AND revoked = 0 AND expires_at > ?",
            (sha256_hex(token), now),
        ).fetchone()
        if not row:
            return None
        # A token bound to another resource (RFC 8707) is not for this server.
        if row[2] and row[2].rstrip("/") != self._resource_url.rstrip("/"):
            return None
        return AccessToken(token=token, client_id=row[0], scopes=row[1].split(), expires_at=row[3])

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        row = self._execute(
            "SELECT family FROM oauth_tokens WHERE token_hash = ?", (sha256_hex(token.token),)
        ).fetchone()
        if row:
            self._execute("UPDATE oauth_tokens SET revoked = 1 WHERE family = ?", (row[0],))
