"""End-to-end tests of the hosted server through HTTP, fully offline.

The owner console starts a real detached broker daemon whose "SSH" is the
production remote helper run locally (the same seam the broker integration test
uses), then remote agents call tools over streamable HTTP with a bearer token or
a token earned through the OAuth consent flow.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

pytest.importorskip("mcp")
pytest.importorskip("httpx")

from starlette.testclient import TestClient  # noqa: E402

from o2mcp import O2Connection  # noqa: E402
from o2mcp import server as o2server  # noqa: E402
from o2mcp.broker_protocol import remote_helper_source  # noqa: E402
from o2mcp.hosted.app import build_app  # noqa: E402
from o2mcp.hosted.settings import HostedSettings  # noqa: E402

PUBLIC = "http://localhost:8080"
PASSPHRASE = "correct horse battery staple"
BEARER = "b" * 48


class LocalHelperConnection(O2Connection):
    """Production connection whose one SSH transport is the helper run locally."""

    def _broker_transport_argv(self, target: str) -> list[str]:
        self._broker_destination(target)  # keep the config inspection in the path
        return [sys.executable, "-u", "-c", remote_helper_source()]


@pytest.fixture
def hosted(tmp_path, monkeypatch):
    broker_root = Path(tempfile.mkdtemp(prefix="o2h-", dir="/tmp"))
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "config").write_text("Host o2\n  HostName example.invalid\n  User someone\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("O2_POLICY_FILE", str(home / ".agent_locks" / "O2_POLICY.json"))
    monkeypatch.setenv("O2_SSH_CONFIG_FILE", str(home / ".ssh" / "config"))
    monkeypatch.setenv("O2_BROKER_DIR", str(broker_root / "login"))
    monkeypatch.setenv("O2_TRANSFER_BROKER_DIR", str(broker_root / "transfer"))
    monkeypatch.setenv("O2_BROKER_START_TIMEOUT_SECONDS", "10")
    monkeypatch.setattr(o2server, "_connection", LocalHelperConnection)
    settings = HostedSettings.from_env(
        {
            "PUBLIC_URL": PUBLIC,
            "STATE_DIR": str(tmp_path / "state"),
            "MCP_OAUTH_PASSPHRASE": PASSPHRASE,
            "MCP_BEARER_TOKEN": BEARER,
        }
    )
    app, provider, controller = build_app(settings, connection_factory=LocalHelperConnection)
    try:
        with TestClient(app, base_url=PUBLIC, follow_redirects=False) as client:
            yield client, controller
    finally:
        with contextlib.suppress(Exception):  # nothing to stop
            LocalHelperConnection().stop_broker(reason="test teardown", force=True)
        deadline = time.monotonic() + 5
        while LocalHelperConnection().broker_launch_in_progress() and time.monotonic() < deadline:
            time.sleep(0.05)
        provider.close()
        shutil.rmtree(broker_root, ignore_errors=True)


def _rpc(client, method, params=None, token=BEARER):
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    return client.post("/mcp", headers=headers, content=json.dumps(body))


def _tool(client, name, arguments=None, token=BEARER):
    response = _rpc(client, "tools/call", {"name": name, "arguments": arguments or {}}, token=token)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    return json.loads(result["content"][0]["text"])


def _owner_sign_in(client):
    assert "Owner passphrase" in client.get("/owner").text
    assert client.post("/owner/login", data={"passphrase": "wrong passphrase!"}).status_code == 401
    response = client.post("/owner/login", data={"passphrase": PASSPHRASE})
    assert response.status_code == 303
    page = client.get("/owner")
    match = re.search(r'name="csrf" value="([^"]+)"', page.text)
    assert match, page.text
    return match.group(1)


def _owner_action(client, csrf, action):
    response = client.post("/owner/action", data={"csrf": csrf, "action": action})
    assert response.status_code == 303
    return client.get("/owner").text


def _wait_for(controller, session, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = controller.status()
        if status["session"] == session:
            return status
        time.sleep(0.1)
    raise AssertionError(f"session never became {session}: {controller.status()}")


def test_mcp_requires_a_token(hosted):
    client, _ = hosted
    response = _rpc(client, "tools/list", token=None)
    assert response.status_code == 401
    assert "resource_metadata" in response.headers.get("www-authenticate", "")
    assert _rpc(client, "tools/list", token="not-a-real-token").status_code == 401
    assert client.get("/healthz").text == "ok"


def test_agents_cannot_see_login_tools_and_get_owner_hint_without_session(hosted):
    client, _ = hosted
    names = {tool["name"] for tool in _rpc(client, "tools/list").json()["result"]["tools"]}
    assert {"o2_exec", "o2_session_status", "o2_submit_job"} <= names
    assert not names & {"o2_start_broker", "o2_authorize_login", "o2_policy_enable_reuse", "o2_push"}
    status = _tool(client, "o2_session_status")
    assert status["session"] == "disconnected"
    assert status["owner_console"] == f"{PUBLIC}/owner"
    result = _tool(client, "o2_exec", {"params": {"command": "true"}})
    assert result["ok"] is False
    assert f"{PUBLIC}/owner" in result["owner_action_required"]


def test_owner_connect_then_agents_share_one_session(hosted):
    client, controller = hosted
    csrf = _owner_sign_in(client)
    assert client.post("/owner/action", data={"csrf": "forged", "action": "connect"}).status_code == 403
    _owner_action(client, csrf, "connect")
    status = _wait_for(controller, "connected")
    assert status["last_login_attempt"]["outcome"] == "success"

    result = _tool(client, "o2_exec", {"params": {"command": "printf hosted"}})
    assert result["ok"] is True and result["stdout"] == "hosted"
    refused = _tool(client, "o2_exec", {"params": {"command": "ssh o2-transfer ls"}})
    assert refused["error"] == "second_hop_refused"
    # What the text guard misses, the stubs on the session's PATH refuse on O2's side.
    escaped = _tool(client, "o2_exec", {"params": {"command": "\\ssh o2-transfer ls"}})
    assert escaped["returncode"] == 126 and "asks for Duo" in escaped["stderr"]

    # The owner's one login serves several agents' commands at once.
    import threading

    timings: list[float] = []

    def run_one() -> None:
        started = time.monotonic()
        assert LocalHelperConnection().run("sleep 1; printf x", timeout=10).stdout == "x"
        timings.append(time.monotonic() - started)

    started = time.monotonic()
    workers = [threading.Thread(target=run_one) for _ in range(3)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=15)
    assert len(timings) == 3 and time.monotonic() - started < 2.5, "commands were serialized"
    assert controller.status()["last_login_attempt"]["started_at"] == status["last_login_attempt"]["started_at"]

    # A second Connect while connected is a local no-op: no second login attempt.
    page = _owner_action(client, csrf, "connect")
    assert "Already connected" in page or "Pause agents" in page
    assert controller.status()["last_login_attempt"]["started_at"] == status["last_login_attempt"]["started_at"]

    # Pause keeps the session but refuses agents; Resume restores without a login.
    _owner_action(client, csrf, "pause")
    paused = _tool(client, "o2_exec", {"params": {"command": "true"}})
    assert paused["error"] == "policy_disabled" and "owner_action_required" in paused
    assert _tool(client, "o2_session_status")["session"] == "paused"
    _owner_action(client, csrf, "resume")
    assert _tool(client, "o2_exec", {"params": {"command": "printf again"}})["stdout"] == "again"
    assert controller.status()["last_login_attempt"]["started_at"] == status["last_login_attempt"]["started_at"]

    # An agent's emergency stop works too, and only the owner can undo it.
    assert _tool(client, "o2_policy_disable", {"params": {"reason": "agent saw repeated Duo"}})["ok"] is True
    assert _tool(client, "o2_session_status")["session"] == "paused"

    _owner_action(client, csrf, "disconnect")
    _wait_for(controller, "disconnected")


def test_oauth_consent_flow_issues_rotating_tokens(hosted):
    client, _ = hosted
    metadata = client.get("/.well-known/oauth-authorization-server").json()
    assert metadata["registration_endpoint"].endswith("/register")
    bad = client.post("/register", json={"redirect_uris": ["https://evil.example/cb"], "client_name": "x"})
    assert bad.status_code == 400
    redirect_uri = "https://claude.ai/api/mcp/auth_callback"
    reg = client.post(
        "/register",
        json={"redirect_uris": [redirect_uri], "client_name": "Claude", "token_endpoint_auth_method": "none"},
    )
    assert reg.status_code == 201, reg.text
    client_id = reg.json()["client_id"]
    verifier = "v" * 64
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    auth = client.get(
        "/authorize",
        params={
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "s1",
            "resource": f"{PUBLIC}/mcp",
        },
    )
    assert auth.status_code == 302
    consent = urlsplit(auth.headers["location"])
    txn = parse_qs(consent.query)["txn"][0]
    page = client.get(f"{consent.path}?{consent.query}")
    assert "Claude" in page.text and "never start an O2 login" in page.text
    assert client.post("/consent", data={"txn": txn, "passphrase": "nope nope nope"}).status_code == 401
    approved = client.post("/consent", data={"txn": txn, "passphrase": PASSPHRASE})
    assert approved.status_code == 302
    back = urlsplit(approved.headers["location"])
    assert f"{back.scheme}://{back.netloc}{back.path}" == redirect_uri
    query = parse_qs(back.query)
    assert query["state"] == ["s1"]
    token_request = {
        "grant_type": "authorization_code",
        "code": query["code"][0],
        "redirect_uri": redirect_uri,
        "client_id": client_id,
        "code_verifier": verifier,
        "resource": f"{PUBLIC}/mcp",
    }
    tokens = client.post("/token", data=token_request)
    assert tokens.status_code == 200, tokens.text
    access, refresh = tokens.json()["access_token"], tokens.json()["refresh_token"]
    assert client.post("/token", data=token_request).status_code == 400, "codes are single use"
    assert _rpc(client, "tools/list", token=access).status_code == 200

    rotated = client.post(
        "/token", data={"grant_type": "refresh_token", "refresh_token": refresh, "client_id": client_id}
    )
    assert rotated.status_code == 200, rotated.text
    assert _rpc(client, "tools/list", token=access).status_code == 401, "rotation retires the old access token"
    assert _rpc(client, "tools/list", token=rotated.json()["access_token"]).status_code == 200
    replay = client.post(
        "/token", data={"grant_type": "refresh_token", "refresh_token": refresh, "client_id": client_id}
    )
    assert replay.status_code == 400


def test_passphrase_failures_lock_only_the_client_that_made_them(hosted):
    client, _ = hosted
    stranger = {"Fly-Client-IP": "203.0.113.7"}
    owner = {"Fly-Client-IP": "198.51.100.20"}
    for _ in range(5):
        response = client.post("/owner/login", data={"passphrase": "wrong wrong wrong"}, headers=stranger)
        assert response.status_code == 401
    assert client.post("/owner/login", data={"passphrase": PASSPHRASE}, headers=stranger).status_code == 429

    # The owner, from another address, can still sign in and press Connect/Pause/Disconnect.
    signed_in = client.post("/owner/login", data={"passphrase": PASSPHRASE}, headers=owner)
    assert signed_in.status_code == 303 and "o2_owner" in signed_in.cookies


def test_ipv6_failures_are_counted_per_64(hosted):
    client, _ = hosted
    for host in range(5):
        headers = {"Fly-Client-IP": f"2001:db8:1:2::{host + 1:x}"}
        assert client.post("/owner/login", data={"passphrase": "wrong wrong wrong"}, headers=headers).status_code == 401
    rotated = {"Fly-Client-IP": "2001:db8:1:2::ffff"}
    assert client.post("/owner/login", data={"passphrase": PASSPHRASE}, headers=rotated).status_code == 429
    elsewhere = {"Fly-Client-IP": "2001:db8:9:9::1"}
    assert client.post("/owner/login", data={"passphrase": PASSPHRASE}, headers=elsewhere).status_code == 303


class FailingTransportConnection(LocalHelperConnection):
    """A transport that exits before the protocol hello, like a refused login."""

    def _broker_transport_argv(self, target: str) -> list[str]:
        self._broker_destination(target)
        return [sys.executable, "-c", "pass"]


def test_owner_can_skip_the_cooldown_after_a_failed_connect(hosted):
    client, controller = hosted
    csrf = _owner_sign_in(client)
    working_factory = controller._factory  # noqa: SLF001
    controller._factory = FailingTransportConnection  # noqa: SLF001
    _owner_action(client, csrf, "connect")
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        attempt = controller.status()["last_login_attempt"]
        if attempt and attempt["outcome"] != "active" and controller.status()["session"] == "disconnected":
            break
        time.sleep(0.1)
    failed = controller.status()
    assert failed["last_login_attempt"]["outcome"] == "failed"
    assert failed["login_cooldown_seconds"] > 0

    # Plain Connect still honours the cooldown; the owner sees the override button.
    page = _owner_action(client, csrf, "connect")
    assert "cooling down" in page
    assert "Skip cooldown and connect" in page

    # Agents can never use the override: it exists only as an owner console action.
    controller._factory = working_factory  # noqa: SLF001
    _owner_action(client, csrf, "connect_now")
    status = _wait_for(controller, "connected")
    assert status["last_login_attempt"]["outcome"] == "success"
    events = [event["event"] for event in LocalHelperConnection().policy.snapshot().state["events"]]
    assert "login_cooldown_overridden" in events

    _owner_action(client, csrf, "disconnect")
    _wait_for(controller, "disconnected")
