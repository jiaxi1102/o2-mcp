"""Unit tests for the hosted server's pure pieces: hop guard, settings, tool set, SSH setup text."""

from __future__ import annotations

import pytest

pytest.importorskip("mcp")

from o2mcp import O2Config, O2Connection  # noqa: E402
from o2mcp.hosted import admin  # noqa: E402
from o2mcp.hosted.oauth import redirect_uri_allowed  # noqa: E402
from o2mcp.hosted.session import O2SessionController  # noqa: E402
from o2mcp.hosted.settings import HostedSettings  # noqa: E402
from o2mcp.hosted.tools import HOSTED_TOOLS, NEVER_HOSTED, hosted_tools, second_hop_reason  # noqa: E402


@pytest.mark.parametrize(
    "command",
    [
        "ssh o2-transfer ls",
        "ssh transfer.rc.hms.harvard.edu",
        "cd /tmp && scp a b:c",
        "sftp transfer",
        "/usr/bin/ssh login02 hostname",
        "echo $(ssh x true)",
        "rsync -av /n/scratch/x/ transfer:/n/groups/y/",
        "rsync -av src jiz947@transfer.rc.hms.harvard.edu:dst",
        "rsync -e ssh src dst",
        "rsync --rsh=ssh a b",
        "rsync -av host::module/ dst/",
        "true; sshfs host:/ mnt",
    ],
)
def test_second_hop_guard_refuses_commands_that_open_another_ssh(command):
    assert second_hop_reason(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "squeue -u $USER",
        "rsync -av /n/scratch/users/j/jiz947/run/ /n/groups/tabin/jzhao/run/",
        "cp -r a b && ls -la",
        "grep -r sshd_config /etc 2>/dev/null | head",
        "cat ~/.ssh/authorized_keys | wc -l",
        "echo 'time: 12:30'",
        "sacct -j 123 --format=JobID,State",
        "module load python/3.10.11 && python -c 'print(1)'",
    ],
)
def test_second_hop_guard_allows_ordinary_commands(command):
    assert second_hop_reason(command) is None


@pytest.mark.parametrize(
    ("uri", "allowed"),
    [
        ("https://claude.ai/api/mcp/auth_callback", True),
        ("https://chatgpt.com/connector_platform_oauth_redirect", True),
        ("https://sub.claude.com/cb", True),
        ("http://localhost:3333/callback", True),
        ("http://127.0.0.1/cb", True),
        ("http://claude.ai/cb", False),
        ("https://evil.example/cb", False),
        ("https://claude.ai.evil.example/cb", False),
        ("https://user:pw@claude.ai/cb", False),
        ("javascript:alert(1)", False),
    ],
)
def test_redirect_uri_allow_list(uri, allowed):
    assert redirect_uri_allowed(uri) is allowed


def test_settings_refuse_to_run_without_auth_or_with_weak_secrets():
    base = {"PUBLIC_URL": "https://o2.example.dev"}
    with pytest.raises(ValueError, match="unauthenticated"):
        HostedSettings.from_env(base)
    with pytest.raises(ValueError, match="at least 12"):
        HostedSettings.from_env({**base, "MCP_OAUTH_PASSPHRASE": "short"})
    with pytest.raises(ValueError, match="https"):
        HostedSettings.from_env({"PUBLIC_URL": "http://o2.example.dev", "MCP_OAUTH_PASSPHRASE": "x" * 20})
    with pytest.raises(ValueError, match="O2_OWNER_PASSPHRASE"):
        HostedSettings.from_env({**base, "MCP_BEARER_TOKEN": "b" * 40})


def test_settings_derive_fly_url_hosts_and_owner_passphrase():
    settings = HostedSettings.from_env({"FLY_APP_NAME": "o2-mcp", "MCP_OAUTH_PASSPHRASE": "p" * 16})
    assert settings.public_url == "https://o2-mcp.fly.dev"
    assert settings.mcp_url == "https://o2-mcp.fly.dev/mcp"
    assert settings.owner_url == "https://o2-mcp.fly.dev/owner"
    assert settings.allowed_hosts == ("o2-mcp.fly.dev",)
    assert settings.owner_passphrase == "p" * 16
    assert settings.exec_hop_guard is True


def test_hosted_tool_set_never_serves_login_or_transfer_tools():
    tools = hosted_tools(O2SessionController(), owner_url="https://o2.example.dev/owner")
    names = {tool.name for tool in tools}
    assert names == {"o2_session_status", "o2_exec", *HOSTED_TOOLS}
    assert not names & NEVER_HOSTED
    with pytest.raises(ValueError):
        hosted_tools(O2SessionController(), owner_url="x", extra=("o2_start_broker",))
    with pytest.raises(ValueError):
        hosted_tools(O2SessionController(), owner_url="x", extra=("o2_made_up",))
    extra = hosted_tools(O2SessionController(), owner_url="x", extra=("o2_workspace_gc",))
    assert "o2_workspace_gc" in {tool.name for tool in extra}


def test_setup_ssh_config_resolves_through_the_broker_config_inspector(tmp_path):
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    config_file = ssh_dir / "config"
    config_file.write_text(admin.ssh_config_text("jiz947", ssh_dir))
    config = O2Config(
        policy_file=tmp_path / "O2_POLICY.json",
        ssh_config_file=config_file,
        broker_dir=tmp_path / "b1",
        transfer_broker_dir=tmp_path / "b2",
    )
    connection = O2Connection(config)
    login = connection._broker_destination("o2")  # noqa: SLF001
    transfer = connection._broker_destination("o2-transfer")  # noqa: SLF001
    assert login == {"hostname": "o2.hms.harvard.edu", "user": "jiz947", "port": "22"}
    assert transfer["hostname"] == "transfer.rc.hms.harvard.edu"
    argv = connection._broker_transport_argv("o2")  # noqa: SLF001
    joined = " ".join(argv)
    assert "BatchMode=yes" in joined and "ControlPath=none" in joined
    assert f"identityfile={ssh_dir / 'id_ed25519'}" in joined
    assert "stricthostkeychecking=true" in joined


def test_authorized_keys_line_restricts_forwarding_and_optionally_pins_source():
    line = admin.authorized_keys_line("ssh-ed25519 AAAAC3Nza o2-mcp-hosted\n", "203.0.113.7")
    assert line.startswith('from="203.0.113.7",no-port-forwarding,no-agent-forwarding,no-X11-forwarding ')
    assert line.endswith("ssh-ed25519 AAAAC3Nza o2-mcp-hosted")
    assert admin.authorized_keys_line("ssh-ed25519 K c", None).startswith("no-port-forwarding,")


def test_admin_sign_out_all_revokes_every_token(tmp_path, monkeypatch):
    import anyio

    from o2mcp.hosted.oauth import OwnerOAuthProvider

    provider = OwnerOAuthProvider(
        database_path=tmp_path / "oauth.sqlite",
        public_url="https://o2.example.dev",
        resource_url="https://o2.example.dev/mcp",
        passphrase="p" * 16,
    )
    token = provider._issue("client-1", ["o2"], None).access_token  # noqa: SLF001
    assert anyio.run(provider.load_access_token, token) is not None
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    monkeypatch.setattr(admin, "_drop_privileges", lambda _user: None)
    assert admin.main(["sign-out-all"]) == 0
    assert anyio.run(provider.load_access_token, token) is None
    provider.close()


def test_passphrase_limiter_backstop_trips_on_a_many_address_attack():
    from o2mcp.hosted.oauth import PassphraseLimiter

    clock = [1000.0]
    limiter = PassphraseLimiter(lambda: clock[0], per_client=5, global_max=12)
    for i in range(11):
        limiter.record(f"10.0.0.{i}")
    assert not limiter.blocked("10.0.0.99")
    limiter.record("10.0.0.11")
    assert limiter.blocked("10.0.0.99"), "the all-clients backstop trips"
    clock[0] += 5 * 60 + 1
    assert not limiter.blocked("10.0.0.99"), "and clears with the window"
