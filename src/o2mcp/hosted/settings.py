"""Environment-driven settings for the hosted O2 MCP server."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

MIN_PASSPHRASE_LENGTH = 12
MIN_BEARER_LENGTH = 32


def _csv(value: str | None) -> tuple[str, ...]:
    return tuple(item.strip() for item in (value or "").split(",") if item.strip())


@dataclass(frozen=True)
class HostedSettings:
    """Everything the hosted server reads from its environment.

    ``public_url`` is the HTTPS origin clients use (``https://<app>.fly.dev``);
    it is the OAuth issuer and the base of the owner-console link that tools
    hand back when no O2 session is open.
    """

    public_url: str
    state_dir: Path
    oauth_passphrase: str | None
    owner_passphrase: str | None
    static_bearer: str | None = None
    allowed_hosts: tuple[str, ...] = ()
    extra_redirect_hosts: tuple[str, ...] = ()
    host: str = "0.0.0.0"
    port: int = 8080
    exec_hop_guard: bool = True
    extra_tools: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.public_url.startswith("https://") and not self.public_url.startswith("http://localhost"):
            raise ValueError("PUBLIC_URL must be an https:// origin (http://localhost only for local testing)")
        if self.oauth_passphrase is not None and len(self.oauth_passphrase) < MIN_PASSPHRASE_LENGTH:
            raise ValueError(f"MCP_OAUTH_PASSPHRASE must be at least {MIN_PASSPHRASE_LENGTH} characters")
        if self.owner_passphrase is not None and len(self.owner_passphrase) < MIN_PASSPHRASE_LENGTH:
            raise ValueError(f"O2_OWNER_PASSPHRASE must be at least {MIN_PASSPHRASE_LENGTH} characters")
        if self.static_bearer is not None and len(self.static_bearer) < MIN_BEARER_LENGTH:
            raise ValueError(f"MCP_BEARER_TOKEN must be at least {MIN_BEARER_LENGTH} characters")
        if not self.oauth_passphrase and not self.static_bearer:
            raise ValueError("Set MCP_OAUTH_PASSPHRASE or MCP_BEARER_TOKEN; the server refuses to run unauthenticated")
        if not self.owner_passphrase:
            raise ValueError(
                "Set O2_OWNER_PASSPHRASE (or MCP_OAUTH_PASSPHRASE, which it defaults to); "
                "only the owner console can start an O2 login"
            )

    @property
    def mcp_url(self) -> str:
        return f"{self.public_url.rstrip('/')}/mcp"

    @property
    def owner_url(self) -> str:
        return f"{self.public_url.rstrip('/')}/owner"

    @property
    def oauth_db(self) -> Path:
        return self.state_dir / "oauth.sqlite"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> HostedSettings:
        env = dict(os.environ if env is None else env)
        app = env.get("FLY_APP_NAME", "").strip()
        public_url = env.get("PUBLIC_URL", "").strip() or (f"https://{app}.fly.dev" if app else "")
        if not public_url:
            raise ValueError("Set PUBLIC_URL (or run on Fly, where FLY_APP_NAME supplies it)")
        hosts_setting = env.get("MCP_ALLOWED_HOSTS", "auto").strip()
        if hosts_setting == "auto":
            netloc = public_url.split("://", 1)[1].split("/", 1)[0]
            allowed_hosts: tuple[str, ...] = (netloc,)
        elif hosts_setting == "*":
            allowed_hosts = ()
        else:
            allowed_hosts = _csv(hosts_setting)
        oauth = env.get("MCP_OAUTH_PASSPHRASE") or None
        return cls(
            public_url=public_url.rstrip("/"),
            state_dir=Path(env.get("STATE_DIR", "/state")),
            oauth_passphrase=oauth,
            owner_passphrase=env.get("O2_OWNER_PASSPHRASE") or oauth,
            static_bearer=env.get("MCP_BEARER_TOKEN") or None,
            allowed_hosts=allowed_hosts,
            extra_redirect_hosts=_csv(env.get("MCP_EXTRA_REDIRECT_HOSTS")),
            host=env.get("HOST", "0.0.0.0"),
            port=int(env.get("PORT", "8080")),
            exec_hop_guard=env.get("O2_HOSTED_EXEC_HOP_GUARD", "on").strip().lower() not in {"off", "0", "false"},
            extra_tools=_csv(env.get("O2_HOSTED_EXTRA_TOOLS")),
        )
