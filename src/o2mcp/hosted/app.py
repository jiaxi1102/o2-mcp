"""Assemble and run the hosted O2 MCP server (``o2-mcp-hosted``)."""

from __future__ import annotations

import sys
from typing import Callable

from mcp.server.auth.settings import AuthSettings, ClientRegistrationOptions, RevocationOptions
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import PlainTextResponse, Response

from o2mcp import O2Connection
from o2mcp.hosted.oauth import CONSENT_PATH, SCOPE, OwnerOAuthProvider
from o2mcp.hosted.owner import OwnerConsole
from o2mcp.hosted.session import O2SessionController
from o2mcp.hosted.settings import HostedSettings
from o2mcp.hosted.tools import hosted_tools

INSTRUCTIONS = """\
Hosted HMS O2 access for one owner. Commands reuse ONE O2 login that the owner
opened by approving a single Duo call. You can never start a login.

- Call o2_session_status first. If it is not "connected", tell the user to open
  the owner console it names and press Connect (or Resume). Do not retry tools in
  a loop while waiting; nothing you do can open the session.
- o2_exec is for short inspection (60 s cap) and is shared by every agent; never
  sleep or poll inside it. Put real work in Slurm with o2_submit_job and poll
  o2_job_status / o2_squeue, so a dropped session never stops running work.
- Never ssh/scp/sftp/rsync to another host from O2: O2 answers that with a Duo
  call to the owner, so o2_exec refuses it.
- If repeated Duo calls ever start, call o2_policy_disable at once.
"""


def build_app(
    settings: HostedSettings,
    *,
    connection_factory: Callable[[], O2Connection] = O2Connection,
) -> tuple[Starlette, OwnerOAuthProvider, O2SessionController]:
    """Build the ASGI app; injectable connection factory for offline tests."""

    provider = OwnerOAuthProvider(
        database_path=settings.oauth_db,
        public_url=settings.public_url,
        resource_url=settings.mcp_url,
        passphrase=settings.oauth_passphrase,
        static_bearer=settings.static_bearer,
        extra_redirect_hosts=settings.extra_redirect_hosts,
    )
    controller = O2SessionController(connection_factory)
    tools = hosted_tools(
        controller, owner_url=settings.owner_url, hop_guard=settings.exec_hop_guard, extra=settings.extra_tools
    )
    security = (
        TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=list(settings.allowed_hosts),
            allowed_origins=[settings.public_url, "https://claude.ai", "https://claude.com", "https://chatgpt.com"],
        )
        if settings.allowed_hosts
        else TransportSecuritySettings(enable_dns_rebinding_protection=False)
    )
    server = FastMCP(
        "o2_mcp_hosted",
        instructions=INSTRUCTIONS,
        auth_server_provider=provider,
        tools=tools,
        host=settings.host,
        port=settings.port,
        stateless_http=True,
        json_response=True,
        transport_security=security,
        auth=AuthSettings(
            issuer_url=settings.public_url,
            resource_server_url=settings.mcp_url,
            # The provider checks the RFC 8707 resource itself, so clients that
            # omit ``resource`` still work while foreign tokens are refused.
            validate_token_resource=False,
            required_scopes=[SCOPE],
            client_registration_options=ClientRegistrationOptions(
                enabled=True, valid_scopes=[SCOPE], default_scopes=[SCOPE]
            ),
            revocation_options=RevocationOptions(enabled=True),
        ),
    )

    async def healthz(_: Request) -> Response:
        return PlainTextResponse("ok")

    server.custom_route("/healthz", methods=["GET"])(healthz)
    server.custom_route(CONSENT_PATH, methods=["GET"])(provider.consent_get)
    server.custom_route(CONSENT_PATH, methods=["POST"])(provider.consent_post)
    console = OwnerConsole(
        controller=controller,
        passphrase=settings.owner_passphrase or "",
        limiter=provider.passphrase_failures,
        secure_cookie=settings.public_url.startswith("https://"),
    )
    for route in console.routes():
        server.custom_route(route.path, methods=sorted(route.methods or ["GET"]))(route.endpoint)
    return server.streamable_http_app(), provider, controller


def main() -> None:
    import uvicorn

    try:
        settings = HostedSettings.from_env()
        app, _, _ = build_app(settings)
    except ValueError as exc:
        print(f"o2-mcp-hosted: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level="info",
    )


if __name__ == "__main__":
    main()
