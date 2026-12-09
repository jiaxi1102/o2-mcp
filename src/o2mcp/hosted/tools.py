"""The tool set the hosted server exposes to remote agents.

The hosted server serves the existing ``o2mcp.server`` tools, not copies of
their logic, minus every tool that could start an O2 login (and so a Duo call),
re-enable access after the owner paused it, or move files between the host's
own disk and O2 (agents cannot see that disk). Each served tool is wrapped so a
missing or paused session tells the agent to ask the owner, and ``o2_exec``
gains the second-hop guard described in :func:`second_hop_reason`.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from mcp.server.fastmcp.tools import Tool
from mcp.types import ToolAnnotations

from o2mcp import server as o2server
from o2mcp.hosted.session import O2SessionController

#: Tools served unchanged (apart from the owner hint on session errors).
HOSTED_TOOLS = (
    "o2_local_status",
    "o2_policy_disable",
    "o2_probe",
    "o2_submit_job",
    "o2_squeue",
    "o2_job_status",
    "o2_tail_log",
    "o2_cancel_job",
    "o2_disk_report",
    "o2_place",
    "o2_price_job",
    "o2_refresh_billing_weights",
)

#: Tools the owner may add with ``O2_HOSTED_EXTRA_TOOLS``.
OPTIONAL_TOOLS = frozenset({"o2_workspace_gc"})

#: Never served: each can start a login (Duo), widen policy, or targets the host's disk.
NEVER_HOSTED = frozenset(
    {
        "o2_authorize_login",
        "o2_start_broker",
        "o2_start_master",
        "o2_stop_master",
        "o2_stop_broker",
        "o2_policy_enable_reuse",
        "o2_status",
        "o2_push",
        "o2_pull",
        "o2_push_async",
        "o2_pull_async",
        "o2_transfer_status",
        "o2_transfer_cancel",
    }
)

#: Errors that mean "no usable session": only the owner can fix them.
SESSION_ERRORS = frozenset({"no_broker", "policy_disabled", "policy_invalid", "no_master"})

_BOUNDARY = r"""(?:^|[\s;&|()`'"{}=]|\$\()"""
_END = r"""(?=$|[\s;&|()`'"}])"""
_HOP_PROGRAM = re.compile(_BOUNDARY + r"(?:[\w./-]*/)?(ssh|scp|sftp|sshfs|slogin)" + _END)
_RSYNC = re.compile(_BOUNDARY + r"(?:[\w./-]*/)?rsync" + _END + r"([^;&|\n]*)")
_REMOTE_SPEC = re.compile(r"""^['"]?(?:[\w.-]+@)?[A-Za-z][\w.-]*::?""")


def second_hop_reason(command: str) -> str | None:
    """Return why ``command`` would open a second SSH hop from the login node.

    O2 challenges SSH from a login node to another login node or the transfer
    node with Duo, so one ``ssh transfer`` inside ``o2_exec`` would phone the
    owner. This is an accident guard, not a sandbox: it refuses ``ssh``,
    ``scp``, ``sftp``, ``sshfs`` and ``slogin`` anywhere in the command, and
    ``rsync`` with a ``host:path`` or ``host::module`` argument. Local
    ``rsync``/``cp`` between paths on O2 stays allowed.
    """

    match = _HOP_PROGRAM.search(command)
    if match:
        return f"it runs {match.group(1)}"
    for rsync in _RSYNC.finditer(command):
        for token in rsync.group(1).split():
            if not token.startswith("-") and _REMOTE_SPEC.match(token):
                return f"it runs rsync with the remote argument {token!r}"
    return None


def owner_hint(owner_url: str) -> str:
    return (
        f"No usable O2 session is open. Ask the owner to open {owner_url}, press Connect and approve the "
        "Duo call (or press Resume if paused). This server never starts an O2 login itself. "
        "Do not retry in a loop; check o2_session_status once the owner says it is connected."
    )


def _with_owner_hint(fn: Callable[..., Any], owner_url: str) -> Callable[..., Any]:
    async def wrapped(**kwargs: Any) -> str:
        text = await fn(**kwargs)
        try:
            payload = json.loads(text)
        except (TypeError, ValueError):
            return text
        if isinstance(payload, dict) and payload.get("error") in SESSION_ERRORS:
            payload["owner_action_required"] = owner_hint(owner_url)
            return json.dumps(payload, indent=2, default=str)
        return text

    return wrapped


def _served_tool(name: str, owner_url: str) -> Tool:
    tool = o2server.mcp._tool_manager.get_tool(name)  # noqa: SLF001 - FastMCP v1 has no public getter
    if tool is None:
        raise RuntimeError(f"o2mcp.server no longer defines the hosted tool {name!r}")
    return tool.model_copy(update={"fn": _with_owner_hint(tool.fn, owner_url)})


def _exec_tool(owner_url: str, hop_guard: bool) -> Tool:
    base = _served_tool("o2_exec", owner_url)
    run = base.fn

    async def o2_exec(**kwargs: Any) -> str:
        params = kwargs.get("params")
        reason = second_hop_reason(getattr(params, "command", "") or "") if hop_guard else None
        if reason:
            return json.dumps(
                {
                    "ok": False,
                    "error": "second_hop_refused",
                    "message": (
                        f"Refused before sending anything to O2 because {reason}. O2 asks for Duo when a login "
                        "node opens another SSH connection (to the transfer node or another login node), so this "
                        "would phone the owner. Copy between paths on O2 with cp or a local rsync, or move data in "
                        "a Slurm job (jobs reach the transfer node without Duo)."
                    ),
                },
                indent=2,
            )
        return await run(**kwargs)

    description = (
        base.description + "\n\nHosted server: commands that open a second SSH hop (ssh, scp, sftp, sshfs, or rsync to "
        "host:path) are refused, because O2 challenges them with Duo."
    )
    return base.model_copy(update={"fn": o2_exec, "description": description})


def _session_status_tool(controller: O2SessionController, owner_url: str) -> Tool:
    async def o2_session_status() -> str:
        """Whether the hosted O2 session is open, paused or down, and what to do next.

        Local only: never contacts O2 and never starts a login. Call it before a batch of
        O2 work, or after a tool reports no_broker or policy_disabled.
        """

        import anyio

        status = await anyio.to_thread.run_sync(controller.status)
        status.pop("last_connect", None)
        session = status["session"]
        if session == "connected":
            status["next_step"] = "Ready. Use o2_exec for short commands and o2_submit_job for anything long."
        elif session == "connecting":
            status["next_step"] = "The owner is approving Duo now. Check again in a minute."
        elif session == "paused":
            status["next_step"] = f"The owner paused O2 access. Ask them to press Resume at {owner_url}."
        else:
            status["next_step"] = owner_hint(owner_url)
        status["owner_console"] = owner_url
        return json.dumps(status, indent=2, default=str)

    return Tool.from_function(
        o2_session_status,
        name="o2_session_status",
        title="Hosted O2 session status",
        annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    )


def hosted_tools(
    controller: O2SessionController,
    *,
    owner_url: str,
    hop_guard: bool = True,
    extra: tuple[str, ...] = (),
) -> list[Tool]:
    """Build the served tool list; unknown or forbidden extras fail at startup."""

    for name in extra:
        if name in NEVER_HOSTED or name not in OPTIONAL_TOOLS:
            raise ValueError(f"O2_HOSTED_EXTRA_TOOLS may only name {sorted(OPTIONAL_TOOLS)}; got {name!r}")
    names = [*HOSTED_TOOLS, *(n for n in extra if n not in HOSTED_TOOLS)]
    return [
        _session_status_tool(controller, owner_url),
        _exec_tool(owner_url, hop_guard),
        *(_served_tool(name, owner_url) for name in names),
    ]
