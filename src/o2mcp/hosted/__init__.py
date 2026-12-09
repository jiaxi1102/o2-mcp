"""Hosted (always-on) O2 MCP: one Duo-approved login shared by remote agents.

This package serves the existing ``o2mcp`` tools over streamable HTTP so cloud
agents (Claude, ChatGPT) can reach HMS O2 through a connector, without a laptop
in the loop. It is built for a single owner on one always-on host such as a Fly
machine, and it keeps every safety property of the workstation server:

- The fail-closed ``O2_POLICY.json`` and the one persistent, never-reconnecting
  command broker are reused unchanged. Each broker start is exactly one Duo.
- **Only the owner can start a login.** The tools that mint a login grant or
  start a broker are not served to agents. The owner starts the single login
  from the passphrase-protected console at ``/owner`` and approves Duo on their
  own phone, so an agent can never cause a Duo call.
- Every MCP request needs an OAuth token (one owner passphrase at consent) or
  the optional static bearer.
- ``o2_exec`` refuses commands that would open a second SSH hop from a login
  node (``ssh``, ``scp``, ``sftp``, remote ``rsync``), because O2 challenges
  those with Duo too.

Requires the ``mcp`` SDK (Python 3.10+). Entry points: ``o2-mcp-hosted`` (the
server) and ``o2-mcp-hosted-admin`` (one-time key, host-key and SSH-config
setup on the host). See ``docs/FLY.md``.
"""
