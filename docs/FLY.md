# Hosting O2 access on Fly (always on, Duo kept)

`o2-mcp-hosted` serves the O2 tools as a remote MCP connector at `https://<app>.fly.dev/mcp`,
so Claude and ChatGPT cloud jobs can run O2 commands and Slurm jobs without a laptop in the
loop. Duo stays on: a Fly machine is off the HMS network, so opening the O2 login rings your
Duo once. Everything below is built to keep that to as few calls as possible.

## How Duo calls stay rare

- **One login, shared.** The server keeps one persistent SSH session (the same broker the Mac
  server uses: one session channel, keepalives every 30 s, never reconnects). Every agent's
  command goes through it, so opening it is the only Duo call.
- **Only you can start that login.** Agents never see `o2_start_broker`, `o2_authorize_login`
  or `o2_policy_enable_reuse`. The login starts only when you press **Connect** on the owner
  console (`/owner`), behind your passphrase. When the session is down, tools tell the agent to
  ask you; nothing retries.
- **No surprise second hops.** O2 also rings Duo when a login node opens SSH to another node.
  `o2_exec` refuses `ssh`, `scp`, `sftp`, `sshfs` and `rsync host:path` before sending anything.
- **Pause costs nothing.** Pause blocks agents but keeps the session open; Resume needs no Duo.
  Only Disconnect (or a machine restart) means the next Connect rings again.
- **Always on.** One machine, `auto_stop_machines = "off"`. Each deploy or Fly host restart
  drops the session, so avoid deploying while you rely on it.
- **Work runs as Slurm jobs.** `o2_exec` is capped at 60 s; long work goes through
  `o2_submit_job`, so a dropped session never stops running work.

## What is on the machine

Everything lives on the `/state` volume and belongs to the unprivileged `o2` user:

| Path | What |
|------|------|
| `/state/home/.ssh/id_ed25519` | A key made on the machine for O2. It never leaves the machine. Duo is still required with it. |
| `/state/home/.ssh/known_hosts` | O2's pinned host keys (`StrictHostKeyChecking yes`). |
| `/state/home/.ssh/config` | `Host o2` / `Host o2-transfer` blocks, no `Match`. |
| `/state/home/.agent_locks/O2_POLICY.json` | The fail-closed policy (missing or malformed = disabled). |
| `/state/oauth.sqlite` | Connector clients and token hashes. |

No O2 password is ever stored or typed into this server.

## Deploy

You need `flyctl`, signed in (`fly auth login`). The examples use app `o2-mcp` in `ewr`.

1. **Create the app and volume.**
   ```sh
   fly apps create o2-mcp
   fly volumes create o2_state --size 1 --region ewr --app o2-mcp
   ```
2. **Optional: a fixed outgoing IP** (about $3.60 a month), so the O2 key only works from it:
   ```sh
   fly ips allocate-egress --app o2-mcp -r ewr     # note the IPv4 it prints
   ```
3. **Set the passphrase.** It guards connector sign-in and the owner console. Make it long.
   ```sh
   fly secrets set --app o2-mcp MCP_OAUTH_PASSPHRASE='a long passphrase'
   ```
   Optional: `O2_OWNER_PASSPHRASE` (a different passphrase for the console) and
   `MCP_BEARER_TOKEN=$(openssl rand -hex 32)` for header-capable clients such as Claude Code.
4. **Deploy.**
   ```sh
   fly deploy --ha=false
   fly ips list --app o2-mcp     # needs a public v4/v6; egress IPs alone are not enough
   curl https://o2-mcp.fly.dev/healthz    # -> ok
   ```
   If `fly ips list` shows no public (ingress) addresses, which happens after
   `allocate-egress`, add them and retry: `fly ips allocate-v4 --shared` and `fly ips allocate-v6`.
5. **Make the key and pin O2's host keys** (no login, no Duo):
   ```sh
   fly ssh console --app o2-mcp -C "o2-mcp-hosted-admin setup --user <your HMS ID> --egress-ip <IPv4 from step 2>"
   ```
   `fly machine exec <machine-id> "o2-mcp-hosted-admin setup ..."` works too; `setup` drops to the
   `o2` user itself. Leave out `--egress-ip` if you skipped step 2. It prints O2's host-key fingerprints and one
   `authorized_keys` line.
6. **Check the fingerprints** against your Mac: `ssh-keygen -lF o2.hms.harvard.edu`. If they
   differ, stop and ask HMS Research Computing.
7. **Authorize the key on O2.** From your own O2 session, append the printed line to
   `~/.ssh/authorized_keys` and `chmod 600 ~/.ssh/authorized_keys`.
8. **Connect.** Open `https://o2-mcp.fly.dev/owner`, sign in, press **Connect**, approve the one
   Duo call. The page refreshes until it says Connected.
9. **Add the connector** at `https://o2-mcp.fly.dev/mcp`:
   - Claude: Settings → Connectors → Add custom connector. A page asks for the passphrase.
   - ChatGPT: add a connector with the same URL, using OAuth.
   - Claude Code: `claude mcp add --transport http o2 https://o2-mcp.fly.dev/mcp`
     (or add `--header "Authorization: Bearer $MCP_BEARER_TOKEN"`).

## Operate

- **Status:** the owner console, the `o2_session_status` tool, or
  `fly ssh console -C "o2-mcp-hosted-admin status"`. None of them contacts O2.
- **Emergency stop** (for example repeated Duo calls): the `o2_policy_disable` tool, Pause on the
  console, or `fly ssh console -C "o2-mcp-hosted-admin disable --reason '...'"`. Only the owner
  console can resume. `fly machine stop` ends the session outright.
- **Revoke the key:** delete its line from `~/.ssh/authorized_keys` on O2.
- **Sign every connector out:** `fly ssh console -C "o2-mcp-hosted-admin sign-out-all"`.
- **Replace O2's pinned host keys** after HMS rotates them: `setup --user ... --rescan-host-keys`.
- **Tool set:** `O2_HOSTED_EXTRA_TOOLS=o2_workspace_gc` adds the dry-run-by-default disk pruner.
  Login, policy-widening and file-transfer tools are never served. `O2_HOSTED_EXEC_HOP_GUARD=off`
  disables the text check on `o2_exec`; the `ssh`/`scp`/`sftp` stubs on the session's PATH stay
  unless `O2_BROKER_ALLOW_SECOND_HOP=1` (not recommended for either).
- **Concurrency:** up to 4 commands run at once over the one session
  (`O2_BROKER_MAX_CONCURRENT_COMMANDS`, 1-16). A deploy is needed for a change.

## Use the Fly session from the Mac

So that a day of work costs one Duo call, point the Mac's Claude Code and Codex at the hosted
connector for commands and Slurm, and keep the local stdio server only for file transfers.

1. Rename the local server so the hosted one can take the name `o2` (agent docs and skills say
   `mcp__o2__*`). Claude Code: `claude mcp get o2` shows the current command and env; then
   `claude mcp remove o2 -s user` and add it back as
   `claude mcp add -s user o2-local -e O2_POLICY_FILE=... -e O2_SSH_HOST_ALIAS=o2 -e O2_SSH_TRANSFER_ALIAS=o2-transfer -- <venv>/bin/o2-mcp`.
   Codex: in `~/.codex/config.toml` rename `[mcp_servers.o2]` (and its `.env` table) to
   `[mcp_servers.o2-local]`.
2. Add the hosted connector. Claude Code:
   `claude mcp add --transport http --scope user o2 https://o2-mcp.fly.dev/mcp`, then run `/mcp`
   in a session and sign in (the consent page asks for the passphrase). Codex:
   `codex mcp add o2 --url https://o2-mcp.fly.dev/mcp`, then `codex mcp login o2`.
3. Check: `o2_session_status` on `o2` shows the owner session; `o2_local_status` on `o2-local`
   still works and never contacts O2.

What stays local: `o2_push`/`o2_pull` and the async transfers, and project servers built on the
library, such as clock's `clock-runs`, which reuse the local broker session. Starting that local
session is a separate Duo call, so start it only for work that needs it.

## Limits

- File transfer tools are not served: the Fly disk is not reachable by agents. Move data inside
  O2 (local `rsync`/`cp`, or a Slurm job, which reaches the transfer node without Duo).
- The session ends on Fly host maintenance, deploys, O2 login-node reboots, or a network drop
  longer than about five minutes. The next Connect is one Duo call.
- Anyone holding a connector token acts as you on O2 while a session is open. Keep the
  passphrase private and use Pause when you do not need agent access.
