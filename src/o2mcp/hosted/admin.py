"""One-time setup and operator commands for the hosted host (``o2-mcp-hosted-admin``).

Run on the host itself, e.g. ``fly ssh console -C "o2-mcp-hosted-admin setup --user jiz947"``.
Nothing here contacts O2 except ``ssh-keyscan``, which only reads O2's public
host keys (no login, no Duo). The private key is generated on the host and never
leaves it; only the public half is printed.

When started as root (as ``fly ssh console`` does), every command first drops to
the runtime user so the files it writes have the owner the server expects.
"""

from __future__ import annotations

import argparse
import json
import os
import pwd
import subprocess
import sys
from pathlib import Path

KEY_COMMENT = "o2-mcp-hosted"
DEFAULT_HOSTS = {"o2": "o2.hms.harvard.edu", "o2-transfer": "transfer.rc.hms.harvard.edu"}


def _drop_privileges(user: str) -> None:
    if os.geteuid() != 0:
        return
    entry = pwd.getpwnam(user)
    os.setgroups([])
    os.setgid(entry.pw_gid)
    os.setuid(entry.pw_uid)
    # A `fly ssh console` shell may not carry the image's HOME; the runtime user's
    # passwd home (/state/home) is where the key, policy and broker live.
    os.environ["HOME"] = entry.pw_dir


def _ssh_dir() -> Path:
    path = Path.home() / ".ssh"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def ssh_config_text(user: str, ssh_dir: Path, hosts: dict[str, str] = DEFAULT_HOSTS) -> str:
    """The Match-free SSH config the broker inspects (one block per role)."""

    blocks = []
    for alias, hostname in hosts.items():
        blocks.append(
            f"Host {alias}\n"
            f"    HostName {hostname}\n"
            f"    User {user}\n"
            f"    IdentityFile {ssh_dir / 'id_ed25519'}\n"
            "    IdentitiesOnly yes\n"
            f"    UserKnownHostsFile {ssh_dir / 'known_hosts'}\n"
            "    StrictHostKeyChecking yes\n"
            "    PasswordAuthentication no\n"
            # VERBOSE puts the auth methods tried and the outcome in the broker log,
            # so a failed Connect can be diagnosed without another Duo call.
            "    LogLevel VERBOSE\n"
        )
    return "# Written by o2-mcp-hosted-admin setup. No Match blocks: the broker refuses them.\n" + "\n".join(blocks)


def authorized_keys_line(public_key: str, egress_ip: str | None) -> str:
    options = "no-port-forwarding,no-agent-forwarding,no-X11-forwarding"
    if egress_ip:
        options = f'from="{egress_ip}",{options}'
    return f"{options} {public_key.strip()}"


def setup(args: argparse.Namespace) -> int:
    ssh_dir = _ssh_dir()
    key = ssh_dir / "id_ed25519"
    if key.exists():
        print(f"Keeping the existing key {key}.")
    else:
        subprocess.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", KEY_COMMENT, "-f", str(key)],
            check=True,
            stdin=subprocess.DEVNULL,
        )
        print(f"Generated a new key {key} (it never leaves this machine).")
    known_hosts = ssh_dir / "known_hosts"
    if known_hosts.exists() and not args.rescan_host_keys:
        print(f"Keeping the existing pinned host keys in {known_hosts}.")
    else:
        scan = subprocess.run(
            ["ssh-keyscan", "-T", "10", *DEFAULT_HOSTS.values()],
            check=False,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
        scanned = scan.stdout
        if not scanned.strip():
            print(
                f"ssh-keyscan returned no O2 host keys ({scan.stderr.strip() or 'no output'}). "
                "Check that this machine can reach port 22 on O2, then run setup again.",
                file=sys.stderr,
            )
            return 1
        known_hosts.write_text(scanned)
        known_hosts.chmod(0o600)
        print(f"Pinned O2 host keys in {known_hosts}.")
    config = ssh_dir / "config"
    config.write_text(ssh_config_text(args.user, ssh_dir))
    config.chmod(0o600)
    print(f"Wrote {config} for user {args.user}.\n")
    fingerprints = subprocess.run(
        ["ssh-keygen", "-l", "-f", str(known_hosts)], check=True, capture_output=True, text=True
    ).stdout
    print("1) Check these O2 host-key fingerprints against your Mac's (ssh-keygen -lF o2.hms.harvard.edu):")
    print(fingerprints)
    public_key = (ssh_dir / "id_ed25519.pub").read_text()
    print("2) Add this one line to ~/.ssh/authorized_keys on O2 (chmod 600 that file):")
    print(authorized_keys_line(public_key, args.egress_ip))
    print("\n3) Open the owner console, sign in, and press Connect. Approve the one Duo call.")
    return 0


def status(_: argparse.Namespace) -> int:
    from o2mcp.hosted.session import O2SessionController

    print(json.dumps(O2SessionController().status(), indent=2, default=str))
    return 0


def disable(args: argparse.Namespace) -> int:
    from o2mcp import O2Connection

    state = O2Connection().policy.disable(reason=args.reason)
    print(f"O2 policy is now {state.get('mode')}. Agents are refused; the session (if any) stays open.")
    return 0


def sign_out_all(_: argparse.Namespace) -> int:
    import sqlite3

    database = Path(os.environ.get("STATE_DIR", "/state")) / "oauth.sqlite"
    if not database.exists():
        print(f"No OAuth database at {database}; nobody is signed in.")
        return 0
    with sqlite3.connect(str(database)) as db:
        count = db.execute("UPDATE oauth_tokens SET revoked = 1 WHERE revoked = 0").rowcount
    print(f"Revoked {count} tokens. Every connector must sign in again.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="o2-mcp-hosted-admin", description=__doc__.splitlines()[0])
    parser.add_argument("--runtime-user", default=os.environ.get("O2_RUNTIME_USER", "o2"))
    sub = parser.add_subparsers(dest="command", required=True)
    p_setup = sub.add_parser("setup", help="Generate the host key, pin O2 host keys, write the SSH config.")
    p_setup.add_argument("--user", required=True, help="Your O2 (HMS ID) username, e.g. jiz947.")
    p_setup.add_argument("--egress-ip", help="Static egress IPv4 to pin with from= in authorized_keys.")
    p_setup.add_argument("--rescan-host-keys", action="store_true", help="Replace the pinned O2 host keys.")
    p_setup.set_defaults(func=setup)
    sub.add_parser("status", help="Local session and policy status (never contacts O2).").set_defaults(func=status)
    p_disable = sub.add_parser("disable", help="Emergency stop: refuse every agent command.")
    p_disable.add_argument("--reason", required=True)
    p_disable.set_defaults(func=disable)
    sub.add_parser("sign-out-all", help="Revoke every connector token.").set_defaults(func=sign_out_all)
    args = parser.parse_args(argv)
    _drop_privileges(args.runtime_user)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
