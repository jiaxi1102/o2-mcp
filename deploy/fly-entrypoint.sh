#!/bin/sh
# Prepare the state volume as root, then run the server as the unprivileged o2 user.
# The volume holds the SSH key, pinned O2 host keys, the fail-closed policy file,
# broker receipts and OAuth grants; all of it must belong to the runtime user.
set -eu
umask 077
RUNTIME_USER="${O2_RUNTIME_USER:-o2}"
STATE="${STATE_DIR:-/state}"
if [ "$(id -u)" = "0" ]; then
  mkdir -p "$STATE" "$HOME"
  chown "$RUNTIME_USER:$RUNTIME_USER" "$STATE" "$HOME"
  chmod 0700 "$STATE" "$HOME"
  exec setpriv --reuid="$RUNTIME_USER" --regid="$RUNTIME_USER" --init-groups -- "$@"
fi
exec "$@"
