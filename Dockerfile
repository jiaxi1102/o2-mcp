# syntax=docker/dockerfile:1

# Hosted O2 MCP: the o2mcp tools over streamable HTTP at /mcp, OAuth for Claude and
# ChatGPT connectors, and an owner console at /owner that is the only place an O2
# login (one Duo call) can start. Runbook: docs/FLY.md. No secret is baked into any layer.
#
# Build:  docker build -t o2-mcp-hosted .
# Smoke:  docker run --rm -p 8080:8080 -v $PWD/state:/state \
#           -e PUBLIC_URL=http://localhost:8080 -e MCP_ALLOWED_HOSTS='*' \
#           -e MCP_OAUTH_PASSPHRASE='a long local passphrase' o2-mcp-hosted
#         curl localhost:8080/healthz   # -> ok

FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends openssh-client procps \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 1000 --user-group --home-dir /state/home --no-create-home --shell /usr/sbin/nologin o2
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[o2]"
COPY deploy/fly-entrypoint.sh /usr/local/bin/fly-entrypoint
ENV PYTHONUNBUFFERED=1 \
    STATE_DIR=/state \
    HOME=/state/home \
    HOST=0.0.0.0 \
    PORT=8080 \
    O2_RUNTIME_USER=o2 \
    O2_POLICY_FILE=/state/home/.agent_locks/O2_POLICY.json \
    O2_SSH_CONFIG_FILE=/state/home/.ssh/config
# Key, pinned host keys, policy, broker receipts and OAuth grants live here.
VOLUME ["/state"]
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/fly-entrypoint"]
CMD ["o2-mcp-hosted"]
