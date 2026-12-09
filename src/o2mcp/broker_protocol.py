"""Length-prefixed protocol shared by the local and remote O2 brokers.

The protocol deliberately does not use newline-delimited JSON. Remote command
output may contain arbitrary newlines, partial UTF-8 sequences, or text that
looks like JSON; a fixed-width length header keeps every request and response
unambiguous on one long-lived byte stream.

Only the Python standard library is used because the helper source is embedded
in the single SSH session and executed on an O2 login node. Keeping this module
small also makes the exact remote program easy to audit and test locally.
"""

from __future__ import annotations

import json
import struct
import textwrap
from collections.abc import Mapping
from typing import Any, BinaryIO

# Version 2 adds the local dispatch acknowledgement. A client must never send a
# command to a version-1 daemon because that older server could execute it while
# the newer client mistakes the direct result for a pre-dispatch failure.
PROTOCOL_VERSION = 2
FRAME_MAGIC = b"O2B1"
HEADER_SIZE = len(FRAME_MAGIC) + 4
MAX_FRAME_BYTES = 16 * 1024 * 1024
# Commands become one ``bash -c`` argv entry on the remote host. Keep them far
# below Linux's aggregate ``execve`` argument/environment limit so a valid
# protocol frame cannot kill the sole persistent channel during process spawn.
# Large scripts should be transferred as files and invoked by a short command.
MAX_COMMAND_BYTES = 64 * 1024
# Request ids are echoed in dispatch and result frames. Bounding them keeps a
# small request from expanding a response beyond the frame limit after output is
# added; production ids are UUIDs and need only 36 bytes.
MAX_REQUEST_ID_BYTES = 128
# Finite deadlines are capped below platform socket/select overflow ranges. A
# deadline-free request is sent as JSON null / Python ``None`` rather than
# approximated with a huge number, so the daemon can recognize it -- and bound
# it, since no caller may hold the shared channel indefinitely.
MAX_TIMEOUT_SECONDS = 7 * 24 * 60 * 60
# Stdin shares a request frame with command metadata and crosses the policy
# mutex-protected transport write. Keep it bounded independently from the much
# larger response frame; bulk payloads belong on the governed transfer path.
MAX_STDIN_BYTES = 1 * 1024 * 1024
# JSON escaping can expand arbitrary command bytes substantially (for example,
# every NUL becomes six ASCII characters). A one-MiB per-stream source bound
# therefore keeps even worst-case escaped stdout+stderr below the 16-MiB frame.
MAX_OUTPUT_BYTES = 1 * 1024 * 1024
MAX_STARTUP_PREAMBLE_BYTES = 64 * 1024
# How many logical commands one persistent session may run at once. They share
# the single already-authorized SSH channel (framed and tagged by request id), so
# concurrency never opens a new channel or login. Bounded so agents cannot turn
# the session into a login-node fork bomb.
DEFAULT_MAX_CONCURRENT_COMMANDS = 4
MAX_CONCURRENT_COMMANDS_LIMIT = 16
# Programs that open a second SSH connection from the login node. O2 answers
# that hop (to the transfer node or another login node) with a Duo call to the
# owner, so commands run with stubs for these first on PATH.
SECOND_HOP_PROGRAMS = ("ssh", "scp", "sftp", "slogin", "sshfs")
SECOND_HOP_STUB = """#!/bin/sh
echo "o2-mcp: refused to run $(basename "$0"): O2 asks for Duo when a login node opens another SSH \
connection, so this session blocks second hops. Copy between paths on O2 with cp or a local rsync, \
or move data in a Slurm job (jobs reach the transfer node without Duo)." >&2
exit 126
"""


class BrokerProtocolError(RuntimeError):
    """Raised when a peer sends a malformed, oversized, or truncated frame."""


def utf8_text_within_limit(value: Any, max_bytes: int, *, allow_empty: bool = False) -> bool:
    """Return whether a value is encodable text within one byte limit.

    JSON can represent unpaired Unicode surrogates that cannot become a Unix
    argv byte string. Treat those as invalid input rather than allowing an
    encoding exception to terminate the local daemon or remote helper.
    """

    if not isinstance(value, str) or (not value and not allow_empty):
        return False
    try:
        return len(value.encode("utf-8")) <= max_bytes
    except UnicodeEncodeError:
        return False


def command_within_exec_limit(value: Any) -> bool:
    """Return whether text is a valid, non-empty, exec-safe broker command."""

    return utf8_text_within_limit(value, MAX_COMMAND_BYTES)


def encode_frame(payload: Mapping[str, Any], *, max_bytes: int = MAX_FRAME_BYTES) -> bytes:
    """Serialize one JSON object with a magic marker and network-order length.

    Args:
        payload: JSON-compatible mapping to serialize.
        max_bytes: Maximum permitted UTF-8 payload size. Tests may lower this
            bound to exercise rejection without allocating a large object.
    """

    try:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise BrokerProtocolError(f"broker payload is not JSON serializable: {exc}") from exc
    if not body:
        raise BrokerProtocolError("broker frames may not be empty")
    if len(body) > max_bytes:
        raise BrokerProtocolError(f"broker frame is {len(body)} bytes; maximum is {max_bytes}")
    return FRAME_MAGIC + struct.pack("!I", len(body)) + body


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    """Read exactly ``size`` bytes or raise a protocol error on premature EOF."""

    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            received = size - remaining
            raise BrokerProtocolError(f"broker stream ended after {received} of {size} expected bytes")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_magic(stream: BinaryIO, *, resynchronize: bool) -> None:
    """Read the frame marker, optionally skipping a bounded startup banner."""

    if not resynchronize:
        marker = _read_exact(stream, len(FRAME_MAGIC))
        if marker != FRAME_MAGIC:
            raise BrokerProtocolError(f"broker frame has invalid magic marker: {marker!r}")
        return

    window = bytearray()
    for _ in range(MAX_STARTUP_PREAMBLE_BYTES + len(FRAME_MAGIC)):
        window.extend(_read_exact(stream, 1))
        if len(window) > len(FRAME_MAGIC):
            del window[0]
        if bytes(window) == FRAME_MAGIC:
            return
    raise BrokerProtocolError(f"broker protocol marker not found within {MAX_STARTUP_PREAMBLE_BYTES} startup bytes")


def read_frame(
    stream: BinaryIO,
    *,
    max_bytes: int = MAX_FRAME_BYTES,
    resynchronize: bool = False,
) -> dict[str, Any]:
    """Read one framed JSON object, optionally after bounded startup output.

    ``resynchronize`` is used only for the first remote hello because an SSH
    login shell can emit a site or user banner before executing Python. Every
    later frame is strict: command output is captured by the helper and any
    unframed byte indicates channel corruption.
    """

    _read_magic(stream, resynchronize=resynchronize)
    header = _read_exact(stream, 4)
    (length,) = struct.unpack("!I", header)
    if length == 0:
        raise BrokerProtocolError("broker frames may not be empty")
    if length > max_bytes:
        raise BrokerProtocolError(f"broker frame declares {length} bytes; maximum is {max_bytes}")
    raw = _read_exact(stream, length)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise BrokerProtocolError(f"broker frame is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise BrokerProtocolError("broker frame payload must be a JSON object")
    return payload


def write_frame(stream: BinaryIO, payload: Mapping[str, Any], *, max_bytes: int = MAX_FRAME_BYTES) -> None:
    """Write and flush one validated frame, including partial-write streams."""

    remaining = memoryview(encode_frame(payload, max_bytes=max_bytes))
    while remaining:
        written = stream.write(remaining)
        if not isinstance(written, int) or written <= 0:
            raise BrokerProtocolError("broker stream stopped during a frame write")
        remaining = remaining[written:]
    stream.flush()


def remote_helper_source(
    *,
    max_concurrent: int = DEFAULT_MAX_CONCURRENT_COMMANDS,
    refuse_second_hop: bool = True,
) -> str:
    """Return the auditable remote program used by the persistent SSH session.

    The helper captures command stdout/stderr so those bytes never mix with the
    framing stream. Up to ``max_concurrent`` commands run at once; each result
    frame carries its request id and frames are written whole under one lock,
    so results may return in any order without ever interleaving bytes. A
    bounded response prevents one noisy command from exhausting the local MCP
    process or corrupting the next frame.

    With ``refuse_second_hop`` every command runs with a private directory of
    refusing ``ssh``/``scp``/``sftp``/``slogin``/``sshfs`` stubs first on
    ``PATH``. That catches what a text scan of the command cannot (``\\ssh``,
    scripts and tools that call ssh themselves, rsync to ``host:path``); only an
    absolute ``/usr/bin/ssh`` still gets through. If the stubs cannot be created
    the helper still starts, so a full ``/tmp`` cannot cost a Duo call, and says
    so on stderr (the broker log).
    """

    if (
        isinstance(max_concurrent, bool)
        or not isinstance(max_concurrent, int)
        or not 1 <= max_concurrent <= MAX_CONCURRENT_COMMANDS_LIMIT
    ):
        raise ValueError(f"max_concurrent must be a whole number from 1 to {MAX_CONCURRENT_COMMANDS_LIMIT}")

    # Keep constants literal in the generated program. Importing ``o2mcp`` on
    # the remote host would require a deployment step and could silently select
    # a different package version than the workstation broker.
    return textwrap.dedent(
        f"""\
        import json
        import math
        import os
        import signal
        import struct
        import subprocess
        import sys
        import threading
        import time
        from contextlib import suppress

        PROTOCOL_VERSION = {PROTOCOL_VERSION}
        FRAME_MAGIC = b"O2B1"
        MAX_FRAME_BYTES = {MAX_FRAME_BYTES}
        MAX_COMMAND_BYTES = {MAX_COMMAND_BYTES}
        MAX_REQUEST_ID_BYTES = {MAX_REQUEST_ID_BYTES}
        MAX_TIMEOUT_SECONDS = {MAX_TIMEOUT_SECONDS}
        MAX_STDIN_BYTES = {MAX_STDIN_BYTES}
        MAX_OUTPUT_BYTES = {MAX_OUTPUT_BYTES}
        MAX_CONCURRENT = {max_concurrent}
        REFUSE_SECOND_HOP = {bool(refuse_second_hop)!r}
        SECOND_HOP_PROGRAMS = {SECOND_HOP_PROGRAMS!r}
        SECOND_HOP_STUB = {SECOND_HOP_STUB!r}
        WRITE_LOCK = threading.Lock()
        SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT)

        def read_exact(size):
            chunks = []
            remaining = size
            while remaining:
                chunk = sys.stdin.buffer.read(remaining)
                if not chunk:
                    raise EOFError
                chunks.append(chunk)
                remaining -= len(chunk)
            return b\"\".join(chunks)

        def read_frame():
            marker = read_exact(4)
            if marker != FRAME_MAGIC:
                raise ValueError(\"invalid frame marker\")
            length = struct.unpack(\"!I\", read_exact(4))[0]
            if length <= 0 or length > MAX_FRAME_BYTES:
                raise ValueError(\"invalid frame length\")
            payload = json.loads(read_exact(length).decode(\"utf-8\"))
            if not isinstance(payload, dict):
                raise ValueError(\"frame payload must be an object\")
            return payload

        def write_all(raw):
            remaining = memoryview(raw)
            while remaining:
                written = sys.stdout.buffer.write(remaining)
                if not isinstance(written, int) or written <= 0:
                    raise BrokenPipeError("broker stream stopped during a frame write")
                remaining = remaining[written:]

        def write_frame(payload):
            body = json.dumps(payload, ensure_ascii=False, separators=(\",\", \":\")).encode(\"utf-8\")
            if not body or len(body) > MAX_FRAME_BYTES:
                raise ValueError(\"response frame exceeds protocol limit\")
            # Concurrent commands finish in any order; one lock keeps every
            # frame contiguous on the single stream.
            with WRITE_LOCK:
                write_all(FRAME_MAGIC + struct.pack(\"!I\", len(body)) + body)
                sys.stdout.buffer.flush()

        def install_hop_stubs():
            import atexit
            import shutil
            import tempfile

            try:
                path = tempfile.mkdtemp(prefix=\"o2mcp-nohop-\")
                for name in SECOND_HOP_PROGRAMS:
                    stub = os.path.join(path, name)
                    with open(stub, \"w\") as handle:
                        handle.write(SECOND_HOP_STUB)
                    os.chmod(stub, 0o700)
                os.chmod(path, 0o700)
            except OSError as exc:
                sys.stderr.write(\"o2-mcp helper: second-hop stubs unavailable: \" + str(exc) + \"\\n\")
                sys.stderr.flush()
                return None
            atexit.register(shutil.rmtree, path, True)
            return path

        HOP_STUB_DIR = install_hop_stubs() if REFUSE_SECOND_HOP else None

        def utf8_text_within_limit(value, max_bytes, allow_empty=False):
            if not isinstance(value, str) or (not value and not allow_empty):
                return False
            try:
                return len(value.encode(\"utf-8\")) <= max_bytes
            except UnicodeEncodeError:
                return False

        def command_within_exec_limit(value):
            return utf8_text_within_limit(value, MAX_COMMAND_BYTES)

        def finite_positive_number(value):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                return False
            try:
                return math.isfinite(value) and 0 < value <= MAX_TIMEOUT_SECONDS
            except OverflowError:
                return False

        def drain_bounded(stream, captures, key):
            parts = []
            retained = 0
            truncated = False
            try:
                while True:
                    chunk = stream.read(65536)
                    if not chunk:
                        break
                    room = max(0, MAX_OUTPUT_BYTES - retained)
                    if room:
                        kept = chunk[:room]
                        parts.append(kept)
                        retained += len(kept)
                    if len(chunk) > room:
                        truncated = True
            except OSError:
                pass
            finally:
                with suppress(OSError):
                    stream.close()
                captures[key] = (b\"\".join(parts), truncated)

        def feed_stdin(stream, value):
            try:
                if value is not None:
                    stream.write(value.encode(\"utf-8\"))
                    stream.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                with suppress(OSError):
                    stream.close()

        def kill_process_group(process):
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            if process.poll() is None:
                process.kill()

        def run_bounded(command, stdin_text, timeout):
            # The one SSH session establishes the remote environment. Reusing
            # that environment without login/profile startup prevents a banner
            # or slow profile from contaminating every logical command.
            command_env = os.environ.copy()
            command_env.pop(\"BASH_ENV\", None)
            if HOP_STUB_DIR:
                command_env[\"PATH\"] = HOP_STUB_DIR + os.pathsep + command_env.get(\"PATH\", \"\")
                # rsync finds its remote shell through PATH only when it names a bare program.
                command_env[\"RSYNC_RSH\"] = \"ssh\"
            try:
                process = subprocess.Popen(
                    [\"/bin/bash\", \"--noprofile\", \"--norc\", \"-c\", command],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=command_env,
                    start_new_session=True,
                )
            except OSError as exc:
                # Resource exhaustion or a platform argv limit must fail this
                # logical command, not terminate the one authenticated helper.
                return (
                    126,
                    \"\",
                    \"command could not be started inside persistent O2 broker: \" + str(exc),
                    False,
                    False,
                    False,
                )
            captures = {{}}
            stdout_thread = threading.Thread(
                target=drain_bounded, args=(process.stdout, captures, \"stdout\"), daemon=True
            )
            stderr_thread = threading.Thread(
                target=drain_bounded, args=(process.stderr, captures, \"stderr\"), daemon=True
            )
            stdin_thread = threading.Thread(target=feed_stdin, args=(process.stdin, stdin_text), daemon=True)
            stdout_thread.start()
            stderr_thread.start()
            stdin_thread.start()
            timed_out = False
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                kill_process_group(process)
                process.wait()

            # Correctly detached children redirect these descriptors and let the
            # drains end immediately. A child that accidentally inherits them
            # must not keep the broker hung or make output accumulation unbounded.
            for thread in (stdout_thread, stderr_thread):
                thread.join(timeout=0.5)
            if stdout_thread.is_alive() or stderr_thread.is_alive():
                kill_process_group(process)
                for stream in (process.stdout, process.stderr):
                    with suppress(OSError):
                        os.close(stream.fileno())
                stdout_thread.join(timeout=0.5)
                stderr_thread.join(timeout=0.5)
            stdin_thread.join(timeout=0.5)
            if stdin_thread.is_alive():
                # A descendant may inherit stdin after the command process
                # exits and then never read it. Kill that process group and
                # close the pipe so this request cannot leak one blocked feeder
                # thread plus its full input string for the helper lifetime.
                kill_process_group(process)
                with suppress(OSError, ValueError):
                    os.close(process.stdin.fileno())
                stdin_thread.join(timeout=0.5)

            stdout_raw, stdout_truncated = captures.get(\"stdout\", (b\"\", False))
            stderr_raw, stderr_truncated = captures.get(\"stderr\", (b\"\", False))
            stdout = stdout_raw.decode(\"utf-8\", errors=\"replace\")
            stderr = stderr_raw.decode(\"utf-8\", errors=\"replace\")
            if timed_out:
                stderr += (\"\\n\" if stderr else \"\") + \"command timed out inside persistent O2 broker\"
            return (
                124 if timed_out else process.returncode,
                stdout,
                stderr,
                timed_out,
                stdout_truncated,
                stderr_truncated,
            )

        def serve_one(request_id, command, stdin_text, timeout):
            with SLOTS:
                started = time.monotonic()
                returncode, stdout, stderr, timed_out, stdout_truncated, stderr_truncated = run_bounded(
                    command, stdin_text, timeout
                )
                duration = time.monotonic() - started
            response = {{
                "type": "result",
                "id": request_id,
                "returncode": returncode,
                "stdout": stdout,
                "stderr": stderr,
                "timed_out": timed_out,
                "duration_seconds": duration,
                "stdout_truncated": stdout_truncated,
                "stderr_truncated": stderr_truncated,
            }}
            try:
                write_frame(response)
            except (OSError, ValueError):
                # The stream is gone; the reading loop sees EOF and exits.
                pass

        write_frame({{"type": "hello", "protocol": PROTOCOL_VERSION}})
        while True:
            try:
                request = read_frame()
            except EOFError:
                break
            request_id = request.get(\"id\")
            valid_request_id = utf8_text_within_limit(request_id, MAX_REQUEST_ID_BYTES)
            expected_keys = {{\"type\", \"protocol\", \"id\", \"command\", \"timeout_seconds\", \"stdin\"}}
            if set(request) != expected_keys or request.get(\"type\") != \"exec\" or not valid_request_id:
                write_frame({{"type": "error", "id": None, "error": "invalid_request"}})
                continue
            command = request.get(\"command\")
            timeout = request.get(\"timeout_seconds\")
            stdin_text = request.get(\"stdin\")
            valid_timeout = timeout is None or finite_positive_number(timeout)
            valid_command = command_within_exec_limit(command)
            valid_stdin = (
                stdin_text is None
                or utf8_text_within_limit(stdin_text, MAX_STDIN_BYTES, allow_empty=True)
            )
            if not valid_command or not valid_timeout or not valid_stdin:
                write_frame({{"type": "error", "id": request_id, "error": "invalid_request"}})
                continue
            worker = threading.Thread(
                target=serve_one,
                args=(request_id, command, stdin_text, None if timeout is None else float(timeout)),
                daemon=True,
            )
            worker.start()
        """
    )
