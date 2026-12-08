"""Client conformance: the clients' own libraries, at the
versions in requirements.txt, against the built server on the fake backend.

    cargo build -p voxasr-server --features fake --locked
    python3 -m venv .venv && .venv/bin/pip install -r tools/conformance/requirements.txt
    VOXASR_BIN=target/debug/voxasr .venv/bin/python -m pytest tools/conformance

The fake backend emits one token per 80 ms encoder frame that has sound,
cycling through "hello world.", and none on silence.
"""

import math
import os
import queue
import signal
import socket
import struct
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import pytest


@dataclass
class Server:
    host: str
    port: int
    secure: bool
    cert: Path | None
    # Riva's gRPC API.
    grpc_port: int

    def url(self, scheme: str) -> str:
        """`ws`, `wss`, `http` or `https` with this server's address."""
        return f"{scheme}://{self.host}:{self.port}"


def tone_then_silence(rate: int, seconds: float, silence: float | None = None) -> bytes:
    """`seconds` of a 440 Hz tone, then `silence` seconds of silence (as long
    as the tone when not given), linear16."""
    n = int(rate * seconds)
    quiet = n if silence is None else int(rate * silence)
    tone = (int(0.3 * 32767 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(n))
    return struct.pack(f"<{n}h", *tone) + bytes(2 * quiet)


def chunks(pcm: bytes, rate: int, ms: int = 20) -> list[bytes]:
    size = 2 * rate * ms // 1000
    return [pcm[i : i + size] for i in range(0, len(pcm), size)]


def _free_port() -> int:
    """A port no one listens on now: gRPC's port 0 turns it off, so the test picks one."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _start(binary: Path, work: Path, extra: list[str], secure: bool, cert: Path | None):
    package = work / "package"
    package.mkdir()
    subprocess.run([binary, "fake-package", package], check=True, timeout=60)
    return _serve(binary, ["--fake", "--model", str(package), *extra], secure, cert, 30)


def _serve(binary: Path, args: list[str], secure: bool, cert: Path | None, quiet_s: int):
    """`voxasr serve` with `args`, until it is ready; it may log nothing for `quiet_s`."""
    grpc_port = _free_port()
    proc = subprocess.Popen(
        [binary, "serve", "--host", "127.0.0.1", "--port", "0",
         "--grpc-port", str(grpc_port), "--drain-timeout-ms", "500", *args],
        stderr=subprocess.PIPE, text=True, start_new_session=True,
    )
    lines: queue.Queue[str | None] = queue.Queue()
    log: list[str] = []

    def pump():
        for line in proc.stderr:
            log.append(line)
            lines.put(line)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    while True:
        try:
            line = lines.get(timeout=quiet_s)
        except queue.Empty:
            proc.kill()
            raise RuntimeError(f"the server logged nothing for {quiet_s} s:\n" + "".join(log))
        if line is None:
            raise RuntimeError(f"the server exited {proc.wait()} before it was ready:\n" + "".join(log))
        if " ready " in line and "addr=" in line:
            port = int(line.split("addr=")[1].split()[0].rsplit(":", 1)[1])
            assert f"grpc=127.0.0.1:{grpc_port}" in line, line
            break
    # Clients connect by name, as a certificate names its host.
    return proc, log, Server("localhost", port, secure, cert, grpc_port)


def _stop(proc: subprocess.Popen, log: list[str]):
    proc.send_signal(signal.SIGTERM)
    try:
        code = proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        raise
    assert code == 0, f"the server exited {code}:\n" + "".join(log)


@pytest.fixture(scope="session")
def binary() -> Path:
    path = os.environ.get("VOXASR_BIN")
    if not path:
        pytest.fail("VOXASR_BIN names the voxasr binary built with --features fake")
    return Path(path).resolve()


@pytest.fixture(scope="session")
def server(binary, tmp_path_factory):
    work = tmp_path_factory.mktemp("plain")
    proc, log, s = _start(binary, work, ["--lookahead", "160,560"], False, None)
    yield s
    _stop(proc, log)


@pytest.fixture(scope="session")
def flux_server(binary, tmp_path_factory):
    """For /v2/listen: the level detector, which hears the tone as speech."""
    work = tmp_path_factory.mktemp("flux")
    proc, log, s = _start(binary, work, ["--fake-level-vad"], False, None)
    yield s
    _stop(proc, log)


@pytest.fixture(scope="session")
def realtime_server(binary, tmp_path_factory):
    """For Realtime clients that wait for the server to close: a short idle timeout."""
    work = tmp_path_factory.mktemp("realtime")
    proc, log, s = _start(binary, work, ["--lookahead", "160,560", "--idle-timeout-ms", "2000"], False, None)
    yield s
    _stop(proc, log)


@pytest.fixture(scope="session")
def tls_server(binary, tmp_path_factory):
    work = tmp_path_factory.mktemp("tls")
    cert, key = work / "cert.pem", work / "key.pem"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256", "-nodes",
         "-keyout", key, "-out", cert, "-days", "1", "-subj", "/CN=localhost",
         "-addext", "subjectAltName=DNS:localhost"],
        check=True, capture_output=True, timeout=60,
    )
    proc, log, s = _start(binary, work, ["--tls-cert", str(cert), "--tls-key", str(key)], True, cert)
    yield s
    _stop(proc, log)


@pytest.fixture(scope="session")
def release_3_5(binary, tmp_path_factory):
    """A server of the multilingual release on a card, at its default `auto`:
    VOXASR_RELEASE_3_5 names the release's directory, VOXASR_BIN a binary
    that serves it on the card, and VOXASR_CACHE the cache it builds into."""
    release = os.environ.get("VOXASR_RELEASE_3_5")
    if not release:
        pytest.skip("VOXASR_RELEASE_3_5 is unset: the multilingual release runs on a card")
    cache = os.environ.get("VOXASR_CACHE") or str(tmp_path_factory.mktemp("cache"))
    proc, log, s = _serve(binary, ["--model", release, "--cache", cache], False, None, 600)
    yield s
    _stop(proc, log)
