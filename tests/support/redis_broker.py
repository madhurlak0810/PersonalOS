"""A Redis for the transport tests, which they can kill and bring back.

`redis_broker()` returns the best broker this machine has, once per session:

1. `TEST_REDIS_URL`, a Redis someone else runs. Tests that need to kill the
   broker are skipped against it: it is not ours to kill.
2. A `redis-server` on `PATH`, started here on a free loopback port with a
   password, an append-only file and `appendfsync always` -- the settings the
   compose service runs with. `kill()` is a `SIGKILL`; `restart()` starts the
   same server over the same data directory, so whatever it acknowledged
   before it died has to come back. CI installs one.
3. `fakeredis` (with `lupa`, for the scripts), in-process. `kill()` makes every
   connection fail until `restart()`; the data stays, as a durable broker's
   would. Good enough to show an outage loses nothing; not a crash test.

Otherwise the test is skipped. Every test takes its own key prefix
(`unique_prefix`), so they share one server without seeing each other.
"""

import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

import pytest


class RedisBroker:
    """One Redis the tests talk to, and how (if at all) they can take it down."""

    #: "url", "server" or "fake".
    kind: str = ""
    #: True when `kill()` and `restart()` are a real process dying and coming back.
    crashes_for_real: bool = False
    #: True between a `kill()` and the `restart()` after it.
    down: bool = False

    def ensure_up(self) -> None:
        """Bring the broker back if a test left it down."""
        if self.down:
            self.restart()

    def client(self):
        """A new client connection to this broker."""
        raise NotImplementedError

    def kill(self) -> None:
        """Take the broker down: nothing can reach it until `restart()`."""
        pytest.skip(f"a {self.kind} broker cannot be killed by the tests")

    def restart(self) -> None:
        """Bring the broker back with whatever it had made durable."""
        pytest.skip(f"a {self.kind} broker cannot be restarted by the tests")


class UrlBroker(RedisBroker):
    """A Redis at `TEST_REDIS_URL`."""

    kind = "url"

    def __init__(self, url: str):
        self.url = url

    def client(self):
        import redis

        return redis.Redis.from_url(self.url, socket_timeout=5, socket_connect_timeout=2)


class ServerBroker(RedisBroker):
    """A `redis-server` this process started, and may kill."""

    kind = "server"
    crashes_for_real = True

    def __init__(self, binary: str):
        self.binary = binary
        self.directory = Path(tempfile.mkdtemp(prefix="personalos-redis-"))
        self.password = secrets.token_hex(16)
        self.port = _free_port()
        self.process: subprocess.Popen | None = None
        self.start()

    def start(self) -> None:
        self.process = subprocess.Popen(
            [
                self.binary,
                "--port", str(self.port),
                "--bind", "127.0.0.1",
                "--dir", str(self.directory),
                "--appendonly", "yes",
                "--appendfsync", "always",
                "--save", "",
                "--requirepass", self.password,
                "--protected-mode", "yes",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )  # fmt: skip
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                if self.client().ping():
                    return
            except Exception:
                time.sleep(0.05)
        raise RuntimeError(f"redis-server on port {self.port} did not come up")

    def client(self):
        import redis

        return redis.Redis(
            host="127.0.0.1",
            port=self.port,
            password=self.password,
            socket_timeout=5,
            socket_connect_timeout=1,
        )

    def kill(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.wait(timeout=10)
            self.process = None
        self.down = True

    def restart(self) -> None:
        self.kill()
        self.start()
        self.down = False

    def close(self) -> None:
        self.kill()
        shutil.rmtree(self.directory, ignore_errors=True)


class FakeBroker(RedisBroker):
    """`fakeredis`, in this process."""

    kind = "fake"

    def __init__(self):
        import fakeredis

        self.server = fakeredis.FakeServer()

    def client(self):
        import fakeredis

        return fakeredis.FakeRedis(server=self.server)

    def kill(self) -> None:
        self.server.connected = False
        self.down = True

    def restart(self) -> None:
        self.server.connected = True
        self.down = False


_broker: RedisBroker | None = None


def redis_broker() -> RedisBroker:
    """The session's broker (see the module docstring), or skip the test."""
    global _broker
    if _broker is not None:
        return _broker
    try:
        import redis  # noqa: F401
    except ImportError:
        pytest.skip("the redis client is not installed")
    url = os.environ.get("TEST_REDIS_URL", "").strip()
    if url:
        _broker = UrlBroker(url)
    elif binary := shutil.which("redis-server"):
        _broker = ServerBroker(binary)
    else:
        try:
            import fakeredis  # noqa: F401
            import lupa  # noqa: F401
        except ImportError:
            pytest.skip("no Redis: set TEST_REDIS_URL, install redis-server, or fakeredis[lua]")
        _broker = FakeBroker()
    return _broker


def close_redis_broker() -> None:
    """Stop a server this session started."""
    global _broker
    if isinstance(_broker, ServerBroker):
        _broker.close()
    _broker = None


def unique_prefix() -> str:
    """A key prefix no other test uses, hash-tagged like the transport's default."""
    return "{test:" + uuid4().hex[:12] + "}"


def drop_prefix(client, prefix: str) -> None:
    """Delete every key under `prefix`."""
    try:
        keys = list(client.scan_iter(match=prefix.replace("{", "[{]").replace("}", "[}]") + "*"))
        if keys:
            client.delete(*keys)
    except Exception:
        pass


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


__all__ = [
    "RedisBroker",
    "close_redis_broker",
    "drop_prefix",
    "redis_broker",
    "unique_prefix",
]
