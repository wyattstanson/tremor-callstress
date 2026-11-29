"""What changes when this service faces the internet.

Locally the platform is a single-user research tool and every route is fair
game. Published, two of its properties become liabilities.

UNPAID COMPUTE. /api/transcribe and the live-listen routes run Whisper on
whatever arrives. There is no auth, the upload cap is 200 MB, and a chunk of
PCM costs CPU on arrival. Public, that is a stranger's button for spending
the host's money. In public mode those routes refuse rather than being
quietly removed, so a client that calls one is told why instead of getting a
404 it has to guess at.

UNPAID UPSTREAM. The market routes read yfinance, which rate-limits
aggressively and bans on abuse. One visitor polling five-minute bars every
fifteen seconds is the design; two hundred visitors doing it is a ban for
everybody, including the study. In public mode the responses are cached for
a window shorter than the client's own poll, so the hundredth visitor in a
quarter-minute costs nothing upstream and still sees current data.

Deliberately not here: a rate limiter per IP. Behind a platform proxy the
remote address is the proxy's unless the forwarded headers are trusted, and
trusting them without knowing the deployment is how a limiter becomes
bypassable with one header. The cache is what actually bounds the upstream
cost, and the expensive routes are off.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Hashable

#: Seconds a cached response stays fresh, by route family. Each is shorter
#: than the client's own poll for that data, so caching never makes the page
#: staler than it would have been.
INTRADAY_TTL = 10.0
TAPE_TTL = 60.0
CANDLE_TTL = 600.0
PANEL_TTL = 60.0

#: Env var that turns all of this on. Anything other than "1" is off: a
#: half-recognised value like "false" must not read as enabled.
PUBLIC_ENV = "TREMOR_PUBLIC"


def is_public(env: dict[str, str] | None = None) -> bool:
    """Whether this process is serving the public build."""
    source = os.environ if env is None else env
    return source.get(PUBLIC_ENV, "") == "1"


#: Said to a client that calls a route the public build does not serve.
DISABLED_DETAIL = (
    "This route is disabled on the public deployment. Transcription runs "
    "Whisper locally and is not offered to anonymous callers. Run the "
    "platform yourself (python scripts/run_platform.py) for the full tool."
)


@dataclass(frozen=True)
class Entry:
    value: Any
    expires_at: float


class TTLCache:
    """A tiny time-boxed cache, safe to share across request threads.

    FastAPI runs sync endpoints in a worker thread pool, so this is touched
    concurrently; the lock is not decoration. The clock is injectable
    because a cache tested with sleeps is a slow test that still cannot
    assert the boundary.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._entries: dict[Hashable, Entry] = {}
        self._lock = threading.Lock()
        self._clock = clock
        self.hits = 0
        self.misses = 0

    def get_or_call(self, key: Hashable, ttl: float, produce: Callable[[], Any]) -> Any:
        """Cached value for `key`, or the result of `produce()` stored for `ttl`.

        `produce` runs outside the lock. Holding it across a network call to
        Yahoo would serialise every request behind the slowest one, which is
        a worse failure than two callers occasionally doing the same fetch.
        """
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.expires_at > now:
                self.hits += 1
                return entry.value
        self.misses += 1
        value = produce()
        with self._lock:
            self._entries[key] = Entry(value, self._clock() + ttl)
        return value

    def invalidate(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def purge(self) -> int:
        """Drop expired entries. Returns how many went.

        Keys are bounded by the ticker list in practice, but a caller can
        ask for any symbol, so the dict is swept rather than trusted to stay
        small.
        """
        now = self._clock()
        with self._lock:
            dead = [k for k, e in self._entries.items() if e.expires_at <= now]
            for key in dead:
                del self._entries[key]
        return len(dead)


#: Route prefixes the public build does not serve. Matched on the path, so a
#: session id or any other suffix is covered without listing it.
DISABLED_PREFIXES = ("/api/transcribe", "/api/listen", "/ws/transcribe")


def is_disabled_path(path: str) -> bool:
    """Whether the public build refuses this path.

    Checked in middleware rather than inside each handler, for two reasons
    found by probing the running service. FastAPI validates an endpoint's
    parameters before its body runs, so a guard on the first line of
    /api/transcribe returned 422 for a missing file instead of saying the
    route was disabled — the caller learned the wrong thing. And a guard
    that runs after validation has already let the request body be read,
    which for a 200 MB upload is the cost the refusal exists to avoid.

    Matching is on a path boundary, so /api/listen covers
    /api/listen/<id>/chunk while a future /api/listening would not be
    swept up by accident.
    """
    for prefix in DISABLED_PREFIXES:
        if path == prefix or path.startswith(prefix + "/"):
            return True
    return False
