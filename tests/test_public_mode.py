"""What the hosted build refuses, and what it caches.

Two properties worth a test rather than a careful reading.

THE REFUSAL HAPPENS BEFORE THE BODY. A guard on the first line of an
endpoint is too late: FastAPI validates parameters first, so probing
/api/transcribe without a file returned 422 instead of saying the route was
disabled, and a probe *with* a 200 MB file would have uploaded all of it
before being turned away. The refusal is middleware now, and these tests
pin the path matching it depends on.

THE CACHE BOUNDS THE UPSTREAM COST. yfinance rate-limits and bans. One
visitor polling five-minute bars every fifteen seconds is the design; two
hundred doing it is a ban for everyone, the study included. The TTL is what
makes the hundredth visitor in a quarter-minute free, so its expiry
behaviour is tested against an injected clock rather than a sleep.
"""
from __future__ import annotations

import pytest

from platform_api import public


class TestIsPublic:
    def test_the_flag_is_off_by_default(self):
        assert public.is_public({}) is False

    def test_exactly_one_turns_it_on(self):
        assert public.is_public({public.PUBLIC_ENV: "1"}) is True

    @pytest.mark.parametrize("value", ["", "0", "true", "True", "yes", "on", " 1"])
    def test_everything_else_is_off(self, value):
        """A half-recognised value must not read as enabled: 'false' turning
        the public build on would be the worst possible direction to fail."""
        assert public.is_public({public.PUBLIC_ENV: value}) is False


class TestDisabledPaths:
    @pytest.mark.parametrize(
        "path",
        [
            "/api/transcribe",
            "/api/listen",
            "/api/listen/start",
            "/api/listen/abc123/chunk",
            "/api/listen/abc123/stop",
            "/ws/transcribe",
        ],
    )
    def test_the_compute_spending_routes_are_refused(self, path):
        assert public.is_disabled_path(path) is True

    @pytest.mark.parametrize(
        "path",
        ["/api/panel", "/api/tape", "/api/candles/AAPL", "/api/intraday/AAPL", "/", "/icon.svg"],
    )
    def test_the_read_only_routes_are_not(self, path):
        assert public.is_disabled_path(path) is False

    def test_matching_is_on_a_path_boundary(self):
        """A prefix test without the boundary would also swallow a future
        /api/listening or /api/transcribers."""
        assert public.is_disabled_path("/api/listening") is False
        assert public.is_disabled_path("/api/transcribe-status") is False
        assert public.is_disabled_path("/api/listen/x") is True


class TestTTLCache:
    class Clock:
        def __init__(self) -> None:
            self.now = 1000.0

        def __call__(self) -> float:
            return self.now

    def test_the_first_call_produces_and_the_second_does_not(self):
        clock = self.Clock()
        cache = public.TTLCache(clock)
        calls = {"n": 0}

        def produce():
            calls["n"] += 1
            return calls["n"]

        assert cache.get_or_call("k", 10, produce) == 1
        assert cache.get_or_call("k", 10, produce) == 1
        assert calls["n"] == 1

    def test_the_value_expires_at_the_ttl(self):
        clock = self.Clock()
        cache = public.TTLCache(clock)
        cache.get_or_call("k", 10, lambda: "first")
        clock.now += 9.9
        assert cache.get_or_call("k", 10, lambda: "second") == "first"
        clock.now += 0.2
        assert cache.get_or_call("k", 10, lambda: "second") == "second"

    def test_different_keys_do_not_share(self):
        cache = public.TTLCache(self.Clock())
        assert cache.get_or_call("a", 10, lambda: 1) == 1
        assert cache.get_or_call("b", 10, lambda: 2) == 2

    def test_hits_and_misses_are_counted(self):
        cache = public.TTLCache(self.Clock())
        cache.get_or_call("k", 10, lambda: 1)
        cache.get_or_call("k", 10, lambda: 1)
        cache.get_or_call("k", 10, lambda: 1)
        assert (cache.misses, cache.hits) == (1, 2)

    def test_a_raising_producer_caches_nothing(self):
        """Caching a failure would serve the error for the whole TTL."""
        cache = public.TTLCache(self.Clock())
        with pytest.raises(RuntimeError):
            cache.get_or_call("k", 10, lambda: (_ for _ in ()).throw(RuntimeError("yahoo")))
        assert len(cache) == 0
        assert cache.get_or_call("k", 10, lambda: "recovered") == "recovered"

    def test_purge_drops_only_what_expired(self):
        clock = self.Clock()
        cache = public.TTLCache(clock)
        cache.get_or_call("short", 5, lambda: 1)
        cache.get_or_call("long", 100, lambda: 2)
        clock.now += 10
        assert cache.purge() == 1
        assert len(cache) == 1

    def test_invalidate_empties_it(self):
        cache = public.TTLCache(self.Clock())
        cache.get_or_call("k", 10, lambda: 1)
        cache.invalidate()
        assert len(cache) == 0

    def test_it_survives_concurrent_use(self):
        """FastAPI runs sync endpoints in a thread pool, so this dict is
        touched from several threads at once."""
        import threading

        cache = public.TTLCache()
        errors: list[BaseException] = []

        def hammer(n: int) -> None:
            try:
                for i in range(200):
                    cache.get_or_call(f"k{i % 7}", 60, lambda: n)
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                errors.append(exc)

        threads = [threading.Thread(target=hammer, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert len(cache) == 7


class TestTheTtlsAreShorterThanTheClientPoll:
    """A cache window longer than the client's own poll would make the page
    staler than it would have been without caching."""

    def test_intraday(self):
        # MarketView polls intraday every 15s.
        assert public.INTRADAY_TTL < 15

    def test_tape(self):
        # MarketView polls the tape every 90s.
        assert public.TAPE_TTL < 90
