"""HTTP contract for the candle, tape and microphone routes.

Separate from test_platform_api.py so that file stays about the property it
was written to defend — no route turns a return into a score — while this one
covers the display and capture surface added for the terminal.

Nothing here loads Whisper or touches the network. The study fixture is
borrowed rather than rebuilt: pytest puts tests/ on sys.path, and a second
copy of that CSV writer would drift from the first.
"""
from __future__ import annotations

import struct

import numpy as np
import pandas as pd
import pytest

from test_platform_api import _write_study  # noqa: E402  (tests/ is on sys.path)


class _StubMarket:
    """Enough of the market connector for the routes, with no network."""

    def __init__(self) -> None:
        idx = pd.date_range("2026-11-20 09:30", periods=4, freq="5min")
        self.frame = pd.DataFrame(
            {
                "open": np.array([10.0, 11.0, 12.0, 13.0]),
                "high": np.array([11.0, 12.0, 13.0, 14.0]),
                "low": np.array([9.0, 10.0, 11.0, 12.0]),
                "close": np.array([10.5, 11.5, 12.5, 13.5]),
                "volume": np.array([100.0, 200.0, 300.0, 400.0]),
            },
            index=idx,
        )

    def daily_candles(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        if symbol == "BOOM":
            raise RuntimeError("yahoo said no")
        return self.frame

    def intraday_candles(self, symbol: str, interval: str = "5m", period: str = "1d"):
        if interval == "1d":
            raise ValueError("interval '1d' is not intraday; use daily_candles()")
        return self.frame


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from platform_api import api

    monkeypatch.setattr(api, "OUT_DIR", _write_study(tmp_path))
    return TestClient(api.app)


@pytest.fixture
def market_client(client, monkeypatch):
    import callstress.connectors as conn

    class Bundle:
        market = _StubMarket()

    monkeypatch.setattr(conn, "build_connectors", lambda settings: Bundle())
    return client


class TestCandleRoutes:
    def test_daily_candles_are_served_with_ohlcv(self, market_client):
        r = market_client.get("/api/candles/AAPL?start=2026-11-01&end=2026-11-20")
        assert r.status_code == 200
        body = r.json()
        assert body["ticker"] == "AAPL" and body["interval"] == "1d"
        assert set(body["candles"][0]) == {"t", "o", "h", "l", "c", "v"}

    def test_a_broken_symbol_is_a_502_not_a_stack_trace(self, market_client):
        r = market_client.get("/api/candles/BOOM?start=2026-11-01&end=2026-11-20")
        assert r.status_code == 502
        assert "unavailable" in r.json()["detail"]

    def test_intraday_reports_liveness_from_the_data(self, market_client):
        r = market_client.get("/api/intraday/AAPL")
        assert r.status_code == 200
        body = r.json()
        assert body["interval"] == "5m"
        assert body["last_bar_at"].startswith("2026-11-20T09:45")
        assert body["live"] is False, "a bar from a past session is not live"
        assert body["age_seconds"] > 0

    def test_a_daily_interval_on_the_intraday_route_is_a_400(self, market_client):
        assert market_client.get("/api/intraday/AAPL?interval=1d").status_code == 400

    def test_the_tape_covers_every_issuer_in_the_panel(self, market_client):
        r = market_client.get("/api/tape")
        assert r.status_code == 200
        assert {q["ticker"] for q in r.json()["quotes"]} == {"AAA", "BBB", "CCC"}

    def test_the_tape_is_a_503_when_there_is_no_study(self, market_client, monkeypatch, tmp_path):
        from platform_api import api

        monkeypatch.setattr(api, "OUT_DIR", tmp_path / "nothing")
        assert market_client.get("/api/tape").status_code == 503


class TestListenRoutes:
    """The transcription is stubbed: these assert the session lifecycle and
    the refusals, not the model."""

    @pytest.fixture
    def quiet_asr(self, monkeypatch):
        from platform_api import api

        monkeypatch.setattr(
            api.service,
            "transcribe_samples",
            lambda samples, settings, label="live": {"text": "hello"},
        )

    @staticmethod
    def _pcm(seconds: float, value: int = 800) -> bytes:
        n = int(16_000 * seconds)
        return struct.pack(f"<{n}h", *([value] * n))

    def test_start_tells_the_client_the_exact_format_to_send(self, client):
        body = client.post("/api/listen/start").json()
        assert body["sample_rate"] == 16_000
        assert body["format"] == "pcm_s16le_mono"
        assert body["chunk_seconds"] > 0
        assert len(body["session_id"]) > 16

    def test_a_chunk_comes_back_with_text_and_acoustics(self, client, quiet_asr):
        sid = client.post("/api/listen/start").json()["session_id"]
        r = client.post(f"/api/listen/{sid}/chunk", content=self._pcm(1.0))
        assert r.status_code == 200
        body = r.json()
        assert body["text"] == "hello"
        assert body["elapsed_s"] == pytest.approx(1.0, abs=0.01)
        assert body["acoustics"]["level_dbfs"] < 0

    def test_a_chunk_too_short_to_hold_a_word_skips_the_model(self, client, monkeypatch):
        from platform_api import api

        def boom(*a, **k):
            raise AssertionError("the model must not run on a 20ms chunk")

        monkeypatch.setattr(api.service, "transcribe_samples", boom)
        sid = client.post("/api/listen/start").json()["session_id"]
        r = client.post(f"/api/listen/{sid}/chunk", content=self._pcm(0.02))
        assert r.status_code == 200 and r.json()["text"] == ""

    def test_a_failing_chunk_reports_it_without_ending_the_session(self, client, monkeypatch):
        from platform_api import api

        def explode(*a, **k):
            raise RuntimeError("model fell over")

        monkeypatch.setattr(api.service, "transcribe_samples", explode)
        sid = client.post("/api/listen/start").json()["session_id"]
        r = client.post(f"/api/listen/{sid}/chunk", content=self._pcm(1.0))
        assert r.status_code == 200
        assert "model fell over" in r.json()["error"]
        assert client.post(f"/api/listen/{sid}/chunk", content=self._pcm(1.0)).status_code == 200

    def test_an_unknown_session_is_a_404(self, client):
        assert client.post("/api/listen/nosuch/chunk", content=b"\x00\x00").status_code == 404
        assert client.post("/api/listen/nosuch/stop").status_code == 404

    def test_an_oversized_chunk_is_refused_before_it_is_buffered(self, client):
        from platform_api import api

        sid = client.post("/api/listen/start").json()["session_id"]
        r = client.post(
            f"/api/listen/{sid}/chunk", content=b"\x00" * (api.MAX_CHUNK_BYTES + 2)
        )
        assert r.status_code == 413

    def test_stop_returns_the_whole_recording_and_frees_it(self, client, quiet_asr):
        from platform_api import api, live

        sid = client.post("/api/listen/start").json()["session_id"]
        client.post(f"/api/listen/{sid}/chunk", content=self._pcm(1.0))
        body = client.post(f"/api/listen/{sid}/stop").json()
        assert body["duration_s"] == pytest.approx(1.0, abs=0.01)
        assert body["acoustics"]["seconds"] == pytest.approx(1.0, abs=0.01)
        with pytest.raises(live.LiveSessionError):
            api.LIVE.get(sid)

    def test_stop_says_plainly_that_this_is_not_a_stress_score(self, client):
        """The number this platform exists to produce cannot be computed from
        a microphone, and the response has to say so rather than imply it."""
        sid = client.post("/api/listen/start").json()["session_id"]
        note = client.post(f"/api/listen/{sid}/stop").json()["note"]
        assert "within-call" in note and "score" in note

    def test_no_live_response_carries_anything_called_a_score(self, client, quiet_asr):
        sid = client.post("/api/listen/start").json()["session_id"]
        body = client.post(f"/api/listen/{sid}/chunk", content=self._pcm(0.6)).json()
        flat = str(body).lower()
        assert "stress" not in flat
        assert "composite" not in flat
