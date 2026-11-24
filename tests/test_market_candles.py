"""OHLCV candles: yfinance normalisation, caching, and the display routes.

No network. yfinance's actual responses are replayed as frames, because the
shape is the thing that breaks: a single-ticker download sometimes has flat
columns and sometimes a MultiIndex, depending on the version, and the study
already carries a scar from that for close-only series.

These are all display paths. The guard that matters most is the one in
TestNothingHereReachesTheScore: candles exist so a reader can see a session,
and nothing about them may ever reach a feature frame.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from callstress.connectors.base import MarketDataError
from callstress.connectors.market import YFinanceMarketData
from platform_api import service


def _raw(n: int = 3, *, multi: bool = False, tz: str | None = None) -> pd.DataFrame:
    idx = pd.date_range("2026-11-16 09:30", periods=n, freq="D", tz=tz)
    data = {
        "Open": np.arange(100.0, 100.0 + n),
        "High": np.arange(103.0, 103.0 + n),
        "Low": np.arange(99.0, 99.0 + n),
        "Close": np.arange(102.0, 102.0 + n),
        "Volume": np.arange(1000.0, 1000.0 + n),
    }
    frame = pd.DataFrame(data, index=idx)
    if multi:
        frame.columns = pd.MultiIndex.from_product([frame.columns, ["AAPL"]])
    return frame


class TestNormalisation:
    def test_flat_columns_come_through_as_ohlcv(self):
        out = YFinanceMarketData._normalize_ohlc(_raw(), "AAPL")
        assert list(out.columns) == ["open", "high", "low", "close", "volume"]
        assert len(out) == 3

    def test_a_multiindex_download_gives_the_same_frame(self):
        """Single-ticker downloads come back either way depending on the
        yfinance version; the rest of the code must not be able to tell."""
        flat = YFinanceMarketData._normalize_ohlc(_raw(), "AAPL")
        multi = YFinanceMarketData._normalize_ohlc(_raw(multi=True), "AAPL")
        pd.testing.assert_frame_equal(flat, multi)

    def test_an_empty_download_is_an_empty_frame_not_a_crash(self):
        out = YFinanceMarketData._normalize_ohlc(pd.DataFrame(), "AAPL")
        assert out.empty and list(out.columns) == ["open", "high", "low", "close", "volume"]

    def test_a_frame_missing_a_price_column_is_rejected_as_empty(self):
        """Half a candle is worse than none: it would draw a body with no
        wick and look like a real session."""
        raw = _raw().drop(columns=["Low"])
        assert YFinanceMarketData._normalize_ohlc(raw, "AAPL").empty

    def test_daily_bars_are_floored_to_midnight_so_a_date_key_matches(self):
        out = YFinanceMarketData._normalize_ohlc(_raw(), "AAPL")
        assert all(ts.hour == 0 and ts.minute == 0 for ts in out.index)

    def test_intraday_bars_keep_their_clock(self):
        out = YFinanceMarketData._normalize_ohlc(_raw(), "AAPL", floor_to_day=False)
        assert out.index[0].hour == 9 and out.index[0].minute == 30

    def test_a_timezone_is_converted_to_new_york_not_dropped(self):
        """Dropping tzinfo on a UTC index would move every intraday bar by
        five hours and put the open before breakfast."""
        out = YFinanceMarketData._normalize_ohlc(
            _raw(tz="UTC"), "AAPL", floor_to_day=False
        )
        assert out.index.tz is None
        assert out.index[0].hour == 4, "09:30 UTC is 04:30 in New York"

    def test_duplicate_timestamps_keep_the_last(self):
        raw = pd.concat([_raw(1), _raw(1)])
        raw.iloc[1, raw.columns.get_loc("Close")] = 999.0
        out = YFinanceMarketData._normalize_ohlc(raw, "AAPL")
        assert len(out) == 1 and out["close"].iloc[0] == 999.0

    def test_rows_come_back_in_time_order(self):
        out = YFinanceMarketData._normalize_ohlc(_raw().iloc[::-1], "AAPL")
        assert out.index.is_monotonic_increasing

    def test_a_bar_with_no_price_is_dropped(self):
        raw = _raw()
        raw.iloc[1, raw.columns.get_loc("Close")] = np.nan
        assert len(YFinanceMarketData._normalize_ohlc(raw, "AAPL")) == 2

    def test_volume_stays_float_so_a_missing_bar_can_be_nan(self):
        raw = _raw()
        raw.iloc[1, raw.columns.get_loc("Volume")] = np.nan
        out = YFinanceMarketData._normalize_ohlc(raw, "AAPL")
        assert len(out) == 3, "a missing volume is not a missing session"
        assert np.isnan(out["volume"].iloc[1])


class TestCaching:
    def test_a_fetched_series_is_served_from_cache_the_second_time(self, tmp_path, monkeypatch):
        m = YFinanceMarketData(cache_root=str(tmp_path))
        calls = {"n": 0}

        def fake(symbol, **kwargs):
            calls["n"] += 1
            return _raw()

        monkeypatch.setattr(m, "_download", fake)
        first = m.daily_candles("AAPL", "2026-11-16", "2026-11-18")
        second = m.daily_candles("AAPL", "2026-11-16", "2026-11-18")
        assert calls["n"] == 1, "the second call hit the network"
        pd.testing.assert_frame_equal(first, second)

    def test_a_close_only_cache_does_not_satisfy_a_candle_request(self, tmp_path, monkeypatch):
        """daily_closes writes a one-column file. Sharing a filename would
        hand back a frame with no open, high or low and no error."""
        m = YFinanceMarketData(cache_root=str(tmp_path))
        closes = pd.Series([1.0, 2.0], index=pd.date_range("2026-11-16", periods=2), name="close")
        closes.to_frame("close").to_csv(m._cache_path("AAPL", "2026-11-16", "2026-11-17"))

        monkeypatch.setattr(m, "_download", lambda symbol, **kw: _raw(2))
        out = m.daily_candles("AAPL", "2026-11-16", "2026-11-17")
        assert "open" in out.columns

    def test_an_unreadable_cache_is_discarded_rather_than_raising(self, tmp_path, monkeypatch):
        m = YFinanceMarketData(cache_root=str(tmp_path))
        bad = m.dir / "AAPL_2026-11-16_2026-11-18_ohlc.csv"
        bad.write_text("not,a,frame\n\x00\x01", encoding="utf-8")
        monkeypatch.setattr(m, "_download", lambda symbol, **kw: _raw())
        assert len(m.daily_candles("AAPL", "2026-11-16", "2026-11-18")) == 3

    def test_an_empty_download_raises_rather_than_returning_nothing(self, tmp_path, monkeypatch):
        """Yahoo answers a bad ticker with an empty frame, not an error.
        Letting that through puts 'no effect' into whatever reads it."""
        m = YFinanceMarketData(cache_root=str(tmp_path))
        monkeypatch.setattr(m, "_download", lambda symbol, **kw: pd.DataFrame())
        with pytest.raises(MarketDataError, match="no candle rows"):
            m.daily_candles("NOPE", "2026-11-16", "2026-11-18")

    def test_intraday_is_never_cached(self, tmp_path, monkeypatch):
        """A cached 'live' series is a chart that claims to be live and is
        not, which is the one thing the terminal must not do."""
        m = YFinanceMarketData(cache_root=str(tmp_path))
        calls = {"n": 0}

        def fake(symbol, **kwargs):
            calls["n"] += 1
            return _raw()

        monkeypatch.setattr(m, "_download", fake)
        m.intraday_candles("AAPL")
        m.intraday_candles("AAPL")
        assert calls["n"] == 2
        assert not list(m.dir.glob("*5m*")), "nothing intraday should be on disk"

    def test_a_daily_interval_is_refused_by_the_intraday_route(self, tmp_path):
        m = YFinanceMarketData(cache_root=str(tmp_path))
        with pytest.raises(ValueError, match="not intraday"):
            m.intraday_candles("AAPL", interval="1d")


class TestServiceShapes:
    def test_candle_rows_carry_ohlcv_and_a_date(self):
        frame = YFinanceMarketData._normalize_ohlc(_raw(), "AAPL")
        rows = service._candle_rows(frame, stamp="date")
        assert set(rows[0]) == {"t", "o", "h", "l", "c", "v"}
        assert len(rows[0]["t"]) == 10, "a daily stamp is a date, not a datetime"
        assert rows[0]["o"] == 100.0 and rows[0]["v"] == 1000

    def test_an_intraday_stamp_keeps_the_time(self):
        frame = YFinanceMarketData._normalize_ohlc(_raw(), "AAPL", floor_to_day=False)
        rows = service._candle_rows(frame, stamp="time")
        assert rows[0]["t"].endswith("09:30:00")

    def test_a_missing_volume_serialises_as_null_not_zero(self):
        """Zero volume is a real and different thing from an unreported bar."""
        raw = _raw()
        raw.iloc[0, raw.columns.get_loc("Volume")] = np.nan
        frame = YFinanceMarketData._normalize_ohlc(raw, "AAPL")
        assert service._candle_rows(frame, stamp="date")[0]["v"] is None

    @pytest.mark.parametrize(
        "interval,seconds",
        [("1m", 60), ("5m", 300), ("15m", 900), ("1h", 3600), ("60m", 3600)],
    )
    def test_interval_seconds(self, interval, seconds):
        assert service._interval_seconds(interval) == seconds

    def test_an_unparseable_interval_falls_back_rather_than_raising(self):
        assert service._interval_seconds("wat") > 0

    def test_age_of_nothing_is_nothing(self):
        assert service._age_seconds(None) is None

    def test_a_bar_from_moments_ago_is_fresh(self):
        from zoneinfo import ZoneInfo

        now = datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None)
        age = service._age_seconds(now - timedelta(seconds=30))
        assert age is not None and 25 < age < 90


class TestTapeDegradesGracefully:
    class _Market:
        def daily_candles(self, symbol, start, end):
            if symbol == "BAD":
                raise MarketDataError("delisted")
            if symbol == "THIN":
                return YFinanceMarketData._normalize_ohlc(_raw(1), symbol)
            return YFinanceMarketData._normalize_ohlc(_raw(3), symbol)

    @pytest.fixture
    def stubbed(self, monkeypatch):
        import callstress.connectors as conn

        class Bundle:
            market = TestTapeDegradesGracefully._Market()

        monkeypatch.setattr(conn, "build_connectors", lambda settings: Bundle())
        return Bundle

    def test_one_bad_symbol_does_not_blank_the_strip(self, stubbed):
        out = service.tape(None, ["AAPL", "BAD", "MSFT"])  # type: ignore[arg-type]
        by = {q["ticker"]: q for q in out["quotes"]}
        assert by["AAPL"]["last"] == 104.0
        assert "error" in by["BAD"] and "last" not in by["BAD"]
        assert by["MSFT"]["last"] == 104.0

    def test_the_change_is_against_the_previous_session(self, stubbed):
        q = service.tape(None, ["AAPL"])["quotes"][0]  # type: ignore[arg-type]
        assert q["change"] == pytest.approx(1.0)
        assert q["change_pct"] == pytest.approx(100 * (104.0 / 103.0 - 1), abs=0.01)

    def test_a_symbol_with_one_session_cannot_have_a_change(self, stubbed):
        q = service.tape(None, ["THIN"])["quotes"][0]  # type: ignore[arg-type]
        assert "error" in q, "a single bar has nothing to compare against"


class TestNothingHereReachesTheScore:
    def test_the_scoring_path_does_not_import_candles(self):
        """daily_candles is display-only. If the study ever starts calling
        it, this test is the place that says that was a decision."""
        import callstress.pipeline as pipeline
        import callstress.stress as stress
        import callstress.eventstudy as eventstudy

        for module in (pipeline, stress, eventstudy):
            src = __import__("inspect").getsource(module)
            assert "daily_candles" not in src, f"{module.__name__} reaches for candles"
            assert "intraday_candles" not in src, f"{module.__name__} reaches for intraday"
