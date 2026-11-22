"""Manifest collection: timing derivation is the part that must not be wrong."""
from __future__ import annotations

import csv
from datetime import datetime

import pytest

from callstress.collect import (
    CalendarEntry,
    CollectionError,
    audio_status,
    build_manifest,
    derive_timing,
    slugify,
)
from callstress.models import CallTiming


class TestDeriveTiming:
    """The field that decides which trading day is the event day."""

    @pytest.mark.parametrize(
        "hour,minute,expected",
        [
            (6, 0, CallTiming.BEFORE_OPEN),    # JPM, KO, PG release here
            (7, 0, CallTiming.BEFORE_OPEN),
            (8, 0, CallTiming.BEFORE_OPEN),    # GS
            (9, 29, CallTiming.BEFORE_OPEN),   # last minute before the open
            (9, 30, CallTiming.INTRADAY),      # the open itself
            (12, 0, CallTiming.INTRADAY),
            (15, 59, CallTiming.INTRADAY),     # last minute before the close
            (16, 0, CallTiming.AFTER_CLOSE),   # AAPL, MSFT, NVDA release here
            (17, 0, CallTiming.AFTER_CLOSE),
            (23, 59, CallTiming.AFTER_CLOSE),
        ],
    )
    def test_boundaries(self, hour, minute, expected):
        assert derive_timing(datetime(2026, 2, 5, hour, minute)) is expected

    def test_open_and_close_are_the_two_hinges(self):
        """A one-minute shift across either hinge changes the event day."""
        assert derive_timing(datetime(2026, 2, 5, 9, 29)) is CallTiming.BEFORE_OPEN
        assert derive_timing(datetime(2026, 2, 5, 9, 30)) is not CallTiming.BEFORE_OPEN
        assert derive_timing(datetime(2026, 2, 5, 15, 59)) is not CallTiming.AFTER_CLOSE
        assert derive_timing(datetime(2026, 2, 5, 16, 0)) is CallTiming.AFTER_CLOSE


class TestCalendarEntry:
    def _entry(self, stamp: datetime) -> CalendarEntry:
        return CalendarEntry(ticker="AAPL", stamp=stamp, timing=derive_timing(stamp))

    def test_call_id_is_stable_and_filesystem_safe(self):
        e = self._entry(datetime(2026, 7, 30, 16, 0))
        assert e.call_id == "aapl_20260730"

    def test_call_date_drops_the_time(self):
        assert self._entry(datetime(2026, 7, 30, 16, 0)).call_date.isoformat() == "2026-07-30"

    @pytest.mark.parametrize(
        "month,quarter", [(1, 1), (3, 1), (4, 2), (6, 2), (7, 3), (9, 3), (10, 4), (12, 4)]
    )
    def test_fiscal_period_from_calendar_month(self, month, quarter):
        e = self._entry(datetime(2026, month, 15, 16, 0))
        assert e.fiscal_period == f"Q{quarter} 2026"


class TestSlugify:
    def test_lowercases_and_replaces_punctuation(self):
        assert slugify("Acme Corp. (Q4/2026)") == "acme_corp_q4_2026"

    def test_strips_leading_and_trailing_separators(self):
        assert slugify("  --Hello--  ") == "hello"


class TestBuildManifest:
    """build_manifest is exercised against a stubbed calendar, not the network."""

    def _stub(self, monkeypatch, per_ticker: dict[str, list[datetime]]):
        def fake_fetch(ticker, *, limit=24, start=None, end=None):
            stamps = per_ticker.get(ticker)
            if not stamps:
                raise CollectionError(f"no earnings dates returned for {ticker}")
            return [
                CalendarEntry(ticker=ticker.upper(), stamp=s, timing=derive_timing(s))
                for s in stamps
            ]

        monkeypatch.setattr("callstress.collect.fetch_calendar", fake_fetch)

    def test_writes_every_required_column(self, tmp_path, monkeypatch):
        self._stub(monkeypatch, {"AAPL": [datetime(2026, 7, 30, 16, 0)]})
        out = tmp_path / "calls.csv"
        build_manifest(["AAPL"], out)
        with open(out, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 1
        for col in ("call_id", "ticker", "call_date", "timing"):
            assert rows[0][col]

    def test_manifest_round_trips_through_the_loader(self, tmp_path, monkeypatch):
        """The whole point: what collect writes, the pipeline must read."""
        from callstress.pipeline import load_manifest

        self._stub(
            monkeypatch,
            {
                "AAPL": [datetime(2026, 7, 30, 16, 0)],
                "JPM": [datetime(2026, 7, 14, 7, 0)],
            },
        )
        out = tmp_path / "calls.csv"
        build_manifest(["AAPL", "JPM"], out)
        records = load_manifest(out)
        assert len(records) == 2
        by_ticker = {r.ticker: r for r in records}
        assert by_ticker["AAPL"].timing is CallTiming.AFTER_CLOSE
        assert by_ticker["JPM"].timing is CallTiming.BEFORE_OPEN

    def test_rows_are_sorted_chronologically(self, tmp_path, monkeypatch):
        self._stub(
            monkeypatch,
            {"AAPL": [datetime(2026, 7, 30, 16, 0), datetime(2026, 1, 29, 16, 0)]},
        )
        out = tmp_path / "calls.csv"
        rows = build_manifest(["AAPL"], out)
        assert [r["call_date"] for r in rows] == ["2026-01-29", "2026-07-30"]

    def test_one_bad_ticker_does_not_lose_the_others(self, tmp_path, monkeypatch):
        self._stub(monkeypatch, {"AAPL": [datetime(2026, 7, 30, 16, 0)]})
        rows = build_manifest(["AAPL", "NOTATICKER"], tmp_path / "calls.csv")
        assert [r["ticker"] for r in rows] == ["AAPL"]

    def test_raises_when_nothing_could_be_collected(self, tmp_path, monkeypatch):
        self._stub(monkeypatch, {})
        with pytest.raises(CollectionError, match="no manifest rows"):
            build_manifest(["NOPE"], tmp_path / "calls.csv")

    def test_call_ids_are_unique_across_tickers(self, tmp_path, monkeypatch):
        self._stub(
            monkeypatch,
            {
                "AAPL": [datetime(2026, 7, 30, 16, 0)],
                "MSFT": [datetime(2026, 7, 30, 16, 0)],
            },
        )
        rows = build_manifest(["AAPL", "MSFT"], tmp_path / "calls.csv")
        assert len({r["call_id"] for r in rows}) == len(rows)

    def test_timing_source_is_recorded(self, tmp_path, monkeypatch):
        """Provenance: the reader must know timing was derived, not confirmed."""
        self._stub(monkeypatch, {"AAPL": [datetime(2026, 7, 30, 16, 0)]})
        rows = build_manifest(["AAPL"], tmp_path / "calls.csv")
        assert rows[0]["timing_source"] == "yfinance_release_time"


class TestAudioStatus:
    def _manifest(self, tmp_path, audio_paths):
        p = tmp_path / "calls.csv"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["call_id", "ticker", "call_date", "timing", "audio_path"])
            for i, ap in enumerate(audio_paths):
                w.writerow([f"c{i}", "ACME", "2026-02-05", "after_close", ap])
        return p

    def test_counts_present_and_missing(self, tmp_path):
        real = tmp_path / "a.wav"
        real.write_bytes(b"not silence")
        p = self._manifest(tmp_path, [str(real), str(tmp_path / "nope.wav")])
        st = audio_status(p)
        assert st["total"] == 2
        assert st["with_audio"] == 1
        assert st["missing_audio"] == 1
        assert st["missing"] == ["c1"]

    def test_empty_file_counts_as_missing(self, tmp_path):
        empty = tmp_path / "empty.wav"
        empty.touch()
        st = audio_status(self._manifest(tmp_path, [str(empty)]))
        assert st["with_audio"] == 0

    def test_blank_audio_path_counts_as_missing(self, tmp_path):
        st = audio_status(self._manifest(tmp_path, [""]))
        assert st["missing_audio"] == 1
