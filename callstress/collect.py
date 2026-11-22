"""Build a call manifest from the earnings calendar.

`timing` is the field that cannot be guessed: it decides which trading session
is the event day, and getting it wrong shifts every result by one day while
still looking plausible. This module derives it from the earnings release
timestamp rather than leaving it to the user to fill in by hand.

Why the release time is a sound proxy for the call. A company that releases
before the open holds its call in the pre-market window, so the same session
reacts. A company that releases after the close holds its call that evening, so
the next session reacts. The call sits between the release and the next market
open in both cases, which is all the event study needs to know.

Verified on real data rather than assumed: Yahoo's times genuinely separate the
two groups. JPM, KO, PG, WMT and GS, which all report pre-market, come back at
06:00 to 08:00 Eastern; AAPL, MSFT and NVDA, which report after the close, come
back at 16:00. A provider that returned one constant hour for every company
would make this field worthless, so `audit_timing_source` exists to re-check
that separation before you trust a batch.

What this module does NOT do is fetch audio. See `docs/collecting-audio.md`.
"""
from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path
from typing import Any

from callstress.models import CallTiming

log = logging.getLogger(__name__)

# US equity regular session, Eastern.
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)

MANIFEST_COLUMNS = (
    "call_id",
    "ticker",
    "company",
    "call_date",
    "timing",
    "audio_path",
    "ceo_name",
    "fiscal_period",
    "source_url",
    "timing_source",
)


class CollectionError(RuntimeError):
    """Raised when the calendar cannot produce a usable manifest row."""


def derive_timing(stamp: datetime) -> CallTiming:
    """Map an Eastern-time earnings release timestamp to a CallTiming.

    At or after the 16:00 close, the next session reacts. Strictly before the
    09:30 open, the same session reacts. Anything in between is intraday, which
    is rare and usually means the provider's time is unreliable.
    """
    t = stamp.time()
    if t >= MARKET_CLOSE:
        return CallTiming.AFTER_CLOSE
    if t < MARKET_OPEN:
        return CallTiming.BEFORE_OPEN
    return CallTiming.INTRADAY


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


@dataclass(slots=True)
class CalendarEntry:
    """One earnings event from the calendar provider."""

    ticker: str
    stamp: datetime
    timing: CallTiming
    eps_estimate: float | None = None
    reported_eps: float | None = None
    surprise_pct: float | None = None

    @property
    def call_date(self) -> date:
        return self.stamp.date()

    @property
    def fiscal_period(self) -> str:
        return f"Q{(self.stamp.month - 1) // 3 + 1} {self.stamp.year}"

    @property
    def call_id(self) -> str:
        return f"{self.ticker.lower()}_{self.call_date.isoformat().replace('-', '')}"


def _as_float(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if f != f else f  # drop NaN


def fetch_calendar(
    ticker: str,
    *,
    limit: int = 24,
    start: date | None = None,
    end: date | None = None,
) -> list[CalendarEntry]:
    """Historical earnings events for one ticker, newest first.

    Uses yfinance, which returns timezone-aware Eastern timestamps. Future-dated
    events are kept only if they fall inside an explicit `end`, because an
    estimated future date has no call and no prices yet.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise CollectionError("yfinance is required to read the earnings calendar") from exc

    try:
        frame = yf.Ticker(ticker).get_earnings_dates(limit=limit)
    except Exception as exc:
        raise CollectionError(f"calendar lookup failed for {ticker}: {exc}") from exc
    if frame is None or len(frame) == 0:
        raise CollectionError(f"no earnings dates returned for {ticker}")

    today = date.today()
    out: list[CalendarEntry] = []
    for stamp, row in frame.iterrows():
        ts = stamp.to_pydatetime() if hasattr(stamp, "to_pydatetime") else stamp
        d = ts.date()
        if d > (end or today):
            continue
        if start and d < start:
            continue
        out.append(
            CalendarEntry(
                ticker=ticker.upper(),
                stamp=ts,
                timing=derive_timing(ts),
                eps_estimate=_as_float(row.get("EPS Estimate")),
                reported_eps=_as_float(row.get("Reported EPS")),
                surprise_pct=_as_float(row.get("Surprise(%)")),
            )
        )
    out.sort(key=lambda e: e.stamp, reverse=True)
    log.info("%s: %d earnings events in range", ticker, len(out))
    return out


def audit_timing_source(tickers: list[str], limit: int = 8) -> dict[str, Any]:
    """Check the calendar actually distinguishes pre-market from after-close.

    Run this before trusting a batch. If every ticker comes back with the same
    hour, the provider is returning a placeholder and `timing` must be filled in
    from the companies' own press releases instead.
    """
    hours: dict[str, set[str]] = {}
    buckets: dict[str, list[str]] = {}
    for tk in tickers:
        try:
            entries = fetch_calendar(tk, limit=limit)
        except CollectionError as exc:
            log.warning("timing audit skipped %s: %s", tk, exc)
            continue
        hours[tk] = {e.stamp.strftime("%H:%M") for e in entries}
        buckets[tk] = sorted({e.timing.value for e in entries})

    distinct = sorted({h for hs in hours.values() for h in hs})
    usable = len(distinct) > 1
    return {
        "tickers_checked": len(hours),
        "distinct_times": distinct,
        "timings_per_ticker": buckets,
        "usable": usable,
        "note": (
            "calendar separates pre-market from after-close reporters"
            if usable
            else "all tickers share one release time; treat `timing` as unverified "
            "and confirm each call against the company's own press release"
        ),
    }


def build_manifest(
    tickers: list[str],
    out_path: str | Path,
    *,
    start: date | None = None,
    end: date | None = None,
    limit_per_ticker: int = 24,
    audio_dir: str = "data/audio",
) -> list[dict[str, str]]:
    """Write a manifest CSV covering every ticker's earnings events in range.

    `audio_path` is filled in with the file the ingest step expects but does not
    check for existence: the audio is collected separately. `callstress verify-audio`
    reports which rows are ready to run.
    """
    rows: list[dict[str, str]] = []
    failures: list[str] = []

    for tk in tickers:
        try:
            entries = fetch_calendar(tk, limit=limit_per_ticker, start=start, end=end)
        except CollectionError as exc:
            failures.append(f"{tk}: {exc}")
            continue
        for e in entries:
            rows.append(
                {
                    "call_id": e.call_id,
                    "ticker": e.ticker,
                    "company": "",
                    "call_date": e.call_date.isoformat(),
                    "timing": e.timing.value,
                    "audio_path": f"{audio_dir}/{e.call_id}.mp3",
                    "ceo_name": "",
                    "fiscal_period": e.fiscal_period,
                    "source_url": "",
                    "timing_source": "yfinance_release_time",
                }
            )

    if not rows:
        raise CollectionError(
            "no manifest rows produced. " + ("; ".join(failures) if failures else "")
        )

    rows.sort(key=lambda r: (r["call_date"], r["ticker"]))
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(MANIFEST_COLUMNS))
        w.writeheader()
        w.writerows(rows)

    log.info("wrote %s: %d rows across %d tickers", dest, len(rows), len(tickers))
    for f in failures:
        log.warning("manifest gap %s", f)
    return rows


def audio_status(manifest_path: str | Path) -> dict[str, Any]:
    """Which manifest rows have audio on disk, and which are still missing."""
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    present, missing = [], []
    for r in rows:
        p = (r.get("audio_path") or "").strip()
        if p and Path(p).exists() and Path(p).stat().st_size > 0:
            present.append(r["call_id"])
        else:
            missing.append(r["call_id"])
    return {
        "total": len(rows),
        "with_audio": len(present),
        "missing_audio": len(missing),
        "ready": present,
        "missing": missing,
    }
