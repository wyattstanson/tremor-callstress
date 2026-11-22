"""Connector 5/5 - market data (yfinance).

yfinance is an unofficial client for Yahoo endpoints that Yahoo does not support
or document. In practice that means three things this connector has to handle
rather than pretend away:

    it rate-limits        -> every series is cached on disk by symbol and range
    it changes shape      -> single vs multi ticker returns different column
                             layouts, so the frame is normalised on the way in
    it returns empties    -> a bad symbol yields an empty frame, not an error,
                             so we raise instead of letting an empty series
                             propagate into the statistics as "no effect"

Prices are split- and dividend-adjusted (auto_adjust), because an unadjusted
series puts a fake -50% return on every split date, which would read as a
catastrophic post-call move.

The trading calendar is taken from the benchmark's own index rather than
generated from weekday arithmetic. Holidays differ by venue and year, and
guessing them shifts event windows.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from callstress.connectors.base import (
    Connector,
    DependencyMissing,
    HealthStatus,
    MarketDataError,
)

log = logging.getLogger(__name__)


class YFinanceMarketData(Connector):
    """Daily adjusted closes. Implements the MarketData protocol."""

    name = "market:yfinance"

    def __init__(self, cache_root: str = ".cache/callstress", cache_days: int = 1) -> None:
        self.dir = Path(cache_root) / "prices"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cache_days = cache_days

    # -- health ------------------------------------------------------------ #
    def health_check(self) -> HealthStatus:
        try:
            import yfinance as yf
        except ImportError:
            return self._missing("yfinance", "pip install yfinance")
        return HealthStatus(
            self.name,
            True,
            f"cache={self.dir} (network hit only on cache miss)",
            version=getattr(yf, "__version__", None),
        )

    # -- fetch ------------------------------------------------------------- #
    def _cache_path(self, symbol: str, start: str, end: str) -> Path:
        safe = symbol.replace("/", "_").replace("^", "idx_")
        return self.dir / f"{safe}_{start}_{end}.csv"

    def daily_closes(self, symbol: str, start: str, end: str) -> pd.Series:
        """Adjusted daily closes for `symbol`, indexed by date (tz-naive).

        `end` is inclusive, unlike the underlying Yahoo endpoint.
        """
        cache = self._cache_path(symbol, start, end)
        if cache.exists():
            try:
                df = pd.read_csv(cache, index_col=0, parse_dates=True)
                if not df.empty and "close" in df.columns:
                    log.debug("price cache hit %s %s..%s", symbol, start, end)
                    return pd.Series(df["close"]).astype(float)
            except (OSError, ValueError, pd.errors.ParserError):
                log.warning("discarding unreadable price cache %s", cache)
                cache.unlink(missing_ok=True)

        try:
            import yfinance as yf
        except ImportError as exc:
            raise DependencyMissing("yfinance", self.name) from exc

        # Yahoo treats `end` as exclusive; add a day so callers get an
        # inclusive range, which is what every date expression here assumes.
        end_exclusive = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
        log.info("fetching %s %s..%s from yfinance", symbol, start, end)
        try:
            raw = yf.download(
                symbol,
                start=start,
                end=end_exclusive,
                auto_adjust=True,
                progress=False,
                actions=False,
                threads=False,
            )
        except Exception as exc:
            raise MarketDataError(
                f"yfinance failed for {symbol} ({start}..{end}): {exc}. "
                "Yahoo rate-limits aggressively; retry, or widen CACHE_DIR reuse."
            ) from exc

        series = self._normalize(raw, symbol)
        if series.empty:
            raise MarketDataError(
                f"no price rows for {symbol} between {start} and {end}. Check the ticker "
                "(delisted or renamed symbols return empty rather than an error)."
            )
        series.to_frame("close").to_csv(cache)
        return series

    @staticmethod
    def _normalize(raw: pd.DataFrame, symbol: str) -> pd.Series:
        """Flatten yfinance's varying column layouts to one float series."""
        if raw is None or len(raw) == 0:
            return pd.Series(dtype=float)
        df = raw.copy()

        # Multi-ticker downloads come back with a MultiIndex on the columns;
        # single-ticker ones sometimes do too, depending on version.
        if isinstance(df.columns, pd.MultiIndex):
            levels = set(df.columns.get_level_values(0))
            field = "Close" if "Close" in levels else df.columns.get_level_values(0)[0]
            picked = df[field]
            if isinstance(picked, pd.DataFrame):
                picked = picked[symbol] if symbol in picked.columns else picked.iloc[:, 0]
        else:
            col = "Close" if "Close" in df.columns else df.columns[0]
            picked = df[col]

        series = pd.Series(picked).astype(float).dropna()

        idx = pd.DatetimeIndex(series.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        # floor to midnight so a date key always matches, whatever intraday
        # timestamp Yahoo happened to attach to the daily bar
        series.index = idx.floor("D")
        series = series[~series.index.duplicated(keep="last")]
        series = series.sort_index()
        series.name = "close"
        return series

    # -- calendar ---------------------------------------------------------- #
    def trading_days(self, benchmark: str, start: str, end: str) -> pd.DatetimeIndex:
        """Actual trading days, read off the benchmark's price index."""
        closes = self.daily_closes(benchmark, start, end)
        return pd.DatetimeIndex(closes.index)
