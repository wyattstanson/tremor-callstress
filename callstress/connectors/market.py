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

    # -- candles ----------------------------------------------------------- #
    # Everything below is display-only. The study reads daily_closes and
    # nothing else, so none of this can reach a feature, a score or a return.
    # It exists because a close-only line says nothing about the session that
    # produced it: a call that gapped down and recovered looks identical to
    # one that drifted, until you can see the open and the range.

    OHLC = ("open", "high", "low", "close", "volume")

    def daily_candles(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """Daily OHLCV for `symbol`, indexed by date (tz-naive), `end` inclusive.

        Cached under a different filename from daily_closes so the two never
        read each other's rows: a close-only cache file has one column and
        would silently satisfy a candle request with no open, high or low.
        """
        cache = self.dir / f"{self._safe(symbol)}_{start}_{end}_ohlc.csv"
        cached = self._read_candle_cache(cache)
        if cached is not None:
            return cached

        end_exclusive = (date.fromisoformat(end) + timedelta(days=1)).isoformat()
        raw = self._download(symbol, start=start, end=end_exclusive, interval="1d")
        frame = self._normalize_ohlc(raw, symbol)
        if frame.empty:
            raise MarketDataError(
                f"no candle rows for {symbol} between {start} and {end}. Check the "
                "ticker (delisted or renamed symbols return empty rather than error)."
            )
        frame.to_csv(cache)
        return frame

    def intraday_candles(
        self, symbol: str, interval: str = "5m", period: str = "1d"
    ) -> pd.DataFrame:
        """Intraday OHLCV for the most recent session(s).

        Deliberately uncached. The daily series is immutable once a session
        closes, so caching it is free; an intraday series is the thing that
        changes, and serving a cached copy of it would be a chart that claims
        to be live and is not. Yahoo keeps 1m bars for about 7 days and 5m for
        about 60, so a long `period` with a fine `interval` returns empty.
        """
        if interval not in _INTRADAY_INTERVALS:
            raise ValueError(
                f"interval {interval!r} is not intraday; "
                f"use one of {sorted(_INTRADAY_INTERVALS)} or daily_candles()"
            )
        raw = self._download(symbol, period=period, interval=interval)
        frame = self._normalize_ohlc(raw, symbol, floor_to_day=False)
        if frame.empty:
            raise MarketDataError(
                f"no intraday rows for {symbol} at {interval} over {period}. Yahoo "
                "drops intraday history quickly: 1m lasts about 7 days, 5m about 60."
            )
        return frame

    @staticmethod
    def _safe(symbol: str) -> str:
        return symbol.replace("/", "_").replace("^", "idx_")

    def _read_candle_cache(self, cache: Path) -> pd.DataFrame | None:
        if not cache.exists():
            return None
        try:
            df = pd.read_csv(cache, index_col=0, parse_dates=True)
        except (OSError, ValueError, pd.errors.ParserError):
            log.warning("discarding unreadable candle cache %s", cache)
            cache.unlink(missing_ok=True)
            return None
        if df.empty or not set(self.OHLC).issubset(df.columns):
            cache.unlink(missing_ok=True)
            return None
        return pd.DataFrame(df[list(self.OHLC)]).astype(float)

    def _download(self, symbol: str, **kwargs: object) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise DependencyMissing("yfinance", self.name) from exc
        log.info("fetching %s candles %s", symbol, kwargs)
        try:
            return yf.download(
                symbol,
                auto_adjust=True,
                progress=False,
                actions=False,
                threads=False,
                **kwargs,  # type: ignore[arg-type]
            )
        except Exception as exc:
            raise MarketDataError(
                f"yfinance failed for {symbol} ({kwargs}): {exc}. "
                "Yahoo rate-limits aggressively; retry, or widen CACHE_DIR reuse."
            ) from exc

    @classmethod
    def _normalize_ohlc(
        cls, raw: pd.DataFrame, symbol: str, *, floor_to_day: bool = True
    ) -> pd.DataFrame:
        """Flatten yfinance's varying column layouts to one OHLCV frame.

        Mirrors _normalize, which handles the same MultiIndex problem for the
        close-only series. Volume is kept as a float rather than an int: a
        missing bar yields NaN, and an int column cannot hold it.
        """
        if raw is None or len(raw) == 0:
            return pd.DataFrame(columns=list(cls.OHLC), dtype=float)
        df = raw.copy()

        picked: dict[str, pd.Series] = {}
        for field in cls.OHLC:
            label = field.capitalize()
            if isinstance(df.columns, pd.MultiIndex):
                if label not in set(df.columns.get_level_values(0)):
                    return pd.DataFrame(columns=list(cls.OHLC), dtype=float)
                col = df[label]
                if isinstance(col, pd.DataFrame):
                    col = col[symbol] if symbol in col.columns else col.iloc[:, 0]
            else:
                if label not in df.columns:
                    return pd.DataFrame(columns=list(cls.OHLC), dtype=float)
                col = df[label]
            picked[field] = pd.Series(col).astype(float)

        out = pd.DataFrame(picked).dropna(subset=["open", "high", "low", "close"])

        idx = pd.DatetimeIndex(out.index)
        if idx.tz is not None:
            # Intraday bars carry an exchange timezone. Convert rather than
            # drop it, so the clock on a 5m bar still reads as New York time.
            idx = idx.tz_convert("America/New_York").tz_localize(None)
        out.index = idx.floor("D") if floor_to_day else idx
        out = pd.DataFrame(out[~out.index.duplicated(keep="last")]).sort_index()
        return out

    # -- calendar ---------------------------------------------------------- #
    def trading_days(self, benchmark: str, start: str, end: str) -> pd.DatetimeIndex:
        """Actual trading days, read off the benchmark's price index."""
        closes = self.daily_closes(benchmark, start, end)
        return pd.DatetimeIndex(closes.index)


#: Intervals Yahoo serves as intraday bars. Anything coarser is a daily
#: request and belongs in daily_candles, which caches.
_INTRADAY_INTERVALS = frozenset(
    {"1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"}
)
