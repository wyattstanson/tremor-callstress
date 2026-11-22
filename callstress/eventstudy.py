"""Did the stress score predict the stock's next move?

The event study is standard, but three details decide whether the answer means
anything, and all three are easy to get quietly wrong.

1. WHICH DAY IS DAY ZERO. Most US earnings calls happen after the close, so the
   market's first chance to react is the NEXT session. Treating the call date as
   day zero for an after-close call measures the move that happened BEFORE the
   call - which will look like prediction and is actually just a look-ahead bug.
   CallTiming is required per call for exactly this reason.

2. ABNORMAL, NOT RAW. A market model (alpha + beta * benchmark) is fitted on a
   pre-event estimation window and subtracted, so a call that happened on a day
   the whole market fell does not read as a stress effect. Beta is estimated on
   data strictly before the event window, never over it.

3. A PLACEBO WINDOW. The same test is run on the five days BEFORE the call. The
   score cannot possibly cause a move that already happened, so a "significant"
   pre-event result is proof of a confound - stress tracking something already
   in the price, like a quarter that was visibly going badly. The placebo result
   is reported next to the real one, not buried.

On top of that: with a few dozen calls and several windows, something will clear
p < 0.05 by luck. summarize() reports the number of tests run, and refuses to
describe anything as significant when n is below the configured floor.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from callstress.models import CallTiming

log = logging.getLogger(__name__)


class EventStudyError(RuntimeError):
    """Raised when the data cannot support the requested window."""


# --------------------------------------------------------------------------- #
# calendar
# --------------------------------------------------------------------------- #
def resolve_event_day(
    call_date: date, timing: CallTiming, trading_days: pd.DatetimeIndex
) -> pd.Timestamp:
    """The first session that can react to the call.

    after_close  -> the next session strictly after the call date
    before_open  -> the call date itself if it trades, else the next session
    intraday     -> same as before_open: that session can already react
    """
    ts = pd.Timestamp(call_date)
    days = pd.DatetimeIndex(sorted(pd.DatetimeIndex(trading_days)))
    later = days[days > ts] if timing == CallTiming.AFTER_CLOSE else days[days >= ts]
    if len(later) == 0:
        raise EventStudyError(
            f"no trading day on or after {call_date} ({timing.value}) in the price data; "
            "the range may end before the call"
        )
    return pd.Timestamp(pd.DatetimeIndex(later)[0])


def window_slice(
    trading_days: pd.DatetimeIndex, event_day: pd.Timestamp, window: tuple[int, int]
) -> pd.DatetimeIndex:
    """Trading days at offsets [a, b] relative to the event day, inclusive."""
    days = pd.DatetimeIndex(sorted(pd.DatetimeIndex(trading_days)))
    pos = int(days.get_indexer([event_day])[0])
    if pos < 0:
        raise EventStudyError(f"event day {event_day.date()} is not a trading day")
    a, b = window
    lo, hi = pos + a, pos + b
    if lo < 0 or hi >= len(days):
        first, last = pd.Timestamp(days[0]), pd.Timestamp(days[-1])
        raise EventStudyError(
            f"window {window} around {event_day.date()} runs past the available "
            f"price history ({first.date()}..{last.date()})"
        )
    return pd.DatetimeIndex(days[lo : hi + 1])


# --------------------------------------------------------------------------- #
# market model
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class MarketModel:
    """OLS fit of stock returns on benchmark returns, pre-event only."""

    alpha: float
    beta: float
    n_days: int
    r_squared: float


def fit_market_model(
    stock_returns: pd.Series, benchmark_returns: pd.Series, min_days: int = 60
) -> MarketModel:
    """Fit alpha and beta on aligned pre-event returns."""
    df = pd.concat(
        [stock_returns.rename("s"), benchmark_returns.rename("b")], axis=1, join="inner"
    ).dropna()
    if len(df) < min_days:
        raise EventStudyError(
            f"only {len(df)} overlapping estimation days, need {min_days}. "
            "Widen the estimation window or lower MIN_ESTIMATION_DAYS."
        )
    x = df["b"].to_numpy(dtype=float)
    y = df["s"].to_numpy(dtype=float)
    beta, alpha = np.polyfit(x, y, 1)
    pred = alpha + beta * x
    resid = y - pred
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / ss_tot if ss_tot > 0 else float("nan")
    return MarketModel(alpha=float(alpha), beta=float(beta), n_days=len(df), r_squared=r2)


def to_returns(closes: pd.Series) -> pd.Series:
    """Simple daily returns from a price series."""
    return closes.sort_index().pct_change().dropna()


# --------------------------------------------------------------------------- #
# per-call CAR
# --------------------------------------------------------------------------- #
def cumulative_abnormal_return(
    stock_returns: pd.Series,
    benchmark_returns: pd.Series,
    model: MarketModel,
    days: pd.DatetimeIndex,
) -> tuple[float, float, float]:
    """(CAR, raw cumulative return, benchmark cumulative return) over `days`."""
    s = stock_returns.reindex(days).dropna()
    b = benchmark_returns.reindex(days).dropna()
    if s.empty:
        raise EventStudyError("no stock returns inside the event window")
    common = s.index.intersection(b.index)
    s, b = s.reindex(common), b.reindex(common)
    expected = model.alpha + model.beta * b
    ar = s - expected
    return float(ar.sum()), float(s.sum()), float(b.sum())


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class TestResult:
    """One stress-vs-return test over one window."""

    window: tuple[int, int]
    label: str
    n: int
    spearman_rho: float
    spearman_p: float
    top_tercile_mean: float
    bottom_tercile_mean: float
    spread: float
    permutation_p: float
    is_placebo: bool = False


@dataclass(slots=True)
class StudySummary:
    """Everything the report needs, including the reasons not to believe it."""

    results: list[TestResult]
    n_calls: int
    n_tests: int
    underpowered: bool
    min_calls_required: int
    caveats: list[str] = field(default_factory=list)

    def verdict(self) -> str:
        """A plain-language verdict that refuses to overclaim."""
        if self.underpowered:
            return (
                f"UNDERPOWERED - {self.n_calls} calls is below the {self.min_calls_required} "
                "needed before any p-value here should be read as evidence. The numbers "
                "below are descriptive only."
            )
        real = [r for r in self.results if not r.is_placebo]
        placebo = [r for r in self.results if r.is_placebo]
        hits = [r for r in real if r.permutation_p < 0.05]
        bad_placebo = [r for r in placebo if r.permutation_p < 0.05]
        if not hits:
            return (
                f"NO PREDICTIVE POWER DETECTED across {len(real)} window(s). The stress "
                "score did not rank subsequent abnormal returns better than chance."
            )
        if bad_placebo:
            return (
                f"CONFOUNDED - {len(hits)} window(s) look significant, but the placebo "
                "window (before the call) is also significant. The score is tracking "
                "something already in the price, not predicting the move."
            )
        return (
            f"POSSIBLE SIGNAL in {len(hits)} of {len(real)} window(s), with a clean "
            f"placebo. Note {self.n_tests} tests were run, so treat a single p just "
            "under 0.05 with suspicion."
        )


def _permutation_spread_p(
    stress: np.ndarray, car: np.ndarray, observed: float, seed: int, n_iter: int = 10_000
) -> float:
    """Two-sided p for the top-minus-bottom tercile spread, by label shuffling.

    Preferred over a t-test here: CARs are fat-tailed and the tercile spread is
    not a statistic with a clean analytic null.
    """
    rng = np.random.default_rng(seed)
    n = len(stress)
    if n < 6:
        return float("nan")
    count = 0
    for _ in range(n_iter):
        perm = rng.permutation(n)
        spread = _tercile_spread(stress[perm], car)
        if abs(spread) >= abs(observed):
            count += 1
    return (count + 1) / (n_iter + 1)


def _tercile_spread(stress: np.ndarray, car: np.ndarray) -> float:
    hi, lo = _tercile_means(stress, car)
    return hi - lo


def _tercile_means(stress: np.ndarray, car: np.ndarray) -> tuple[float, float]:
    order = np.argsort(stress)
    k = max(1, len(stress) // 3)
    bottom = car[order[:k]]
    top = car[order[-k:]]
    return float(np.mean(top)), float(np.mean(bottom))


def run_tests(
    merged: pd.DataFrame,
    stress_col: str = "composite",
    windows: dict[str, tuple[int, int]] | None = None,
    placebo_label: str = "car_pre",
    seed: int = 7,
    min_calls: int = 30,
    n_permutations: int = 10_000,
) -> StudySummary:
    """Correlate the stress score against each CAR column.

    `merged` must hold one row per call with the stress score and one column per
    window, named car_<label>.
    """
    from scipy import stats as sps

    windows = windows or {}
    results: list[TestResult] = []
    caveats: list[str] = []

    for label, window in windows.items():
        col = f"car_{label}"
        if col not in merged.columns:
            continue
        sub = merged[[stress_col, col]].dropna()
        if len(sub) < 6:
            caveats.append(f"window {label}: only {len(sub)} usable calls, skipped")
            continue
        s = sub[stress_col].to_numpy(dtype=float)
        c = sub[col].to_numpy(dtype=float)

        rho, p = sps.spearmanr(s, c)
        top, bottom = _tercile_means(s, c)
        spread = top - bottom
        perm_p = _permutation_spread_p(s, c, spread, seed=seed, n_iter=n_permutations)

        results.append(
            TestResult(
                window=window,
                label=label,
                n=len(sub),
                spearman_rho=float(rho),
                spearman_p=float(p),
                top_tercile_mean=top,
                bottom_tercile_mean=bottom,
                spread=spread,
                permutation_p=perm_p,
                is_placebo=(label == placebo_label.replace("car_", "")),
            )
        )

    n_calls = int(merged[stress_col].notna().sum())
    underpowered = n_calls < min_calls
    if underpowered:
        caveats.append(
            f"{n_calls} calls is below MIN_CALLS_FOR_INFERENCE={min_calls}; "
            "p-values are reported for completeness but should not be interpreted"
        )
    if len(results) > 1:
        caveats.append(
            f"{len(results)} tests were run on the same {n_calls} calls; with no "
            "multiple-comparison correction, expect roughly one false positive per "
            "20 tests at p<0.05"
        )
    caveats.append(
        "stress scores are z-scored across this panel, so they are relative to "
        "these calls and will shift if calls are added or removed"
    )

    return StudySummary(
        results=results,
        n_calls=n_calls,
        n_tests=len(results),
        underpowered=underpowered,
        min_calls_required=min_calls,
        caveats=caveats,
    )


def company_level_test(
    merged: pd.DataFrame,
    *,
    stress_col: str = "composite",
    car_col: str = "car_0_1",
    group_col: str = "ticker",
    seed: int = 7,
    n_permutations: int = 10_000,
) -> dict[str, Any]:
    """The same test with one row per company instead of one per call.

    Several quarters of the same company are not independent observations. The
    same CEO, the same speaking style, the same business, often the same
    analysts: a permutation test over calls treats them as exchangeable and so
    reports a sample larger than the one that exists. With 24 calls drawn from
    9 companies the effective sample is nearer 9, and a p-value computed on 24
    is optimistic.

    Averaging each company's calls to a single point is the blunt, conservative
    fix. It throws away within-company variation, which is real signal, but it
    cannot overstate the evidence. Report it beside the call-level result; where
    the two disagree, believe this one.
    """
    needed = {stress_col, car_col, group_col}
    missing = needed - set(merged.columns)
    if missing:
        return {"error": f"missing columns {sorted(missing)}"}

    sub = merged[[stress_col, car_col, group_col]].dropna()
    if sub.empty:
        return {"error": "no rows with both a score and a return"}

    agg = sub.groupby(group_col).agg(
        stress=(stress_col, "mean"), car=(car_col, "mean"), n_calls=(stress_col, "size")
    )
    n_companies = len(agg)
    if n_companies < 4:
        return {
            "n_companies": n_companies,
            "n_calls": len(sub),
            "error": f"only {n_companies} companies; too few to test",
        }

    from scipy import stats as sps

    s = agg["stress"].to_numpy(dtype=float)
    c = agg["car"].to_numpy(dtype=float)
    rho, p = sps.spearmanr(s, c)

    rng = np.random.default_rng(seed)
    observed = abs(float(rho))
    hits = sum(
        1
        for _ in range(n_permutations)
        if abs(float(sps.spearmanr(rng.permutation(s), c)[0])) >= observed
    )
    perm_p = (hits + 1) / (n_permutations + 1)

    return {
        "n_calls": len(sub),
        "n_companies": n_companies,
        "calls_per_company": round(len(sub) / n_companies, 2),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": round(float(p), 4),
        "permutation_p": round(perm_p, 4),
        "window": car_col,
    }


def clustering_caveat(merged: pd.DataFrame, group_col: str = "ticker") -> str | None:
    """Warn when calls repeat per company, which inflates the call-level n."""
    if group_col not in merged.columns:
        return None
    n_calls, n_groups = len(merged), int(merged[group_col].nunique())
    if n_groups == 0 or n_calls == n_groups:
        return None
    return (
        f"{n_calls} calls come from only {n_groups} companies "
        f"({n_calls / n_groups:.1f} per company). Quarters of the same company share "
        "a speaker and a business and are not independent, so the call-level "
        "p-values are optimistic; the company-level test is the conservative read."
    )


def results_frame(summary: StudySummary) -> pd.DataFrame:
    """Tabular view of the test results, for printing and the HTML report."""
    if not summary.results:
        return pd.DataFrame()
    return pd.DataFrame(
        [
            {
                "window": f"[{r.window[0]},{r.window[1]}]",
                "label": r.label + (" (placebo)" if r.is_placebo else ""),
                "n": r.n,
                "spearman_rho": round(r.spearman_rho, 4),
                "spearman_p": round(r.spearman_p, 4),
                "top_tercile_car": round(r.top_tercile_mean, 5),
                "bottom_tercile_car": round(r.bottom_tercile_mean, 5),
                "spread": round(r.spread, 5),
                "permutation_p": round(r.permutation_p, 4),
            }
            for r in summary.results
        ]
    )
