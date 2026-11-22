"""Event-study correctness: day zero, windows, beta, abnormal returns."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from callstress.eventstudy import (
    EventStudyError,
    _permutation_spread_p,
    _tercile_means,
    cumulative_abnormal_return,
    fit_market_model,
    resolve_event_day,
    run_tests,
    to_returns,
    window_slice,
)
from callstress.models import CallTiming


@pytest.fixture
def trading_days() -> pd.DatetimeIndex:
    """Weekdays only, so the fixture behaves like a real exchange calendar."""
    return pd.DatetimeIndex(pd.bdate_range("2026-01-01", "2026-06-30"))


class TestEventDay:
    def test_after_close_moves_to_next_session(self, trading_days):
        # Thursday 2026-03-05 after close -> Friday 2026-03-06.
        got = resolve_event_day(date(2026, 3, 5), CallTiming.AFTER_CLOSE, trading_days)
        assert got == pd.Timestamp("2026-03-06")

    def test_before_open_reacts_same_day(self, trading_days):
        got = resolve_event_day(date(2026, 3, 5), CallTiming.BEFORE_OPEN, trading_days)
        assert got == pd.Timestamp("2026-03-05")

    def test_intraday_reacts_same_day(self, trading_days):
        got = resolve_event_day(date(2026, 3, 5), CallTiming.INTRADAY, trading_days)
        assert got == pd.Timestamp("2026-03-05")

    def test_after_close_on_friday_skips_the_weekend(self, trading_days):
        # Friday 2026-03-06 after close -> Monday 2026-03-09, not Saturday.
        got = resolve_event_day(date(2026, 3, 6), CallTiming.AFTER_CLOSE, trading_days)
        assert got == pd.Timestamp("2026-03-09")

    def test_before_open_on_a_weekend_moves_forward(self, trading_days):
        # Sunday is not a session; the next one is Monday.
        got = resolve_event_day(date(2026, 3, 8), CallTiming.BEFORE_OPEN, trading_days)
        assert got == pd.Timestamp("2026-03-09")

    def test_timing_changes_the_answer(self, trading_days):
        """The whole reason CallTiming is mandatory in the manifest."""
        d = date(2026, 3, 5)
        after = resolve_event_day(d, CallTiming.AFTER_CLOSE, trading_days)
        before = resolve_event_day(d, CallTiming.BEFORE_OPEN, trading_days)
        assert after != before

    def test_raises_past_the_end_of_the_data(self, trading_days):
        with pytest.raises(EventStudyError, match="no trading day on or after"):
            resolve_event_day(date(2027, 1, 1), CallTiming.AFTER_CLOSE, trading_days)


class TestWindowSlice:
    def test_single_day_window(self, trading_days):
        days = window_slice(trading_days, pd.Timestamp("2026-03-05"), (0, 0))
        assert list(days) == [pd.Timestamp("2026-03-05")]

    def test_forward_window_counts_sessions_not_calendar_days(self, trading_days):
        days = window_slice(trading_days, pd.Timestamp("2026-03-05"), (0, 5))
        assert len(days) == 6
        assert days[0] == pd.Timestamp("2026-03-05")
        # Six sessions from Thursday crosses a weekend.
        assert days[-1] == pd.Timestamp("2026-03-12")

    def test_negative_window_is_strictly_before(self, trading_days):
        days = window_slice(trading_days, pd.Timestamp("2026-03-05"), (-5, -1))
        assert len(days) == 5
        assert all(d < pd.Timestamp("2026-03-05") for d in days)

    def test_raises_when_window_runs_off_the_start(self, trading_days):
        with pytest.raises(EventStudyError, match="runs past"):
            window_slice(trading_days, trading_days[1], (-150, -30))

    def test_raises_on_a_non_trading_event_day(self, trading_days):
        with pytest.raises(EventStudyError, match="not a trading day"):
            window_slice(trading_days, pd.Timestamp("2026-03-08"), (0, 0))


class TestMarketModel:
    def test_recovers_a_known_beta(self):
        rng = np.random.default_rng(0)
        idx = pd.bdate_range("2025-01-01", periods=200)
        bench = pd.Series(rng.normal(0, 0.01, 200), index=idx)
        stock = 0.0004 + 1.8 * bench + rng.normal(0, 1e-5, 200)
        model = fit_market_model(stock, bench, min_days=60)
        assert model.beta == pytest.approx(1.8, abs=0.02)
        assert model.alpha == pytest.approx(0.0004, abs=1e-4)
        assert model.r_squared > 0.99
        assert model.n_days == 200

    def test_raises_when_estimation_window_too_short(self):
        idx = pd.bdate_range("2025-01-01", periods=10)
        s = pd.Series(np.zeros(10), index=idx)
        with pytest.raises(EventStudyError, match="need 60"):
            fit_market_model(s, s, min_days=60)

    def test_only_overlapping_days_are_used(self):
        rng = np.random.default_rng(1)
        idx = pd.bdate_range("2025-01-01", periods=100)
        bench = pd.Series(rng.normal(0, 0.01, 100), index=idx)
        stock = pd.Series(bench.to_numpy(), index=idx).iloc[:70]
        model = fit_market_model(stock, bench, min_days=60)
        assert model.n_days == 70


class TestAbnormalReturn:
    def test_zero_when_stock_matches_the_model(self):
        """A stock that behaves exactly as predicted has no abnormal return."""
        idx = pd.bdate_range("2026-03-02", periods=5)
        bench = pd.Series([0.01, -0.02, 0.005, 0.0, 0.015], index=idx)
        model = fit_market_model(
            pd.Series(np.tile(bench.to_numpy(), 20), index=pd.bdate_range("2025-01-01", periods=100)),
            pd.Series(np.tile(bench.to_numpy(), 20), index=pd.bdate_range("2025-01-01", periods=100)),
            min_days=60,
        )
        stock = model.alpha + model.beta * bench
        car, raw, b = cumulative_abnormal_return(stock, bench, model, idx)
        assert car == pytest.approx(0.0, abs=1e-9)
        assert b == pytest.approx(bench.sum())

    def test_market_move_is_stripped_out(self):
        """A stock that only moved because the market moved is not abnormal."""
        from callstress.eventstudy import MarketModel

        idx = pd.bdate_range("2026-03-02", periods=3)
        bench = pd.Series([-0.05, -0.03, -0.02], index=idx)
        model = MarketModel(alpha=0.0, beta=1.0, n_days=100, r_squared=0.9)
        stock = bench.copy()
        car, raw, _ = cumulative_abnormal_return(stock, bench, model, idx)
        assert raw == pytest.approx(-0.10)   # the stock fell 10%
        assert car == pytest.approx(0.0)     # but none of it was abnormal

    def test_beta_scales_the_expectation(self):
        from callstress.eventstudy import MarketModel

        idx = pd.bdate_range("2026-03-02", periods=2)
        bench = pd.Series([0.10, 0.0], index=idx)
        model = MarketModel(alpha=0.0, beta=2.0, n_days=100, r_squared=0.9)
        # A beta-2 stock is expected to rise 20%; rising 15% is -5% abnormal.
        stock = pd.Series([0.15, 0.0], index=idx)
        car, _, _ = cumulative_abnormal_return(stock, bench, model, idx)
        assert car == pytest.approx(-0.05)

    def test_raises_when_window_has_no_stock_data(self):
        from callstress.eventstudy import MarketModel

        idx = pd.bdate_range("2026-03-02", periods=2)
        model = MarketModel(0.0, 1.0, 100, 0.9)
        empty = pd.Series(dtype=float)
        with pytest.raises(EventStudyError, match="no stock returns"):
            cumulative_abnormal_return(empty, pd.Series([0.0, 0.0], index=idx), model, idx)


class TestReturnsHelper:
    def test_pct_change_drops_the_first_day(self):
        closes = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range("2026-01-01", periods=3))
        r = to_returns(closes)
        assert len(r) == 2
        assert r.iloc[0] == pytest.approx(0.10)
        assert r.iloc[1] == pytest.approx(-0.10)


class TestStatistics:
    def test_tercile_means_split_high_and_low(self):
        stress = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        car = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        top, bottom = _tercile_means(stress, car)
        assert top == pytest.approx(1.0)
        assert bottom == pytest.approx(0.0)

    def test_permutation_p_is_small_for_a_strong_relationship(self):
        stress = np.arange(30, dtype=float)
        car = np.arange(30, dtype=float) / 100.0
        observed = _tercile_means(stress, car)
        spread = observed[0] - observed[1]
        p = _permutation_spread_p(stress, car, spread, seed=1, n_iter=2000)
        assert p < 0.01

    def test_permutation_p_is_large_for_noise(self):
        rng = np.random.default_rng(7)
        stress = rng.normal(size=40)
        car = rng.normal(size=40)
        top, bottom = _tercile_means(stress, car)
        p = _permutation_spread_p(stress, car, top - bottom, seed=2, n_iter=2000)
        assert p > 0.10

    def test_permutation_p_is_nan_for_tiny_samples(self):
        s = np.array([1.0, 2.0, 3.0])
        assert np.isnan(_permutation_spread_p(s, s, 1.0, seed=0, n_iter=10))


class TestRunTests:
    def _panel(self, n: int = 40, signal: bool = False) -> pd.DataFrame:
        rng = np.random.default_rng(3)
        stress = rng.normal(size=n)
        car = stress * 0.02 if signal else rng.normal(size=n) * 0.02
        return pd.DataFrame(
            {"composite": stress, "car_0_1": car, "car_pre": rng.normal(size=n) * 0.02},
            index=[f"c{i}" for i in range(n)],
        )

    def test_flags_underpowered_panels(self):
        summary = run_tests(
            self._panel(10), windows={"0_1": (0, 1)}, min_calls=30, n_permutations=500
        )
        assert summary.underpowered
        assert "UNDERPOWERED" in summary.verdict()

    def test_reports_no_power_on_noise(self):
        summary = run_tests(
            self._panel(40, signal=False),
            windows={"0_1": (0, 1), "pre": (-5, -1)},
            min_calls=30,
            n_permutations=2000,
        )
        assert not summary.underpowered
        assert "NO PREDICTIVE POWER" in summary.verdict()

    def test_detects_a_planted_relationship(self):
        summary = run_tests(
            self._panel(40, signal=True),
            windows={"0_1": (0, 1), "pre": (-5, -1)},
            min_calls=30,
            n_permutations=2000,
        )
        real = [r for r in summary.results if not r.is_placebo]
        assert real[0].spearman_rho > 0.8
        assert real[0].permutation_p < 0.05

    def test_marks_the_placebo_window(self):
        summary = run_tests(
            self._panel(40), windows={"0_1": (0, 1), "pre": (-5, -1)},
            min_calls=30, n_permutations=500,
        )
        assert [r.is_placebo for r in summary.results] == [False, True]

    def test_warns_about_multiple_comparisons(self):
        summary = run_tests(
            self._panel(40), windows={"0_1": (0, 1), "pre": (-5, -1)},
            min_calls=30, n_permutations=500,
        )
        assert any("multiple-comparison" in c or "false positive" in c for c in summary.caveats)

    def test_skips_windows_with_too_few_calls(self):
        summary = run_tests(
            self._panel(4), windows={"0_1": (0, 1)}, min_calls=30, n_permutations=100
        )
        assert summary.results == []
        assert any("usable calls, skipped" in c for c in summary.caveats)


class TestCompanyClustering:
    """Several quarters of one company are not independent observations."""

    def _panel(self, per_company: dict[str, int], seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        rows = []
        for tk, n in per_company.items():
            for q in range(n):
                rows.append({"ticker": tk, "composite": rng.normal(),
                             "car_0_1": rng.normal() * 0.02})
        return pd.DataFrame(rows, index=[f"c{i}" for i in range(len(rows))])

    def test_caveat_fires_when_companies_repeat(self):
        from callstress.eventstudy import clustering_caveat
        msg = clustering_caveat(self._panel({"AAPL": 3, "MSFT": 3, "KO": 3}))
        assert msg is not None
        assert "9 calls come from only 3 companies" in msg
        assert "optimistic" in msg

    def test_no_caveat_when_every_call_is_a_different_company(self):
        from callstress.eventstudy import clustering_caveat
        assert clustering_caveat(self._panel({"A": 1, "B": 1, "C": 1})) is None

    def test_no_caveat_without_a_group_column(self):
        from callstress.eventstudy import clustering_caveat
        df = pd.DataFrame({"composite": [1.0], "car_0_1": [0.0]})
        assert clustering_caveat(df) is None

    def test_company_test_collapses_to_one_row_per_company(self):
        from callstress.eventstudy import company_level_test
        res = company_level_test(
            self._panel({"A": 3, "B": 3, "C": 3, "D": 3, "E": 3}), n_permutations=300
        )
        assert res["n_calls"] == 15
        assert res["n_companies"] == 5
        assert res["calls_per_company"] == 3.0

    def test_company_test_refuses_too_few_companies(self):
        from callstress.eventstudy import company_level_test
        res = company_level_test(self._panel({"A": 5, "B": 5}), n_permutations=100)
        assert "too few to test" in res["error"]

    def test_company_test_reports_missing_columns(self):
        from callstress.eventstudy import company_level_test
        res = company_level_test(pd.DataFrame({"composite": [1.0]}), n_permutations=10)
        assert "missing columns" in res["error"]

    def test_company_test_detects_a_planted_company_level_signal(self):
        from callstress.eventstudy import company_level_test
        rows = []
        for i, tk in enumerate("ABCDEFGH"):
            for q in range(2):
                rows.append({"ticker": tk, "composite": float(i),
                             "car_0_1": float(i) * 0.01})
        df = pd.DataFrame(rows, index=[f"c{i}" for i in range(len(rows))])
        res = company_level_test(df, n_permutations=2000)
        assert res["spearman_rho"] > 0.95
        assert res["permutation_p"] < 0.05
