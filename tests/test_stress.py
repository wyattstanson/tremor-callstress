"""Composite scoring: differencing, sign orientation, and the leakage guard."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from callstress.models import FeatureBlock
from callstress.stress import (
    COMPOSITE_FEATURES,
    FEATURE_PRIORS,
    PRIORS_BY_NAME,
    LeakageError,
    assert_no_market_data,
    call_deltas,
    merge_blocks,
    score_panel,
)


class TestLeakageGuard:
    """The scorer must be structurally incapable of seeing an outcome."""

    @pytest.mark.parametrize(
        "col",
        [
            "car_0_1", "raw_return", "abnormal_return", "fwd_return_5d",
            "beta", "alpha", "close", "volume", "price_move", "excess_ret", "pnl",
        ],
    )
    def test_rejects_market_columns(self, col):
        df = pd.DataFrame({"hedge_rate": [1.0, 2.0], col: [0.1, 0.2]})
        with pytest.raises(LeakageError, match="market-derived"):
            assert_no_market_data(df)

    def test_allows_pure_feature_frames(self):
        df = pd.DataFrame({"hedge_rate": [1.0], "f0_median_st": [0.5]})
        assert_no_market_data(df)  # must not raise

    def test_score_panel_refuses_a_leaked_panel(self):
        deltas = {
            f"c{i}": {"hedge_rate": float(i), "car_0_1": 0.01 * i} for i in range(5)
        }
        with pytest.raises(LeakageError):
            score_panel(deltas)


class TestPriorTable:
    def test_every_direction_is_plus_or_minus_one(self):
        assert all(p.direction in (1, -1) for p in FEATURE_PRIORS)

    def test_every_prior_explains_itself(self):
        assert all(len(p.rationale) > 15 for p in FEATURE_PRIORS)

    def test_names_are_unique(self):
        names = [p.name for p in FEATURE_PRIORS]
        assert len(names) == len(set(names))

    def test_excluded_features_are_documented_as_excluded(self):
        """A feature kept out of the composite must say why."""
        for p in FEATURE_PRIORS:
            if not p.in_composite:
                assert any(
                    word in p.rationale.lower()
                    for word in ("ambiguous", "ambiguity", "redundant", "subsumed",
                                 "weak", "confounded", "whisper", "asr",
                                 "not reliable", "sensitiv", "double-counts",
                                 "robustness", "double-edged", "cleanup", "artifact")
                ), f"{p.name} is excluded without a stated reason"

    def test_composite_spans_several_channels(self):
        channels = {PRIORS_BY_NAME[f].channel for f in COMPOSITE_FEATURES}
        assert len(channels) >= 3


class TestCallDeltas:
    def test_subtracts_prepared_from_qa(self):
        deltas, _ = call_deltas({"hedge_rate": 10.0}, {"hedge_rate": 14.0})
        assert deltas["hedge_rate"] == pytest.approx(4.0)

    def test_skips_features_missing_from_one_section(self):
        deltas, _ = call_deltas({"hedge_rate": 1.0}, {"negation_rate": 2.0})
        assert deltas == {}

    def test_skips_non_finite_values(self):
        deltas, warns = call_deltas(
            {"hedge_rate": float("nan")}, {"hedge_rate": 2.0}
        )
        assert "hedge_rate" not in deltas
        assert any("non-finite" in w for w in warns)

    def test_never_differences_identity_features(self):
        """f0_median_hz identifies the speaker; differencing it is meaningless."""
        deltas, _ = call_deltas({"f0_median_hz": 110.0}, {"f0_median_hz": 180.0})
        assert "f0_median_hz" not in deltas

    def test_ignores_unknown_features(self):
        deltas, _ = call_deltas({"not_a_feature": 1.0}, {"not_a_feature": 5.0})
        assert deltas == {}

    def test_warns_about_missing_composite_features(self):
        _, warns = call_deltas({"hedge_rate": 1.0}, {"hedge_rate": 2.0})
        assert any("composite features" in w for w in warns)


class TestMergeBlocks:
    def test_merges_blocks_and_dicts(self):
        block = FeatureBlock(kind="acoustic", values={"f0_std_st": 1.5})
        merged = merge_blocks(block, {"pause_mean_s": 0.4}, None)
        assert merged == {"f0_std_st": 1.5, "pause_mean_s": 0.4}

    def test_drops_non_finite(self):
        merged = merge_blocks({"a": float("inf"), "b": float("nan"), "c": 1.0})
        assert merged == {"c": 1.0}


class TestScorePanel:
    def _panel(self, n: int = 10) -> dict[str, dict[str, float]]:
        """A panel where call i has a monotonically rising value on every feature."""
        feats = list(COMPOSITE_FEATURES)
        return {
            f"c{i}": {f: float(i) for f in feats}
            for i in range(n)
        }

    def test_orientation_positive_features_raise_the_score(self):
        """A feature with direction +1 must push the composite up as it rises."""
        deltas = {f"c{i}": {"hedge_rate": float(i), "deflection_rate": float(i),
                            "pause_mean_s": float(i), "pause_rate_per_min": float(i)}
                  for i in range(8)}
        panel = score_panel(deltas, min_channel_features=2)
        scores = panel.scores["composite"]
        assert scores["c7"] > scores["c0"]

    def test_orientation_negative_features_lower_the_score(self):
        """hnr_proxy_db and voiced_fraction are direction -1.

        A clearer, more fully-voiced delivery in Q&A than in prepared remarks
        means LESS stress, so the composite must fall as they rise.
        """
        deltas = {
            f"c{i}": {"hnr_proxy_db": float(i), "voiced_fraction": float(i)}
            for i in range(8)
        }
        panel = score_panel(deltas, min_channel_features=2)
        scores = panel.scores["composite"]
        assert scores["c7"] < scores["c0"]

    def test_drops_zero_variance_features(self):
        deltas = {f"c{i}": {"hedge_rate": float(i), "deflection_rate": 5.0,
                            "negation_rate": float(i), "we_i_ratio": float(i)}
                  for i in range(8)}
        panel = score_panel(deltas, min_channel_features=2)
        assert any("zero-variance" in n for n in panel.notes)
        assert "deflection_rate" not in panel.oriented_z.columns

    def test_drops_sparsely_covered_features(self):
        deltas = {f"c{i}": {"hedge_rate": float(i), "deflection_rate": float(i),
                            "negation_rate": float(i)} for i in range(8)}
        deltas["c0"]["we_i_ratio"] = 1.0  # present in 1 of 8 calls
        panel = score_panel(deltas, min_feature_coverage=0.5, min_channel_features=2)
        assert "we_i_ratio" not in panel.oriented_z.columns
        assert any("under 50%" in n for n in panel.notes)

    def test_scores_are_centred_near_zero(self):
        panel = score_panel(self._panel(12))
        assert abs(float(panel.scores["composite"].mean())) < 1e-9

    def test_reports_channel_subscores(self):
        panel = score_panel(self._panel(12))
        for ch in ("ch_acoustic", "ch_linguistic", "ch_sentiment", "ch_timing"):
            assert ch in panel.scores.columns

    def test_warns_on_tiny_panels(self):
        panel = score_panel(self._panel(2))
        assert any("not meaningful" in n for n in panel.notes)

    def test_counts_features_used_per_call(self):
        panel = score_panel(self._panel(10))
        assert (panel.scores["n_features_used"] > 0).all()

    def test_excluded_features_never_vote(self):
        """filler_rate is in the prior table but must not reach the composite."""
        deltas = {f"c{i}": {"filler_rate": float(i) * 100} for i in range(8)}
        with pytest.raises(ValueError, match="no composite-eligible feature"):
            score_panel(deltas)

    def test_pca_agrees_in_sign_with_equal_weights(self):
        deltas = {f"c{i}": {"hedge_rate": float(i), "deflection_rate": float(i),
                            "pause_mean_s": float(i), "pause_rate_per_min": float(i)}
                  for i in range(12)}
        eq = score_panel(deltas, method="equal", min_channel_features=2)
        pca = score_panel(deltas, method="pca", min_channel_features=2)
        corr = np.corrcoef(
            eq.scores["composite"].to_numpy(), pca.scores["composite"].to_numpy()
        )[0, 1]
        assert corr > 0.9

    def test_rejects_an_unknown_method(self):
        with pytest.raises(ValueError, match="unknown method"):
            score_panel(self._panel(6), method="magic")

    def test_rejects_an_empty_panel(self):
        with pytest.raises(ValueError, match="no calls to score"):
            score_panel({})

    def test_notes_mention_the_relative_nature_of_scores(self):
        panel = score_panel(self._panel(10))
        assert any("features across" in n or "composite from" in n for n in panel.notes)
