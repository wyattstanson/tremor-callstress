"""Acoustic connector: the shared pitch reference, span selection, timing.

Two invariants here are documented in the module as subtle and fatal, and both
get a regression test that fails loudly if the behaviour reverts.

1. THE SHARED PITCH REFERENCE. Pitch is reported in semitones relative to one
   zero-point shared by both sections. If each section were normalised to its
   own median, `f0_median_st` would be 0 for both BY CONSTRUCTION, and a rise in
   pitch level - the best-supported vocal stress marker in the literature -
   would silently vanish from the feature set without any error.

2. GAPS ARE MEASURED WITHIN AN UTTERANCE, NEVER ACROSS. A speaker's Q&A answers
   are separated by the analyst's questions, which are deliberately excluded.
   Flattening the words into one list makes the hole where a question sat look
   like a single enormous hesitation. Per the module docstring this inverted the
   entire timing channel in testing.

The synthetic voice is a harmonic stack rather than a pure sine because pyin is
a probabilistic pitch tracker and tracks harmonic-rich signals far more
reliably. Verified: built at 120 Hz it recovers 120.000 Hz.
"""
from __future__ import annotations

import numpy as np
import pytest

from callstress.connectors.acoustic import PROXY_FEATURES, LibrosaAcousticExtractor
from callstress.connectors.base import AcousticExtractor
from callstress.models import AudioClip, Word

SR = 16_000


def _voice(f0_hz: float, seconds: float = 2.0, sr: int = SR) -> np.ndarray:
    """A harmonic stack at `f0_hz`: a crude but reliably trackable voice."""
    t = np.arange(int(sr * seconds)) / sr
    x = sum(np.sin(2 * np.pi * f0_hz * k * t) / k for k in range(1, 9))
    return (0.5 * np.asarray(x) / np.max(np.abs(x))).astype(np.float32)


def _clip(f0_hz: float, seconds: float = 2.0) -> AudioClip:
    return AudioClip(
        samples=_voice(f0_hz, seconds), sample_rate=SR, path=f"/tmp/{f0_hz}.wav", sha256="s"
    )


def _words(times: list[tuple[float, float]]) -> list[Word]:
    return [Word(text=f"w{i}", start=s, end=e) for i, (s, e) in enumerate(times)]


# --------------------------------------------------------------------------- #
# invariant 1: the shared pitch reference
# --------------------------------------------------------------------------- #
class TestSharedPitchReference:
    """The whole within-call measurement rests on this."""

    def test_baseline_reports_its_own_median_as_the_reference(self):
        """Called with no reference, the section's own median becomes the
        zero-point and is reported back for the comparison section to reuse."""
        fb = LibrosaAcousticExtractor().extract(_clip(120.0), [(0.0, 2.0)])
        assert fb.values["f0_median_hz"] == pytest.approx(120.0, abs=2.0)
        assert fb.values["f0_reference_hz"] == pytest.approx(fb.values["f0_median_hz"])
        assert fb.values["f0_median_st"] == pytest.approx(0.0, abs=0.1)

    def test_a_raised_section_measures_the_real_semitone_shift(self):
        """120 Hz -> 170 Hz is 12*log2(170/120) = 6.03 semitones."""
        ex = LibrosaAcousticExtractor()
        ref = ex.extract(_clip(120.0), [(0.0, 2.0)]).values["f0_median_hz"]
        qa = ex.extract(_clip(170.0), [(0.0, 2.0)], reference_hz=ref)
        assert qa.values["f0_median_st"] == pytest.approx(6.03, abs=0.3)

    def test_normalising_each_section_to_itself_would_erase_the_signal(self):
        """The regression guard. Extracting the raised section WITHOUT the
        baseline reference returns 0 semitones - the bug this design avoids -
        while passing the reference recovers the true 6 semitone rise. If these
        two ever agree, the pitch channel has been silently zeroed out."""
        ex = LibrosaAcousticExtractor()
        ref = ex.extract(_clip(120.0), [(0.0, 2.0)]).values["f0_median_hz"]

        self_normalised = ex.extract(_clip(170.0), [(0.0, 2.0)])
        shared_reference = ex.extract(_clip(170.0), [(0.0, 2.0)], reference_hz=ref)

        assert self_normalised.values["f0_median_st"] == pytest.approx(0.0, abs=0.1)
        assert shared_reference.values["f0_median_st"] > 5.0
        assert shared_reference.values["f0_median_st"] != pytest.approx(
            self_normalised.values["f0_median_st"], abs=1.0
        )

    def test_a_lowered_section_is_negative(self):
        """Direction matters: the sign is what the priors read."""
        ex = LibrosaAcousticExtractor()
        ref = ex.extract(_clip(170.0), [(0.0, 2.0)]).values["f0_median_hz"]
        assert ex.extract(_clip(120.0), [(0.0, 2.0)], reference_hz=ref).values[
            "f0_median_st"
        ] < -5.0

    def test_the_reference_used_is_reported_in_the_notes(self):
        """Provenance: the report must be able to say what the zero-point was."""
        ex = LibrosaAcousticExtractor()
        fb = ex.extract(_clip(150.0), [(0.0, 2.0)], reference_hz=120.0)
        assert fb.values["f0_reference_hz"] == pytest.approx(120.0)
        assert "120" in fb.notes


class TestHzToSemitones:
    def test_an_octave_is_twelve_semitones(self):
        out = LibrosaAcousticExtractor._hz_to_semitones(np.array([200.0]), 100.0)
        assert out[0] == pytest.approx(12.0)

    def test_the_reference_itself_is_zero(self):
        out = LibrosaAcousticExtractor._hz_to_semitones(np.array([100.0]), 100.0)
        assert out[0] == pytest.approx(0.0)

    def test_a_non_positive_reference_returns_empty_rather_than_infinity(self):
        """log2 of a division by zero would poison every downstream statistic."""
        assert LibrosaAcousticExtractor._hz_to_semitones(np.array([100.0]), 0.0).size == 0
        assert LibrosaAcousticExtractor._hz_to_semitones(np.array([100.0]), -5.0).size == 0


# --------------------------------------------------------------------------- #
# invariant 2: timing from word stamps
# --------------------------------------------------------------------------- #
class TestTimingFeatures:
    def test_gaps_are_measured_within_an_utterance_not_across(self):
        """Two short answers a minute apart. The 59s hole between them holds an
        analyst's question and must not register as hesitation.

        Flattening would give words_per_min_wall = 4/61*60 = 3.9 and a ~59s mean
        pause. Measuring within utterances gives 4/2*60 = 120 and sub-second
        pauses."""
        groups = [
            _words([(0.0, 0.4), (0.5, 1.0)]),
            _words([(60.0, 60.4), (60.5, 61.0)]),
        ]
        out = LibrosaAcousticExtractor().timing_features(groups)
        assert out["words_per_min_wall"] == pytest.approx(120.0, abs=1.0)
        assert out["pause_mean_s"] < 1.0
        assert out["pause_total_frac"] < 1.0

    def test_the_denominator_excludes_the_excluded_questions(self):
        """measured_span is the summed duration of measured utterances, not
        wall-clock across the section."""
        near = [_words([(0.0, 0.4), (0.5, 1.0)]), _words([(2.0, 2.4), (2.5, 3.0)])]
        far = [_words([(0.0, 0.4), (0.5, 1.0)]), _words([(600.0, 600.4), (600.5, 601.0)])]
        a = LibrosaAcousticExtractor().timing_features(near)
        b = LibrosaAcousticExtractor().timing_features(far)
        # Moving the second answer ten minutes later changes nothing, because
        # the gap between answers is never measured.
        assert a["words_per_min_wall"] == pytest.approx(b["words_per_min_wall"])
        assert a["pause_rate_per_min"] == pytest.approx(b["pause_rate_per_min"])

    def test_a_genuinely_halting_speaker_scores_more_pause_than_a_fluent_one(self):
        """Direction check on the channel as a whole."""
        fluent = [_words([(0.0, 0.4), (0.45, 0.85), (0.9, 1.3), (1.35, 1.75)])]
        halting = [_words([(0.0, 0.4), (1.4, 1.8), (2.8, 3.2), (4.2, 4.6)])]
        f = LibrosaAcousticExtractor().timing_features(fluent)
        h = LibrosaAcousticExtractor().timing_features(halting)
        assert h["pause_total_frac"] > f["pause_total_frac"]
        assert h["words_per_min_wall"] < f["words_per_min_wall"]

    def test_only_gaps_above_the_threshold_count_as_pauses(self):
        """Thresholds sit well clear of the gap values on purpose: 0.5 - 0.4
        evaluates to 0.04999999999999999 in binary floating point, so a
        threshold of exactly 0.05 would make this test's result an artefact of
        float representation rather than of the behaviour being checked."""
        words = [_words([(0.0, 0.4), (0.5, 0.9), (1.6, 2.0)])]  # gaps ~0.1 and 0.7
        ex = LibrosaAcousticExtractor()
        lenient = ex.timing_features(words, pause_threshold_s=0.01)
        strict = ex.timing_features(words, pause_threshold_s=0.5)
        assert lenient["pause_rate_per_min"] > strict["pause_rate_per_min"]

    def test_groups_with_fewer_than_two_words_are_dropped(self):
        """One word yields no gap, so it cannot contribute and would otherwise
        distort the denominator."""
        assert LibrosaAcousticExtractor().timing_features([_words([(0.0, 0.4)])]) == {}

    def test_no_groups_returns_empty_rather_than_nan(self):
        assert LibrosaAcousticExtractor().timing_features([]) == {}

    def test_zero_length_utterance_returns_empty(self):
        """A degenerate span must not divide by zero."""
        assert LibrosaAcousticExtractor().timing_features([_words([(5.0, 5.0), (5.0, 5.0)])]) == {}

    def test_speaking_rate_excludes_silence(self):
        """words_per_min_speaking divides by phonation time, so it stays high
        for a slow speaker who pauses a lot; wall-clock rate does not."""
        out = LibrosaAcousticExtractor().timing_features(
            [_words([(0.0, 0.5), (2.0, 2.5), (4.0, 4.5)])]
        )
        assert out["words_per_min_speaking"] > out["words_per_min_wall"]

    def test_negative_gaps_from_overlapping_stamps_are_discarded(self):
        """Whisper occasionally emits a word that starts before the last ended.
        A negative gap would shrink pause totals rather than being ignored."""
        out = LibrosaAcousticExtractor().timing_features(
            [_words([(0.0, 1.0), (0.5, 1.5), (2.0, 2.5)])]
        )
        assert out["pause_total_frac"] >= 0.0
        assert np.isfinite(out["gap_std_s"])


# --------------------------------------------------------------------------- #
# span selection
# --------------------------------------------------------------------------- #
class TestSpanSelection:
    def test_drops_spans_below_the_minimum(self):
        ex = LibrosaAcousticExtractor(min_span_s=1.0)
        assert ex._select_spans([(0.0, 0.5), (1.0, 3.0), (5.0, 5.2)]) == [(1.0, 3.0)]

    def test_keeps_everything_under_the_cap(self):
        ex = LibrosaAcousticExtractor(max_analysis_s=100.0)
        spans = [(float(i) * 10, float(i) * 10 + 5) for i in range(5)]
        assert ex._select_spans(spans) == spans

    def test_caps_total_analysed_duration(self):
        ex = LibrosaAcousticExtractor(max_analysis_s=20.0)
        spans = [(float(i) * 10, float(i) * 10 + 5) for i in range(20)]
        picked = ex._select_spans(spans)
        assert sum(e - s for s, e in picked) <= 25.0  # stops at the first span past the cap
        assert len(picked) < len(spans)

    def test_selection_is_deterministic_across_instances(self):
        """Stated invariant: a run that changed its own sample between
        invocations would make the published scores irreproducible."""
        spans = [(float(i) * 10, float(i) * 10 + 5) for i in range(40)]
        a = LibrosaAcousticExtractor(max_analysis_s=30.0)._select_spans(spans)
        b = LibrosaAcousticExtractor(max_analysis_s=30.0)._select_spans(spans)
        assert a == b

    def test_a_different_seed_can_pick_a_different_subset(self):
        spans = [(float(i) * 10, float(i) * 10 + 5) for i in range(40)]
        a = LibrosaAcousticExtractor(max_analysis_s=30.0, random_seed=1)._select_spans(spans)
        b = LibrosaAcousticExtractor(max_analysis_s=30.0, random_seed=99)._select_spans(spans)
        assert a != b

    def test_selected_spans_come_back_in_time_order(self):
        """Sampling permutes, so the result is re-sorted; downstream slicing and
        the logged span list both assume chronological order."""
        spans = [(float(i) * 10, float(i) * 10 + 5) for i in range(40)]
        picked = LibrosaAcousticExtractor(max_analysis_s=30.0)._select_spans(spans)
        assert picked == sorted(picked)

    def test_no_usable_span_returns_empty(self):
        assert LibrosaAcousticExtractor(min_span_s=2.0)._select_spans([(0.0, 0.5)]) == []


# --------------------------------------------------------------------------- #
# degenerate input and honesty tagging
# --------------------------------------------------------------------------- #
class TestDegenerateInput:
    def test_no_usable_span_returns_an_empty_block_with_a_reason(self):
        """A call whose CEO barely speaks must produce an explained empty block,
        not a crash and not silent zeros."""
        fb = LibrosaAcousticExtractor(min_span_s=5.0).extract(_clip(150.0), [(0.0, 1.0)])
        assert fb.values == {}
        assert fb.n_samples == 0
        assert "minimum" in fb.notes

    def test_empty_span_list_returns_an_empty_block(self):
        fb = LibrosaAcousticExtractor().extract(_clip(150.0), [])
        assert fb.values == {}
        assert fb.notes

    def test_proxy_features_are_tagged_even_on_an_empty_block(self):
        """The report labels proxies from this tuple. If it were empty on the
        degenerate path, jitter and shimmer would be displayed as if they were
        the real per-cycle measurements."""
        ex = LibrosaAcousticExtractor(min_span_s=5.0)
        assert ex.extract(_clip(150.0), [(0.0, 1.0)]).proxy == PROXY_FEATURES

    def test_proxy_features_are_tagged_on_a_real_block(self):
        fb = LibrosaAcousticExtractor().extract(_clip(150.0), [(0.0, 2.0)])
        assert fb.proxy == PROXY_FEATURES
        assert set(PROXY_FEATURES) <= set(fb.values)

    def test_the_block_is_labelled_acoustic(self):
        fb = LibrosaAcousticExtractor().extract(_clip(150.0), [(0.0, 2.0)])
        assert fb.kind == "acoustic"
        assert fb.prefixed()["acoustic.f0_median_st"] == fb.values["f0_median_st"]

    def test_a_span_past_the_end_of_the_clip_is_clamped(self):
        """Section boundaries come from ASR timings, which can overrun the
        decoded length by a frame; slicing must not produce an empty array."""
        fb = LibrosaAcousticExtractor().extract(_clip(150.0, seconds=2.0), [(0.0, 60.0)])
        assert fb.values
        assert np.isfinite(fb.values["f0_median_hz"])

    def test_every_value_is_finite(self):
        """A NaN here propagates into the panel z-scores and quietly drops a
        call from the study."""
        fb = LibrosaAcousticExtractor().extract(_clip(150.0), [(0.0, 2.0)])
        assert all(np.isfinite(v) for v in fb.values.values()), fb.values


# --------------------------------------------------------------------------- #
# contract
# --------------------------------------------------------------------------- #
class TestExtractorContract:
    def test_satisfies_the_protocol(self):
        assert isinstance(LibrosaAcousticExtractor(), AcousticExtractor)

    def test_health_check_reports_the_configured_pitch_range(self):
        st = LibrosaAcousticExtractor(fmin_hz=70.0, fmax_hz=350.0).health_check()
        assert st.ok
        assert "70" in st.detail and "350" in st.detail

    def test_health_line_is_readable(self):
        line = LibrosaAcousticExtractor().health_check().line()
        assert "acoustic:librosa" in line
