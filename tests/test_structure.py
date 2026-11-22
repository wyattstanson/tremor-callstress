"""Section split, roster, manifest parsing, audio conditioning, price normalising."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from callstress.connectors.audio import LocalAudioSource
from callstress.connectors.base import AudioDecodeError, DiskCache
from callstress.connectors.market import YFinanceMarketData
from callstress.diarize import (
    assign_sections,
    attribute_turns,
    extract_roster,
    find_section_split,
    identify_ceo,
    pitch_consistency_warning,
    select_spans,
)
from callstress.models import CallTiming, Section, Transcript, Utterance, Word
from callstress.pipeline import load_manifest


def _transcript(texts: list[str]) -> Transcript:
    utts = [
        Utterance(start=i * 30.0, end=i * 30.0 + 28.0, text=t) for i, t in enumerate(texts)
    ]
    return Transcript(utterances=utts, duration=len(texts) * 30.0)


def _call_texts(n_prepared: int = 10, n_qa: int = 10) -> list[str]:
    intro = [
        "Good morning and welcome to the fourth quarter earnings conference call.",
        "Joining us today are Jane Doe, Chief Executive Officer, and Mark Lee, "
        "Chief Financial Officer.",
    ]
    prepared = ["We delivered solid revenue growth this quarter." for _ in range(n_prepared)]
    cue = ["We will now begin the question-and-answer session."]
    qa = ["Our next question comes from Alex Chen with Example Bank." if i % 2 == 0
          else "Thanks for the question, margins improved on better mix."
          for i in range(n_qa)]
    return intro + prepared + cue + qa


class TestSectionSplit:
    def test_finds_the_operator_cue(self):
        t = _transcript(_call_texts())
        split = find_section_split(t)
        assert split.confidence == "high"
        assert split.matched_cue is not None
        assert t.utterances[split.qa_start_index].text.startswith("We will now begin")

    def test_ignores_the_cue_in_opening_boilerplate(self):
        """The operator mentions Q&A up front; that must not end the remarks."""
        texts = [
            "Good morning. Following the prepared remarks there will be a "
            "question-and-answer session.",
        ] + ["We delivered solid growth." for _ in range(18)] + [
            "We will now begin the question-and-answer session.",
            "Our next question comes from Alex Chen.",
        ]
        t = _transcript(texts)
        split = find_section_split(t)
        assert split.qa_start_index is not None
        # Must land on the real cue near the end, not utterance 0.
        assert split.qa_start_index > 5

    def test_falls_back_with_low_confidence(self):
        t = _transcript(["We delivered solid growth." for _ in range(20)])
        split = find_section_split(t)
        assert split.confidence == "low"
        assert split.matched_cue is None
        assert "unreliable" in split.note

    def test_empty_transcript(self):
        split = find_section_split(_transcript([]))
        assert split.confidence == "none"
        assert split.qa_start_index is None

    def test_detects_the_closing_boilerplate(self):
        texts = _call_texts() + ["This concludes today's conference call."]
        t = _transcript(texts)
        split = find_section_split(t)
        assert split.end_index == len(texts) - 1

    def test_assign_sections_tags_every_utterance(self):
        t = _transcript(_call_texts())
        assign_sections(t)
        assert all(u.section != Section.UNKNOWN for u in t.utterances[:5])
        assert {u.section for u in t.utterances} <= {
            Section.PREPARED, Section.QA, Section.UNKNOWN
        }

    def test_closing_remarks_are_scored_by_nobody(self):
        t = _transcript(_call_texts() + ["You may now disconnect."])
        assign_sections(t)
        assert t.utterances[-1].section == Section.UNKNOWN


class TestRoster:
    def test_extracts_name_and_title(self):
        t = _transcript(_call_texts())
        roster = extract_roster(t)
        names = {r.name for r in roster}
        assert "Jane Doe" in names

    def test_flags_the_chief_executive(self):
        t = _transcript(_call_texts())
        roster = extract_roster(t)
        ceos = [r for r in roster if r.is_ceo]
        assert len(ceos) >= 1
        assert ceos[0].name == "Jane Doe"

    def test_identify_ceo_picks_the_flagged_person(self):
        t = _transcript(_call_texts())
        assert identify_ceo(extract_roster(t)) == "Jane Doe"

    def test_manifest_override_wins(self):
        t = _transcript(_call_texts())
        assert identify_ceo(extract_roster(t), override="Someone Else") == "Someone Else"

    def test_returns_none_when_no_ceo_is_named(self):
        t = _transcript(["Good morning everyone, thanks for joining us today."] * 10)
        assert identify_ceo(extract_roster(t)) is None

    def test_empty_transcript_gives_an_empty_roster(self):
        assert extract_roster(_transcript([])) == []


class TestAttribution:
    def test_marks_operator_handoffs(self):
        t = _transcript(_call_texts())
        assign_sections(t)
        attribute_turns(t, extract_roster(t), "Jane Doe")
        assert any(u.speaker == "operator" for u in t.utterances if u.section == Section.QA)

    def test_falls_back_to_aggregate_without_a_ceo(self):
        t = _transcript(_call_texts())
        assign_sections(t)
        attr = attribute_turns(t, [], None)
        assert attr.method == "management_aggregate"
        assert any("aggregate" in w for w in attr.warnings)

    def test_span_selection_excludes_operator_and_analyst(self):
        t = _transcript(_call_texts())
        assign_sections(t)
        attr = attribute_turns(t, extract_roster(t), "Jane Doe")
        spans = select_spans(t, attr, Section.QA)
        chosen = {(u.start, u.end) for u in t.utterances
                  if u.speaker in {"operator", "analyst"}}
        assert not (set(spans) & chosen)

    def test_unattributed_prepared_remarks_yield_no_spans(self):
        """This call script contains no handoff ("I'll turn it over to X"), so
        nobody can be named as the presenter. Returning spans anyway is the bug
        this assertion now guards: the prepared baseline would hold every voice
        before the Q&A cue while the Q&A side was narrowed to one person, and
        the within-call difference would span two speaker populations.

        See tests/test_attribution.py for the attributed case.
        """
        t = _transcript(_call_texts())
        assign_sections(t)
        attr = attribute_turns(t, extract_roster(t), "Jane Doe")
        assert select_spans(t, attr, Section.PREPARED) == []

    def test_analyst_pleasantry_is_not_mistaken_for_an_answer(self):
        """The trap: analysts open with a pleasantry as often as executives do.

        "Thanks for taking my question" must stay with the analyst, or their
        voice pollutes the CEO's pitch statistics - the exact confound the
        within-call design exists to remove.
        """
        texts = ["Good morning, welcome to the call."] + [
            "We delivered solid growth this quarter." for _ in range(18)
        ] + [
            "We will now begin the question-and-answer session.",
            "Our next question comes from Alex Chen with Northbridge Research.",
            "Thanks for taking my question. How should we think about margins?",
            "Thanks Alex. Margins improved on favourable mix this quarter.",
        ]
        t = _transcript(texts)
        assign_sections(t)
        attribute_turns(t, [], None)
        by_text = {u.text[:27]: u for u in t.utterances}
        assert by_text["Thanks for taking my questi"].speaker == "analyst"
        assert by_text["Thanks for taking my questi"].is_answer is False
        assert by_text["Thanks Alex. Margins improv"].is_answer is True

    def test_multi_segment_question_stays_with_the_analyst(self):
        """Whisper splits turns, so we take the LAST question mark, not the first."""
        texts = ["Good morning everyone."] + [
            "We delivered solid growth." for _ in range(18)
        ] + [
            "We will now begin the question-and-answer session.",
            "Our next question comes from Priya Raman with Lakeside Capital.",
            "Thanks. First, on the enterprise pipeline, what are you seeing?",
            "And second, how does that affect the full year outlook?",
            "Yeah, the pipeline is roughly in line with our expectations.",
        ]
        t = _transcript(texts)
        assign_sections(t)
        attribute_turns(t, [], None)
        by_text = {u.text[:25]: u for u in t.utterances}
        assert by_text["Thanks. First, on the ent"].speaker == "analyst"
        assert by_text["And second, how does that"[:25]].speaker == "analyst"
        assert by_text["Yeah, the pipeline is rou"].is_answer is True

    def test_answers_are_attributed_to_a_named_executive(self):
        from callstress.diarize import RosterEntry

        texts = ["Good morning everyone."] + [
            "We delivered solid growth." for _ in range(18)
        ] + [
            "We will now begin the question-and-answer session.",
            "Our next question comes from Alex Chen.",
            "Jane, can you talk about margin sustainability next year?",
            "Sure, margins should hold around current levels we believe.",
        ]
        t = _transcript(texts)
        assign_sections(t)
        roster = [RosterEntry("Jane Doe", "Chief Executive Officer", is_ceo=True)]
        attribute_turns(t, roster, "Jane Doe")
        answers = [u for u in t.utterances if u.is_answer]
        assert answers and answers[-1].speaker == "Jane Doe"


class TestPitchConsistency:
    def test_no_warning_for_a_normal_shift(self):
        assert pitch_consistency_warning(120.0, 127.0) is None

    def test_warns_on_an_implausible_jump(self):
        # 120 Hz to 200 Hz is ~8.9 semitones: almost certainly two people.
        w = pitch_consistency_warning(120.0, 200.0)
        assert w is not None and "different speakers" in w

    def test_tolerates_missing_values(self):
        assert pitch_consistency_warning(None, 150.0) is None
        assert pitch_consistency_warning(0.0, 150.0) is None


class TestManifest:
    def _write(self, tmp_path, body: str):
        p = tmp_path / "calls.csv"
        p.write_text(body, encoding="utf-8")
        return p

    def test_loads_a_valid_manifest(self, tmp_path):
        p = self._write(
            tmp_path,
            "call_id,ticker,company,call_date,timing,audio_path\n"
            "acme_q4,ACME,Acme Inc,2026-02-05,after_close,data/audio/a.mp3\n",
        )
        records = load_manifest(p)
        assert len(records) == 1
        r = records[0]
        assert r.ticker == "ACME"
        assert r.timing == CallTiming.AFTER_CLOSE
        assert r.call_date.isoformat() == "2026-02-05"

    def test_uppercases_tickers(self, tmp_path):
        p = self._write(
            tmp_path,
            "call_id,ticker,call_date,timing\nx,acme,2026-02-05,before_open\n",
        )
        assert load_manifest(p)[0].ticker == "ACME"

    def test_rejects_a_missing_required_column(self, tmp_path):
        p = self._write(tmp_path, "call_id,ticker,call_date\nx,ACME,2026-02-05\n")
        with pytest.raises(ValueError, match="missing required column"):
            load_manifest(p)

    def test_rejects_an_unknown_timing(self, tmp_path):
        p = self._write(
            tmp_path, "call_id,ticker,call_date,timing\nx,ACME,2026-02-05,lunchtime\n"
        )
        with pytest.raises(ValueError, match="timing="):
            load_manifest(p)

    def test_rejects_a_bad_date(self, tmp_path):
        p = self._write(
            tmp_path, "call_id,ticker,call_date,timing\nx,ACME,05/02/2026,after_close\n"
        )
        with pytest.raises(ValueError, match="YYYY-MM-DD"):
            load_manifest(p)

    def test_rejects_duplicate_call_ids(self, tmp_path):
        p = self._write(
            tmp_path,
            "call_id,ticker,call_date,timing\n"
            "x,ACME,2026-02-05,after_close\nx,ACME,2026-05-05,after_close\n",
        )
        with pytest.raises(ValueError, match="duplicate call_id"):
            load_manifest(p)

    def test_rejects_an_empty_call_id(self, tmp_path):
        p = self._write(
            tmp_path, "call_id,ticker,call_date,timing\n,ACME,2026-02-05,after_close\n"
        )
        with pytest.raises(ValueError, match="call_id is empty"):
            load_manifest(p)

    def test_rejects_a_header_only_file(self, tmp_path):
        p = self._write(tmp_path, "call_id,ticker,call_date,timing\n")
        with pytest.raises(ValueError, match="no data rows"):
            load_manifest(p)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_manifest(tmp_path / "nope.csv")


class TestAudioConditioning:
    def test_averages_stereo_channels(self):
        stereo = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
        mono = LocalAudioSource._to_mono(stereo)
        assert mono.shape == (3,)
        assert mono.tolist() == pytest.approx([0.5, 0.5, 1.0])

    def test_leaves_mono_alone(self):
        mono = np.array([0.1, 0.2], dtype=np.float32)
        assert LocalAudioSource._to_mono(mono).tolist() == pytest.approx([0.1, 0.2])

    def test_scales_integer_pcm_into_range(self):
        pcm = np.array([-32768, 0, 32767], dtype=np.int16)
        out = LocalAudioSource._to_float32(pcm)
        assert out.dtype == np.float32
        assert np.all(np.abs(out) <= 1.0)

    def test_peak_normalisation_hits_the_headroom(self):
        quiet = np.array([0.01, -0.005, 0.0], dtype=np.float32)
        out = LocalAudioSource._peak_normalize(quiet)
        assert float(np.max(np.abs(out))) == pytest.approx(0.99, abs=1e-6)

    def test_normalisation_preserves_relative_dynamics(self):
        """Per-call gain must not change within-call relationships."""
        sig = np.array([0.02, 0.04, -0.01], dtype=np.float32)
        out = LocalAudioSource._peak_normalize(sig)
        assert out[1] / out[0] == pytest.approx(sig[1] / sig[0], rel=1e-5)

    def test_silent_audio_is_rejected(self):
        with pytest.raises(AudioDecodeError, match="silent"):
            LocalAudioSource._peak_normalize(np.zeros(100, dtype=np.float32))

    def test_missing_file_is_rejected(self):
        with pytest.raises(AudioDecodeError, match="not found"):
            LocalAudioSource().load("does/not/exist.wav")

    def test_health_check_runs(self):
        status = LocalAudioSource().health_check()
        assert status.name == "audio:local"


class TestMarketNormalise:
    def test_flat_columns(self):
        idx = pd.bdate_range("2026-01-01", periods=3)
        df = pd.DataFrame({"Close": [10.0, 11.0, 12.0], "Volume": [1, 2, 3]}, index=idx)
        s = YFinanceMarketData._normalize(df, "ACME")
        assert s.tolist() == [10.0, 11.0, 12.0]
        assert s.name == "close"

    def test_multiindex_columns(self):
        idx = pd.bdate_range("2026-01-01", periods=2)
        cols = pd.MultiIndex.from_product([["Close", "Volume"], ["ACME"]])
        df = pd.DataFrame([[10.0, 100], [11.0, 200]], index=idx, columns=cols)
        s = YFinanceMarketData._normalize(df, "ACME")
        assert s.tolist() == [10.0, 11.0]

    def test_strips_timezone_and_floors_to_midnight(self):
        idx = pd.DatetimeIndex(["2026-01-05 16:00:00-05:00", "2026-01-06 16:00:00-05:00"])
        df = pd.DataFrame({"Close": [10.0, 11.0]}, index=idx)
        s = YFinanceMarketData._normalize(df, "ACME")
        assert s.index.tz is None
        assert s.index[0] == pd.Timestamp("2026-01-05")

    def test_drops_duplicate_dates_keeping_the_last(self):
        idx = pd.DatetimeIndex(["2026-01-05", "2026-01-05", "2026-01-06"])
        df = pd.DataFrame({"Close": [10.0, 99.0, 11.0]}, index=idx)
        s = YFinanceMarketData._normalize(df, "ACME")
        assert len(s) == 2
        assert s.iloc[0] == 99.0

    def test_sorts_by_date(self):
        idx = pd.DatetimeIndex(["2026-01-06", "2026-01-05"])
        df = pd.DataFrame({"Close": [11.0, 10.0]}, index=idx)
        s = YFinanceMarketData._normalize(df, "ACME")
        assert s.tolist() == [10.0, 11.0]

    def test_empty_frame_gives_an_empty_series(self):
        assert YFinanceMarketData._normalize(pd.DataFrame(), "ACME").empty

    def test_drops_nan_rows(self):
        idx = pd.bdate_range("2026-01-01", periods=3)
        df = pd.DataFrame({"Close": [10.0, np.nan, 12.0]}, index=idx)
        assert len(YFinanceMarketData._normalize(df, "ACME")) == 2


class TestDiskCache:
    def test_round_trips_json(self, tmp_path):
        cache = DiskCache(tmp_path, "t")
        cache.put_json({"k": 1}, {"hello": "world"})
        assert cache.get_json({"k": 1}) == {"hello": "world"}

    def test_misses_on_a_different_key(self, tmp_path):
        cache = DiskCache(tmp_path, "t")
        cache.put_json({"k": 1}, {"a": 1})
        assert cache.get_json({"k": 2}) is None

    def test_key_includes_every_parameter(self, tmp_path):
        """Changing a model parameter must invalidate the entry."""
        cache = DiskCache(tmp_path, "t")
        cache.put_json({"model": "small", "audio": "abc"}, {"v": 1})
        assert cache.get_json({"model": "medium", "audio": "abc"}) is None

    def test_round_trips_arrays(self, tmp_path):
        cache = DiskCache(tmp_path, "t")
        arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        cache.put_array({"k": 1}, arr)
        assert np.allclose(cache.get_array({"k": 1}), arr)

    def test_discards_a_corrupt_entry(self, tmp_path):
        cache = DiskCache(tmp_path, "t")
        path = cache.path({"k": 1}, ".json")
        path.write_text("{not json", encoding="utf-8")
        assert cache.get_json({"k": 1}) is None
        assert not path.exists()


class TestWordTimings:
    def test_duration(self):
        assert Word("hi", 1.0, 1.5).duration == pytest.approx(0.5)

    def test_negative_durations_are_clamped(self):
        assert Word("hi", 2.0, 1.0).duration == 0.0


class TestTimingFeatures:
    """Pause features from word stamps, and the phantom-pause bug."""

    def _extractor(self):
        from callstress.connectors.acoustic import LibrosaAcousticExtractor

        return LibrosaAcousticExtractor()

    def _words(self, start: float, n: int, gap: float, dur: float = 0.3):
        out, t = [], start
        for i in range(n):
            out.append(Word(f"w{i}", t, t + dur))
            t += dur + gap
        return out

    def test_no_phantom_pause_across_separated_utterances(self):
        """The bug this guards: two answers 60s apart are not one 60s hesitation.

        Management answers are separated by the analyst's question, which we
        exclude. Flattening the words across that hole used to register a huge
        fake pause and inverted the entire timing channel.
        """
        ex = self._extractor()
        a = self._words(0.0, 8, gap=0.05)       # fluent
        b = self._words(60.0, 8, gap=0.05)      # fluent, a minute later
        grouped = ex.timing_features([a, b], pause_threshold_s=0.25)
        assert grouped["pause_rate_per_min"] == 0.0
        assert grouped["pause_mean_s"] == 0.0
        assert grouped["pause_total_frac"] == pytest.approx(0.0)

    def test_real_within_utterance_pauses_are_counted(self):
        ex = self._extractor()
        halting = self._words(0.0, 8, gap=1.0)
        feats = ex.timing_features([halting], pause_threshold_s=0.25)
        assert feats["pause_rate_per_min"] > 0
        assert feats["pause_mean_s"] == pytest.approx(1.0, abs=0.01)

    def test_halting_speech_scores_above_fluent(self):
        ex = self._extractor()
        fluent = ex.timing_features([self._words(0.0, 20, gap=0.05)])
        halting = ex.timing_features([self._words(0.0, 20, gap=0.9)])
        assert halting["pause_rate_per_min"] > fluent["pause_rate_per_min"]
        assert halting["pause_total_frac"] > fluent["pause_total_frac"]
        assert halting["words_per_min_wall"] < fluent["words_per_min_wall"]

    def test_speaking_rate_ignores_silence(self):
        """words_per_min_speaking measures articulation, not wall clock."""
        ex = self._extractor()
        fluent = ex.timing_features([self._words(0.0, 20, gap=0.05)])
        halting = ex.timing_features([self._words(0.0, 20, gap=0.9)])
        assert fluent["words_per_min_speaking"] == pytest.approx(
            halting["words_per_min_speaking"], rel=0.01
        )

    def test_empty_and_tiny_inputs(self):
        ex = self._extractor()
        assert ex.timing_features([]) == {}
        assert ex.timing_features([[]]) == {}
        assert ex.timing_features([[Word("solo", 0.0, 0.5)]]) == {}

    def test_single_utterance_still_works(self):
        ex = self._extractor()
        feats = ex.timing_features([self._words(0.0, 10, gap=0.5)])
        assert feats["pause_rate_per_min"] > 0
