"""Transcript-driven structure: ground truth replacing the cue-phrase heuristic."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from callstress.models import Section
from callstress.transcript_source import (
    TranscriptFormatError,
    answer_latency_features,
    identify_ceo,
    load_fiscal_ai,
    load_transcript,
    paragraph_timing_features,
)

FIXTURE = Path("data/transcripts/aapl_q3-2026.json")


def _payload(speakers, paragraphs, qa_start=100.0):
    sections = [{"sectionType": "qa", "start": qa_start, "end": 999.0}] if qa_start else []
    return {"speakers": speakers, "transcript": {"paragraphs": paragraphs}, "sections": sections}


def _spk(i, name, role, stype="company_management"):
    return {"speaker": i, "name": name, "label": name, "role": role, "speakerType": stype}


def _para(i, speaker, start, end, text="Some words spoken here on the call today."):
    return {"id": f"p-{i}", "speaker": speaker, "start": start, "end": end, "text": text}


class TestIdentifyCEO:
    def test_exact_role_wins(self):
        name, warns = identify_ceo([_spk(1, "Tim Cook", "CEO"), _spk(2, "Kevan Parekh", "CFO")])
        assert name == "Tim Cook"
        assert warns == []

    def test_incoming_ceo_is_not_the_sitting_ceo(self):
        """Apple's Q3 2026 call lists both a CEO and an Incoming CEO."""
        name, _ = identify_ceo(
            [_spk(1, "Tim Cook", "CEO"), _spk(2, "John Ternus", "Incoming CEO")]
        )
        assert name == "Tim Cook"

    @pytest.mark.parametrize(
        "role", ["Incoming CEO", "Former CEO", "Interim CEO", "Outgoing Chief Executive"]
    )
    def test_non_sitting_titles_are_rejected_outright(self, role):
        name, warns = identify_ceo([_spk(1, "Someone Else", role)])
        assert name is None
        assert any("non-sitting" in w for w in warns)

    def test_long_form_title_is_accepted(self):
        name, _ = identify_ceo([_spk(1, "Jane Harper", "Chief Executive Officer")])
        assert name == "Jane Harper"

    def test_no_ceo_on_the_call(self):
        name, warns = identify_ceo([_spk(1, "Kevan Parekh", "CFO")])
        assert name is None
        assert any("no CEO" in w for w in warns)

    def test_two_exact_ceos_warns_and_picks_one(self):
        name, warns = identify_ceo([_spk(1, "A Smith", "CEO"), _spk(2, "B Jones", "CEO")])
        assert name == "A Smith"
        assert any("several speakers titled exactly CEO" in w for w in warns)


class TestSectionAssignment:
    def _call(self, paragraphs, qa_start=100.0):
        return load_fiscal_ai(_payload([_spk(1, "Jane Harper", "CEO")], paragraphs, qa_start))

    def test_before_the_boundary_is_prepared(self):
        tc = self._call([_para(0, 1, 10.0, 50.0)])
        assert tc.transcript.utterances[0].section is Section.PREPARED

    def test_after_the_boundary_is_qa(self):
        tc = self._call([_para(0, 1, 120.0, 150.0)])
        assert tc.transcript.utterances[0].section is Section.QA

    def test_straddling_paragraph_goes_where_most_of_it_sits(self):
        mostly_prepared = self._call([_para(0, 1, 60.0, 110.0)])   # 40s before, 10s after
        assert mostly_prepared.transcript.utterances[0].section is Section.PREPARED
        mostly_qa = self._call([_para(0, 1, 95.0, 160.0)])          # 5s before, 60s after
        assert mostly_qa.transcript.utterances[0].section is Section.QA

    def test_missing_qa_section_is_flagged_not_guessed(self):
        tc = self._call([_para(0, 1, 10.0, 50.0)], qa_start=None)
        assert tc.qa_start_s is None
        assert tc.transcript.utterances[0].section is Section.UNKNOWN
        assert any("no Q&A section boundary" in w for w in tc.warnings)


class TestSpeakerMapping:
    def test_roles_map_to_pipeline_speakers(self):
        payload = _payload(
            [
                _spk(1, "Jane Harper", "CEO"),
                _spk(2, "Operator", "Operator", "operator"),
                _spk(3, "Alex Chen", "Analyst", "analyst"),
            ],
            [
                _para(0, 1, 10.0, 50.0),
                _para(1, 2, 105.0, 110.0),
                _para(2, 3, 111.0, 130.0),
                _para(3, 1, 131.0, 160.0),
            ],
        )
        tc = load_fiscal_ai(payload)
        speakers = [u.speaker for u in tc.transcript.utterances]
        assert speakers == ["Jane Harper", "operator", "analyst", "Jane Harper"]

    def test_only_management_qa_turns_are_answers(self):
        payload = _payload(
            [_spk(1, "Jane Harper", "CEO"), _spk(3, "Alex Chen", "Analyst", "analyst")],
            [_para(0, 1, 10.0, 50.0), _para(1, 3, 111.0, 130.0), _para(2, 1, 131.0, 160.0)],
        )
        tc = load_fiscal_ai(payload)
        flags = [u.is_answer for u in tc.transcript.utterances]
        assert flags == [False, False, True]   # prepared, analyst question, CEO answer

    def test_ceo_with_no_answers_falls_back_to_aggregate(self):
        payload = _payload(
            [_spk(1, "Jane Harper", "CEO")], [_para(0, 1, 10.0, 50.0)]
        )
        tc = load_fiscal_ai(payload)
        assert tc.attribution.ceo_name is None
        assert tc.attribution.confidence == "low"
        assert any("answered no questions" in w for w in tc.warnings)

    def test_attribution_is_marked_high_confidence_when_grounded(self):
        payload = _payload(
            [_spk(1, "Jane Harper", "CEO"), _spk(3, "Alex Chen", "Analyst", "analyst")],
            [_para(0, 1, 10.0, 50.0), _para(1, 3, 111.0, 130.0), _para(2, 1, 131.0, 160.0)],
        )
        tc = load_fiscal_ai(payload)
        assert tc.attribution.method == "transcript_speaker_map"
        assert tc.attribution.confidence == "high"


class TestChannels:
    def test_acoustic_is_not_offered_without_audio(self):
        tc = load_fiscal_ai(_payload([_spk(1, "J H", "CEO")], [_para(0, 1, 10.0, 50.0)]))
        assert "acoustic" not in tc.available_channels
        assert tc.has_word_timings is False


class TestParagraphTiming:
    def _utts(self, specs):
        payload = _payload(
            [_spk(1, "Jane Harper", "CEO")],
            [_para(i, 1, s, e, t) for i, (s, e, t) in enumerate(specs)],
            qa_start=None,
        )
        return load_fiscal_ai(payload).transcript.utterances

    def test_words_per_minute_is_correct(self):
        # 10 words in 60 seconds = 10 wpm
        utts = self._utts([(0.0, 60.0, " ".join(["word"] * 10))])
        assert paragraph_timing_features(utts)["words_per_min_speaking"] == pytest.approx(10.0)

    def test_gaps_between_paragraphs_are_excluded(self):
        """Two answers a minute apart must not read as one long hesitation."""
        close = self._utts([(0.0, 30.0, "word " * 60), (31.0, 61.0, "word " * 60)])
        far = self._utts([(0.0, 30.0, "word " * 60), (600.0, 630.0, "word " * 60)])
        assert paragraph_timing_features(close) == paragraph_timing_features(far)

    def test_empty_input(self):
        assert paragraph_timing_features([]) == {}

    def test_blank_text_is_ignored(self):
        assert paragraph_timing_features(self._utts([(0.0, 10.0, "   ")])) == {}


class TestAnswerLatency:
    def _transcript(self, specs, qa_start=100.0):
        speakers = [_spk(1, "Jane Harper", "CEO"), _spk(3, "Alex Chen", "Analyst", "analyst")]
        paras = [_para(i, sp, s, e) for i, (sp, s, e) in enumerate(specs)]
        return load_fiscal_ai(_payload(speakers, paras, qa_start)).transcript

    def test_measures_question_end_to_answer_start(self):
        t = self._transcript([(3, 110.0, 120.0), (1, 122.5, 150.0)])
        feats = answer_latency_features(t)
        assert feats["answer_latency_mean_s"] == pytest.approx(2.5)
        assert feats["n_answer_latencies"] == 1

    def test_ignores_pairs_that_are_not_question_then_answer(self):
        t = self._transcript([(1, 110.0, 120.0), (1, 130.0, 150.0)])
        assert answer_latency_features(t) == {}

    def test_drops_implausibly_long_gaps(self):
        t = self._transcript([(3, 110.0, 120.0), (1, 400.0, 450.0)])
        assert answer_latency_features(t) == {}

    def test_no_qa_section_yields_nothing(self):
        t = self._transcript([(3, 10.0, 20.0), (1, 22.0, 50.0)], qa_start=None)
        assert answer_latency_features(t) == {}


class TestLoader:
    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_transcript(tmp_path / "nope.json")

    def test_unknown_provider(self, tmp_path):
        p = tmp_path / "t.json"
        p.write_text(json.dumps({"_meta": {"provider": "mystery"}}), encoding="utf-8")
        with pytest.raises(TranscriptFormatError, match="no loader for provider"):
            load_transcript(p)

    def test_malformed_payload(self):
        with pytest.raises(TranscriptFormatError, match="missing"):
            load_fiscal_ai({"speakers": []})

    def test_empty_paragraphs(self):
        with pytest.raises(TranscriptFormatError, match="no paragraphs"):
            load_fiscal_ai(_payload([_spk(1, "J", "CEO")], []))


@pytest.mark.skipif(not FIXTURE.exists(), reason="real transcript fixture not present")
class TestRealAppleCall:
    """Against a real fiscal.ai transcript, not a hand-built stub."""

    def test_picks_the_sitting_ceo_over_the_incoming_one(self):
        tc = load_transcript(FIXTURE)
        assert tc.ceo_name == "Tim Cook"
        assert tc.attribution.confidence == "high"

    def test_structure_is_grounded_not_guessed(self):
        tc = load_transcript(FIXTURE)
        assert tc.attribution.method == "transcript_speaker_map"
        assert tc.qa_start_s and tc.qa_start_s > 0
        assert tc.duration_s > 30 * 60

    def test_both_sections_have_ceo_content(self):
        tc = load_transcript(FIXTURE)
        prep = [u for u in tc.transcript.utterances
                if u.section is Section.PREPARED and u.speaker == tc.ceo_name]
        qa = [u for u in tc.transcript.utterances if u.is_answer and u.speaker == tc.ceo_name]
        assert len(prep) > 5 and len(qa) > 5

    def test_speech_rate_differs_between_sections(self):
        tc = load_transcript(FIXTURE)
        prep = paragraph_timing_features(
            [u for u in tc.transcript.utterances
             if u.section is Section.PREPARED and u.speaker == tc.ceo_name]
        )
        qa = paragraph_timing_features(
            [u for u in tc.transcript.utterances if u.is_answer and u.speaker == tc.ceo_name]
        )
        assert prep["words_per_min_speaking"] > 50
        assert qa["words_per_min_speaking"] > 50
        assert prep["words_per_min_speaking"] != qa["words_per_min_speaking"]

    def test_answer_latencies_are_recovered(self):
        feats = answer_latency_features(load_transcript(FIXTURE).transcript)
        assert feats["n_answer_latencies"] > 5
        assert 0 < feats["answer_latency_mean_s"] < 30


class TestCEOWithNoPreparedRemarks:
    """JPMorgan's pattern: the CFO presents, the CEO only answers questions."""

    def test_ceo_absent_from_prepared_remarks_is_detected(self):
        from callstress.config import Settings
        from callstress.connectors import build_connectors
        from callstress.models import CallRecord, CallTiming
        from callstress.pipeline import analyze_transcript_call
        from datetime import date

        src = Path("data/transcripts/jpm_q2-2026.json")
        if not src.exists():
            pytest.skip("JPM transcript fixture not present")

        rec = CallRecord(
            call_id="jpm_q2-2026", ticker="JPM", company="JPM",
            call_date=date(2026, 7, 14), timing=CallTiming.BEFORE_OPEN,
        )
        res = analyze_transcript_call(
            rec, src, build_connectors(Settings.load()), Settings.load()
        )
        assert res.deltas == {}
        assert res.usable is False
        assert res.n_prepared == 0 and res.n_qa > 10
        assert any("delivered no prepared remarks" in w for w in res.warnings)
        assert any("excluded rather than differenced" in w for w in res.warnings)

    def test_an_unattributed_prepared_turn_does_not_crash_the_warning(self, monkeypatch):
        """The warning names who DID present, built by sorting the prepared
        speakers. A turn the source left unattributed puts None in that set,
        and sorted() raises TypeError comparing None to a string — on exactly
        the calls this branch exists to explain."""
        from callstress.config import Settings
        from callstress.connectors import build_connectors
        from callstress.models import CallRecord, CallTiming, Section
        from callstress.pipeline import analyze_transcript_call
        from datetime import date
        import callstress.transcript_source as ts

        src = Path("data/transcripts/jpm_q2-2026.json")
        if not src.exists():
            pytest.skip("JPM transcript fixture not present")

        doctored = load_transcript(src)
        blanked = False
        for u in doctored.transcript.utterances:
            if u.section is Section.PREPARED and u.speaker not in {"operator", "analyst"}:
                u.speaker = None
                blanked = True
                break
        assert blanked, "fixture has no attributed prepared turn to blank"
        monkeypatch.setattr(ts, "load_transcript", lambda *a, **k: doctored)

        rec = CallRecord(
            call_id="jpm_q2-2026", ticker="JPM", company="JPM",
            call_date=date(2026, 7, 14), timing=CallTiming.BEFORE_OPEN,
        )
        res = analyze_transcript_call(
            rec, src, build_connectors(Settings.load()), Settings.load()
        )
        assert any("delivered no prepared remarks" in w for w in res.warnings)
        assert res.usable is False
