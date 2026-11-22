"""The second transcript source, and the guard that caught it being abridged."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from callstress.fool_source import parse_datetime, parse_transcript, to_transcript_call
from callstress.models import CallTiming, Section
from callstress.transcript_source import TranscriptFormatError, abridgement_warning

FIXTURE = Path("data/fool/aapl_q3-2026.html")


def _page(participants: list[str], turns: list[tuple[str, str]],
          date_line: str = "Thursday, July 30, 2026 at 5:00 p.m. ET") -> str:
    lis = "".join(f"<li>{p}</li>" for p in participants)
    ps = "".join(f"<p><strong>{n}</strong>: {t}</p>" for n, t in turns)
    return (
        f'<h2 id="date">DATE</h2><p>{date_line}</p>'
        f'<h2 id="call-participants">CALL PARTICIPANTS</h2><ul>{lis}</ul>'
        f'<div class="article-body">{ps}</div>'
    )


class TestParseDatetime:
    def test_full_date_and_time(self):
        got = parse_datetime("Thursday, July 30, 2026 at 5:00 p.m. ET")
        assert got == datetime(2026, 7, 30, 17, 0)

    def test_morning_time(self):
        assert parse_datetime("Tuesday, April 14, 2026 at 8:30 a.m. ET") == datetime(2026, 4, 14, 8, 30)

    def test_noon_and_midnight_hours(self):
        assert parse_datetime("May 1, 2026 at 12:15 p.m. ET").hour == 12
        assert parse_datetime("May 1, 2026 at 12:15 a.m. ET").hour == 0

    def test_date_without_a_time(self):
        got = parse_datetime("Wednesday, October 28, 2026")
        assert got == datetime(2026, 10, 28, 0, 0)

    def test_unparseable_returns_none_rather_than_guessing(self):
        assert parse_datetime("sometime last quarter") is None


class TestParseTranscript:
    def test_extracts_participants_turns_and_timing(self):
        html = _page(
            ["Chief Executive Officer - Jane Harper", "Chief Financial Officer - Mark Lee"],
            [("Jane Harper", "Welcome everyone."), ("Mark Lee", "Here are the numbers.")],
        )
        p = parse_transcript(html, "acme")
        assert p.ticker == "ACME"
        assert p.participants == {
            "Jane Harper": "Chief Executive Officer",
            "Mark Lee": "Chief Financial Officer",
        }
        assert len(p.turns) == 2
        assert p.timing is CallTiming.AFTER_CLOSE

    def test_morning_call_is_before_open(self):
        html = _page(["Chief Executive Officer - Jane Harper"],
                     [("Jane Harper", "Good morning.")],
                     date_line="Tuesday, April 14, 2026 at 8:30 a.m. ET")
        assert parse_transcript(html, "ACME").timing is CallTiming.BEFORE_OPEN

    def test_missing_participants_block_is_an_error(self):
        with pytest.raises(TranscriptFormatError, match="CALL PARTICIPANTS"):
            parse_transcript("<p><strong>X</strong>: hi</p>", "ACME")

    def test_missing_turns_is_an_error(self):
        html = _page(["Chief Executive Officer - Jane Harper"], [])
        with pytest.raises(TranscriptFormatError, match="no speaker turns"):
            parse_transcript(html, "ACME")

    def test_html_entities_are_decoded(self):
        html = _page(["Chief Executive Officer - Jane Harper"],
                     [("Jane Harper", "Margins &amp; mix improved &gt; 2%.")])
        assert "&" in parse_transcript(html, "ACME").turns[0][1]
        assert "&amp;" not in parse_transcript(html, "ACME").turns[0][1]


class TestSectioning:
    def _call(self, turns):
        html = _page(
            ["Chief Executive Officer - Jane Harper", "Chief Financial Officer - Mark Lee"],
            turns,
        )
        return to_transcript_call(parse_transcript(html, "ACME"))

    def test_qa_starts_at_the_first_analyst_turn(self):
        tc = self._call([
            ("Jane Harper", "word " * 500),
            ("Operator", "First question."),
            ("Alex Chen", "How are margins?"),
            ("Jane Harper", "word " * 200),
        ])
        sections = [u.section for u in tc.transcript.utterances]
        assert sections[0] is Section.PREPARED
        assert sections[1] is Section.PREPARED   # operator still precedes the analyst
        assert sections[2] is Section.QA
        assert sections[3] is Section.QA

    def test_unlisted_speakers_are_analysts(self):
        tc = self._call([
            ("Jane Harper", "word " * 500),
            ("Alex Chen", "A question?"),
            ("Jane Harper", "word " * 200),
        ])
        assert [u.speaker for u in tc.transcript.utterances] == [
            "Jane Harper", "analyst", "Jane Harper"
        ]

    def test_only_management_qa_turns_are_answers(self):
        tc = self._call([
            ("Jane Harper", "word " * 500),
            ("Alex Chen", "A question?"),
            ("Jane Harper", "word " * 200),
        ])
        assert [u.is_answer for u in tc.transcript.utterances] == [False, False, True]

    def test_a_call_with_no_analyst_has_no_qa(self):
        tc = self._call([("Jane Harper", "word " * 500)])
        assert all(u.section is Section.UNKNOWN for u in tc.transcript.utterances)
        assert any("no analyst spoke" in w for w in tc.warnings)


class TestNoTimestamps:
    def test_timing_channel_is_not_offered(self):
        html = _page(["Chief Executive Officer - Jane Harper"],
                     [("Jane Harper", "word " * 500), ("Alex Chen", "Q?"),
                      ("Jane Harper", "word " * 200)])
        tc = to_transcript_call(parse_transcript(html, "ACME"))
        assert tc.available_channels == ("linguistic", "sentiment")
        assert tc.has_timestamps is False

    def test_durations_are_zero_so_rates_are_never_fabricated(self):
        from callstress.transcript_source import paragraph_timing_features

        html = _page(["Chief Executive Officer - Jane Harper"],
                     [("Jane Harper", "word " * 500), ("Alex Chen", "Q?"),
                      ("Jane Harper", "word " * 200)])
        tc = to_transcript_call(parse_transcript(html, "ACME"))
        assert all(u.duration == 0 for u in tc.transcript.utterances)
        assert paragraph_timing_features(tc.transcript.utterances) == {}


class TestAbridgementGuard:
    """Caught a real source condensing the scripted half of the call."""

    def test_full_transcript_passes(self):
        assert abridgement_warning(prepared_words=3934, qa_words=2931) is None

    def test_short_prepared_section_is_flagged(self):
        msg = abridgement_warning(prepared_words=233, qa_words=1212)
        assert msg is not None
        assert "233 words" in msg and "400-word floor" in msg

    def test_low_ratio_is_flagged_even_above_the_floor(self):
        msg = abridgement_warning(prepared_words=500, qa_words=5000)
        assert msg is not None and "0.10" in msg

    def test_both_reasons_are_reported_together(self):
        msg = abridgement_warning(prepared_words=233, qa_words=1212)
        assert "; and " in msg

    def test_no_qa_returns_nothing_to_judge(self):
        assert abridgement_warning(prepared_words=100, qa_words=0) is None

    def test_a_long_prepared_section_passes_on_the_floor(self):
        assert abridgement_warning(prepared_words=1800, qa_words=2000) is None


@pytest.mark.skipif(not FIXTURE.exists(), reason="saved Motley Fool page not present")
class TestRealFoolPage:
    def test_parses_the_real_page(self):
        p = parse_transcript(FIXTURE.read_text(encoding="utf-8"), "AAPL")
        assert p.call_datetime == datetime(2026, 7, 30, 17, 0)
        assert p.timing is CallTiming.AFTER_CLOSE
        assert "Tim Cook" in p.participants
        assert len(p.turns) > 50

    def test_identifies_the_sitting_ceo(self):
        tc = to_transcript_call(parse_transcript(FIXTURE.read_text(encoding="utf-8"), "AAPL"))
        assert tc.ceo_name == "Tim Cook"   # not John Ternus, the Incoming CEO

    def test_the_guard_rejects_this_source_for_differencing(self):
        """The finding that disqualified Motley Fool for this design."""
        tc = to_transcript_call(parse_transcript(FIXTURE.read_text(encoding="utf-8"), "AAPL"))
        assert any("summarised rather than transcribed" in w for w in tc.warnings)
