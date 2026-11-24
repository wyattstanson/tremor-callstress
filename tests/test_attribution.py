"""The three fixes that make the audio path honest.

1. PREPARED REMARKS GET A SPEAKER. The filter in `select_spans` used to sit
   inside `if section == Section.QA`, so the prepared baseline held every voice
   before the Q&A cue - operator, investor relations, CFO, CEO - while the Q&A
   side was narrowed to one person. The within-call difference was taken across
   two different speaker populations, which is the exact contamination the
   design exists to remove. Worse, it hid the case the transcript path excludes
   by name: the CFO presents and the CEO only answers questions.

2. A GUESSED SECTION BOUNDARY IS NOT USABLE. `CallResult.usable` ignored
   `split.confidence`, so a call whose boundary came from the 40% positional
   fallback was scored like any other.

3. A PANEL CANNOT MIX INPUT PATHS. Nothing recorded which pipeline produced a
   call, so audio and transcript calls could be pooled and z-scored together
   even though they do not compute the same quantity.

The hardest part of (1) is NOT finding handoffs but refusing to find them where
none exist. Real prepared remarks in this repo are dense with near-misses:
"turn to the results for the quarter", "Turning to Services", "turn to stores",
"turn to the high teens in Q4". Each of those gets an explicit test.
"""
from __future__ import annotations

from datetime import date

import pytest

from callstress.diarize import (
    Attribution,
    RosterEntry,
    SectionSplit,
    attribute_prepared,
    select_spans,
)
from callstress.models import CallRecord, CallTiming, Section, Transcript, Utterance
from callstress.pipeline import CallResult, results_to_frame
from callstress.stress import (
    MixedProvenanceError,
    assert_single_provenance,
    score_panel,
)

CEO = "Jane Harper"
CFO = "Mark Delgado"


def _roster() -> list[RosterEntry]:
    return [
        RosterEntry(name=CEO, title="Chief Executive Officer", is_ceo=True),
        RosterEntry(name=CFO, title="Chief Financial Officer"),
    ]


def _prepared(texts: list[str]) -> Transcript:
    """A prepared-remarks-only transcript, one utterance per text."""
    return Transcript(
        utterances=[
            Utterance(start=i * 10.0, end=i * 10.0 + 9.0, text=t, section=Section.PREPARED)
            for i, t in enumerate(texts)
        ],
        duration=len(texts) * 10.0,
    )


def _attr(method: str = "operator_cues", ceo: str | None = CEO) -> Attribution:
    return Attribution(method=method, ceo_name=ceo, roster=_roster(), confidence="medium")


def _speakers(t: Transcript) -> list[str | None]:
    return [u.speaker for u in t.utterances]


# --------------------------------------------------------------------------- #
# fix 1a: resolving a handoff
# --------------------------------------------------------------------------- #
class TestHandoffDetection:
    def test_a_full_name_handoff_switches_speaker(self):
        t = _prepared(
            [
                "Good morning and welcome to the call.",
                f"I will now turn the call over to {CEO}, Chief Executive Officer.",
                "Revenue for the quarter was four hundred million dollars.",
            ]
        )
        attribute_prepared(t, _roster(), CEO)
        assert _speakers(t) == ["operator", "operator", CEO]

    def test_a_first_name_handoff_resolves_to_the_roster(self):
        """Real calls say "turn the call over to Tim", not the full name."""
        t = _prepared(
            [
                "Welcome everyone.",
                "With that, I'll turn the call over to Jane.",
                "Thanks. Revenue grew fourteen percent.",
            ]
        )
        attribute_prepared(t, _roster(), CEO)
        assert _speakers(t)[2] == CEO

    def test_the_handoff_sentence_belongs_to_the_speaker_finishing(self):
        """The person reading the handoff is the one being replaced. Assigning
        it to the incoming speaker would put the operator's boilerplate into the
        CEO's baseline."""
        t = _prepared(
            [
                "I'll now turn the call over to Jane Harper.",
                "Thank you. Our results were strong.",
            ]
        )
        attribute_prepared(t, _roster(), CEO)
        assert _speakers(t) == ["operator", CEO]

    def test_a_second_handoff_switches_again(self):
        t = _prepared(
            [
                "Welcome.",
                "I'll turn the call over to Jane.",
                "Revenue grew fourteen percent.",
                "With that, I'll hand it over to Mark to walk through the numbers.",
                "Thanks Jane. Gross margin expanded to sixty one percent.",
            ]
        )
        attribute_prepared(t, _roster(), CEO)
        assert _speakers(t) == ["operator", "operator", CEO, CEO, CFO]

    def test_handing_back_works(self):
        t = _prepared(
            [
                "I'll turn the call over to Mark.",
                "Gross margin expanded.",
                "I'll turn it back over to Jane for closing remarks.",
                "Thanks Mark. We remain confident in the year.",
            ]
        )
        attribute_prepared(t, _roster(), CEO)
        assert _speakers(t) == ["operator", CFO, CFO, CEO]

    def test_an_introduce_phrasing_also_counts(self):
        t = _prepared(
            [
                "I would like to introduce Jane Harper, our Chief Executive Officer.",
                "Thank you. Revenue grew.",
            ]
        )
        attribute_prepared(t, _roster(), CEO)
        assert _speakers(t)[1] == CEO


class TestHandoffFalsePositives:
    """Every string here appears in real prepared remarks in data/transcripts
    and must NOT be read as a handoff. A false positive silently reassigns the
    rest of the script to the wrong executive."""

    @pytest.mark.parametrize(
        "topic_transition",
        [
            "Now let me turn to the results for the quarter.",
            "Turning to Services, revenue was thirty point seven billion.",
            "Let me turn to stores. Units grew fifteen percent year over year.",
            "We expect that to turn to the high teens in Q4.",
            "I'll turn to guidance in a moment.",
            "Turning to our lineup, iPhone revenue was fifty seven billion.",
        ],
    )
    def test_a_topic_transition_is_not_a_handoff(self, topic_transition):
        t = _prepared(
            [
                "I'll turn the call over to Jane.",
                "Revenue grew fourteen percent.",
                topic_transition,
                "Operating income was eighty four million.",
            ]
        )
        attribute_prepared(t, _roster(), CEO)
        # The CEO keeps the floor through her own topic change.
        assert _speakers(t) == ["operator", CEO, CEO, CEO]

    def test_a_handoff_to_somebody_not_on_the_roster_is_ignored(self):
        """"turn it over to your questions" names nobody we know about."""
        t = _prepared(
            [
                "I'll turn the call over to Jane.",
                "Revenue grew.",
                "I'll now turn it over to your questions.",
                "Happy to take those.",
            ]
        )
        attribute_prepared(t, _roster(), CEO)
        assert _speakers(t) == ["operator", CEO, CEO, CEO]

    def test_an_unknown_person_does_not_become_a_speaker(self):
        t = _prepared(
            [
                "I'll turn the call over to Priya Raman from a different company.",
                "Revenue grew.",
            ]
        )
        attribute_prepared(t, _roster(), CEO)
        assert _speakers(t) == ["operator", "operator"]


# --------------------------------------------------------------------------- #
# fix 1b: what the filter then does with it
# --------------------------------------------------------------------------- #
class TestPreparedSpanSelection:
    def _two_presenter_call(self) -> Transcript:
        return _prepared(
            [
                "Good morning and welcome.",
                "I'll turn the call over to Jane.",
                "Revenue grew fourteen percent.",
                "With that, I'll hand it over to Mark.",
                "Gross margin expanded to sixty one percent.",
            ]
        )

    def test_only_the_ceo_is_measured_when_the_ceo_is_named(self):
        """The regression test for the original bug. Before the fix this
        returned all five utterances: operator boilerplate, the CEO and the CFO
        together, as the baseline for a CEO-only Q&A side."""
        t = self._two_presenter_call()
        attribute_prepared(t, _roster(), CEO)
        spans = select_spans(t, _attr(), Section.PREPARED)
        ceo_spans = [(u.start, u.end) for u in t.utterances if u.speaker == CEO]
        assert spans == ceo_spans
        assert len(spans) == 2

    def test_the_operator_never_reaches_the_baseline(self):
        t = self._two_presenter_call()
        attribute_prepared(t, _roster(), CEO)
        spans = set(select_spans(t, _attr(), Section.PREPARED))
        operator = {(u.start, u.end) for u in t.utterances if u.speaker == "operator"}
        assert not (spans & operator)

    def test_the_cfo_never_reaches_the_ceos_baseline(self):
        t = self._two_presenter_call()
        attribute_prepared(t, _roster(), CEO)
        spans = set(select_spans(t, _attr(), Section.PREPARED))
        cfo = {(u.start, u.end) for u in t.utterances if u.speaker == CFO}
        assert not (spans & cfo)

    def test_aggregate_mode_keeps_management_but_drops_the_operator(self):
        t = self._two_presenter_call()
        attribute_prepared(t, _roster(), None)
        spans = select_spans(t, _attr(method="management_aggregate", ceo=None), Section.PREPARED)
        assert len(spans) == 3  # CEO x2 + CFO x1, operator excluded

    def test_a_cfo_presented_call_yields_no_ceo_baseline(self):
        """The JPMorgan pattern: the CFO delivers the whole prepared statement
        and the CEO appears only in Q&A. The transcript path excludes these by
        name; before this fix the audio path differenced the CEO's answers
        against the CFO's script and reported a score."""
        t = _prepared(
            [
                "Good morning and welcome.",
                "I'll turn the call over to Mark to review the quarter.",
                "Revenue grew fourteen percent.",
                "Gross margin expanded.",
            ]
        )
        _, warnings = attribute_prepared(t, _roster(), CEO)
        assert select_spans(t, _attr(), Section.PREPARED) == []
        assert any(CEO in w and "no prepared remarks" in w for w in warnings)

    def test_the_warning_names_who_did_present(self):
        t = _prepared(
            [
                "I'll turn the call over to Mark to review the quarter.",
                "Revenue grew fourteen percent.",
            ]
        )
        _, warnings = attribute_prepared(t, _roster(), CEO)
        assert any(CFO in w for w in warnings)

    def test_no_handoff_at_all_is_reported_and_yields_nothing(self):
        """An unattributable prepared section is excluded rather than
        differenced against a mixture of voices."""
        t = _prepared(
            [
                "Good morning and welcome to the fourth quarter call.",
                "Revenue for the quarter was four hundred million dollars.",
                "Gross margin expanded to sixty one percent.",
            ]
        )
        attributed, warnings = attribute_prepared(t, _roster(), CEO)
        assert attributed == 0
        assert select_spans(t, _attr(), Section.PREPARED) == []
        assert any("no prepared-remarks handoff" in w for w in warnings)

    def test_an_unattributed_utterance_is_excluded_even_in_aggregate_mode(self):
        """`speaker is None` is excluded as firmly as the operator, so the
        invariant does not depend on attribute_prepared having been called."""
        t = _prepared(["Revenue grew fourteen percent."])  # never attributed
        assert _speakers(t) == [None]
        assert select_spans(t, _attr(method="management_aggregate", ceo=None), Section.PREPARED) == []

    def test_an_empty_prepared_section_is_handled(self):
        attributed, warnings = attribute_prepared(Transcript(utterances=[]), _roster(), CEO)
        assert attributed == 0
        assert warnings == []


# --------------------------------------------------------------------------- #
# fix 2: a guessed boundary is not usable
# --------------------------------------------------------------------------- #
def _split(confidence: str) -> SectionSplit:
    return SectionSplit(
        qa_start_index=5,
        qa_start_time=50.0,
        end_index=None,
        confidence=confidence,
        matched_cue=None if confidence != "high" else "we will now begin the q&a",
        note=f"{confidence} confidence",
    )


def _result(confidence: str = "high", deltas: dict[str, float] | None = None) -> CallResult:
    return CallResult(
        record=CallRecord(
            call_id="x_q1",
            ticker="X",
            company="X Corp",
            call_date=date(2026, 2, 5),
            timing=CallTiming.AFTER_CLOSE,
        ),
        prepared={"hedge_rate": 1.0},
        qa={"hedge_rate": 2.0},
        deltas={"hedge_rate": 1.0} if deltas is None else deltas,
        split=_split(confidence),
        attribution=_attr(),
        n_prepared=4,
        n_qa=6,
        input_path="audio",
    )


class TestUsableGate:
    def test_a_located_boundary_is_usable(self):
        assert _result("high").usable

    @pytest.mark.parametrize("confidence", ["low", "none"])
    def test_a_guessed_or_missing_boundary_is_not_usable(self, confidence):
        """The 40% positional fallback puts scripted remarks on the Q&A side
        and spontaneous answers on the baseline."""
        r = _result(confidence)
        assert r.deltas and r.n_qa > 0 and r.n_prepared > 0  # everything else is fine
        assert not r.usable

    def test_no_deltas_is_still_not_usable(self):
        assert not _result("high", deltas={}).usable


# --------------------------------------------------------------------------- #
# fix 3: provenance
# --------------------------------------------------------------------------- #
class TestProvenanceGuard:
    def test_a_single_source_panel_passes_quietly(self):
        notes = assert_single_provenance(
            {"a": "transcript", "b": "transcript"}, ["a", "b"]
        )
        assert notes == []

    def test_a_mixed_panel_is_refused(self):
        with pytest.raises(MixedProvenanceError) as exc:
            assert_single_provenance({"a": "transcript", "b": "audio"}, ["a", "b"])
        assert "mixes input paths" in str(exc.value)

    def test_the_refusal_reports_how_many_of_each(self):
        with pytest.raises(MixedProvenanceError) as exc:
            assert_single_provenance(
                {"a": "transcript", "b": "transcript", "c": "audio"}, ["a", "b", "c"]
            )
        msg = str(exc.value)
        assert "'transcript': 2" in msg and "'audio': 1" in msg

    def test_mixing_is_possible_but_must_be_labelled(self):
        notes = assert_single_provenance(
            {"a": "transcript", "b": "audio"}, ["a", "b"], allow_mixed=True
        )
        assert any("MIXED PROVENANCE" in n and "Not a primary result" in n for n in notes)

    def test_a_call_with_no_recorded_path_is_refused(self):
        """Silence is not evidence of a single source."""
        with pytest.raises(MixedProvenanceError) as exc:
            assert_single_provenance({"a": "transcript"}, ["a", "b"])
        assert "no input path recorded" in str(exc.value)

    def test_omitting_provenance_says_so_rather_than_passing_silently(self):
        notes = assert_single_provenance(None, ["a", "b"])
        assert any("could not run" in n for n in notes)


class TestScorePanelProvenance:
    def _deltas(self, n: int = 4) -> dict[str, dict[str, float]]:
        return {
            f"call_{i}": {
                "hedge_rate": 0.1 * i,
                "deflection_rate": 0.2 * i,
                "pause_rate_per_min": 0.3 * i,
                "pause_mean_s": 0.05 * i,
            }
            for i in range(n)
        }

    def test_a_single_source_panel_scores(self):
        d = self._deltas()
        panel = score_panel(d, provenance={k: "transcript" for k in d})
        assert panel.n_calls == 4
        assert not any("MIXED" in n for n in panel.notes)

    def test_a_mixed_panel_is_refused_before_any_score_exists(self):
        d = self._deltas()
        prov = {k: ("audio" if i % 2 else "transcript") for i, k in enumerate(d)}
        with pytest.raises(MixedProvenanceError):
            score_panel(d, provenance=prov)

    def test_a_deliberate_sensitivity_run_is_allowed_and_flagged(self):
        d = self._deltas()
        prov = {k: ("audio" if i % 2 else "transcript") for i, k in enumerate(d)}
        panel = score_panel(d, provenance=prov, allow_mixed_provenance=True)
        assert any("MIXED PROVENANCE" in n for n in panel.notes)

    def test_omitting_provenance_still_scores_but_notes_the_gap(self):
        """Existing callers must keep working, but not silently."""
        panel = score_panel(self._deltas())
        assert any("could not run" in n for n in panel.notes)


class TestProvenanceInDiagnostics:
    def test_the_input_path_is_written_to_the_diagnostics_table(self):
        frame = results_to_frame([_result()])
        assert frame.loc["x_q1", "input_path"] == "audio"

    def test_both_paths_round_trip(self):
        audio = _result()
        transcript = _result()
        transcript.input_path = "transcript"
        transcript.record.call_id = "y_q1"
        frame = results_to_frame([audio, transcript])
        assert set(frame["input_path"]) == {"audio", "transcript"}


# --------------------------------------------------------------------------- #
# roster parsing: a title is not a person
# --------------------------------------------------------------------------- #
class TestRosterRejectsTitles:
    """The handoff line introduced a parse artifact.

    "I will now turn the call over to Jane Harper, Chief Executive Officer"
    matches the title-first pattern with the TITLE captured as the name, so the
    roster gained an entry literally called "Chief Executive Officer".
    """

    def _roster(self, *texts: str):
        from callstress.diarize import extract_roster

        t = Transcript(
            utterances=[
                Utterance(start=i * 5.0, end=i * 5.0 + 4.0, text=x)
                for i, x in enumerate(texts)
            ],
            duration=len(texts) * 5.0,
        )
        return extract_roster(t, intro_fraction=1.0)

    def test_a_handoff_line_does_not_create_a_title_shaped_person(self):
        names = [r.name for r in self._roster(
            "Joining us today are Jane Harper, Chief Executive Officer, and "
            "Mark Delgado, Chief Financial Officer.",
            "I will now turn the call over to Jane Harper, Chief Executive Officer.",
        )]
        assert "Chief Executive Officer" not in names
        assert "Jane Harper" in names

    def test_the_real_people_still_resolve(self):
        roster = self._roster(
            "Joining us today are Jane Harper, Chief Executive Officer, and "
            "Mark Delgado, Chief Financial Officer."
        )
        assert {r.name for r in roster} == {"Jane Harper", "Mark Delgado"}
        assert [r.name for r in roster if r.is_ceo] == ["Jane Harper"]

    def test_a_surname_that_is_also_a_role_word_survives(self):
        """Rejecting any name containing a role word would lose real people;
        only an all-role-word capture is an artifact."""
        names = [r.name for r in self._roster(
            "Joining us today are Priya Head, Chief Executive Officer."
        )]
        assert "Priya Head" in names
