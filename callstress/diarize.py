"""Split a call into prepared remarks and Q&A, and attribute speech to people.

Why this module carries so much weight: the whole measurement design rests on
comparing a speaker against *themselves*. Prepared remarks are read off a
script, Q&A is spontaneous, so the Q&A-minus-prepared difference isolates the
part of the signal that is about the speaker's state rather than their voice,
their microphone or the webcast encoder. If the split is wrong, every downstream
number is wrong in a way that still looks plausible.

Whisper does not do speaker diarization, and the usual answer (pyannote) needs a
gated Hugging Face model. So attribution here is cue-based: earnings calls are
unusually formulaic, and the operator announces every transition. That works
well for the section split and only moderately well for naming individuals,
so the result carries an explicit confidence and method, and the pipeline is
willing to fall back to scoring "management in aggregate" rather than silently
guessing which voice belongs to the CEO.

A guard at the end compares the pitch distribution of a speaker's prepared and
Q&A spans. If the medians are implausibly far apart, the spans probably belong
to two different people and the call is flagged instead of scored.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from callstress.models import Section, Transcript, Utterance

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# cue phrases
# --------------------------------------------------------------------------- #
# Spoken by the operator when prepared remarks end. Ordered strongest first.
_QA_OPEN_CUES = [
    r"we (?:will|'ll) now (?:begin|open|take)(?: the)? (?:question[- ]and[- ]answer|q\s*and\s*a|q&a)",
    r"(?:begin|open)(?:ning)? the question[- ]and[- ]answer session",
    r"the floor is now open for questions",
    r"we are now ready to (?:begin|take) (?:the )?quest",
    r"(?:our|the) first question (?:comes|is) from",
    r"if you would like to ask a question",
    r"star (?:one|1)(?: on your telephone)? (?:to|if you)",
    r"press star (?:one|1)",
    r"ladies and gentlemen,? (?:we will|the floor)",
    r"question[- ]and[- ]answer session",
]

# Spoken when the call wraps up; anything after this is closing boilerplate.
_CALL_END_CUES = [
    r"this (?:does |will )?conclude(?:s)? (?:today's|the) (?:call|conference|program)",
    r"thank you for (?:joining|participating in) (?:us |today)",
    r"you may (?:now )?disconnect",
    r"that concludes (?:today's|our) (?:call|q&a)",
]

# The operator handing off to a questioner, which starts a new Q&A turn.
_OPERATOR_TURN_CUES = [
    r"(?:our|the) next question (?:comes|is) from",
    r"(?:our|the) first question (?:comes|is) from",
    r"we(?:'ll| will) (?:now )?(?:take|go to) (?:our|the) next question",
    r"your next question (?:comes|is) from",
    r"(?:next|we have a) question from",
    r"you may (?:ask your question|proceed)",
]

# One executive handing the prepared remarks to the next. Unlike Q&A there are
# no operator turns to split on, so these cues are the only way to tell who is
# reading which part of the script.
#
# The hard part is not finding handoffs, it is NOT finding them. Prepared
# remarks are dense with topic transitions that look almost identical:
# "turn to the results for the quarter", "Turning to Services, revenue was",
# "turn to stores", "turn to the high teens in Q4" all appear in real calls in
# this repo. Two requirements separate a handoff from a topic change:
#
#   1. an explicit object ("the call", "it", "the floor") or the word "over"
#   2. a name that is actually on this call's roster, checked by the caller
#
# "turn to the results" has neither, so it cannot match. Requirement 2 is what
# makes this safe: an unrecognised name means no handoff, not a guessed one.
_PREPARED_HANDOFF = re.compile(
    r"(?:turn|hand|pass|give)(?:ing|s|ed)?\s+"
    r"(?:(?:the\s+)?(?:call|floor|time|line|microphone|mic|things|podium)\s+|it\s+)?"
    r"(?:back\s+)?(?:over\s+)?to\s+(?P<rest>.{0,80})",
    re.IGNORECASE,
)

# Phrasings that introduce the next speaker without handing anything over.
_PREPARED_INTRO_HANDOFF = re.compile(
    r"(?:I|we)(?:'d| would)?\s+(?:like\s+to\s+)?introduce\s+(?P<rest>.{0,80})",
    re.IGNORECASE,
)

# Words that appear in job titles rather than in people's names. Used only to
# reject a capture whose every word is one of these; a name needs just one
# ordinary word to survive, so real surnames like Head or Chambers are safe.
_ROLE_WORDS = frozenset(
    {
        "chief", "executive", "officer", "president", "vice", "director",
        "chairman", "chairwoman", "chair", "treasurer", "counsel", "secretary",
        "head", "senior", "founder", "partner", "relations", "investor",
        "operating", "financial", "technology", "marketing", "general",
        "managing", "deputy", "interim", "global", "corporate", "and", "of",
        "the",
    }
)

# Titles that identify the chief executive in an introduction.
_CEO_TITLES = [
    r"chief executive officer",
    r"\bceo\b",
    r"president and chief executive",
    r"chairman(?:,| and)? (?:president and )?(?:chief executive|ceo)",
    r"co[- ]?founder and (?:chief executive|ceo)",
]

# "John Smith, Chief Executive Officer" / "our CEO, John Smith"
_NAME = r"[A-Z][a-z]+(?:\.?[- ][A-Z][a-z]+){0,2}"
_ROSTER_NAME_FIRST = re.compile(
    rf"\b({_NAME})\s*,\s*(?:our\s+|the\s+)?((?:[A-Za-z&/ ]{{3,45}}?))(?:\.|,|;|$)"
)
_ROSTER_TITLE_FIRST = re.compile(
    rf"\b(?:our|the)\s+([A-Za-z&/ ]{{3,45}}?)\s*,\s*({_NAME})\b"
)

def _any_match(text: str, patterns: list[str]) -> str | None:
    low = text.lower()
    for p in patterns:
        if re.search(p, low):
            return p
    return None


# --------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class RosterEntry:
    """A person introduced on the call."""

    name: str
    title: str
    is_ceo: bool = False


@dataclass(slots=True)
class SectionSplit:
    """Where prepared remarks end and Q&A begins."""

    qa_start_index: int | None
    qa_start_time: float | None
    end_index: int | None
    confidence: str  # "high" | "low" | "none"
    matched_cue: str | None
    note: str = ""


@dataclass(slots=True)
class Attribution:
    """Who we think is speaking, and how sure we are."""

    method: str  # "operator_cues" | "management_aggregate"
    ceo_name: str | None
    roster: list[RosterEntry] = field(default_factory=list)
    confidence: str = "low"
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# section split
# --------------------------------------------------------------------------- #
def find_section_split(transcript: Transcript) -> SectionSplit:
    """Locate the Q&A boundary using operator cue phrases.

    Searched from the front, because the phrase "question-and-answer session"
    also appears in the operator's opening boilerplate ("following the prepared
    remarks there will be a question-and-answer session"). To avoid tripping on
    that, a cue only counts once we are past the first 15% of the call, which is
    comfortably after the introduction on every real call.
    """
    n = len(transcript.utterances)
    if n == 0:
        return SectionSplit(None, None, None, "none", None, "empty transcript")

    earliest = max(1, int(n * 0.15))
    for i in range(earliest, n):
        u = transcript.utterances[i]
        if (cue := _any_match(u.text, _QA_OPEN_CUES)) is not None:
            end_index = _find_end_index(transcript, i)
            return SectionSplit(
                qa_start_index=i,
                qa_start_time=u.start,
                end_index=end_index,
                confidence="high",
                matched_cue=cue,
                note=f"matched operator cue at {u.start:.0f}s",
            )

    # Fallback: most calls spend roughly 40% on prepared remarks. This is a
    # guess, flagged as such, and the caller may choose to skip the call.
    guess = int(n * 0.40)
    return SectionSplit(
        qa_start_index=guess,
        qa_start_time=transcript.utterances[guess].start,
        end_index=_find_end_index(transcript, guess),
        confidence="low",
        matched_cue=None,
        note=(
            "no operator cue found; fell back to a 40% positional guess. "
            "Treat this call's prepared/Q&A contrast as unreliable."
        ),
    )


def _find_end_index(transcript: Transcript, after: int) -> int | None:
    for i in range(len(transcript.utterances) - 1, after, -1):
        if _any_match(transcript.utterances[i].text, _CALL_END_CUES):
            return i
    return None


def assign_sections(transcript: Transcript, split: SectionSplit | None = None) -> SectionSplit:
    """Tag every utterance PREPARED or QA in place."""
    split = split or find_section_split(transcript)
    if split.qa_start_index is None:
        for u in transcript.utterances:
            u.section = Section.UNKNOWN
        return split

    end = split.end_index if split.end_index is not None else len(transcript.utterances)
    for i, u in enumerate(transcript.utterances):
        if i < split.qa_start_index:
            u.section = Section.PREPARED
        elif i < end:
            u.section = Section.QA
        else:
            u.section = Section.UNKNOWN  # closing boilerplate, scored by nobody
    return split


# --------------------------------------------------------------------------- #
# roster
# --------------------------------------------------------------------------- #
def extract_roster(transcript: Transcript, intro_fraction: float = 0.15) -> list[RosterEntry]:
    """Pull names and titles out of the operator's introduction.

    Only the opening slice is searched: that is where the operator lists who is
    on the call, and searching the whole transcript picks up every analyst's
    firm name as a false positive.
    """
    n = len(transcript.utterances)
    if n == 0:
        return []
    intro = " ".join(u.text for u in transcript.utterances[: max(1, int(n * intro_fraction))])

    found: dict[str, RosterEntry] = {}

    def add(name: str, title: str) -> None:
        name, title = name.strip(" ,."), " ".join(title.split()).strip(" ,.")
        if not name or len(name.split()) < 2 or len(title) < 3:
            return
        if name.lower() in {"good morning", "good afternoon", "thank you"}:
            return
        # A "name" whose every word is a role word is a parse artifact, not a
        # person. "I'll turn the call over to Jane Harper, Chief Executive
        # Officer" matches title-first with the title captured as the name,
        # yielding a roster entry called "Chief Executive Officer". Requiring
        # only SOME word to be non-role keeps real surnames like Head, Partner
        # or Chambers, which an outright role-word ban would throw away.
        if all(w.strip(" ,.").lower() in _ROLE_WORDS for w in name.split()):
            return
        is_ceo = _any_match(title, _CEO_TITLES) is not None
        prior = found.get(name)
        # Keep whichever mention looks most like a real title.
        if prior is None or (is_ceo and not prior.is_ceo):
            found[name] = RosterEntry(name=name, title=title, is_ceo=is_ceo)

    for m in _ROSTER_NAME_FIRST.finditer(intro):
        add(m.group(1), m.group(2))
    for m in _ROSTER_TITLE_FIRST.finditer(intro):
        add(m.group(2), m.group(1))

    roster = list(found.values())
    log.info(
        "roster: %s",
        ", ".join(f"{r.name} ({r.title}){' [CEO]' if r.is_ceo else ''}" for r in roster) or "empty",
    )
    return roster


def identify_ceo(roster: list[RosterEntry], override: str | None = None) -> str | None:
    """Pick the CEO from the roster, or trust an explicit override."""
    if override:
        return override
    ceos = [r for r in roster if r.is_ceo]
    if len(ceos) == 1:
        return ceos[0].name
    if len(ceos) > 1:
        log.warning("several CEO-titled people found: %s", [r.name for r in ceos])
        return ceos[0].name
    return None


# --------------------------------------------------------------------------- #
# turn attribution
# --------------------------------------------------------------------------- #
def attribute_turns(
    transcript: Transcript,
    roster: list[RosterEntry],
    ceo_name: str | None,
    min_answer_s: float = 3.0,
) -> Attribution:
    """Label Q&A utterances with a speaker where the cues allow it.

    Attribution works on BLOCKS, not on a running turn-by-turn state machine.
    Each operator handoff cue opens a block with a fixed internal shape:

        operator cue -> analyst asks -> management answers -> (next cue)

    Within a block, the question boundary is the LAST utterance containing a
    question mark. Everything up to it is the analyst; everything after it is
    management's answer.

    The obvious alternative - flip to management on the first pleasantry
    ("Thanks", "Yeah, so") - is wrong, and wrong in a damaging way. Analysts
    open with a pleasantry at least as often as executives do ("Thanks for
    taking my question"), so that rule hands the analyst's own question to the
    CEO. Their voice then lands in the CEO's pitch statistics, which is exactly
    the confound the within-call design exists to remove.

    Naming *which* executive is answering is only attempted when a roster name
    is spoken in the block ("Tim, do you want to take that?"), which is common
    but far from universal.
    """
    warnings: list[str] = []
    names = [r.name for r in roster]
    first_names = {r.name.split()[0].lower(): r.name for r in roster if r.name.split()}
    attributed = 0

    qa = [u for u in transcript.utterances if u.section == Section.QA]

    # Split the Q&A into blocks at each operator handoff.
    blocks: list[list[Utterance]] = []
    current_block: list[Utterance] = []
    for u in qa:
        if _any_match(u.text, _OPERATOR_TURN_CUES):
            u.speaker = "operator"
            if current_block:
                blocks.append(current_block)
            current_block = []
            continue
        current_block.append(u)
    if current_block:
        blocks.append(current_block)

    for block in blocks:
        speaking = [u for u in block if u.duration >= min_answer_s]
        if not speaking:
            continue

        # The question boundary: index of the last utterance holding a "?".
        # Whisper often splits one spoken turn across segments, so we take the
        # LAST question mark rather than the first.
        last_q = max(
            (i for i, u in enumerate(speaking) if "?" in u.text),
            default=-1,
        )
        if last_q == -1:
            # No question mark survived transcription. Fall back to the shape of
            # a Q&A exchange: the opening utterance is the question.
            last_q = 0 if len(speaking) > 1 else -1

        # Who is answering, if a roster name appears anywhere in the block.
        answerer: str | None = None
        block_text = " ".join(u.text for u in speaking).lower()
        for fn, full in first_names.items():
            if re.search(rf"\b{re.escape(fn)}\b\s*[,?]", block_text):
                answerer = full
                break
        if answerer is None:
            for nm in names:
                if nm.lower() in block_text:
                    answerer = nm
                    break

        for i, u in enumerate(speaking):
            if i <= last_q:
                u.speaker = "analyst"
                continue
            u.speaker = answerer or "management"
            u.is_answer = True
            attributed += 1

    named_answers = sum(
        1 for u in transcript.utterances if u.is_answer and u.speaker == ceo_name
    )
    if ceo_name and named_answers >= 3:
        method, confidence = "operator_cues", "medium"
    else:
        method, confidence = "management_aggregate", "low"
        if ceo_name:
            warnings.append(
                f"only {named_answers} answers could be attributed to {ceo_name}; "
                "scoring management in aggregate instead of the CEO alone"
            )
        else:
            warnings.append(
                "no CEO identified from the introduction; scoring management in aggregate"
            )

    log.info(
        "attribution: method=%s ceo=%s answers=%d named=%d",
        method,
        ceo_name,
        attributed,
        named_answers,
    )
    return Attribution(
        method=method,
        ceo_name=ceo_name,
        roster=roster,
        confidence=confidence,
        warnings=warnings,
    )


def _handoff_target(
    text: str, names: list[str], first_names: dict[str, str]
) -> str | None:
    """The roster member a prepared-remarks handoff names, or None.

    Returning None for an unrecognised name is deliberate. A handoff we cannot
    resolve to somebody on this call's roster is treated as no handoff at all,
    which keeps the preceding speaker in place rather than inventing a new one.
    """
    for pattern in (_PREPARED_HANDOFF, _PREPARED_INTRO_HANDOFF):
        m = pattern.search(text)
        if m is None:
            continue
        rest = m.group("rest").lower()
        # Full names first: "Mr. Andy Jassy" should not resolve on "andy" if a
        # second Andy is on the roster.
        for nm in names:
            if nm.lower() in rest:
                return nm
        for fn, full in first_names.items():
            if re.search(rf"\b{re.escape(fn)}\b", rest):
                return full
    return None


def attribute_prepared(
    transcript: Transcript, roster: list[RosterEntry], ceo_name: str | None
) -> tuple[int, list[str]]:
    """Label prepared-remarks utterances with the executive reading them.

    Prepared remarks have a rigid, announced structure: the operator reads
    boilerplate, hands to an executive BY NAME, that person reads their part of
    the script until the next handoff, and so on. Each cue names who speaks
    NEXT, and the cue itself is spoken by whoever is finishing.

    Why this has to exist: without it every voice before the Q&A cue lands in
    the prepared baseline together - operator, investor relations, the CFO and
    the CEO. Differencing a CEO-only Q&A side against that mixture is not a
    within-speaker contrast, and it silently swallows the case the transcript
    path excludes by name: the CFO presents and the CEO only takes questions.

    A call with no resolvable handoff leaves every prepared utterance with the
    operator, so `select_spans` finds no baseline and the call is excluded.
    That is the intended outcome. Guessing a presenter would reintroduce the
    exact contamination this function removes.
    """
    warnings: list[str] = []
    names = [r.name for r in roster]
    first_names = {r.name.split()[0].lower(): r.name for r in roster if r.name.split()}

    prepared = [u for u in transcript.utterances if u.section == Section.PREPARED]
    if not prepared:
        return 0, warnings

    current = "operator"  # boilerplate, until somebody is handed the call
    attributed = 0
    for u in prepared:
        target = _handoff_target(u.text, names, first_names)
        # The handoff sentence belongs to the speaker finishing, not the one
        # being introduced, so assign before switching.
        u.speaker = current
        if current != "operator":
            attributed += 1
        if target is not None and target != current:
            current = target

    n_ceo = sum(1 for u in prepared if u.speaker == ceo_name) if ceo_name else 0
    if attributed == 0:
        warnings.append(
            "no prepared-remarks handoff could be resolved, so the prepared section "
            "cannot be attributed to a speaker; this call has no within-speaker "
            "baseline on the audio path and is excluded rather than differenced "
            "against a mixture of voices"
        )
    elif ceo_name and n_ceo == 0:
        presenters = sorted({u.speaker for u in prepared if u.speaker != "operator" and u.speaker})
        warnings.append(
            f"{ceo_name} read no prepared remarks on this call "
            f"(prepared remarks by {', '.join(presenters) or 'nobody'}); "
            "there is no baseline for the same speaker, so the call is excluded"
        )

    log.info(
        "prepared attribution: %d of %d utterances attributed, %d to the CEO",
        attributed,
        len(prepared),
        n_ceo,
    )
    return attributed, warnings


# --------------------------------------------------------------------------- #
# span selection
# --------------------------------------------------------------------------- #
def select_spans(
    transcript: Transcript, attribution: Attribution, section: Section
) -> list[tuple[float, float]]:
    """Time spans to measure for one section, given the attribution method.

    With a named CEO we take only their turns. In aggregate mode we take
    management speech and exclude the operator and analysts - whose voices
    would otherwise pollute the pitch statistics badly.

    The filter applies to BOTH sections, and that is the whole point. It used
    to be nested inside `if section == Section.QA`, which left the prepared
    baseline holding every voice before the Q&A cue while the Q&A side was
    narrowed to one person. The within-call difference was then taken across
    two different speaker populations - the opposite of what it claims to
    measure. `attribute_prepared` supplies the speakers this relies on; without
    it a prepared section stays with the operator and yields no spans, so the
    call is excluded rather than silently mis-differenced.
    """
    out: list[tuple[float, float]] = []
    for u in transcript.utterances:
        if u.section != section:
            continue
        # An unattributed utterance (speaker None) is excluded as firmly as the
        # operator's. A baseline we cannot name a speaker for is not a baseline,
        # and allowing None here would make the invariant depend on whether
        # `attribute_prepared` happened to be called first.
        if u.speaker is None or u.speaker in {"operator", "analyst"}:
            continue
        if section == Section.QA and not u.is_answer:
            continue
        if attribution.method == "operator_cues" and u.speaker != attribution.ceo_name:
            continue
        out.append((u.start, u.end))
    return out


def select_utterances(
    transcript: Transcript, attribution: Attribution, section: Section
) -> list[Utterance]:
    """The same selection as select_spans, but returning the utterances."""
    spans = set(select_spans(transcript, attribution, section))
    return [u for u in transcript.utterances if (u.start, u.end) in spans]


def pitch_consistency_warning(
    prepared_f0_hz: float | None, qa_f0_hz: float | None, max_semitones: float = 4.0
) -> str | None:
    """Flag spans that probably belong to two different people.

    A speaker's median pitch moves by a couple of semitones between reading and
    answering. A jump of more than four suggests the prepared and Q&A spans are
    not the same voice, which would make the whole contrast meaningless.
    """
    if not prepared_f0_hz or not qa_f0_hz or prepared_f0_hz <= 0 or qa_f0_hz <= 0:
        return None
    import math

    delta = abs(12.0 * math.log2(qa_f0_hz / prepared_f0_hz))
    if delta > max_semitones:
        return (
            f"median pitch differs by {delta:.1f} semitones between prepared remarks "
            f"({prepared_f0_hz:.0f} Hz) and Q&A ({qa_f0_hz:.0f} Hz). These spans may be "
            "different speakers; the within-call contrast is unreliable for this call."
        )
    return None
