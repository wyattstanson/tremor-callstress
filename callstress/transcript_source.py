"""Load a speaker-attributed transcript and use it instead of guessing.

`diarize.py` reconstructs a call's structure from operator cue phrases because
Whisper does not diarize and real diarization needs a gated model. That works
for the section split and only moderately well for naming individuals, and it
is the biggest validity risk in the project: if an analyst's turn is scored as
the CEO's, a second voice lands in the CEO's pitch statistics and the
within-call contrast stops meaning anything.

A provider transcript removes the guessing. It carries, as data:

    speakers      name, role and whether they are management, an analyst or
                  the operator. The CEO is labelled.
    sections      the Q&A boundary as a timestamp, not a cue phrase.
    paragraphs    start and end seconds with a speaker reference.

So the structure is known rather than inferred, and the same timestamps can
slice the audio when audio is available.

What a transcript does NOT give is the waveform, so the acoustic channel
(pitch, jitter, shimmer, HNR) is unavailable on this path. Three things survive:
language, tone, and coarse timing. The timing is paragraph-level rather than
word-level, so speech rate and answer latency are measurable but within-answer
micro-pauses are not. `TranscriptCall.available_channels` reports this so the
scorer is never silently asked for a channel that cannot exist.

The loader is written against the shape fiscal.ai returns. `load_transcript`
dispatches on the recorded provider so another source can be added without the
pipeline noticing.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from callstress.diarize import Attribution, RosterEntry
from callstress.models import Section, Transcript, Utterance

log = logging.getLogger(__name__)

# A sitting chief executive, as distinct from an incoming, former, interim or
# divisional one. Apple's Q3 2026 call lists both "CEO" and "Incoming CEO".
_CEO_EXACT = re.compile(r"^\s*(?:ceo|chief executive officer)\s*$", re.IGNORECASE)
_CEO_LOOSE = re.compile(r"\b(?:ceo|chief executive)\b", re.IGNORECASE)
_NOT_SITTING = re.compile(
    r"\b(?:incoming|former|outgoing|interim|deputy|co[- ]?ceo|designate)\b", re.IGNORECASE
)

MANAGEMENT = "company_management"
ANALYST = "analyst"
OPERATOR = "operator"


class TranscriptFormatError(RuntimeError):
    """Raised when a saved transcript does not have the expected shape."""


@dataclass(slots=True)
class TranscriptCall:
    """A loaded transcript plus what it can and cannot measure."""

    transcript: Transcript
    attribution: Attribution
    ceo_name: str | None
    qa_start_s: float | None
    duration_s: float
    has_word_timings: bool
    source: str = ""
    warnings: list[str] = field(default_factory=list)
    has_timestamps: bool = True

    @property
    def available_channels(self) -> tuple[str, ...]:
        """Channels this source can populate.

        Acoustic always needs a waveform, so it is never available here. Timing
        needs timestamps of some kind: with paragraph stamps it is coarse but
        real, and without them (a source that publishes only text) it is absent
        entirely. Reporting it anyway would let the scorer ask for a rate that
        cannot be computed.
        """
        channels = ["linguistic", "sentiment"]
        if self.has_timestamps:
            channels.append("timing")
        return tuple(channels)


# A full earnings call runs roughly 100 to 160 spoken words per minute, so an
# hour of speech is on the order of 9,000 words. Some publishers condense the
# prepared statement into a summary while transcribing the Q&A near-verbatim.
MIN_PREPARED_TO_QA_RATIO = 0.25

# A scripted statement on a real earnings call runs well over a thousand words.
# Below this floor, two things are true at once and either is disqualifying:
# the section was probably condensed by the publisher, and the per-thousand-word
# rates the linguistic features are built from are too noisy to difference.
MIN_SECTION_WORDS = 400


def abridgement_warning(
    prepared_words: int,
    qa_words: int,
    min_ratio: float = MIN_PREPARED_TO_QA_RATIO,
    min_words: int = MIN_SECTION_WORDS,
) -> str | None:
    """Flag a transcript whose prepared remarks look summarised, not transcribed.

    This is a correctness guard, not a style check. The whole measurement is
    Q&A minus prepared remarks by the same speaker. If a publisher condenses
    the scripted section and transcribes the spontaneous one in full, the
    difference stops being "script versus spontaneous" and becomes "an editor's
    summary versus a transcript", which no amount of careful scoring can undo.

    On a real call the CEO's prepared remarks are usually longer than their
    Q&A answers. Falling below a quarter of the Q&A word count is a strong
    signal the script was abridged. Found in practice: an Apple call where one
    source carried 2,219 words of prepared remarks and another carried 233.
    """
    if qa_words <= 0 or prepared_words < 0:
        return None

    reasons: list[str] = []
    if prepared_words < min_words:
        reasons.append(
            f"the prepared section is only {prepared_words} words, below the "
            f"{min_words}-word floor a scripted statement should clear"
        )
    ratio = prepared_words / qa_words
    if ratio < min_ratio:
        reasons.append(
            f"it is {ratio:.2f} of the {qa_words}-word Q&A, below {min_ratio:.2f}"
        )
    if not reasons:
        return None

    return (
        f"Prepared remarks look summarised rather than transcribed: {'; and '.join(reasons)}. "
        "Differencing Q&A against a condensed script measures the publisher's editing, "
        "not the speaker, and per-thousand-word rates are unstable on so little text. "
        "This call is excluded."
    )


def identify_ceo(speakers: list[dict[str, Any]]) -> tuple[str | None, list[str]]:
    """Pick the sitting chief executive from the speaker map.

    Prefers an exact "CEO" role over a looser match, so an incoming or former
    chief executive on the same call is not mistaken for the current one.
    """
    warnings: list[str] = []
    exact = [s for s in speakers if _CEO_EXACT.match(str(s.get("role") or ""))]
    if len(exact) == 1:
        return str(exact[0].get("name") or exact[0].get("label")), warnings
    if len(exact) > 1:
        names = [str(s.get("name")) for s in exact]
        warnings.append(f"several speakers titled exactly CEO: {names}; using the first")
        return names[0], warnings

    loose = [
        s
        for s in speakers
        if _CEO_LOOSE.search(str(s.get("role") or ""))
        and not _NOT_SITTING.search(str(s.get("role") or ""))
    ]
    if loose:
        return str(loose[0].get("name") or loose[0].get("label")), warnings

    excluded = [
        f"{s.get('name')} ({s.get('role')})"
        for s in speakers
        if _CEO_LOOSE.search(str(s.get("role") or ""))
    ]
    if excluded:
        warnings.append(
            f"only non-sitting chief executives on this call: {excluded}; "
            "scoring management in aggregate"
        )
    else:
        warnings.append("no CEO in the speaker map; scoring management in aggregate")
    return None, warnings


def _qa_start(sections: list[dict[str, Any]]) -> float | None:
    for s in sections or []:
        if str(s.get("sectionType", "")).lower() in {"qa", "q&a", "questions"}:
            start = s.get("start")
            if start is not None:
                return float(start)
    return None


def load_fiscal_ai(payload: dict[str, Any]) -> TranscriptCall:
    """Convert a fiscal.ai transcript payload into the pipeline's model."""
    try:
        speakers = list(payload["speakers"])
        paragraphs = list(payload["transcript"]["paragraphs"])
    except (KeyError, TypeError) as exc:
        raise TranscriptFormatError(
            "payload is missing 'speakers' or 'transcript.paragraphs'"
        ) from exc
    if not paragraphs:
        raise TranscriptFormatError("transcript has no paragraphs")

    by_id = {s.get("speaker"): s for s in speakers}
    ceo_name, warnings = identify_ceo(speakers)
    qa_start = _qa_start(payload.get("sections") or [])
    if qa_start is None:
        warnings.append(
            "no Q&A section boundary in the transcript; the prepared/Q&A "
            "contrast cannot be computed for this call"
        )

    utterances: list[Utterance] = []
    for p in paragraphs:
        spk = by_id.get(p.get("speaker"), {})
        stype = str(spk.get("speakerType") or "").lower()
        name = str(spk.get("name") or spk.get("label") or "unknown")
        start, end = float(p.get("start", 0.0)), float(p.get("end", 0.0))

        if qa_start is None:
            section = Section.UNKNOWN
        elif end <= qa_start:
            section = Section.PREPARED
        elif start >= qa_start:
            section = Section.QA
        else:
            # Straddles the boundary: assign by where most of it sits.
            section = Section.PREPARED if (qa_start - start) > (end - qa_start) else Section.QA

        speaker = "operator" if stype == OPERATOR else "analyst" if stype == ANALYST else name
        utterances.append(
            Utterance(
                start=start,
                end=end,
                text=str(p.get("text") or "").strip(),
                words=[],  # paragraph granularity: no word stamps on this path
                speaker=speaker,
                section=section,
                is_answer=(section is Section.QA and stype == MANAGEMENT),
            )
        )

    duration = max(u.end for u in utterances)
    roster = [
        RosterEntry(
            name=str(s.get("name") or s.get("label") or "unknown"),
            title=str(s.get("role") or ""),
            is_ceo=bool(ceo_name) and str(s.get("name")) == ceo_name,
        )
        for s in speakers
        if str(s.get("speakerType") or "").lower() == MANAGEMENT
    ]

    ceo_answers = sum(1 for u in utterances if u.is_answer and u.speaker == ceo_name)
    if ceo_name and ceo_answers == 0:
        warnings.append(
            f"{ceo_name} is listed as CEO but answered no questions; "
            "scoring management in aggregate"
        )

    attribution = Attribution(
        method="transcript_speaker_map",
        ceo_name=ceo_name if ceo_answers else None,
        roster=roster,
        confidence="high" if ceo_answers else "low",
        warnings=warnings,
    )

    transcript = Transcript(
        utterances=utterances,
        language=None,
        duration=duration,
        model="fiscal-ai/transcript",
        audio_sha256="",
    )
    log.info(
        "loaded transcript: %d paragraphs, ceo=%s (%d answers), qa_start=%ss",
        len(utterances),
        ceo_name,
        ceo_answers,
        f"{qa_start:.0f}" if qa_start else "none",
    )
    return TranscriptCall(
        transcript=transcript,
        attribution=attribution,
        ceo_name=ceo_name,
        qa_start_s=qa_start,
        duration_s=duration,
        has_word_timings=False,
        source="fiscal-ai",
        warnings=warnings,
    )


_LOADERS = {"fiscal-ai": load_fiscal_ai}


def load_transcript(path: str | Path) -> TranscriptCall:
    """Load a saved transcript, dispatching on its recorded provider."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"transcript not found: {p}")
    payload = json.loads(p.read_text(encoding="utf-8"))
    provider = str((payload.get("_meta") or {}).get("provider") or "fiscal-ai")
    loader = _LOADERS.get(provider)
    if loader is None:
        raise TranscriptFormatError(
            f"no loader for provider {provider!r}; known: {sorted(_LOADERS)}"
        )
    return loader(payload)


# --------------------------------------------------------------------------- #
# timing features at paragraph granularity
# --------------------------------------------------------------------------- #
def paragraph_timing_features(utterances: list[Utterance]) -> dict[str, float]:
    """Speech-rate features from paragraph start/end stamps.

    Only within-paragraph quantities are computed. Gaps BETWEEN paragraphs are
    deliberately excluded here: in Q&A the gap between two management answers
    contains an entire analyst question, and counting it as hesitation is the
    same phantom-pause mistake the word-level path had to fix.
    """
    usable = [u for u in utterances if u.duration > 0 and u.text.strip()]
    if not usable:
        return {}
    words = sum(len(u.text.split()) for u in usable)
    speaking = sum(u.duration for u in usable)
    if speaking <= 0 or words == 0:
        return {}
    rates = [len(u.text.split()) / u.duration * 60.0 for u in usable]
    mean_rate = sum(rates) / len(rates)
    var = sum((r - mean_rate) ** 2 for r in rates) / len(rates)
    return {
        "words_per_min_speaking": words / speaking * 60.0,
        "speech_rate_std": var**0.5,
        "mean_turn_s": speaking / len(usable),
    }


def answer_latency_features(
    transcript: Transcript, max_gap_s: float = 30.0
) -> dict[str, float]:
    """How long management takes to start answering after a question ends.

    Only available when the transcript carries timings, and it is a genuinely
    useful stress marker: hesitation before speaking is hard to fake and is not
    recoverable from text alone. Gaps beyond `max_gap_s` are dropped as
    transcription or editing artifacts rather than real silence.
    """
    utts = [u for u in transcript.utterances if u.section is Section.QA]
    latencies: list[float] = []
    for prev, curr in zip(utts, utts[1:]):
        if prev.speaker != "analyst" or not curr.is_answer:
            continue
        gap = curr.start - prev.end
        if 0.0 <= gap <= max_gap_s:
            latencies.append(gap)
    if not latencies:
        return {}
    mean = sum(latencies) / len(latencies)
    var = sum((x - mean) ** 2 for x in latencies) / len(latencies)
    return {
        "answer_latency_mean_s": mean,
        "answer_latency_max_s": max(latencies),
        "answer_latency_std_s": var**0.5,
        "n_answer_latencies": float(len(latencies)),
    }
