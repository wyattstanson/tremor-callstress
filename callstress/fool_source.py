"""A second transcript source: Motley Fool's public call transcripts.

Why a second source at all. The primary provider gives paragraph timings, which
buy the timing channel (speech rate, answer latency). It also costs credits per
call. This source is free and public, and covers far more companies, but it
publishes no timestamps, so a call read from here supports two channels rather
than three: language and tone, with timing absent.

That is a deliberate trade, and it is kept visible rather than papered over.
Utterances from here carry start == end == 0, so `paragraph_timing_features`
and `answer_latency_features` return nothing instead of inventing a rate from
a fabricated duration. The panel scorer then drops the timing features for
want of coverage, which is the correct behaviour: a feature nobody can measure
should not quietly become a zero.

Structure comes from the page's own markup, not from guessing:

    <h2 id="date">            the call's date AND clock time, so `timing` comes
                              from when the call happened rather than when the
                              release crossed the wire
    <h2 id="call-participants">  a list of "Role - Name", so the CEO is named
    <p><strong>Name</strong>: …  one speaker turn

The Q&A boundary is the first turn by someone who is not management and not the
operator. On an earnings call that is always the first analyst, which makes the
boundary a structural fact here rather than a cue-phrase match.

Be a considerate client: `fetch_html` sends a descriptive User-Agent, waits
between requests, and retries only on transient failures.
"""
from __future__ import annotations

import gzip
import html as html_mod
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from callstress.collect import derive_timing
from callstress.diarize import Attribution, RosterEntry
from callstress.models import CallTiming, Section, Transcript, Utterance
from callstress.transcript_source import (
    TranscriptCall,
    TranscriptFormatError,
    abridgement_warning,
    identify_ceo,
)

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
DEFAULT_DELAY_S = 1.5

_DATE_BLOCK = re.compile(
    r'<h2[^>]*id="date"[^>]*>.*?</h2>\s*<p[^>]*>(.*?)</p>', re.IGNORECASE | re.DOTALL
)
_PARTICIPANTS_BLOCK = re.compile(
    r'<h2[^>]*id="call-participants"[^>]*>.*?</h2>\s*<ul[^>]*>(.*?)</ul>',
    re.IGNORECASE | re.DOTALL,
)
_LI = re.compile(r"<li[^>]*>(.*?)</li>", re.IGNORECASE | re.DOTALL)
_TURN = re.compile(
    r"<p[^>]*>\s*<strong>(.*?)</strong>\s*:?\s*(.*?)</p>", re.IGNORECASE | re.DOTALL
)
_TAG = re.compile(r"<[^>]+>")
# "Thursday, July 30, 2026 at 5:00 p.m. ET"
_DATETIME = re.compile(
    r"(?:\w+,\s*)?([A-Z][a-z]+)\s+(\d{1,2}),\s*(\d{4})"
    r"(?:\s*at\s*(\d{1,2}):(\d{2})\s*([ap])\.?m\.?)?",
    re.IGNORECASE,
)
_ANALYST_ROLE = re.compile(r"\banalyst\b", re.IGNORECASE)
_OPERATOR = re.compile(r"^\s*operator\s*$", re.IGNORECASE)


class FoolFetchError(RuntimeError):
    """The page could not be retrieved."""


def _text(fragment: str) -> str:
    return " ".join(html_mod.unescape(_TAG.sub(" ", fragment)).split())


def fetch_html(url: str, *, timeout: int = 45, retries: int = 3, delay_s: float = DEFAULT_DELAY_S) -> str:
    """Fetch one transcript page.

    Retries only transient failures (timeouts, 5xx, 429) with exponential
    backoff. A 404 or 403 is a permanent answer and is not retried: hammering
    it would not help and would not be polite.
    """
    last: Exception | None = None
    for attempt in range(retries):
        if attempt:
            time.sleep(delay_s * (2**attempt))
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Encoding": "gzip",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return raw.decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in {404, 403, 410}:
                raise FoolFetchError(f"{url} returned {exc.code}; not retrying") from exc
            log.warning("fetch %s attempt %d: HTTP %s", url, attempt + 1, exc.code)
        except Exception as exc:
            last = exc
            log.warning("fetch %s attempt %d: %s", url, attempt + 1, exc)
    raise FoolFetchError(f"could not fetch {url} after {retries} attempts: {last}")


@dataclass(slots=True)
class FoolTranscript:
    """What the page states, before it is mapped onto the pipeline's model."""

    url: str
    ticker: str
    call_datetime: datetime | None
    timing: CallTiming | None
    participants: dict[str, str]           # name -> role, management only
    turns: list[tuple[str, str]] = field(default_factory=list)  # (speaker, text)

    @property
    def call_date(self):
        return self.call_datetime.date() if self.call_datetime else None


def parse_datetime(text: str) -> datetime | None:
    """Parse the page's DATE line. Returns None rather than guessing."""
    m = _DATETIME.search(text)
    if not m:
        return None
    month, day, year, hour, minute, ampm = m.groups()
    try:
        base = datetime.strptime(f"{month} {day} {year}", "%B %d %Y")
    except ValueError:
        return None
    if hour and minute and ampm:
        h = int(hour) % 12 + (12 if ampm.lower() == "p" else 0)
        return base.replace(hour=h, minute=int(minute))
    return base


def parse_transcript(page_html: str, ticker: str, url: str = "") -> FoolTranscript:
    """Pull the date, the participant roles and the speaker turns out of a page."""
    date_m = _DATE_BLOCK.search(page_html)
    when = parse_datetime(_text(date_m.group(1))) if date_m else None

    participants: dict[str, str] = {}
    part_m = _PARTICIPANTS_BLOCK.search(page_html)
    if part_m:
        for li in _LI.findall(part_m.group(1)):
            entry = _text(li)
            if " - " in entry:
                role, name = entry.split(" - ", 1)
                participants[name.strip()] = role.strip()

    turns: list[tuple[str, str]] = []
    for name_frag, body_frag in _TURN.findall(page_html):
        speaker, body = _text(name_frag).rstrip(":").strip(), _text(body_frag)
        if speaker and body:
            turns.append((speaker, body))

    if not participants:
        raise TranscriptFormatError(f"no CALL PARTICIPANTS block in {url or 'page'}")
    if not turns:
        raise TranscriptFormatError(f"no speaker turns in {url or 'page'}")

    return FoolTranscript(
        url=url,
        ticker=ticker.upper(),
        call_datetime=when,
        timing=derive_timing(when) if when else None,
        participants=participants,
        turns=turns,
    )


def to_transcript_call(parsed: FoolTranscript) -> TranscriptCall:
    """Map a parsed page onto the pipeline's TranscriptCall.

    Timings are absent, so every utterance gets start == end == 0. That is not
    a placeholder to be filled in later: it makes the duration zero, which is
    exactly what the timing feature functions check before computing a rate.
    """
    warnings: list[str] = [
        "Motley Fool source: no timestamps, so the timing channel "
        "(speech rate, answer latency) is unavailable. Channels: linguistic, sentiment"
    ]

    # Management is whoever the page lists without an analyst-ish role.
    management = {
        name: role
        for name, role in parsed.participants.items()
        if not _ANALYST_ROLE.search(role)
    }
    speaker_records = [
        {"speaker": i, "name": n, "label": n, "role": r, "speakerType": "company_management"}
        for i, (n, r) in enumerate(management.items())
    ]
    ceo_name, ceo_warnings = identify_ceo(speaker_records)
    warnings.extend(ceo_warnings)

    def classify(speaker: str) -> str:
        if _OPERATOR.match(speaker):
            return "operator"
        if speaker in management:
            return "management"
        return "analyst"   # anyone the page did not list as management

    # The Q&A section opens at the first analyst turn, which on an earnings
    # call is always the operator handing over to the first questioner.
    first_analyst = next(
        (i for i, (sp, _) in enumerate(parsed.turns) if classify(sp) == "analyst"), None
    )
    if first_analyst is None:
        warnings.append(
            "no analyst spoke on this page, so there is no Q&A section to contrast "
            "against the prepared remarks"
        )

    utterances: list[Utterance] = []
    for i, (speaker, text) in enumerate(parsed.turns):
        kind = classify(speaker)
        if first_analyst is None:
            section = Section.UNKNOWN
        else:
            section = Section.PREPARED if i < first_analyst else Section.QA
        utterances.append(
            Utterance(
                start=0.0,          # no timestamps on this source, deliberately
                end=0.0,
                text=text,
                words=[],
                speaker="operator" if kind == "operator" else
                        "analyst" if kind == "analyst" else speaker,
                section=section,
                is_answer=(section is Section.QA and kind == "management"),
            )
        )

    ceo_answers = sum(1 for u in utterances if u.is_answer and u.speaker == ceo_name)
    if ceo_name and ceo_answers == 0:
        warnings.append(
            f"{ceo_name} is listed as CEO but answered no questions; "
            "scoring management in aggregate"
        )

    # Check whether this publisher condensed the scripted section, measured on
    # exactly the speaker the pipeline will score: the CEO when one was found,
    # management in aggregate otherwise. Measuring all of management when only
    # the CEO is scored would hide an abridged CEO statement behind the CFO's.
    scored = ceo_name if ceo_answers else None
    prep_words = sum(
        len(u.text.split())
        for u in utterances
        if u.section is Section.PREPARED
        and (u.speaker == scored if scored else u.speaker not in {"operator", "analyst"})
    )
    qa_words = sum(
        len(u.text.split())
        for u in utterances
        if u.is_answer and (u.speaker == scored if scored else True)
    )
    if (abridged := abridgement_warning(prep_words, qa_words)) is not None:
        warnings.append(abridged)

    attribution = Attribution(
        method="fool_participant_list",
        ceo_name=ceo_name if ceo_answers else None,
        roster=[
            RosterEntry(name=n, title=r, is_ceo=(n == ceo_name))
            for n, r in management.items()
        ],
        confidence="high" if ceo_answers else "low",
        warnings=warnings,
    )
    transcript = Transcript(
        utterances=utterances,
        language=None,
        duration=0.0,
        model="motley-fool/transcript",
        audio_sha256="",
    )
    return TranscriptCall(
        transcript=transcript,
        attribution=attribution,
        ceo_name=ceo_name,
        qa_start_s=None,
        duration_s=0.0,
        has_word_timings=False,
        has_timestamps=False,
        source="motley-fool",
        warnings=warnings,
    )


def load_fool_html(path: str | Path, ticker: str) -> TranscriptCall:
    """Parse a saved page from disk."""
    p = Path(path)
    return to_transcript_call(parse_transcript(p.read_text(encoding="utf-8"), ticker, str(p)))
