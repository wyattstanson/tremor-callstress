"""Typed records passed between connectors.

Everything here is plain data: connectors produce these, the scorer consumes
them. No connector reaches into another connector's internals.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date
from enum import Enum
from typing import Any, Literal

import numpy as np


class Section(str, Enum):
    """Which part of the call an utterance belongs to.

    PREPARED remarks are read from a script, so they are the within-call
    baseline for an individual speaker. QA is spontaneous and is where stress
    actually shows up. Differencing QA against PREPARED cancels out speaker
    identity, microphone, codec and bitrate - the confounds that otherwise
    dominate raw acoustic features.
    """

    PREPARED = "prepared"
    QA = "qa"
    UNKNOWN = "unknown"


class CallTiming(str, Enum):
    """When the call happened relative to the trading session.

    This decides which calendar day is the event day, and getting it wrong
    shifts the whole study by one day.
    """

    BEFORE_OPEN = "before_open"
    AFTER_CLOSE = "after_close"
    INTRADAY = "intraday"


@dataclass(slots=True)
class Word:
    """One ASR word with timing. Pauses are derived from the gaps between these."""

    text: str
    start: float
    end: float
    probability: float | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class Utterance:
    """A contiguous stretch of speech attributed to one speaker."""

    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)
    speaker: str | None = None
    section: Section = Section.UNKNOWN
    is_answer: bool = False
    question_text: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class Transcript:
    """Full ASR output for one call."""

    utterances: list[Utterance]
    language: str | None = None
    duration: float = 0.0
    model: str = ""
    audio_sha256: str = ""

    def by_section(self, section: Section) -> list[Utterance]:
        return [u for u in self.utterances if u.section == section]

    def speaker_utterances(self, speaker: str, section: Section | None = None) -> list[Utterance]:
        out = [u for u in self.utterances if u.speaker == speaker]
        if section is not None:
            out = [u for u in out if u.section == section]
        return out

    @property
    def speakers(self) -> list[str]:
        seen: dict[str, None] = {}
        for u in self.utterances:
            if u.speaker:
                seen.setdefault(u.speaker, None)
        return list(seen)

    def text(self, section: Section | None = None) -> str:
        src = self.utterances if section is None else self.by_section(section)
        return " ".join(u.text.strip() for u in src if u.text.strip())


@dataclass(slots=True)
class AudioClip:
    """Decoded mono audio, ready for both librosa and the ASR engine."""

    samples: np.ndarray
    sample_rate: int
    path: str
    sha256: str

    @property
    def duration(self) -> float:
        return float(len(self.samples)) / float(self.sample_rate) if self.sample_rate else 0.0


@dataclass(slots=True)
class FeatureBlock:
    """A named bag of float features plus provenance.

    `proxy` lists features that approximate a construct they do not measure
    directly, so the report can label them instead of overclaiming.
    """

    kind: Literal["acoustic", "linguistic", "sentiment"]
    values: dict[str, float]
    n_samples: int = 0
    proxy: tuple[str, ...] = ()
    notes: str = ""

    def prefixed(self) -> dict[str, float]:
        return {f"{self.kind}.{k}": v for k, v in self.values.items()}


@dataclass(slots=True)
class CallRecord:
    """One earnings call: what we know before any audio is processed."""

    call_id: str
    ticker: str
    company: str
    call_date: date
    timing: CallTiming
    audio_path: str | None = None
    ceo_name: str | None = None
    fiscal_period: str | None = None
    source_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["call_date"] = self.call_date.isoformat()
        d["timing"] = self.timing.value
        return d


@dataclass(slots=True)
class StressScore:
    """Output of the scorer for one call. Produced with no access to returns."""

    call_id: str
    composite: float
    components: dict[str, float]
    raw_features: dict[str, float]
    baseline: str
    n_qa_utterances: int
    n_prepared_utterances: int
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EventWindowReturn:
    """Realised return for one call over one window, market-model adjusted."""

    call_id: str
    ticker: str
    event_day: date
    window: tuple[int, int]
    raw_return: float
    abnormal_return: float
    beta: float
    alpha: float
    benchmark_return: float
    n_estimation_days: int
