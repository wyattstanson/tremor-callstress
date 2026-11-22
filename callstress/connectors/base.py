"""Connector contracts shared by every external dependency.

There are five connectors, one per boundary this project crosses:

    AudioSource        bytes on disk or a URL  ->  decoded mono AudioClip
    AsrEngine          AudioClip               ->  Transcript (words + timings)
    AcousticExtractor  AudioClip + spans       ->  FeatureBlock (voice features)
    TextScorer         utterance text          ->  FeatureBlock (FinBERT tone)
    MarketData         ticker + dates          ->  price series

Each one is a Protocol so an implementation can be swapped (faster-whisper for
openai-whisper, yfinance for a vendor feed) without the pipeline noticing, and
so tests can inject fakes instead of downloading a 500 MB model.

Every connector exposes health_check() and is expected to be lazy: constructing
one must never download a model or hit the network. That happens on first real
use, which keeps `callstress doctor` fast and import side-effect free.
"""
from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from callstress.models import AudioClip, FeatureBlock, Transcript, Utterance

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
class ConnectorError(RuntimeError):
    """Base class for every connector failure."""


class DependencyMissing(ConnectorError):
    """An optional third-party package is not installed."""

    def __init__(self, package: str, connector: str, hint: str = "") -> None:
        msg = f"{connector} needs {package!r}, which is not installed. pip install {package}"
        if hint:
            msg = f"{msg}  ({hint})"
        super().__init__(msg)
        self.package = package


class AudioDecodeError(ConnectorError):
    """Audio could not be decoded."""


class MarketDataError(ConnectorError):
    """Price data was missing, short, or unusable."""


# --------------------------------------------------------------------------- #
# health
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class HealthStatus:
    """Result of probing one connector. Printed by `callstress doctor`."""

    name: str
    ok: bool
    detail: str
    version: str | None = None

    def line(self) -> str:
        mark = "OK  " if self.ok else "FAIL"
        ver = f" v{self.version}" if self.version else ""
        return f"[{mark}] {self.name}{ver}: {self.detail}"


class Connector(ABC):
    """Common base: a name and a cheap, side-effect-light health probe."""

    name: str = "connector"

    @abstractmethod
    def health_check(self) -> HealthStatus:
        """Report whether this connector could run, without doing real work."""

    def _missing(self, package: str, hint: str = "") -> HealthStatus:
        return HealthStatus(self.name, False, f"missing dependency {package!r}. {hint}".strip())


# --------------------------------------------------------------------------- #
# protocols
# --------------------------------------------------------------------------- #
@runtime_checkable
class AudioSource(Protocol):
    """Turns a path or URL into decoded, mono, resampled audio."""

    def load(self, ref: str) -> AudioClip: ...


@runtime_checkable
class AsrEngine(Protocol):
    """Speech to text with word-level timings."""

    def transcribe(self, clip: AudioClip) -> Transcript: ...


@runtime_checkable
class AcousticExtractor(Protocol):
    """Voice-quality features over a set of time spans within a clip.

    `reference_hz` is the shared pitch zero-point: None on the baseline
    section, then the baseline's median when extracting the comparison section.
    """

    def extract(
        self,
        clip: AudioClip,
        spans: list[tuple[float, float]],
        reference_hz: float | None = None,
    ) -> FeatureBlock: ...


@runtime_checkable
class TextScorer(Protocol):
    """Sentence-level financial tone over a set of utterances."""

    def score(self, utterances: list[Utterance]) -> FeatureBlock: ...


@runtime_checkable
class MarketData(Protocol):
    """Daily OHLCV for one symbol over a date range."""

    def daily_closes(self, symbol: str, start: str, end: str) -> "Any": ...


# --------------------------------------------------------------------------- #
# caching
# --------------------------------------------------------------------------- #
def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Content hash of a file, used as the cache key for audio-derived work."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DiskCache:
    """Tiny JSON/NPZ cache.

    Transcribing a 50-minute call with Whisper on a CPU takes minutes, so every
    expensive connector result is cached by content hash plus the parameters
    that produced it. Change the model or a parameter and the key changes, so
    stale results can never be silently reused.
    """

    def __init__(self, root: str | Path, namespace: str) -> None:
        self.dir = Path(root) / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def _key(self, parts: dict[str, Any]) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def path(self, parts: dict[str, Any], suffix: str) -> Path:
        return self.dir / f"{self._key(parts)}{suffix}"

    def get_json(self, parts: dict[str, Any]) -> Any | None:
        p = self.path(parts, ".json")
        if not p.exists():
            return None
        try:
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            log.warning("discarding unreadable cache entry %s", p)
            p.unlink(missing_ok=True)
            return None

    def put_json(self, parts: dict[str, Any], payload: Any) -> None:
        p = self.path(parts, ".json")
        tmp = p.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, default=str)
        tmp.replace(p)  # atomic, so an interrupted run leaves no half file

    # Arrays are stored under a fixed internal name; the cache key already
    # carries everything that distinguishes one entry from another.
    _ARRAY_KEY = "a"

    def get_array(self, parts: dict[str, Any]) -> np.ndarray | None:
        p = self.path(parts, ".npz")
        if not p.exists():
            return None
        try:
            with np.load(p) as z:
                return z[self._ARRAY_KEY]
        except (OSError, KeyError, ValueError):
            log.warning("discarding unreadable cache entry %s", p)
            p.unlink(missing_ok=True)
            return None

    def put_array(self, parts: dict[str, Any], arr: np.ndarray) -> None:
        p = self.path(parts, ".npz")
        tmp = p.with_suffix(".npz.tmp")
        # Write through an open handle: given a *path* that does not already end
        # in .npz, numpy silently appends the extension, so the file would land
        # at "<name>.npz.tmp.npz" and the rename below would find nothing.
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, a=arr)
        tmp.replace(p)  # atomic, so an interrupted run leaves no half file
