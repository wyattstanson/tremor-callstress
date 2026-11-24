"""Live microphone capture: session buffers, PCM decoding, acoustic readout.

WHY HTTP CHUNKS AND NOT A WEBSOCKET. Next proxies /api/* to this service, so
a POST is same-origin in both `next dev` and `next start` whatever ports the
launcher picked. Rewrites do not proxy websockets in a production build, so a
socket would need the client to know the API's port, which it cannot without
baking it in at build time. Whisper is the latency floor here anyway; the
transport is not.

WHY RAW PCM AND NOT WEBM. MediaRecorder produces Opus in a WebM container,
which needs a demuxer and a decoder on this side. The browser already has the
samples, so it sends them: 16 kHz mono signed 16-bit little-endian, the exact
format the ASR connector wants. No ffmpeg, no PyAV, no container parsing, and
nothing that can silently decode to the wrong sample rate.

WHAT THIS DELIBERATELY DOES NOT DO. It does not produce a stress score. The
score is a within-call difference -- a speaker's Q&A measured against their
own prepared remarks -- so it does not exist until a call has both sections
and the speaker has been attributed. What a live chunk can honestly report is
the raw channel readings, and that is what it returns. Anything calling a
number here a stress score would be inventing one.
"""
from __future__ import annotations

import logging
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

#: The ASR connector asserts 16 kHz, and resampling in the browser is free
#: because the Web Audio graph has to run anyway.
SAMPLE_RATE = 16_000

#: Chunk length the client is told to use. Long enough that Whisper has a
#: phrase to work with, short enough that the transcript feels live.
CHUNK_SECONDS = 3.0

# Chunks do not overlap. A word spoken across a boundary is clipped in both
# halves — the observed failure is "fourth quarter earning." followed by
# "conference call." Overlapping would fix the clip and introduce a worse
# problem: the same words arriving twice, needing a dedup pass that is wrong
# whenever a speaker genuinely repeats themselves. A visible seam is the
# cheaper error, and the whole buffer is still intact server-side for
# anything that needs the unbroken audio.

#: A hard ceiling per session. 16 kHz mono float32 is 64 KB/s, so an hour is
#: about 230 MB resident -- past this the session stops accepting audio
#: instead of growing until the process dies.
MAX_SESSION_SECONDS = 60 * 60

#: Sessions are dropped this long after their last chunk. A browser tab that
#: closes mid-recording never sends a stop, and without this its buffer stays
#: resident forever.
IDLE_EXPIRY_SECONDS = 15 * 60


class LiveSessionError(RuntimeError):
    """No such session, or the session can no longer accept audio."""


def pcm16_to_float32(raw: bytes) -> np.ndarray:
    """Signed 16-bit little-endian PCM to float32 in [-1, 1).

    A trailing odd byte is dropped rather than raising: chunk boundaries are
    the browser's business, and losing the half-sample at the seam is
    inaudible where failing the whole chunk is not.

    The divisor is 32768 (not 32767) because that is the magnitude of the most
    negative sample; dividing by 32767 would let a full-scale negative peak
    land outside [-1, 1] and clip on the way into the model.
    """
    if len(raw) % 2:
        raw = raw[:-1]
    if not raw:
        return np.zeros(0, dtype=np.float32)
    return (np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0)


def rms_dbfs(samples: np.ndarray) -> float:
    """Level in dBFS. Silence is reported as -120, not -inf, so it serialises."""
    if samples.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms <= 1e-6:
        return -120.0
    return round(20.0 * float(np.log10(rms)), 1)


def voiced_fraction(samples: np.ndarray, sample_rate: int = SAMPLE_RATE,
                    frame_ms: int = 25, floor_db: float = -45.0) -> float:
    """Share of frames above an energy floor.

    An energy gate, not a voicing detector: it counts loud frames, so a cough
    or a door counts as voiced. It is here to say "someone is talking" and to
    normalise the pause measure, not to classify phonation.
    """
    frame = max(1, int(sample_rate * frame_ms / 1000))
    if samples.size < frame:
        return 0.0
    n = samples.size // frame
    frames = samples[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(np.square(frames.astype(np.float64)), axis=1))
    with np.errstate(divide="ignore"):
        db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    return round(float(np.mean(db > floor_db)), 3)


def pitch_hz(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict[str, Any]:
    """Median and spread of f0 over the chunk, via librosa's YIN.

    The study uses pyin, whose HMM voicing decision is better and far slower.
    A live readout that lags the speaker by seconds is worse than one with a
    rougher f0, and the two are never mixed: nothing computed here is written
    to a feature frame. The method is named in the response so the UI can say
    which one produced the number.
    """
    empty: dict[str, Any] = {"median": None, "iqr": None, "method": None}
    if samples.size < sample_rate // 2:  # under half a second is not a pitch
        return empty
    try:
        import librosa
    except ImportError:
        return empty
    try:
        f0 = librosa.yin(
            samples.astype(np.float32),
            fmin=float(librosa.note_to_hz("C2")),   # ~65 Hz, below any speaker
            fmax=float(librosa.note_to_hz("C6")),   # ~1047 Hz, above any speaker
            sr=sample_rate,
        )
    except Exception:  # pragma: no cover - librosa raises various shapes
        log.exception("live f0 failed")
        return empty
    f0 = f0[np.isfinite(f0)]
    # YIN always returns a number, including for silence, where it returns
    # fmax. Drop the rail before taking a median or the quiet parts drag it up.
    f0 = f0[(f0 > 70.0) & (f0 < 1000.0)]
    if f0.size == 0:
        return empty
    q1, q3 = np.percentile(f0, [25, 75])
    return {
        "median": round(float(np.median(f0)), 1),
        "iqr": round(float(q3 - q1), 1),
        "method": "librosa.yin",
    }


def acoustic_snapshot(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict[str, Any]:
    """Everything the live panel shows for one chunk. All measured, none scored."""
    pitch = pitch_hz(samples, sample_rate)
    voiced = voiced_fraction(samples, sample_rate)
    return {
        "seconds": round(samples.size / float(sample_rate), 2),
        "level_dbfs": rms_dbfs(samples),
        "peak_dbfs": (
            round(20.0 * float(np.log10(max(float(np.max(np.abs(samples))), 1e-6))), 1)
            if samples.size
            else -120.0
        ),
        "f0_median_hz": pitch["median"],
        "f0_iqr_hz": pitch["iqr"],
        "f0_method": pitch["method"],
        "voiced_fraction": voiced,
        "silent_fraction": round(1.0 - voiced, 3),
    }


@dataclass
class LiveSession:
    """One recording in progress. Owned by the store, never shared unlocked."""

    session_id: str
    started_at: float
    sample_rate: int = SAMPLE_RATE
    blocks: list[np.ndarray] = field(default_factory=list)
    last_seen: float = field(default_factory=time.monotonic)
    closed: bool = False

    @property
    def samples(self) -> np.ndarray:
        if not self.blocks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self.blocks)

    @property
    def seconds(self) -> float:
        return sum(b.size for b in self.blocks) / float(self.sample_rate)

    def tail(self, seconds: float) -> np.ndarray:
        """The last `seconds` of audio, for a rolling re-read of the boundary."""
        want = int(seconds * self.sample_rate)
        return self.samples[-want:] if want else np.zeros(0, dtype=np.float32)


class SessionStore:
    """In-memory, process-local, single-user.

    No persistence on purpose: live audio is the one thing in this platform
    that is not reproducible from the repository, and writing it to disk would
    make a recording of whoever is at the microphone a durable artefact of a
    research tool. It lives in RAM until the tab stops talking to it.
    """

    def __init__(
        self,
        max_seconds: float = MAX_SESSION_SECONDS,
        idle_expiry: float = IDLE_EXPIRY_SECONDS,
    ) -> None:
        self._sessions: dict[str, LiveSession] = {}
        self._lock = threading.Lock()
        self.max_seconds = max_seconds
        self.idle_expiry = idle_expiry

    def start(self) -> LiveSession:
        self.sweep()
        # token_urlsafe, not a counter: the id is in a URL path, and a
        # guessable one would let any page on this machine post audio into
        # someone else's buffer.
        session = LiveSession(session_id=secrets.token_urlsafe(16), started_at=time.time())
        with self._lock:
            self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> LiveSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise LiveSessionError(f"no live session {session_id!r}; it may have expired")
        return session

    def append(self, session_id: str, pcm: bytes) -> LiveSession:
        session = self.get(session_id)
        if session.closed:
            raise LiveSessionError(f"live session {session_id!r} is already stopped")
        if session.seconds >= self.max_seconds:
            raise LiveSessionError(
                f"live session {session_id!r} hit the {self.max_seconds:.0f}s ceiling"
            )
        session.blocks.append(pcm16_to_float32(pcm))
        session.last_seen = time.monotonic()
        return session

    def close(self, session_id: str) -> LiveSession:
        session = self.get(session_id)
        session.closed = True
        session.last_seen = time.monotonic()
        return session

    def drop(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def sweep(self, now: float | None = None) -> int:
        """Drop idle sessions. Returns how many went."""
        cutoff = (now if now is not None else time.monotonic()) - self.idle_expiry
        with self._lock:
            stale = [k for k, s in self._sessions.items() if s.last_seen < cutoff]
            for key in stale:
                del self._sessions[key]
        if stale:
            log.info("swept %d idle live session(s)", len(stale))
        return len(stale)

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)
