"""Connector 2/5 - speech recognition (Whisper).

Two interchangeable implementations of the AsrEngine protocol:

    FasterWhisperEngine  - default. CTranslate2 runtime, int8 on CPU, roughly
                           4x faster and far lighter on memory than the
                           reference implementation, and it needs no ffmpeg
                           binary because we hand it a decoded array.
    OpenAIWhisperEngine  - the reference openai-whisper package, for parity
                           checks. Same weights, slower. Not installed by
                           default; `pip install openai-whisper` to use it.

Word timestamps are requested in both cases and are not optional: the pause
structure, speech rate and answer-latency features are all derived from the gaps
between words, so a transcript without timings is useless to this project.

Transcripts are cached by (audio hash, model, parameters). A 50-minute call takes
minutes to transcribe on a CPU, and nothing downstream should ever pay that cost
twice.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np

from callstress.connectors.base import (
    Connector,
    ConnectorError,
    DependencyMissing,
    DiskCache,
    HealthStatus,
)
from callstress.models import AudioClip, Section, Transcript, Utterance, Word

log = logging.getLogger(__name__)

# Whisper's encoder is trained at 16 kHz. Feeding it anything else silently
# degrades both the text and the timings.
WHISPER_SAMPLE_RATE = 16_000


def _require_16k(clip: AudioClip, engine: str) -> None:
    if clip.sample_rate != WHISPER_SAMPLE_RATE:
        raise ConnectorError(
            f"{engine} requires {WHISPER_SAMPLE_RATE} Hz audio, got {clip.sample_rate} Hz. "
            "Set TARGET_SAMPLE_RATE=16000 so the audio connector resamples for you."
        )


def _transcript_to_json(t: Transcript) -> dict[str, Any]:
    return {
        "language": t.language,
        "duration": t.duration,
        "model": t.model,
        "audio_sha256": t.audio_sha256,
        "utterances": [
            {
                "start": u.start,
                "end": u.end,
                "text": u.text,
                "words": [
                    {"text": w.text, "start": w.start, "end": w.end, "probability": w.probability}
                    for w in u.words
                ],
            }
            for u in t.utterances
        ],
    }


def _transcript_from_json(d: dict[str, Any]) -> Transcript:
    utterances = [
        Utterance(
            start=u["start"],
            end=u["end"],
            text=u["text"],
            words=[
                Word(
                    text=w["text"],
                    start=w["start"],
                    end=w["end"],
                    probability=w.get("probability"),
                )
                for w in u.get("words", [])
            ],
            section=Section.UNKNOWN,
        )
        for u in d.get("utterances", [])
    ]
    return Transcript(
        utterances=utterances,
        language=d.get("language"),
        duration=d.get("duration", 0.0),
        model=d.get("model", ""),
        audio_sha256=d.get("audio_sha256", ""),
    )


class FasterWhisperEngine(Connector):
    """Default ASR engine. Implements the AsrEngine protocol."""

    name = "asr:faster-whisper"

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        beam_size: int = 5,
        vad_filter: bool = True,
        cache_root: str = ".cache/callstress",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.cache = DiskCache(cache_root, "transcripts")
        self._model: Any | None = None  # loaded lazily

    # -- health ------------------------------------------------------------ #
    def health_check(self) -> HealthStatus:
        try:
            import faster_whisper
        except ImportError:
            return self._missing("faster-whisper", "pip install faster-whisper")
        return HealthStatus(
            self.name,
            True,
            f"model={self.model_size} device={self.device} compute={self.compute_type} "
            "(weights download on first use)",
            version=getattr(faster_whisper, "__version__", None),
        )

    # -- model ------------------------------------------------------------- #
    @property
    def model(self) -> Any:
        """Load the model on first use so constructing the engine stays free."""
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise DependencyMissing("faster-whisper", self.name) from exc
            log.info(
                "loading Whisper %s (%s/%s) - first run downloads weights",
                self.model_size,
                self.device,
                self.compute_type,
            )
            self._model = WhisperModel(
                self.model_size, device=self.device, compute_type=self.compute_type
            )
        return self._model

    # -- transcribe -------------------------------------------------------- #
    def _cache_parts(self, clip: AudioClip) -> dict[str, Any]:
        return {
            "engine": "faster-whisper",
            "audio": clip.sha256,
            "model": self.model_size,
            "compute": self.compute_type,
            "beam": self.beam_size,
            "vad": self.vad_filter,
        }

    def transcribe(self, clip: AudioClip) -> Transcript:
        _require_16k(clip, self.name)

        parts = self._cache_parts(clip)
        if (cached := self.cache.get_json(parts)) is not None:
            log.info("transcript cache hit for %s", clip.path)
            return _transcript_from_json(cached)

        samples = np.ascontiguousarray(clip.samples, dtype=np.float32)
        segments, info = self.model.transcribe(
            samples,
            beam_size=self.beam_size,
            word_timestamps=True,
            vad_filter=self.vad_filter,
            condition_on_previous_text=False,  # stops hallucination loops on long calls
        )

        utterances: list[Utterance] = []
        # `segments` is a generator; consuming it is what actually does the work.
        for seg in segments:
            words = [
                Word(
                    text=w.word,
                    start=float(w.start),
                    end=float(w.end),
                    probability=float(w.probability) if w.probability is not None else None,
                )
                for w in (seg.words or [])
            ]
            utterances.append(
                Utterance(
                    start=float(seg.start),
                    end=float(seg.end),
                    text=seg.text.strip(),
                    words=words,
                    section=Section.UNKNOWN,
                )
            )

        transcript = Transcript(
            utterances=utterances,
            language=getattr(info, "language", None),
            duration=float(getattr(info, "duration", clip.duration)),
            model=f"faster-whisper/{self.model_size}",
            audio_sha256=clip.sha256,
        )
        if not transcript.utterances:
            raise ConnectorError(
                f"Whisper produced no segments for {clip.path}. If the file is mostly "
                "silence or music, check the decode; if VAD is too aggressive, set WHISPER_VAD=0."
            )
        n_words = sum(len(u.words) for u in transcript.utterances)
        if n_words == 0:
            raise ConnectorError(
                "Whisper returned segments but no word timings; the pause and rate "
                "features cannot be computed. Check that word_timestamps is supported "
                "by the installed faster-whisper version."
            )
        log.info("transcribed %s: %d segments, %d words", clip.path, len(utterances), n_words)
        self.cache.put_json(parts, _transcript_to_json(transcript))
        return transcript


class OpenAIWhisperEngine(Connector):
    """Reference openai-whisper implementation, for parity checks.

    Same protocol as FasterWhisperEngine so the pipeline cannot tell them apart.
    We pass a decoded array rather than a path, which is why this does not need
    an ffmpeg binary either.
    """

    name = "asr:openai-whisper"

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        cache_root: str = ".cache/callstress",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.cache = DiskCache(cache_root, "transcripts")
        self._model: Any | None = None

    def health_check(self) -> HealthStatus:
        try:
            import whisper  # type: ignore[import-not-found]
        except ImportError:
            return HealthStatus(
                self.name,
                False,
                "not installed (optional). pip install openai-whisper",
            )
        return HealthStatus(
            self.name, True, f"model={self.model_size}", version=getattr(whisper, "__version__", None)
        )

    @property
    def model(self) -> Any:
        if self._model is None:
            try:
                import whisper  # type: ignore[import-not-found]
            except ImportError as exc:
                raise DependencyMissing("openai-whisper", self.name) from exc
            self._model = whisper.load_model(self.model_size, device=self.device)
        return self._model

    def transcribe(self, clip: AudioClip) -> Transcript:
        _require_16k(clip, self.name)
        parts = {"engine": "openai-whisper", "audio": clip.sha256, "model": self.model_size}
        if (cached := self.cache.get_json(parts)) is not None:
            return _transcript_from_json(cached)

        result = self.model.transcribe(
            np.ascontiguousarray(clip.samples, dtype=np.float32),
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        utterances: list[Utterance] = []
        for seg in result.get("segments", []):
            words = [
                Word(
                    text=w.get("word", ""),
                    start=float(w["start"]),
                    end=float(w["end"]),
                    probability=w.get("probability"),
                )
                for w in seg.get("words", [])
                if "start" in w and "end" in w
            ]
            utterances.append(
                Utterance(
                    start=float(seg["start"]),
                    end=float(seg["end"]),
                    text=str(seg.get("text", "")).strip(),
                    words=words,
                    section=Section.UNKNOWN,
                )
            )
        transcript = Transcript(
            utterances=utterances,
            language=result.get("language"),
            duration=clip.duration,
            model=f"openai-whisper/{self.model_size}",
            audio_sha256=clip.sha256,
        )
        self.cache.put_json(parts, _transcript_to_json(transcript))
        return transcript
