"""The five connectors, plus a registry that builds them from Settings.

    audio      LocalAudioSource            soundfile / PyAV
    asr        FasterWhisperEngine         faster-whisper (CTranslate2)
    acoustic   LibrosaAcousticExtractor    librosa
    text       FinBertTextScorer           transformers + torch
    market     YFinanceMarketData          yfinance

Construction is free: nothing here downloads a model or opens a socket until a
connector is actually used. That keeps `callstress doctor` fast and makes the
whole bundle cheap to build in tests.
"""
from __future__ import annotations

from dataclasses import dataclass

from callstress.config import Settings
from callstress.connectors.acoustic import LibrosaAcousticExtractor
from callstress.connectors.asr import FasterWhisperEngine, OpenAIWhisperEngine
from callstress.connectors.audio import LocalAudioSource
from callstress.connectors.base import (
    AcousticExtractor,
    AsrEngine,
    AudioDecodeError,
    AudioSource,
    Connector,
    ConnectorError,
    DependencyMissing,
    DiskCache,
    HealthStatus,
    MarketData,
    MarketDataError,
    TextScorer,
)
from callstress.connectors.market import YFinanceMarketData
from callstress.connectors.text import FinBertTextScorer

__all__ = [
    "AcousticExtractor",
    "AsrEngine",
    "AudioDecodeError",
    "AudioSource",
    "Connector",
    "ConnectorError",
    "Connectors",
    "DependencyMissing",
    "DiskCache",
    "FasterWhisperEngine",
    "FinBertTextScorer",
    "HealthStatus",
    "LibrosaAcousticExtractor",
    "LocalAudioSource",
    "MarketData",
    "MarketDataError",
    "OpenAIWhisperEngine",
    "TextScorer",
    "YFinanceMarketData",
    "build_connectors",
]

ASR_ENGINES = {
    "faster-whisper": FasterWhisperEngine,
    "openai-whisper": OpenAIWhisperEngine,
}


@dataclass(slots=True)
class Connectors:
    """Every external boundary this project crosses, in one bundle."""

    audio: LocalAudioSource
    asr: FasterWhisperEngine | OpenAIWhisperEngine
    acoustic: LibrosaAcousticExtractor
    text: FinBertTextScorer
    market: YFinanceMarketData

    def all(self) -> list[Connector]:
        return [self.audio, self.asr, self.acoustic, self.text, self.market]

    def health(self) -> list[HealthStatus]:
        out: list[HealthStatus] = []
        for c in self.all():
            try:
                out.append(c.health_check())
            except Exception as exc:  # a probe must never take the process down
                out.append(HealthStatus(c.name, False, f"health check raised: {exc}"))
        return out


def build_connectors(settings: Settings, asr_engine: str = "faster-whisper") -> Connectors:
    """Construct all five connectors from validated settings."""
    if asr_engine not in ASR_ENGINES:
        raise ValueError(
            f"unknown ASR engine {asr_engine!r}; choose from {sorted(ASR_ENGINES)}"
        )

    cache = str(settings.cache_dir)
    audio = LocalAudioSource(target_sample_rate=settings.target_sample_rate)

    if asr_engine == "faster-whisper":
        asr: FasterWhisperEngine | OpenAIWhisperEngine = FasterWhisperEngine(
            model_size=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            beam_size=settings.whisper_beam_size,
            vad_filter=settings.whisper_vad,
            cache_root=cache,
        )
    else:
        asr = OpenAIWhisperEngine(
            model_size=settings.whisper_model,
            device=settings.whisper_device,
            cache_root=cache,
        )

    return Connectors(
        audio=audio,
        asr=asr,
        acoustic=LibrosaAcousticExtractor(
            fmin_hz=settings.fmin_hz,
            fmax_hz=settings.fmax_hz,
            frame_length=settings.frame_length,
            hop_length=settings.hop_length,
            random_seed=settings.random_seed,
        ),
        text=FinBertTextScorer(
            model_id=settings.finbert_model,
            batch_size=settings.finbert_batch_size,
            max_tokens=settings.finbert_max_tokens,
            hf_token=settings.hf_token,
            cache_root=cache,
        ),
        market=YFinanceMarketData(cache_root=cache),
    )
