"""Connector 1/5 - audio ingest.

Decodes a local audio file once into mono float32 at the target sample rate and
hands the same array to both the ASR engine and the acoustic extractor. Decoding
once matters: if Whisper and librosa each decoded the file themselves they could
resample differently, and the word timings would no longer line up with the
frames the voice features were computed from.

Decoding goes through soundfile first (wav/flac/ogg/mp3 via libsndfile) and falls
back to PyAV for the container formats investor-relations webcasts actually use
(m4a/aac, mp4, webm). PyAV arrives with faster-whisper, so this needs no ffmpeg
binary on PATH - which matters on Windows, where ffmpeg is rarely installed.

Per-call peak normalisation is deliberate. Absolute loudness is a property of the
webcast encoder, not the speaker, so it carries no stress signal; normalising per
call removes that nuisance while leaving the within-call dynamics that do matter
untouched.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from callstress.connectors.base import (
    AudioDecodeError,
    Connector,
    DependencyMissing,
    HealthStatus,
    sha256_file,
)
from callstress.models import AudioClip

log = logging.getLogger(__name__)

# Formats libsndfile handles directly. Anything else goes through PyAV.
_SOUNDFILE_SUFFIXES = {".wav", ".flac", ".ogg", ".opus", ".mp3", ".aiff", ".au"}


class LocalAudioSource(Connector):
    """Loads audio from the local filesystem. Implements the AudioSource protocol."""

    name = "audio:local"

    def __init__(self, target_sample_rate: int = 16_000, normalize: bool = True) -> None:
        self.target_sample_rate = target_sample_rate
        self.normalize = normalize

    # -- health ------------------------------------------------------------ #
    def health_check(self) -> HealthStatus:
        try:
            import soundfile as sf
        except ImportError:
            return self._missing("soundfile", "pip install soundfile")
        backends = []
        try:
            import av  # noqa: F401

            backends.append("pyav")
        except ImportError:
            pass
        detail = f"libsndfile {sf.__libsndfile_version__}"
        if backends:
            detail += f" + {', '.join(backends)}"
        else:
            detail += " (no PyAV: m4a/mp4/webm will fail)"
        return HealthStatus(self.name, True, detail, version=sf.__version__)

    # -- load -------------------------------------------------------------- #
    def load(self, ref: str) -> AudioClip:
        path = Path(ref)
        if not path.exists():
            raise AudioDecodeError(f"audio file not found: {path}")
        if path.stat().st_size == 0:
            raise AudioDecodeError(f"audio file is empty: {path}")

        suffix = path.suffix.lower()
        if suffix in _SOUNDFILE_SUFFIXES:
            samples, sr = self._decode_soundfile(path)
        else:
            samples, sr = self._decode_pyav(path)

        if samples.size == 0:
            raise AudioDecodeError(f"decoded zero samples from {path}")

        samples = self._to_mono(samples)
        samples, sr = self._resample(samples, sr)
        if self.normalize:
            samples = self._peak_normalize(samples)

        clip = AudioClip(
            samples=samples.astype(np.float32, copy=False),
            sample_rate=sr,
            path=str(path),
            sha256=sha256_file(path),
        )
        log.info("loaded %s: %.1fs @ %d Hz", path.name, clip.duration, sr)
        return clip

    # -- decoders ---------------------------------------------------------- #
    def _decode_soundfile(self, path: Path) -> tuple[np.ndarray, int]:
        try:
            import soundfile as sf
        except ImportError as exc:
            raise DependencyMissing("soundfile", self.name) from exc
        try:
            samples, sr = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception as exc:  # libsndfile raises several distinct types
            log.warning("soundfile failed on %s (%s), trying PyAV", path.name, exc)
            return self._decode_pyav(path)
        return np.asarray(samples), int(sr)

    def _decode_pyav(self, path: Path) -> tuple[np.ndarray, int]:
        try:
            import av
        except ImportError as exc:
            raise DependencyMissing(
                "av", self.name, f"needed to decode {path.suffix} files"
            ) from exc
        try:
            with av.open(str(path)) as container:
                streams = [s for s in container.streams if s.type == "audio"]
                if not streams:
                    raise AudioDecodeError(f"no audio stream in {path}")
                stream = streams[0]
                sr = int(stream.rate or self.target_sample_rate)
                chunks: list[np.ndarray] = []
                for frame in container.decode(stream):
                    arr = frame.to_ndarray()
                    # PyAV gives (channels, n) for planar, (1, n*channels) packed
                    chunks.append(arr if arr.ndim == 2 else arr.reshape(1, -1))
                if not chunks:
                    raise AudioDecodeError(f"PyAV decoded no frames from {path}")
                data = np.concatenate(chunks, axis=1)
        except AudioDecodeError:
            raise
        except Exception as exc:
            raise AudioDecodeError(f"PyAV could not decode {path}: {exc}") from exc
        return self._to_float32(data.T), sr

    # -- conditioning ------------------------------------------------------ #
    @staticmethod
    def _to_float32(samples: np.ndarray) -> np.ndarray:
        """Scale integer PCM to [-1, 1]; leave float input alone."""
        if np.issubdtype(samples.dtype, np.integer):
            info = np.iinfo(samples.dtype)
            return samples.astype(np.float32) / float(max(abs(info.min), info.max))
        return samples.astype(np.float32, copy=False)

    @staticmethod
    def _to_mono(samples: np.ndarray) -> np.ndarray:
        if samples.ndim == 1:
            return samples
        # Average channels rather than picking one: a conference bridge often
        # puts different participants at different levels per channel.
        axis = 1 if samples.shape[0] > samples.shape[1] else 0
        return samples.mean(axis=axis, dtype=np.float32)

    def _resample(self, samples: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        if sr == self.target_sample_rate:
            return samples, sr
        try:
            import librosa
        except ImportError as exc:
            raise DependencyMissing(
                "librosa", self.name, f"needed to resample {sr} Hz -> {self.target_sample_rate} Hz"
            ) from exc
        out = librosa.resample(
            samples, orig_sr=sr, target_sr=self.target_sample_rate, res_type="soxr_hq"
        )
        return np.asarray(out, dtype=np.float32), self.target_sample_rate

    @staticmethod
    def _peak_normalize(samples: np.ndarray, headroom: float = 0.99) -> np.ndarray:
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak <= 1e-9:
            raise AudioDecodeError("audio is silent (peak amplitude is zero)")
        return (samples * (headroom / peak)).astype(np.float32)
