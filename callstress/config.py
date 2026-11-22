"""Configuration, validated once at startup so failures are loud and early.

No credentials are required to run this project: yfinance needs no key and the
FinBERT weights are public on the Hugging Face hub. HF_TOKEN is optional and
only used if you point MODEL_FINBERT at a gated repo. Secrets, if you ever add
any, belong in .env.local (git-ignored), never in the committed .env.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

def _load_env_file(path: str | os.PathLike[str], *, override: bool) -> bool:
    """Load one dotenv file if python-dotenv is installed and the file exists.

    Kept optional on purpose: already-exported environment variables are the
    source of truth, so a missing python-dotenv degrades rather than crashes.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - optional at runtime
        return False
    return load_dotenv(path, override=override)


class ConfigError(RuntimeError):
    """Raised at startup when configuration cannot produce a working run."""


_VALID_WHISPER = {"tiny", "base", "small", "medium", "large-v2", "large-v3", "turbo"}
_VALID_COMPUTE = {"int8", "int8_float16", "float16", "float32"}


def _as_int(name: str, raw: str, lo: int, hi: int) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if not lo <= val <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}, got {val}")
    return val


def _as_float(name: str, raw: str, lo: float, hi: float) -> float:
    try:
        val = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc
    if not lo <= val <= hi:
        raise ConfigError(f"{name} must be between {lo} and {hi}, got {val}")
    return val


@dataclass(slots=True)
class Settings:
    """Every tunable in one place. Build it with Settings.load()."""

    # --- paths ---
    data_dir: Path = Path("data")
    audio_dir: Path = Path("data/audio")
    cache_dir: Path = Path(".cache/callstress")
    out_dir: Path = Path("out")

    # --- ASR (faster-whisper) ---
    whisper_model: str = "small"
    whisper_compute_type: str = "int8"
    whisper_device: str = "cpu"
    whisper_beam_size: int = 5
    whisper_vad: bool = True

    # --- acoustics (librosa) ---
    target_sample_rate: int = 16_000
    fmin_hz: float = 60.0
    fmax_hz: float = 400.0
    frame_length: int = 2048
    hop_length: int = 512
    pause_threshold_s: float = 0.25

    # --- text sentiment (FinBERT) ---
    finbert_model: str = "ProsusAI/finbert"
    finbert_batch_size: int = 16
    finbert_max_tokens: int = 512
    hf_token: str | None = None

    # --- market (yfinance) ---
    benchmark: str = "SPY"
    estimation_window: tuple[int, int] = (-150, -30)
    min_estimation_days: int = 60
    event_windows: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (0, 5))
    placebo_window: tuple[int, int] = (-5, -1)

    # --- honesty guardrails ---
    min_calls_for_inference: int = 30
    random_seed: int = 7

    warnings: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, env_file: str | os.PathLike[str] | None = None) -> "Settings":
        # .env holds non-secret defaults and is committed; .env.local overrides
        # it with anything machine-specific or secret and is git-ignored.
        _load_env_file(".env", override=False)
        _load_env_file(".env.local", override=True)
        if env_file:
            _load_env_file(env_file, override=True)

        g = os.getenv
        s = cls(
            data_dir=Path(g("DATA_DIR", "data")),
            audio_dir=Path(g("AUDIO_DIR", "data/audio")),
            cache_dir=Path(g("CACHE_DIR", ".cache/callstress")),
            out_dir=Path(g("OUT_DIR", "out")),
            whisper_model=g("WHISPER_MODEL", "small"),
            whisper_compute_type=g("WHISPER_COMPUTE_TYPE", "int8"),
            whisper_device=g("WHISPER_DEVICE", "cpu"),
            whisper_beam_size=_as_int("WHISPER_BEAM_SIZE", g("WHISPER_BEAM_SIZE", "5"), 1, 10),
            whisper_vad=g("WHISPER_VAD", "1").lower() not in {"0", "false", "no"},
            target_sample_rate=_as_int(
                "TARGET_SAMPLE_RATE", g("TARGET_SAMPLE_RATE", "16000"), 8000, 48000
            ),
            fmin_hz=_as_float("FMIN_HZ", g("FMIN_HZ", "60"), 20, 300),
            fmax_hz=_as_float("FMAX_HZ", g("FMAX_HZ", "400"), 150, 1000),
            pause_threshold_s=_as_float(
                "PAUSE_THRESHOLD_S", g("PAUSE_THRESHOLD_S", "0.25"), 0.05, 2.0
            ),
            finbert_model=g("MODEL_FINBERT", "ProsusAI/finbert"),
            finbert_batch_size=_as_int("FINBERT_BATCH_SIZE", g("FINBERT_BATCH_SIZE", "16"), 1, 128),
            hf_token=g("HF_TOKEN") or None,
            benchmark=g("BENCHMARK", "SPY"),
            min_estimation_days=_as_int(
                "MIN_ESTIMATION_DAYS", g("MIN_ESTIMATION_DAYS", "60"), 20, 250
            ),
            min_calls_for_inference=_as_int(
                "MIN_CALLS_FOR_INFERENCE", g("MIN_CALLS_FOR_INFERENCE", "30"), 5, 10_000
            ),
            random_seed=_as_int("RANDOM_SEED", g("RANDOM_SEED", "7"), 0, 2**31 - 1),
        )
        s.validate()
        return s

    def validate(self) -> "Settings":
        if self.whisper_model not in _VALID_WHISPER:
            raise ConfigError(
                f"WHISPER_MODEL={self.whisper_model!r} is not one of {sorted(_VALID_WHISPER)}"
            )
        if self.whisper_compute_type not in _VALID_COMPUTE:
            raise ConfigError(
                f"WHISPER_COMPUTE_TYPE={self.whisper_compute_type!r} is not one of "
                f"{sorted(_VALID_COMPUTE)}"
            )
        if self.fmax_hz <= self.fmin_hz:
            raise ConfigError(f"FMAX_HZ ({self.fmax_hz}) must exceed FMIN_HZ ({self.fmin_hz})")
        if self.fmax_hz > self.target_sample_rate / 2:
            raise ConfigError(
                f"FMAX_HZ ({self.fmax_hz}) exceeds Nyquist for TARGET_SAMPLE_RATE "
                f"({self.target_sample_rate / 2})"
            )
        a, b = self.estimation_window
        if not (a < b < 0):
            raise ConfigError(
                f"estimation_window must be strictly before the event, got {(a, b)}"
            )
        if b - a + 1 < self.min_estimation_days:
            self.warnings.append(
                f"estimation window {(a, b)} spans {b - a + 1} trading days, fewer than "
                f"MIN_ESTIMATION_DAYS={self.min_estimation_days}; betas will be noisy"
            )
        if self.whisper_device == "cpu" and self.whisper_compute_type in {
            "float16",
            "int8_float16",
        }:
            self.warnings.append(
                f"WHISPER_COMPUTE_TYPE={self.whisper_compute_type} is a GPU type; CTranslate2 "
                "will fall back on CPU. Use int8 or float32."
            )
        for d in (self.cache_dir, self.out_dir):
            d.mkdir(parents=True, exist_ok=True)
        return self
