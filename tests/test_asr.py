"""ASR connector: the 16 kHz contract, word timings, caching, and both engines.

Nothing here loads real Whisper weights. The engines expose `_model` and load it
lazily through a property, so a fake model injected there exercises every line of
the transcribe path in milliseconds instead of minutes. What is NOT faked is the
cache, the JSON round-trip and the guard clauses, which is where the bugs live.

The invariant these tests exist to protect: a transcript without word timings is
useless to this project, because the pause, speech-rate and answer-latency
features are all derived from gaps between words. An engine that silently
returned timing-free segments would produce an empty timing channel rather than
an error, and the study would quietly lose a third of its features.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from callstress.connectors.asr import (
    WHISPER_SAMPLE_RATE,
    FasterWhisperEngine,
    OpenAIWhisperEngine,
    _require_16k,
    _transcript_from_json,
    _transcript_to_json,
)
from callstress.connectors.base import AsrEngine, ConnectorError
from callstress.models import AudioClip, Section, Transcript, Utterance, Word


# --------------------------------------------------------------------------- #
# fakes mirroring the two vendor APIs
# --------------------------------------------------------------------------- #
class _FakeWord:
    """faster-whisper calls the text field `word`, not `text`."""

    def __init__(self, word: str, start: float, end: float, probability: float | None = 0.9):
        self.word = word
        self.start = start
        self.end = end
        self.probability = probability


class _FakeSegment:
    def __init__(self, start: float, end: float, text: str, words: list[_FakeWord] | None):
        self.start = start
        self.end = end
        self.text = text
        self.words = words


class _FakeInfo:
    def __init__(self, language: str = "en", duration: float = 2.0):
        self.language = language
        self.duration = duration


class _FakeFasterModel:
    """Stands in for faster_whisper.WhisperModel."""

    def __init__(self, segments: list[_FakeSegment], info: _FakeInfo | None = None):
        self._segments = segments
        self._info = info or _FakeInfo()
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, _samples: np.ndarray, **kw: Any):
        self.calls.append(kw)
        # The real API returns a generator; consuming it is what does the work.
        return (s for s in self._segments), self._info


def _clip(sample_rate: int = WHISPER_SAMPLE_RATE, seconds: float = 2.0, sha: str = "abc") -> AudioClip:
    n = int(sample_rate * seconds)
    return AudioClip(
        samples=np.zeros(n, dtype=np.float32),
        sample_rate=sample_rate,
        path=f"/tmp/{sha}.wav",
        sha256=sha,
    )


def _two_good_segments() -> list[_FakeSegment]:
    return [
        _FakeSegment(0.0, 1.0, " Good morning.", [_FakeWord(" Good", 0.0, 0.4), _FakeWord(" morning.", 0.5, 1.0)]),
        _FakeSegment(1.2, 2.0, " Revenue grew.", [_FakeWord(" Revenue", 1.2, 1.6), _FakeWord(" grew.", 1.7, 2.0)]),
    ]


def _engine(tmp_path, **kw) -> FasterWhisperEngine:
    kw.setdefault("cache_root", str(tmp_path / "cache"))
    return FasterWhisperEngine(**kw)


# --------------------------------------------------------------------------- #
# the 16 kHz contract
# --------------------------------------------------------------------------- #
class TestSampleRateGuard:
    def test_rejects_audio_that_is_not_16k(self):
        """Whisper's encoder is trained at 16 kHz; anything else degrades timings."""
        with pytest.raises(ConnectorError) as exc:
            _require_16k(_clip(sample_rate=44_100), "asr:test")
        assert "16000" in str(exc.value)

    def test_the_error_names_the_setting_that_fixes_it(self):
        """A rate error is actionable only if it says which knob to turn."""
        with pytest.raises(ConnectorError) as exc:
            _require_16k(_clip(sample_rate=8_000), "asr:test")
        assert "TARGET_SAMPLE_RATE" in str(exc.value)

    def test_accepts_16k(self):
        _require_16k(_clip(), "asr:test")  # must not raise

    def test_transcribe_refuses_wrong_rate_before_loading_a_model(self, tmp_path):
        """The guard must come first, or a 20-minute model load precedes the error."""
        eng = _engine(tmp_path)
        eng._model = None  # loading would raise DependencyMissing or download weights
        with pytest.raises(ConnectorError):
            eng.transcribe(_clip(sample_rate=22_050))


# --------------------------------------------------------------------------- #
# JSON round-trip (this is what the cache stores)
# --------------------------------------------------------------------------- #
class TestTranscriptSerialisation:
    def _transcript(self) -> Transcript:
        return Transcript(
            utterances=[
                Utterance(
                    start=0.0,
                    end=1.0,
                    text="Good morning.",
                    words=[Word("Good", 0.0, 0.4, 0.81), Word("morning.", 0.5, 1.0, None)],
                    section=Section.PREPARED,
                )
            ],
            language="en",
            duration=1.0,
            model="faster-whisper/base",
            audio_sha256="deadbeef",
        )

    def test_round_trip_preserves_words_and_timings(self):
        back = _transcript_from_json(_transcript_to_json(self._transcript()))
        assert back.language == "en"
        assert back.duration == 1.0
        assert back.model == "faster-whisper/base"
        assert back.audio_sha256 == "deadbeef"
        assert [w.text for w in back.utterances[0].words] == ["Good", "morning."]
        assert back.utterances[0].words[0].start == 0.0
        assert back.utterances[0].words[1].end == 1.0

    def test_round_trip_preserves_a_missing_probability_as_none(self):
        """A dropped None must not become 0.0, which would read as no confidence."""
        back = _transcript_from_json(_transcript_to_json(self._transcript()))
        assert back.utterances[0].words[0].probability == pytest.approx(0.81)
        assert back.utterances[0].words[1].probability is None

    def test_round_trip_resets_section_to_unknown(self):
        """Sections are assigned downstream by diarize, so a cached transcript
        must not carry a stale split back in. Deserialising to PREPARED would
        let an old section boundary survive a change to the split logic."""
        back = _transcript_from_json(_transcript_to_json(self._transcript()))
        assert back.utterances[0].section is Section.UNKNOWN

    def test_tolerates_a_payload_with_no_words(self):
        """Cache entries written by an older version must not crash the loader."""
        back = _transcript_from_json({"utterances": [{"start": 0.0, "end": 1.0, "text": "hi"}]})
        assert back.utterances[0].words == []

    def test_tolerates_an_empty_payload(self):
        back = _transcript_from_json({})
        assert back.utterances == []
        assert back.duration == 0.0


# --------------------------------------------------------------------------- #
# caching: the key must carry everything that changes the output
# --------------------------------------------------------------------------- #
class TestCacheKey:
    def test_model_size_changes_the_key(self, tmp_path):
        a = _engine(tmp_path, model_size="base")._cache_parts(_clip())
        b = _engine(tmp_path, model_size="small")._cache_parts(_clip())
        assert a != b

    def test_beam_size_changes_the_key(self, tmp_path):
        a = _engine(tmp_path, beam_size=5)._cache_parts(_clip())
        b = _engine(tmp_path, beam_size=1)._cache_parts(_clip())
        assert a != b

    def test_vad_changes_the_key(self, tmp_path):
        a = _engine(tmp_path, vad_filter=True)._cache_parts(_clip())
        b = _engine(tmp_path, vad_filter=False)._cache_parts(_clip())
        assert a != b

    def test_compute_type_changes_the_key(self, tmp_path):
        a = _engine(tmp_path, compute_type="int8")._cache_parts(_clip())
        b = _engine(tmp_path, compute_type="float16")._cache_parts(_clip())
        assert a != b

    def test_different_audio_changes_the_key(self, tmp_path):
        eng = _engine(tmp_path)
        assert eng._cache_parts(_clip(sha="one")) != eng._cache_parts(_clip(sha="two"))

    def test_same_settings_and_audio_give_the_same_key(self, tmp_path):
        a = _engine(tmp_path)._cache_parts(_clip())
        b = _engine(tmp_path)._cache_parts(_clip())
        assert a == b

    def test_engine_name_is_in_the_key(self, tmp_path):
        """The two engines share a cache namespace, so a parity check must not
        read the other engine's result back as its own."""
        assert _engine(tmp_path)._cache_parts(_clip())["engine"] == "faster-whisper"


# --------------------------------------------------------------------------- #
# transcribe, against a fake model
# --------------------------------------------------------------------------- #
class TestFasterWhisperTranscribe:
    def test_builds_utterances_and_words(self, tmp_path):
        eng = _engine(tmp_path)
        eng._model = _FakeFasterModel(_two_good_segments())
        t = eng.transcribe(_clip())
        assert len(t.utterances) == 2
        assert t.utterances[0].text == "Good morning."  # stripped
        assert [w.text for w in t.utterances[1].words] == [" Revenue", " grew."]
        assert t.language == "en"
        assert t.model == "faster-whisper/small"
        assert t.audio_sha256 == "abc"

    def test_requests_word_timestamps(self, tmp_path):
        """Not optional: every timing feature is derived from word gaps."""
        eng = _engine(tmp_path)
        fake = _FakeFasterModel(_two_good_segments())
        eng._model = fake
        eng.transcribe(_clip())
        assert fake.calls[0]["word_timestamps"] is True

    def test_disables_conditioning_on_previous_text(self, tmp_path):
        """Long calls send Whisper into hallucination loops when conditioned."""
        eng = _engine(tmp_path)
        fake = _FakeFasterModel(_two_good_segments())
        eng._model = fake
        eng.transcribe(_clip())
        assert fake.calls[0]["condition_on_previous_text"] is False

    def test_raises_when_the_model_returns_no_segments(self, tmp_path):
        eng = _engine(tmp_path)
        eng._model = _FakeFasterModel([])
        with pytest.raises(ConnectorError) as exc:
            eng.transcribe(_clip())
        assert "no segments" in str(exc.value).lower()

    def test_the_no_segments_error_names_the_vad_escape_hatch(self, tmp_path):
        """Over-aggressive VAD is the usual cause, so the message must say so."""
        eng = _engine(tmp_path)
        eng._model = _FakeFasterModel([])
        with pytest.raises(ConnectorError) as exc:
            eng.transcribe(_clip())
        assert "WHISPER_VAD" in str(exc.value)

    def test_raises_when_segments_have_no_word_timings(self, tmp_path):
        """The failure this project most needs to be loud: text but no timings
        would silently empty the timing channel rather than stop the run."""
        eng = _engine(tmp_path)
        eng._model = _FakeFasterModel([_FakeSegment(0.0, 1.0, " Hello.", None)])
        with pytest.raises(ConnectorError) as exc:
            eng.transcribe(_clip())
        assert "word timings" in str(exc.value).lower()

    def test_a_failed_transcription_is_not_cached(self, tmp_path):
        """Caching a timing-free transcript would make the failure permanent and
        survive the fix, since the cache key would not have changed."""
        eng = _engine(tmp_path)
        eng._model = _FakeFasterModel([_FakeSegment(0.0, 1.0, " Hello.", None)])
        with pytest.raises(ConnectorError):
            eng.transcribe(_clip())
        assert eng.cache.get_json(eng._cache_parts(_clip())) is None

    def test_second_call_reads_the_cache_and_does_not_touch_the_model(self, tmp_path):
        eng = _engine(tmp_path)
        fake = _FakeFasterModel(_two_good_segments())
        eng._model = fake
        first = eng.transcribe(_clip())
        eng._model = None  # any model use now would raise or download weights
        second = eng.transcribe(_clip())
        assert len(fake.calls) == 1
        assert [u.text for u in second.utterances] == [u.text for u in first.utterances]
        assert second.audio_sha256 == first.audio_sha256

    def test_a_changed_setting_bypasses_the_cached_result(self, tmp_path):
        """Stale results must never be reused after a parameter change."""
        cache_root = str(tmp_path / "shared")
        warm = FasterWhisperEngine(model_size="base", cache_root=cache_root)
        warm._model = _FakeFasterModel(_two_good_segments())
        warm.transcribe(_clip())

        other = FasterWhisperEngine(model_size="small", cache_root=cache_root)
        assert other.cache.get_json(other._cache_parts(_clip())) is None

    def test_word_probability_survives_being_none(self, tmp_path):
        eng = _engine(tmp_path)
        eng._model = _FakeFasterModel(
            [_FakeSegment(0.0, 1.0, " Hi.", [_FakeWord(" Hi.", 0.0, 1.0, None)])]
        )
        assert eng.transcribe(_clip()).utterances[0].words[0].probability is None

    def test_sections_start_unknown(self, tmp_path):
        """The ASR engine must not guess at structure; diarize owns that."""
        eng = _engine(tmp_path)
        eng._model = _FakeFasterModel(_two_good_segments())
        t = eng.transcribe(_clip())
        assert all(u.section is Section.UNKNOWN for u in t.utterances)


# --------------------------------------------------------------------------- #
# the reference engine, for parity checks
# --------------------------------------------------------------------------- #
class _FakeOpenAIModel:
    def __init__(self, result: dict[str, Any]):
        self._result = result
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, _samples: np.ndarray, **kw: Any) -> dict[str, Any]:
        self.calls.append(kw)
        return self._result


class TestOpenAIWhisperEngine:
    def _result(self) -> dict[str, Any]:
        return {
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 1.0,
                    "text": " Good morning.",
                    "words": [
                        {"word": " Good", "start": 0.0, "end": 0.4, "probability": 0.8},
                        {"word": " morning.", "start": 0.5, "end": 1.0, "probability": 0.9},
                    ],
                }
            ],
        }

    def test_produces_the_same_shape_as_the_default_engine(self, tmp_path):
        eng = OpenAIWhisperEngine(cache_root=str(tmp_path / "c"))
        eng._model = _FakeOpenAIModel(self._result())
        t = eng.transcribe(_clip())
        assert t.model == "openai-whisper/small"
        assert t.utterances[0].text == "Good morning."
        assert [w.text for w in t.utterances[0].words] == [" Good", " morning."]

    def test_drops_words_with_no_timings(self, tmp_path):
        """openai-whisper omits start/end on some words; keeping them would put
        a Word with no timing into the pause maths."""
        result = self._result()
        result["segments"][0]["words"].append({"word": " ok", "probability": 0.5})
        eng = OpenAIWhisperEngine(cache_root=str(tmp_path / "c"))
        eng._model = _FakeOpenAIModel(result)
        assert len(eng.transcribe(_clip()).utterances[0].words) == 2

    def test_keeps_a_separate_cache_key_from_faster_whisper(self, tmp_path):
        """Same weights, different runtime; a parity check is worthless if the
        two engines read each other's cached transcripts."""
        shared = str(tmp_path / "shared")
        fw = FasterWhisperEngine(cache_root=shared)
        fw._model = _FakeFasterModel(_two_good_segments())
        fw.transcribe(_clip())

        ow = OpenAIWhisperEngine(cache_root=shared)
        parts = {"engine": "openai-whisper", "audio": "abc", "model": "small"}
        assert ow.cache.get_json(parts) is None

    def test_enforces_the_same_rate_contract(self, tmp_path):
        eng = OpenAIWhisperEngine(cache_root=str(tmp_path / "c"))
        with pytest.raises(ConnectorError):
            eng.transcribe(_clip(sample_rate=44_100))


# --------------------------------------------------------------------------- #
# protocol conformance and health
# --------------------------------------------------------------------------- #
class TestEngineContract:
    @pytest.mark.parametrize("cls", [FasterWhisperEngine, OpenAIWhisperEngine])
    def test_both_engines_satisfy_the_asr_protocol(self, cls, tmp_path):
        """The pipeline depends on these being interchangeable."""
        assert isinstance(cls(cache_root=str(tmp_path / "c")), AsrEngine)

    @pytest.mark.parametrize("cls", [FasterWhisperEngine, OpenAIWhisperEngine])
    def test_construction_loads_no_model(self, cls, tmp_path):
        """Stated invariant: building a connector must never download weights."""
        assert cls(cache_root=str(tmp_path / "c"))._model is None

    @pytest.mark.parametrize("cls", [FasterWhisperEngine, OpenAIWhisperEngine])
    def test_health_check_never_raises(self, cls, tmp_path):
        st = cls(cache_root=str(tmp_path / "c")).health_check()
        assert isinstance(st.ok, bool)
        assert st.detail

    def test_health_check_reports_the_configured_model(self, tmp_path):
        st = _engine(tmp_path, model_size="medium").health_check()
        if st.ok:
            assert "medium" in st.detail

    def test_health_line_is_readable(self, tmp_path):
        line = _engine(tmp_path).health_check().line()
        assert "asr:faster-whisper" in line
        assert line.startswith("[OK") or line.startswith("[FAIL")
