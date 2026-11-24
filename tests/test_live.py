"""Live microphone capture: PCM decoding, acoustic readout, session store.

Nothing here loads Whisper. The decoding is the part that can be wrong
silently — a sign error or the wrong endianness produces a buffer of
plausible numbers that the model then transcribes as nonsense — so the
conversion is pinned against values computed by hand, and the acoustics
against signals whose answer is known in advance.

The session store gets its own tests because it is the only mutable global
in the service. A leak there is an audio recording that stays in memory
after the tab that made it has gone.
"""
from __future__ import annotations

import struct

import numpy as np
import pytest

from platform_api import live


def _pcm(*values: int) -> bytes:
    return struct.pack(f"<{len(values)}h", *values)


def _tone(hz: float, seconds: float, sr: int = live.SAMPLE_RATE, amp: float = 0.5):
    t = np.arange(int(sr * seconds), dtype=np.float32) / sr
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


class TestPcmDecoding:
    def test_full_scale_maps_to_the_unit_interval(self):
        out = live.pcm16_to_float32(_pcm(32767, -32768, 0))
        assert out[0] == pytest.approx(1.0, abs=1e-4)
        assert out[1] == pytest.approx(-1.0, abs=1e-9)
        assert out[2] == 0.0

    def test_nothing_exceeds_one_in_magnitude(self):
        """Dividing by 32767 would put the most negative sample past -1 and
        clip it on the way into the model."""
        out = live.pcm16_to_float32(_pcm(-32768))
        assert abs(out[0]) <= 1.0

    def test_it_reads_little_endian(self):
        # 0x0100 little-endian is 1; big-endian it would be 256.
        assert live.pcm16_to_float32(b"\x01\x00")[0] == pytest.approx(1 / 32768)

    def test_a_trailing_odd_byte_is_dropped_not_fatal(self):
        """Chunk boundaries are the browser's business; losing the half
        sample at a seam is inaudible, failing the chunk is not."""
        assert live.pcm16_to_float32(_pcm(1000, 2000) + b"\x7f").size == 2

    def test_empty_input_gives_an_empty_array(self):
        assert live.pcm16_to_float32(b"").size == 0
        assert live.pcm16_to_float32(b"\x01").size == 0

    def test_the_output_is_float32_so_the_model_takes_it_without_a_copy(self):
        assert live.pcm16_to_float32(_pcm(1, 2, 3)).dtype == np.float32


class TestLevels:
    def test_full_scale_square_reads_zero_dbfs(self):
        samples = np.array([1.0, -1.0] * 100, dtype=np.float32)
        assert live.rms_dbfs(samples) == pytest.approx(0.0, abs=0.05)

    def test_halving_the_amplitude_costs_six_db(self):
        loud = live.rms_dbfs(_tone(200, 0.2, amp=0.5))
        quiet = live.rms_dbfs(_tone(200, 0.2, amp=0.25))
        assert loud - quiet == pytest.approx(6.0, abs=0.2)

    def test_silence_is_a_finite_floor_because_json_has_no_negative_infinity(self):
        assert live.rms_dbfs(np.zeros(1600, dtype=np.float32)) == -120.0
        assert live.rms_dbfs(np.zeros(0, dtype=np.float32)) == -120.0

    def test_the_level_is_rms_not_peak(self):
        """A sine's RMS is 3 dB under its peak; reporting the peak as the
        level would overstate every quiet passage."""
        assert live.rms_dbfs(_tone(200, 0.2, amp=1.0)) == pytest.approx(-3.0, abs=0.2)


class TestVoicedFraction:
    def test_continuous_speech_level_audio_is_mostly_voiced(self):
        assert live.voiced_fraction(_tone(150, 1.0, amp=0.3)) > 0.95

    def test_silence_is_not_voiced(self):
        assert live.voiced_fraction(np.zeros(live.SAMPLE_RATE, dtype=np.float32)) == 0.0

    def test_half_speech_half_silence_lands_near_a_half(self):
        signal = np.concatenate(
            [_tone(150, 0.5, amp=0.3), np.zeros(live.SAMPLE_RATE // 2, dtype=np.float32)]
        )
        assert live.voiced_fraction(signal) == pytest.approx(0.5, abs=0.05)

    def test_audio_shorter_than_one_frame_reports_nothing_rather_than_dividing(self):
        assert live.voiced_fraction(np.zeros(3, dtype=np.float32)) == 0.0


class TestPitch:
    def test_it_recovers_the_frequency_of_a_known_tone(self):
        out = live.pitch_hz(_tone(220.0, 1.0))
        assert out["median"] == pytest.approx(220.0, rel=0.05)
        assert out["method"] == "librosa.yin"

    def test_a_steady_tone_has_almost_no_spread(self):
        iqr = live.pitch_hz(_tone(180.0, 1.0))["iqr"]
        assert iqr is not None and iqr < 12.0

    def test_too_short_to_have_a_pitch_returns_nothing_rather_than_a_guess(self):
        out = live.pitch_hz(np.zeros(100, dtype=np.float32))
        assert out["median"] is None and out["method"] is None

    def test_silence_does_not_report_the_detector_rail_as_a_voice(self):
        """YIN returns fmax for silence. Reporting ~1047 Hz as a speaker's
        median would be a confident number about nothing."""
        out = live.pitch_hz(np.zeros(live.SAMPLE_RATE, dtype=np.float32))
        assert out["median"] is None


class TestAcousticSnapshot:
    def test_it_reports_every_field_the_ui_reads(self):
        snap = live.acoustic_snapshot(_tone(200.0, 1.0))
        for key in (
            "seconds", "level_dbfs", "peak_dbfs", "f0_median_hz",
            "f0_iqr_hz", "f0_method", "voiced_fraction", "silent_fraction",
        ):
            assert key in snap, key

    def test_voiced_and_silent_are_complements(self):
        snap = live.acoustic_snapshot(_tone(200.0, 0.8))
        assert snap["voiced_fraction"] + snap["silent_fraction"] == pytest.approx(1.0, abs=1e-6)

    def test_duration_matches_the_sample_count(self):
        assert live.acoustic_snapshot(_tone(200.0, 1.5))["seconds"] == pytest.approx(1.5, abs=0.01)

    def test_every_value_survives_json(self):
        """-inf and numpy scalars both serialise badly; the route returns
        this dict straight to the client."""
        import json

        json.dumps(live.acoustic_snapshot(np.zeros(live.SAMPLE_RATE, dtype=np.float32)))


class TestSessionStore:
    def test_a_session_starts_empty_and_is_retrievable(self):
        store = live.SessionStore()
        s = store.start()
        assert store.get(s.session_id) is s
        assert s.seconds == 0.0

    def test_ids_are_unguessable_rather_than_sequential(self):
        store = live.SessionStore()
        ids = {store.start().session_id for _ in range(20)}
        assert len(ids) == 20
        assert all(len(i) > 16 for i in ids), "a short or counted id is guessable"

    def test_an_unknown_session_is_an_error_not_a_new_one(self):
        with pytest.raises(live.LiveSessionError):
            live.SessionStore().get("nope")

    def test_appending_accumulates_audio_in_order(self):
        store = live.SessionStore()
        s = store.start()
        store.append(s.session_id, _pcm(1000, 2000))
        store.append(s.session_id, _pcm(3000))
        assert s.samples.size == 3
        assert s.samples[2] == pytest.approx(3000 / 32768)

    def test_seconds_track_the_sample_rate(self):
        store = live.SessionStore()
        s = store.start()
        store.append(s.session_id, _pcm(*([0] * live.SAMPLE_RATE)))
        assert s.seconds == pytest.approx(1.0)

    def test_a_closed_session_refuses_more_audio(self):
        store = live.SessionStore()
        s = store.start()
        store.close(s.session_id)
        with pytest.raises(live.LiveSessionError, match="already stopped"):
            store.append(s.session_id, _pcm(1))

    def test_the_ceiling_stops_a_session_growing_without_bound(self):
        store = live.SessionStore(max_seconds=0.5)
        s = store.start()
        store.append(s.session_id, _pcm(*([0] * live.SAMPLE_RATE)))
        with pytest.raises(live.LiveSessionError, match="ceiling"):
            store.append(s.session_id, _pcm(0))

    def test_the_tail_returns_only_the_requested_seconds(self):
        store = live.SessionStore()
        s = store.start()
        store.append(s.session_id, _pcm(*range(1, 101)))
        assert s.tail(50 / live.SAMPLE_RATE).size == 50
        assert s.tail(50 / live.SAMPLE_RATE)[-1] == pytest.approx(100 / 32768)

    def test_dropping_frees_the_session(self):
        store = live.SessionStore()
        s = store.start()
        store.drop(s.session_id)
        assert len(store) == 0

    def test_idle_sessions_are_swept_so_a_closed_tab_does_not_leak(self):
        """A browser that closes mid-recording never sends a stop. Without
        the sweep its buffer stays resident for the life of the process."""
        store = live.SessionStore(idle_expiry=0.0)
        store.start()
        assert len(store) == 1
        assert store.sweep() == 1
        assert len(store) == 0

    def test_an_active_session_is_not_swept(self):
        store = live.SessionStore(idle_expiry=3600)
        s = store.start()
        store.sweep()
        assert store.get(s.session_id) is s

    def test_starting_a_session_sweeps_the_stale_ones(self):
        store = live.SessionStore(idle_expiry=0.0)
        store.start()
        store.start()
        assert len(store) == 1, "the first should have gone when the second arrived"
