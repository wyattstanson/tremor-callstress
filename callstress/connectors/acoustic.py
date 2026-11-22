"""Connector 3/5 - acoustic voice features (librosa).

What the literature on vocal stress actually supports, and what we compute:

    f0 level and variability rise under acute stress and cognitive load
        -> f0_median_st, f0_std_st, f0_range_st   (semitones, not Hz)
    cycle-to-cycle instability rises
        -> jitter_proxy, shimmer_proxy            (PROXIES - see below)
    vocal effort / intensity rises
        -> rms_db_mean, rms_db_std
    voice quality degrades, more breathiness
        -> hnr_proxy_db, spectral_flatness
    articulation shifts, more high-frequency energy
        -> spectral_centroid_hz, spectral_bandwidth_hz

Two honesty notes that the report carries through to the output:

1. jitter and shimmer are named as proxies on purpose. Real jitter and shimmer
   are measured per glottal cycle, which needs a dedicated voice-analysis engine
   (Praat / parselmouth). What we compute is frame-to-frame perturbation of the
   f0 and RMS envelopes at a 32 ms hop. It correlates with the real thing but it
   is not the same quantity, so it is tagged in FeatureBlock.proxy and labelled
   as a proxy everywhere it is displayed.

2. Pitch is reported in semitones relative to the speaker's own median for that
   call, never in raw Hz. Raw f0 mostly encodes who is speaking - typical male
   and female speakers sit an octave apart - which would swamp any stress effect.
   Semitones relative to self makes the number comparable across people.

pyin is the expensive part (it is a full probabilistic pitch tracker), so total
analysed audio is capped per call with seeded sampling. Defaults analyse five
minutes per section, which is plenty for stable distribution statistics.
"""
from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from callstress.connectors.base import Connector, DependencyMissing, HealthStatus
from callstress.models import AudioClip, FeatureBlock

log = logging.getLogger(__name__)

# Features that approximate a construct they do not measure directly.
PROXY_FEATURES = ("jitter_proxy", "shimmer_proxy", "hnr_proxy_db")


class LibrosaAcousticExtractor(Connector):
    """Voice-quality features over time spans. Implements AcousticExtractor."""

    name = "acoustic:librosa"

    def __init__(
        self,
        fmin_hz: float = 60.0,
        fmax_hz: float = 400.0,
        frame_length: int = 2048,
        hop_length: int = 512,
        min_span_s: float = 1.0,
        max_analysis_s: float = 300.0,
        random_seed: int = 7,
    ) -> None:
        self.fmin_hz = fmin_hz
        self.fmax_hz = fmax_hz
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.min_span_s = min_span_s
        self.max_analysis_s = max_analysis_s
        self.random_seed = random_seed

    # -- health ------------------------------------------------------------ #
    def health_check(self) -> HealthStatus:
        try:
            import librosa
        except ImportError:
            return self._missing("librosa", "pip install librosa")
        return HealthStatus(
            self.name,
            True,
            f"f0 range {self.fmin_hz:.0f}-{self.fmax_hz:.0f} Hz, hop {self.hop_length}",
            version=getattr(librosa, "__version__", None),
        )

    # -- helpers ----------------------------------------------------------- #
    def _select_spans(self, spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Drop spans too short to analyse, then cap total duration.

        Sampling is seeded and sorted, so a given call always yields the same
        subset. A run that changed its own sample between invocations would make
        the scores irreproducible.
        """
        usable = [(s, e) for s, e in spans if (e - s) >= self.min_span_s]
        if not usable:
            return []
        total = sum(e - s for s, e in usable)
        if total <= self.max_analysis_s:
            return usable
        rng = np.random.default_rng(self.random_seed)
        order = rng.permutation(len(usable))
        picked: list[tuple[float, float]] = []
        acc = 0.0
        for i in order:
            s, e = usable[int(i)]
            picked.append((s, e))
            acc += e - s
            if acc >= self.max_analysis_s:
                break
        picked.sort()
        log.info(
            "capped acoustic analysis at %.0fs of %.0fs (%d of %d spans)",
            acc,
            total,
            len(picked),
            len(usable),
        )
        return picked

    @staticmethod
    def _hz_to_semitones(f0: np.ndarray, reference_hz: float) -> np.ndarray:
        """Convert Hz to semitones relative to a reference, so it is speaker-relative."""
        if reference_hz <= 0:
            return np.array([])
        return 12.0 * np.log2(np.maximum(f0, 1e-6) / reference_hz)

    def _span_slice(self, clip: AudioClip, start: float, end: float) -> np.ndarray:
        a = max(0, int(start * clip.sample_rate))
        b = min(len(clip.samples), int(end * clip.sample_rate))
        return clip.samples[a:b]

    # -- extraction -------------------------------------------------------- #
    def extract(
        self,
        clip: AudioClip,
        spans: list[tuple[float, float]],
        reference_hz: float | None = None,
    ) -> FeatureBlock:
        """Acoustic features over `spans`.

        `reference_hz` is the pitch zero-point. Pass None for the baseline
        section (prepared remarks) and the speaker's own median is used and
        reported back as f0_median_hz. Then pass THAT value when extracting the
        Q&A section, so both sections share one zero-point and f0_median_st
        becomes the real semitone shift between them.

        Getting this wrong is subtle and fatal: if each section is normalised to
        its own median, f0_median_st is 0 for both by construction, and the
        single best-supported vocal stress marker - a rise in pitch level -
        silently disappears from the feature set.
        """
        try:
            import librosa
        except ImportError as exc:
            raise DependencyMissing("librosa", self.name) from exc

        chosen = self._select_spans(spans)
        if not chosen:
            return FeatureBlock(
                kind="acoustic",
                values={},
                n_samples=0,
                proxy=PROXY_FEATURES,
                notes=(
                    f"no span reached the {self.min_span_s:.1f}s minimum; "
                    "no acoustic features computed"
                ),
            )

        f0_all: list[np.ndarray] = []
        rms_all: list[np.ndarray] = []
        centroid_all: list[np.ndarray] = []
        bandwidth_all: list[np.ndarray] = []
        flatness_all: list[np.ndarray] = []
        harmonic_ratio: list[float] = []
        voiced_fracs: list[tuple[float, float]] = []  # (fraction, weight)
        analysed_s = 0.0

        for start, end in chosen:
            y = self._span_slice(clip, start, end)
            if y.size < self.frame_length * 2:
                continue
            dur = len(y) / clip.sample_rate

            # --- pitch track (the expensive call) ---
            try:
                f0, voiced_flag, _ = librosa.pyin(
                    y,
                    fmin=self.fmin_hz,
                    fmax=self.fmax_hz,
                    sr=clip.sample_rate,
                    frame_length=self.frame_length,
                    hop_length=self.hop_length,
                )
            except Exception as exc:  # pyin is numerically fussy on odd input
                log.warning("pyin failed on span %.1f-%.1f (%s), skipping", start, end, exc)
                continue

            voiced = np.asarray(voiced_flag, dtype=bool)
            f0_voiced = np.asarray(f0, dtype=float)[voiced]
            f0_voiced = f0_voiced[np.isfinite(f0_voiced)]
            voiced_fracs.append((float(voiced.mean()) if voiced.size else 0.0, dur))
            if f0_voiced.size:
                f0_all.append(f0_voiced)

            # --- energy, spectrum ---
            rms = librosa.feature.rms(
                y=y, frame_length=self.frame_length, hop_length=self.hop_length
            )[0]
            rms_all.append(rms[rms > 0])
            centroid_all.append(
                librosa.feature.spectral_centroid(
                    y=y, sr=clip.sample_rate, n_fft=self.frame_length, hop_length=self.hop_length
                )[0]
            )
            bandwidth_all.append(
                librosa.feature.spectral_bandwidth(
                    y=y, sr=clip.sample_rate, n_fft=self.frame_length, hop_length=self.hop_length
                )[0]
            )
            flatness_all.append(
                librosa.feature.spectral_flatness(
                    y=y, n_fft=self.frame_length, hop_length=self.hop_length
                )[0]
            )

            # --- harmonic-to-residual ratio: a stand-in for HNR ---
            try:
                y_h, y_p = librosa.effects.hpss(y)
                e_h = float(np.sum(y_h.astype(np.float64) ** 2))
                e_p = float(np.sum(y_p.astype(np.float64) ** 2))
                if e_p > 0 and e_h > 0:
                    harmonic_ratio.append(10.0 * math.log10(e_h / e_p))
            except Exception as exc:
                log.debug("hpss failed on span %.1f-%.1f: %s", start, end, exc)

            analysed_s += dur

        if not f0_all:
            return FeatureBlock(
                kind="acoustic",
                values={},
                n_samples=0,
                proxy=PROXY_FEATURES,
                notes="pitch tracking found no voiced frames; no acoustic features computed",
            )

        f0_cat = np.concatenate(f0_all)
        own_median_hz = float(np.median(f0_cat))
        # A caller-supplied reference keeps two sections on one scale; without
        # one we are the baseline and define the scale ourselves.
        ref_hz = float(reference_hz) if reference_hz and reference_hz > 0 else own_median_hz
        f0_st = self._hz_to_semitones(f0_cat, ref_hz)

        # Jitter proxy: frame-to-frame relative perturbation of f0, computed
        # within each span so span boundaries do not create fake jumps.
        jitter_parts = [
            np.abs(np.diff(seg)) / np.maximum(seg[:-1], 1e-6) for seg in f0_all if seg.size > 1
        ]
        jitter = float(np.mean(np.concatenate(jitter_parts))) if jitter_parts else float("nan")

        rms_cat = np.concatenate([r for r in rms_all if r.size]) if rms_all else np.array([])
        rms_db = 20.0 * np.log10(np.maximum(rms_cat, 1e-10)) if rms_cat.size else np.array([])
        shimmer_parts = [
            np.abs(np.diff(20.0 * np.log10(np.maximum(r, 1e-10)))) for r in rms_all if r.size > 1
        ]
        shimmer = float(np.mean(np.concatenate(shimmer_parts))) if shimmer_parts else float("nan")

        def _cat_mean(parts: list[np.ndarray]) -> float:
            if not parts:
                return float("nan")
            cat = np.concatenate(parts)
            cat = cat[np.isfinite(cat)]
            return float(np.mean(cat)) if cat.size else float("nan")

        def _cat_std(parts: list[np.ndarray]) -> float:
            if not parts:
                return float("nan")
            cat = np.concatenate(parts)
            cat = cat[np.isfinite(cat)]
            return float(np.std(cat)) if cat.size else float("nan")

        voiced_fraction = (
            float(sum(f * w for f, w in voiced_fracs) / sum(w for _, w in voiced_fracs))
            if voiced_fracs
            else float("nan")
        )

        values: dict[str, float] = {
            # Raw Hz, for diagnostics and to seed the other section's
            # reference. Never scored: it encodes who is speaking.
            "f0_median_hz": own_median_hz,
            "f0_reference_hz": ref_hz,
            # Pitch level relative to the shared reference. 0 for the baseline
            # section by construction; for Q&A this is the semitone shift.
            "f0_median_st": float(np.median(f0_st)),
            "f0_std_st": float(np.std(f0_st)),
            "f0_range_st": float(np.percentile(f0_st, 95) - np.percentile(f0_st, 5)),
            "f0_iqr_st": float(np.percentile(f0_st, 75) - np.percentile(f0_st, 25)),
            # instability proxies
            "jitter_proxy": jitter,
            "shimmer_proxy": shimmer,
            # intensity
            "rms_db_mean": float(np.mean(rms_db)) if rms_db.size else float("nan"),
            "rms_db_std": float(np.std(rms_db)) if rms_db.size else float("nan"),
            # voice quality and spectrum
            "hnr_proxy_db": float(np.mean(harmonic_ratio)) if harmonic_ratio else float("nan"),
            "spectral_flatness": _cat_mean(flatness_all),
            "spectral_centroid_hz": _cat_mean(centroid_all),
            "spectral_centroid_std": _cat_std(centroid_all),
            "spectral_bandwidth_hz": _cat_mean(bandwidth_all),
            "voiced_fraction": voiced_fraction,
        }

        return FeatureBlock(
            kind="acoustic",
            values={k: v for k, v in values.items() if v is not None},
            n_samples=int(f0_cat.size),
            proxy=PROXY_FEATURES,
            notes=(
                f"{analysed_s:.0f}s analysed across {len(chosen)} spans; "
                f"f0 reference {ref_hz:.1f} Hz; pitch in semitones relative to that reference"
            ),
        )

    # -- timing features from word stamps ---------------------------------- #
    def timing_features(
        self, word_groups: list[list[Any]], pause_threshold_s: float = 0.25
    ) -> dict[str, float]:
        """Speech-rate and pause features derived from ASR word timings.

        Cognitive load shows up as slower speech and more frequent silent
        pauses, and these are measured far more reliably from word stamps than
        from the waveform.

        `word_groups` is one list of words PER CONTIGUOUS UTTERANCE, not a
        single flattened list, and that distinction is the whole point.
        A speaker's Q&A answers are separated by the analyst's questions, which
        we deliberately exclude. Flattening across those holes makes the gap
        between the end of one answer and the start of the next - a gap that
        contains an entire question - look like a single enormous hesitation.
        In testing that inverted the whole timing channel: calls with FEWER,
        longer-separated answers scored as more hesitant than calls that were
        genuinely slower and more halting.

        So gaps are measured strictly within an utterance, and the denominator
        is the summed duration of the measured utterances rather than wall-clock
        time across the section.
        """
        groups = [g for g in word_groups if len(g) >= 2]
        if not groups:
            return {}

        all_gaps: list[np.ndarray] = []
        n_words = 0
        speaking_time = 0.0
        measured_span = 0.0

        for words in groups:
            starts = np.array([w.start for w in words], dtype=float)
            ends = np.array([w.end for w in words], dtype=float)
            gaps = starts[1:] - ends[:-1]
            gaps = gaps[np.isfinite(gaps) & (gaps >= 0)]
            if gaps.size:
                all_gaps.append(gaps)
            n_words += len(words)
            speaking_time += float(np.sum(ends - starts))
            measured_span += float(ends[-1] - starts[0])

        if not all_gaps or measured_span <= 0:
            return {}
        gaps_cat = np.concatenate(all_gaps)
        pauses = gaps_cat[gaps_cat >= pause_threshold_s]

        return {
            "words_per_min_speaking": (
                (n_words / speaking_time * 60.0) if speaking_time > 0 else float("nan")
            ),
            "words_per_min_wall": n_words / measured_span * 60.0,
            "pause_rate_per_min": len(pauses) / measured_span * 60.0,
            "pause_mean_s": float(np.mean(pauses)) if pauses.size else 0.0,
            "pause_total_frac": float(np.sum(pauses) / measured_span),
            "gap_std_s": float(np.std(gaps_cat)),
        }
