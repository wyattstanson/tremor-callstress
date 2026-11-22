"""The composite stress score.

Three design decisions carry the honesty of the whole project.

1. WITHIN-CALL DIFFERENCING. Every scored feature is a Q&A-minus-prepared
   difference. A raw acoustic level tells you about a person's voice, their
   microphone and the webcast's bitrate; the difference between two sections of
   the same recording cancels all three and leaves the part that is about state.

2. SIGN PRIORS, NOT FITTED WEIGHTS. Each feature's direction is set in advance
   from the vocal-stress and disclosure literature, and recorded in
   FEATURE_PRIORS with a one-line rationale. Weights are equal within a channel
   and equal across channels. This is the deliberately boring choice: with no
   labelled "this CEO was stressed" ground truth, any cleverer weighting would
   have to be fitted against the thing we are trying to predict, which would
   manufacture the result. If the equal-weight score has no predictive power,
   that is an answer, not a bug to tune away.

3. THE SCORER NEVER SEES RETURNS. assert_no_market_data() is called on the
   feature frame before scoring, and it raises if a market-shaped column has
   leaked in. Standardisation is cross-sectional over calls, which does use the
   whole panel of features - but only features, never prices.

Standardising across calls means a score is relative to the sample it was
scored in: "stressed compared with the other calls in this panel", not on an
absolute scale. Add calls and every score shifts slightly. That is inherent to
z-scoring and is stated in the report rather than hidden.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from callstress.models import FeatureBlock, StressScore

log = logging.getLogger(__name__)

# Column names that must never reach the scorer. Checked by substring, so
# "fwd_return_1d", "car_0_5" and "abnormal_return" are all caught.
_MARKET_TOKENS = (
    "return", "car_", "_car", "abnormal", "alpha", "beta", "price", "close",
    "volume", "move", "drift", "pnl", "excess",
)

CHANNELS = ("acoustic", "timing", "linguistic", "sentiment")


@dataclass(frozen=True, slots=True)
class FeaturePrior:
    """One feature's expected relationship with stress.

    direction: +1 means a larger Q&A-minus-prepared difference indicates MORE
    stress; -1 means the reverse. in_composite=False keeps a feature in the
    report as a diagnostic without letting it vote.
    """

    name: str
    channel: str
    direction: int
    in_composite: bool
    rationale: str
    # A few quantities exist only in Q&A and have no prepared-remarks analogue,
    # so they cannot be differenced. Answer latency is the clearest case: there
    # is no question to respond to while reading a script. These are taken at
    # their Q&A value and standardised across the panel like everything else.
    qa_only: bool = False


# Ordered by channel. Everything with in_composite=False is excluded for a
# stated reason - ambiguous direction, or unmeasurable from ASR output.
FEATURE_PRIORS: tuple[FeaturePrior, ...] = (
    # --- acoustic: pitch ---
    FeaturePrior("f0_median_st", "acoustic", +1, True,
                 "pitch level rises under acute stress; the best-supported vocal marker"),
    FeaturePrior("f0_std_st", "acoustic", +1, True,
                 "pitch variability widens with arousal"),
    FeaturePrior("f0_range_st", "acoustic", +1, True,
                 "wider pitch excursions under load"),
    FeaturePrior("f0_iqr_st", "acoustic", +1, False,
                 "redundant with f0_std_st; kept as a robustness check"),
    # --- acoustic: instability (proxies) ---
    FeaturePrior("jitter_proxy", "acoustic", +1, True,
                 "cycle-to-cycle pitch instability rises; frame-level proxy"),
    FeaturePrior("shimmer_proxy", "acoustic", +1, True,
                 "amplitude instability rises; frame-level proxy"),
    # --- acoustic: effort and voice quality ---
    FeaturePrior("rms_db_mean", "acoustic", +1, True,
                 "vocal effort and loudness rise with arousal"),
    FeaturePrior("rms_db_std", "acoustic", +1, False,
                 "direction ambiguous: both monotone and erratic delivery occur"),
    FeaturePrior("hnr_proxy_db", "acoustic", -1, True,
                 "harmonic-to-noise ratio falls as the voice strains or turns breathy"),
    FeaturePrior("spectral_flatness", "acoustic", +1, True,
                 "a noisier, less harmonic spectrum accompanies strained voice"),
    FeaturePrior("spectral_centroid_hz", "acoustic", +1, False,
                 "sensitive to codec and bandwidth; too confounded to vote"),
    FeaturePrior("spectral_centroid_std", "acoustic", +1, False,
                 "same codec sensitivity as the mean"),
    FeaturePrior("spectral_bandwidth_hz", "acoustic", +1, False,
                 "same codec sensitivity"),
    FeaturePrior("voiced_fraction", "acoustic", -1, True,
                 "less voiced time means more silent hesitation"),
    # --- timing, from ASR word stamps ---
    FeaturePrior("pause_rate_per_min", "timing", +1, True,
                 "silent pauses multiply under cognitive load"),
    FeaturePrior("pause_mean_s", "timing", +1, True,
                 "hesitations lengthen under load"),
    FeaturePrior("pause_total_frac", "timing", +1, True,
                 "total silence share rises"),
    FeaturePrior("gap_std_s", "timing", +1, True,
                 "timing becomes irregular"),
    FeaturePrior("words_per_min_speaking", "timing", -1, False,
                 "ambiguous: cognitive load slows speech, arousal speeds it up"),
    FeaturePrior("words_per_min_wall", "timing", -1, False,
                 "same ambiguity, plus it double-counts pause features"),
    # --- timing available from a transcript with paragraph stamps ---
    FeaturePrior("answer_latency_mean_s", "timing", +1, True,
                 "hesitation before answering is a direct cognitive-load marker "
                 "and cannot be recovered from text alone", qa_only=True),
    FeaturePrior("answer_latency_std_s", "timing", +1, False,
                 "redundant with the mean on short calls", qa_only=True),
    FeaturePrior("answer_latency_max_s", "timing", +1, False,
                 "a single long pause is too easily an editing artifact", qa_only=True),
    FeaturePrior("speech_rate_std", "timing", +1, True,
                 "uneven delivery across turns rather than a steady pace"),
    FeaturePrior("mean_turn_s", "timing", -1, False,
                 "ambiguous: terse answers and rambling ones both occur under pressure"),
    # --- linguistic ---
    FeaturePrior("hedge_rate", "linguistic", +1, True,
                 "hedging rises when a speaker is uncertain or evasive"),
    FeaturePrior("deflection_rate", "linguistic", +1, True,
                 "explicit non-answers signal discomfort with the question"),
    FeaturePrior("negation_rate", "linguistic", +1, True,
                 "defensive framing"),
    FeaturePrior("we_i_ratio", "linguistic", +1, True,
                 "shifting from I to we diffuses personal responsibility"),
    FeaturePrior("type_token_ratio", "linguistic", -1, True,
                 "vocabulary narrows under cognitive load"),
    FeaturePrior("intensifier_rate", "linguistic", +1, False,
                 "weak and double-edged: also a confident-speech habit"),
    FeaturePrior("words_per_answer", "linguistic", +1, False,
                 "over-explaining is suggestive but confounded by question type"),
    FeaturePrior("words_per_sentence", "linguistic", +1, False,
                 "depends on ASR punctuation, which is not reliable"),
    FeaturePrior("first_singular_rate", "linguistic", -1, False,
                 "subsumed by we_i_ratio"),
    FeaturePrior("first_plural_rate", "linguistic", +1, False,
                 "subsumed by we_i_ratio"),
    FeaturePrior("filler_rate", "linguistic", +1, False,
                 "Whisper normalises disfluencies away; this measures the ASR"),
    FeaturePrior("immediate_repeat_rate", "linguistic", +1, False,
                 "same ASR cleanup problem"),
    # --- sentiment ---
    FeaturePrior("net_tone", "sentiment", -1, True,
                 "tone falling from script to Q&A signals bad news being handled live"),
    FeaturePrior("p_negative_mean", "sentiment", +1, True,
                 "more negative language"),
    FeaturePrior("confidence_mean", "sentiment", -1, True,
                 "a less decisive classifier reflects more hedged, harder-to-read language"),
    FeaturePrior("tone_dispersion", "sentiment", +1, False,
                 "weak and hard to interpret"),
    FeaturePrior("negative_share", "sentiment", +1, False,
                 "redundant with p_negative_mean"),
    FeaturePrior("positive_share", "sentiment", -1, False,
                 "redundant with net_tone"),
)

PRIORS_BY_NAME = {p.name: p for p in FEATURE_PRIORS}
COMPOSITE_FEATURES = tuple(p.name for p in FEATURE_PRIORS if p.in_composite)

# Features that are identity/diagnostic only and must never be differenced.
_NEVER_SCORE = {"f0_median_hz", "f0_reference_hz", "n_question_answer_pairs"}


class LeakageError(RuntimeError):
    """Raised when market data reaches a scoring path that must stay blind."""


class MixedProvenanceError(RuntimeError):
    """Raised when one panel holds calls measured by different input paths."""


def assert_single_provenance(
    provenance: dict[str, str] | None,
    call_ids: Iterable[str],
    allow_mixed: bool = False,
) -> list[str]:
    """Fail loudly if a panel mixes audio-derived and transcript-derived calls.

    Returns notes to attach to the panel; raises when the panel is mixed.

    The two input paths do not compute the same quantity, so pooling them and
    z-scoring across the result measures the sources as much as the speakers:

    - Feature coverage is computed over the whole panel, so whether the
      acoustic channel survives at all depends on the audio/transcript ratio.
      The composite's contents would change with the mix.
    - Channels are averaged over the channels present, so a transcript call is
      a 3-channel mean and an audio call a 4-channel mean.
    - Shared features come from a publisher's transcript on one path and from
      Whisper on the other, so a source-level mean shift becomes a between-call
      offset in the composite.
    - Most audio calls would duplicate events already in the panel, counting
      one event twice.

    This is the same standard that rejected the abridged second source: mixing
    two sources inside one panel measures the sources. `allow_mixed` exists only
    for a deliberately labelled sensitivity analysis, and says so in the notes.
    """
    if provenance is None:
        return [
            "provenance was not supplied, so the single-source check could not run; "
            "the panel is assumed to come from one input path"
        ]

    present = sorted({provenance[c] for c in call_ids if c in provenance})
    missing = sorted(c for c in call_ids if c not in provenance)
    if missing:
        raise MixedProvenanceError(
            f"no input path recorded for {len(missing)} call(s): {missing[:5]}. "
            "Every scored call must declare whether it came from audio or a transcript."
        )
    if len(present) <= 1:
        return []
    if not allow_mixed:
        counts = {p: sum(1 for c in call_ids if provenance[c] == p) for p in present}
        raise MixedProvenanceError(
            f"this panel mixes input paths {counts}. The audio and transcript paths do not "
            "compute the same quantity, so pooling them z-scores the sources as well as the "
            "speakers. Score them as separate panels with separate verdicts, or pass "
            "allow_mixed=True for a labelled sensitivity analysis."
        )
    return [
        f"MIXED PROVENANCE, sensitivity analysis only: this panel pools {present}. "
        "Shared features were produced by different pipelines, so a source-level mean "
        "shift appears as a between-call offset. Not a primary result."
    ]


def assert_no_market_data(frame: pd.DataFrame, where: str = "stress scoring") -> None:
    """Fail loudly if any column looks like it came from the market.

    The predictive test downstream is only meaningful if the score was built
    without seeing the outcome. This makes that property a checked invariant
    rather than a claim in a comment.
    """
    offenders = [
        c for c in frame.columns if any(tok in str(c).lower() for tok in _MARKET_TOKENS)
    ]
    if offenders:
        raise LeakageError(
            f"{where} received market-derived columns {offenders}. The stress score must be "
            "computed blind to returns, otherwise the predictive test is circular."
        )


# --------------------------------------------------------------------------- #
# per-call feature differencing
# --------------------------------------------------------------------------- #
def call_deltas(
    prepared: dict[str, float],
    qa: dict[str, float],
) -> tuple[dict[str, float], list[str]]:
    """Q&A minus prepared, for every feature present and finite in both.

    Returns the deltas and a list of warnings about what could not be computed.
    """
    warnings: list[str] = []
    deltas: dict[str, float] = {}

    for name, prior in PRIORS_BY_NAME.items():
        if name in _NEVER_SCORE:
            continue

        if prior.qa_only:
            # No prepared-remarks analogue exists, so take the Q&A value as is.
            v = qa.get(name)
            if v is None:
                continue
            if not np.isfinite(v):
                warnings.append(f"{name}: non-finite, skipped")
                continue
            deltas[name] = float(v)
            continue

        a, b = prepared.get(name), qa.get(name)
        if a is None or b is None:
            continue
        if not (np.isfinite(a) and np.isfinite(b)):
            warnings.append(f"{name}: non-finite in one section, skipped")
            continue
        deltas[name] = float(b) - float(a)

    missing_core = [f for f in COMPOSITE_FEATURES if f not in deltas]
    if missing_core:
        warnings.append(
            f"{len(missing_core)} of {len(COMPOSITE_FEATURES)} composite features "
            f"unavailable: {', '.join(missing_core[:6])}"
            + (" ..." if len(missing_core) > 6 else "")
        )
    return deltas, warnings


def merge_blocks(*blocks: FeatureBlock | dict[str, float] | None) -> dict[str, float]:
    """Flatten several feature sources into one name->value dict."""
    out: dict[str, float] = {}
    for b in blocks:
        if b is None:
            continue
        values = b.values if isinstance(b, FeatureBlock) else b
        for k, v in values.items():
            if v is not None and np.isfinite(v):
                out[k] = float(v)
    return out


# --------------------------------------------------------------------------- #
# panel scoring
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class PanelScores:
    """Composite and per-channel scores for a whole panel of calls."""

    scores: pd.DataFrame          # index call_id; composite + channel columns
    oriented_z: pd.DataFrame      # index call_id; one column per scored feature
    coverage: pd.Series           # per feature, share of calls with a value
    method: str
    n_calls: int
    notes: list[str]


def score_panel(
    deltas_by_call: dict[str, dict[str, float]],
    method: str = "equal",
    min_feature_coverage: float = 0.5,
    min_channel_features: int = 2,
    provenance: dict[str, str] | None = None,
    allow_mixed_provenance: bool = False,
) -> PanelScores:
    """Standardise feature deltas across calls and build the composite.

    method="equal" averages oriented z-scores within each channel, then averages
    the channels. method="pca" uses the first principal component of the same
    oriented matrix, sign-aligned to the equal-weight score so "higher means
    more stressed" still holds. PCA is fitted on features only.

    `provenance` maps call_id to its input path ("audio" or "transcript"). A
    panel that mixes paths is refused, because the two do not measure the same
    quantity; see `assert_single_provenance`.
    """
    if not deltas_by_call:
        raise ValueError("no calls to score")

    provenance_notes = assert_single_provenance(
        provenance, deltas_by_call.keys(), allow_mixed_provenance
    )

    all_deltas = pd.DataFrame.from_dict(deltas_by_call, orient="index")
    # Check BEFORE narrowing to known features. Filtering first would discard
    # any leaked return column as "unknown" and the guard could never fire -
    # which is exactly the silent failure it exists to prevent.
    assert_no_market_data(all_deltas, "score_panel")
    known_cols = [str(c) for c in all_deltas.columns if str(c) in PRIORS_BY_NAME]
    raw: pd.DataFrame = pd.DataFrame(all_deltas[known_cols])

    n_calls = len(raw)
    notes: list[str] = list(provenance_notes)
    if n_calls < 3:
        notes.append(
            f"only {n_calls} calls: z-scores across so few observations are not meaningful"
        )

    coverage: pd.Series = raw.notna().mean(axis=0)
    coverage_map = {str(k): float(v) for k, v in coverage.items()}
    # Drop features too sparse to standardise sensibly.
    keep = [c for c in known_cols if coverage_map[c] >= min_feature_coverage]
    dropped = sorted(set(known_cols) - set(keep))
    if dropped:
        notes.append(
            f"dropped {len(dropped)} feature(s) present in under "
            f"{min_feature_coverage:.0%} of calls: {', '.join(dropped[:8])}"
        )
    raw = pd.DataFrame(raw[keep])

    # Cross-sectional z-score, then apply the sign prior. A feature with no
    # variance across calls would divide by zero and produce inf, so it is
    # dropped rather than allowed to poison the composite.
    sd: pd.Series = raw.std(axis=0, ddof=1)
    sd_map = {str(k): float(v) for k, v in sd.items()}
    flat = [c for c in keep if not np.isfinite(sd_map[c]) or sd_map[c] == 0.0]
    if flat:
        notes.append(f"zero-variance feature(s) excluded: {', '.join(flat)}")
        keep = [c for c in keep if c not in set(flat)]
        raw = pd.DataFrame(raw[keep])
        sd = raw.std(axis=0, ddof=1)

    mu: pd.Series = raw.mean(axis=0)
    oriented: pd.DataFrame = (raw - mu) / sd
    for c in keep:
        oriented[c] = oriented[c] * PRIORS_BY_NAME[c].direction

    # Channel subscores use only features cleared for the composite.
    scored = [c for c in keep if PRIORS_BY_NAME[c].in_composite]
    if not scored:
        raise ValueError(
            "no composite-eligible feature survived coverage and variance filtering; "
            "cannot build a stress score"
        )

    channel_cols: dict[str, pd.Series] = {}
    for ch in CHANNELS:
        cols = [c for c in scored if PRIORS_BY_NAME[c].channel == ch]
        if len(cols) < min_channel_features:
            if cols:
                notes.append(
                    f"channel '{ch}' has only {len(cols)} usable feature(s) "
                    f"(needs {min_channel_features}); excluded from the composite"
                )
            continue
        # Prefixed because "timing" is also a manifest column (the call's
        # before_open/after_close flag). An unprefixed channel column collides
        # with it when scores are joined to returns.
        channel_cols[f"ch_{ch}"] = oriented[cols].mean(axis=1)

    if not channel_cols:
        raise ValueError("no channel had enough usable features to score")

    channels_df = pd.DataFrame(channel_cols)
    equal = channels_df.mean(axis=1)

    if method == "pca":
        composite = _pca_composite(pd.DataFrame(oriented[scored]), align_to=equal, notes=notes)
    elif method == "equal":
        composite = equal
    else:
        raise ValueError(f"unknown method {method!r}; use 'equal' or 'pca'")

    out = channels_df.copy()
    out.insert(0, "composite", composite)
    out["n_features_used"] = oriented[scored].notna().sum(axis=1)
    out.index.name = "call_id"

    notes.append(
        f"composite from {len(scored)} features across {len(channel_cols)} channel(s): "
        + ", ".join(
            # strip the "ch_" column prefix back to the channel's own name
            f"{key[3:]}({sum(1 for c in scored if PRIORS_BY_NAME[c].channel == key[3:])})"
            for key in channel_cols
        )
    )
    log.info("scored %d calls, method=%s, features=%d", n_calls, method, len(scored))
    return PanelScores(
        scores=out,
        oriented_z=oriented,
        coverage=coverage,
        method=method,
        n_calls=n_calls,
        notes=notes,
    )


def _pca_composite(
    oriented: pd.DataFrame, align_to: pd.Series, notes: list[str]
) -> pd.Series:
    """First principal component of the oriented feature matrix.

    Mean-imputes gaps before decomposition, which biases toward zero for calls
    with missing features - noted rather than hidden.
    """
    filled = oriented.fillna(oriented.mean())
    if filled.shape[0] <= filled.shape[1]:
        notes.append(
            f"PCA on {filled.shape[0]} calls x {filled.shape[1]} features is "
            "under-determined; the equal-weight composite is more trustworthy here"
        )
    x = filled.to_numpy(dtype=float)
    x = x - x.mean(axis=0, keepdims=True)
    try:
        _, s, vt = np.linalg.svd(x, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        notes.append(f"PCA failed ({exc}); fell back to the equal-weight composite")
        return align_to
    pc1 = x @ vt[0]
    var_share = float(s[0] ** 2 / np.sum(s**2)) if np.sum(s**2) > 0 else float("nan")
    notes.append(f"PC1 explains {var_share:.1%} of feature variance")
    # The sign of a principal component is arbitrary; pin it so that higher
    # still means more stressed.
    if np.corrcoef(pc1, align_to.to_numpy(dtype=float))[0, 1] < 0:
        pc1 = -pc1
    return pd.Series(pc1, index=oriented.index, name="composite")


def build_score(
    call_id: str,
    panel: PanelScores,
    raw_features: dict[str, float],
    baseline: str,
    n_qa: int,
    n_prepared: int,
    warnings: list[str],
) -> StressScore:
    """Package one call's panel result as a StressScore."""
    row = panel.scores.loc[call_id]
    components = {
        str(k): float(v)
        for k, v in row.items()
        if k != "composite" and isinstance(v, (int, float, np.floating))
    }
    return StressScore(
        call_id=call_id,
        composite=float(row["composite"]),
        components=components,
        raw_features=raw_features,
        baseline=baseline,
        n_qa_utterances=n_qa,
        n_prepared_utterances=n_prepared,
        warnings=warnings,
    )
