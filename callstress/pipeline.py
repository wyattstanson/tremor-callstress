"""Orchestration: audio in, stress scores and a predictive test out.

The deliberate shape of this module is a hard wall between two phases.

    PHASE 1  analyze_call() -> features        touches NO market data
    PHASE 2  compute_cars() -> abnormal returns
    PHASE 3  score_panel() then run_tests()    scores first, then compares

Phase 1 never imports or receives a price. Phase 3 scores the panel before any
CAR is joined, and stress.assert_no_market_data() enforces it. So the predictive
test is out-of-sample by construction rather than by good intentions: there is
no code path by which a return could influence a score.
"""
from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import pandas as pd

from callstress.config import Settings
from callstress.connectors import Connectors
from callstress.diarize import (
    Attribution,
    SectionSplit,
    assign_sections,
    attribute_prepared,
    attribute_turns,
    extract_roster,
    identify_ceo,
    pitch_consistency_warning,
    select_spans,
    select_utterances,
)
from callstress.eventstudy import (
    EventStudyError,
    cumulative_abnormal_return,
    fit_market_model,
    resolve_event_day,
    to_returns,
    window_slice,
)
from callstress.linguistic import extract_linguistic_features
from callstress.models import CallRecord, CallTiming, Section
from callstress.stress import call_deltas, merge_blocks

log = logging.getLogger(__name__)

# Calendar days of history to pull so the estimation window (-150..-30 trading
# days) and the event window both fit, with slack for holidays.
_HISTORY_DAYS = 420
_FORWARD_DAYS = 45


# --------------------------------------------------------------------------- #
# manifest
# --------------------------------------------------------------------------- #
_REQUIRED_COLUMNS = {"call_id", "ticker", "call_date", "timing"}


def load_manifest(path: str | Path) -> list[CallRecord]:
    """Read the call manifest CSV.

    Required columns: call_id, ticker, call_date (YYYY-MM-DD), timing
    (before_open | after_close | intraday).
    Optional: company, audio_path, ceo_name, fiscal_period, source_url.

    `timing` is required rather than defaulted. A default would silently decide
    which trading day counts as the event, and guessing wrong turns a
    look-ahead bug into a result that looks like prediction.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"manifest not found: {p}")

    with open(p, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"manifest {p} has no data rows")

    missing = _REQUIRED_COLUMNS - set(rows[0])
    if missing:
        raise ValueError(
            f"manifest {p} is missing required column(s): {sorted(missing)}. "
            f"Required: {sorted(_REQUIRED_COLUMNS)}"
        )

    records: list[CallRecord] = []
    seen: set[str] = set()
    for i, row in enumerate(rows, start=2):
        cid = (row.get("call_id") or "").strip()
        if not cid:
            raise ValueError(f"{p} line {i}: call_id is empty")
        if cid in seen:
            raise ValueError(f"{p} line {i}: duplicate call_id {cid!r}")
        seen.add(cid)

        raw_timing = (row.get("timing") or "").strip().lower()
        try:
            timing = CallTiming(raw_timing)
        except ValueError as exc:
            raise ValueError(
                f"{p} line {i}: timing={raw_timing!r} is not one of "
                f"{[t.value for t in CallTiming]}"
            ) from exc

        try:
            call_date = date.fromisoformat((row.get("call_date") or "").strip())
        except ValueError as exc:
            raise ValueError(
                f"{p} line {i}: call_date={row.get('call_date')!r} is not YYYY-MM-DD"
            ) from exc

        records.append(
            CallRecord(
                call_id=cid,
                ticker=(row.get("ticker") or "").strip().upper(),
                company=(row.get("company") or "").strip() or cid,
                call_date=call_date,
                timing=timing,
                audio_path=(row.get("audio_path") or "").strip() or None,
                ceo_name=(row.get("ceo_name") or "").strip() or None,
                fiscal_period=(row.get("fiscal_period") or "").strip() or None,
                source_url=(row.get("source_url") or "").strip() or None,
            )
        )
    log.info("loaded %d call(s) from %s", len(records), p)
    return records


# --------------------------------------------------------------------------- #
# phase 1: features, blind to the market
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class CallResult:
    """Per-call feature extraction output."""

    record: CallRecord
    prepared: dict[str, float]
    qa: dict[str, float]
    deltas: dict[str, float]
    split: SectionSplit
    attribution: Attribution
    n_prepared: int
    n_qa: int
    input_path: Literal["audio", "transcript"]
    transcript_model: str = ""
    duration_s: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        """Whether this call produced enough to score.

        The section boundary has to be one we actually found. When no operator
        cue matches, `find_section_split` falls back to a positional guess at
        40% of the call and says so with confidence="low"; differencing across
        a boundary nobody located puts scripted remarks on the Q&A side and
        spontaneous answers on the baseline, which is noise wearing the shape
        of a measurement. Such a call is reported with its warning rather than
        scored.
        """
        return (
            bool(self.deltas)
            and self.n_qa > 0
            and self.n_prepared > 0
            and self.split.confidence == "high"
        )


def analyze_call(
    record: CallRecord, connectors: Connectors, settings: Settings
) -> CallResult:
    """Extract every feature for one call. Never touches prices."""
    if not record.audio_path:
        raise ValueError(f"{record.call_id}: no audio_path in the manifest")

    log.info("[%s] loading audio", record.call_id)
    clip = connectors.audio.load(record.audio_path)

    log.info("[%s] transcribing (%.0f min of audio)", record.call_id, clip.duration / 60)
    transcript = connectors.asr.transcribe(clip)

    # --- structure ---
    split = assign_sections(transcript)
    roster = extract_roster(transcript)
    ceo = identify_ceo(roster, record.ceo_name)
    attribution = attribute_turns(transcript, roster, ceo)
    # Both sections need a speaker, not just Q&A. Without this the prepared
    # baseline holds every voice on the call and the within-call difference is
    # taken across two different speaker populations.
    _, prepared_warnings = attribute_prepared(transcript, roster, ceo)

    warnings: list[str] = list(attribution.warnings) + prepared_warnings
    if split.confidence != "high":
        warnings.append(f"section split confidence={split.confidence}: {split.note}")

    prepared_utts = select_utterances(transcript, attribution, Section.PREPARED)
    qa_utts = select_utterances(transcript, attribution, Section.QA)
    prepared_spans = select_spans(transcript, attribution, Section.PREPARED)
    qa_spans = select_spans(transcript, attribution, Section.QA)

    if not prepared_spans or not qa_spans:
        warnings.append(
            f"missing a section (prepared={len(prepared_spans)} spans, "
            f"qa={len(qa_spans)} spans); this call cannot be differenced"
        )
        return CallResult(
            record=record,
            prepared={},
            qa={},
            deltas={},
            split=split,
            attribution=attribution,
            n_prepared=len(prepared_utts),
            input_path="audio",
            n_qa=len(qa_utts),
            transcript_model=transcript.model,
            duration_s=clip.duration,
            warnings=warnings,
        )

    # --- acoustics: baseline first, so both sections share a pitch reference ---
    log.info("[%s] acoustics: prepared (%d spans)", record.call_id, len(prepared_spans))
    prep_ac = connectors.acoustic.extract(clip, prepared_spans)
    reference_hz = prep_ac.values.get("f0_median_hz")

    log.info("[%s] acoustics: Q&A (%d spans)", record.call_id, len(qa_spans))
    qa_ac = connectors.acoustic.extract(clip, qa_spans, reference_hz=reference_hz)

    if (w := pitch_consistency_warning(reference_hz, qa_ac.values.get("f0_median_hz"))):
        warnings.append(w)

    # --- timing from word stamps ---
    # One group per utterance, never a flat list: gaps must not be measured
    # across the analyst questions sitting between two management answers.
    prep_timing = connectors.acoustic.timing_features(
        [u.words for u in prepared_utts], settings.pause_threshold_s
    )
    qa_timing = connectors.acoustic.timing_features(
        [u.words for u in qa_utts], settings.pause_threshold_s
    )

    # --- language and tone ---
    prep_ling = extract_linguistic_features(prepared_utts)
    qa_ling = extract_linguistic_features(qa_utts)
    log.info("[%s] FinBERT scoring", record.call_id)
    prep_sent = connectors.text.score(prepared_utts)
    qa_sent = connectors.text.score(qa_utts)

    prepared = merge_blocks(prep_ac, prep_timing, prep_ling, prep_sent)
    qa = merge_blocks(qa_ac, qa_timing, qa_ling, qa_sent)
    deltas, delta_warnings = call_deltas(prepared, qa)
    warnings.extend(delta_warnings)

    for block in (prep_ac, qa_ac, prep_ling, qa_ling):
        if block.notes and "no " in block.notes[:4]:
            warnings.append(f"{block.kind}: {block.notes}")

    log.info(
        "[%s] %d feature deltas from %d prepared / %d Q&A utterances",
        record.call_id,
        len(deltas),
        len(prepared_utts),
        len(qa_utts),
    )
    return CallResult(
        record=record,
        prepared=prepared,
        qa=qa,
        deltas=deltas,
        split=split,
        attribution=attribution,
        n_prepared=len(prepared_utts),
        input_path="audio",
        n_qa=len(qa_utts),
        transcript_model=transcript.model,
        duration_s=clip.duration,
        warnings=warnings,
    )


def analyze_transcript_call(
    record: CallRecord,
    transcript_path: str | Path,
    connectors: Connectors,
    settings: Settings,
) -> CallResult:
    """Phase 1 from a speaker-attributed transcript instead of audio.

    The structure is read from the transcript rather than inferred, so the
    attribution risk that dogs the audio path disappears: the CEO is named and
    the Q&A boundary is a timestamp. What is missing is the waveform, so the
    acoustic channel is absent and timing is paragraph-level. The scorer sees
    fewer features and says so, rather than being handed zeros.
    """
    from callstress.transcript_source import (
        abridgement_warning,
        answer_latency_features,
        load_transcript,
        paragraph_timing_features,
    )

    tc = load_transcript(transcript_path)
    warnings: list[str] = list(tc.warnings)
    warnings.append(
        "transcript source: no audio, so the acoustic channel "
        f"(pitch, jitter, HNR) is unavailable. Channels: {', '.join(tc.available_channels)}"
    )

    t = tc.transcript
    ceo = tc.attribution.ceo_name
    if ceo:
        prepared_utts = [
            u for u in t.utterances if u.section is Section.PREPARED and u.speaker == ceo
        ]
        qa_utts = [u for u in t.utterances if u.is_answer and u.speaker == ceo]
    else:
        skip = {"operator", "analyst"}
        prepared_utts = [
            u for u in t.utterances if u.section is Section.PREPARED and u.speaker not in skip
        ]
        qa_utts = [u for u in t.utterances if u.is_answer]

    split = SectionSplit(
        qa_start_index=None,
        qa_start_time=tc.qa_start_s,
        end_index=None,
        confidence="high" if tc.qa_start_s is not None else "none",
        matched_cue="transcript section boundary",
        note=f"Q&A boundary given by the transcript at {tc.qa_start_s}s",
    )

    if not prepared_utts or not qa_utts:
        if ceo and not prepared_utts and qa_utts:
            # A real and recurring pattern, not a parsing failure: at some
            # companies the CFO delivers the entire prepared statement and the
            # CEO appears only in Q&A. JPMorgan is the clearest case, where
            # Jeremy Barnum presents and Jamie Dimon only answers questions.
            # The within-call design needs the same person in both sections, so
            # there is no baseline to difference against and the call is
            # excluded rather than silently compared against another speaker.
            # `u.speaker` is None on any prepared turn the source left
            # unattributed, and sorted() raises TypeError comparing None to a
            # string. It has never fired because every transcript so far names
            # its prepared speakers, but it would crash exactly on the calls
            # this branch exists to explain.
            others = sorted(
                {
                    u.speaker
                    for u in t.utterances
                    if u.section is Section.PREPARED
                    and u.speaker
                    and u.speaker not in {"operator", "analyst"}
                }
            )
            warnings.append(
                f"{ceo} delivered no prepared remarks on this call ({len(qa_utts)} Q&A "
                f"answers, prepared remarks by {', '.join(others) or 'nobody'}). "
                "The within-call baseline needs the same speaker in both sections, "
                "so this call is excluded rather than differenced across speakers."
            )
        else:
            warnings.append(
                f"missing a section (prepared={len(prepared_utts)}, qa={len(qa_utts)}); "
                "this call cannot be differenced"
            )
        return CallResult(
            record=record,
            prepared={},
            qa={},
            deltas={},
            split=split,
            attribution=tc.attribution,
            n_prepared=len(prepared_utts),
            input_path="transcript",
            n_qa=len(qa_utts),
            transcript_model=t.model,
            duration_s=tc.duration_s,
            warnings=warnings,
        )

    # Refuse to difference a call whose scripted section was summarised by the
    # publisher rather than transcribed; see abridgement_warning.
    abridged = abridgement_warning(
        sum(len(u.text.split()) for u in prepared_utts),
        sum(len(u.text.split()) for u in qa_utts),
    )
    if abridged:
        warnings.append(abridged)
        return CallResult(
            record=record, prepared={}, qa={}, deltas={}, split=split,
            attribution=tc.attribution, n_prepared=len(prepared_utts),
            input_path="transcript",
            n_qa=len(qa_utts), transcript_model=t.model,
            duration_s=tc.duration_s, warnings=warnings,
        )

    prepared = merge_blocks(
        extract_linguistic_features(prepared_utts),
        paragraph_timing_features(prepared_utts),
        connectors.text.score(prepared_utts),
    )
    qa = merge_blocks(
        extract_linguistic_features(qa_utts),
        paragraph_timing_features(qa_utts),
        answer_latency_features(t),
        connectors.text.score(qa_utts),
    )
    deltas, delta_warnings = call_deltas(prepared, qa)
    warnings.extend(delta_warnings)

    log.info(
        "[%s] transcript: %d deltas from %d prepared / %d Q&A paragraphs (ceo=%s)",
        record.call_id,
        len(deltas),
        len(prepared_utts),
        len(qa_utts),
        ceo,
    )
    return CallResult(
        record=record,
        prepared=prepared,
        qa=qa,
        deltas=deltas,
        split=split,
        attribution=tc.attribution,
        n_prepared=len(prepared_utts),
        input_path="transcript",
        n_qa=len(qa_utts),
        transcript_model=t.model,
        duration_s=tc.duration_s,
        warnings=warnings,
    )


# --------------------------------------------------------------------------- #
# phase 2: abnormal returns
# --------------------------------------------------------------------------- #
def compute_cars(
    records: list[CallRecord],
    connectors: Connectors,
    settings: Settings,
    windows: dict[str, tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """Market-model CARs for each call over each window.

    One row per call; columns car_<label>, plus beta and diagnostics. Calls whose
    price history cannot support a window get NaN for that window and a reason
    in the `error` column, rather than being silently dropped.
    """
    windows = windows or default_windows(settings)
    rows: list[dict[str, object]] = []

    # Benchmark covers the union of every call's range, fetched once.
    span_start = min(r.call_date for r in records) - timedelta(days=_HISTORY_DAYS)
    span_end = max(r.call_date for r in records) + timedelta(days=_FORWARD_DAYS)
    today = date.today()
    span_end = min(span_end, today)

    log.info("fetching benchmark %s %s..%s", settings.benchmark, span_start, span_end)
    bench_closes = connectors.market.daily_closes(
        settings.benchmark, span_start.isoformat(), span_end.isoformat()
    )
    bench_returns = to_returns(bench_closes)
    trading_days = pd.DatetimeIndex(bench_closes.index)

    for rec in records:
        row: dict[str, object] = {
            "call_id": rec.call_id,
            "ticker": rec.ticker,
            "call_date": rec.call_date.isoformat(),
            "timing": rec.timing.value,
        }
        try:
            closes = connectors.market.daily_closes(
                rec.ticker,
                (rec.call_date - timedelta(days=_HISTORY_DAYS)).isoformat(),
                min(rec.call_date + timedelta(days=_FORWARD_DAYS), today).isoformat(),
            )
            stock_returns = to_returns(closes)
            event_day = resolve_event_day(rec.call_date, rec.timing, trading_days)
            row["event_day"] = event_day.date().isoformat()

            # Beta from data strictly before the event window.
            est_days = window_slice(trading_days, event_day, settings.estimation_window)
            model = fit_market_model(
                stock_returns.reindex(est_days).dropna(),
                bench_returns.reindex(est_days).dropna(),
                min_days=settings.min_estimation_days,
            )
            row |= {
                "beta": round(model.beta, 4),
                "alpha": round(model.alpha, 6),
                "model_r2": round(model.r_squared, 4),
                "n_estimation_days": model.n_days,
            }

            for label, win in windows.items():
                try:
                    days = window_slice(trading_days, event_day, win)
                    car, raw, bench = cumulative_abnormal_return(
                        stock_returns, bench_returns, model, days
                    )
                    row[f"car_{label}"] = car
                    row[f"raw_{label}"] = raw
                    row[f"bench_{label}"] = bench
                except EventStudyError as exc:
                    row[f"car_{label}"] = None
                    log.warning("[%s] window %s unavailable: %s", rec.call_id, label, exc)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            log.warning("[%s] returns unavailable: %s", rec.call_id, exc)

        rows.append(row)

    df = pd.DataFrame(rows).set_index("call_id")
    ok = int(df.filter(like="car_").notna().any(axis=1).sum())
    log.info("computed returns for %d of %d calls", ok, len(records))
    return df


def default_windows(settings: Settings) -> dict[str, tuple[int, int]]:
    """Named event windows, including the pre-event placebo.

    Labels become column names (car_0_0, car_pre, ...), so they stay filesystem
    and DataFrame friendly.
    """
    out = {f"{a}_{b}".replace("-", "m"): (a, b) for a, b in settings.event_windows}
    out["pre"] = settings.placebo_window
    return out


# --------------------------------------------------------------------------- #
# assembly
# --------------------------------------------------------------------------- #
def results_to_frame(results: list[CallResult]) -> pd.DataFrame:
    """Per-call diagnostics table (no features, no returns)."""
    return pd.DataFrame(
        [
            {
                "call_id": r.record.call_id,
                "ticker": r.record.ticker,
                "company": r.record.company,
                "call_date": r.record.call_date.isoformat(),
                "timing": r.record.timing.value,
                "duration_min": round(r.duration_s / 60, 1),
                "input_path": r.input_path,
                "asr_model": r.transcript_model,
                "split_confidence": r.split.confidence,
                "attribution": r.attribution.method,
                "ceo": r.attribution.ceo_name or "",
                "n_prepared": r.n_prepared,
                "n_qa": r.n_qa,
                "n_deltas": len(r.deltas),
                "usable": r.usable,
                "warnings": " | ".join(r.warnings),
            }
            for r in results
        ]
    ).set_index("call_id")


def merge_scores_and_returns(
    scores: pd.DataFrame, cars: pd.DataFrame
) -> pd.DataFrame:
    """Join scores to returns. This is the first point the two ever meet."""
    merged = scores.join(cars, how="inner")
    log.info("merged %d calls with both a score and returns", len(merged))
    return merged
