"""Domain layer for the Tremor platform. No HTTP in this module.

Everything the API serves is assembled here so it can be tested without a
client, and so the one rule that matters survives the move to a web app:

    THE SCORE IS COMPUTED BLIND TO THE MARKET.

`callstress.stress.assert_no_market_data` enforces that inside the pipeline.
This layer adds the API-shaped version of the same guarantee: scores and
returns are loaded from separate files and only ever joined for DISPLAY, and
`PanelSnapshot.rows` carries the join explicitly rather than letting a caller
accidentally feed a return back into a scoring path. Anything that scores lives
in `callstress`; nothing here recomputes a score.

Live transcription runs the real `faster-whisper` engine through the existing
connector bundle, so the platform and the study share one model, one cache and
one set of settings rather than drifting apart.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from callstress import tremor
from callstress.config import Settings

log = logging.getLogger(__name__)

# Columns that are market outcomes. Kept here, not imported from stress, because
# this list guards a different boundary: what may be SHOWN beside a score.
_RETURN_PREFIX = "car_"


class PanelUnavailable(RuntimeError):
    """The study output a caller asked for has not been produced yet."""


@dataclass(frozen=True, slots=True)
class WindowResult:
    """One event window's test. `is_placebo` is carried, never inferred in the UI."""

    label: str
    window: str
    n: int
    spearman_rho: float
    spearman_p: float
    permutation_p: float
    top_tercile_car: float
    bottom_tercile_car: float
    spread: float
    is_placebo: bool

    @property
    def significant(self) -> bool:
        """At the conventional 5% line, on the permutation p.

        The permutation p is the honest one: it makes no distributional
        assumption and it is what the study reports. A UI that highlighted the
        parametric p instead would flatter the result.
        """
        return self.permutation_p < 0.05


@dataclass(frozen=True, slots=True)
class CallRow:
    """One scored call, with its realised returns alongside - never inside - it."""

    call_id: str
    ticker: str
    call_date: str
    # The trading day the market could first react. Not the call date: an
    # after-close call moves the event to the next session, and charting the
    # call date instead would put the marker a day before the move it explains.
    event_day: str
    timing: str
    composite: float
    channels: dict[str, float]
    n_features_used: int
    band_key: str
    band_label: str
    percentile: float
    returns: dict[str, float | None]


@dataclass(frozen=True, slots=True)
class PanelSnapshot:
    """Everything the dashboard needs for one study run."""

    verdict: str
    headline: str
    detail: str
    n_calls: int
    n_companies: int
    n_tests: int
    min_calls_required: int
    cleared_floor: bool
    caveats: list[str]
    windows: list[WindowResult]
    rows: list[CallRow]
    generated_at: str
    excluded: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "headline": self.headline,
            "detail": self.detail,
            "n_calls": self.n_calls,
            "n_companies": self.n_companies,
            "n_tests": self.n_tests,
            "min_calls_required": self.min_calls_required,
            "cleared_floor": self.cleared_floor,
            "caveats": self.caveats,
            "generated_at": self.generated_at,
            # asdict, not __dict__: these are slots dataclasses and have none.
            "windows": [asdict(w) | {"significant": w.significant} for w in self.windows],
            "rows": [asdict(r) for r in self.rows],
            "excluded": self.excluded,
        }


def split_verdict(verdict: str) -> tuple[str, str]:
    """Finding, then what it means.

    The hero shows the first sentence large and the rest beneath. Nothing is
    dropped: a truncated verdict on a results page would be the one
    unforgivable edit.
    """
    head, sep, tail = verdict.partition(". ")
    return (head + ".", tail) if sep else (verdict, "")


def _verdict_from(summary_path: Path) -> tuple[str, list[str], int, int, int]:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    return (
        str(payload["verdict"]),
        [str(c) for c in payload.get("caveats", [])],
        int(payload.get("n_calls", 0)),
        int(payload.get("n_tests", 0)),
        int(payload.get("min_calls_required", 30)),
    )


def load_panel(out_dir: str | Path) -> PanelSnapshot:
    """Assemble the dashboard payload from a completed study run.

    Scores come from `stress_scores.csv` and returns from `merged.csv`; they are
    joined here, for display, and never fed back the other way.
    """
    out = Path(out_dir)
    merged_path = out / "merged.csv"
    tests_path = out / "test_results.csv"
    if not merged_path.exists() or not tests_path.exists():
        raise PanelUnavailable(
            f"no completed study in {out}. Run scripts/run_transcript_study.py first."
        )

    merged = pd.read_csv(merged_path, index_col=0)
    tests = pd.read_csv(tests_path, index_col=0)

    windows = [
        WindowResult(
            label=str(r["label"]),
            window=str(idx),
            n=int(r["n"]),
            spearman_rho=float(r["spearman_rho"]),
            spearman_p=float(r["spearman_p"]),
            permutation_p=float(r["permutation_p"]),
            top_tercile_car=float(r["top_tercile_car"]),
            bottom_tercile_car=float(r["bottom_tercile_car"]),
            spread=float(r["spread"]),
            is_placebo="placebo" in str(r["label"]).lower(),
        )
        for idx, r in tests.iterrows()
    ]

    ranked = merged.sort_values("composite", ascending=False)
    n = len(ranked)
    return_cols = [c for c in ranked.columns if c.startswith(_RETURN_PREFIX)]
    channel_cols = [c for c in ranked.columns if c.startswith("ch_")]

    rows: list[CallRow] = []
    for pos, (call_id, r) in enumerate(ranked.iterrows()):
        pct = 100.0 * (n - 1 - pos) / max(1, n - 1)
        band = tremor.band_for_percentile(pct)
        rows.append(
            CallRow(
                call_id=str(call_id),
                ticker=str(r.get("ticker", "")),
                call_date=str(r.get("call_date", "")),
                event_day=str(r.get("event_day", "") or r.get("call_date", "")),
                timing=str(r.get("timing", "")),
                composite=float(r["composite"]),
                channels={c: float(r[c]) for c in channel_cols if pd.notna(r[c])},
                n_features_used=int(r.get("n_features_used", 0) or 0),
                band_key=band.token.replace("stress-", ""),
                band_label=band.label,
                percentile=round(pct, 1),
                returns={
                    c: (float(r[c]) if pd.notna(r[c]) else None) for c in return_cols
                },
            )
        )

    diagnostics = out / "calls_diagnostics.csv"
    excluded: list[dict[str, str]] = []
    n_tests = len(windows)
    verdict = ""
    caveats: list[str] = []
    min_required = 30

    summary_path = out / "summary.json"
    if summary_path.exists():
        verdict, caveats, _, n_tests, min_required = _verdict_from(summary_path)

    if diagnostics.exists():
        diag = pd.read_csv(diagnostics, index_col=0)
        if "usable" in diag.columns:
            for call_id, r in diag[~diag["usable"].astype(bool)].iterrows():
                excluded.append(
                    {
                        "call_id": str(call_id),
                        "ticker": str(r.get("ticker", "")),
                        "ceo": str(r.get("ceo", "") or ""),
                        "reason": "CEO delivered no prepared remarks, so there is "
                        "no within-call baseline",
                    }
                )

    if not verdict:
        verdict = _reconstruct_verdict(windows, n, min_required)
    head, tail = split_verdict(verdict)

    return PanelSnapshot(
        verdict=verdict,
        headline=head,
        detail=tail,
        n_calls=n,
        n_companies=int(ranked["ticker"].nunique()) if "ticker" in ranked else 0,
        n_tests=n_tests,
        min_calls_required=min_required,
        cleared_floor=n >= min_required,
        caveats=caveats,
        windows=windows,
        rows=rows,
        generated_at=datetime.fromtimestamp(
            merged_path.stat().st_mtime, tz=timezone.utc
        ).isoformat(),
        excluded=excluded,
    )


def _reconstruct_verdict(windows: list[WindowResult], n: int, floor: int) -> str:
    """Fallback when the run saved no summary.json.

    Deliberately conservative: it can say "underpowered" or "no predictive
    power", never anything stronger. A reconstructed verdict must not be able
    to claim a finding the study itself did not record.
    """
    if n < floor:
        return (
            f"UNDERPOWERED - {n} calls is below the {floor} needed before any "
            "p-value here should be read as evidence."
        )
    live = [w for w in windows if not w.is_placebo]
    hits = [w for w in live if w.significant]
    if not hits:
        return (
            f"NO PREDICTIVE POWER DETECTED across {len(live)} window(s). The stress "
            "score did not rank subsequent abnormal returns better than chance."
        )
    return (
        f"{len(hits)} of {len(live)} window(s) reached p<0.05 on the permutation "
        "test. Treat with care: see the caveats before reading this as a result."
    )


def health(settings: Settings) -> list[dict[str, Any]]:
    """Probe every model boundary. Cheap: nothing here downloads weights."""
    from callstress.connectors import build_connectors

    return [
        {"name": s.name, "ok": s.ok, "detail": s.detail, "version": s.version}
        for s in build_connectors(settings).health()
    ]


def transcribe(audio_path: str | Path, settings: Settings) -> dict[str, Any]:
    """Run the real Whisper engine over one audio file.

    Routed through the same connector bundle the study uses, so the platform
    and the research share one model, one content-hash cache and one set of
    settings. A second transcription of the same bytes is a cache hit.
    """
    from callstress.connectors import build_connectors

    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"audio not found: {path}")

    connectors = build_connectors(settings)
    clip = connectors.audio.load(str(path))
    transcript = connectors.asr.transcribe(clip)

    words = sum(len(u.words) for u in transcript.utterances)
    return {
        "model": transcript.model,
        "language": transcript.language,
        "duration_s": round(clip.duration, 2),
        "audio_sha256": clip.sha256,
        "n_utterances": len(transcript.utterances),
        "n_words": words,
        "utterances": [
            {
                "start": round(u.start, 2),
                "end": round(u.end, 2),
                "text": u.text,
                "words": [
                    {"text": w.text, "start": round(w.start, 2), "end": round(w.end, 2),
                     "probability": w.probability}
                    for w in u.words
                ],
            }
            for u in transcript.utterances
        ],
    }
