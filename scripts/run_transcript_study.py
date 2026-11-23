"""Run the full study over saved transcripts instead of audio.

Builds the manifest from the transcripts themselves (each carries its event
date) and from the earnings calendar (which supplies `timing`), then runs the
same three phases as the audio path: market-blind features, scoring, and only
then the join to returns.

    python scripts/run_transcript_study.py
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from callstress.collect import fetch_calendar
from callstress.config import Settings
from callstress.connectors import build_connectors
from callstress.eventstudy import (clustering_caveat, company_level_test,
                                   results_frame, run_tests)
from callstress.models import CallRecord, CallTiming
from callstress.pipeline import (
    analyze_transcript_call,
    compute_cars,
    default_windows,
    merge_scores_and_returns,
    results_to_frame,
)
from callstress.report import write_html_report
from callstress.stress import score_panel

TRANSCRIPTS = Path("data/transcripts")
OUT = Path("out_real")


def timing_for(ticker: str, call_date: date, cache: dict) -> tuple[CallTiming, str]:
    """Look up the release time for this call; fall back to the ticker's mode."""
    if ticker not in cache:
        try:
            cache[ticker] = fetch_calendar(ticker, limit=24)
        except Exception as exc:
            logging.warning("calendar lookup failed for %s: %s", ticker, exc)
            cache[ticker] = []
    entries = cache[ticker]

    for e in entries:
        if e.call_date == call_date:
            return e.timing, "yfinance_release_time"
    # No exact date match (the calendar and the transcript can disagree by a
    # day). Use the ticker's dominant pattern rather than guessing a default.
    if entries:
        modes = [e.timing for e in entries]
        best = max(set(modes), key=modes.count)
        return best, "yfinance_ticker_mode"
    return CallTiming.AFTER_CLOSE, "fallback_default"


def build_records() -> list[CallRecord]:
    records, cache = [], {}
    for p in sorted(TRANSCRIPTS.glob("*.json")):
        payload = json.loads(p.read_text(encoding="utf-8"))
        meta, event = payload.get("_meta", {}), payload.get("event", {})
        ticker = str(meta.get("ticker") or "").upper()
        ev_date = event.get("eventDate")
        if not ticker or not ev_date:
            logging.warning("skipping %s: missing ticker or eventDate", p.name)
            continue
        d = date.fromisoformat(str(ev_date))
        timing, source = timing_for(ticker, d, cache)
        records.append(
            CallRecord(
                call_id=p.stem,
                ticker=ticker,
                company=ticker,
                call_date=d,
                timing=timing,
                audio_path=None,
                fiscal_period=str(meta.get("eventKey") or ""),
                source_url=str(p),
            )
        )
        print(f"  {p.stem:20} {ticker:5} {d} {timing.value:12} ({source})")
    return records


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    settings = Settings.load()
    connectors = build_connectors(settings)

    print("manifest from transcripts + earnings calendar:")
    records = build_records()
    if len(records) < 3:
        print(f"only {len(records)} calls; need at least 3 to score a panel")
        return 1

    print("\nphase 1: features (market-blind)")
    results = []
    for i, rec in enumerate(records, 1):
        try:
            r = analyze_transcript_call(rec, rec.source_url or "", connectors, settings)
            results.append(r)
            print(f"  ({i}/{len(records)}) {rec.call_id:20} {len(r.deltas):3} deltas  "
                  f"ceo={r.attribution.ceo_name or 'aggregate'}")
        except Exception as exc:
            print(f"  ({i}/{len(records)}) {rec.call_id:20} FAILED {type(exc).__name__}: {exc}")

    deltas = {r.record.call_id: r.deltas for r in results if r.usable}
    provenance = {r.record.call_id: r.input_path for r in results if r.usable}
    if len(deltas) < 3:
        print(f"only {len(deltas)} usable calls")
        return 1
    results_to_frame(results).to_csv(OUT / "calls_diagnostics.csv")
    (OUT / "feature_deltas.json").write_text(json.dumps(deltas, indent=2), encoding="utf-8")

    print(f"\nphase 3a: scoring {len(deltas)} calls (still no market data)")
    panel = score_panel(deltas, provenance=provenance)
    panel.scores.to_csv(OUT / "stress_scores.csv")
    for n in panel.notes:
        print("  note:", n)
    print(panel.scores.round(3).to_string())

    print("\nphase 2: abnormal returns")
    usable = [r.record for r in results if r.usable]
    cars = compute_cars(usable, connectors, settings)
    cars.to_csv(OUT / "returns.csv")

    print("\nphase 3b: did it predict?")
    merged = merge_scores_and_returns(panel.scores, cars)
    merged.to_csv(OUT / "merged.csv")
    summary = run_tests(
        merged,
        windows=default_windows(settings),
        seed=settings.random_seed,
        min_calls=settings.min_calls_for_inference,
        n_permutations=4000,
    )
    frame = results_frame(summary)
    if frame.empty:
        print("no window had enough calls to test")
        return 1
    frame.to_csv(OUT / "test_results.csv", index=False)
    print(frame.to_string(index=False))

    # The verdict and its caveats are the only outputs that were never saved,
    # so anything reading this run afterwards (the platform API) had to guess
    # at them from the test table. Write them down instead: a reconstructed
    # verdict can only ever be a weaker version of the one actually reached.
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "verdict": summary.verdict(),
                "caveats": list(summary.caveats),
                "n_calls": summary.n_calls,
                "n_tests": summary.n_tests,
                "min_calls_required": summary.min_calls_required,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    caveat = clustering_caveat(merged)
    if caveat:
        print(f"\nclustering: {caveat}")
        for w in [c for c in merged.columns if c.startswith("car_")]:
            r = company_level_test(merged, car_col=w, n_permutations=10_000)
            if "error" not in r:
                print(f"  company-level {w:10} rho={r['spearman_rho']:+.3f} "
                      f"perm_p={r['permutation_p']:.3f} (n={r['n_companies']})")
    print(f"\nverdict: {summary.verdict()}")

    path = write_html_report(OUT / "report.html", summary, frame, merged, panel, settings)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
