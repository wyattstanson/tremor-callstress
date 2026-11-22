"""Command line interface.

    callstress doctor                     check every connector
    callstress analyze --manifest X.csv   phase 1: features (no market data)
    callstress returns  --manifest X.csv  phase 2: abnormal returns
    callstress study    --manifest X.csv  all phases, then the predictive test
    callstress priors                     print the feature prior table

`study` runs the phases in order and keeps the wall between them: scores are
built and written before any return is joined.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from callstress.config import ConfigError, Settings
from callstress.connectors import build_connectors
from callstress.eventstudy import results_frame, run_tests
from callstress.pipeline import (
    analyze_call,
    compute_cars,
    default_windows,
    load_manifest,
    merge_scores_and_returns,
    results_to_frame,
)
from callstress.stress import FEATURE_PRIORS, score_panel

app = typer.Typer(add_completion=False, help=__doc__)
console = Console()


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)-28s %(message)s",
        datefmt="%H:%M:%S",
    )


def _load_settings() -> Settings:
    try:
        return Settings.load()
    except ConfigError as exc:
        console.print(f"[red]configuration error:[/red] {exc}")
        raise typer.Exit(2) from exc


@app.command()
def doctor(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    """Check that every connector can run, without downloading models."""
    _setup_logging(verbose)
    settings = _load_settings()
    connectors = build_connectors(settings)

    console.print("\n[bold]connectors[/bold]")
    ok = True
    for status in connectors.health():
        colour = "green" if status.ok else "red"
        console.print(f"  [{colour}]{status.line()}[/{colour}]")
        ok &= status.ok

    if settings.warnings:
        console.print("\n[bold yellow]configuration warnings[/bold yellow]")
        for w in settings.warnings:
            console.print(f"  - {w}")

    console.print(
        f"\nwhisper={settings.whisper_model} finbert={settings.finbert_model} "
        f"benchmark={settings.benchmark} cache={settings.cache_dir}"
    )
    if not ok:
        console.print("\n[red]some connectors are unavailable[/red]")
        raise typer.Exit(1)
    console.print("\n[green]all connectors ready[/green]")


@app.command()
def priors() -> None:
    """Print the feature prior table: direction, channel and rationale."""
    table = Table(title="stress feature priors", show_lines=False)
    table.add_column("feature")
    table.add_column("channel")
    table.add_column("dir", justify="center")
    table.add_column("scored", justify="center")
    table.add_column("rationale", overflow="fold")
    for p in FEATURE_PRIORS:
        table.add_row(
            p.name,
            p.channel,
            "+" if p.direction > 0 else "-",
            "[green]yes[/green]" if p.in_composite else "[dim]no[/dim]",
            p.rationale,
        )
    console.print(table)
    n = sum(1 for p in FEATURE_PRIORS if p.in_composite)
    console.print(
        f"\n{n} of {len(FEATURE_PRIORS)} features vote in the composite. "
        "Weights are equal within channel and across channels, fixed in advance, "
        "never fitted on returns."
    )


@app.command()
def analyze(
    manifest: Path = typer.Option(..., "--manifest", "-m", help="calls CSV"),
    out: Path = typer.Option(Path("out"), "--out", "-o"),
    verbose: bool = typer.Option(True, "--verbose/--quiet", "-v"),
) -> None:
    """Phase 1: extract features for every call. Touches no market data."""
    _setup_logging(verbose)
    settings = _load_settings()
    connectors = build_connectors(settings)
    records = load_manifest(manifest)
    out.mkdir(parents=True, exist_ok=True)

    results = []
    for i, rec in enumerate(records, start=1):
        console.print(f"[dim]({i}/{len(records)})[/dim] {rec.call_id} {rec.ticker}")
        try:
            results.append(analyze_call(rec, connectors, settings))
        except Exception as exc:
            console.print(f"  [red]failed:[/red] {type(exc).__name__}: {exc}")

    if not results:
        console.print("[red]no call produced features[/red]")
        raise typer.Exit(1)

    diag = results_to_frame(results)
    diag.to_csv(out / "calls_diagnostics.csv")
    deltas = {r.record.call_id: r.deltas for r in results if r.usable}
    (out / "feature_deltas.json").write_text(json.dumps(deltas, indent=2), encoding="utf-8")

    console.print(f"\n{len(deltas)} of {len(records)} call(s) usable")
    console.print(f"wrote {out / 'calls_diagnostics.csv'} and {out / 'feature_deltas.json'}")
    _print_warnings(results)


@app.command()
def returns(
    manifest: Path = typer.Option(..., "--manifest", "-m"),
    out: Path = typer.Option(Path("out"), "--out", "-o"),
    verbose: bool = typer.Option(True, "--verbose/--quiet", "-v"),
) -> None:
    """Phase 2: market-model abnormal returns around each call."""
    _setup_logging(verbose)
    settings = _load_settings()
    connectors = build_connectors(settings)
    records = load_manifest(manifest)
    out.mkdir(parents=True, exist_ok=True)

    cars = compute_cars(records, connectors, settings)
    cars.to_csv(out / "returns.csv")
    console.print(cars.to_string(max_cols=12))
    console.print(f"\nwrote {out / 'returns.csv'}")


@app.command()
def study(
    manifest: Path = typer.Option(..., "--manifest", "-m"),
    out: Path = typer.Option(Path("out"), "--out", "-o"),
    method: str = typer.Option("equal", "--method", help="equal | pca"),
    permutations: int = typer.Option(10_000, "--permutations"),
    verbose: bool = typer.Option(True, "--verbose/--quiet", "-v"),
) -> None:
    """Everything: features, scores, returns, then the predictive test."""
    _setup_logging(verbose)
    settings = _load_settings()
    connectors = build_connectors(settings)
    records = load_manifest(manifest)
    out.mkdir(parents=True, exist_ok=True)

    # --- phase 1 ---
    console.print("[bold]phase 1: features (market-blind)[/bold]")
    results = []
    for i, rec in enumerate(records, start=1):
        console.print(f"[dim]({i}/{len(records)})[/dim] {rec.call_id} {rec.ticker}")
        try:
            results.append(analyze_call(rec, connectors, settings))
        except Exception as exc:
            console.print(f"  [red]failed:[/red] {type(exc).__name__}: {exc}")

    deltas = {r.record.call_id: r.deltas for r in results if r.usable}
    # Which pipeline produced each call. score_panel refuses a panel that mixes
    # them, because the two paths do not measure the same quantity.
    provenance = {r.record.call_id: r.input_path for r in results if r.usable}
    if len(deltas) < 2:
        console.print(f"[red]only {len(deltas)} usable call(s); cannot score a panel[/red]")
        raise typer.Exit(1)

    results_to_frame(results).to_csv(out / "calls_diagnostics.csv")
    _print_warnings(results)

    # --- phase 3a: score, still before any price is fetched ---
    console.print("\n[bold]phase 3a: scoring[/bold]")
    panel = score_panel(deltas, method=method, provenance=provenance)
    panel.scores.to_csv(out / "stress_scores.csv")
    for note in panel.notes:
        console.print(f"  [yellow]note:[/yellow] {note}")
    console.print(panel.scores.round(3).to_string())

    # --- phase 2: returns ---
    console.print("\n[bold]phase 2: abnormal returns[/bold]")
    cars = compute_cars(records, connectors, settings)
    cars.to_csv(out / "returns.csv")

    # --- phase 3b: the comparison ---
    console.print("\n[bold]phase 3b: did it predict?[/bold]")
    merged = merge_scores_and_returns(panel.scores, cars)
    merged.to_csv(out / "merged.csv")

    summary = run_tests(
        merged,
        windows=default_windows(settings),
        seed=settings.random_seed,
        min_calls=settings.min_calls_for_inference,
        n_permutations=permutations,
    )
    frame = results_frame(summary)
    if frame.empty:
        console.print("[red]no window had enough calls to test[/red]")
        raise typer.Exit(1)
    frame.to_csv(out / "test_results.csv", index=False)
    console.print(frame.to_string(index=False))

    console.print(f"\n[bold]verdict:[/bold] {summary.verdict()}")
    console.print("\n[bold]caveats[/bold]")
    for c in summary.caveats:
        console.print(f"  - {c}")

    from callstress.report import write_html_report

    path = write_html_report(out / "report.html", summary, frame, merged, panel, settings)
    console.print(f"\nwrote {path}")


def _print_warnings(results: list) -> None:
    flagged = [r for r in results if r.warnings]
    if not flagged:
        return
    console.print("\n[bold yellow]per-call warnings[/bold yellow]")
    for r in flagged:
        console.print(f"  [cyan]{r.record.call_id}[/cyan]")
        for w in r.warnings:
            console.print(f"    - {w}")


if __name__ == "__main__":
    app()
