"""HTML report, built on the Tremor design system.

Tremor's fourth principle is the one that shapes this page: "Prediction is a
verdict, honestly shown. A miss is shown as plainly as a hit." So the verdict
and the reasons not to believe it sit above every number. A reader who stops
after the first screen should come away with the right impression, which for a
small panel is "this is not evidence yet".

Tremor conventions applied here:
  dark first, with the full Daylight theme under prefers-color-scheme: light
  every measured quantity in JetBrains Mono, so columns tabulate
  one accent, cyan, spent only on live or structural elements
  the five-step stress ramp for vocal stress, market tokens for price, and
    signal-hit / signal-miss for whether the call was right
  4px spacing grid, radius-md on cards, shadow tokens for elevation

Charts are rendered twice, once per theme, from the same tokens as the page, and
swapped by media query. A single chart would be wrong in one of the two themes.
"""
from __future__ import annotations

import base64
import html
import io
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from callstress import tremor
from callstress.config import Settings
from callstress.eventstudy import StudySummary
from callstress.stress import FEATURE_PRIORS, PanelScores

log = logging.getLogger(__name__)

_FONT_LINK = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2'
    "?family=Urbanist:wght@600;700&family=Inter:wght@400;500;600"
    "&family=JetBrains+Mono:wght@500;600&display=swap\">"
)


def _css() -> str:
    """Tremor tokens plus the page's own rules."""
    return (
        tremor.css_variables()
        + """
*, *::before, *::after { box-sizing: border-box; }

body {
  margin: 0;
  padding: var(--space-12) var(--space-6) var(--space-16);
  background: var(--surface-base);
  color: var(--ink-hi);
  font-family: var(--font-sans);
  font-size: 1rem;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}
.wrap { max-width: 76rem; margin: 0 auto; }

/* ---- type scale, straight from tokens.json ---- */
.display-lg {
  font-family: var(--font-display);
  font-size: 3rem; line-height: 1.05; font-weight: 700; letter-spacing: -0.025em;
  margin: 0;
}
.display-md {
  font-family: var(--font-display);
  font-size: 2rem; line-height: 1.12; font-weight: 600; letter-spacing: -0.02em;
  margin: 0;
}
.title {
  font-size: 1.375rem; line-height: 1.3; font-weight: 600; letter-spacing: -0.01em;
  margin: 0;
}
.label {
  font-size: 0.75rem; line-height: 1.33; font-weight: 600; letter-spacing: 0.08em;
  text-transform: uppercase; color: var(--ink-mid);
}
.caption { font-size: 0.6875rem; line-height: 1.4; font-weight: 500; color: var(--ink-lo); }
.body-sm { font-size: 0.8125rem; line-height: 1.5; color: var(--ink-mid); }
.note { color: var(--ink-mid); max-width: 68ch; }

/* ---- the number is the hero: every quantity is mono ---- */
.data-xl {
  font-family: var(--font-mono);
  font-size: 2.75rem; line-height: 1.0; font-weight: 600; letter-spacing: -0.02em;
}
.data-lg { font-family: var(--font-mono); font-size: 1.375rem; line-height: 1.27; font-weight: 600; }
.data-md { font-family: var(--font-mono); font-size: 0.9375rem; line-height: 1.33; font-weight: 500; }
.data-sm { font-family: var(--font-mono); font-size: 0.75rem; line-height: 1.33; font-weight: 500; }

/* ---- header ---- */
header { display: flex; align-items: flex-end; justify-content: space-between;
  gap: var(--space-6); flex-wrap: wrap; margin-bottom: var(--space-10); }
.brand { display: flex; align-items: center; gap: var(--space-3); }
.wordmark {
  font-family: var(--font-display); font-size: 1.375rem; font-weight: 600;
  letter-spacing: -0.01em; color: var(--ink-hi);
}
/* the voiceprint motif: uneven bars, used once, where the product is listening */
.voiceprint { display: flex; align-items: flex-end; gap: 3px; height: 22px; }
.voiceprint i { width: 3px; border-radius: var(--radius-pill); background: var(--brand); display: block; }
.runmeta { text-align: right; color: var(--ink-lo); }

/* ---- verdict banner ---- */
.verdict {
  border: 1px solid var(--border-subtle);
  border-left: 3px solid var(--vcolor);
  background: var(--surface-panel);
  border-radius: var(--radius-lg);
  padding: var(--space-6);
  box-shadow: var(--shadow-md);
  margin-bottom: var(--space-8);
}
.verdict .label { color: var(--vcolor); }
.verdict p { margin: var(--space-2) 0 0; font-size: 1.0625rem; line-height: 1.5; font-weight: 500; }

/* ---- panels ---- */
section { margin-top: var(--space-16); }
section > h2 { margin-bottom: var(--space-2); }
section > .note { margin-top: 0; margin-bottom: var(--space-5); }
.panel {
  background: var(--surface-panel);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-lg);
  padding: var(--space-6);
  box-shadow: var(--shadow-sm);
}

/* ---- metric tiles ---- */
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(13rem, 1fr)); gap: var(--space-4); }
.tile {
  background: var(--surface-raised);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-md);
  padding: var(--space-5);
}
.tile .label { display: block; margin-bottom: var(--space-2); }
.tile .data-lg { color: var(--ink-hi); display: block; }
.tile .caption { display: block; margin-top: var(--space-1); }

/* ---- tables: dense instrument rhythm ---- */
table { border-collapse: collapse; width: 100%; }
th, td { text-align: right; padding: var(--space-3) var(--space-3); white-space: nowrap; }
th {
  font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--ink-mid); background: var(--surface-raised);
  border-bottom: 1px solid var(--border-strong);
}
td { border-bottom: 1px solid var(--border-subtle); font-family: var(--font-mono);
  font-size: 0.9375rem; font-weight: 500; color: var(--ink-hi); }
th:first-child, td:first-child { text-align: left; }
td.text { font-family: var(--font-sans); color: var(--ink-mid); white-space: normal; }
tr.placebo td { color: var(--ink-mid); background: var(--surface-base); }
.tablewrap { overflow-x: auto; border-radius: var(--radius-md); border: 1px solid var(--border-subtle); }

/* ---- pills ----
   Tremor's SignalPill rule: a dot plus a word, so the state never rests on
   colour alone. The label is ink-hi on surface-raised rather than ink-inverse
   on a coloured fill, which is a measured decision, not a style preference:
   in the Daylight theme the stress tokens are dark, text-grade colours, and
   as a small-text fill they miss WCAG AA. stress-composed (#0a917d) tops out
   near 3.7:1 against a light panel however the tint is tuned, and stress-calm
   fails against both a dark and a white label. Moving the colour to the dot,
   which is a graphical object needing only 3:1, puts the label at 14:1 on
   dark and 16:1 on Daylight while the hue still carries the band. */
.pill {
  display: inline-flex; align-items: center; gap: var(--space-2);
  padding: 2px var(--space-3) 2px var(--space-2);
  border-radius: var(--radius-pill);
  background: var(--surface-raised); color: var(--ink-hi);
  font-family: var(--font-sans); font-size: 0.75rem; font-weight: 600;
}
.pill .dot {
  width: 7px; height: 7px; flex: none;
  border-radius: var(--radius-pill); background: var(--pill-dot);
}
.pill-outline {
  display: inline-block; padding: 1px var(--space-2); border-radius: var(--radius-pill);
  border: 1px solid var(--border-strong); color: var(--ink-mid);
  font-family: var(--font-sans); font-size: 0.6875rem; font-weight: 600;
}
.up { color: var(--market-up); }
.down { color: var(--market-down); }
.flat { color: var(--market-flat); }

/* ---- caveats ---- */
ul.caveats { margin: 0; padding-left: var(--space-5); }
ul.caveats li { margin: var(--space-2) 0; color: var(--ink-mid); }
ul.plain { margin: 0; padding-left: var(--space-5); }
ul.plain li { margin: var(--space-1) 0; color: var(--ink-mid); font-size: 0.8125rem; }

/* ---- chart, one render per theme ---- */
figure { margin: 0; }
figure img { width: 100%; display: block; border-radius: var(--radius-md); }
.chart-light { display: none; }
@media (prefers-color-scheme: light) {
  .chart-dark { display: none; }
  .chart-light { display: block; }
}

footer { margin-top: var(--space-16); padding-top: var(--space-6);
  border-top: 1px solid var(--border-subtle); color: var(--ink-lo); }

@media (max-width: 767px) {
  body { padding: var(--space-6) var(--space-4) var(--space-12); }
  .display-lg { font-size: 2rem; }
  .display-md { font-size: 1.5rem; }
  .data-xl { font-size: 2rem; }
  header { flex-direction: column; align-items: flex-start; }
  .runmeta { text-align: left; }
  .tiles { grid-template-columns: 1fr; }
}
"""
    )


# --------------------------------------------------------------------------- #
# verdict
# --------------------------------------------------------------------------- #
def _verdict_token(verdict: str) -> str:
    """Colour the verdict with the signal tokens. A miss reads as plainly as a hit."""
    if verdict.startswith("UNDERPOWERED"):
        return "market-flat"
    if verdict.startswith("NO PREDICTIVE"):
        return "market-flat"
    if verdict.startswith("CONFOUNDED"):
        return "signal-miss"
    if verdict.startswith("POSSIBLE"):
        return "stress-elevated"
    return "signal-hit"


# --------------------------------------------------------------------------- #
# chart
# --------------------------------------------------------------------------- #
def _scatter(merged: pd.DataFrame, car_col: str, theme: str) -> str:
    """Base64 PNG of stress against abnormal return, in one theme's tokens."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return ""

    # _per_call_table already tolerates a panel with no composite; so must this,
    # or the guard there is unreachable and the page dies before it.
    if "composite" not in merged.columns or car_col not in merged.columns:
        return ""

    sub = merged[["composite", car_col]].dropna()
    if len(sub) < 3:
        return ""

    p = tremor.matplotlib_palette(theme)
    x = sub["composite"].to_numpy(dtype=float)
    y = sub[car_col].to_numpy(dtype=float) * 100.0
    # Colour each point by the direction of its move, using the market tokens.
    colors = [p["up"] if v > 0.05 else p["down"] if v < -0.05 else p["flat"] for v in y]

    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=150)
    fig.patch.set_facecolor(str(p["surface"]))
    ax.set_facecolor(str(p["surface"]))

    ax.axhline(0, color=str(p["axis"]), linewidth=0.9)
    ax.axvline(0, color=str(p["axis"]), linewidth=0.9, linestyle=(0, (4, 4)))
    ax.scatter(x, y, s=92, c=colors, alpha=0.95, edgecolor=str(p["surface"]), linewidth=1.4, zorder=3)

    ax.set_xlabel("composite stress score (z, relative to this panel)",
                  color=str(p["ink_mid"]), fontsize=9)
    ax.set_ylabel(f"{car_col} abnormal return (%)", color=str(p["ink_mid"]), fontsize=9)
    ax.tick_params(colors=str(p["ink_lo"]), labelsize=8)
    ax.grid(color=str(p["grid"]), linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(str(p["grid"]))
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


# --------------------------------------------------------------------------- #
# fragments
# --------------------------------------------------------------------------- #
def _voiceprint(heights: tuple[int, ...] = (7, 14, 9, 20, 12, 16, 6)) -> str:
    bars = "".join(f'<i style="height:{h}px"></i>' for h in heights)
    return f'<span class="voiceprint" aria-hidden="true">{bars}</span>'


def _tile(label: str, value: str, caption: str = "") -> str:
    cap = f'<span class="caption">{html.escape(caption)}</span>' if caption else ""
    return (
        '<div class="tile">'
        f'<span class="label">{html.escape(label)}</span>'
        f'<span class="data-lg">{html.escape(value)}</span>'
        f"{cap}</div>"
    )


def _move_class(v: float) -> str:
    return "up" if v > 0.0005 else "down" if v < -0.0005 else "flat"


def _results_table(results: pd.DataFrame) -> str:
    if results.empty:
        return '<p class="note">No window had enough calls to test.</p>'
    head = (
        "<tr><th>Window</th><th>n</th><th>Spearman &rho;</th><th>p</th>"
        "<th>Top tercile</th><th>Bottom tercile</th><th>Spread</th>"
        "<th>Permutation p</th></tr>"
    )
    rows = []
    for _, r in results.iterrows():
        placebo = "(placebo)" in str(r["label"])
        name = str(r["label"]).replace(" (placebo)", "")
        tag = ' <span class="pill-outline">placebo</span>' if placebo else ""
        spread = float(r["spread"])
        rows.append(
            f'<tr class="{"placebo" if placebo else ""}">'
            f'<td class="text"><strong>{html.escape(str(r["window"]))}</strong> '
            f'{html.escape(name)}{tag}</td>'
            f'<td>{int(r["n"])}</td>'
            f'<td>{r["spearman_rho"]:+.3f}</td>'
            f'<td>{r["spearman_p"]:.3f}</td>'
            f'<td class="{_move_class(float(r["top_tercile_car"]))}">'
            f'{float(r["top_tercile_car"]) * 100:+.2f}%</td>'
            f'<td class="{_move_class(float(r["bottom_tercile_car"]))}">'
            f'{float(r["bottom_tercile_car"]) * 100:+.2f}%</td>'
            f'<td class="{_move_class(spread)}">{spread * 100:+.2f}%</td>'
            f'<td>{r["permutation_p"]:.3f}</td></tr>'
        )
    return (
        f'<div class="tablewrap"><table><thead>{head}</thead><tbody>'
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _per_call_table(merged: pd.DataFrame) -> str:
    car_cols = [c for c in merged.columns if c.startswith("car_")]
    if "composite" not in merged.columns:
        return ""
    ranked = merged.sort_values("composite", ascending=False)
    n = len(ranked)

    head = ['<tr><th>Call</th><th>Ticker</th><th>Stress</th><th>Band</th>']
    head += [f"<th>{html.escape(c.replace('car_', 'CAR '))}</th>" for c in car_cols]
    head.append("</tr>")

    rows = []
    for pos, (call_id, row) in enumerate(ranked.iterrows()):
        # Percentile within this panel, highest stress at the top.
        pct = 100.0 * (n - 1 - pos) / max(1, n - 1)
        band = tremor.band_for_percentile(pct)
        ticker = str(row["ticker"]) if "ticker" in ranked.columns else ""
        cells = "".join(
            (
                f'<td class="{_move_class(float(row[c]))}">{float(row[c]) * 100:+.2f}%</td>'
                if pd.notna(row.get(c))
                else '<td class="flat">-</td>'
            )
            for c in car_cols
        )
        rows.append(
            "<tr>"
            f'<td class="text">{html.escape(str(call_id))}</td>'
            f"<td>{html.escape(ticker)}</td>"
            f'<td>{float(row["composite"]):+.3f}</td>'
            f'<td><span class="pill" style="--pill-dot: var(--{band.token})">'
            f'<span class="dot"></span>{band.label}</span></td>'
            f"{cells}</tr>"
        )
    return (
        '<div class="tablewrap"><table><thead>'
        + "".join(head)
        + "</thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _priors_tables() -> tuple[str, str]:
    scored = [p for p in FEATURE_PRIORS if p.in_composite]
    excluded = [p for p in FEATURE_PRIORS if not p.in_composite]

    def table(items, third_header: str, third) -> str:
        head = f"<tr><th>Feature</th><th>Channel</th><th>{third_header}</th></tr>"
        rows = "".join(
            "<tr>"
            f'<td class="text"><strong>{html.escape(p.name)}</strong></td>'
            f'<td class="text">{html.escape(p.channel)}</td>'
            f'<td class="text">{third(p)}</td></tr>'
            for p in items
        )
        return f'<div class="tablewrap"><table><thead>{head}</thead><tbody>{rows}</tbody></table></div>'

    def direction(p) -> str:
        arrow = "higher means more stressed" if p.direction > 0 else "lower means more stressed"
        return f"<strong>{'+' if p.direction > 0 else '-'}</strong> {html.escape(arrow)}. {html.escape(p.rationale)}"

    return table(scored, "Direction and rationale", direction), table(
        excluded, "Why it does not vote", lambda p: html.escape(p.rationale)
    )


# --------------------------------------------------------------------------- #
# page
# --------------------------------------------------------------------------- #
def write_html_report(
    path: str | Path,
    summary: StudySummary,
    results: pd.DataFrame,
    merged: pd.DataFrame,
    panel: PanelScores,
    settings: Settings,
) -> Path:
    """Write the single-file HTML report and return its path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    verdict = summary.verdict()
    vtoken = _verdict_token(verdict)
    car_cols = [c for c in merged.columns if c.startswith("car_") and c != "car_pre"]
    primary = car_cols[0] if car_cols else ""

    dark = _scatter(merged, primary, "dark") if primary else ""
    light = _scatter(merged, primary, "light") if primary else ""

    scored_n = sum(1 for p in FEATURE_PRIORS if p.in_composite)
    priors_html, excluded_html = _priors_tables()

    chart = ""
    if dark and light:
        chart = (
            "<figure>"
            f'<img class="chart-dark" alt="Composite stress score against subsequent '
            f'abnormal return, one point per call" src="data:image/png;base64,{dark}">'
            f'<img class="chart-light" alt="Composite stress score against subsequent '
            f'abnormal return, one point per call" src="data:image/png;base64,{light}">'
            "</figure>"
        )

    parts: list[str] = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>Tremor: earnings call stress report</title>",
        _FONT_LINK,
        f"<style>{_css()}</style></head><body><div class='wrap'>",
        # ---- header ----
        "<header><div class='brand'>",
        _voiceprint(),
        "<span class='wordmark'>Tremor</span></div>",
        "<div class='runmeta'>"
        f"<div class='data-sm'>{summary.n_calls} calls &middot; "
        f"{summary.n_tests} tests</div>"
        f"<div class='caption'>{datetime.now():%Y-%m-%d %H:%M} &middot; "
        f"benchmark {html.escape(settings.benchmark)} &middot; "
        f"whisper {html.escape(settings.whisper_model)} &middot; "
        f"{html.escape(settings.finbert_model)}</div></div></header>",
        "<h1 class='display-lg'>Did the tremor call the move?</h1>",
        "<p class='note' style='margin-top:var(--space-3)'>Vocal and linguistic stress "
        "scored from each earnings call, then tested against the abnormal return that "
        "followed. The score is built without ever seeing a price.</p>",
        # ---- verdict ----
        f"<div class='verdict' style='--vcolor: var(--{vtoken})'>"
        "<span class='label'>Verdict</span>"
        f"<p>{html.escape(verdict)}</p></div>",
        # ---- tiles ----
        "<div class='tiles'>",
        _tile("Calls scored", str(summary.n_calls),
              f"floor for inference is {summary.min_calls_required}"),
        _tile("Tests run", str(summary.n_tests), "no multiple-comparison correction"),
        _tile("Scoring features", str(scored_n),
              f"of {len(FEATURE_PRIORS)} measured"),
        _tile("Weighting", panel.method, "fixed in advance, never fitted"),
        "</div>",
    ]

    # ---- caveats first ----
    parts += [
        "<section><h2 class='display-md'>Read this first</h2>",
        "<p class='note'>Every reason the numbers below might mislead you, before "
        "the numbers.</p>",
        "<div class='panel'><ul class='caveats'>"
        + "".join(f"<li>{html.escape(c)}</li>" for c in summary.caveats)
        + "</ul></div></section>",
    ]

    # ---- the test ----
    parts += [
        "<section><h2 class='display-md'>Predictive test</h2>",
        "<p class='note'>One row per event window. The placebo row covers the five "
        "trading days <em>before</em> the call, which the score cannot possibly "
        "predict. If the placebo is significant, the score is tracking something "
        "already in the price rather than forecasting the reaction.</p>",
        _results_table(results),
        "</section>",
    ]

    if chart:
        parts += [
            "<section><h2 class='display-md'>Score against outcome</h2>",
            "<p class='note'>One point per call. Colour marks the direction of the "
            "realised move, not the prediction.</p>",
            chart,
            "</section>",
        ]

    # ---- per call ----
    parts += [
        "<section><h2 class='display-md'>Calls, most stressed first</h2>",
        "<p class='note'>The band is this call's percentile <em>within this panel</em>, "
        "not an absolute stress level. The composite is a z-score, so it has no "
        "calibrated zero point and shifts if calls are added or removed.</p>",
        _per_call_table(merged),
        "</section>",
    ]

    # ---- how it is built ----
    parts += [
        "<section><h2 class='display-md'>How the score is built</h2>",
        "<p class='note'>Every feature is a Q&amp;A-minus-prepared-remarks difference, "
        "z-scored across the panel, then sign-oriented so higher always means more "
        "stressed. Weights are equal within each channel and equal across channels, "
        "fixed in advance from the literature. Nothing here is fitted on returns.</p>",
        priors_html,
        "</section>",
        "<section><h2 class='display-md'>Deliberately excluded</h2>",
        "<p class='note'>Measured and written to the CSV output, but not allowed to "
        "vote. Either the direction is genuinely ambiguous, or the quantity cannot be "
        "measured trustworthily from speech recognition output.</p>",
        excluded_html,
        "</section>",
        "<section><h2 class='display-md'>Scoring notes</h2>",
        "<div class='panel'><ul class='plain'>"
        + "".join(f"<li>{html.escape(n)}</li>" for n in panel.notes)
        + "</ul></div></section>",
        "<footer><p class='caption'>Generated by callstress. Styled with the Tremor "
        "design system. Stress tokens grade the voice, market tokens grade the price, "
        "and a miss is shown as plainly as a hit.</p></footer>",
        "</div></body></html>",
    ]

    out.write_text("\n".join(parts), encoding="utf-8")
    log.info("wrote report %s", out)
    return out
