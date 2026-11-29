"""HTML report, built on the Tremor design system.

Tremor's fourth principle is the one that shapes this page: "Prediction is a
verdict, honestly shown. A miss is shown as plainly as a hit." So the verdict
and the reasons not to believe it sit above every number. A reader who stops
after the first screen should come away with the right impression, which for a
small panel is "this is not evidence yet".

Tremor conventions applied here:
  dark first; the Daylight theme is opt-in via data-theme="light"
  every measured quantity in Chivo Mono, so columns tabulate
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

# The faces named in tremor.FAMILY. The report is one standalone file, so
# unlike the web app it cannot self-host and links the two CDNs instead:
# Fontshare for General Sans (the stand-in for PP Mori, which is commercial
# and not shipped), Google for Chivo Mono. If both are unreachable the
# fallbacks are the reader's own system faces, which is why none is Inter.
_FONT_LINK = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="preconnect" href="https://api.fontshare.com">'
    '<link rel="preconnect" href="https://cdn.fontshare.com" crossorigin>'
    '<link rel="stylesheet" href="https://api.fontshare.com/v2/css'
    '?f%5B%5D=general-sans@400,500,600&display=swap">'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2'
    '?family=Chivo+Mono:wght@400;500;600&display=swap">'
)


def _css() -> str:
    """Tremor tokens plus the page's own rules.

    The page is a dossier, not a dashboard. Three decisions carry it:

    THE VERDICT IS THE FIGURE. Tremor reserves display-xl for "the page's
    figure, spent once per view". On a results page the figure is not a number,
    it is the finding, so the verdict is set at display-xl and everything else
    steps down from it. The old layout buried the finding in a bordered box
    between the title and a row of tiles, which read as a status chip rather
    than a conclusion.

    THE RAMP IS THE MOTIF, AND IT TEACHES. The one large graphic is the stress
    ramp itself, shown as a labelled scale directly under the hero. It is not
    decoration: it is the legend for the band pills further down, so the reader
    meets the scale before the data that uses it.

    NO BORDERED CARD FOR THE HEADLINE. Tremor's own checklist rules out
    left-border cards. The hero sits on the canvas with space around it; the
    only rules on the page are hairlines that separate, never frame.
    """
    return (
        tremor.css_variables()
        + """
*, *::before, *::after { box-sizing: border-box; }

body {
  margin: 0;
  padding: 0 var(--space-6) var(--space-16);
  background: var(--surface-base);
  color: var(--ink-hi);
  font-family: var(--font-sans);
  font-size: 1rem;
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
  text-rendering: optimizeLegibility;
}
.wrap { max-width: 78rem; margin: 0 auto; }

/* ---- type scale, straight from tokens.json ---- */
.display-xl {
  font-family: var(--font-display);
  /* 4.5rem is the token ceiling; clamp keeps the statement from overflowing
     a narrow window without ever exceeding the scale. */
  font-size: clamp(2.125rem, 5.4vw, 4.5rem);
  line-height: 1.0; font-weight: 700; letter-spacing: -0.03em;
  margin: 0; text-wrap: balance;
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
.note { color: var(--ink-mid); max-width: 64ch; }

/* ---- the number is the hero: every quantity is mono ---- */
.data-xl {
  font-family: var(--font-mono);
  font-size: 2.75rem; line-height: 1.0; font-weight: 600; letter-spacing: -0.02em;
}
.data-lg { font-family: var(--font-mono); font-size: 1.375rem; line-height: 1.27; font-weight: 600; }
.data-md { font-family: var(--font-mono); font-size: 0.9375rem; line-height: 1.33; font-weight: 500; }
.data-sm { font-family: var(--font-mono); font-size: 0.75rem; line-height: 1.33; font-weight: 500; }

/* ---- masthead: a thin rule of chrome, then get out of the way ---- */
header {
  display: flex; align-items: center; justify-content: space-between;
  gap: var(--space-6); flex-wrap: wrap;
  padding: var(--space-5) 0;
  border-bottom: 1px solid var(--border-subtle);
}
.brand { display: flex; align-items: center; gap: var(--space-3); }
.wordmark {
  font-family: var(--font-display); font-size: 1.25rem; font-weight: 600;
  letter-spacing: -0.01em; color: var(--ink-hi);
}
/* the voiceprint motif: uneven bars, where the product is listening */
.voiceprint { display: flex; align-items: flex-end; gap: 3px; height: 20px; }
.voiceprint i { width: 3px; border-radius: var(--radius-pill); background: var(--brand); display: block; }
.runmeta { text-align: right; color: var(--ink-lo); }

/* ---- hero: the finding, at the scale of a finding ---- */
.hero { padding: var(--space-16) 0 var(--space-12); }
.hero .label { display: block; color: var(--vcolor); margin-bottom: var(--space-5); }
.hero .lede {
  margin: var(--space-6) 0 0;
  font-size: 1.0625rem; line-height: 1.5; font-weight: 500;
  color: var(--ink-mid); max-width: 58ch;
}
.hero .sub {
  margin: var(--space-5) 0 0; max-width: 58ch;
  color: var(--ink-lo); font-size: 0.8125rem; line-height: 1.5;
}

/* ---- the stress ramp, shown once, as the legend it also is ---- */
.ramp { margin: var(--space-10) 0 0; }
.ramp-bar {
  height: 6px; border-radius: var(--radius-pill); overflow: hidden;
  display: grid; grid-template-columns: repeat(5, 1fr);
}
.ramp-bar span { display: block; }
.ramp-keys {
  display: grid; grid-template-columns: repeat(5, 1fr);
  gap: var(--space-2); margin-top: var(--space-3);
}
.ramp-keys span {
  font-size: 0.6875rem; font-weight: 600; letter-spacing: 0.06em;
  text-transform: uppercase; color: var(--ink-lo);
}
.ramp-note { margin: var(--space-3) 0 0; }

/* ---- evidence strip: hairlines, not boxes ---- */
.strip {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(11rem, 1fr));
  margin-top: var(--space-12);
  border-top: 1px solid var(--border-subtle);
}
.stat {
  padding: var(--space-6) var(--space-6) var(--space-6) 0;
  border-bottom: 1px solid var(--border-subtle);
}
.stat + .stat { padding-left: var(--space-6); border-left: 1px solid var(--border-subtle); }
.stat .label { display: block; margin-bottom: var(--space-3); }
.stat .data-lg { color: var(--ink-hi); display: block; }
.stat .caption { display: block; margin-top: var(--space-2); }

/* ---- sections: numbered like a dossier ---- */
section { margin-top: var(--space-16); }
.sechead {
  display: flex; align-items: baseline; gap: var(--space-4);
  padding-bottom: var(--space-4); margin-bottom: var(--space-5);
  border-bottom: 1px solid var(--border-subtle);
}
.sechead .idx {
  font-family: var(--font-mono); font-size: 0.75rem; font-weight: 500;
  color: var(--brand-text); flex: none; padding-top: 0.35em;
}
.sechead > div { flex: 1; min-width: 0; }
.sechead .note { margin: var(--space-3) 0 0; }
.panel {
  background: var(--surface-panel);
  border: 1px solid var(--border-subtle);
  border-radius: var(--radius-lg);
  padding: var(--space-6);
}

/* ---- tables: dense instrument rhythm ---- */
table { border-collapse: collapse; width: 100%; }
th, td { text-align: right; padding: var(--space-3) var(--space-4); white-space: nowrap; }
th {
  font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--ink-mid); background: var(--surface-raised);
  border-bottom: 1px solid var(--border-strong);
}
td { border-bottom: 1px solid var(--border-subtle); font-family: var(--font-mono);
  font-size: 0.9375rem; font-weight: 500; color: var(--ink-hi); }
tbody tr:last-child td { border-bottom: none; }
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

/* ---- stress distribution strip ----
   Bars run from a centre line because the composite is a z-score: zero is the
   panel mean, not a calibrated "no stress", and a bar growing from the floor
   would imply an absolute scale the number does not have. */
.sdist { margin-bottom: var(--space-6); }
.schart {
  position: relative; height: 104px;
  display: flex; align-items: stretch; gap: 2px;
  padding: var(--space-2) 0;
}
.schart::before {
  content: ""; position: absolute; left: 0; right: 0; top: 50%;
  height: 1px; background: var(--border-strong);
}
.sbar { position: relative; flex: 1 1 0; min-width: 2px; }
.sbar i {
  position: absolute; left: 0; right: 0; display: block;
  border-radius: 1px; min-height: 1px;
}
.saxis {
  display: flex; justify-content: space-between;
  margin-top: var(--space-2);
}

/* ---- inline magnitude in the stress column ---- */
.zcell { display: flex; flex-direction: column; gap: 5px; min-width: 5rem; }
.zbar {
  position: relative; height: 3px; border-radius: var(--radius-pill);
  background: var(--surface-raised);
}
.zbar::before {
  content: ""; position: absolute; left: 50%; top: -1px; bottom: -1px;
  width: 1px; background: var(--border-strong);
}
.zbar i {
  position: absolute; top: 0; bottom: 0; display: block;
  border-radius: var(--radius-pill);
}

/* ---- caveats ---- */
ul.caveats { margin: 0; padding-left: var(--space-5); }
ul.caveats li { margin: var(--space-3) 0; color: var(--ink-mid); }
ul.caveats li::marker { color: var(--stress-elevated); }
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
  body { padding: 0 var(--space-4) var(--space-12); }
  .hero { padding: var(--space-10) 0 var(--space-8); }
  .display-md { font-size: 1.5rem; }
  .data-xl { font-size: 2rem; }
  header { flex-direction: column; align-items: flex-start; }
  .runmeta { text-align: left; }
  .strip { grid-template-columns: 1fr; margin-top: var(--space-8); }
  .stat, .stat + .stat { padding: var(--space-5) 0; border-left: none; }
  .ramp-keys span { font-size: 0.5625rem; letter-spacing: 0.02em; }
  .sechead { flex-direction: column; gap: var(--space-2); }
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


def _stat(label: str, value: str, caption: str = "") -> str:
    """One figure in the evidence strip. Hairline-separated, never boxed."""
    cap = f'<span class="caption">{html.escape(caption)}</span>' if caption else ""
    return (
        '<div class="stat">'
        f'<span class="label">{html.escape(label)}</span>'
        f'<span class="data-lg">{html.escape(value)}</span>'
        f"{cap}</div>"
    )


def _ramp() -> str:
    """The stress ramp, shown once, as the legend for the band pills below.

    This is the page's one large graphic, and it has a job beyond decoration:
    the reader meets the five-step scale here, before the table that labels
    calls with it. Lightness carries the order, so it survives greyscale.
    """
    bars = "".join(
        f'<span style="background: var(--{t})"></span>' for t in tremor.STRESS_RAMP
    )
    keys = "".join(f"<span>{html.escape(k)}</span>" for k in tremor.STRESS_BAND_LABELS)
    return (
        '<div class="ramp">'
        f'<div class="ramp-bar" aria-hidden="true">{bars}</div>'
        f'<div class="ramp-keys">{keys}</div>'
        '<p class="caption ramp-note">Vocal stress runs calm to acute. A call\'s band '
        "is its percentile within this panel, not an absolute level.</p>"
        "</div>"
    )


def _sechead(idx: int, title: str, note: str) -> str:
    """A numbered section head. The page reads as an indexed dossier."""
    return (
        '<div class="sechead">'
        f'<span class="idx">{idx:02d}</span>'
        f'<div><h2 class="display-md">{title}</h2>'
        f'<p class="note">{note}</p></div>'
        "</div>"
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


def _signed_bar(value: float, peak: float) -> tuple[float, float]:
    """Length and offset, in percent, for a bar growing from a centre line.

    The composite is a z-score, so zero is the panel mean rather than an
    absolute "no stress". A bar growing from the floor would assert a
    calibrated scale the number does not have, so both bars in this report
    grow out from the middle instead. `peak` is the largest absolute composite
    in the panel: the widest bar reaches the edge and the rest read against it.
    """
    if peak <= 0:
        return 0.0, 50.0
    half = min(abs(value) / peak, 1.0) * 50.0
    return (half, 50.0) if value >= 0 else (half, 50.0 - half)


def _composite_peak(values: pd.Series) -> float:
    """Largest absolute composite in the panel; the scale both bars share."""
    v = values.astype(float)
    peak = max(abs(float(v.min())), abs(float(v.max())))
    return peak if peak > 0 else 1.0


def _stress_strip(merged: pd.DataFrame) -> str:
    """Every scored call at a glance, ranked, before the table of detail.

    Height carries the composite; colour carries the band. Only the height is
    informative, and that is worth stating: bands are assigned by PERCENTILE,
    so any panel whatsoever splits into five equal colour groups. A chart of
    band counts would show five identical blocks and look like a finding. The
    heights are the real shape - how tightly the calls cluster and how far the
    extremes sit from the middle.
    """
    if "composite" not in merged.columns or len(merged) < 2:
        return ""
    ranked = merged.sort_values("composite", ascending=False)
    vals = ranked["composite"].astype(float)
    n = len(vals)
    peak = _composite_peak(vals)

    bars = []
    for pos, (call_id, raw) in enumerate(vals.items()):
        value = float(raw)
        band = tremor.band_for_percentile(100.0 * (n - 1 - pos) / max(1, n - 1))
        half, _ = _signed_bar(value, peak)
        edge = "bottom:50%" if value >= 0 else "top:50%"
        bars.append(
            f'<span class="sbar"><i style="height:{half:.1f}%;{edge};'
            f'background:var(--{band.token})" title="{html.escape(str(call_id))} '
            f'{value:+.3f}"></i></span>'
        )

    hi, lo = float(vals.iloc[0]), float(vals.iloc[-1])
    return (
        '<div class="sdist">'
        f'<div class="schart" role="img" aria-label="Composite stress for {n} calls, '
        f'ranked, from {hi:+.2f} down to {lo:+.2f}">' + "".join(bars) + "</div>"
        '<div class="saxis">'
        f'<span class="caption">most stressed &middot; <span class="data-sm">{hi:+.3f}</span></span>'
        '<span class="caption">panel mean = 0</span>'
        f'<span class="caption"><span class="data-sm">{lo:+.3f}</span> &middot; least stressed</span>'
        "</div></div>"
    )


def _per_call_table(merged: pd.DataFrame) -> str:
    car_cols = [c for c in merged.columns if c.startswith("car_")]
    if "composite" not in merged.columns:
        return ""
    ranked = merged.sort_values("composite", ascending=False)
    n = len(ranked)
    peak = _composite_peak(ranked["composite"])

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
        composite = float(row["composite"])
        width, offset = _signed_bar(composite, peak)
        rows.append(
            "<tr>"
            f'<td class="text">{html.escape(str(call_id))}</td>'
            f"<td>{html.escape(ticker)}</td>"
            f'<td><span class="zcell"><span>{composite:+.3f}</span>'
            f'<span class="zbar" aria-hidden="true"><i style="width:{width:.1f}%;'
            f'left:{offset:.1f}%;background:var(--{band.token})"></i></span></span></td>'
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
    # The verdict is one or two sentences: the finding, then what it means. Set
    # the finding at display-xl and the rest as a lede, so the hero is a
    # statement rather than a paragraph. Nothing is dropped - a truncated
    # verdict on a results page would be the one unforgivable edit.
    headline, sep, tail = verdict.partition(". ")
    if sep:
        headline += "."
    else:
        headline, tail = verdict, ""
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
        # A name, not a caption. This is the browser tab and, when the
        # report is published, the gallery card, where an explanation
        # after a colon reads as filler.
        "<title>Tremor Call Stress Study</title>",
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
        # ---- hero: the verdict IS the figure ----
        # display-xl is the one slot Tremor reserves for "the page's figure".
        # On a results page the figure is the finding, so the verdict takes it
        # and the question it answers drops to a lede underneath.
        f"<div class='hero' style='--vcolor: var(--{vtoken})'>"
        "<span class='label'>Verdict</span>"
        f"<h1 class='display-xl'>{html.escape(headline)}</h1>"
        + (f"<p class='lede'>{html.escape(tail)}</p>" if tail else "")
        + "<p class='sub'>Vocal and linguistic stress scored from each earnings call, "
        "then tested against the abnormal return that followed. The score is built "
        "without ever seeing a price.</p>"
        + _ramp()
        + "</div>",
        # ---- evidence strip ----
        "<div class='strip'>",
        _stat("Calls scored", str(summary.n_calls),
              f"floor for inference is {summary.min_calls_required}"),
        _stat("Tests run", str(summary.n_tests), "no multiple-comparison correction"),
        _stat("Scoring features", str(scored_n),
              f"of {len(FEATURE_PRIORS)} measured"),
        _stat("Weighting", panel.method, "fixed in advance, never fitted"),
        "</div>",
    ]

    # ---- caveats first ----
    parts += [
        "<section>",
        _sechead(1, "Read this first",
                 "Every reason the numbers below might mislead you, before the numbers."),
        "<div class='panel'><ul class='caveats'>"
        + "".join(f"<li>{html.escape(c)}</li>" for c in summary.caveats)
        + "</ul></div></section>",
    ]

    # ---- the test ----
    parts += [
        "<section>",
        _sechead(2, "Predictive test",
                 "One row per event window. The placebo row covers the five trading days "
                 "<em>before</em> the call, which the score cannot possibly predict. If the "
                 "placebo is significant, the score is tracking something already in the "
                 "price rather than forecasting the reaction."),
        _results_table(results),
        "</section>",
    ]

    if chart:
        parts += [
            "<section>",
            _sechead(3, "Score against outcome",
                     "One point per call. Colour marks the direction of the realised "
                     "move, not the prediction."),
            chart,
            "</section>",
        ]

    # ---- per call ----
    parts += [
        "<section>",
        _sechead(4, "Calls, most stressed first",
                 "The band is this call's percentile <em>within this panel</em>, not an "
                 "absolute stress level. The composite is a z-score, so it has no "
                 "calibrated zero point and shifts if calls are added or removed. "
                 "Bars run from the panel mean, and their colour is the band - which "
                 "splits any panel into five equal groups, so read the heights, not "
                 "the spread of colour."),
        _stress_strip(merged),
        _per_call_table(merged),
        "</section>",
    ]

    # ---- how it is built ----
    parts += [
        "<section>",
        _sechead(5, "How the score is built",
                 "Every feature is a Q&amp;A-minus-prepared-remarks difference, z-scored "
                 "across the panel, then sign-oriented so higher always means more "
                 "stressed. Weights are equal within each channel and equal across "
                 "channels, fixed in advance from the literature. Nothing here is fitted "
                 "on returns."),
        priors_html,
        "</section>",
        "<section>",
        _sechead(6, "Deliberately excluded",
                 "Measured and written to the CSV output, but not allowed to vote. Either "
                 "the direction is genuinely ambiguous, or the quantity cannot be measured "
                 "trustworthily from speech recognition output."),
        excluded_html,
        "</section>",
        "<section>",
        _sechead(7, "Scoring notes",
                 "Emitted by the scorer during this run."),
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
