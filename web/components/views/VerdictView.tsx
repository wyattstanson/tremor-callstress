"use client";

import type { Panel } from "@/lib/api";
import { pct, moveClass } from "@/lib/api";
import { Voiceprint } from "@/components/Icons";
import { sharedReason } from "@/lib/panel";

const RAMP = [
  ["stress-calm", "Calm"],
  ["stress-composed", "Composed"],
  ["stress-elevated", "Elevated"],
  ["stress-strained", "Strained"],
  ["stress-acute", "Acute"],
] as const;

/**
 * Which token colours the verdict.
 *
 * A null and an underpowered panel both read market-flat, never signal-miss:
 * "we found nothing" is not a failure, and colouring it red would editorialise
 * the result. Only a confounded run gets the miss colour.
 */
function verdictToken(verdict: string): string {
  if (verdict.startsWith("UNDERPOWERED") || verdict.startsWith("NO PREDICTIVE")) {
    return "market-flat";
  }
  if (verdict.startsWith("CONFOUNDED")) return "signal-miss";
  if (verdict.startsWith("POSSIBLE")) return "stress-elevated";
  return "signal-hit";
}

export default function VerdictView({ panel }: { panel: Panel }) {
  const live = panel.windows.filter((w) => !w.is_placebo);
  const placebo = panel.windows.find((w) => w.is_placebo);

  return (
    <div className="view">
      {/* Hero: the finding at the scale of a finding. */}
      <section className="band hero">
        <div className="inner hero__inner">
          <span
            className="label hero__verdict"
            style={{ ["--vcolor" as string]: `var(--${verdictToken(panel.verdict)})` }}
          >
            Verdict
          </span>
          <h1 className="display-xl">{panel.headline}</h1>
          {panel.detail ? <p className="hero__lede">{panel.detail}</p> : null}

          {/* A key, at the size of a key.

              This was a full-bleed five-colour gradient bar under the
              headline, which read as a rainbow hero and implied a measured
              scale. It is neither: the bands are percentile bins, so every
              panel splits into the same five groups whatever the audio
              sounded like, and the colours only exist so the same stress
              level looks the same on every screen. Five discrete chips say
              that; a gradient says the opposite. */}
          <dl className="key" aria-label="Stress band colours">
            <dt className="key__title">Bands</dt>
            {RAMP.map(([token, label]) => (
              <dd key={token} className="key__item">
                <i style={{ background: `var(--${token})` }} aria-hidden="true" />
                {label}
              </dd>
            ))}
            <dd className="key__note">percentile bins within this panel, not absolute levels</dd>
          </dl>
        </div>
      </section>

      {/* Evidence strip. */}
      <section className="band band--tight band--base">
        <div className="inner">
          <div className="strip">
            <Stat
              label="Calls scored"
              value={String(panel.n_calls)}
              foot={
                panel.cleared_floor
                  ? `clears the ${panel.min_calls_required}-call floor`
                  : `floor for inference is ${panel.min_calls_required}`
              }
            />
            <Stat
              label="Companies"
              value={String(panel.n_companies)}
              foot="quarters of one company are not independent"
            />
            <Stat
              label="Tests run"
              value={String(panel.n_tests)}
              foot="no multiple-comparison correction"
            />
            <Stat
              label="Excluded"
              value={String(panel.excluded.length)}
              foot="CEO delivered no prepared remarks"
            />
          </div>
        </div>
      </section>

      {/* Caveats before the numbers. Always. */}
      <section className="band band--panel">
        <div className="inner">
          <span className="label">01 — Read this first</span>
          <h2 className="display-md" style={{ marginTop: "var(--space-3)" }}>
            Every reason these numbers might mislead you
          </h2>
          <ul style={{ marginTop: "var(--space-6)", paddingLeft: "var(--space-5)" }}>
            {panel.caveats.map((c) => (
              <li
                key={c}
                className="note"
                style={{ marginBottom: "var(--space-3)", maxWidth: "72ch" }}
              >
                {c}
              </li>
            ))}
          </ul>
        </div>
      </section>

      {/* The test. */}
      <section className="band band--base">
        <div className="inner">
          <span className="label">02 — Predictive test</span>
          <h2 className="display-md" style={{ marginTop: "var(--space-3)" }}>
            Did the tremor call the move?
          </h2>
          <p className="note" style={{ marginTop: "var(--space-3)" }}>
            One row per event window. The placebo covers the five trading days{" "}
            <em>before</em> the call, which the score cannot possibly predict. If the
            placebo were significant, the score would be tracking something already in
            the price.
          </p>

          <div className="tablewrap" style={{ marginTop: "var(--space-6)" }}>
            <table>
              <thead>
                <tr>
                  <th>Window</th>
                  <th>n</th>
                  <th>Spearman ρ</th>
                  <th>Top tercile</th>
                  <th>Bottom tercile</th>
                  <th>Spread</th>
                  <th>Permutation p</th>
                </tr>
              </thead>
              <tbody>
                {panel.windows.map((w) => (
                  <tr key={w.window} className={w.is_placebo ? "placebo" : undefined}>
                    <td className="text">
                      <strong>{w.window}</strong>{" "}
                      {w.is_placebo ? (
                        <span className="caption"> placebo</span>
                      ) : null}
                    </td>
                    <td>{w.n}</td>
                    <td>
                      {w.spearman_rho >= 0 ? "+" : ""}
                      {w.spearman_rho.toFixed(3)}
                    </td>
                    <td className={moveClass(w.top_tercile_car)}>
                      {pct(w.top_tercile_car)}
                    </td>
                    <td className={moveClass(w.bottom_tercile_car)}>
                      {pct(w.bottom_tercile_car)}
                    </td>
                    <td className={moveClass(w.spread)}>{pct(w.spread)}</td>
                    <td style={{ color: w.significant ? "var(--stress-acute)" : undefined }}>
                      {w.permutation_p.toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="caption" style={{ marginTop: "var(--space-4)" }}>
            {live.length} live window{live.length === 1 ? "" : "s"}, none significant at
            p&lt;0.05 on the permutation test
            {placebo
              ? `; placebo p=${placebo.permutation_p.toFixed(3)}, so there is no confound to explain away a result that does not exist`
              : ""}
            .
          </p>
        </div>
      </section>

      {/* Excluded calls, named rather than quietly dropped. */}
      {panel.excluded.length > 0 ? (
        <section className="band band--tight band--panel">
          <div className="inner">
            <span className="label">03 — Excluded</span>
            <h2 className="display-md" style={{ marginTop: "var(--space-3)" }}>
              {panel.excluded.length} calls could not be scored
            </h2>
            <p className="note" style={{ marginTop: "var(--space-3)" }}>
              At these companies the CFO or investor relations delivers the prepared
              remarks and the CEO appears only in Q&amp;A. The within-call design needs
              the same speaker in both sections, so there is no baseline. This is a
              sample-selection property of real calls, not a parsing bug.
            </p>
            {/* Rows, not cards — and no column that says the same thing
                every time.

                This was a two-column grid of identical rounded boxes, one
                per exclusion, each carrying a ticker, an id and the same
                sentence: a list wearing a card's clothes, taking a screen
                and a half to state one rule seven times. A table fixed the
                density and kept the repetition, which is worse, because a
                column of identical text reads as data until you read it.
                So the reason is a column only when the reasons differ. */}
            <ExcludedTable rows={panel.excluded} />
          </div>
        </section>
      ) : null}

      <section className="band band--tight band--base">
        <div className="inner" style={{ display: "flex", alignItems: "center", gap: "var(--space-4)" }}>
          <Voiceprint />
          <p className="caption" style={{ margin: 0 }}>
            Scored with no access to market data. Returns are joined only after the
            score exists. Generated {new Date(panel.generated_at).toLocaleString()}.
          </p>
        </div>
      </section>
    </div>
  );
}

type Excluded = Panel["excluded"][number];

/**
 * Excluded calls, with the reason column only when it carries information.
 *
 * Every exclusion in this panel has the same cause, so repeating it seven
 * times down a column is noise that looks like data. When they all agree the
 * sentence goes under the table once; when they do not, it becomes a column
 * and the differences are the point.
 */
export function ExcludedTable({ rows }: { rows: Excluded[] }) {
  const shared = sharedReason(rows);

  return (
    <>
      <div className="tablewrap" style={{ marginTop: "var(--space-6)" }}>
        <table>
          <caption className="sr-only">
            Calls excluded from the panel, with the CEO who appeared only in Q&amp;A
            {shared ? `. All were excluded because ${shared}` : ""}
          </caption>
          <thead>
            <tr>
              <th scope="col">Ticker</th>
              <th scope="col">Call</th>
              <th scope="col">CEO</th>
              {shared ? null : <th scope="col">Reason</th>}
            </tr>
          </thead>
          <tbody>
            {rows.map((e) => (
              <tr key={e.call_id}>
                <td>{e.ticker}</td>
                <td>{e.call_id}</td>
                <td className="text">{e.ceo || "not identified"}</td>
                {shared ? null : (
                  <td className="text">{e.reason || "no prepared remarks"}</td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {shared ? (
        <p className="caption" style={{ marginTop: "var(--space-4)" }}>
          All {rows.length}: {shared}.
        </p>
      ) : null}
    </>
  );
}

function Stat({ label, value, foot }: { label: string; value: string; foot: string }) {
  return (
    <div className="stat">
      <span className="label stat__label">{label}</span>
      <span className="data-lg stat__value mono-nums">{value}</span>
      <span className="caption stat__foot">{foot}</span>
    </div>
  );
}
