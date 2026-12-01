"use client";

import { motion, useReducedMotion } from "motion/react";
import { useMemo } from "react";
import type { BandKey, CallRow } from "@/lib/api";
import { callLabel } from "@/lib/panel";
import { linear, swarmLevels, symmetricDomain, ticks } from "@/lib/plot";

const BANDS: [BandKey, string][] = [
  ["calm", "Calm"],
  ["composed", "Composed"],
  ["elevated", "Elevated"],
  ["strained", "Strained"],
  ["acute", "Acute"],
];

/** Vertical distance between stacked dots, in px. A 10px dot plus a 2px ring. */
const ROW = 13;

interface Props {
  rows: CallRow[];
  active: string | null;
  onActive: (callId: string | null) => void;
  onPick: (callId: string) => void;
}

/**
 * Every call in the panel on one axis: the shape of the panel at a glance,
 * before the table gives it row by row.
 *
 * Position is the encoding. Colour repeats the band, which is a percentile
 * bin, so it is redundant with position by construction, and two of the
 * five band colours are close enough that colour alone would not separate
 * them; the band names under the axis do that. Dots that would overlap
 * stack upward, deterministically, so the panel draws the same picture
 * every time.
 *
 * Hovering a dot lights its row in the table and the other way round.
 * Clicking one takes the reader to its row.
 */
export default function StressStrip({ rows, active, onActive, onPick }: Props) {
  const reduce = useReducedMotion();
  const domain = useMemo(() => symmetricDomain(rows.map((r) => r.composite)), [rows]);
  const x = linear(domain, [0, 100]);
  const span = domain[1] - domain[0];
  // About 1.1% of the width is one dot at a typical desktop width.
  const levels = useMemo(() => swarmLevels(rows.map((r) => r.composite), span * 0.011), [rows, span]);
  const height = (Math.max(0, ...levels) + 1) * ROW + 6;

  // Each band's label sits under the middle of its own dots.
  const bandAt = BANDS.map(([key, name]) => {
    const xs = rows.filter((r) => r.band_key === key).map((r) => r.composite).sort((a, b) => a - b);
    return { key, name, at: xs.length ? x(xs[Math.floor(xs.length / 2)]!) : null };
  });

  return (
    <figure className="strip2">
      <figcaption className="strip2__cap">
        <span className="eyebrow eyebrow--quiet">
          <i aria-hidden="true" />
          The panel at a glance
        </span>
        <span>
          Each dot is one call, placed by its stress score. Point at one to find it in the table.
        </span>
      </figcaption>
      <div className="strip2__plot" style={{ height }}>
        <i className="strip2__zero" style={{ left: `${x(0)}%` }} aria-hidden="true" />
        {rows.map((r, i) => {
          const { ticker, period } = callLabel(r.call_id);
          const on = active === r.call_id;
          const at = x(r.composite);
          const side = at < 25 ? " strip2__dot--l" : at > 75 ? " strip2__dot--r" : "";
          return (
            <motion.button
              type="button"
              key={r.call_id}
              className={`strip2__dot${side}${on ? " is-on" : ""}`}
              style={{
                left: `${at}%`,
                bottom: levels[i]! * ROW,
                background: `var(--stress-${r.band_key})`,
              }}
              aria-label={`${ticker} ${period}: stress ${r.composite.toFixed(3)}, ${r.band_label}. Show in table`}
              onMouseEnter={() => onActive(r.call_id)}
              onMouseLeave={() => onActive(null)}
              onFocus={() => onActive(r.call_id)}
              onBlur={() => onActive(null)}
              onClick={() => onPick(r.call_id)}
              initial={reduce ? false : { opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ type: "spring", stiffness: 260, damping: 24, delay: 0.6 + i * 0.018 }}
            >
              <span className="strip2__tip" aria-hidden="true">
                <b>{ticker}</b> {period} · {r.composite >= 0 ? "+" : ""}
                {r.composite.toFixed(3)} · {r.band_label}
              </span>
            </motion.button>
          );
        })}
      </div>
      <div className="strip2__axis" aria-hidden="true">
        {ticks(domain[0], domain[1], span / 4).map((t) => (
          <i key={t} style={{ left: `${x(t)}%` }}>
            {t > 0 ? "+" : ""}
            {Number(t.toFixed(2))}
          </i>
        ))}
      </div>
      <div className="strip2__bands" aria-hidden="true">
        {bandAt.map((b) =>
          b.at === null ? null : (
            <span key={b.key} style={{ left: `${b.at}%` }}>
              <i style={{ background: `var(--stress-${b.key})` }} />
              {b.name}
            </span>
          ),
        )}
      </div>
    </figure>
  );
}
