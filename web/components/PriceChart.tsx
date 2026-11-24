"use client";

import {
  eventIndex as findEventIndex,
  normalise,
  symmetricRange,
  ticksFor,
  type Point,
} from "@/lib/chart";

export type { Point };

interface Props {
  points: Point[];
  /** Trading day the market could first react. Marked with a rule. */
  eventDay: string;
  ticker: string;
}

/**
 * Price around one earnings call, as percent change from the window's first
 * close.
 *
 * Two deliberate decisions, both about not overstating things.
 *
 * NORMALISED, NOT ABSOLUTE. Plotting raw price forces a choice between a
 * zero-based axis, which flattens three weeks of trading into a straight line,
 * and a truncated one, which exaggerates every wiggle. Percent change from the
 * first close dodges both: zero is a real reference the reader can name, the
 * axis starts there honestly, and two tickers become comparable.
 *
 * SYMMETRIC Y RANGE. The scale is centred on zero and padded to the larger of
 * the two excursions, so a 2% rise and a 2% fall occupy the same distance. An
 * axis fitted tightly to the data would make a small move look dramatic
 * whenever the series happened to be quiet.
 *
 * Colour never carries meaning alone: the move is stated in text beside the
 * chart, and the event day is marked with a rule and a label, not a hue.
 */
export default function PriceChart({ points, eventDay, ticker }: Props) {
  const W = 760;
  const H = 300;
  const M = { top: 20, right: 20, bottom: 40, left: 56 };

  const first = points[0];
  if (!first || points.length < 2) {
    return (
      <p className="note">
        Not enough price history returned for {ticker} in this window.
      </p>
    );
  }

  // The axis maths lives in lib/chart.ts so it can be tested; see
  // lib/chart.test.ts for why the range is symmetric and normalised.
  const series = normalise(points);
  const yMax = symmetricRange(series);
  const innerW = W - M.left - M.right;
  const innerH = H - M.top - M.bottom;

  const x = (i: number) => M.left + (i / (series.length - 1)) * innerW;
  const y = (v: number) => M.top + innerH / 2 - (v / yMax) * (innerH / 2);

  const path = series.map((s, i) => `${i === 0 ? "M" : "L"}${x(s.i)} ${y(s.pct)}`).join(" ");

  const eventIndex = findEventIndex(series, eventDay);
  const last = series[series.length - 1];
  const net = last ? last.pct : 0;
  const stroke = net >= 0 ? "var(--market-up)" : "var(--market-down)";

  const ticks = ticksFor(yMax);

  return (
    <figure style={{ margin: 0 }}>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        width="100%"
        role="img"
        aria-label={`${ticker} price, percent change from ${first.date}. Net ${net.toFixed(2)} percent over the window. Earnings reaction day ${eventDay}.`}
        style={{ display: "block" }}
      >
        {ticks.map((t) => (
          <g key={t}>
            <line
              x1={M.left}
              x2={W - M.right}
              y1={y(t)}
              y2={y(t)}
              stroke={t === 0 ? "var(--border-strong)" : "var(--border-subtle)"}
              strokeWidth={1}
            />
            <text
              x={M.left - 10}
              y={y(t) + 4}
              textAnchor="end"
              fill="var(--ink-lo)"
              fontSize="11"
              fontFamily="var(--font-mono)"
            >
              {t >= 0 ? "+" : ""}
              {t.toFixed(1)}
            </text>
          </g>
        ))}

        {/* The reaction day. A rule plus a label: never colour alone. */}
        {eventIndex >= 0 ? (
          <g>
            <line
              x1={x(eventIndex)}
              x2={x(eventIndex)}
              y1={M.top}
              y2={M.top + innerH}
              stroke="var(--brand)"
              strokeWidth={1.5}
              strokeDasharray="4 4"
            />
            <text
              x={x(eventIndex) + 6}
              y={M.top + 12}
              fill="var(--brand-text)"
              fontSize="11"
              fontWeight="600"
              fontFamily="var(--font-sans)"
            >
              call
            </text>
          </g>
        ) : null}

        <path d={path} fill="none" stroke={stroke} strokeWidth={2} strokeLinejoin="round" />

        {eventIndex >= 0 && series[eventIndex] ? (
          <circle
            cx={x(eventIndex)}
            cy={y(series[eventIndex]!.pct)}
            r={4.5}
            fill="var(--surface-base)"
            stroke={stroke}
            strokeWidth={2}
          />
        ) : null}

        {/* x axis: first, event, last. Three labels, not a crowded ruler. */}
        {[0, eventIndex, series.length - 1]
          .filter((i, pos, arr) => i >= 0 && arr.indexOf(i) === pos)
          .map((i) => (
            <text
              key={i}
              x={x(i)}
              y={H - 16}
              textAnchor={i === 0 ? "start" : i === series.length - 1 ? "end" : "middle"}
              fill="var(--ink-lo)"
              fontSize="11"
              fontFamily="var(--font-mono)"
            >
              {series[i]?.date.slice(5)}
            </text>
          ))}

        <text
          x={14}
          y={M.top + innerH / 2}
          fill="var(--ink-mid)"
          fontSize="11"
          fontFamily="var(--font-sans)"
          transform={`rotate(-90 14 ${M.top + innerH / 2})`}
          textAnchor="middle"
        >
          % change from {first.date}
        </text>
      </svg>

      <figcaption className="caption" style={{ marginTop: "var(--space-3)" }}>
        {ticker} close, percent change from {first.date}. The dashed rule marks{" "}
        {eventDay}, the first session that could price the call. Axis is centred on
        zero and scaled symmetrically, so a rise and a fall of equal size look equal.
        Raw close prices, not market-adjusted — the abnormal return in the panel
        subtracts the benchmark, this chart does not.
      </figcaption>
    </figure>
  );
}
