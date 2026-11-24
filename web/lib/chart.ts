/* Pure maths behind PriceChart, kept out of the component so it can be tested.
   Run: npm run test  (node:test, native TypeScript — no test dependency) */

export interface Point {
  date: string;
  close: number;
}

export interface Normalised {
  i: number;
  date: string;
  /** Percent change from the first close in the window. */
  pct: number;
}

/**
 * Percent change from the window's first close.
 *
 * Plotting raw price forces a bad choice: a zero-based axis flattens three
 * weeks of trading into a line, and a truncated one exaggerates every wiggle.
 * Normalising dodges both — zero becomes a reference the reader can name, and
 * two tickers become comparable.
 */
export function normalise(points: Point[]): Normalised[] {
  const first = points[0];
  if (!first || first.close === 0) return [];
  const base = first.close;
  return points.map((p, i) => ({
    i,
    date: p.date,
    pct: ((p.close - base) / base) * 100,
  }));
}

/**
 * Half-height of a symmetric y range, in percent.
 *
 * Symmetric so a 2% rise and a 2% fall occupy the same distance. An axis
 * fitted tightly to the data would make a small move look dramatic whenever
 * the series happened to be quiet, which is a claim rather than a style.
 * The floor keeps a near-flat series from being magnified into noise.
 */
export function symmetricRange(series: Normalised[], floor = 0.5, pad = 1.15): number {
  const peak = Math.max(...series.map((s) => Math.abs(s.pct)), floor);
  return peak * pad;
}

/**
 * Index of the first session on or after the reaction day.
 *
 * On or after, not equal: the reaction day can fall on a weekend or a market
 * holiday, and the move then shows up on the next session that traded.
 * Returns -1 when the window ends before that day.
 */
export function eventIndex(series: Normalised[], eventDay: string): number {
  return series.findIndex((s) => s.date >= eventDay);
}

/** Gridline values for a symmetric range: the ends, the halves and zero. */
export function ticksFor(yMax: number): number[] {
  return [-yMax, -yMax / 2, 0, yMax / 2, yMax];
}
