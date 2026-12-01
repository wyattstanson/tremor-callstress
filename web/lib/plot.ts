/* Scales for the two small charts outside the terminal: the panel's stress
   strip on Calls and the correlation plot on Verdict. */

/** Maps [d0, d1] onto [r0, r1], clamped, so a stray value cannot leave the plot. */
export function linear(domain: [number, number], range: [number, number]) {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0;
  return (v: number): number => {
    if (!Number.isFinite(v) || span === 0) return (r0 + r1) / 2;
    const t = Math.min(1, Math.max(0, (v - d0) / span));
    return r0 + t * (r1 - r0);
  };
}

/**
 * A symmetric domain around zero for signed scores, rounded out to a tidy
 * step so the end ticks are numbers a reader would write.
 *
 * Symmetric because the stress score is a z-score: zero is "as stressed as
 * the panel average", and an axis that put zero off-centre would make the
 * calm calls look like the exception.
 */
export function symmetricDomain(values: number[], step = 0.25): [number, number] {
  const peak = Math.max(0, ...values.filter(Number.isFinite).map(Math.abs));
  const edge = Math.max(step, Math.ceil(peak / step) * step);
  return [-edge, edge];
}

/** Ticks from lo to hi at step, without float drift (0.30000000000000004). */
export function ticks(lo: number, hi: number, step: number): number[] {
  if (step <= 0 || hi < lo) return [];
  const n = Math.round((hi - lo) / step);
  return Array.from({ length: n + 1 }, (_, i) => Number((lo + i * step).toFixed(6)));
}

/**
 * Stack levels for a one-dimensional dot plot, so close values sit above
 * one another instead of on top of one another.
 *
 * Greedy, in value order: each dot takes the lowest level whose last dot is
 * at least `gap` away. Deterministic, which matters here because the same
 * panel must draw the same picture on every visit. Levels come back in the
 * order of the input.
 */
export function swarmLevels(values: number[], gap: number): number[] {
  const order = values.map((v, i) => [v, i] as const).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const lastOnLevel: number[] = [];
  const out = new Array<number>(values.length).fill(0);
  for (const [v, i] of order) {
    let level = lastOnLevel.findIndex((x) => v - x >= gap);
    if (level === -1) level = lastOnLevel.length;
    lastOnLevel[level] = v;
    out[i] = level;
  }
  return out;
}
