/* The seismograph line behind every page head.

   A tremor reading, which is what the product is named for: long stretches
   of low noise, broken by a few short bursts. It is drawn from a seed, so a
   view always gets the same line (a page that re-randomised its background
   on every visit would look like it was loading), and two views with
   different seeds never share one.

   The line starts and ends on the centre line with no amplitude, so two
   copies laid end to end join without a step. The page head drifts a double
   copy sideways forever, which is how the line keeps moving without any
   JavaScript running per frame. */

/** Small, fast, seedable. Same seed, same sequence, on every engine. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SeismoOptions {
  width: number;
  height: number;
  /** Samples across the width. More is finer grain, and a longer path. */
  points?: number;
  /** How many bursts of activity the reading contains. */
  bursts?: number;
  /** Baseline noise as a fraction of the half-height, between bursts. */
  floor?: number;
}

/** The y values of one reading, centred on height/2. Exposed for tests. */
export function seismoSamples(seed: number, opts: SeismoOptions): number[] {
  const { width, height, points = 240, bursts = 3, floor = 0.06 } = opts;
  if (width <= 0 || height <= 0 || points < 2) return [];
  const rand = mulberry32(seed);
  const mid = height / 2;
  const half = height / 2;

  // Burst centres, kept away from the ends so the taper stays clean.
  const centres = Array.from({ length: bursts }, () => 0.12 + rand() * 0.76);
  const widths = centres.map(() => 0.015 + rand() * 0.035);
  const peaks = centres.map(() => 0.45 + rand() * 0.5);

  const ys: number[] = [];
  for (let i = 0; i < points; i++) {
    const x = i / (points - 1);
    // Zero at both ends, one through the middle: the seam is invisible.
    const taper = Math.sin(Math.PI * x);
    let env = floor;
    for (let b = 0; b < bursts; b++) {
      const d = (x - centres[b]!) / widths[b]!;
      env += peaks[b]! * Math.exp(-d * d);
    }
    // Alternate the sign so the trace oscillates rather than drifting.
    const sign = i % 2 === 0 ? 1 : -1;
    const amp = Math.min(1, env) * (0.35 + rand() * 0.65);
    ys.push(mid + sign * amp * half * taper * 0.92);
  }
  return ys;
}

/** An SVG path for one reading, x from 0 to width. */
export function seismoPath(seed: number, opts: SeismoOptions): string {
  const ys = seismoSamples(seed, opts);
  if (ys.length === 0) return "";
  const step = opts.width / (ys.length - 1);
  return ys
    .map((y, i) => `${i === 0 ? "M" : "L"}${(i * step).toFixed(1)},${y.toFixed(1)}`)
    .join("");
}
