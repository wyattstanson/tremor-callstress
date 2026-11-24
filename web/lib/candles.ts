/* Candlestick geometry and live-series merging.

   Pure on purpose: the chart is an SVG with no layout measurement, so every
   number on it can be computed and asserted without a DOM. The component
   below this file does nothing but turn these shapes into elements.

   The one piece of real logic here is mergeCandles. A polling terminal gets
   the same bar back many times while it is still forming, and the naive
   "append what arrived" produces a chart that grows a duplicate every few
   seconds. The series is keyed by timestamp instead. */

export interface Candle {
  /** ISO date for daily bars, ISO datetime to the second for intraday. */
  t: string;
  o: number;
  h: number;
  l: number;
  c: number;
  v: number | null;
}

export interface Extent {
  lo: number;
  hi: number;
}

/**
 * Price range across the candles, padded so wicks do not touch the frame.
 *
 * Uses high and low, not open and close: a bar whose body is tiny but whose
 * range is huge is exactly the session worth seeing, and clipping its wick
 * would hide it.
 */
export function priceExtent(candles: Candle[], padFraction = 0.06): Extent {
  if (candles.length === 0) return { lo: 0, hi: 1 };
  let lo = Infinity;
  let hi = -Infinity;
  for (const k of candles) {
    if (k.l < lo) lo = k.l;
    if (k.h > hi) hi = k.h;
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return { lo: 0, hi: 1 };
  // A flat series has zero range, which would divide by zero on scaling.
  // Give it a nominal band around the value so it draws as a flat line.
  if (hi === lo) {
    const nudge = Math.abs(hi) * 0.01 || 1;
    return { lo: lo - nudge, hi: hi + nudge };
  }
  const pad = (hi - lo) * padFraction;
  return { lo: lo - pad, hi: hi + pad };
}

export interface Geometry {
  /** Left edge of the candle body. */
  x: number;
  /** Centre line, where the wick sits. */
  cx: number;
  width: number;
  bodyY: number;
  bodyH: number;
  wickY: number;
  wickH: number;
  /** Close at or above open. Flat bars count as up, as every terminal does. */
  up: boolean;
  candle: Candle;
}

/**
 * Lay the candles out across `width` and map prices into `height`.
 *
 * `gap` is a fraction of the slot rather than a pixel count, so the bars stay
 * proportionally spaced whether there are 30 of them or 400.
 */
export function layout(
  candles: Candle[],
  width: number,
  height: number,
  opts: { extent?: Extent; gap?: number; minBody?: number } = {},
): Geometry[] {
  if (candles.length === 0 || width <= 0 || height <= 0) return [];
  const extent = opts.extent ?? priceExtent(candles);
  const gap = opts.gap ?? 0.25;
  const minBody = opts.minBody ?? 1;
  const slot = width / candles.length;
  const barW = Math.max(1, slot * (1 - gap));
  const span = extent.hi - extent.lo;

  const y = (price: number) => ((extent.hi - price) / span) * height;

  return candles.map((k, i) => {
    const x = i * slot + (slot - barW) / 2;
    const top = y(Math.max(k.o, k.c));
    const bottom = y(Math.min(k.o, k.c));
    const wickY = y(k.h);
    const wickH = y(k.l) - wickY;
    return {
      x,
      cx: x + barW / 2,
      width: barW,
      bodyY: top,
      // A doji has o === c and would render as nothing at all; floor the
      // body so the bar is still visible as a single line.
      bodyH: Math.max(minBody, bottom - top),
      wickY,
      wickH: Math.max(minBody, wickH),
      up: k.c >= k.o,
      candle: k,
    };
  });
}

/**
 * Volume bars sharing the candles' horizontal layout.
 *
 * Scaled to the largest bar in view rather than to an absolute figure,
 * because volume across different securities differs by orders of magnitude
 * and a shared scale would flatten every chart but one.
 */
export function volumeLayout(
  geo: Geometry[],
  height: number,
): { x: number; width: number; y: number; h: number; up: boolean }[] {
  const peak = geo.reduce((m, g) => Math.max(m, g.candle.v ?? 0), 0);
  if (peak <= 0 || height <= 0) return [];
  return geo.map((g) => {
    const h = ((g.candle.v ?? 0) / peak) * height;
    return { x: g.x, width: g.width, y: height - h, h, up: g.up };
  });
}

/**
 * Merge a freshly polled series into the one on screen.
 *
 * Two things make this more than a concat. The bar currently forming comes
 * back repeatedly with a changing close, so a matching timestamp must
 * overwrite rather than append. And a poll can return a window that starts
 * later than what is held — a session rolling over, say — so the result is
 * the union by timestamp, in time order, not whichever array is longer.
 *
 * `limit` trims from the oldest end, so a terminal left open all day does
 * not accumulate an unbounded series.
 */
export function mergeCandles(held: Candle[], incoming: Candle[], limit = 0): Candle[] {
  if (incoming.length === 0) return limit > 0 ? held.slice(-limit) : held;
  const byTime = new Map<string, Candle>();
  for (const k of held) byTime.set(k.t, k);
  for (const k of incoming) byTime.set(k.t, k);
  const merged = Array.from(byTime.values()).sort((a, b) => a.t.localeCompare(b.t));
  return limit > 0 ? merged.slice(-limit) : merged;
}

/** Index of the bar on or first after `stamp`; -1 when none is. */
export function indexAt(candles: Candle[], stamp: string): number {
  return candles.findIndex((k) => k.t.slice(0, stamp.length) >= stamp);
}

/**
 * Round price-axis ticks to values a reader would choose.
 *
 * Steps through 1, 2, 2.5 and 5 times a power of ten, which is what makes
 * the labels land on 350.00 and 352.50 rather than 349.87 and 352.41.
 */
export function priceTicks(extent: Extent, count = 5): number[] {
  const span = extent.hi - extent.lo;
  if (!(span > 0) || count < 2) return [];
  const rough = span / (count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rough)));
  const norm = rough / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10) * mag;
  const first = Math.ceil(extent.lo / step) * step;
  const out: number[] = [];
  for (let v = first; v <= extent.hi + step * 1e-9; v += step) {
    // Re-round each tick: repeated addition of a float step drifts, and a
    // label reading 352.50000000000006 is the kind of detail that makes a
    // terminal look unfinished.
    out.push(Number((Math.round(v / step) * step).toFixed(10)));
  }
  return out;
}

export interface SessionState {
  live: boolean;
  /** Short status for the strip: LIVE, DELAYED or CLOSED. */
  label: "LIVE" | "DELAYED" | "CLOSED";
  detail: string;
}

/**
 * Turn the backend's liveness fields into something to put on screen.
 *
 * Three states, not two. A feed that is minutes behind is not closed, and
 * calling it LIVE would be the lie: DELAYED says the data is real and late,
 * which is the usual condition of a free market feed.
 */
export function sessionState(
  live: boolean,
  ageSeconds: number | null,
  lastBarAt: string | null,
): SessionState {
  if (ageSeconds === null || lastBarAt === null) {
    return { live: false, label: "CLOSED", detail: "no session data" };
  }
  const clock = lastBarAt.slice(11, 16);
  if (live) return { live: true, label: "LIVE", detail: `last bar ${clock}` };
  const minutes = Math.round(ageSeconds / 60);
  if (minutes < 90) {
    return { live: false, label: "DELAYED", detail: `${minutes}m behind · ${clock}` };
  }
  return { live: false, label: "CLOSED", detail: `last close ${lastBarAt.slice(0, 10)} ${clock}` };
}

/** Compact volume for an axis label: 1.2M, 843K. */
export function formatVolume(v: number | null): string {
  if (v === null || !Number.isFinite(v)) return "–";
  const abs = Math.abs(v);
  if (abs >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (abs >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (abs >= 1e3) return `${(v / 1e3).toFixed(0)}K`;
  return String(Math.round(v));
}
