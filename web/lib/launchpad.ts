/* Pure helpers behind the market workspace.

   Everything the workspace draws is computed here first, so each number on
   the screen can be asserted without a DOM: the price split into its large
   and small digits, the heat of a return cell, the high/low/average legend
   over the chart, the sunburst's arcs and the sparkline paths. The
   components only turn these shapes into elements. */

import type { Candle } from "./candles.ts";

/* ---- issuers ------------------------------------------------------------ */

/** Display names for the panel's issuers. A ticker not listed shows as itself. */
export const ISSUERS: Record<string, string> = {
  AAPL: "Apple",
  AMZN: "Amazon.com",
  GOOGL: "Alphabet",
  JNJ: "Johnson & Johnson",
  KO: "Coca-Cola",
  MCD: "McDonald's",
  META: "Meta Platforms",
  MSFT: "Microsoft",
  NVDA: "NVIDIA",
  PG: "Procter & Gamble",
  UNH: "UnitedHealth",
  WMT: "Walmart",
};

export function issuerName(ticker: string): string {
  return ISSUERS[ticker.toUpperCase()] ?? ticker.toUpperCase();
}

/* ---- numbers ------------------------------------------------------------ */

/**
 * A price as a dealing screen prints it: the whole part large, the decimals
 * small and raised. Rounds first, so 99.996 is "100" and ".00", not "99" and
 * "1.00".
 */
export function splitPrice(value: number, digits = 2): { whole: string; dec: string } {
  if (!Number.isFinite(value)) return { whole: "–", dec: "" };
  const fixed = Math.abs(value).toFixed(digits);
  const [whole, dec] = fixed.split(".");
  return { whole: `${value < 0 && Number(fixed) !== 0 ? "−" : ""}${whole}`, dec: dec ? `.${dec}` : "" };
}

/** Signed with a true minus sign, the way the terminal prints every change. */
export function signed(value: number, digits = 2): string {
  if (!Number.isFinite(value)) return "–";
  const s = Math.abs(value).toFixed(digits);
  if (Number(s) === 0) return s;
  return `${value > 0 ? "+" : "−"}${s}`;
}

/** A fraction as a signed percentage: 0.0225 → "+2.25%". Null is a dash. */
export function signedPct(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "–";
  return `${signed(value * 100, digits)}%`;
}

/**
 * How strongly to tint a return cell, 0 to 1.
 *
 * Square-root scaled against a cap, so a 1% move is visible next to a 15%
 * one instead of vanishing: a linear scale would leave most of the panel
 * black and make the three outliers the whole picture. Missing is 0, which
 * draws as the empty cell it is.
 */
export function heat(value: number | null | undefined, cap = 0.1): number {
  if (value === null || value === undefined || !Number.isFinite(value) || cap <= 0) return 0;
  return Math.sqrt(Math.min(1, Math.abs(value) / cap));
}

/* ---- the chart legend ---------------------------------------------------- */

export interface ChartStats {
  last: number;
  high: number;
  highAt: string;
  low: number;
  lowAt: string;
  average: number;
}

/**
 * Last, high, low and average close over the bars on screen, with the bar
 * each extreme came from. Closes, not wicks: the legend describes the line a
 * reader sees, and the high of a wick is a price nobody held at the bell.
 */
export function chartStats(candles: Candle[]): ChartStats | null {
  if (candles.length === 0) return null;
  let hi = candles[0]!;
  let lo = candles[0]!;
  let sum = 0;
  for (const k of candles) {
    if (k.c > hi.c) hi = k;
    if (k.c < lo.c) lo = k;
    sum += k.c;
  }
  return {
    last: candles[candles.length - 1]!.c,
    high: hi.c,
    highAt: hi.t,
    low: lo.c,
    lowAt: lo.t,
    average: sum / candles.length,
  };
}

/** "2026-07-16" → "07/16/26"; "2026-07-16T10:35:00" → "10:35". */
export function stamp(t: string): string {
  if (t.length > 10) return t.slice(11, 16);
  const [y, m, d] = t.split("-");
  return y && m && d ? `${m}/${d}/${y.slice(2)}` : t;
}

/* ---- chart sizing ------------------------------------------------------- */

/**
 * The drawing size for a chart in a box `width` pixels wide.
 *
 * The width is the box's own, so one viewBox unit is one pixel and text
 * draws at its stated size. The height follows the width at `ratio`,
 * between a floor that keeps a phone chart readable and the caller's
 * maximum. A box not yet measured (0, NaN) gets the minimum width.
 */
export function fitBox(
  width: number,
  maxHeight: number,
  ratio: number,
  minWidth = 300,
  minHeight = 200,
): { w: number; h: number } {
  const w = Math.max(minWidth, Number.isFinite(width) ? Math.round(width) : 0);
  const h = Math.round(Math.min(maxHeight, Math.max(minHeight, w * ratio)));
  return { w, h };
}

/** Width of a line of monospace text: every glyph is 0.62 em, a shade over
 *  the 0.6 most mono faces use, so an estimate never comes up short. */
export function monoWidth(text: string, px: number): number {
  return [...text].length * px * 0.62;
}

/**
 * Whether a left-aligned caption and a right-aligned readout share one line
 * across `space` pixels, with `gap` between them. A phone-width chart
 * cannot fit both, and the readout drops to its own line instead.
 */
export function fitsOneLine(left: string, leftPx: number, right: string, rightPx: number, space: number, gap = 16): boolean {
  return monoWidth(left, leftPx) + gap + monoWidth(right, rightPx) <= space;
}

/* ---- clocks ------------------------------------------------------------- */

export interface ZoneTime {
  hm: string;
  s: string;
  day: string;
  offset: string;
}

/**
 * Wall time in a zone, from the browser's own tz database. No hand-kept
 * offsets: daylight saving moves on different dates in London, New York and
 * Sydney, and a table here would be wrong twice a year.
 */
export function zoneTime(now: Date, timeZone: string): ZoneTime {
  const parts = new Intl.DateTimeFormat("en-US", {
    timeZone,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    weekday: "short",
    day: "2-digit",
    hourCycle: "h23",
    timeZoneName: "shortOffset",
  }).formatToParts(now);
  const get = (type: string) => parts.find((p) => p.type === type)?.value ?? "";
  // Browsers print "GMT" for a zero offset and Node's ICU prints "GMT+0";
  // both are the same zone and both read as ±0 here.
  const raw = get("timeZoneName").replace("GMT", "");
  const zero = raw === "" || /^[+-]0$/.test(raw);
  return {
    hm: `${get("hour")}:${get("minute")}`,
    s: get("second"),
    day: `${get("weekday")} ${get("day")}`,
    offset: `UTC${zero ? "±0" : raw.replace("-", "−")}`,
  };
}

/* ---- sparklines --------------------------------------------------------- */

/** An SVG path through the values, filling the box with a small inset. */
export function sparkPath(values: number[], width: number, height: number, inset = 2): string {
  if (values.length === 0) return "";
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = hi - lo || 1;
  const step = values.length > 1 ? (width - inset * 2) / (values.length - 1) : 0;
  return values
    .map((v, i) => {
      const x = inset + i * step;
      const y = inset + (1 - (v - lo) / span) * (height - inset * 2);
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join("");
}

/**
 * Where each date falls in a series of bar stamps: the index of the first
 * bar on or after it, or -1 when it is past the end. A call on a weekend or
 * holiday lands on the next session, which is when it could be priced.
 */
export function indicesOf(dates: string[], stamps: string[]): number[] {
  return dates.map((d) => stamps.findIndex((s) => s.slice(0, 10) >= d));
}

/* ---- the sunburst ------------------------------------------------------- */

export interface Arc {
  key: string;
  a0: number;
  a1: number;
}

/** An annular sector from angle a0 to a1 (radians, clockwise from twelve). */
export function arcPath(cx: number, cy: number, r0: number, r1: number, a0: number, a1: number): string {
  // toFixed keeps the sign of a value that rounds to zero, and cos(π/2) is
  // 6e-17, so without the +0 the path would read "-0.00".
  const n = (v: number) => (Math.abs(v) < 0.005 ? 0 : v).toFixed(2);
  const pt = (r: number, a: number) => `${n(cx + r * Math.sin(a))},${n(cy - r * Math.cos(a))}`;
  const large = a1 - a0 > Math.PI ? 1 : 0;
  return (
    `M${pt(r1, a0)}A${r1},${r1} 0 ${large} 1 ${pt(r1, a1)}` +
    `L${pt(r0, a1)}A${r0},${r0} 0 ${large} 0 ${pt(r0, a0)}Z`
  );
}

/**
 * Split the circle among groups by count, then each group among its members.
 *
 * Every member gets an equal slice, so the outer ring is a count, not a
 * magnitude: what it shows is how many calls in each band rose and how many
 * fell. A gap is taken out of every slice so neighbours never touch.
 */
export function rings<T>(
  groups: { key: string; members: T[] }[],
  memberKey: (m: T) => string,
  gap = 0.012,
): { inner: Arc[]; outer: (Arc & { member: T })[] } {
  const total = groups.reduce((n, g) => n + g.members.length, 0);
  const inner: Arc[] = [];
  const outer: (Arc & { member: T })[] = [];
  if (total === 0) return { inner, outer };
  const per = (Math.PI * 2) / total;
  let at = 0;
  for (const g of groups) {
    if (g.members.length === 0) continue;
    const start = at;
    for (const m of g.members) {
      outer.push({ key: memberKey(m), a0: at + gap / 2, a1: at + per - gap / 2, member: m });
      at += per;
    }
    inner.push({ key: g.key, a0: start + gap, a1: at - gap });
  }
  return { inner, outer };
}

/* ---- labels ------------------------------------------------------------- */

/** The return windows, as the workspace names them. */
export const WINDOWS = [
  { key: "car_0_0", bracket: "[0,0]", short: "D0", long: "Day 0" },
  { key: "car_0_1", bracket: "[0,1]", short: "D0–1", long: "Days 0–1" },
  { key: "car_0_5", bracket: "[0,5]", short: "D0–5", long: "Days 0–5" },
  { key: "car_pre", bracket: "[-5,-1]", short: "Pre", long: "Days −5 to −1" },
] as const;

export type WindowKey = (typeof WINDOWS)[number]["key"];

/** "before_open" → "BMO", "after_close" → "AMC", the desk abbreviations. */
export function timingCode(timing: string): string {
  if (timing === "before_open") return "BMO";
  if (timing === "after_close") return "AMC";
  return timing.replace(/_/g, " ").toUpperCase();
}

/** "ch_linguistic" → "Linguistic". */
export function channelName(key: string): string {
  const bare = key.replace(/^ch_/, "").replace(/_/g, " ");
  return bare.charAt(0).toUpperCase() + bare.slice(1);
}
