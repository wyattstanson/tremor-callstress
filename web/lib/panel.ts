/* Small decisions the views make about panel data.

   Pure and here rather than inside a component so they can be asserted
   without rendering: each one changes what a reader is shown, which is
   exactly the kind of rule that should not live in JSX. */

export interface ExcludedRow {
  call_id: string;
  ticker: string;
  ceo: string;
  reason: string;
}

/** What to show when a row has no recorded reason. */
export const DEFAULT_REASON = "no prepared remarks";

/**
 * The one reason every excluded call shares, or null when they differ.
 *
 * Drives whether "Reason" is a table column. Repeating one sentence down
 * seven rows reads as data until you read it; stating it once under the
 * table says the same thing and admits it is a single rule. The moment two
 * calls are excluded for different reasons, the differences are the point
 * and the column earns its place.
 */
export function sharedReason(rows: ExcludedRow[]): string | null {
  if (rows.length === 0) return null;
  const seen = new Set(rows.map((r) => (r.reason || DEFAULT_REASON).trim()));
  return seen.size === 1 ? [...seen][0]! : null;
}

/* ---- call labels ------------------------------------------------------- */

export interface CallLabel {
  ticker: string;
  /** "Q2 2026". Empty when the id does not follow the convention. */
  period: string;
}

/**
 * "unh_q2-2026" as a person would write it: UNH, Q2 2026.
 *
 * Call ids are the study's file stems, which are right for a join key and
 * wrong as the first column a reader scans. An id that does not follow the
 * convention is shown as it is, upper-cased, rather than guessed at.
 */
export function callLabel(callId: string): CallLabel {
  const m = /^([a-z0-9.]+)_q([1-4])-(\d{4})$/i.exec(callId.trim());
  if (!m) return { ticker: callId.trim().toUpperCase(), period: "" };
  return { ticker: m[1]!.toUpperCase(), period: `Q${m[2]} ${m[3]}` };
}

/* ---- excluded calls, by company --------------------------------------- */

export interface ExcludedGroup {
  ticker: string;
  /** Usually one person. Two only when the company changed CEO. */
  ceos: string[];
  periods: string[];
}

/** The name with its accents removed, for comparing spellings. */
function fold(name: string): string {
  return name.normalize("NFD").replace(/\p{M}/gu, "").trim().toLowerCase();
}

function hasMarks(name: string): boolean {
  return /\p{M}/u.test(name.normalize("NFD"));
}

/**
 * Excluded calls gathered by company, in the order the study listed them.
 *
 * Seven rows that were three companies said the same thing seven times. One
 * line per company says it three times, with the quarters together, which
 * is also what the exclusion rule is about: a company, not a call.
 *
 * Names are compared without accents, because the source transcripts spell
 * the same chief executive both ways ("Ramon" in one quarter, "Ramón" in
 * another). Listing both would read as two people. The accented spelling is
 * kept when there is one, since that is the person's name.
 */
export function groupExcluded(rows: ExcludedRow[]): ExcludedGroup[] {
  const groups = new Map<string, { ceos: Map<string, string>; periods: string[] }>();
  for (const r of rows) {
    const key = r.ticker.toUpperCase();
    let g = groups.get(key);
    if (!g) {
      g = { ceos: new Map(), periods: [] };
      groups.set(key, g);
    }
    const name = (r.ceo || "").trim();
    if (name) {
      const k = fold(name);
      const held = g.ceos.get(k);
      if (held === undefined || (!hasMarks(held) && hasMarks(name))) g.ceos.set(k, name);
    }
    const period = callLabel(r.call_id).period || r.call_id;
    if (!g.periods.includes(period)) g.periods.push(period);
  }
  return [...groups].map(([ticker, g]) => ({
    ticker,
    ceos: [...g.ceos.values()],
    periods: g.periods,
  }));
}

/* ---- the headline ------------------------------------------------------ */

export type VerdictKind = "underpowered" | "null" | "confounded" | "possible" | "unknown";

export interface Headline {
  kind: VerdictKind;
  /** The sentence set large in the hero. */
  title: string;
  /** One line under it, carrying the numbers the title leaves out. */
  lede: string;
}

/**
 * Classify a verdict string from callstress/eventstudy.py.
 *
 * Matched on the leading phrase the generator writes, because that phrase
 * is the contract: everything after it carries counts that change from run
 * to run, and matching those would break on the next study.
 */
export function verdictKind(verdict: string): VerdictKind {
  const v = verdict.trim().toUpperCase();
  if (v.startsWith("UNDERPOWERED")) return "underpowered";
  if (v.startsWith("NO PREDICTIVE POWER")) return "null";
  if (v.startsWith("CONFOUNDED")) return "confounded";
  if (v.startsWith("POSSIBLE SIGNAL")) return "possible";
  return "unknown";
}

/**
 * The hero sentence for a verdict, in plain English.
 *
 * The machine verdict reads like a log line — all capitals, "window(s)" —
 * which is right for a CSV and wrong as the largest sentence on a page. This
 * rewrites it, under one rule: the plain version may never claim more than
 * the verdict does. A null result means the test found nothing, so it says
 * the voice "did not predict" the stock, never that it "cannot". A possible
 * signal is called possible. The verbatim verdict is still printed under the
 * hero, so nothing here replaces it; it only stops shouting.
 *
 * An unrecognised verdict passes through untouched rather than being
 * guessed at, so a new class added to the study cannot be mislabelled here.
 */
export function headlineFor(verdict: string, nCalls: number): Headline {
  const kind = verdictKind(verdict);
  const calls = `${nCalls} ${nCalls === 1 ? "call" : "calls"}`;
  switch (kind) {
    case "null":
      return {
        kind,
        title: "The CEO's voice did not predict the stock.",
        lede: `Across ${calls}, vocal stress ranked the moves that followed no better than chance.`,
      };
    case "underpowered":
      return {
        kind,
        title: "Too few calls to say anything yet.",
        lede: `${calls} is below the floor for inference, so every number here is descriptive only.`,
      };
    case "confounded":
      return {
        kind,
        title: "The signal was already in the price.",
        lede: `It shows up before the call as well as after, so the score is tracking something else.`,
      };
    case "possible":
      return {
        kind,
        title: "A possible signal, not yet a finding.",
        lede: `A clean placebo across ${calls}, but several tests were run, so one low p-value is weak evidence.`,
      };
    default:
      return { kind, title: verdict.trim(), lede: "" };
  }
}

/* ---- event windows ----------------------------------------------------- */

const SMALL = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
const say = (n: number) => SMALL[n] ?? String(n);

/**
 * "[0,1]" as a sentence: "the reaction day and the day after".
 *
 * Windows are in trading days from the first session that could price the
 * call, which is the study's convention and the bracket notation's. The
 * bracket stays in the chart for anyone checking it against the CSV; this
 * is the line beside it for everyone else. An unfamiliar shape comes back
 * as the bracket rather than a wrong sentence.
 */
export function windowPhrase(window: string): string {
  const m = /^\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]$/.exec(window.trim());
  if (!m) return window;
  const a = Number(m[1]);
  const b = Number(m[2]);
  if (a > b) return window;
  if (a === 0 && b === 0) return "the reaction day";
  if (a === 0 && b === 1) return "the reaction day and the day after";
  if (a === 0 && b > 1) return `the reaction day and ${say(b)} days after`;
  if (b === -1 && a === -1) return "the day before the call";
  if (b === -1 && a < -1) return `the ${say(-a)} days before the call`;
  return window;
}
