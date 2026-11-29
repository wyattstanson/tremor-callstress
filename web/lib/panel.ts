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
