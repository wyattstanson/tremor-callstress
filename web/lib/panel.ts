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
