/* Command line for the market terminal.
   Parsing is pure and lives here so the grammar can be tested without a DOM.

   The grammar is deliberately small. A terminal that accepts a dozen verbs
   nobody remembers is worse than one that accepts a ticker, because the whole
   point is typing four characters instead of hunting a dropdown. */

export interface SecurityRow {
  call_id: string;
  ticker: string;
  call_date: string;
}

export type Command =
  | { kind: "load"; callId: string }
  | { kind: "help" }
  | { kind: "move"; delta: number }
  | { kind: "noop" }
  | { kind: "error"; message: string };

/** Bloomberg users end a command with GO; accept it and ignore it. */
const GO = /\s*(<\s*go\s*>|\bgo\b)\s*$/i;

/** "q3", "q3-2026", "2026q3" — the quarter token, however it is typed. */
const QUARTER = /^(?:q([1-4])(?:-?(\d{4}))?|(\d{4})q([1-4]))$/i;

function quarterKey(token: string): string | null {
  const m = QUARTER.exec(token);
  if (!m) return null;
  const q = m[1] ?? m[4];
  const year = m[2] ?? m[3];
  return year ? `q${q}-${year}` : `q${q}`;
}

/**
 * Resolve a typed line against the loaded securities.
 *
 * Matching is on the ticker first and the quarter second, because that is the
 * order a person says it ("Apple, Q3"). An ambiguous ticker resolves to the
 * most recent call rather than erroring: the list is sorted and the user can
 * see what was picked, so a hard failure here would be pedantry.
 */
export function parseCommand(raw: string, rows: SecurityRow[]): Command {
  const line = raw.trim().replace(GO, "").trim();
  if (!line) return { kind: "noop" };

  const upper = line.toUpperCase();
  if (upper === "HELP" || line === "?") return { kind: "help" };
  if (upper === "NEXT" || upper === "N") return { kind: "move", delta: 1 };
  if (upper === "PREV" || upper === "P") return { kind: "move", delta: -1 };

  // An exact call id always wins, so anything shown on screen can be typed back.
  const exact = rows.find((r) => r.call_id.toLowerCase() === line.toLowerCase());
  if (exact) return { kind: "load", callId: exact.call_id };

  const [head, ...rest] = line.split(/\s+/);
  const ticker = (head ?? "").toUpperCase();
  const matches = rows.filter((r) => r.ticker.toUpperCase() === ticker);
  if (matches.length === 0) {
    return { kind: "error", message: `${ticker}: no scored call for that security` };
  }

  const wanted = rest.map(quarterKey).find((k): k is string => k !== null);
  if (wanted) {
    const hit = matches.find((r) => r.call_id.toLowerCase().includes(wanted.toLowerCase()));
    if (!hit) {
      return {
        kind: "error",
        message: `${ticker} ${wanted.toUpperCase()}: not in this panel`,
      };
    }
    return { kind: "load", callId: hit.call_id };
  }

  // No quarter given: the most recent call for that security.
  const latest = [...matches].sort((a, b) => b.call_date.localeCompare(a.call_date))[0];
  return { kind: "load", callId: latest!.call_id };
}

/** Securities list order: ticker, then most recent call first. */
export function sortSecurities<T extends SecurityRow>(rows: T[]): T[] {
  return [...rows].sort(
    (a, b) => a.ticker.localeCompare(b.ticker) || b.call_date.localeCompare(a.call_date),
  );
}

/** Wrap an index into range, so arrow keys cycle rather than stick. */
export function wrapIndex(index: number, length: number): number {
  if (length <= 0) return 0;
  return ((index % length) + length) % length;
}
