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

/**
 * Function mnemonics, each naming one window of the workspace. Typed alone
 * they bring that window up; typed after a ticker ("UNH GP") they load the
 * security and then bring it up, which is the order a terminal user types.
 */
export const FUNCTIONS = {
  GP: "Price chart, daily bars either side of the call",
  GIP: "Intraday price chart, five-minute bars",
  DES: "Description of the loaded call",
  QM: "Quote monitor, last close per issuer",
  WCLK: "World clocks",
  RANK: "Rank tests, Spearman rho per window",
  CAR: "Abnormal-return monitor, sorted by stress",
  SCAT: "Stress against abnormal return",
  BAND: "The panel by stress band",
  ISS: "Issuers, daily close since spring",
  EVT: "Calls scored, newest first",
  MSG: "Messages, newest first",
} as const;

export type Fn = keyof typeof FUNCTIONS;

export function isFn(token: string): token is Fn {
  return Object.prototype.hasOwnProperty.call(FUNCTIONS, token);
}

/** Yellow-key words a terminal user types out of habit. Every security in
 *  this panel is a US equity, so they carry nothing and are dropped. */
const NOISE = new Set(["US", "EQUITY", "EQ"]);

export type Command =
  | { kind: "load"; callId: string; fn?: Fn }
  | { kind: "fn"; fn: Fn }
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

  const [head, ...tail] = line.split(/\s+/);
  const ticker = (head ?? "").toUpperCase();
  const matches = rows.filter((r) => r.ticker.toUpperCase() === ticker);
  if (matches.length === 0) {
    // A ticker always wins over a mnemonic, so a mnemonic is only tried once
    // the word has failed as a security.
    if (tail.length === 0 && isFn(ticker)) return { kind: "fn", fn: ticker };
    return { kind: "error", message: `${ticker}: no scored call for that security` };
  }

  const rest = tail.filter((t) => !NOISE.has(t.toUpperCase()));
  const fn = rest.map((t) => t.toUpperCase()).find(isFn);
  const then = fn ? { fn } : {};

  const wanted = rest.map(quarterKey).find((k): k is string => k !== null);
  if (wanted) {
    const hit = matches.find((r) => r.call_id.toLowerCase().includes(wanted.toLowerCase()));
    if (!hit) {
      return {
        kind: "error",
        message: `${ticker} ${wanted.toUpperCase()}: not in this panel`,
      };
    }
    return { kind: "load", callId: hit.call_id, ...then };
  }

  // No quarter given: the most recent call for that security.
  const latest = [...matches].sort((a, b) => b.call_date.localeCompare(a.call_date))[0];
  return { kind: "load", callId: latest!.call_id, ...then };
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
