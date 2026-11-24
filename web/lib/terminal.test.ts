/* node --test. The command grammar is the whole interface of the terminal,
   so every accepted form and every rejection gets a case. */

import test from "node:test";
import assert from "node:assert/strict";

import {
  parseCommand,
  sortSecurities,
  wrapIndex,
  type SecurityRow,
} from "./terminal.ts";

const ROWS: SecurityRow[] = [
  { call_id: "aapl_q3-2026", ticker: "AAPL", call_date: "2026-07-30" },
  { call_id: "aapl_q4-2026", ticker: "AAPL", call_date: "2026-11-02" },
  { call_id: "mcd_q1-2026", ticker: "MCD", call_date: "2026-05-07" },
];

test("a bare ticker loads that security's most recent call", () => {
  assert.deepEqual(parseCommand("AAPL", ROWS), { kind: "load", callId: "aapl_q4-2026" });
});

test("ticker matching is case insensitive", () => {
  assert.deepEqual(parseCommand("aapl", ROWS), { kind: "load", callId: "aapl_q4-2026" });
});

test("a trailing GO is accepted and ignored", () => {
  for (const line of ["AAPL <GO>", "AAPL GO", "AAPL <go>"]) {
    assert.deepEqual(parseCommand(line, ROWS), { kind: "load", callId: "aapl_q4-2026" }, line);
  }
});

test("a quarter narrows the match", () => {
  assert.deepEqual(parseCommand("AAPL Q3", ROWS), { kind: "load", callId: "aapl_q3-2026" });
});

test("the quarter is accepted however it is typed", () => {
  for (const line of ["AAPL q3-2026", "AAPL 2026Q3", "AAPL Q3 <GO>"]) {
    assert.deepEqual(parseCommand(line, ROWS), { kind: "load", callId: "aapl_q3-2026" }, line);
  }
});

test("an exact call id always wins, so anything on screen can be typed back", () => {
  assert.deepEqual(parseCommand("mcd_q1-2026", ROWS), {
    kind: "load",
    callId: "mcd_q1-2026",
  });
});

test("an unknown ticker says so and names it", () => {
  const out = parseCommand("TSLA", ROWS);
  assert.equal(out.kind, "error");
  assert.match((out as { message: string }).message, /TSLA/);
});

test("a known ticker with a quarter that is not in the panel is a distinct error", () => {
  const out = parseCommand("MCD Q4", ROWS);
  assert.equal(out.kind, "error");
  assert.match((out as { message: string }).message, /not in this panel/);
});

test("an empty line does nothing rather than erroring", () => {
  assert.deepEqual(parseCommand("   ", ROWS), { kind: "noop" });
});

test("help is reachable by word and by question mark", () => {
  assert.deepEqual(parseCommand("HELP", ROWS), { kind: "help" });
  assert.deepEqual(parseCommand("?", ROWS), { kind: "help" });
});

test("next and prev move the selection", () => {
  assert.deepEqual(parseCommand("NEXT", ROWS), { kind: "move", delta: 1 });
  assert.deepEqual(parseCommand("P", ROWS), { kind: "move", delta: -1 });
});

test("securities sort by ticker, then newest call first", () => {
  assert.deepEqual(
    sortSecurities(ROWS).map((r) => r.call_id),
    ["aapl_q4-2026", "aapl_q3-2026", "mcd_q1-2026"],
  );
});

test("the selection index wraps in both directions", () => {
  assert.equal(wrapIndex(3, 3), 0);
  assert.equal(wrapIndex(-1, 3), 2);
  assert.equal(wrapIndex(0, 0), 0, "an empty list must not divide by zero");
});
