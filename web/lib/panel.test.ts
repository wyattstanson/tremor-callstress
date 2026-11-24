/* node --test. sharedReason decides whether a whole table column exists, so
   its edges are worth pinning. */

import test from "node:test";
import assert from "node:assert/strict";

import { DEFAULT_REASON, sharedReason, type ExcludedRow } from "./panel.ts";

const row = (ticker: string, reason: string): ExcludedRow => ({
  call_id: `${ticker.toLowerCase()}_q1-2026`,
  ticker,
  ceo: "A Person",
  reason,
});

test("one reason shared by every row collapses to that reason", () => {
  const rows = [row("JPM", "no prepared remarks"), row("PEP", "no prepared remarks")];
  assert.equal(sharedReason(rows), "no prepared remarks");
});

test("differing reasons keep the column", () => {
  const rows = [row("JPM", "no prepared remarks"), row("PEP", "audio unavailable")];
  assert.equal(sharedReason(rows), null);
});

test("a single row is still a shared reason", () => {
  assert.equal(sharedReason([row("JPM", "no prepared remarks")]), "no prepared remarks");
});

test("no rows means nothing to say", () => {
  assert.equal(sharedReason([]), null);
});

test("a missing reason falls back rather than rendering an empty cell", () => {
  assert.equal(sharedReason([row("JPM", "")]), DEFAULT_REASON);
});

test("whitespace does not make two identical reasons look different", () => {
  const rows = [row("JPM", "no prepared remarks "), row("PEP", " no prepared remarks")];
  assert.equal(sharedReason(rows), "no prepared remarks");
});

test("a blank reason and the fallback text are the same reason", () => {
  assert.equal(sharedReason([row("JPM", ""), row("PEP", DEFAULT_REASON)]), DEFAULT_REASON);
});
