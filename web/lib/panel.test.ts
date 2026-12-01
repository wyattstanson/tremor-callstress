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

/* ---- headline ---------------------------------------------------------- */

import { headlineFor, verdictKind } from "./panel.ts";

// The four strings callstress/eventstudy.py actually writes, with the counts
// that vary between runs. Kept verbatim so a change to the generator's
// wording fails here rather than mislabelling the hero.
const VERDICTS = {
  null:
    "NO PREDICTIVE POWER DETECTED across 3 window(s). The stress score did not rank " +
    "subsequent abnormal returns better than chance.",
  underpowered:
    "UNDERPOWERED - 12 calls is below the 30 needed before any p-value here should be " +
    "read as evidence. The numbers below are descriptive only.",
  confounded:
    "CONFOUNDED - 2 window(s) look significant, but the placebo window (before the call) " +
    "is also significant. The score is tracking something already in the price, not " +
    "predicting the move.",
  possible:
    "POSSIBLE SIGNAL in 1 of 3 window(s), with a clean placebo. Note 4 tests were run, " +
    "so treat a single p just under 0.05 with suspicion.",
} as const;

test("every verdict the study writes is recognised", () => {
  for (const [kind, text] of Object.entries(VERDICTS)) {
    assert.equal(verdictKind(text), kind, text.slice(0, 30));
  }
});

test("classification ignores case and leading space", () => {
  assert.equal(verdictKind("  no predictive power detected across 2 window(s)."), "null");
});

test("a verdict nobody has seen before is not guessed at", () => {
  const h = headlineFor("SOMETHING NEW - the study grew a fifth class.", 32);
  assert.equal(h.kind, "unknown");
  assert.equal(h.title, "SOMETHING NEW - the study grew a fifth class.");
});

test("the null headline never claims the voice cannot predict", () => {
  // "no power detected" is about this test, not about the world. A
  // headline saying "cannot" or "does not" would overstate a null result.
  const h = headlineFor(VERDICTS.null, 32);
  assert.match(h.title, /did not predict/);
  assert.doesNotMatch(h.title, /cannot|can't|does not|doesn't|never/i);
});

test("the null lede carries the real count", () => {
  assert.match(headlineFor(VERDICTS.null, 32).lede, /32 calls/);
});

test("a possible signal is never presented as a finding", () => {
  const h = headlineFor(VERDICTS.possible, 32);
  assert.match(h.title, /possible/i);
  assert.match(h.title, /not yet a finding/);
});

test("an underpowered panel says so in the title, not only the small print", () => {
  assert.match(headlineFor(VERDICTS.underpowered, 12).title, /too few/i);
});

test("one call is singular", () => {
  assert.match(headlineFor(VERDICTS.null, 1).lede, /1 call,/);
});

test("no headline uses an em dash", () => {
  // The site bans them in visible copy; the verdict strings use a hyphen.
  for (const text of Object.values(VERDICTS)) {
    const h = headlineFor(text, 32);
    assert.doesNotMatch(h.title + h.lede, /[\u2014\u2013]/);
  }
});

/* ---- call labels ------------------------------------------------------- */

import { callLabel, groupExcluded } from "./panel.ts";

test("a study call id reads as ticker and quarter", () => {
  assert.deepEqual(callLabel("unh_q2-2026"), { ticker: "UNH", period: "Q2 2026" });
  assert.deepEqual(callLabel("googl_q4-2027"), { ticker: "GOOGL", period: "Q4 2027" });
});

test("an id outside the convention passes through rather than being guessed at", () => {
  assert.deepEqual(callLabel("special-event"), { ticker: "SPECIAL-EVENT", period: "" });
  assert.deepEqual(callLabel("aapl_q5-2026"), { ticker: "AAPL_Q5-2026", period: "" });
});

/* ---- excluded, grouped --------------------------------------------------- */

const ex = (call_id: string, ticker: string, ceo: string): ExcludedRow => ({
  call_id,
  ticker,
  ceo,
  reason: "no prepared remarks",
});

test("excluded calls group by company, in the order the study listed them", () => {
  const groups = groupExcluded([
    ex("jpm_q1-2026", "JPM", "Jamie Dimon"),
    ex("nvda_q1-2027", "NVDA", "Jensen Huang"),
    ex("jpm_q2-2026", "JPM", "Jamie Dimon"),
  ]);
  assert.deepEqual(groups, [
    { ticker: "JPM", ceos: ["Jamie Dimon"], periods: ["Q1 2026", "Q2 2026"] },
    { ticker: "NVDA", ceos: ["Jensen Huang"], periods: ["Q1 2027"] },
  ]);
});

test("one person spelled two ways is one person, accented spelling kept", () => {
  // The source transcripts really do this, for PepsiCo.
  for (const order of [
    ["Ramon Laguarta", "Ramón Laguarta"],
    ["Ramón Laguarta", "Ramon Laguarta"],
  ]) {
    const [g] = groupExcluded([
      ex("pep_q1-2026", "PEP", order[0]!),
      ex("pep_q3-2026", "PEP", order[1]!),
    ]);
    assert.deepEqual(g!.ceos, ["Ramón Laguarta"], `order ${order.join(" then ")}`);
  }
});

test("two different chief executives at one company are both named", () => {
  const [g] = groupExcluded([
    ex("abc_q1-2026", "ABC", "First Person"),
    ex("abc_q2-2026", "ABC", "Second Person"),
  ]);
  assert.deepEqual(g!.ceos, ["First Person", "Second Person"]);
});

test("a call with no identified CEO still lists its quarter", () => {
  const [g] = groupExcluded([ex("abc_q1-2026", "ABC", "")]);
  assert.deepEqual(g, { ticker: "ABC", ceos: [], periods: ["Q1 2026"] });
});

test("nothing excluded is no groups", () => {
  assert.deepEqual(groupExcluded([]), []);
});

/* ---- event windows ------------------------------------------------------- */

import { windowPhrase } from "./panel.ts";

test("the study's windows read as sentences", () => {
  assert.equal(windowPhrase("[0,0]"), "the reaction day");
  assert.equal(windowPhrase("[0,1]"), "the reaction day and the day after");
  assert.equal(windowPhrase("[0,5]"), "the reaction day and five days after");
  assert.equal(windowPhrase("[-5,-1]"), "the five days before the call");
  assert.equal(windowPhrase("[-1,-1]"), "the day before the call");
});

test("spacing inside the bracket does not matter", () => {
  assert.equal(windowPhrase("[ 0 , 5 ]"), "the reaction day and five days after");
});

test("a shape with no honest sentence comes back as the bracket", () => {
  for (const w of ["[-2,3]", "[3,1]", "[2,4]", "0_1", ""]) assert.equal(windowPhrase(w), w);
});

test("windows wider than ten days use digits", () => {
  assert.equal(windowPhrase("[0,20]"), "the reaction day and 20 days after");
});
