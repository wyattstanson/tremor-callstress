/* node --test (native TypeScript, no test dependency).
   The axis decisions here are claims about the data, so they get tests. */

import test from "node:test";
import assert from "node:assert/strict";

import { eventIndex, normalise, symmetricRange, ticksFor, type Point } from "./chart.ts";

const series = (closes: number[], start = 1): Point[] =>
  closes.map((close, i) => ({
    date: `2026-01-${String(start + i).padStart(2, "0")}`,
    close,
  }));

test("the first close becomes zero", () => {
  const out = normalise(series([100, 110]));
  assert.equal(out[0]?.pct, 0);
});

test("a rise and a fall of equal size are equal and opposite", () => {
  const up = normalise(series([100, 110]))[1]?.pct ?? 0;
  const down = normalise(series([100, 90]))[1]?.pct ?? 0;
  assert.equal(up, 10);
  assert.equal(down, -10);
  assert.equal(up, -down);
});

test("normalising makes two differently priced tickers comparable", () => {
  const cheap = normalise(series([10, 11]))[1]?.pct ?? 0;
  const dear = normalise(series([1000, 1100]))[1]?.pct ?? 0;
  assert.equal(cheap, dear);
});

test("an empty window yields nothing rather than NaN", () => {
  assert.deepEqual(normalise([]), []);
});

test("a zero first close does not divide by zero", () => {
  assert.deepEqual(normalise(series([0, 5])), []);
});

test("the range is symmetric, so the zero line sits in the middle", () => {
  // Everything positive: the range must still extend equally below zero.
  const out = normalise(series([100, 104, 108]));
  const r = symmetricRange(out);
  assert.ok(r >= 8, `expected the range to cover +8%, got ${r}`);
  const ticks = ticksFor(r);
  assert.equal(ticks[0], -ticks[4]!);
  assert.equal(ticks[2], 0);
});

test("a falling series gets a range big enough to show the fall", () => {
  // All negative. Taking max() instead of max(abs()) looks identical on a
  // rising series, so only a falling one catches it: the range would collapse
  // to the floor and the line would run off the bottom of the chart.
  const out = normalise(series([100, 94, 88]));
  const r = symmetricRange(out);
  assert.ok(r >= 12, `a -12% move needs a range of at least 12, got ${r}`);
});

test("a flat series is not magnified into noise", () => {
  const out = normalise(series([100, 100.01, 100]));
  assert.ok(symmetricRange(out) >= 0.5, "the floor should stop a flat line filling the chart");
});

test("the range pads past the peak so the line never touches the edge", () => {
  const out = normalise(series([100, 110]));
  assert.ok(symmetricRange(out) > 10);
});

test("the event marker lands on the reaction day", () => {
  const out = normalise(series([100, 101, 102, 103]));
  assert.equal(eventIndex(out, "2026-01-03"), 2);
});

test("a reaction day on a non-trading day marks the next session", () => {
  // 01-02 did not trade; the move shows up on 01-03.
  const points: Point[] = [
    { date: "2026-01-01", close: 100 },
    { date: "2026-01-03", close: 104 },
  ];
  assert.equal(eventIndex(normalise(points), "2026-01-02"), 1);
});

test("a reaction day after the window reports no marker", () => {
  const out = normalise(series([100, 101]));
  assert.equal(eventIndex(out, "2026-12-31"), -1);
});
