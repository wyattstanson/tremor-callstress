/* node --test. Candle geometry is the only maths the terminal does on the
   client, and all of it lands as pixel coordinates nobody reads back, so a
   wrong sign here draws a plausible chart of the wrong thing. */

import test from "node:test";
import assert from "node:assert/strict";

import {
  formatVolume,
  indexAt,
  layout,
  mergeCandles,
  priceExtent,
  priceTicks,
  sessionState,
  volumeLayout,
  type Candle,
} from "./candles.ts";

const K = (t: string, o: number, h: number, l: number, c: number, v = 1000): Candle =>
  ({ t, o, h, l, c, v });

const SERIES: Candle[] = [
  K("2026-11-18", 100, 104, 99, 103),
  K("2026-11-19", 103, 106, 102, 104),
  K("2026-11-20", 104, 105, 95, 96),
  K("2026-11-23", 96, 101, 96, 100),
];

test("the extent spans wicks, not bodies", () => {
  const { lo, hi } = priceExtent(SERIES, 0);
  assert.equal(lo, 95, "the low of the worst bar, not its open");
  assert.equal(hi, 106);
});

test("padding widens the extent symmetrically", () => {
  const { lo, hi } = priceExtent(SERIES, 0.1);
  assert.ok(lo < 95 && hi > 106);
  assert.ok(Math.abs((95 - lo) - (hi - 106)) < 1e-9, "same pad both ends");
});

test("a flat series still gets a usable range", () => {
  const flat = [K("a", 50, 50, 50, 50), K("b", 50, 50, 50, 50)];
  const { lo, hi } = priceExtent(flat);
  assert.ok(hi > lo, "a zero range would divide by zero when scaling");
});

test("an empty series does not produce NaN", () => {
  const { lo, hi } = priceExtent([]);
  assert.ok(Number.isFinite(lo) && Number.isFinite(hi) && hi > lo);
  assert.deepEqual(layout([], 100, 100), []);
});

test("price maps so that higher is nearer the top", () => {
  const geo = layout(
    [K("a", 100, 101, 99, 100), K("b", 50, 51, 49, 50)],
    200,
    100,
    { extent: { lo: 0, hi: 200 } },
  );
  assert.ok(geo[0]!.bodyY < geo[1]!.bodyY, "SVG y grows downward, so 100 sits above 50");
});

test("the extent edges map exactly to the top and bottom of the box", () => {
  const geo = layout([K("a", 10, 20, 0, 10)], 50, 300, { extent: { lo: 0, hi: 20 } });
  assert.ok(Math.abs(geo[0]!.wickY - 0) < 1e-9, "the high of the extent is y=0");
  assert.ok(Math.abs(geo[0]!.wickY + geo[0]!.wickH - 300) < 1e-9, "the low is y=height");
});

test("an up bar is green-side and a down bar is not", () => {
  const geo = layout(SERIES, 400, 200);
  assert.equal(geo[0]!.up, true, "100 -> 103");
  assert.equal(geo[2]!.up, false, "104 -> 96");
});

test("a bar that closes exactly at its open counts as up", () => {
  const geo = layout([K("a", 10, 11, 9, 10)], 100, 100);
  assert.equal(geo[0]!.up, true);
});

test("a doji still has a visible body", () => {
  const geo = layout([K("a", 10, 12, 8, 10)], 100, 100, { minBody: 2 });
  assert.ok(geo[0]!.bodyH >= 2, "o === c would otherwise draw nothing");
});

test("the wick spans the full high-low range", () => {
  const geo = layout(SERIES, 400, 200, { extent: { lo: 95, hi: 106 } });
  const g = geo[2]!; // 104/105/95/96
  const perPrice = 200 / 11;
  assert.ok(Math.abs(g.wickH - 10 * perPrice) < 1e-6, "105 down to 95 is ten points");
});

test("bars are laid out left to right without overlapping", () => {
  const geo = layout(SERIES, 400, 200);
  for (let i = 1; i < geo.length; i++) {
    assert.ok(geo[i]!.x >= geo[i - 1]!.x + geo[i - 1]!.width, `bar ${i} overlaps its neighbour`);
  }
  assert.ok(geo[geo.length - 1]!.x + geo[geo.length - 1]!.width <= 400);
});

test("the gap fraction holds whatever the bar count", () => {
  const few = layout(SERIES, 400, 100, { gap: 0.25 });
  const many = layout([...SERIES, ...SERIES, ...SERIES], 400, 100, { gap: 0.25 });
  assert.ok(many[0]!.width < few[0]!.width, "more bars, thinner bars");
  assert.ok(Math.abs(few[0]!.width / (400 / 4) - 0.75) < 1e-9);
});

test("volume scales to the tallest bar in view", () => {
  const geo = layout(
    [K("a", 1, 2, 1, 2, 100), K("b", 1, 2, 1, 2, 400)],
    200,
    100,
  );
  const bars = volumeLayout(geo, 50);
  assert.ok(Math.abs(bars[1]!.h - 50) < 1e-9, "the peak fills the band");
  assert.ok(Math.abs(bars[0]!.h - 12.5) < 1e-9, "a quarter of the peak is a quarter tall");
  assert.ok(bars[0]!.y > bars[1]!.y, "shorter bars start lower down");
});

test("volume with no data draws nothing rather than dividing by zero", () => {
  const geo = layout([{ t: "a", o: 1, h: 2, l: 1, c: 2, v: null }], 100, 100);
  assert.deepEqual(volumeLayout(geo, 50), []);
});

test("merging replaces the forming bar instead of appending a twin", () => {
  const held = [K("09:30", 1, 2, 1, 2), K("09:35", 2, 3, 2, 2.5)];
  const poll = [K("09:35", 2, 4, 2, 3.9)];
  const out = mergeCandles(held, poll);
  assert.equal(out.length, 2, "the same minute must not become two bars");
  assert.equal(out[1]!.c, 3.9, "and it must take the newer close");
});

test("merging appends a genuinely new bar in time order", () => {
  const out = mergeCandles([K("09:35", 1, 2, 1, 2)], [K("09:30", 1, 2, 1, 2)]);
  assert.deepEqual(out.map((k) => k.t), ["09:30", "09:35"], "sorted, not concatenated");
});

test("merging an empty poll leaves the series alone", () => {
  const held = [K("a", 1, 2, 1, 2)];
  assert.deepEqual(mergeCandles(held, []), held);
});

test("the limit trims the oldest bars, keeping the live end", () => {
  const held = [K("1", 1, 1, 1, 1), K("2", 2, 2, 2, 2), K("3", 3, 3, 3, 3)];
  const out = mergeCandles(held, [K("4", 4, 4, 4, 4)], 2);
  assert.deepEqual(out.map((k) => k.t), ["3", "4"]);
  assert.deepEqual(mergeCandles(held, [], 2).map((k) => k.t), ["2", "3"]);
});

test("indexAt finds the event bar, and reports absence", () => {
  assert.equal(indexAt(SERIES, "2026-11-20"), 2);
  assert.equal(indexAt(SERIES, "2026-11-21"), 3, "falls forward to the next session");
  assert.equal(indexAt(SERIES, "2027-01-01"), -1);
});

test("price ticks land on round numbers inside the range", () => {
  const ticks = priceTicks({ lo: 95, hi: 106 }, 5);
  assert.ok(ticks.length >= 3 && ticks.length <= 7);
  for (const t of ticks) assert.ok(t >= 95 && t <= 106, `${t} is outside the extent`);
  for (const t of ticks) {
    assert.equal(String(t).replace("-", "").replace(".", "").length <= 6, true, `${t} is unreadable`);
  }
});

test("price ticks do not drift into float noise", () => {
  for (const t of priceTicks({ lo: 0.1, hi: 0.9 }, 5)) {
    assert.ok(String(t).length < 8, `${t} shows accumulated float error`);
  }
});

test("a degenerate range yields no ticks rather than looping forever", () => {
  assert.deepEqual(priceTicks({ lo: 5, hi: 5 }), []);
  assert.deepEqual(priceTicks({ lo: 5, hi: 1 }), []);
});

test("session state separates live, delayed and closed", () => {
  assert.equal(sessionState(true, 30, "2026-11-24T10:30:00").label, "LIVE");
  assert.equal(sessionState(false, 20 * 60, "2026-11-24T10:10:00").label, "DELAYED");
  assert.equal(sessionState(false, 40000, "2026-11-23T15:55:00").label, "CLOSED");
});

test("session state with nothing to report says so instead of claiming live", () => {
  const s = sessionState(true, null, null);
  assert.equal(s.label, "CLOSED");
  assert.equal(s.live, false);
});

test("the live detail names the time of the last bar", () => {
  assert.match(sessionState(true, 10, "2026-11-24T14:05:00").detail, /14:05/);
});

test("volume formats compactly and handles nothing", () => {
  assert.equal(formatVolume(58538400), "58.5M");
  assert.equal(formatVolume(843210), "843K");
  assert.equal(formatVolume(412), "412");
  assert.equal(formatVolume(null), "–");
});
