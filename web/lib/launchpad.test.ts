/* node --test. Every number the market workspace draws comes through here. */

import test from "node:test";
import assert from "node:assert/strict";

import {
  arcPath,
  channelName,
  chartStats,
  fitBox,
  fitsOneLine,
  heat,
  indicesOf,
  issuerName,
  monoWidth,
  rings,
  signed,
  signedPct,
  sparkPath,
  splitPrice,
  stamp,
  timingCode,
  zoneTime,
} from "./launchpad.ts";

test("a price splits into a large whole part and small raised decimals", () => {
  assert.deepEqual(splitPrice(350.6), { whole: "350", dec: ".60" });
  assert.deepEqual(splitPrice(7840), { whole: "7840", dec: ".00" });
});

test("the split rounds before it splits, so the parts never disagree", () => {
  assert.deepEqual(splitPrice(99.996), { whole: "100", dec: ".00" });
});

test("a negative price keeps its sign on the whole part, and a non-number is a dash", () => {
  assert.deepEqual(splitPrice(-4.53), { whole: "−4", dec: ".53" });
  assert.deepEqual(splitPrice(-0.001), { whole: "0", dec: ".00" }, "no minus zero");
  assert.deepEqual(splitPrice(Number.NaN), { whole: "–", dec: "" });
});

test("signed values use a true minus and never sign a zero", () => {
  assert.equal(signed(4.12), "+4.12");
  assert.equal(signed(-11.74), "−11.74");
  assert.equal(signed(0.001), "0.00");
  assert.equal(signedPct(0.0225), "+2.25%");
  assert.equal(signedPct(null), "–", "a window that could not be computed is not 0%");
});

test("heat is square-root scaled, capped, and zero for a missing value", () => {
  assert.equal(heat(0), 0);
  assert.equal(heat(0.1), 1);
  assert.equal(heat(0.4), 1, "capped");
  assert.equal(heat(-0.025), 0.5, "sign does not change intensity");
  assert.equal(heat(null), 0);
  assert.equal(heat(Number.NaN), 0);
});

test("chart stats read closes and name the bar each extreme came from", () => {
  const k = (t: string, c: number, h = c + 5, l = c - 5) => ({ t, o: c, h, l, c, v: 1 });
  const s = chartStats([k("2026-07-01", 10), k("2026-07-02", 14, 40), k("2026-07-03", 9), k("2026-07-06", 11)]);
  assert.deepEqual(s, {
    last: 11,
    high: 14,
    highAt: "2026-07-02",
    low: 9,
    lowAt: "2026-07-03",
    average: 11,
  });
  assert.equal(chartStats([]), null);
});

test("stamps print as the desk writes them", () => {
  assert.equal(stamp("2026-07-16"), "07/16/26");
  assert.equal(stamp("2026-12-01T10:35:00"), "10:35");
});

test("zone time comes from the tz database, daylight saving included", () => {
  const winter = new Date("2026-01-15T15:38:09Z");
  assert.deepEqual(zoneTime(winter, "America/New_York"), {
    hm: "10:38",
    s: "09",
    day: "Thu 15",
    offset: "UTC−5",
  });
  const summer = new Date("2026-07-15T15:38:09Z");
  assert.equal(zoneTime(summer, "America/New_York").offset, "UTC−4");
  assert.equal(zoneTime(winter, "Europe/London").offset, "UTC±0");
  assert.equal(zoneTime(winter, "Asia/Tokyo").hm, "00:38", "midnight is 00, not 24");
});

test("a sparkline spans the box and puts the low at the bottom", () => {
  const d = sparkPath([1, 3, 2], 100, 20, 0);
  assert.equal(d, "M0.0,20.0L50.0,0.0L100.0,10.0");
  assert.equal(sparkPath([], 100, 20), "");
  assert.equal(sparkPath([5, 5], 10, 10, 0), "M0.0,10.0L10.0,10.0", "a flat series does not divide by zero");
});

test("a call on a non-trading day maps to the next session, and one past the end to -1", () => {
  const stamps = ["2026-07-16", "2026-07-17", "2026-07-20"];
  assert.deepEqual(indicesOf(["2026-07-17", "2026-07-18", "2026-07-21"], stamps), [1, 2, -1]);
});

test("rings split the circle by count and leave a gap between neighbours", () => {
  const out = rings(
    [
      { key: "calm", members: ["a", "b", "c"] },
      { key: "empty", members: [] },
      { key: "acute", members: ["d"] },
    ],
    (m) => m,
    0,
  );
  assert.deepEqual(out.inner.map((a) => a.key), ["calm", "acute"], "an empty group draws nothing");
  assert.ok(Math.abs(out.inner[0]!.a1 - (Math.PI * 3) / 2) < 1e-9);
  assert.ok(Math.abs(out.outer[3]!.a1 - Math.PI * 2) < 1e-9);
  assert.equal(out.outer.length, 4);
  const gapped = rings([{ key: "x", members: ["a", "b"] }], (m) => m, 0.1);
  assert.ok(gapped.outer[0]!.a1 < gapped.outer[1]!.a0, "neighbours never touch");
  assert.deepEqual(rings([], (m: string) => m), { inner: [], outer: [] });
});

test("an arc path starts on the outer radius and closes", () => {
  const d = arcPath(0, 0, 5, 10, 0, Math.PI / 2);
  assert.ok(d.startsWith("M0.00,-10.00A10,10 0 0 1 10.00,0.00"));
  assert.ok(d.endsWith("Z"));
  assert.match(arcPath(0, 0, 5, 10, 0, Math.PI * 1.5), /A10,10 0 1 1/, "large-arc flag past half a turn");
});

test("labels: issuers, timing codes and channel names", () => {
  assert.equal(issuerName("unh"), "UnitedHealth");
  assert.equal(issuerName("ZZZ"), "ZZZ");
  assert.equal(timingCode("before_open"), "BMO");
  assert.equal(timingCode("after_close"), "AMC");
  assert.equal(timingCode("during_market"), "DURING MARKET");
  assert.equal(channelName("ch_linguistic"), "Linguistic");
});

test("a chart draws at its box's own width, so text keeps its real size", () => {
  assert.deepEqual(fitBox(860, 300, 0.62), { w: 860, h: 300 }, "desktop: capped at the max height");
  assert.deepEqual(fitBox(358, 300, 0.62), { w: 358, h: 222 }, "phone: height follows width");
  assert.deepEqual(fitBox(250, 300, 0.62), { w: 300, h: 200 }, "never narrower than the floor");
  assert.deepEqual(fitBox(Number.NaN, 300, 0.62), { w: 300, h: 200 }, "unmeasured box gets the minimum");
  assert.deepEqual(fitBox(359.6, 320, 0.56, 300, 230), { w: 360, h: 230 });
});

test("the scatter's caption and its statistics share a line only where both fit", () => {
  assert.equal(monoWidth("ρ −0.037", 10), 8 * 10 * 0.62, "counted by character, so ρ and − are one glyph each");
  const title = "Days 0–1 abnormal return";
  const stat = "ρ −0.037 · perm p 0.55 · n 32";
  // The plot's inner width at a 560px desktop window and a 350px phone one.
  assert.equal(fitsOneLine(title, 10.5, stat, 11, 560 - 74), true);
  assert.equal(fitsOneLine(title, 10.5, stat, 11, 350 - 74), false, "seen overlapping on a phone");
  assert.equal(fitsOneLine(title, 10.5, "", 11, 350 - 74), true, "no readout, nothing to collide with");
});
