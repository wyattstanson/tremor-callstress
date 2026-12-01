/* node --test. The seismograph is decoration, but two of its properties are
   load-bearing: it must not change between visits, and its two ends must
   meet, or the drifting double copy shows a step every loop. */

import test from "node:test";
import assert from "node:assert/strict";

import { mulberry32, seismoPath, seismoSamples } from "./seismo.ts";

const OPTS = { width: 1200, height: 160, points: 200 };

test("the generator is deterministic for a seed", () => {
  const a = mulberry32(7);
  const b = mulberry32(7);
  for (let i = 0; i < 50; i++) assert.equal(a(), b());
});

test("the generator stays in [0, 1)", () => {
  const r = mulberry32(123);
  for (let i = 0; i < 1000; i++) {
    const v = r();
    assert.ok(v >= 0 && v < 1, `got ${v}`);
  }
});

test("the same seed draws the same line", () => {
  assert.equal(seismoPath(3, OPTS), seismoPath(3, OPTS));
});

test("different seeds draw different lines", () => {
  assert.notEqual(seismoPath(3, OPTS), seismoPath(4, OPTS));
});

test("both ends sit on the centre line, so copies join without a step", () => {
  const ys = seismoSamples(11, OPTS);
  assert.equal(ys.length, 200);
  assert.ok(Math.abs(ys[0]! - 80) < 1e-9, `start ${ys[0]}`);
  assert.ok(Math.abs(ys.at(-1)! - 80) < 1e-9, `end ${ys.at(-1)}`);
});

test("the trace never leaves the box", () => {
  for (const seed of [1, 2, 3, 99, 2026]) {
    for (const y of seismoSamples(seed, { ...OPTS, bursts: 6, floor: 0.4 })) {
      assert.ok(y >= 0 && y <= 160, `seed ${seed}: y=${y}`);
    }
  }
});

test("bursts are louder than the floor between them", () => {
  // The reading should look like a seismograph: mostly quiet, a few events.
  const ys = seismoSamples(5, { ...OPTS, points: 400 });
  const dev = ys.map((y) => Math.abs(y - 80)).sort((a, b) => a - b);
  const median = dev[Math.floor(dev.length / 2)]!;
  const top = dev[Math.floor(dev.length * 0.98)]!;
  assert.ok(top > median * 3, `peak ${top} vs median ${median}`);
});

test("the path spans the full width", () => {
  const d = seismoPath(8, OPTS);
  assert.ok(d.startsWith("M0.0,80.0"), d.slice(0, 20));
  assert.match(d, /L1200\.0,80\.0$/);
});

test("a degenerate box draws nothing rather than NaN", () => {
  assert.equal(seismoPath(1, { width: 0, height: 100 }), "");
  assert.equal(seismoPath(1, { width: 100, height: 100, points: 1 }), "");
});
