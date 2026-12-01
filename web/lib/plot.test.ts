/* node --test. Small, but every mark on two charts goes through these. */

import test from "node:test";
import assert from "node:assert/strict";

import { linear, symmetricDomain, ticks } from "./plot.ts";

test("linear maps the domain onto the range", () => {
  const x = linear([-1, 1], [0, 200]);
  assert.equal(x(-1), 0);
  assert.equal(x(0), 100);
  assert.equal(x(1), 200);
  assert.equal(x(0.5), 150);
});

test("linear clamps, so a stray value stays on the plot", () => {
  const x = linear([-1, 1], [0, 200]);
  assert.equal(x(-5), 0);
  assert.equal(x(5), 200);
});

test("linear handles an inverted range (y grows downward)", () => {
  const y = linear([0, 1], [100, 0]);
  assert.equal(y(0), 100);
  assert.equal(y(1), 0);
});

test("a degenerate domain or a non-number lands mid-range, not NaN", () => {
  assert.equal(linear([2, 2], [0, 10])(2), 5);
  assert.equal(linear([0, 1], [0, 10])(Number.NaN), 5);
});

test("the symmetric domain rounds the peak out to the step", () => {
  assert.deepEqual(symmetricDomain([0.804, -0.649]), [-1, 1]);
  assert.deepEqual(symmetricDomain([0.2, -0.1]), [-0.25, 0.25]);
  assert.deepEqual(symmetricDomain([0.5]), [-0.5, 0.5]);
});

test("an empty or all-zero series still gets a visible axis", () => {
  assert.deepEqual(symmetricDomain([]), [-0.25, 0.25]);
  assert.deepEqual(symmetricDomain([0, 0]), [-0.25, 0.25]);
});

test("ticks do not drift", () => {
  assert.deepEqual(ticks(-1, 1, 0.5), [-1, -0.5, 0, 0.5, 1]);
  assert.deepEqual(ticks(0, 0.3, 0.1), [0, 0.1, 0.2, 0.3]);
});

test("impossible tick requests return nothing", () => {
  assert.deepEqual(ticks(0, 1, 0), []);
  assert.deepEqual(ticks(1, 0, 0.1), []);
});

import { swarmLevels } from "./plot.ts";

test("dots far apart share the baseline", () => {
  assert.deepEqual(swarmLevels([0, 1, 2], 0.5), [0, 0, 0]);
});

test("a dot too close to its neighbour moves up a level", () => {
  assert.deepEqual(swarmLevels([0, 0.1, 1], 0.5), [0, 1, 0]);
});

test("a crowd stacks, then returns to the baseline once there is room", () => {
  assert.deepEqual(swarmLevels([0, 0.05, 0.1, 0.6], 0.5), [0, 1, 2, 0]);
});

test("levels come back in input order, whatever order the values were in", () => {
  assert.deepEqual(swarmLevels([1, 0.1, 0], 0.5), [0, 1, 0]);
});

test("equal values never overlap", () => {
  const levels = swarmLevels([0.3, 0.3, 0.3], 0.01);
  assert.equal(new Set(levels).size, 3);
});

test("no values, no levels", () => {
  assert.deepEqual(swarmLevels([], 0.1), []);
});
