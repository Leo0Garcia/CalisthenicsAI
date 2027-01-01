// Run with: node --test web/tests/*.test.mjs
import assert from "node:assert/strict";
import test from "node:test";

import { Depth } from "../depth.js";
import { bodyOf, mirrored, poseOf } from "../figure.js";

// The lengths of figure.js's textbook bodies, whose shoulders are a point.
const LENGTHS = { torso: 0.29, arm: 0.17, fore: 0.15, thigh: 0.235, shin: 0.235, wide: 0.2 };
const near = (a, b, by = 0.05) => assert.ok(a.every((v, i) => Math.abs(v - b[i]) < by), `${a} is not ${b}`);
const seen = (body, family, joints) => new Depth(LENGTHS).step(body, joints, family, 0);

// Standing, facing the camera, with his left on the right of the picture.
function standing() {
  const side = (x) => [[x, 0.32], [x, 0.17], [x, 0], [x, 0.29], [x, 0.525], [x, 0.76], [x, 0.8]];
  return { sides: [side(0.1), side(-0.1)], head: [0, -0.15], size: 1 };
}

test("from the front the chest faces the camera, and from behind it faces away", () => {
  const body = standing();
  const front = seen(body);
  near(front.up, [0, 1, 0]);
  near(front.side, [1, 0, 0]);
  near(front.front, [0, 0, 1]);
  near(seen({ ...body, sides: body.sides.toReversed() }).front, [0, 0, -1]);
});

test("side-on, the chest is up in a front lever and down in a planche and a back lever", () => {
  for (const [name, family, up] of [["front lever", "fl", 1], ["planche", "pl", -1], ["back lever", "bl", -1]]) {
    for (const pose of [poseOf(name), mirrored(poseOf(name))]) {
      near(seen(bodyOf(pose), family).front, [0, up, 0], 0.1);
    }
  }
});

test("without a skill, the knees show which way he faces", () => {
  near(seen(bodyOf(poseOf("front lever", "tuck"))).front, [0, 1, 0], 0.1);
  near(seen(bodyOf(poseOf("planche", "tuck"))).front, [0, -1, 0], 0.1);
});

test("a part that looks half as long points towards the camera or away from it", () => {
  const body = standing();
  for (const s of body.sides) s[1] = [s[2][0], 0.5 * LENGTHS.arm * 0.93], (s[0] = [s[2][0], s[1][1] + LENGTHS.fore]);
  const [[upper, fore]] = seen(body).arms;
  near(upper, [0, -0.5, Math.sqrt(0.75)]);
  near(fore, [0, -1, 0]);
});

test("every direction is finite and of length 1, even when joints coincide", () => {
  const point = { sides: [0, 1].map(() => Array.from({ length: 7 }, () => [0, 0])), head: null, size: 1 };
  for (const body of [point, standing(), bodyOf(poseOf("handstand", "straddle"))]) {
    const { side, up, front, arms, legs, scale } = seen(body, "hs");
    assert.ok(scale > 0);
    for (const way of [side, up, front, ...arms.flat(), ...legs.flat()]) {
      assert.ok(Math.abs(Math.hypot(...way) - 1) < 1e-6, String(way));
    }
  }
});

test("the chest turns smoothly, the short way round", () => {
  const depth = new Depth(LENGTHS);
  const body = standing();
  depth.step(body, null, null, 0);
  const behind = { ...body, sides: body.sides.toReversed() };
  let last = depth.turn;
  for (let i = 0; i < 90; i++) {
    depth.step(behind, null, null, 1 / 60);
    assert.ok(Math.abs(depth.turn - last) < 0.35);
    last = depth.turn;
  }
  near(depth.step(behind, null, null, 1 / 60).front, [0, 0, -1]);
});
