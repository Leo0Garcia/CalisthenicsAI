// Run with: node --test web/tests/*.test.mjs
import assert from "node:assert/strict";
import test from "node:test";

import { Follower } from "../follow.js";

const FOUND = 0.3;
// Standing, facing the camera, 180 pixels tall. `move` changes a joint and `hide` loses some.
function standing({ hide = [], move = (_, p) => p } = {}) {
  const side = (x) => ({ shoulder: [x, 50], elbow: [x, 80], wrist: [x, 107], hip: [x, 102], knee: [x, 144], ankle: [x, 186], toe: [x, 196] });
  const [left, right] = [side(80), side(120)];
  const points = Array.from({ length: 23 }, () => [100, 25]);
  ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"].forEach((name, k) => {
    points[5 + 2 * k] = left[name];
    points[6 + 2 * k] = right[name];
  });
  [points[17], points[18]] = [left.toe, right.toe];
  return points.map((p, i) => [...move(i, p), hide.includes(i) ? 0 : 0.9]);
}
const run = (follower, from, seconds, joints) => {
  const bodies = [];
  for (let t = from; t < from + seconds; t += 1 / 60) {
    follower.see(t, joints(t), FOUND);
    const drawn = follower.step(t);
    if (drawn) bodies.push(drawn.body);
  }
  return bodies;
};
const whole = (body) => body.head && body.sides.flat().every((p) => p?.every(Number.isFinite));
const close = (a, b, by) => Math.hypot(a[0] - b[0], a[1] - b[1]) <= by;

test("the body stays whole while any joints are lost", () => {
  for (const hide of [[9], [13, 15, 17], [5, 7, 9, 11, 13, 15, 17], [5, 6], [11, 12], [15, 16, 17, 18], [0, 1, 2, 3, 4]]) {
    const follower = new Follower();
    run(follower, 0, 0.5, () => standing());
    assert.ok(run(follower, 0.5, 2, () => standing({ hide })).every(whole), `without ${hide}`);
  }
});

test("a lost joint moves with the body, then copies the other side", () => {
  const follower = new Follower();
  run(follower, 0, 0.5, () => standing());
  // The body steps 30 pixels to the side while the left leg is out of sight.
  const moved = { hide: [13, 15, 17], move: (_, [x, y]) => [x + 30, y] };
  const knee = run(follower, 0.5, 0.45, () => standing(moved)).at(-1).sides[0][4];
  assert.ok(close(knee, [110, 144], 3), String(knee));
  // Later the right leg lifts out to the side; the left one is still hidden.
  const lifted = { ...moved, move: (i, [x, y]) => (i === 14 ? [192, 102] : [x + 30, y]) };
  const later = run(follower, 0.95, 2, () => standing(lifted)).at(-1).sides[0][4];
  assert.ok(close(later, [152, 102], 3), String(later));
});

test("a side that was never seen lies on the other one", () => {
  const follower = new Follower();
  const [body] = run(follower, 0, 0.3, () => standing({ hide: [5, 7, 9, 11, 13, 15, 17] }));
  assert.deepEqual(body.sides[0], body.sides[1]);
});

test("noise is evened out, and real movement is followed", () => {
  const follower = new Follower();
  let sign = 1;
  const noisy = () => standing({ move: (_, [x, y]) => [x + (sign = -sign) * 2, y] });
  const wrists = run(follower, 0, 1, noisy).slice(30).map((b) => b.sides[0][0][0]);
  assert.ok(Math.max(...wrists) - Math.min(...wrists) < 0.8, "4 pixels of shaking shows as under 1");
  const jumped = run(follower, 1, 0.3, () => standing({ move: (_, [x, y]) => [x + 60, y] })).at(-1);
  assert.ok(close(jumped.sides[0][0], [140, 107], 6), String(jumped.sides[0][0]));
});

test("any mix of lost joints can follow any other", () => {
  let seed = 7;
  const chance = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  for (let round = 0; round < 300; round++) {
    const follower = new Follower();
    const lost = chance();
    for (let k = 0; k < 12; k++) {
      const hide = Array.from({ length: 23 }, (_, i) => i).filter(() => chance() < lost);
      follower.see(k / 10, standing({ hide }), FOUND);
      const body = follower.step(k / 10)?.body;
      assert.ok(!body || whole(body));
    }
  }
});

test("a leg the camera is unsure of is drawn with the one it sees clearly", () => {
  // Side-on in a planche, legs straight. The far leg comes and goes, bent and hanging down.
  const follower = new Follower();
  const joints = (t) => {
    const all = Array.from({ length: 23 }, () => [210, 95, 0.9]);
    const put = (i, x, y, sure) => (all[i] = [x, y, sure]);
    for (const side of [0, 1]) {
      put(5 + side, 180, 100, 0.9); put(7 + side, 170, 130, 0.9); put(9 + side, 160, 160, 0.9);
      put(11 + side, 128, 100, 0.9);
    }
    put(13, 86, 100, 0.9); put(15, 44, 100, 0.9); put(17, 30, 100, 0.9);
    const sure = Math.floor(t * 10) % 2 ? 0.36 : 0.2;
    put(14, 120, 140, sure); put(16, 150, 165, sure); put(18, 150, 178, sure);
    return all;
  };
  const ankles = run(follower, 0, 2, joints).slice(30).map((b) => b.sides[1][5]);
  assert.ok(ankles.every((p) => close(p, [44, 100], 20)), String(ankles.at(-1)));
});

test("a leg seen poorly but steadily is drawn where it is within a second", () => {
  // A straddle: the right leg points the other way, and dips below the cut-off now and then.
  const follower = new Follower();
  const joints = (t) => {
    const all = standing({ move: (i, [x, y]) => ({ 13: [38, 102], 15: [-4, 102], 17: [-14, 102], 14: [162, 102], 16: [204, 102], 18: [214, 102] })[i] ?? [x, y] });
    const sure = Math.floor(t * 10) % 3 ? 0.42 : 0.26;
    for (const i of [14, 16, 18]) all[i][2] = sure;
    return all;
  };
  const ankles = run(follower, 0, 2, joints).slice(60).map((b) => b.sides[1][5]);
  assert.ok(ankles.every((p) => close(p, [204, 102], 5)), String(ankles.at(-1)));
});

test("the body has a head before the face is seen", () => {
  const follower = new Follower();
  const { head } = run(follower, 0, 0.3, () => standing({ hide: [0, 1, 2, 3, 4] })).at(-1);
  assert.ok(head && close(head, [100, 25], 10), String(head)); // where standing() has the face
});

test("a foot read on the other leg for a moment is not drawn there", () => {
  const follower = new Follower();
  // Twenty readings a second. Every tenth one puts the left foot on the right leg.
  const joints = (t) => standing({ move: (i, p) => (i === 15 && Math.round(t * 20) % 10 === 9 ? [120, 186] : p) });
  const ankles = [];
  for (let i = 0; i < 120; i++) {
    if (i % 3 === 0) follower.see(i / 60, joints(i / 60), FOUND);
    const drawn = follower.step(i / 60);
    if (drawn) ankles.push(drawn.body.sides[0][5]);
  }
  assert.ok(ankles.every((p) => close(p, [80, 186], 2)), String(ankles.find((p) => !close(p, [80, 186], 2))));
});

test("a leg that really moves is followed", () => {
  const follower = new Follower();
  run(follower, 0, 1, () => standing());
  const lifted = () => standing({ move: (i, p) => ({ 13: [38, 102], 15: [-4, 102], 17: [-14, 102] })[i] ?? p });
  const ankle = run(follower, 1, 0.5, lifted).at(-1).sides[0][5];
  assert.ok(close(ankle, [-4, 102], 10), String(ankle));
});

test("legs that were never seen are drawn in line with the body", () => {
  const body = run(new Follower(), 0, 0.3, () => standing({ hide: [13, 14, 15, 16, 17, 18] })).at(-1);
  assert.ok(whole(body));
  assert.ok(close(body.sides[0][5], [80, 186], 12), String(body.sides[0][5]));
});

test("nothing is drawn until the shoulders and hips have stayed in sight", () => {
  for (const hide of [[5, 6], [11, 12]]) {
    const follower = new Follower();
    const glimpse = (t) => standing({ hide: t > 0.5 && t < 0.6 ? [] : hide });
    assert.equal(run(follower, 0, 1, glimpse).length, 0);
    assert.ok(run(follower, 1, 0.5, () => standing()).every(whole));
    const later = run(follower, 1.5, 0.5, () => standing({ hide }));
    assert.ok(later.length >= 30 && later.every(whole), `then it stays: ${later.length} pictures`);
  }
});
