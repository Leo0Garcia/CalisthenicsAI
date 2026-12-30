import assert from "node:assert/strict";
import test from "node:test";

import { Adviser, ADVICE, viewProblem } from "../view.js";

// A level body facing right, 200 pixels of torso, with each leg pointing `down` degrees below level.
function pose(downLeft, downRight) {
  const joints = Array.from({ length: 23 }, () => [0, 0, 0.9]);
  const put = (i, x, y) => (joints[i] = [x, y, 0.9]);
  [5, 6].forEach((i) => put(i, 800, 300));
  [downLeft, downRight].forEach((down, side) => {
    const [x, y] = [Math.cos((down * Math.PI) / 180), Math.sin((down * Math.PI) / 180)];
    put(11 + side, 600, 300);
    put(13 + side, 600 - 160 * x, 300 + 160 * y);
    put(15 + side, 600 - 320 * x, 300 + 320 * y);
  });
  return joints;
}
const lose = (joints, ...lost) => joints.map((j, i) => (lost.includes(i) ? [j[0], j[1], 0.2] : j));

test("one leg missing means it is hidden, whichever side and however much of it", () => {
  const joints = pose(0, 30);
  for (const lost of [[13, 15], [14, 16], [15], [14]])
    assert.equal(viewProblem(lose(joints, ...lost), "pl"), "leg-hidden");
  assert.equal(viewProblem(lose(joints, 14, 16), "hs"), "leg-hidden-handstand");
  assert.equal(viewProblem(lose(joints, 14, 16), "flag"), "leg-hidden-front");
});

test("legs along one line get the tip, legs apart do not", () => {
  assert.equal(viewProblem(pose(0, 4), "pl"), "legs-in-line");
  assert.equal(viewProblem(pose(4, 0), "hs"), "legs-in-line-handstand");
  assert.equal(viewProblem(pose(-20, 20), "fl"), null);
  assert.equal(viewProblem(pose(178, -178), "bl"), "legs-in-line"); // across the 180 degree seam
});

test("nothing to say about skills without a straddle, or a flag with its legs together", () => {
  assert.equal(viewProblem(lose(pose(0, 0), 14, 16), "ic"), null);
  assert.equal(viewProblem(lose(pose(0, 0), 14, 16), "none"), null);
  assert.equal(viewProblem(pose(0, 0), "flag"), null);
});

test("both feet missing has its own reason", () => {
  assert.equal(viewProblem(lose(pose(0, 0), 15, 16), "pl"), "feet-missing");
});

test("both knees, hips or shoulders missing is not a hidden leg", () => {
  assert.equal(viewProblem(lose(pose(0, 0), 13, 14), "pl"), null);
  assert.equal(viewProblem(lose(pose(0, 0), 5), "pl"), null);
});

test("the confidence that counts as found can be changed", () => {
  assert.equal(viewProblem(lose(pose(-20, 20), 14), "pl", 0.05), null);
});

test("advice waits until a problem lasts, and stops when the view is good", () => {
  const adviser = new Adviser();
  const [bad, good] = [lose(pose(0, 0), 14, 16), pose(-20, 20)];
  const watch = (from, to, joints, version = null) => {
    let text;
    for (let t = from; t < to; t += 0.1) text = adviser.add(t, joints, "pl", version);
    return text;
  };
  assert.equal(watch(0, 1, bad), "");
  assert.equal(watch(1, 2, bad), ADVICE["leg-hidden"]);
  assert.equal(watch(2.5, 2.7, bad), ADVICE["leg-hidden"]); // lost for half a second
  assert.equal(watch(2.7, 4, good), "");
  assert.equal(watch(4, 8, bad, "straddle"), ""); // read well enough already
});
