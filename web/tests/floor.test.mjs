// Run with: node --test web/tests/*.test.mjs
import assert from "node:assert/strict";
import test from "node:test";

import { Floor } from "../floor.js";

// A side-on athlete 500 pixels tall, on a floor at y = 600, facing right.
const TALL = 500;
const GROUND = 600;

// Places given in body heights: x across, height above the floor. Both sides line up.
function pose({ shoulder, hip, knee, ankle, toe, heel, wrist }) {
  const joints = Array.from({ length: 23 }, () => [0, 0, 0]);
  const put = (pair, [x, height]) => {
    for (const j of pair) joints[j] = [400 + x * TALL, GROUND - height * TALL, 0.9];
  };
  put([5, 6], shoulder);
  put([11, 12], hip);
  put([13, 14], knee);
  put([15, 16], ankle);
  if (toe) put([17, 18, 19, 20], toe);
  if (heel) put([21, 22], heel);
  if (wrist) put([9, 10], wrist);
  return joints;
}

const standing = (x) =>
  pose({
    shoulder: [x, 0.8],
    hip: [x, 0.51],
    knee: [x, 0.275],
    ankle: [x, 0.04],
    toe: [x + 0.1, 0.005],
    heel: [x - 0.03, 0.005],
  });
// `up` lifts the whole body, as when pressing into an L-sit.
const sitting = (up) =>
  pose({
    shoulder: [0, 0.345 + up],
    hip: [0, 0.055 + up],
    knee: [0.235, 0.05 + up],
    ankle: [0.47, 0.04 + up],
    toe: [0.52, 0.12 + up],
    heel: [0.5, 0.005 + up],
  });
const lean = pose({
  shoulder: [0, 0.34],
  hip: [-0.28, 0.25],
  knee: [-0.5, 0.17],
  ankle: [-0.72, 0.085],
  toe: [-0.7, 0.005],
  heel: [-0.76, 0.1],
});
// Knees to the chest, with the toes `up` off the floor.
const tuck = (up) =>
  pose({
    shoulder: [0, 0.34],
    hip: [-0.27, 0.34],
    knee: [-0.12, 0.17],
    ankle: [-0.3, up + 0.05],
    toe: [-0.38, up],
    heel: [-0.29, up + 0.02],
  });

class Session {
  constructor() {
    this.floor = new Floor();
    this.time = 0;
  }

  // Shows a pose for a while with a little jitter, as a real pose model would.
  hold(joints, family, seconds = 1.5) {
    for (let i = 0; i < seconds * 20; i++) {
      this.time += 0.05;
      const shaky = joints.map(([x, y, c], j) => [
        x + 4 * Math.sin(7 * i + j),
        y + 4 * Math.cos(5 * i + 2 * j),
        c,
      ]);
      this.floor.watch(this.time, shaky, 0.2, family);
    }
    return this.floor;
  }
}

test("sitting is not an L-sit, even when the network says it is", () => {
  const session = new Session();
  assert.equal(session.hold(sitting(0), "lsit").touching("lsit"), "feet");
});

test("pushing 7 cm off the floor turns sitting into an L-sit", () => {
  const session = new Session();
  session.hold(sitting(0), "seat");
  const floor = session.hold(sitting(0.04), "seat");
  assert.equal(floor.satUp(), true);
  assert.equal(floor.touching("lsit"), null);
});

test("feet up but hips down is still sitting", () => {
  const session = new Session();
  session.hold(sitting(0), "seat");
  const boat = pose({ shoulder: [0, 0.34], hip: [0, 0.055], knee: [0.22, 0.15], ankle: [0.43, 0.25] });
  assert.equal(session.hold(boat, "vsit").touching("vsit"), "hips");
});

test("a tuck planche counts once the toes are off the floor, and a lean does not", () => {
  const session = new Session();
  for (const x of [-0.8, -0.4, 0]) session.hold(standing(x), "none", 1);
  assert.equal(session.hold(lean, "pl").touching("pl"), "feet");
  assert.equal(session.hold(tuck(0.005), "pl").touching("pl"), "feet");
  assert.equal(session.hold(tuck(0.06), "pl").touching("pl"), null);
});

const flat = { hip: [-0.28, 0.36], knee: [-0.5, 0.37], ankle: [-0.75, 0.38], toe: [-0.85, 0.39] };

test("a hold that was under way before the floor was seen still counts", () => {
  const planche = pose({ shoulder: [0, 0.34], ...flat, wrist: [-0.15, 0.03] });
  assert.equal(new Session().hold(planche, "pl").touching("pl"), null);
  const lever = pose({ shoulder: [0, 0.36], ...flat, wrist: [-0.05, 0.68] });
  assert.equal(new Session().hold(lever, "fl").touching("fl"), null);
});

test("the raised feet of a planche are not floor for the lever or flag after it", () => {
  const session = new Session();
  session.hold(standing(0), "none");
  session.hold(pose({ shoulder: [0, 0.34], ...flat, wrist: [-0.15, 0.03] }), "pl");
  session.hold(standing(0), "none");
  const lever = pose({ shoulder: [0, 0.36], ...flat, wrist: [-0.05, 0.68] });
  const floor = session.hold(lever, "none"); // before the network is sure
  assert.equal(floor.touching("fl"), null);
  assert.equal(floor.touching("flag"), null);
});

test("raised feet are not floor, even when the network never settles on a lever", () => {
  const session = new Session();
  session.hold(standing(0), "none");
  // Seen from an angle the body looks shorter, so the floor seen while standing is not used.
  const lever = pose({
    shoulder: [0, 0.6], hip: [-0.18, 0.64], knee: [-0.32, 0.67], ankle: [-0.48, 0.7], toe: [-0.54, 0.71],
  });
  assert.equal(session.hold(lever, "none", 7).touching("fl"), null);
});

test("a row under a low bar, heels on the floor, is not a front lever", () => {
  const session = new Session();
  session.hold(standing(0), "none");
  const row = { shoulder: [0, 0.4], hip: [-0.27, 0.27], knee: [-0.49, 0.16], ankle: [-0.7, 0.04] };
  const joints = pose({ ...row, toe: [-0.72, 0.12], heel: [-0.73, 0.005], wrist: [0, 0.72] });
  assert.equal(session.hold(joints, "fl").touching("fl"), "feet");
});

test("a planche lean is feet down even if nothing was seen before it", () => {
  const joints = lean.map((joint, i) => ([9, 10].includes(i) ? [340, GROUND - 15, 0.9] : joint));
  assert.equal(new Session().hold(joints, "pl").touching("pl"), "feet");
});

test("nothing is claimed about floor that has not been seen", () => {
  const session = new Session();
  session.hold(standing(3), "none");
  assert.equal(new Floor().height("feet"), null);
  assert.equal(new Floor().satUp(), false);
});
