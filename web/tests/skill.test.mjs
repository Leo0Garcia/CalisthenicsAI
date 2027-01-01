// Run with: node --test web/tests/*.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { classify, HoldTracker, Namer, normalise, Smoother } from "../skill.js";

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url)));

test("the browser network gives the same answers as the Python one", () => {
  const network = read("../models/skillnet.json");
  const expected = read("./expected.json");
  expected.keypoints.forEach((joints, i) => {
    const answer = classify(network, normalise(joints, expected.aspect));
    for (const part of ["family", "stage"]) {
      answer[part].forEach((p, c) => {
        assert.ok(Math.abs(p - expected[part][i][c]) < 0.002, `frame ${i}, ${part} ${c}`);
      });
    }
  });
});

test("names combine the stage and the family, and do not flicker", () => {
  const network = {
    stages: ["full", "tuck"],
    families: [
      { id: "fl", name: "front lever", stages: ["full", "tuck"] },
      { id: "ic", name: "iron cross", stages: null },
      { id: "none", name: "no skill", stages: null },
    ],
  };
  const namer = new Namer(network);
  const name = (family, stage) => namer.name({ family, stage }).skill;
  assert.equal(name([0.9, 0, 0.1], [0.1, 0.9]), "tuck front lever");
  assert.equal(name([0.9, 0, 0.1], [0.55, 0.45]), "tuck front lever"); // not sure enough
  assert.equal(name([0.9, 0, 0.1], [0.8, 0.2]), "front lever");
  assert.equal(name([0, 1, 0], [0.1, 0.9]), "iron cross");
  assert.equal(name([0, 0, 1], [0.1, 0.9]), null);
});

test("a version is only named once it is clearly the likeliest", () => {
  const network = {
    stages: ["full", "straddle"],
    families: [
      { id: "pl", name: "planche", stages: ["full", "straddle"] },
      { id: "fl", name: "front lever", stages: ["full", "straddle"] },
    ],
  };
  const namer = new Namer(network);
  const name = (family, stage) => {
    const { skill, version } = namer.name({ family, stage });
    return [skill, version];
  };
  assert.deepEqual(name([1, 0], [0.45, 0.55]), ["planche", null]); // could be either
  assert.deepEqual(name([1, 0], [0.2, 0.8]), ["straddle planche", "straddle"]);
  assert.deepEqual(name([0, 1], [0.45, 0.55]), ["front lever", null]); // starts again
  assert.deepEqual(name([0, 1], [0.9, 0.1]), ["front lever", "full"]);
});

test("a measured lift turns sitting into an L-sit", () => {
  const network = {
    stages: ["full", "tuck"],
    families: [
      { id: "lsit", name: "L-sit", stages: ["full", "tuck"] },
      { id: "seat", name: "sitting on the floor", stages: null },
    ],
  };
  const guess = { family: [0.3, 0.7], stage: [1, 0] };
  assert.equal(new Namer(network).name(guess).skill, null);
  assert.equal(new Namer(network).name(guess, true).skill, "L-sit");
});

test("smoothing only uses the last moments", () => {
  const smoother = new Smoother(0.5);
  smoother.add(0, [1, 0]);
  assert.deepEqual(smoother.add(0.4, [0, 1]), [0.5, 0.5]);
  assert.deepEqual(smoother.add(2, [0, 1]), [0, 1]);
});

test("a hold survives a brief wobble and is timed", () => {
  const tracker = new HoldTracker();
  tracker.update(0, "pl", 0.9);
  tracker.update(1, "pl", 0.9);
  tracker.update(1.3, null, 0);
  tracker.update(1.5, "pl", 0.5);
  tracker.update(3, "pl", 0.9);
  tracker.update(4, null, 0.9); // in view, no skill
  assert.equal(tracker.current, null);
  assert.deepEqual(tracker.finished, [{ skill: "pl", clear: true, seconds: 3 }]);
});

test("a hold keeps its time when the version becomes clear", () => {
  const tracker = new HoldTracker();
  const planche = { family: "pl", clear: false };
  tracker.update(0, "planche", 0.9, planche);
  tracker.update(1, "straddle planche", 0.9, { family: "pl", clear: true });
  tracker.update(2, "planche", 0.9, planche); // unclear again for a moment
  tracker.end();
  tracker.update(3, "planche", 0.9, planche);
  tracker.update(5, "planche", 0.9, planche);
  tracker.end();
  assert.deepEqual(tracker.finished, [
    { skill: "straddle planche", clear: true, seconds: 2 },
    { skill: "planche", clear: false, seconds: 2 },
  ]);
});

// Shows the tracker something every 0.1 seconds. No skill and a probability of 0 is what the
// page reports while the athlete is lost.
function watch(tracker, from, to, skill, probability = 0.9) {
  for (let i = Math.round(from * 10); i < Math.round(to * 10); i++) {
    tracker.update(i / 10, skill, probability);
  }
}
const seconds = (tracker) => {
  tracker.end();
  return tracker.finished.map((hold) => [hold.skill, Math.round(hold.seconds * 10) / 10]);
};

test("a hold carries on when the athlete is lost and takes a moment to read again", () => {
  const tracker = new HoldTracker();
  watch(tracker, 0, 2, "planche");
  watch(tracker, 2, 2.8, null, 0); // lost
  watch(tracker, 2.8, 3, "maltese", 0.7); // found, but not settled yet
  watch(tracker, 3, 3.2, "planche", 0.3);
  watch(tracker, 3.2, 5, "planche");
  assert.deepEqual(seconds(tracker), [["planche", 4.9]]);
});

test("a hold ends as before when the athlete is seen to stop", () => {
  const tracker = new HoldTracker();
  watch(tracker, 0, 2, "planche");
  watch(tracker, 2, 2.7, null, 0.9); // in view, feet down
  watch(tracker, 2.7, 4, "planche");
  assert.deepEqual(seconds(tracker), [["planche", 1.9], ["planche", 1.2]]);
});

test("coming down and then being lost ends the hold", () => {
  const tracker = new HoldTracker();
  watch(tracker, 0, 2, "planche");
  watch(tracker, 2, 2.2, null, 0.9);
  watch(tracker, 2.2, 2.8, null, 0);
  watch(tracker, 2.8, 4, "planche");
  assert.deepEqual(seconds(tracker), [["planche", 1.9], ["planche", 1.1]]);
});

test("being lost for long ends the hold, without counting the time away", () => {
  const tracker = new HoldTracker();
  watch(tracker, 0, 2, "planche");
  watch(tracker, 2, 5, null, 0);
  watch(tracker, 5, 7, "planche");
  assert.deepEqual(seconds(tracker), [["planche", 1.9], ["planche", 1.9]]);
});

test("a flash of a skill is not recorded as a hold", () => {
  const tracker = new HoldTracker();
  tracker.update(0, "fl", 0.9);
  tracker.update(0.5, "fl", 0.9);
  tracker.update(2, null, 0);
  assert.equal(tracker.finished.length, 0);
});
