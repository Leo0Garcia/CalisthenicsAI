// Run with: node --test web/tests/*.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { bodyOf, frame, poseOf, SKILLS } from "../figure.js";
import { compact, Holds, likeliest, NOT_A_SKILL } from "../holds.js";

const storage = (saved = null) => ({
  getItem: () => saved,
  setItem(_, value) {
    saved = value;
  },
});
const hold = (skill, seconds, session = 1) => ({
  session, guess: skill, skill, clear: true, seconds, sure: 0.9, options: [["full", 1]], body: { sides: [[[0, 0], [1, 0]]] },
});

test("holds are remembered, and the best time follows a corrected name", () => {
  const shelf = storage();
  const holds = new Holds(() => shelf);
  holds.add(hold("planche", 5));
  holds.add(hold("planche", 8));
  assert.equal(holds.best("planche"), 8);
  holds.rename(holds.all[1], "straddle planche");
  const later = new Holds(() => shelf);
  assert.equal(later.best("planche"), 5);
  assert.equal(later.best("straddle planche"), 8);
  assert.equal(later.all[1].guess, "planche");
  later.rename(later.all[0], NOT_A_SKILL);
  assert.equal(later.best("planche"), 0);
});

test("a hold with an unclear version is not a best until it is named", () => {
  const holds = new Holds(() => storage());
  holds.add({ ...hold("planche", 9), clear: false });
  assert.equal(holds.best("planche"), 0);
  holds.rename(holds.all[0], "planche"); // the athlete says it really was full
  assert.equal(holds.best("planche"), 9);
});

test("a session lists its own holds, newest first", () => {
  const holds = new Holds(() => storage());
  assert.deepEqual(holds.of(), []);
  holds.add(hold("planche", 5, 1));
  holds.add(hold("L-sit", 6, 2));
  holds.add(hold("handstand", 7, 2));
  assert.deepEqual(holds.of().map((h) => h.skill), ["handstand", "L-sit"]);
  assert.deepEqual(holds.of(3), []); // a set with no holds does not show the one before
});

test("damaged, full or blocked storage does not stop the app", (t) => {
  t.mock.method(console, "error", () => {});
  assert.deepEqual(new Holds(() => storage("{oops")).all, []);
  assert.deepEqual(new Holds(() => storage('[null, {"skill": 3}]')).all, []);
  const blocked = new Holds(() => {
    throw new Error("SecurityError");
  });
  assert.equal(blocked.add(hold("planche", 5)), false);
  assert.equal(blocked.best("planche"), 5);
});

test("the likeliest names come first and share out to 1", () => {
  assert.deepEqual(likeliest(["full", "tuck", "straddle"], [2, 0, 6]), [["straddle", 0.75], ["full", 0.25]]);
});

test("a saved body keeps the points that were never seen empty", () => {
  const body = { sides: [[null, [10, 20]], [[30, 20], null]], head: null, size: 100 };
  assert.deepEqual(compact(body), { sides: [[null, [0, 0]], [[0.2, 0], null]], head: null, size: 1 });
});

test("the site draws exactly the skills and versions the network can name", () => {
  const { families } = JSON.parse(readFileSync(new URL("../models/skillnet.json", import.meta.url)));
  const known = families.filter((f) => !["none", "feet", "seat"].includes(f.id));
  const list = (skills) => skills.map((s) => `${s.name}: ${[...(s.stages ?? ["full"])].sort()}`).sort();
  assert.deepEqual(list(SKILLS), list(known));
});

test("every pose can be drawn", () => {
  for (const { name, stages } of SKILLS) {
    for (const stage of stages) {
      assert.ok(frame(bodyOf(poseOf(name, stage))).every(Number.isFinite), `${stage} ${name}`);
    }
  }
});
