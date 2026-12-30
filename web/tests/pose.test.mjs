import assert from "node:assert/strict";
import test from "node:test";

import { PoseFinder } from "../pose.js";

globalThis.document = { createElement: () => ({ getContext: () => ({}) }) };

// A finder whose close-up can only be read when it is turned to within 20 degrees of `upright`.
function finder(upright) {
  const pose = Object.assign(new PoseFinder(), { turned: [], searches: 0 });
  pose.search = async () => {
    pose.searches++;
    return { centre: [0, 0], size: 1, angle: 0 };
  };
  pose.read = async (source, width, height, { angle }) => {
    const degrees = Math.round((angle * 180) / Math.PI);
    pose.turned.push(degrees);
    const off = Math.abs(((degrees - upright + 540) % 360) - 180);
    return off <= 20 ? { joints: [] } : null;
  };
  return pose;
}

const FRAME = 0.05; // seconds

test("a close-up that stays unreadable is tried other ways up until it can be read", async () => {
  for (let upright = 0; upright < 360; upright += 15) {
    const pose = finder(upright);
    let frame = 0;
    while (!(await pose.find(null, 1, 1, frame * FRAME))) assert.ok(++frame < 24, `${upright} degrees never read`);
    assert.equal(pose.unread, 0);
  }
});

test("losing the athlete for a moment does not turn the close-up", async () => {
  const pose = finder(180);
  for (let frame = 0; frame < 10; frame++) assert.equal(await pose.find(null, 1, 1, frame * FRAME), null);
  assert.deepEqual([...new Set(pose.turned)], [0]);
});

test("a close-up that can be read is left as it is", async () => {
  const pose = finder(0);
  for (let frame = 0; frame < 5; frame++) assert.ok(await pose.find(null, 1, 1, frame));
  assert.deepEqual(pose.turned, [0, 0, 0, 0, 0]);
  assert.equal(pose.searches, 1);
});

test("it says how long someone has been in view but unreadable", async () => {
  const pose = finder(0);
  await pose.find(null, 1, 1, 3);
  pose.read = async () => null;
  await pose.find(null, 1, 1, 5);
  assert.equal(pose.unread, 2);
  await pose.find(null, 1, 1, 1); // rewound
  assert.equal(pose.unread, 0);
  pose.search = async () => null;
  await pose.find(null, 1, 1, 9);
  assert.equal(pose.unread, 0);
});
