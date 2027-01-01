// Run with: node --test web/tests/*.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const bytes = readFileSync(new URL("../models/athlete.glb", import.meta.url));
const { nodes, meshes, accessors } = JSON.parse(bytes.subarray(20, 20 + bytes.readUInt32LE(12)));

test("the 3D body has every bone that body3d.js turns", () => {
  const names = new Set(nodes.map(({ name }) => name.replace(".", ""))); // as three.js names them
  const fingers = ["index", "middle", "ring", "little"].flatMap((finger) => [1, 2, 3].map((part) => finger + part));
  const limbs = ["clavicle", "cap", "arm", "fore1", "fore2", "hand", "thumb1", "thumb2", ...fingers, "thigh", "shin", "foot", "toe"];
  const turned = ["pelvis", "spine", "chest", "neck", "head", ...limbs.flatMap((limb) => [`${limb}L`, `${limb}R`])];
  assert.deepEqual(turned.filter((name) => !names.has(name)), []);
  // A bone without a turn would stop the drawing.
  assert.deepEqual([...names].filter((name) => !turned.includes(name) && !["skin", "rig"].includes(name)), []);
});

test("the 3D body says how far along it each place is, and where the shorts are", () => {
  assert.equal(meshes.length, 1);
  const { POSITION, _REACH, _SHORTS } = meshes[0].primitives[0].attributes;
  for (const attribute of [_REACH, _SHORTS]) assert.equal(accessors[attribute].count, accessors[POSITION].count);
});

test("the 3D body stays small enough to download on a phone", () => {
  assert.ok(bytes.length < 600_000, `${bytes.length} bytes`);
});
