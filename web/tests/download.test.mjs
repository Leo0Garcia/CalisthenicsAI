// Run with: node --test web/tests/*.test.mjs
import assert from "node:assert/strict";
import { statSync } from "node:fs";
import test from "node:test";

import { downloader, NEEDS } from "../download.js";

const file = (...parts) => new Response(new ReadableStream({
  start(out) {
    parts.forEach((part) => out.enqueue(Uint8Array.from(part)));
    out.close();
  },
}));

test("progress runs from 0 to 1 over all files, and the files arrive whole", async (t) => {
  const files = { a: () => file([1, 2], [3]), b: () => file([4]) };
  t.mock.method(globalThis, "fetch", async (address) => files[address]());
  const shares = [];
  const get = downloader({ a: 3, b: 1 }, (share) => shares.push(share));
  assert.deepEqual([...(await get("a"))], [1, 2, 3]);
  assert.deepEqual([...(await get("b"))], [4]);
  assert.deepEqual(shares, [0.5, 0.75, 1]);
  await get("a"); // more than was counted on
  assert.equal(Math.max(...shares), 1);
});

test("a missing file is an error", async (t) => {
  t.mock.method(globalThis, "fetch", async () => new Response("", { status: 404 }));
  await assert.rejects(downloader({ a: 1 }, () => {})("a"), /404/);
});

test("the sizes are those of the models", () => {
  for (const [address, bytes] of Object.entries({ ...NEEDS.webgpu, ...NEEDS.wasm })) {
    if (address.startsWith("models/")) assert.equal(statSync(new URL(`../${address}`, import.meta.url)).size, bytes, address);
  }
});
