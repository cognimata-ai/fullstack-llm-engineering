import assert from "node:assert/strict";
import { test } from "node:test";

import { receive } from "../src/sse.ts";
import { bytesOf, corpus, type Stream } from "./corpus.ts";

function events(stream: Stream, reads: Uint8Array[]) {
  return receive(reads).events.map((e) => ({ data: e.data, type: e.type, last_id: e.lastId }));
}

test("the corpus is not empty", () => {
  assert.ok(corpus.streams.length >= 15);
});

for (const stream of corpus.streams) {
  test(`${stream.name}: one read matches the grammar`, () => {
    const body = bytesOf(stream);
    const got = receive([body]);
    assert.deepStrictEqual(got.frames.map((f) => f.data), stream.spec.payloads);
    assert.deepStrictEqual(events(stream, [body]), stream.spec.events);
    assert.equal(got.discarded, stream.spec.unterminated === "discarded");
  });

  test(`${stream.name}: one read per yield, and one byte per read`, () => {
    const encoder = new TextEncoder();
    const perYield = stream.yields.map((piece) => encoder.encode(piece));
    const body = bytesOf(stream);
    const bytewise = Array.from(body, (_, i) => body.subarray(i, i + 1));
    assert.deepStrictEqual(receive(perYield).frames.map((f) => f.data), stream.spec.payloads);
    assert.deepStrictEqual(receive(bytewise).frames.map((f) => f.data), stream.spec.payloads);
  });

  test(`${stream.name}: every two-read cut delivers the same frames`, () => {
    const body = bytesOf(stream);
    for (let cut = 1; cut < body.length; cut += 1) {
      const got = receive([body.subarray(0, cut), body.subarray(cut)]).frames.map((f) => f.data);
      assert.deepStrictEqual(got, stream.spec.payloads, `cut at byte ${cut}`);
    }
  });
}

test("comments-bom: the retry field is read", () => {
  const stream = corpus.streams.find((s) => s.name === "comments-bom");
  assert.ok(stream);
  assert.equal(receive([bytesOf(stream)]).retryMs, stream.spec.retry_ms);
});
