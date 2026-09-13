import assert from "node:assert/strict";
import { test } from "node:test";

import { asSource, markers, perChunk, resolve, straddles } from "../src/citations.ts";
import { corpus } from "./corpus.ts";

test("markers of both styles, in reading order", () => {
  const { text, expected } = corpus.citations.markers;
  assert.deepStrictEqual(markers(text), expected);
});

test("resolution names dangling markers and uncited sources", () => {
  const { text, sources, resolved, dangling, uncited } = corpus.citations.resolve;
  const result = resolve(text, sources);
  assert.deepStrictEqual(result.resolved.map(([, source]) => source.n), resolved);
  assert.deepStrictEqual(result.dangling.map((marker) => marker.value), dangling);
  assert.deepStrictEqual(result.uncited.map((source) => source.n), uncited);
});

test("a marker cut by a chunk boundary is invisible chunk by chunk", () => {
  const { chunks, straddles: expected, per_chunk, markers: total } = corpus.citations.straddle;
  assert.deepStrictEqual(straddles(chunks).map((marker) => marker.value), expected);
  assert.equal(perChunk(chunks), per_chunk);
  assert.equal(markers(chunks.join("")).length, total);
});

test("a source is read from a frame defensively", () => {
  assert.equal(asSource("https://arxiv.org/pdf/1706.03762.pdf"), null);
  assert.equal(asSource({ n: "1", doc_id: "x" }), null);
  assert.deepStrictEqual(asSource({ n: 2, doc_id: "warranty" }), {
    n: 2,
    doc_id: "warranty",
    start: 0,
    end: 0,
    title: "warranty",
  });
});
