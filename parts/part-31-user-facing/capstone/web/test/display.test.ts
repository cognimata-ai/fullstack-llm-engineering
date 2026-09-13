import assert from "node:assert/strict";
import { test } from "node:test";

import { display, THIS_PRODUCT, type Check, type ClientPolicy } from "../src/display.ts";
import { receive } from "../src/sse.ts";
import { bytesOf, corpus } from "./corpus.ts";

function policy(name: string): ClientPolicy {
  const raw = corpus.policies[name];
  assert.ok(raw, `no policy ${name}`);
  return {
    name,
    order: raw.order as Check[],
    metadataTest: raw.metadata_test as ClientPolicy["metadataTest"],
    onError: raw.on_error as ClientPolicy["onError"],
    doneAnswer: raw.done_answer,
    requiresDone: raw.requires_done,
  };
}

test("this product's policy is the one the corpus records", () => {
  assert.deepStrictEqual(policy("this-product"), THIS_PRODUCT);
});

for (const stream of corpus.streams) {
  for (const name of Object.keys(corpus.policies)) {
    test(`${stream.name}: ${name} shows what the corpus records`, () => {
      const frames = receive([bytesOf(stream)]).frames;
      const shown = display(frames, policy(name));
      const expected = stream.shows[name];
      assert.ok(expected);
      assert.deepStrictEqual(
        {
          state: shown.state,
          text: shown.text,
          sources: shown.sources,
          updates: shown.updates,
          lost: shown.lost,
          erased: shown.erased,
          looks_finished: shown.looksFinished,
        },
        expected,
      );
    });
  }
}
