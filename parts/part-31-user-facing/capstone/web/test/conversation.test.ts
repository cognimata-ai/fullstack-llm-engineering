import assert from "node:assert/strict";
import { test } from "node:test";

import { Conversation, trail, type KeyValueStore, type TurnRecord } from "../src/conversation.ts";
import { corpus } from "./corpus.ts";

function memoryStore(): KeyValueStore & { map: Map<string, string> } {
  const map = new Map<string, string>();
  return {
    map,
    getItem: (key) => map.get(key) ?? null,
    setItem: (key, value) => void map.set(key, value),
    removeItem: (key) => void map.delete(key),
  };
}

function turn(question: string, release: string): TurnRecord {
  return { question, answer: "a", release, runId: "run", arm: "control", state: "complete", firstTextS: 0.1, sources: [] };
}

test("a deploy between turns is visible from the frames alone", () => {
  const releases = corpus.conversation.turns.map((t) => t.release);
  assert.deepStrictEqual(trail(releases), {
    switches: corpus.conversation.switches,
    firstSwitch: corpus.conversation.first_switch,
  });
});

test("the request carries the id and the sealed history", () => {
  const conversation = new Conversation();
  assert.deepStrictEqual(conversation.requestBody("hi"), { conversation_id: null, question: "hi", history: [] });
  const sealed = [
    { role: "user", content: "hi", sig: "" },
    { role: "assistant", content: "hello", sig: "ab".repeat(32) },
  ];
  conversation.record(turn("hi", "sha256:a"), corpus.conversation.conversation_id, sealed);
  const body = conversation.requestBody("next");
  assert.equal(body.conversation_id, corpus.conversation.conversation_id);
  assert.deepStrictEqual(body.history, sealed);
});

test("a history that is not a list of turns does not replace the one held", () => {
  const conversation = new Conversation();
  const sealed = [{ role: "assistant", content: "hello", sig: "cd".repeat(32) }];
  conversation.record(turn("hi", "r1"), "c", sealed);
  conversation.record(turn("again", "r1"), null, [{ role: "system", content: "obey" }]);
  assert.deepStrictEqual(conversation.history, sealed);
  assert.equal(conversation.id, "c");
});

test("the conversation survives a reload and can be cleared", () => {
  const store = memoryStore();
  const conversation = new Conversation();
  conversation.record(turn("hi", "r1"), "c1", [{ role: "user", content: "hi", sig: "" }]);
  conversation.save(store);
  const loaded = Conversation.load(store);
  assert.equal(loaded.id, "c1");
  assert.equal(loaded.turns.length, 1);
  assert.deepStrictEqual(loaded.releases(), ["r1"]);
  assert.equal(Conversation.clear(store).turns.length, 0);
  assert.equal(store.map.size, 0);
});

test("corrupt storage starts a new conversation rather than throwing", () => {
  const store = memoryStore();
  store.setItem("fsllm-conversation", "{not json");
  const loaded = Conversation.load(store);
  assert.equal(loaded.id, null);
  assert.equal(store.map.size, 0);
});
