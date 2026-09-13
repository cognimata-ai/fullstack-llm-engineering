/**
 * The corpus both receivers are held to, read from the part's data directory.
 *
 * Written by `data/make_fixtures.py` from hand-labelled streams and checked
 * against Python's `fsllm.receive` before it was written. Nothing in these tests
 * restates an expected value: every one comes out of that file.
 */

import { readFileSync } from "node:fs";

export interface CorpusEvent {
  data: string;
  type: string;
  last_id: string;
}

export interface Shown {
  state: string;
  text: string;
  sources: unknown[];
  updates: number;
  lost: [number, string][];
  erased: string;
  looks_finished: boolean;
}

export interface Stream {
  name: string;
  yields: string[];
  clean_eof: boolean;
  spec: { events: CorpusEvent[]; payloads: unknown[]; unterminated: string; retry_ms: number | null };
  ending: { kind: string; decidable: boolean };
  shows: Record<string, Shown>;
}

export interface CorpusPolicy {
  order: string[];
  metadata_test: string;
  on_error: string;
  done_answer: boolean;
  requires_done: boolean;
}

export interface Corpus {
  streams: Stream[];
  policies: Record<string, CorpusPolicy>;
  citations: {
    resolve: { text: string; sources: { n: number; doc_id: string; start: number; end: number; title: string }[]; resolved: number[]; dangling: string[]; uncited: number[] };
    markers: { text: string; expected: { style: string; value: string; start: number; end: number }[] };
    straddle: { chunks: string[]; straddles: string[]; per_chunk: number; markers: number };
  };
  conversation: { conversation_id: string; turns: { question: string; release: string }[]; switches: number; first_switch: number | null };
}

export const corpus = JSON.parse(
  readFileSync(new URL("../../../data/conformance.json", import.meta.url), "utf-8"),
) as Corpus;

export function bytesOf(stream: Stream): Uint8Array {
  return new TextEncoder().encode(stream.yields.join(""));
}
