// Record what Node's own EventSource does with the conformance streams.
//
//   node --experimental-eventsource eventsource.mjs <stream-server-url>
//
// Node's EventSource is undici's implementation of the same WHATWG algorithm Chromium
// implements, written by different people. Run by measure.py, which writes node.json.

import { readFileSync } from "node:fs";

const base = process.argv[2];
if (!base || typeof EventSource === "undefined") {
  console.error("usage: node --experimental-eventsource eventsource.mjs <base-url>");
  process.exit(2);
}
const corpus = JSON.parse(readFileSync(new URL("./conformance.json", import.meta.url), "utf-8"));

async function counts() {
  const response = await fetch(`${base}/counts`);
  return response.json();
}

function listen(url, closeOnError, waitMs) {
  return new Promise((resolve) => {
    const source = new EventSource(url);
    const messages = [];
    const named = {};
    let errors = 0;
    let opens = 0;
    let settled = false;
    let timer = null;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      const readyState = source.readyState;
      source.close();
      resolve({ messages, named, errors, opens, ready_state: readyState });
    };
    source.onopen = () => {
      opens += 1;
    };
    source.onmessage = (event) => messages.push(event.data);
    for (const type of ["metadata", "chunk", "done"]) {
      source.addEventListener(type, (event) => {
        (named[type] ??= []).push(event.data);
      });
    }
    source.onerror = () => {
      errors += 1;
      if (closeOnError) finish();
    };
    timer = setTimeout(finish, waitMs);
  });
}

const out = {
  agent: `node ${process.version}, undici ${process.versions.undici}`,
  corpus_sha256: corpus.corpus_sha256,
  eventsource: {},
};

for (const stream of corpus.streams) {
  out.eventsource[stream.name] = await listen(`${base}/stream/${stream.name}?delay=0.005`, true, 5000);
}

{
  const before = await counts();
  const result = await listen(`${base}/stream/silent?delay=0.005`, false, 7000);
  const after = await counts();
  out.reconnect = {
    stream: "silent",
    wait_ms: 7000,
    requests: (after["/stream/silent"] ?? 0) - (before["/stream/silent"] ?? 0),
    ...result,
  };
}

{
  const before = await counts();
  const result = await listen(`${base}/stream/clean?type=text/plain`, false, 5000);
  const after = await counts();
  out.media_type = {
    type: "text/plain",
    requests: (after["/stream/clean"] ?? 0) - (before["/stream/clean"] ?? 0),
    ...result,
  };
}

console.log(JSON.stringify(out));
