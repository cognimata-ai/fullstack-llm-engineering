// Record what a real browser does with the conformance streams.
//
//   PLAYWRIGHT_MODULES=<dir holding node_modules/playwright> node browser.mjs <stream-server-url>
//
// Run by measure.py, which starts streamserver.py first and writes browser.json from
// what this prints. Every stream is read byte for byte as conformance.json records it,
// so what Chromium's own EventSource dispatches can be compared with the grammar as
// fsllm.receive and the TypeScript front end implement it.

import { createRequire } from "node:module";
import { readFileSync } from "node:fs";

const base = process.argv[2];
const modules = process.env.PLAYWRIGHT_MODULES;
if (!base || !modules) {
  console.error("usage: PLAYWRIGHT_MODULES=<dir> node browser.mjs <base-url>");
  process.exit(2);
}
const require = createRequire(modules.endsWith("/") ? modules : `${modules}/`);
const { chromium } = require("playwright");
const corpus = JSON.parse(readFileSync(new URL("./conformance.json", import.meta.url), "utf-8"));
const encoder = new TextEncoder();

async function counts() {
  const response = await fetch(`${base}/counts`);
  return response.json();
}

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage();
await page.goto(`${base}/blank`);

const out = {
  agent: await page.evaluate(() => navigator.userAgent),
  playwright: require("playwright/package.json").version,
  corpus_sha256: corpus.corpus_sha256,
  eventsource: {},
};

async function listen(url, closeOnError, waitMs) {
  return page.evaluate(
    ({ url, closeOnError, waitMs }) =>
      new Promise((resolve) => {
        const source = new EventSource(url);
        const messages = [];
        const named = {};
        let errors = 0;
        let opens = 0;
        let settled = false;
        const finish = () => {
          if (settled) return;
          settled = true;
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
        setTimeout(finish, waitMs);
      }),
    { url, closeOnError, waitMs },
  );
}

// 1. Every stream, closing on the first error -- the audited Next.js lesson's handler.
for (const stream of corpus.streams) {
  out.eventsource[stream.name] = await listen(`${base}/stream/${stream.name}?delay=0.005`, true, 5000);
}

// 2. The same clean end, left open: EventSource treats it as a failure and asks again.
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

// 3. The audited service's media type.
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

// 4. Where reader.read() ends: one read per yield when the server pauses, fewer when it does not.
async function readSizes(url) {
  return page.evaluate(async (url) => {
    const response = await fetch(url);
    const reader = response.body.getReader();
    const sizes = [];
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      sizes.push(value.length);
    }
    return sizes;
  }, url);
}
{
  const clean = corpus.streams.find((s) => s.name === "clean");
  out.reads = {
    stream: "clean",
    yield_sizes: clean.yields.map((piece) => encoder.encode(piece).length),
    spaced: { delay_s: 0.05, sizes: await readSizes(`${base}/stream/clean?delay=0.05`) },
    unspaced: { delay_s: 0, sizes: await readSizes(`${base}/stream/clean?delay=0`) },
  };
}

// 5. A character cut in two by a read boundary, decoded both ways.
{
  const wide = corpus.streams.find((s) => s.name === "wide");
  let split = -1;
  let offset = 0;
  for (const character of wide.yields.join("")) {
    const width = encoder.encode(character).length;
    if (width > 1) {
      split = offset + 1;
      break;
    }
    offset += width;
  }
  out.decode = await page.evaluate(async (url) => {
    const response = await fetch(url);
    const reader = response.body.getReader();
    const reads = [];
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      reads.push(value);
    }
    const count = (text) => [...text].filter((c) => c === "\uFFFD").length;
    const separately = reads.map((read) => new TextDecoder().decode(read)).join("");
    const decoder = new TextDecoder();
    const streamed = reads.map((read) => decoder.decode(read, { stream: true })).join("") + decoder.decode();
    return {
      sizes: reads.map((read) => read.length),
      replacement_without_stream: count(separately),
      replacement_with_stream: count(streamed),
    };
  }, `${base}/stream/wide?split=${split}&delay=0.1`);
  out.decode.stream = "wide";
  out.decode.split = split;
}

// 6. A body that breaks off, and one that ends cleanly with no terminator.
async function ending(url) {
  return page.evaluate(async (url) => {
    const response = await fetch(url);
    const reader = response.body.getReader();
    let bytes = 0;
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) return { rejected: false, bytes, error: null };
        bytes += value.length;
      }
    } catch (error) {
      return { rejected: true, bytes, error: String(error) };
    }
  }, url);
}
out.cut = { stream: "cut", ...(await ending(`${base}/stream/cut?delay=0.02`)) };
out.silent = { stream: "silent", ...(await ending(`${base}/stream/silent?delay=0.02`)) };

// 7. The front end's own receiver, compiled, running inside the browser on fetch reads.
{
  const received = await page.evaluate(
    async ({ base, names }) => {
      const { receive } = await import(`${base}/dist/sse.js`);
      const result = {};
      for (const name of names) {
        const response = await fetch(`${base}/stream/${name}?delay=0.002`);
        const reader = response.body.getReader();
        const reads = [];
        try {
          for (;;) {
            const { value, done } = await reader.read();
            if (done) break;
            reads.push(value);
          }
        } catch {
          // a cut stream rejects; what arrived before it is still read
        }
        result[name] = receive(reads).frames.map((frame) => frame.data);
      }
      return result;
    },
    { base, names: corpus.streams.map((s) => s.name) },
  );
  out.typescript = Object.fromEntries(
    corpus.streams.map((s) => [s.name, JSON.stringify(received[s.name]) === JSON.stringify(s.spec.payloads)]),
  );
}

await browser.close();
console.log(JSON.stringify(out));
