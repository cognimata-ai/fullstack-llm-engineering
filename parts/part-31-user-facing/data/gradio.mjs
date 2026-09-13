// Drive a Gradio page in Chromium and record what it shows.
//
//   PLAYWRIGHT_MODULES=<dir> node gradio.mjs published <gradio-url>
//   PLAYWRIGHT_MODULES=<dir> node gradio.mjs product <gradio-url>
//
// "published" is the audited client (gradio_published.py) over streamserver.py's
// /jam/stream: a normal answer, then the audited server's no-results reply, then an
// error after two chunks. "product" is this product's gradio_ui.py over its own API:
// one question, a reload, and whether the conversation came back.

import { createRequire } from "node:module";

const [mode, url] = process.argv.slice(2);
const modules = process.env.PLAYWRIGHT_MODULES;
if (!mode || !url || !modules) {
  console.error("usage: PLAYWRIGHT_MODULES=<dir> node gradio.mjs published|product <url>");
  process.exit(2);
}
const require = createRequire(modules.endsWith("/") ? modules : `${modules}/`);
const { chromium } = require("playwright");

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage();
await page.goto(url, { waitUntil: "networkidle" });
const out = { mode, agent: await page.evaluate(() => navigator.userAgent) };

async function settle(read, quietMs = 1500, limitMs = 20000) {
  // Gradio streams over its own queue, so wait until the text stops changing.
  const started = Date.now();
  let last = await read();
  let stableSince = Date.now();
  while (Date.now() - started < limitMs) {
    await page.waitForTimeout(250);
    const now = await read();
    if (now !== last) {
      last = now;
      stableSince = Date.now();
    } else if (Date.now() - stableSince >= quietMs) {
      break;
    }
  }
  return last;
}

if (mode === "published") {
  const answer = async () => ((await page.textContent("#answer")) ?? "").trim();
  out.initial = await answer();
  for (const question of ["answer", "nothing", "error"]) {
    await page.fill("#question textarea", question);
    await page.click("#ask");
    await page.waitForTimeout(1200);
    out[question] = await settle(answer);
  }
  out.nothing_left_previous_answer = out.nothing === out.answer;
} else {
  // One message can match several of these selectors at different depths, so keep
  // only the outermost match of each.
  const messages = async () =>
    page.$$eval("#chat .message, #chat [data-testid='bot'], #chat [data-testid='user']", (nodes) =>
      nodes
        .filter((node) => !nodes.some((other) => other !== node && other.contains(node)))
        .map((node) => (node.textContent ?? "").trim())
        .filter(Boolean),
    );
  const lastText = async () => JSON.stringify((await messages()).slice(-1));
  await page.fill("#question textarea", "How long is the warranty on the Northgate HDMI Cable 5m?");
  await page.keyboard.press("Enter");
  await page.waitForTimeout(1500);
  await settle(lastText);
  out.before_reload = await messages();
  await page.reload({ waitUntil: "networkidle" });
  await page.waitForTimeout(2500);
  out.after_reload = await messages();
  out.restored = out.after_reload.length > 0 && out.after_reload.length === out.before_reload.length;
}

await browser.close();
console.log(JSON.stringify(out));
