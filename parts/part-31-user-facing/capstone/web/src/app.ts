/**
 * The page: one conversation, streamed, cited, and honest about how each turn ended.
 *
 * Everything the model wrote goes into the page through `textContent`, never
 * `innerHTML`. An answer is text a model generated from documents somebody else
 * wrote, and rendering it as markup would hand both of them the page.
 */

import { asSource, resolve, type Source } from "./citations.ts";
import { streamChat } from "./client.ts";
import { Conversation, trail, type TurnRecord } from "./conversation.ts";
import { display, THIS_PRODUCT, type Display } from "./display.ts";
import type { Frame } from "./sse.ts";

const ENDPOINT = "/chat/stream";

function element<T extends HTMLElement>(selector: string): T {
  const found = document.querySelector<T>(selector);
  if (found === null) {
    throw new Error(`the page has no ${selector}`);
  }
  return found;
}

function make(tag: string, className = "", text = ""): HTMLElement {
  const node = document.createElement(tag);
  if (className) {
    node.className = className;
  }
  if (text) {
    node.textContent = text;
  }
  return node;
}

/** The answer, with every `[n]` turned into a link to its source or marked as dangling. */
function renderAnswer(container: HTMLElement, text: string, sources: Source[]): void {
  container.replaceChildren();
  const resolution = resolve(text, sources);
  const byStart = new Map<number, [string, Source | null]>();
  for (const [marker, source] of resolution.resolved) {
    byStart.set(marker.start, [marker.value, source]);
  }
  for (const marker of resolution.dangling) {
    byStart.set(marker.start, [marker.value, null]);
  }
  let cursor = 0;
  const positions = [...byStart.keys()].sort((a, b) => a - b);
  for (const start of positions) {
    const entry = byStart.get(start);
    if (entry === undefined) {
      continue;
    }
    const [value, source] = entry;
    container.append(document.createTextNode(text.slice(cursor, start)));
    const label = `[${value}]`;
    if (source === null) {
      const dangling = make("span", "cite dangling", label);
      dangling.title = "the answer cites a source the server never sent";
      container.append(dangling);
    } else {
      const link = make("a", "cite", label) as HTMLAnchorElement;
      link.href = `#source-${source.n}`;
      link.title = `${source.title} (${source.doc_id}, characters ${source.start}-${source.end})`;
      container.append(link);
    }
    cursor = start + label.length;
  }
  container.append(document.createTextNode(text.slice(cursor)));
}

function renderSources(list: HTMLElement, sources: Source[]): void {
  list.replaceChildren();
  for (const source of sources) {
    const item = make("li", "source");
    item.id = `source-${source.n}`;
    item.append(make("span", "n", `[${source.n}]`), make("span", "title", ` ${source.title} `));
    item.append(make("code", "", `${source.doc_id}:${source.start}-${source.end}`));
    list.append(item);
  }
}

const ENDINGS: Record<Display["state"], string> = {
  complete: "",
  errored: "The server reported an error. What arrived before it is kept above.",
  partial: "Interrupted: the stream ended without a done frame, so this answer may be incomplete.",
  unchanged: "Nothing came back for this turn.",
};

function sourcesOf(frames: Frame[]): Source[] {
  const metadata = frames.find((frame) => frame.kind === "metadata");
  const raw = metadata?.data["sources"];
  return Array.isArray(raw) ? raw.map(asSource).filter((s): s is Source => s !== null) : [];
}

function stringField(frames: Frame[], kind: Frame["kind"], key: string): string {
  const value = frames.find((frame) => frame.kind === kind)?.data[key];
  return typeof value === "string" ? value : "";
}

function turnElement(question: string): { root: HTMLElement; answer: HTMLElement; sources: HTMLElement; meta: HTMLElement; note: HTMLElement } {
  const root = make("li", "turn");
  root.append(make("p", "question", question));
  const answer = make("p", "answer pending", "");
  const note = make("p", "note");
  const sources = make("ol", "sources");
  const meta = make("p", "meta");
  root.append(answer, note, sources, meta);
  return { root, answer, sources, meta, note };
}

function restore(transcript: HTMLElement, record: TurnRecord): void {
  const view = turnElement(record.question);
  const sources = record.sources.map(asSource).filter((s): s is Source => s !== null);
  renderAnswer(view.answer, record.answer, sources);
  view.answer.classList.remove("pending");
  view.root.classList.add(record.state);
  view.note.textContent = ENDINGS[record.state as Display["state"]] ?? "";
  renderSources(view.sources, sources);
  view.meta.textContent = `release ${record.release} · run ${record.runId} · ${record.arm}`;
  transcript.append(view.root);
}

async function showVersion(badge: HTMLElement): Promise<void> {
  try {
    const response = await fetch("/version");
    const body = (await response.json()) as { version?: string; labelled?: string[] };
    badge.textContent = `release ${body.version ?? "unknown"}`;
    if (body.labelled && body.labelled.length > 0) {
      badge.title = `held by a label the id cannot see move: ${body.labelled.join(", ")}`;
    }
  } catch {
    badge.textContent = "release unknown";
  }
}

function main(): void {
  const transcript = element<HTMLOListElement>("#transcript");
  const form = element<HTMLFormElement>("#ask");
  const input = element<HTMLTextAreaElement>("#question");
  const reset = element<HTMLButtonElement>("#reset");
  const warning = element<HTMLParagraphElement>("#mixed");
  let conversation = Conversation.load(window.localStorage);

  for (const record of conversation.turns) {
    restore(transcript, record);
  }
  void showVersion(element("#release"));

  reset.addEventListener("click", () => {
    conversation = Conversation.clear(window.localStorage);
    transcript.replaceChildren();
    warning.hidden = true;
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question) {
      return;
    }
    input.value = "";
    const view = turnElement(question);
    transcript.append(view.root);
    const frames: Frame[] = [];
    const button = form.querySelector("button[type=submit]");
    if (button instanceof HTMLButtonElement) {
      button.disabled = true;
    }
    void streamChat(ENDPOINT, conversation.requestBody(question), (frame) => {
      frames.push(frame);
      const shown = display(frames, THIS_PRODUCT);
      const sources = sourcesOf(frames);
      renderAnswer(view.answer, shown.text, sources);
      if (frame.kind === "metadata") {
        renderSources(view.sources, sources);
      }
    }).then((streamed) => {
      const shown = display(streamed.frames, THIS_PRODUCT);
      const sources = sourcesOf(streamed.frames);
      view.answer.classList.remove("pending");
      renderAnswer(view.answer, shown.text, sources);
      const state: Display["state"] = streamed.error && shown.state === "unchanged" ? "errored" : shown.state;
      view.root.classList.add(state);
      view.note.textContent = streamed.error && state === "errored" && !shown.text
        ? `The request failed: ${streamed.error}`
        : ENDINGS[state];
      const release = stringField(streamed.frames, "metadata", "release");
      const runId = stringField(streamed.frames, "metadata", "run_id");
      const arm = stringField(streamed.frames, "metadata", "arm");
      const ttft = streamed.firstChunkMs === null ? "no text" : `first text ${Math.round(streamed.firstChunkMs)} ms`;
      view.meta.textContent = `release ${release || "unknown"} · run ${runId || "none"} · ${arm || "no arm"} · ${ttft}`;
      const done = streamed.frames.find((frame) => frame.kind === "done")?.data;
      const conversationId = stringField(streamed.frames, "metadata", "conversation_id") || null;
      conversation.record(
        {
          question,
          answer: shown.text,
          release,
          runId,
          arm,
          state,
          firstTextS: streamed.firstChunkMs === null ? null : streamed.firstChunkMs / 1000,
          sources,
        },
        conversationId,
        done?.["history"],
      );
      conversation.save(window.localStorage);
      const crossed = trail(conversation.releases().filter((r) => r !== ""));
      warning.hidden = crossed.switches === 0;
      if (button instanceof HTMLButtonElement) {
        button.disabled = false;
      }
    });
  });
}

main();
