/**
 * What reaches the screen: a client's dispatch order, replayed over frames.
 *
 * The twin of `fsllm.receive.display`. A policy is data, not code, so the audited
 * Gradio client's order and this product's are the same function with different
 * arguments -- and the tests read both policies out of `conformance.json` rather
 * than restating them here.
 */

import { truthy, type Frame, type Payload } from "./sse.ts";

export type Check = "error" | "done" | "chunk" | "metadata";

export interface ClientPolicy {
  name: string;
  order: Check[];
  metadataTest: "kind" | "sources";
  onError: "keep" | "replace";
  doneAnswer: boolean;
  requiresDone: boolean;
}

export const THIS_PRODUCT: ClientPolicy = {
  name: "this-product",
  order: ["error", "done", "chunk", "metadata"],
  metadataTest: "kind",
  onError: "keep",
  doneAnswer: true,
  requiresDone: true,
};

export type DisplayState = "complete" | "errored" | "partial" | "unchanged";

export interface Display {
  state: DisplayState;
  text: string;
  sources: unknown[];
  updates: number;
  lost: [number, string][];
  erased: string;
  looksFinished: boolean;
}

function matches(check: Check, data: Payload, metadataTest: ClientPolicy["metadataTest"]): boolean {
  switch (check) {
    case "error":
      return "error" in data;
    case "done":
      return truthy(data["done"]);
    case "chunk":
      return "chunk" in data;
    case "metadata":
      return metadataTest === "sources" ? "sources" in data : true;
  }
}

function roles(data: Payload): string[] {
  const found: string[] = (["error", "done", "chunk"] as Check[]).filter((check) =>
    matches(check, data, "kind"),
  );
  if ("answer" in data && !found.includes("done")) {
    found.push("answer");
  }
  return found;
}

/** Replay a frame sequence through a client's dispatch. */
export function display(frames: Frame[], policy: ClientPolicy): Display {
  let text = "";
  let sources: unknown[] = [];
  let updates = 0;
  const lost: [number, string][] = [];
  let erased = "";
  let state: DisplayState | "" = "";
  for (const [index, frame] of frames.entries()) {
    const data = frame.data;
    const branch = policy.order.find((check) => matches(check, data, policy.metadataTest)) ?? null;
    const acted = new Set<string>(branch === null ? [] : [branch]);
    if (branch === "done" && "answer" in data) {
      acted.add("answer");
    }
    for (const role of roles(data)) {
      if (!acted.has(role)) {
        lost.push([index, role]);
      }
    }
    if (branch === "error") {
      if (policy.onError === "replace") {
        erased = text;
        text = `Error: ${String(data["error"])}`;
      }
      updates += 1;
      state = "errored";
      break;
    }
    if (branch === "metadata") {
      const raw = data["sources"];
      sources = Array.isArray(raw) ? [...raw] : [];
      continue;
    }
    if (branch === "chunk") {
      text += String(data["chunk"]);
      updates += 1;
      continue;
    }
    if (branch === "done") {
      if (policy.doneAnswer && "answer" in data) {
        text = String(data["answer"]);
      }
      updates += 1;
      state = "complete";
      break;
    }
  }
  const finalState: DisplayState = state === "" ? (updates === 0 ? "unchanged" : "partial") : state;
  const looksFinished = finalState === "complete" || (finalState === "partial" && !policy.requiresDone);
  return {
    state: finalState,
    text: updates > 0 ? text : "",
    sources,
    updates,
    lost,
    erased,
    looksFinished,
  };
}
