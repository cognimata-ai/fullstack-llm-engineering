/**
 * What reaches the screen: a client's dispatch order, replayed over frames.
 *
 * The twin of `fsllm.receive.display`. A policy is data, not code, so the audited
 * Gradio client's order and this product's are the same function with different
 * arguments -- and the tests read both policies out of `conformance.json` rather
 * than restating them here.
 */
import { truthy } from "./sse.js";
export const THIS_PRODUCT = {
    name: "this-product",
    order: ["error", "done", "chunk", "metadata"],
    metadataTest: "kind",
    onError: "keep",
    doneAnswer: true,
    requiresDone: true,
};
function matches(check, data, metadataTest) {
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
function roles(data) {
    const found = ["error", "done", "chunk"].filter((check) => matches(check, data, "kind"));
    if ("answer" in data && !found.includes("done")) {
        found.push("answer");
    }
    return found;
}
/** Replay a frame sequence through a client's dispatch. */
export function display(frames, policy) {
    let text = "";
    let sources = [];
    let updates = 0;
    const lost = [];
    let erased = "";
    let state = "";
    for (const [index, frame] of frames.entries()) {
        const data = frame.data;
        const branch = policy.order.find((check) => matches(check, data, policy.metadataTest)) ?? null;
        const acted = new Set(branch === null ? [] : [branch]);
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
    const finalState = state === "" ? (updates === 0 ? "unchanged" : "partial") : state;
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
