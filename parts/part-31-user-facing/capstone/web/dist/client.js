/**
 * One streamed turn over `fetch`, with the three buffers a receiver needs.
 *
 * `fetch` rather than `EventSource`, for a reason that is structural rather than
 * a preference: the endpoint takes the conversation in a POST body, and an
 * `EventSource` can only send a GET with no body. `reader.read()` hands back
 * whatever the network delivered, cut wherever it liked, so every read goes
 * through the incremental parser and nothing assumes a read is a frame.
 */
import { EventStreamParser, toFrames } from "./sse.js";
export async function streamChat(url, body, onFrame, signal = null) {
    const started = performance.now();
    const frames = [];
    let firstFrameMs = null;
    let firstChunkMs = null;
    const deliver = (events) => {
        for (const frame of toFrames(events).frames) {
            const at = performance.now() - started;
            firstFrameMs ??= at;
            if (frame.kind === "chunk") {
                firstChunkMs ??= at;
            }
            frames.push(frame);
            onFrame(frame, at);
        }
    };
    let response;
    try {
        response = await fetch(url, {
            method: "POST",
            headers: { "content-type": "application/json", accept: "text/event-stream" },
            body: JSON.stringify(body),
            signal,
        });
    }
    catch (caught) {
        return result(frames, false, String(caught), 0, null, null, started);
    }
    if (!response.ok || response.body === null) {
        const detail = await response.text().catch(() => "");
        return result(frames, true, `HTTP ${response.status}: ${detail}`, response.status, null, null, started);
    }
    const parser = new EventStreamParser();
    const reader = response.body.getReader();
    let clean = true;
    let error = null;
    try {
        for (;;) {
            const { value, done } = await reader.read();
            if (done) {
                break;
            }
            deliver(parser.feed(value));
        }
    }
    catch (caught) {
        clean = false;
        error = String(caught);
    }
    deliver(parser.close().events);
    return result(frames, clean, error, response.status, firstFrameMs, firstChunkMs, started);
}
function result(frames, clean, error, status, firstFrameMs, firstChunkMs, started) {
    return { frames, clean, error, status, firstFrameMs, firstChunkMs, totalMs: performance.now() - started };
}
