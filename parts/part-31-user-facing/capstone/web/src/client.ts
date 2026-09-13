/**
 * One streamed turn over `fetch`, with the three buffers a receiver needs.
 *
 * `fetch` rather than `EventSource`, for a reason that is structural rather than
 * a preference: the endpoint takes the conversation in a POST body, and an
 * `EventSource` can only send a GET with no body. `reader.read()` hands back
 * whatever the network delivered, cut wherever it liked, so every read goes
 * through the incremental parser and nothing assumes a read is a frame.
 */

import { EventStreamParser, toFrames, type Frame, type SseEvent } from "./sse.ts";

export interface StreamResult {
  frames: Frame[];
  /** False when a read rejected: the body broke off rather than ending. */
  clean: boolean;
  error: string | null;
  status: number;
  /** Milliseconds from the request to the first frame of any kind. */
  firstFrameMs: number | null;
  /** Milliseconds from the request to the first chunk of text. The clock the user feels. */
  firstChunkMs: number | null;
  totalMs: number;
}

export async function streamChat(
  url: string,
  body: unknown,
  onFrame: (frame: Frame, elapsedMs: number) => void,
  signal: AbortSignal | null = null,
): Promise<StreamResult> {
  const started = performance.now();
  const frames: Frame[] = [];
  let firstFrameMs: number | null = null;
  let firstChunkMs: number | null = null;

  const deliver = (events: SseEvent[]): void => {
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

  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json", accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (caught) {
    return result(frames, false, String(caught), 0, null, null, started);
  }
  if (!response.ok || response.body === null) {
    const detail = await response.text().catch(() => "");
    return result(frames, true, `HTTP ${response.status}: ${detail}`, response.status, null, null, started);
  }

  const parser = new EventStreamParser();
  const reader = response.body.getReader();
  let clean = true;
  let error: string | null = null;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      deliver(parser.feed(value));
    }
  } catch (caught) {
    clean = false;
    error = String(caught);
  }
  deliver(parser.close().events);
  return result(frames, clean, error, response.status, firstFrameMs, firstChunkMs, started);
}

function result(
  frames: Frame[],
  clean: boolean,
  error: string | null,
  status: number,
  firstFrameMs: number | null,
  firstChunkMs: number | null,
  started: number,
): StreamResult {
  return { frames, clean, error, status, firstFrameMs, firstChunkMs, totalMs: performance.now() - started };
}
