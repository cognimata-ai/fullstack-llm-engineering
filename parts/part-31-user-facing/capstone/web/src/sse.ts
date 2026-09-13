/**
 * The event-stream grammar, fed one read at a time, and the frames it carries.
 *
 * This is the TypeScript twin of `fsllm.receive.EventStreamParser`, and both are
 * held to the same corpus: `parts/part-31-user-facing/data/conformance.json`. It
 * keeps all three buffers a receiver needs:
 *
 * 1. bytes to text -- `TextDecoder` with `{ stream: true }`, so a character cut
 *    in two by a read boundary is decoded whole. The decoder also removes one
 *    byte-order mark at the start of the stream, which is the grammar's rule.
 * 2. text to lines -- the unfinished line is carried into the next read, and a
 *    CR at the very end of a read waits to see whether an LF follows.
 * 3. lines to events -- WHATWG HTML, "Interpreting an event stream": CRLF, LF or
 *    CR end a line; one space after the colon is stripped; a comment starts with
 *    a colon; an event that never reaches its blank line is discarded.
 *
 * A browser's `EventSource` implements the same grammar and cannot be used here:
 * it can only issue a GET with no body, and this product's endpoint takes the
 * conversation in a POST.
 */

export interface SseEvent {
  data: string;
  type: string;
  lastId: string;
}

export class EventStreamParser {
  #decoder = new TextDecoder("utf-8");
  #line = "";
  #skipLf = false;
  #data: string[] = [];
  #type = "";
  #lastId = "";
  retryMs: number | null = null;

  /** Decode one read incrementally and return the events it completed. */
  feed(read: Uint8Array): SseEvent[] {
    return this.#consume(this.#decoder.decode(read, { stream: true }));
  }

  /** End the stream: the events a final flush completed, and whether anything was thrown away. */
  close(): { events: SseEvent[]; discarded: boolean } {
    const events = this.#consume(this.#decoder.decode());
    const discarded = this.#line !== "" || this.#data.length > 0;
    this.#line = "";
    this.#data = [];
    this.#type = "";
    return { events, discarded };
  }

  #consume(text: string): SseEvent[] {
    let buffer = this.#line + text;
    if (this.#skipLf && buffer.length > 0) {
      if (buffer.startsWith("\n")) {
        buffer = buffer.slice(1);
      }
      this.#skipLf = false;
    }
    const events: SseEvent[] = [];
    let position = 0;
    for (;;) {
      const cr = buffer.indexOf("\r", position);
      const lf = buffer.indexOf("\n", position);
      if (cr === -1 && lf === -1) {
        break;
      }
      let end: number;
      let after: number;
      if (cr === -1 || (lf !== -1 && lf < cr)) {
        end = lf;
        after = lf + 1;
      } else if (cr + 1 < buffer.length) {
        end = cr;
        after = buffer[cr + 1] === "\n" ? cr + 2 : cr + 1;
      } else {
        end = cr;
        after = cr + 1;
        this.#skipLf = true;
      }
      const event = this.#process(buffer.slice(position, end));
      if (event !== null) {
        events.push(event);
      }
      position = after;
    }
    this.#line = buffer.slice(position);
    return events;
  }

  #process(line: string): SseEvent | null {
    if (line === "") {
      return this.#dispatch();
    }
    if (line.startsWith(":")) {
      return null;
    }
    const colon = line.indexOf(":");
    const name = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (name === "event") {
      this.#type = value;
    } else if (name === "data") {
      this.#data.push(value);
    } else if (name === "id") {
      if (!value.includes("\u0000")) {
        this.#lastId = value;
      }
    } else if (name === "retry" && /^[0-9]+$/.test(value)) {
      this.retryMs = Number(value);
    }
    return null;
  }

  #dispatch(): SseEvent | null {
    if (this.#data.length === 0) {
      this.#type = "";
      return null;
    }
    const event = { data: this.#data.join("\n"), type: this.#type || "message", lastId: this.#lastId };
    this.#data = [];
    this.#type = "";
    return event;
  }
}

export type Payload = Record<string, unknown>;
export type FrameKind = "metadata" | "chunk" | "done" | "error";

export interface Frame {
  kind: FrameKind;
  data: Payload;
}

/** Python's truthiness, so that `data.get("done")` means the same thing in both languages. */
export function truthy(value: unknown): boolean {
  if (value === null || value === undefined || value === false || value === 0 || value === "") {
    return false;
  }
  if (Array.isArray(value)) {
    return value.length > 0;
  }
  if (typeof value === "object") {
    return Object.keys(value).length > 0;
  }
  return true;
}

/** Terminal kinds first, exactly as `fsllm.receive.kind_of` and Part 29's parse decide. */
export function kindOf(data: Payload): FrameKind {
  if ("error" in data) {
    return "error";
  }
  if (truthy(data["done"])) {
    return "done";
  }
  if ("chunk" in data) {
    return "chunk";
  }
  return "metadata";
}

/** Parse each event's data as a JSON object; count the ones that are not. */
export function toFrames(events: SseEvent[]): { frames: Frame[]; dropped: number } {
  const frames: Frame[] = [];
  let dropped = 0;
  for (const event of events) {
    let data: unknown;
    try {
      data = JSON.parse(event.data);
    } catch {
      dropped += 1;
      continue;
    }
    if (typeof data !== "object" || data === null || Array.isArray(data)) {
      dropped += 1;
      continue;
    }
    const payload = data as Payload;
    frames.push({ kind: kindOf(payload), data: payload });
  }
  return { frames, dropped };
}

/** Every event and frame in a sequence of reads, and whether the end threw anything away. */
export function receive(reads: Uint8Array[]): {
  events: SseEvent[];
  frames: Frame[];
  dropped: number;
  discarded: boolean;
  retryMs: number | null;
} {
  const parser = new EventStreamParser();
  const events: SseEvent[] = [];
  for (const read of reads) {
    events.push(...parser.feed(read));
  }
  const closing = parser.close();
  events.push(...closing.events);
  const { frames, dropped } = toFrames(events);
  return { events, frames, dropped, discarded: closing.discarded, retryMs: parser.retryMs };
}
