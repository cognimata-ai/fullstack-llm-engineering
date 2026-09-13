/**
 * Citation markers, and what they resolve to.
 *
 * The twin of the marker half of `fsllm.frontend`. The metadata frame numbers its
 * sources from 1 and the model is asked to cite `[n]` against the same numbers, so
 * a marker resolves by lookup. Rendering happens on the accumulated text, never
 * chunk by chunk, because a chunk boundary routinely cuts `[` from `1]`.
 */

export interface Marker {
  style: "number" | "arxiv";
  value: string;
  start: number;
  end: number;
}

export interface Source {
  n: number;
  doc_id: string;
  start: number;
  end: number;
  title: string;
}

const NUMBER = /\[(\d{1,3})\]/g;
const ARXIV = /\[arXiv:\s*([^\]\s]+)\]/g;

/** Every marker of either style, in reading order. */
export function markers(text: string): Marker[] {
  const found: Marker[] = [];
  for (const match of text.matchAll(NUMBER)) {
    found.push({ style: "number", value: match[1] ?? "", start: match.index, end: match.index + match[0].length });
  }
  for (const match of text.matchAll(ARXIV)) {
    found.push({ style: "arxiv", value: match[1] ?? "", start: match.index, end: match.index + match[0].length });
  }
  return found.sort((a, b) => a.start - b.start);
}

export interface Resolution {
  resolved: [Marker, Source][];
  dangling: Marker[];
  uncited: Source[];
}

/** Resolve `[n]` markers against the sources the metadata frame carried. */
export function resolve(text: string, sources: Source[]): Resolution {
  const byN = new Map(sources.map((source) => [source.n, source] as const));
  const resolved: [Marker, Source][] = [];
  const dangling: Marker[] = [];
  for (const marker of markers(text)) {
    if (marker.style !== "number") {
      continue;
    }
    const source = byN.get(Number(marker.value));
    if (source === undefined) {
      dangling.push(marker);
    } else {
      resolved.push([marker, source]);
    }
  }
  const cited = new Set(resolved.map(([, source]) => source.n));
  return { resolved, dangling, uncited: sources.filter((source) => !cited.has(source.n)) };
}

/** Markers that a chunk boundary cuts in two. */
export function straddles(chunks: string[]): Marker[] {
  const boundaries: number[] = [];
  let offset = 0;
  for (const chunk of chunks.slice(0, -1)) {
    offset += chunk.length;
    boundaries.push(offset);
  }
  return markers(chunks.join("")).filter((marker) =>
    boundaries.some((boundary) => marker.start < boundary && boundary < marker.end),
  );
}

/** Markers a renderer finds when it looks at each chunk on its own. */
export function perChunk(chunks: string[]): number {
  return chunks.reduce((total, chunk) => total + markers(chunk).length, 0);
}

/** A source as a frame carries it, or null when the value is not one. */
export function asSource(value: unknown): Source | null {
  if (typeof value !== "object" || value === null) {
    return null;
  }
  const record = value as Record<string, unknown>;
  if (typeof record["n"] !== "number" || typeof record["doc_id"] !== "string") {
    return null;
  }
  return {
    n: record["n"],
    doc_id: record["doc_id"],
    start: typeof record["start"] === "number" ? record["start"] : 0,
    end: typeof record["end"] === "number" ? record["end"] : 0,
    title: typeof record["title"] === "string" ? record["title"] : record["doc_id"],
  };
}
