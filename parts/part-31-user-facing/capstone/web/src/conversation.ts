/**
 * The conversation this front end holds, and where it keeps it.
 *
 * The history lives in the browser and is sent with every turn, so any worker can
 * answer any turn and a refresh loses nothing. That makes the client the author of
 * the history it sends, which is why every assistant turn comes back from the
 * server signed and goes back unchanged: the server refuses a history with an
 * assistant turn it did not sign (`fsllm.frontend.verify_history`). The client
 * never checks a signature. It cannot, and it does not need to.
 */

export interface HistoryTurn {
  role: "user" | "assistant";
  content: string;
  sig: string;
}

export interface TurnRecord {
  question: string;
  answer: string;
  release: string;
  runId: string;
  arm: string;
  state: string;
  firstTextS: number | null;
  sources: unknown[];
}

/** The part of `Storage` this module uses, so tests can pass a map. */
export interface KeyValueStore {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export interface Trail {
  switches: number;
  firstSwitch: number | null;
}

/** How many times consecutive turns were answered by different releases. */
export function trail(releases: string[]): Trail {
  let switches = 0;
  let firstSwitch: number | null = null;
  for (let index = 1; index < releases.length; index += 1) {
    if (releases[index] !== releases[index - 1]) {
      switches += 1;
      if (firstSwitch === null) {
        firstSwitch = index;
      }
    }
  }
  return { switches, firstSwitch };
}

const STORAGE_KEY = "fsllm-conversation";

function isHistoryTurn(value: unknown): value is HistoryTurn {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const record = value as Record<string, unknown>;
  return (
    (record["role"] === "user" || record["role"] === "assistant") &&
    typeof record["content"] === "string" &&
    typeof record["sig"] === "string"
  );
}

export class Conversation {
  id: string | null = null;
  history: HistoryTurn[] = [];
  turns: TurnRecord[] = [];

  /** The body the endpoint expects: the conversation so far and the next question. */
  requestBody(question: string): { conversation_id: string | null; question: string; history: HistoryTurn[] } {
    return { conversation_id: this.id, question, history: this.history };
  }

  /** Record a finished turn. The server's sealed history replaces the client's copy. */
  record(turn: TurnRecord, conversationId: string | null, sealed: unknown): void {
    if (conversationId !== null) {
      this.id = conversationId;
    }
    if (Array.isArray(sealed) && sealed.every(isHistoryTurn)) {
      this.history = sealed;
    }
    this.turns.push(turn);
  }

  releases(): string[] {
    return this.turns.map((turn) => turn.release);
  }

  save(store: KeyValueStore): void {
    store.setItem(STORAGE_KEY, JSON.stringify({ id: this.id, history: this.history, turns: this.turns }));
  }

  static load(store: KeyValueStore): Conversation {
    const conversation = new Conversation();
    const raw = store.getItem(STORAGE_KEY);
    if (raw === null) {
      return conversation;
    }
    try {
      const parsed = JSON.parse(raw) as { id?: unknown; history?: unknown; turns?: unknown };
      conversation.id = typeof parsed.id === "string" ? parsed.id : null;
      conversation.history =
        Array.isArray(parsed.history) && parsed.history.every(isHistoryTurn) ? parsed.history : [];
      conversation.turns = Array.isArray(parsed.turns) ? (parsed.turns as TurnRecord[]) : [];
    } catch {
      store.removeItem(STORAGE_KEY);
    }
    return conversation;
  }

  static clear(store: KeyValueStore): Conversation {
    store.removeItem(STORAGE_KEY);
    return new Conversation();
  }
}
