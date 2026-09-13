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
/** How many times consecutive turns were answered by different releases. */
export function trail(releases) {
    let switches = 0;
    let firstSwitch = null;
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
function isHistoryTurn(value) {
    if (typeof value !== "object" || value === null) {
        return false;
    }
    const record = value;
    return ((record["role"] === "user" || record["role"] === "assistant") &&
        typeof record["content"] === "string" &&
        typeof record["sig"] === "string");
}
export class Conversation {
    id = null;
    history = [];
    turns = [];
    /** The body the endpoint expects: the conversation so far and the next question. */
    requestBody(question) {
        return { conversation_id: this.id, question, history: this.history };
    }
    /** Record a finished turn. The server's sealed history replaces the client's copy. */
    record(turn, conversationId, sealed) {
        if (conversationId !== null) {
            this.id = conversationId;
        }
        if (Array.isArray(sealed) && sealed.every(isHistoryTurn)) {
            this.history = sealed;
        }
        this.turns.push(turn);
    }
    releases() {
        return this.turns.map((turn) => turn.release);
    }
    save(store) {
        store.setItem(STORAGE_KEY, JSON.stringify({ id: this.id, history: this.history, turns: this.turns }));
    }
    static load(store) {
        const conversation = new Conversation();
        const raw = store.getItem(STORAGE_KEY);
        if (raw === null) {
            return conversation;
        }
        try {
            const parsed = JSON.parse(raw);
            conversation.id = typeof parsed.id === "string" ? parsed.id : null;
            conversation.history =
                Array.isArray(parsed.history) && parsed.history.every(isHistoryTurn) ? parsed.history : [];
            conversation.turns = Array.isArray(parsed.turns) ? parsed.turns : [];
        }
        catch {
            store.removeItem(STORAGE_KEY);
        }
        return conversation;
    }
    static clear(store) {
        store.removeItem(STORAGE_KEY);
        return new Conversation();
    }
}
