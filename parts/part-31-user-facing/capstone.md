# Capstone v0.31 — the product answers over HTTP, and three front ends read it

v0.30 could say which release was running and what the gate that let it through had
evaluated. v0.31 is the first version that something other than a person at a
terminal can talk to: one streaming endpoint, and three readers of it held to the same
fifteen streams. It closes Stage 6, and the main line, at v5 — a public, streaming,
cited product.

Six new commands and a flag. `--serve` is the increment.

```
--serve  /web  /receive  /transport  /turns  /sources  /history
```

## The product change: `--serve`

```
uv sync --extra serve
FSLLM_HISTORY_KEY=<64 hex characters> \
  uv run python parts/part-31-user-facing/capstone/app.py --serve
```

The service listens on port 8031 (`--port N` moves it) and serves `GET /livez`,
`GET /readyz`, `GET /version`, the page at `/`, and one endpoint that matters,
`POST /chat/stream`. A request carries a question, a conversation id and the history
the client is holding:

```
{"question": "How much is it?",
 "conversation_id": "<32 hex characters, issued by this server>",
 "history": [{"role": "user", "content": "...", "sig": ""},
             {"role": "assistant", "content": "...", "sig": "<hmac>"}]}
```

Everything that can fail runs before the response object exists, so every such failure
is a status: a question that is empty or too long is a 422, a conversation id this
server could not have issued is a 400, a history with a turn it did not sign is a 400
naming the forged and foreign turns, and a missing knowledge base or a retrieval that
raised is a 503. That is Part 29's finding that a streamed response's status is fixed
when the handler returns, applied. From the first byte on, a failure is a frame:

```
metadata  conversation_id, turn, release, arm, run_id, model,
          sources [{n, doc_id, start, end, title}], refusal
chunk     {"chunk": "..."}, as the model writes
error     {"error": "...", "delivered": "the text already sent"}
done      answer, first_text_s, cost_usd, citations, history
```

The release is `/version`'s id. The arm is assigned by conversation with Part 30's
salted digest, so a conversation never changes arm between turns. The sources are
numbered, and the numbers are the ones the model was told to cite. The done frame's
citations are Part 10's verdict on every sentence, and its history is the conversation
with every assistant turn signed for the next request. The response carries
`cache-control: no-cache` and `x-accel-buffering: no`.

Three front ends read the same bytes:

```
terminal   uv run python parts/part-31-user-facing/capstone/terminal.py
browser    http://127.0.0.1:8031/
framework  uv run --with gradio \
             python parts/part-31-user-facing/capstone/gradio_ui.py
```

- **`terminal.py`** is the standard library and `fsllm.receive`: `http.client` reads
  whatever the socket has, and `EventStreamParser` carries a partial line or character
  to the next read. `--once` asks one question per flag and prints each turn as JSON.
- **`web/`** is TypeScript over a `fetch` reader, because `EventSource` has nowhere to
  put a conversation: `sse.ts` is the grammar, `display.ts` this product's dispatch,
  `citations.ts` resolves markers against the numbered sources and shows a dangling one
  as dangling, `conversation.ts` keeps the conversation in `localStorage`, and `app.ts`
  writes to the page through `textContent` only. The compiled `dist/` is committed, so
  the page runs from a fresh clone, and `make web` fails if it has gone stale. Each turn
  shows its release, run, arm and time to first text, and the page warns when one
  conversation has crossed two releases.
- **`gradio_ui.py`** keeps the conversation in `gr.BrowserState` rather than
  `gr.State`, which is server memory and the Chainlit chat's row of the survival table,
  and dispatches through `fsllm.receive.POLICIES["this-product"]` rather than the
  audited client's order.

## The harness change: the commit point

`llm_call(..., on_text=...)` streams on all three paths, and joining the pieces gives
the completion's text exactly. `Completion.first_text_s` records when the first piece
arrived. The retry ladder has a fifth rule — never retry past the commit point — so a
failure after the first piece is raised as `StreamInterrupted`, carrying what was
delivered and the classified cause, rather than retried into a second answer under the
first. The REPL streams too, and says so when an answer was interrupted.

## `/receive` — seven receivers, fifteen streams, every read boundary

```
'clean' is 667 bytes, so there are 666 places a read can end:
    naive        damaged at  650   one read per yield: 4 frames   one byte per read: 0
    decoded      damaged at  650   one read per yield: 4 frames   one byte per read: 0
    undecoded    damaged at    4   one read per yield: 4 frames   one byte per read: 4
    buffered     damaged at    0   one read per yield: 4 frames   one byte per read: 4
    lines        damaged at    0   one read per yield: 4 frames   one byte per read: 4
    spec         damaged at    0   one read per yield: 4 frames   one byte per read: 4
    eventsource  damaged at    0   one read per yield: 4 frames   one byte per read: 4
    every receiver passes the demo, because a local socket hands over each yield as its own read

what reaches the screen, audited Gradio client against this product:
    no-results          unchanged looks finished=False   complete  looks finished=True
    error-after-chunks  errored   looks finished=False   errored   looks finished=False
    cut                 partial   looks finished=True    partial   looks finished=False
    recorded in Gradio 6.27.0: after an answer, the no-results reply left '' on the page
      -- the previous answer cleared, the reply never shown
```

The command first prints every stream against every receiver with the whole body in
one read — `crlf` is where Part 29's `buffered` parse reads 0 frames and the grammar
reads 4 — then enumerates the cuts, then replays three streams through both dispatch
orders, and ends with Chromium's and Node's own `EventSource` agreeing with the grammar
on 15 of 15.

## `/transport` — why the page does not use `EventSource`

```
    endpoint             method  media type         EventSource              fetch
    jamwithai-stream     POST    text/plain         blocked: method, body, media-type reads
    ed-donner-idea       GET     text/event-stream  reads                    reads
    sse-starlette-named  GET     text/event-stream  silent: named-events     reads
    this-product         POST    text/event-stream  blocked: method, body    reads

    eventsource  has somewhere to put a conversation: False reconnects on its own: True
    fetch-reader has somewhere to put a conversation: True  reconnects on its own: False

recorded in HeadlessChrome/148.0.7778.96:
    a stream that ended cleanly, left open for 7000 ms: 3 request(s), 3 error event(s),
      6 message(s) -- the answer arrives again
    the audited media type, text/plain: 0 message(s), 1 error event(s), readyState 2
    a body that broke off: fetch's read rejected=True (TypeError: network error)
```

## `/turns` — what a follow-up sends, and where the conversation lives

```
Part 10's five follow-ups, bm25 k=5, structural chunks of 70 words with headings:
    the last turn alone -- a single-turn API   0/5 put the answer in front of the reader
    every turn, concatenated                   5/5 put the answer in front of the reader
    the authored rewrite                       5/5 put the answer in front of the reader
    this product retrieves with the last 2 user turns: on these two-turn conversations,
      the 5/5 row

where the conversation lives, and what an ordinary event does to it:
    jamwithai       refresh=never     restart=never     second-worker=never     second-device=never
    ed-donner-idea  refresh=never     restart=never     second-worker=never     second-device=never
    ed-donner-twin  refresh=orphaned  restart=kept      second-worker=kept      second-device=lost
    rasbt-chainlit  refresh=orphaned  restart=lost      second-worker=lost      second-device=lost
    this-product    refresh=kept      restart=kept      second-worker=kept      second-device=lost
```

Then the arithmetic for a history held in one process — four workers, uvicorn's
five-second keep-alive, seven pauses of which three outlast it, probability 0.0156 that
every turn reaches its history — and the recording that checks it: with half-second
pauses none of fifteen later turns reached a process missing earlier turns, and with
pauses of six and a half seconds fourteen of fifteen did.

## `/sources` — whether a citation can be followed, starting with this one

```
one sentence quoted from product-sku-0908#0, cited two ways:
    It is stocked as SKU-0908 and sells for 17.49 pounds including VAT
    as v0.10-v0.30 told the model, [product-sku-0908#0]: 0/1 claims verified, coverage 0%,
      4 misattributed, 1 unsupported
    by number, as v0.31 tells it, [1]: 1/1 claims verified, coverage 100%,
      0 misattributed, 0 unsupported
    /cite reads [n]; a model that did as it was told had nothing /cite could read
```

Then the audited service: its `[arXiv:id]` markers join to 0 of 2 of its links as
written and 2 with the version stripped; a marker cut by a chunk boundary is 1 of 2
visible chunk by chunk; and five links built as a set, shown three at a time, give five
different first threes across eight processes.

## `/history` — a history the client wrote

```
a client-held history, checked before retrieval runs:
    sent back as signed                accepted=True  forged=[] foreign=[]
    an assistant turn edited           accepted=False forged=[3] foreign=[]
    moved to another conversation      accepted=False forged=[1, 3] foreign=[]
    an assistant turn invented         accepted=False forged=[4] foreign=[]
    a system turn added                accepted=False forged=[] foreign=[4]
    truncated to its first two turns   accepted=True  forged=[] foreign=[]
    a client can always forget; it cannot put words in the assistant's mouth
```

Then the digital twin's session id as a path (`../backend/me` leaves the directory),
the Chainlit chat's 2,048-token budget cut from the left and at a turn, and the ten
report fields: 1 for the audited stream, 2 for its agentic endpoint, 1 for the twin,
10 for this product.

## `/web` — the three front ends and what holds them together

```
one endpoint, POST /chat/stream, and three readers of the same bytes:
    api        uv run python capstone/app.py --serve    (serve extra installed: True)
    terminal   uv run python capstone/terminal.py
    browser    http://127.0.0.1:8031/   6 module(s), 25,864 bytes compiled from web/src
    framework  uv run --with gradio python capstone/gradio_ui.py

the TypeScript receiver and fsllm.receive are held to the same 15 streams
(corpus 5f296cc84be8), every two-read cut included: npm test in web/

what each front end's tooling costs to install:
    gradio 6.27.0             48 distributions    238.2 MB  declined as an extra
    chainlit 2.12.0          123 distributions    115.4 MB  priced for comparison
    typescript 7.0.2           2 npm packages      30.4 MB  the one devDependency
    playwright (npx cache)     2 npm packages      17.4 MB  recording only
    playwright browsers        6 downloads       1352.3 MB  recording only
```

## End to end — the three front ends against the running product

`data/measure.py --product` starts the API on the fake path and drives all three front
ends against it, recorded in `data/product.json`:

```
terminal: turn 1 complete (complete), turn 2 complete (complete);
  the second turn carried 2 signed turn(s) back
browser: turns complete, complete; 2 turn(s) back after a reload;
  an edited assistant turn -> HTTP 400: the history contains turns
  this server did not write, forged [3]
gradio: 2 message(s) before a reload, 2 after; restored=True
```

The terminal client and the page each asked a question and then *how much is it?*,
and the follow-up came back with five sources from the product page the first turn was
about. The page reported no script errors, showed each turn's release, run, arm and
time to first text, and after a reload rebuilt both turns from `localStorage`. With one
assistant turn edited in storage, the next request was refused before retrieval ran,
and the page showed the refusal as a failed turn rather than an answer. The Gradio
front end showed the same conversation again after a reload, because `gr.BrowserState`
lives in the browser.

The follow-up did not come back with sources the first two times this was recorded,
which is the third and fourth item below.

## The banner

```
front end: one API, three readers held to 15 streams; the audited client loses the
done frame of its own no-results reply, and a single-turn API finds 0 of 5
follow-ups -- /web, /receive, /turns
```

## Found by running it

The suite passed through all of these.

- **The first API answered nobody new.** It built its knowledge base the way the demo
  does, with the recorded encoder, and the first question nobody had recorded came back
  as a bare 500. It builds the knowledge base the way the REPL does now.
- **The citations had been uncheckable since v0.10.** Extracts were labelled
  `[doc_id#ordinal]` and the model was told to cite that label, while `/cite` has always
  read `[n]`. The fake path never cites, so nothing showed it.
- **The follow-up retrieved with its last line alone.** The API held the conversation,
  verified it and sent it with every request, and `prepare` retrieved with the latest
  question only, so the first end-to-end recording's second turn came back with no
  sources. It now retrieves with the last two user turns.
- **Then the router misread the joined turns.** Beside *how long is the warranty*,
  *how much is it?* was routed as an aggregate and answered with the warranty. The
  router classifies the last turn alone now, and the joined turns go to retrieval.
- **A closure over a loop variable in the REPL's streaming callback**, which ruff caught
  and mypy did not.
- **The providers classified a mid-stream failure by a status that was always 200**,
  which only driving each SDK's own parser showed.

And one prediction the recordings corrected: the audited client's lost done frame was
expected to leave the previous answer on the screen. In Gradio 6.27 the answer area
went empty instead.

## Twenty-first time

`DATA30` was `parents[1] / "data"` in v0.30 and was correct there. Copied into Part 31
it resolves to this part's conformance corpus. Verified by running the old commands
against the wrong path before re-pointing it: `/release`, `/promote`, `/rollback` and
`/bucket` each named the file they could not find, and the banner's release line
dropped its gate clause without a word, which is now fixed to name the path.
Re-pointed to `parents[2] / "part-30-llmops" / "data"`, docstring, module header, banner
command list and the demo's first line re-read, and `DATA31` is now the single relative
path.

## What is still open

- **No real model has streamed through it.** Every recording is on the fake path, so
  time to first text is measured and means nothing. The streaming providers are tested
  through their SDKs' parsers over a mock transport.
- **No accounts.** The conversation lives in one browser; a second device starts again.
- **One HMAC key per process unless `FSLLM_HISTORY_KEY` is set.** Several workers with
  generated keys refuse one another's histories, and `serve()` warns when it generates
  one.
- **Chromium is the only browser the page has run in**, and no proxy has sat between
  the API and the page.
