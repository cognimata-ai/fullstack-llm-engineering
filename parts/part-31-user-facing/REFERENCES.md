# References — Part 31, the user-facing layer

## Sources, and what each one contributed

Every licence below was read from the repository's own licence file at source on
**2026-09-13**, before any of this part was designed. GitHub metadata was not
consulted.

### Adapt, with attribution

| Repository | Licence | Files read | What we took |
|---|---|---|---|
| `jamwithai/production-agentic-rag-course` | MIT (`LICENSE` on `main`, (c) 2025 Jam With AI), read at commit 424a0eb | `src/gradio_app.py`, `gradio_launcher.py`, `src/routers/ask.py`, `src/routers/agentic_ask.py`, `src/main.py`, `src/schemas/api/ask.py`, `src/services/ollama/client.py`, `src/services/ollama/prompts.py` | **One file adapted**: `src/gradio_app.py` became `data/gradio_published.py`, pointed at a local stream server so a real Gradio page could be recorded running its dispatch. Everything else was read, characterised as data in `fsllm.receive` and `fsllm.frontend`, and re-implemented |
| `ed-donner/production` | MIT (`LICENSE` on `main`, (c) 2025 Ed Donner) | `week1/day2.md`, `week2/day1.md` | Nothing copied. The Next.js idea page and the digital twin are characterised as two rows of `fsllm.frontend.DESIGNS` and as the `ed-donner-idea` endpoint in `fsllm.receive.ENDPOINTS` |
| `rasbt/LLMs-from-scratch` | Apache-2.0 (`LICENSE.txt` on `main`; `LICENSE` returns 404, as recorded since Part 02) | `ch05/11_qwen3/qwen3-chat-interface/qwen3-chat-interface-multiturn.py`, `ch05/11_qwen3/qwen3-chat-interface/README.md`, the `generate` helpers under `pkg/llms_from_scratch/` | Nothing copied. The Chainlit chat's history location, its token budget and its trimming rule are characterised as the `rasbt-chainlit` design, `frontend.history_budget` and `frontend.left_cut` |

### What `data/gradio_published.py` changed

The file's own docstring lists every change and nothing else changed:

- the API base URL is a command-line argument, pointed at `data/streamserver.py`;
- the advanced options, examples, categories and footer are removed;
- return annotations are added, for this repository's linter;
- the answer component, the question box and the button carry element ids, so a
  browser can find them.

`stream_response`'s dispatch is kept line for line — error, then `sources`, then
`chunk`, then `done` — because that order is what was being recorded. The file is
run only by `data/measure.py`, in a throwaway environment; nothing imports it, and
the product's own Gradio front end (`capstone/gradio_ui.py`) is written
independently and dispatches through `fsllm.receive.POLICIES["this-product"]`.

### Characterised, and re-implemented under this repository's names

From `jamwithai/production-agentic-rag-course`:

- **The streaming endpoint is a POST that declares `text/plain`.** `ENDPOINTS["jamwithai-stream"]`;
  `receive.reachable` computes the three independent reasons `EventSource` cannot
  read it.
- **The client asks about `sources` before `done`.** `POLICIES["jamwithai-gradio"]`,
  replayed by `receive.display`. Its own server's no-results reply is one frame
  carrying both, so the done is lost.
- **An error frame replaces the partial answer; nothing waits for a done frame;
  the whole answer and its footer are re-rendered on every chunk.** The same policy's
  `replace_on_error` and `requires_done`, and `receive.rerender`.
- **Its done frame's `answer` replaces the chunks' text** — kept, because it repairs
  the cached path Part 29 measured losing newlines.
- **Markers cite `[arXiv:id]` with a version and sources are PDF links with the
  version stripped, built as a set.** `frontend.markers`, `url_id`, `join`, and the
  recording `data/hashorder.json`.
- **The agentic endpoint returns the trace id its feedback endpoint requires, and does
  not stream.** `frontend.PUBLISHED_KEYS["jamwithai-agentic"]` and `report_reach`.

From `ed-donner/production`:

- **The Next.js page reads a GET with `EventSource` and closes it in `onerror`.**
  `ENDPOINTS["ed-donner-idea"]`; the recording in `data/browser.json` shows what
  leaving it open does.
- **Its server writes a model's text as several `data` lines per event.** The
  `multiline` stream in `data/conformance.json`.
- **The digital twin keeps a JSON file per session on the server, holds the id in
  React state, lists every session on an unauthenticated endpoint, and joins the
  session id into a file path.** `DESIGNS["ed-donner-twin"]`, `frontend.escapes` and
  `frontend.valid_id`.

From `rasbt/LLMs-from-scratch`:

- **The Chainlit chat keeps its history in the server process, keyed to the
  connection.** `DESIGNS["rasbt-chainlit"]`.
- **It reserves 38,912 new tokens of a 40,960-token context and trims the prompt from
  the left.** `frontend.history_budget` gives 2,048, and `left_cut` shows the system
  prompt is the first thing removed. `frontend.whole_turn_cut` is Part 05's rule.

### Read for a measured behaviour, nothing taken

- **`sse-starlette` 3.4.11** (BSD-3-Clause), installed here as a transitive dependency
  of the Part 20 `mcp` extra. `sse_starlette/sse.py` sets
  `DEFAULT_SEPARATOR = "\r\n"`, read from the installed source. That is the `crlf`
  stream in the corpus, and it is the body Part 29's `serve.parse` reads zero frames
  from.
- **The WHATWG HTML standard's event-stream section** — the grammar `EventStreamParser`
  implements: three line endings, `data` lines joined with a newline, one leading space
  stripped, comments, `retry`, and an unterminated event discarded at end of stream.
- **Chromium 148's and Node 24's `EventSource`**, which are not sources but the two
  implementations `fsllm.receive` is held to, recorded rather than read.

## What we changed, and why

### A receiver is three buffers, and each is a switch

Every audited reader is written as one loop. `Receiver` separates bytes-to-text,
text-to-lines and lines-to-events so that each defect is measured alone, and
`damage` enumerates every read boundary rather than sampling, because the demo that
every naive reader passes is a property of a local socket.

### The dispatch order is data

The order a client asks what a frame is decides what reaches the screen, and it is
invisible in any single stream. `ClientPolicy` makes it a value, so the audited
client and this product's front ends are two arguments to one function.

### The commit point is a sixth rule of the retry ladder

Nothing in the pool streams through a retry ladder, so nothing in the pool had to
decide what a retry means once text is on a screen. `retry_call(committed=...)` and
`StreamInterrupted` are that decision.

### The TypeScript is held to the Python's fixture

The page's receiver, dispatch, citation resolver and conversation store are written in
TypeScript because a browser has no Python. They are tested by `node --test` against
the same `data/conformance.json` the library's tests read, every two-read cut
included, and the compiled JavaScript is committed and checked for staleness in CI, so
the TypeScript is graded rather than asserted.

### Gradio is priced, recorded and not an extra

It is 48 distributions and 238 MB. What it does that matters happens in a browser, CI
runs none, and so admitting it would make no check real. It is recorded instead, and
`capstone/gradio_ui.py` runs with `uv run --with gradio`.

## The recordings, and what they are not

| File | What it is | Regenerates identically? |
|---|---|---|
| `browser.json` | Chromium through Playwright: reads, decoding, reconnects, `EventSource` and the TypeScript receiver on every stream | no |
| `node.json` | Node 24's own `EventSource` on every stream | no |
| `hashorder.json` | the audited service's source list built as a set, in eight processes | no |
| `workers.json` | a history held per process under four uvicorn workers | no |
| `gradio.json` | the audited Gradio client, running in Gradio 6.27.0, driven by Chromium | no |
| `product.json` | this product's three front ends against its own API, on the fake path | no |
| `footprints.json` | install cost of Gradio, Chainlit, TypeScript and Playwright | no |
| `conformance.json` | fifteen stream bodies with hand labels and what the grammar dispatches | **yes** |
| `followups.json` | Part 10's five follow-ups retrieved three ways | **yes** |

`data/measure.py` produces the first seven and needs `node`, `npm`, `uv`, Playwright's
Chromium and the `serve` extra. `data/make_fixtures.py` produces the last two, verifies
**141 properties** before writing, and refuses to write if one fails; it also checks the
two browser recordings against the corpus it is about to write. Nothing in `make check`
runs either. The TypeScript tests are `make web`, which CI runs.

## Known gaps

- **No real model in any end-to-end recording.** Every stream the product served was
  generated on the fake path, so time to first text is measured and means nothing, and
  the streaming providers are tested through their SDKs' parsers over a mock transport
  rather than against a live service.
- **One browser.** Chromium 148 is the only browser the page ran in. Node's
  `EventSource` agreeing with it is two implementations, not two engines.
- **No accounts.** A second device loses the conversation, and nothing in this part
  addresses that.
- **No proxy in any recording.** How a buffering proxy moves read boundaries is argued
  from the enumeration of every boundary rather than measured.
- **The HMAC key is per process unless configured.** `FSLLM_HISTORY_KEY` must be shared
  by every worker, or a history signed by one is refused by another; `serve()` prints a
  warning when it generates one.
- **Five follow-ups.** The finding that sending the turns closes the whole gap is a
  count on Part 10's five conversations, not a rate.

## Prior art this part leans on

- Part 05's `fit()` keeps message zero and drops whole turns, which is `whole_turn_cut`.
- Part 10's `fsllm.cite.verify` supplies every citation label the done frame carries,
  and its follow-ups and rewrites are `followups.json`'s input.
- Part 13's re-sent conversation is why a client-held history and a re-rendered answer
  both grow with the sum of their prefixes.
- Part 18's slot count is `carries_conversation`: a transport with no body has nowhere
  to put one.
- Part 26's run id and Part 27's `latency.absent` are two of the ten report fields, and
  `first_text_s` is the first time the second has had anything to record.
- Part 28's distinction between a bound and a classifier is why a signed history is
  refused rather than scored.
- Part 29's frame protocol, `terminated` and `commitment` are the server side of every
  receiver here, and its `serve.parse` is the receiver that reads nothing from CRLF.
- Part 30's `/version` and salted digest put the release and the arm on every metadata
  frame.
